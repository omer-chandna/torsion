//! Conversations kept in RAM, on the toy engine.

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::Path;

use hyperburn_runtime::{
    CachedGen, GenOutput, GenRequest, Kept, PrefixCache, RuntimeError, generate,
};
use hyperburn_sys::engine::{
    Engine, EngineError, KvPart, ModelInfo, NativeEngine, Prefill, RoundIn, RoundOut, Sampling,
    Snap, Status, builtin_engines,
};

const MAX_SEQ: usize = 16384;
/// Enough for every conversation of a test.
const ROOM: u64 = 1 << 20;
/// What keeping takes on the toy: an entry and the token itself per position, and a snapshot.
const PER_TOKEN: u64 = 4 + 4;
const SLOT: u64 = 24;

/// The toy engine, which counts what it is asked for. The calls in `fails` fail, with this status.
struct Probe {
    e: NativeEngine,
    info: ModelInfo,
    /// Tokens the prefills computed.
    read: usize,
    calls: BTreeMap<&'static str, usize>,
    fails: Vec<(&'static str, Status)>,
    /// `kv_bytes` asks for more than there is.
    huge: bool,
}

impl Probe {
    fn new() -> Self {
        let e = builtin_engines()
            .into_iter()
            .find(|d| d.name() == "toy")
            .expect("toy engine is registered")
            .create(Path::new("toy.gguf"), MAX_SEQ, &[])
            .expect("toy engine creates");
        Self {
            info: e.info().clone(),
            e,
            read: 0,
            calls: BTreeMap::new(),
            fails: Vec::new(),
            huge: false,
        }
    }

    fn call(&mut self, what: &'static str) -> Result<(), EngineError> {
        *self.calls.entry(what).or_default() += 1;
        match self.fails.iter().find(|(name, _)| *name == what) {
            None => Ok(()),
            Some((_, status)) => Err(EngineError {
                status: *status,
                message: format!("{what} failed"),
            }),
        }
    }

    fn calls(&mut self) -> BTreeMap<&'static str, usize> {
        std::mem::take(&mut self.calls)
    }
}

impl Engine for Probe {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn prefill(
        &mut self,
        tokens: &[i32],
        start: usize,
        snaps: &[Snap],
        want_logits: bool,
    ) -> Result<Prefill, EngineError> {
        self.read += tokens.len() - start;
        self.e.prefill(tokens, start, snaps, want_logits)
    }
    fn forward(&mut self, tokens: &[i32], pos: usize) -> Result<Vec<i32>, EngineError> {
        self.e.forward(tokens, pos)
    }
    fn round(&mut self, r: &RoundIn) -> Result<RoundOut, EngineError> {
        self.e.round(r)
    }
    fn commit(&mut self, n: usize) -> Result<(), EngineError> {
        self.e.commit(n)
    }
    fn snapshot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.e.snapshot(slot)
    }
    fn restore(&mut self, slot: usize) -> Result<(), EngineError> {
        self.e.restore(slot)
    }
    fn drop_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.e.drop_slot(slot)
    }
    fn profile(&mut self) -> Result<Vec<(f32, i32)>, EngineError> {
        self.e.profile()
    }
    fn set_sampling(&mut self, sampling: Option<Sampling>) -> Result<(), EngineError> {
        self.e.set_sampling(sampling)
    }
    fn kv_bytes(&self, from: usize, to: usize) -> Result<usize, EngineError> {
        if self.huge {
            return Ok(isize::MAX as usize / 64);
        }
        if let Some((_, status)) = self.fails.iter().find(|(name, _)| *name == "kv_bytes") {
            return Err(EngineError {
                status: *status,
                message: "kv_bytes failed".into(),
            });
        }
        self.e.kv_bytes(from, to)
    }
    fn kv_save(&mut self, from: usize, to: usize, dst: &mut [u8]) -> Result<(), EngineError> {
        self.call("kv_save")?;
        self.e.kv_save(from, to, dst)
    }
    fn kv_load(&mut self, tokens: &[i32], parts: &[KvPart]) -> Result<(), EngineError> {
        self.call("kv_load")?;
        self.e.kv_load(tokens, parts)
    }
    fn slot_save(&mut self, slot: usize, dst: &mut [u8]) -> Result<(), EngineError> {
        self.call("slot_save")?;
        self.e.slot_save(slot, dst)
    }
    fn slot_load(&mut self, slot: usize, pos: usize, src: &[u8]) -> Result<(), EngineError> {
        self.call("slot_load")?;
        self.e.slot_load(slot, pos, src)
    }
}

/// `n` toy tokens (the vocabulary is 64), different for each seed.
fn toks(seed: u64, n: usize) -> Vec<i32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 64) as i32
        })
        .collect()
}

const NEW: usize = 16;

fn req(prompt: &[i32]) -> GenRequest<'_> {
    GenRequest {
        prompt,
        max_new: NEW,
        stop: &[],
        reuse: None,
        sampling: None,
    }
}

/// What a fresh engine replies.
fn fresh(prompt: &[i32]) -> GenOutput {
    let mut e = Probe::new();
    generate(&mut e, &req(prompt), &mut |_| ControlFlow::Continue(())).expect("generate")
}

fn cat(parts: &[&[i32]]) -> Vec<i32> {
    parts.concat()
}

/// An engine, and the cache in front of it.
struct Served {
    e: Probe,
    cache: PrefixCache,
}

impl Served {
    fn new(budget: u64) -> Self {
        Self::with_slots(8, budget)
    }

    fn with_slots(n: usize, budget: u64) -> Self {
        let mut e = Probe::new();
        e.info.n_snapshot_slots = n;
        let cache = PrefixCache::new(n).with_kept(Kept::new(budget));
        Self { e, cache }
    }

    fn try_ask(&mut self, prompt: &[i32], points: &[usize]) -> Result<CachedGen, RuntimeError> {
        let got = self
            .cache
            .generate(&mut self.e, &req(prompt), points, &mut |_| {
                ControlFlow::Continue(())
            })?;
        self.cache
            .finish(&mut self.e)
            .expect("the end of the reply");
        Ok(got)
    }

    /// Asks, and compares the reply with a fresh engine's. Returns it and how much of the prompt was cached.
    fn ask(&mut self, prompt: &[i32], points: &[usize]) -> (Vec<i32>, usize) {
        let got = self.try_ask(prompt, points).expect("a reply");
        assert_eq!(got.out.tokens, fresh(prompt).tokens, "not a fresh engine's");
        (got.out.tokens, got.cached_tokens)
    }

    fn kept(&self) -> (usize, u64) {
        self.cache.kept().map_or((0, 0), |k| (k.count(), k.bytes()))
    }
}

/// An agent's conversation, which sends its replies back as they came.
struct Agent {
    prompt: Vec<i32>,
    system: usize,
    /// Where the last reply ended.
    replied: usize,
    /// Messages sent, for the next one's text.
    seed: u64,
}

impl Agent {
    fn new(system: &[i32], seed: u64, own: usize) -> Self {
        Self {
            prompt: cat(&[system, &toks(seed, own)]),
            system: system.len(),
            replied: 0,
            seed: seed * 1000,
        }
    }

    /// The next turn: how much of the prompt was cached. Then a new message of `more` tokens is added.
    fn turn(&mut self, s: &mut Served, more: usize) -> usize {
        let (reply, cached) = s.ask(&self.prompt, &[self.system, self.prompt.len() - 4]);
        self.seed += 1;
        self.prompt.extend(reply);
        self.replied = self.prompt.len();
        self.prompt.extend(toks(self.seed, more));
        cached
    }
}

#[test]
fn two_conversations_in_turn_are_read_once() {
    let mut s = Served::new(ROOM);
    let system = toks(1, 1501);
    let mut a = Agent::new(&system, 2, 2002);
    let mut b = Agent::new(&system, 3, 3003);
    assert_eq!(a.turn(&mut s, 101), 0);
    assert_eq!(b.turn(&mut s, 102), 1501, "the system prompt");
    for turn in 0..6 {
        for c in [&mut a, &mut b] {
            let (len, before) = (c.prompt.len(), s.e.read);
            // The new message, and the reply's last token, which the engine never read.
            let new = len - c.replied + 1;
            assert_eq!(c.turn(&mut s, 99 + turn), len - new);
            assert_eq!(s.e.read - before, new);
        }
    }
}

/// Agents with the same long instructions and another question each: little of a conversation differs from the next,
/// yet there is no state in what they share, so all of it would be read again.
#[test]
fn conversations_that_differ_in_their_last_message_are_kept() {
    let mut s = Served::new(ROOM);
    let start = toks(1, 3000);
    let mut agents: Vec<Agent> = (2..5).map(|i| Agent::new(&start, i, 30)).collect();
    for a in &mut agents {
        a.system = 200;
        a.turn(&mut s, 50);
    }
    assert_eq!(s.kept().0, 2);
    for a in &mut agents {
        let end = a.replied - 1;
        assert_eq!(a.turn(&mut s, 50), end);
    }
}

/// An engine that found little RAM has few slots, and not every point of a prompt gets one.
#[test]
fn few_slots_keep_conversations_too() {
    let mut s = Served::with_slots(2, ROOM);
    let system = toks(1, 1501);
    let mut a = Agent::new(&system, 2, 2002);
    let mut b = Agent::new(&system, 3, 3003);
    for _ in 0..3 {
        a.turn(&mut s, 2000);
        b.turn(&mut s, 2000);
    }
    a.turn(&mut s, 100);
    // One that is new, and shares no more than the system prompt with the one before.
    Agent::new(&system, 4, 2000).turn(&mut s, 100);
    let end = a.replied - 1;
    assert_eq!(a.turn(&mut s, 100), end);
}

#[test]
fn a_shared_start_is_kept_once() {
    let mut s = Served::new(ROOM);
    let system = toks(1, 4096);
    let mut agents: Vec<Agent> = (2..6).map(|i| Agent::new(&system, i, 2000)).collect();
    for a in &mut agents {
        a.turn(&mut s, 100);
    }
    // The last one stays in the engine. Of the others, each has its own 2,000 tokens, its reply and that state.
    let own = 2000 + NEW as u64 - 1;
    let want = 3 * (4096 + own) * 4 + (4096 + 3 * own) * 4 + 4 * SLOT;
    assert_eq!(s.kept(), (3, want));
    assert!(want < 3 * ((4096 + own) * PER_TOKEN + 2 * SLOT));
    for a in &mut agents[..3] {
        assert_eq!(a.turn(&mut s, 100), 4096 + 2000 + NEW - 1);
    }
}

/// A start that two conversations share is there as long as one of them is.
#[test]
fn a_shared_start_outlives_the_first_to_have_it() {
    let system = toks(1, 3000);
    let size = 3000 + 3000 + NEW as u64;
    let mut s = Served::new(2 * size * PER_TOKEN);
    let mut agents: Vec<Agent> = (2..7).map(|i| Agent::new(&system, i, 3000)).collect();
    for a in &mut agents {
        a.turn(&mut s, 100);
    }
    let (count, _) = s.kept();
    assert!((1..4).contains(&count), "{count} kept");
    assert_eq!(agents[3].turn(&mut s, 100), 6000 + NEW - 1);
    assert_eq!(agents[0].turn(&mut s, 100), 3000, "gone but for its start");
}

#[test]
fn the_oldest_goes_first() {
    let size = (3000 + NEW as u64) * PER_TOKEN + SLOT;
    let budget = 3 * size + size / 2;
    let mut s = Served::new(budget);
    for seed in 1..=5 {
        s.ask(&toks(seed, 3000), &[]);
    }
    // 5 is in the engine, and there was no room for 1. Each that goes on goes on from the end of its reply.
    assert_eq!(s.kept().0, 3);
    let more = |s: &mut Served, seed| {
        let p = toks(seed, 3000);
        let p = cat(&[&p, &fresh(&p).tokens, &toks(99, 10)]);
        let cached = s.ask(&p, &[]).1;
        assert!(s.kept().1 <= budget);
        cached
    };
    assert_eq!(more(&mut s, 2), 3000 + NEW - 1);
    // 5 took the place of 3, as 2 was needed, though older.
    assert_eq!(more(&mut s, 3), 0);
    // 2 has grown and took the place of its older self: 4 is still there, and then 5.
    assert_eq!(more(&mut s, 4), 3000 + NEW - 1);
    assert_eq!(more(&mut s, 1), 0);
}

/// The last token before a boundary counts: what is kept of a conversation that differs there is not shared, neither a
/// part of it nor a state, and is not loaded.
#[test]
fn a_difference_in_the_last_token_counts() {
    // Parts end at multiples of 1,024, and the state is where the system prompt would end.
    for (at, state) in [(2047, 3000), (2500, 2501), (2047, 2048)] {
        let mut s = Served::new(ROOM);
        let a = toks(1, 4001);
        let mut b = a.clone();
        b[at] = (b[at] + 1) % 64;
        let (ra, _) = s.ask(&a, &[state]);
        s.e.calls();
        let (rb, _) = s.ask(&b, &[state]);
        assert!(!s.e.calls().contains_key("kv_load"));
        // Another one in between, so that each comes back from what is kept of it.
        s.ask(&toks(3, 3000), &[]);
        assert_eq!(s.kept().0, 2);
        for (c, r) in [(&a, &ra), (&b, &rb), (&a, &ra)] {
            s.ask(&cat(&[c, r, &[1, 2, 3]]), &[state]);
            s.ask(&toks(4, 3000), &[]);
            // From the state in the middle, too.
            assert_eq!(s.ask(&c[..state + 1], &[state]).1, state);
            s.ask(&toks(5, 3000), &[]);
        }
    }
}

/// What does not work is not tried again, and the prompt is read as without it.
#[test]
fn a_failed_load_reads_the_prompt() {
    for what in ["kv_load", "slot_load"] {
        let mut s = Served::new(ROOM);
        let system = toks(1, 2000);
        let mut a = Agent::new(&system, 2, 2000);
        let mut b = Agent::new(&system, 3, 2000);
        a.turn(&mut s, 100);
        b.turn(&mut s, 100);
        s.e.fails = vec![(what, Status::Oom)];
        s.e.calls();
        assert_eq!(a.turn(&mut s, 100), 0, "{what}");
        assert_eq!(s.e.calls()[what], 1);
        // b was kept before that, and comes back.
        s.e.fails.clear();
        assert_eq!(b.turn(&mut s, 100), 4000 + NEW - 1, "{what}");
        assert_eq!(a.turn(&mut s, 100), 4116 + NEW - 1, "{what}");
    }
}

#[test]
fn a_failed_load_is_not_tried_again() {
    let mut s = Served::new(ROOM);
    let a = toks(1, 3000);
    let (reply, _) = s.ask(&a, &[]);
    s.ask(&toks(2, 3000), &[]);
    s.e.fails = vec![("slot_load", Status::Oom)];
    for (last, loads) in [(1, 1), (2, 0)] {
        s.e.calls();
        s.ask(&cat(&[&a, &reply, &[last]]), &[]);
        let tried = s.e.calls().get("kv_load").copied().unwrap_or(0);
        assert_eq!(tried, loads);
    }
}

#[test]
fn a_failed_save_fails_no_request() {
    for what in ["kv_save", "slot_save"] {
        let mut s = Served::new(ROOM);
        let (a, b) = (toks(2, 3000), toks(3, 3000));
        s.ask(&a, &[]);
        s.e.fails = vec![(what, Status::Oom)];
        assert_eq!(s.ask(&b, &[]).1, 0);
        assert_eq!(s.e.calls()[what], 1);
        assert_eq!(s.kept(), (0, 0), "{what}: half a conversation");
        assert_eq!(s.ask(&a, &[]).1, 0);
        // The engine still has what it had: only the keeping did not work.
        assert!(s.ask(&a, &[2000]).1 == 0);
        assert_eq!(s.ask(&a, &[2000]).1, 2000);
    }
}

/// The engine is not to be used any more, which whoever runs it has to know.
#[test]
fn a_device_error_fails_the_request() {
    for what in ["kv_save", "slot_save", "kv_load", "slot_load"] {
        let mut s = Served::new(ROOM);
        let (a, b) = (toks(2, 3000), toks(3, 3000));
        s.ask(&a, &[]);
        let next = if what.ends_with("save") {
            b
        } else {
            s.ask(&b, &[]);
            cat(&[&a, &fresh(&a).tokens, &[1, 2, 3]])
        };
        s.e.fails = vec![(what, Status::Device)];
        match s.try_ask(&next, &[]) {
            Err(RuntimeError::Engine(e)) => assert_eq!(e.status, Status::Device, "{what}"),
            other => panic!("{what}: {other:?}"),
        }
        assert!(s.cache.slot_lens().iter().all(Option::is_none), "{what}");
    }
}

#[test]
fn no_budget_keeps_nothing() {
    let mut s = Served::new(0);
    let mut a = Agent::new(&toks(1, 1000), 2, 3000);
    let mut b = Agent::new(&toks(1, 1000), 3, 3000);
    for (c, cached) in [(&mut a, 0), (&mut b, 1000)] {
        assert_eq!(c.turn(&mut s, 100), cached);
    }
    assert_eq!(a.turn(&mut s, 100), 1000);
    assert_eq!(s.kept(), (0, 0));
    assert!(s.e.calls().is_empty());
}

/// An engine that hands out no state is never asked for it.
#[test]
fn an_engine_without_state_is_left_alone() {
    let mut s = Served::new(ROOM);
    s.e.info.state_format.clear();
    for seed in [1, 2, 1] {
        assert_eq!(s.ask(&toks(seed, 3000), &[]).1, 0);
    }
    assert!(s.e.calls().is_empty());
}

/// It is not kept, and those that are kept are not thrown out for it.
#[test]
fn a_conversation_larger_than_the_budget_is_not_kept() {
    let mut s = Served::new(3000 * PER_TOKEN);
    let small = toks(1, 2000);
    s.ask(&small, &[]);
    s.ask(&toks(2, 4000), &[]);
    let kept = s.kept();
    assert_eq!(kept.0, 1);
    s.ask(&toks(3, 4000), &[]);
    assert_eq!(s.kept(), kept);
    let again = cat(&[&small, &fresh(&small).tokens, &[7]]);
    assert_eq!(s.ask(&again, &[]).1, 2000 + NEW - 1);
}

/// The one that a request goes on with is not thrown out for the one that it ends.
#[test]
fn a_conversation_that_is_needed_now_stays() {
    // Room for one of them.
    let mut s = Served::new(4000 * PER_TOKEN);
    let mut a = Agent::new(&[], 1, 3000);
    let mut b = Agent::new(&[], 2, 3000);
    a.system = 2000;
    b.system = 2000;
    a.turn(&mut s, 100);
    b.turn(&mut s, 100);
    assert_eq!(a.turn(&mut s, 100), 3000 + NEW - 1);
}

/// The prompt is refused before anything is saved or loaded.
#[test]
fn a_conversation_larger_than_the_context_changes_nothing() {
    let mut s = Served::new(ROOM);
    let a = toks(1, 3000);
    let (reply, _) = s.ask(&a, &[]);
    s.ask(&toks(2, 3000), &[]);
    let kept = s.kept();
    s.e.calls();
    let long = cat(&[&a, &reply, &toks(3, MAX_SEQ - 3000 - NEW - 5)]);
    let err = s.try_ask(&long, &[]).expect_err("too long");
    assert!(matches!(err, RuntimeError::ContextLength { .. }), "{err:?}");
    assert!(s.e.calls().is_empty());
    assert_eq!(s.kept(), kept);
    // Up to the last token of the context it is kept like any other.
    let full = cat(&[&a, &reply, &toks(3, MAX_SEQ - 3000 - 2 * NEW)]);
    assert_eq!(s.ask(&full, &[]).1, 3000 + NEW - 1);
    s.ask(&toks(2, 3000), &[]);
    assert_eq!(s.ask(&full, &[MAX_SEQ - 2 * NEW]).1, 3000 + NEW - 1);
}

/// Only what a kept conversation shares with the prompt is used, whatever it has beyond that.
#[test]
fn a_kept_conversation_comes_back_changed() {
    let system = toks(1, 2000);
    let a = cat(&[&system, &toks(2, 3001)]);
    let other = toks(9, 4000);
    let reply = fresh(&a).tokens;
    let mut rewritten = reply.clone();
    rewritten[3] = (rewritten[3] + 1) % 64;
    let mut edited = a.clone();
    edited[1999] = (edited[1999] + 1) % 64;
    let end = a.len() + NEW - 1;
    for (what, prompt, finds) in [
        ("as it was", cat(&[&a, &reply, &[5]]), end),
        ("without its last token", cat(&[&a, &reply]), end),
        (
            "only what the state is after",
            cat(&[&a, &reply[..NEW - 1]]),
            2000,
        ),
        (
            "its last reply rewritten",
            cat(&[&a, &rewritten, &[5]]),
            2000,
        ),
        ("shorter", a[..4000].to_vec(), 2000),
        ("the system prompt and a token", a[..2001].to_vec(), 2000),
        ("the system prompt", system.clone(), 0),
        ("shorter than that", a[..1500].to_vec(), 0),
        ("its start edited", edited, 0),
    ] {
        let mut s = Served::new(ROOM);
        s.ask(&a, &[2000, a.len() - 4]);
        s.ask(&other, &[]);
        s.e.calls();
        assert_eq!(s.ask(&prompt, &[2000]).1, finds, "{what}");
        let loads = s.e.calls().contains_key("kv_load");
        assert_eq!(loads, finds > 0, "{what}");
        // And it did no harm to the one that is kept, unless that has grown: then its older self is gone.
        s.ask(&other, &[]);
        let grown = prompt.starts_with(&cat(&[&a, &reply[..NEW - 1]]));
        let again = s.ask(&cat(&[&a, &reply, &[5]]), &[]).1;
        assert_eq!(again, if grown { 2000 } else { end }, "{what}");
    }
}

/// A client that sends its last prompt again with another reply, or none, goes on with the same conversation: what it
/// dropped does not come back, and would take the place of another one's.
#[test]
fn a_dropped_reply_is_not_kept() {
    let mut s = Served::new(ROOM);
    let a = toks(1, 3000);
    let long = GenRequest {
        max_new: 2000,
        ..req(&a)
    };
    let go_on = &mut |_: &[i32]| ControlFlow::Continue(());
    s.cache
        .generate(&mut s.e, &long, &[2996], go_on)
        .expect("a long reply");
    s.cache.finish(&mut s.e).expect("its end");
    assert_eq!(s.ask(&cat(&[&a, &toks(2, 50)]), &[2996]).1, 2996);
    assert_eq!(s.kept().0, 0);
    // Another conversation makes it worth keeping.
    s.ask(&toks(3, 2000), &[]);
    assert_eq!(s.kept().0, 1);
}

/// Less than 1,024 tokens are not worth a copy, nor are less than 512 worth a load.
#[test]
fn short_conversations_are_read_again() {
    let mut s = Served::new(ROOM);
    let a = toks(1, 1000);
    s.ask(&a, &[]);
    s.ask(&toks(2, 1008), &[]);
    assert_eq!(s.kept().0, 0);
    s.ask(&a, &[]);
    assert_eq!(s.kept().0, 0, "1,023 tokens");
    s.ask(&toks(2, 1009), &[]);
    s.ask(&a, &[]);
    assert_eq!(s.kept().0, 1, "1,024 tokens");

    // Nor is the state after a short system prompt worth its memory.
    for (system, states) in [(511, 1), (512, 2)] {
        let mut s = Served::new(ROOM);
        s.ask(&toks(1, 3000), &[system]);
        s.ask(&toks(2, 3000), &[]);
        let tokens = 3000 + NEW as u64 - 1;
        assert_eq!(s.kept(), (1, tokens * PER_TOKEN + states * SLOT));
    }

    // The engine holds the first 1,600 tokens, and a kept conversation 2,111 or 2,112 of them.
    for (more, loads) in [(511, 0), (512, 1)] {
        let mut s = Served::new(ROOM);
        let start = toks(4, 1600);
        let a = cat(&[&start, &toks(5, more + 1 - NEW)]);
        let (reply, _) = s.ask(&a, &[]);
        s.ask(&toks(6, 2000), &[]);
        s.ask(&cat(&[&start, &toks(7, 100)]), &[1600]);
        s.e.calls();
        s.ask(&cat(&[&a, &reply, &[1]]), &[]);
        let loaded = s.e.calls().get("kv_load").copied().unwrap_or(0);
        assert_eq!(loaded, loads, "{more} tokens");
    }
}

/// A conversation that has grown takes the place of what was kept of it, and only what is new is copied.
#[test]
fn a_conversation_that_grows_is_kept_once() {
    let mut s = Served::new(ROOM);
    let mut a = Agent::new(&toks(1, 2000), 2, 8000);
    let mut b = Agent::new(&toks(8, 2000), 3, 3000);
    a.turn(&mut s, 100);
    b.turn(&mut s, 100);
    assert_eq!(s.kept().0, 1);
    for _ in 0..4 {
        a.turn(&mut s, 100);
        s.e.calls();
        b.turn(&mut s, 100);
        // a's last part, and the state at its new end.
        let calls = s.e.calls();
        assert!(calls["kv_save"] <= 2, "{calls:?}");
        assert_eq!(calls["slot_save"], 1);
        assert_eq!(s.kept().0, 2);
    }
}

/// A client that leaves keeps what it got so far, and its next request finds it.
#[test]
fn a_cancelled_reply_is_kept_like_any_other() {
    let mut s = Served::new(ROOM);
    let a = toks(1, 3001);
    let mut reply = Vec::new();
    let leaves = &mut |t: &[i32]| {
        reply.extend_from_slice(t);
        if reply.len() > 4 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    s.cache
        .generate(&mut s.e, &req(&a), &[2000], leaves)
        .expect("cancelled");
    // Without `finish`: the next request comes first.
    s.ask(&toks(2, 3000), &[]);
    let more = cat(&[&a, &reply, &[1, 2, 3]]);
    assert_eq!(s.ask(&more, &[]).1, a.len() + reply.len() - 1);
}

/// After an error in a request the engine has lost its conversation, but the kept ones are still good.
#[test]
fn kept_conversations_outlive_a_failed_request() {
    let mut s = Served::new(ROOM);
    let a = toks(1, 3000);
    let (reply, _) = s.ask(&a, &[]);
    let mut bad = toks(2, 3000);
    bad[2999] = 99;
    let err = s.try_ask(&bad, &[]).expect_err("outside the vocabulary");
    assert!(matches!(err, RuntimeError::Engine(_)), "{err:?}");
    assert_eq!(s.ask(&cat(&[&a, &reply, &[1]]), &[]).1, 3000 + NEW - 1);
}

/// Memory that is not there means that nothing is kept.
#[test]
fn memory_that_is_refused_keeps_nothing() {
    let mut s = Served::new(u64::MAX);
    s.ask(&toks(1, 3000), &[]);
    s.e.huge = true;
    s.ask(&toks(2, 3000), &[]);
    assert_eq!(s.kept(), (0, 0));
}

#[test]
fn what_is_kept_goes_with_the_cache() {
    let mut s = Served::new(ROOM);
    let a = toks(1, 3000);
    let (reply, _) = s.ask(&a, &[]);
    s.ask(&toks(2, 3000), &[]);
    assert_eq!(s.kept().0, 1);
    // Another engine with the same model, as after an unload.
    let mut s = Served::new(ROOM);
    assert_eq!(s.ask(&cat(&[&a, &reply, &[1]]), &[]).1, 0);
}

/// Conversations that grow, fork, are cut short and change, in any order and with any budget: every reply is a fresh
/// engine's, with sampling too, and the budget holds after every request.
#[test]
fn any_order_gives_what_a_fresh_engine_gives() {
    let mut x = 12345u64;
    let mut dice = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) as usize % n
    };
    let mut fresh_engine = Probe::new();
    let (mut loads, mut most) = (0, 0);
    for round in 0..12u64 {
        let budget = [ROOM, 30_000, 60_000, 100_000][dice(4)];
        let mut s = Served::new(budget);
        let system = toks(1000 + round, 1 + dice(3000));
        let mut chats: Vec<Vec<i32>> = (0..4)
            .map(|i| cat(&[&system, &toks(round * 10 + i, 1 + dice(3000))]))
            .collect();
        for step in 0..40u64 {
            let i = dice(chats.len());
            let prompt = chats[i].clone();
            let points = [system.len(), prompt.len().saturating_sub(1 + dice(9))];
            let sampling = (dice(2) == 0).then_some(Sampling {
                temperature: 0.9,
                top_p: 0.95,
                top_k: 20,
                seed: step,
            });
            let r = GenRequest {
                max_new: 1 + dice(40),
                sampling,
                ..req(&prompt)
            };
            let go_on = &mut |_: &[i32]| ControlFlow::Continue(());
            let got = s.cache.generate(&mut s.e, &r, &points, go_on);
            let got = got.expect("a reply").out.tokens;
            let want = generate(&mut fresh_engine, &r, go_on)
                .expect("fresh")
                .tokens;
            assert_eq!(got, want, "round {round}, step {step}");
            if dice(4) > 0 {
                s.cache.finish(&mut s.e).expect("the end");
            }
            let (count, bytes) = s.kept();
            assert!(bytes <= budget, "{bytes} B of {budget}");
            most = most.max(count);
            let more = toks(step + 500, 1 + dice(300));
            match dice(6) {
                0 => chats[i].truncate((prompt.len() / 2).max(1)),
                1 => chats[i] = cat(&[&prompt, &more]),
                2 => {
                    let j = dice(chats.len());
                    chats[j] = cat(&[&prompt, &got, &more]);
                }
                _ => chats[i] = cat(&[&prompt, &got, &more]),
            }
            if chats[i].len() > MAX_SEQ - 100 {
                chats[i].truncate(system.len() + 1);
            }
        }
        loads += s.e.calls().get("kv_load").copied().unwrap_or(0);
    }
    assert!(loads > 50, "{loads} loads");
    assert!(most > 2, "{most} kept at once");
}

/// A single-message prompt whose only snapshot point is 0, or a prompt whose snapshot points end at the system
/// prompt, must still be kept when another conversation arrives.
#[test]
fn unusual_snap_points_do_not_hide_a_conversation_switch() {
    // snap_points = &[0]
    let mut s = Served::new(ROOM);
    let a = toks(1, 3000);
    let (reply_a, _) = s.ask(&a, &[0]);
    s.ask(&toks(2, 3000), &[0]);
    assert_eq!(s.kept().0, 1, "snap point 0 must not block saving");
    assert_eq!(s.ask(&cat(&[&a, &reply_a, &[1]]), &[0]).1, 3000 + NEW - 1);

    // snap_points = &[system] only (no generation prompt point at the end)
    let mut s = Served::new(ROOM);
    let system = toks(10, 1500);
    let a = cat(&[&system, &toks(11, 2000)]);
    let b = cat(&[&system, &toks(12, 2000)]);
    let (reply_a, _) = s.ask(&a, &[1500]);
    assert_eq!(s.ask(&b, &[1500]).1, 1500);
    assert_eq!(
        s.kept().0,
        1,
        "a different conversation sharing only the system prompt must save the first"
    );
    assert_eq!(
        s.ask(&cat(&[&a, &reply_a, &[1]]), &[1500]).1,
        3500 + NEW - 1
    );
}

/// A shorter prompt ending right on a valid snapshot forces a fresh prefill from an earlier slot (or 0), so the
/// conversation being wiped must be kept when it has 1,024 or more tokens past what is actually restored.
#[test]
fn prompt_ending_at_snapshot_boundary_still_keeps_overwritten_conversation() {
    let mut s = Served::new(ROOM);
    let system = toks(20, 2000);
    let a = cat(&[&system, &toks(21, 500)]);
    let (reply_a, _) = s.ask(&a, &[2000, a.len() - 4]);
    // Ending right at 2,000 cannot restore the 2,000 slot (must read >= 1 token), so all 2,515 tokens are wiped.
    assert_eq!(s.ask(&system, &[]).1, 0);
    assert_eq!(s.kept().0, 1);
    assert_eq!(
        s.ask(&cat(&[&a, &reply_a, &[1]]), &[2000]).1,
        a.len() + NEW - 1
    );
}

/// Direct `Kept::save` rejects out-of-range or zero positions and deduplicates repeated positions, and `Kept::load`
/// works even with a single snapshot slot.
#[test]
fn kept_save_validates_slots_and_load_fits_one_slot() {
    let mut e = Probe::new();
    let p = toks(30, 2000);
    e.prefill(&p, 0, &[Snap { pos: 1000, slot: 0 }], false)
        .unwrap();
    e.snapshot(1).unwrap();
    let mut kept = Kept::new(ROOM);

    for bad in [(0, 0), (1, 2001)] {
        let err = kept.save(&mut e, &p, &[bad], None).unwrap_err();
        assert_eq!(err.status, Status::Invalid, "{bad:?}");
    }
    // Duplicate positions are deduplicated and do not waste memory or slots.
    kept.save(&mut e, &p, &[(1, 2000), (1, 2000), (0, 1000)], None)
        .unwrap();
    assert_eq!(kept.count(), 1);
    let expected = 2000 * PER_TOKEN + 2 * SLOT;
    assert_eq!(kept.bytes(), expected);

    // Loading into a 1-slot engine restores the target position without error.
    let (id, pos) = kept.best(&cat(&[&p, &[1]])).unwrap();
    assert_eq!(pos, 2000);
    e.info.n_snapshot_slots = 1;
    let loaded = kept.load(&mut e, id).unwrap();
    assert_eq!(loaded.slots, [(0, 2000)]);

    // Device error from kv_bytes fails the request and clears the cache.
    let mut s = Served::new(ROOM);
    s.ask(&toks(40, 3000), &[]);
    s.e.fails = vec![("kv_bytes", Status::Device)];
    let err = s.try_ask(&toks(41, 3000), &[]).unwrap_err();
    assert!(matches!(err, RuntimeError::Engine(e) if e.status == Status::Device));
    assert!(s.cache.slot_lens().iter().all(Option::is_none));
}
