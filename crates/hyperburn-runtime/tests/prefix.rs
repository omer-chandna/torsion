//! The prefix cache: the toy engine on any machine, and one test over the real Qwen3.8 vocabulary.

use std::ops::ControlFlow;
use std::path::Path;

use hyperburn_runtime::{
    CachedGen, Finish, GenOutput, GenRequest, PrefixCache, Reuse, RuntimeError, generate,
    snap_points,
};
use hyperburn_sys::engine::{
    Engine, EngineError, ModelInfo, NativeEngine, Prefill, RoundIn, RoundOut, Sampling, Snap,
    builtin_engines,
};

mod common;

use common::{ModelText, read_json};
use serde_json::{Value, json};

const MAX_SEQ: usize = 4096;

fn toy() -> NativeEngine {
    builtin_engines()
        .into_iter()
        .find(|d| d.name() == "toy")
        .expect("toy engine is registered")
        .create(Path::new("toy.gguf"), MAX_SEQ, &[])
        .expect("toy engine creates")
}

fn cache_for(e: &NativeEngine) -> PrefixCache {
    PrefixCache::new(e.info().n_snapshot_slots)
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

fn req(prompt: &[i32], max_new: usize) -> GenRequest<'_> {
    GenRequest {
        prompt,
        max_new,
        stop: &[],
        reuse: None,
        sampling: None,
    }
}

fn cached(
    cache: &mut PrefixCache,
    e: &mut NativeEngine,
    prompt: &[i32],
    pts: &[usize],
) -> CachedGen {
    let got = cache
        .generate(e, &req(prompt, 16), pts, &mut |_| ControlFlow::Continue(()))
        .expect("generate through the cache");
    cache.finish(e).expect("the end of the reply");
    got
}

/// The tokens a fresh engine generates for `prompt`, with no cache.
fn fresh(prompt: &[i32]) -> GenOutput {
    let mut e = toy();
    generate(&mut e, &req(prompt, 16), &mut |_| ControlFlow::Continue(())).expect("generate")
}

/// What a generation of `tokens` after a prompt of `prompt` tokens reports when a stop token ended it.
fn ended(prompt: usize, tokens: &[i32]) -> GenOutput {
    GenOutput {
        tokens: tokens.to_vec(),
        finish: Finish::Stop,
        prompt_ms: 0.0,
        decode_ms: 0.0,
        stats: Default::default(),
        kept: (!tokens.is_empty()).then_some(prompt + tokens.len()),
    }
}

/// An engine that does nothing but take snapshots, for plans that none runs.
struct Saves;

impl Engine for Saves {
    fn info(&self) -> &ModelInfo {
        unimplemented!()
    }
    fn prefill(
        &mut self,
        _: &[i32],
        _: usize,
        _: &[Snap],
        _: bool,
    ) -> Result<Prefill, EngineError> {
        unimplemented!()
    }
    fn forward(&mut self, _: &[i32], _: usize) -> Result<Vec<i32>, EngineError> {
        unimplemented!()
    }
    fn round(&mut self, _: &RoundIn) -> Result<RoundOut, EngineError> {
        unimplemented!()
    }
    fn commit(&mut self, _: usize) -> Result<(), EngineError> {
        unimplemented!()
    }
    fn snapshot(&mut self, _: usize) -> Result<(), EngineError> {
        Ok(())
    }
    fn restore(&mut self, _: usize) -> Result<(), EngineError> {
        unimplemented!()
    }
    fn drop_slot(&mut self, _: usize) -> Result<(), EngineError> {
        unimplemented!()
    }
    fn profile(&mut self) -> Result<Vec<(f32, i32)>, EngineError> {
        unimplemented!()
    }
    fn set_sampling(&mut self, _: Option<Sampling>) -> Result<(), EngineError> {
        unimplemented!()
    }
}

/// The generation planned as `reuse` succeeded with `out`, and the state at its end is saved.
fn save(cache: &mut PrefixCache, ids: &[i32], reuse: &Reuse, out: &GenOutput) {
    cache.committed(ids, reuse, out);
    cache.finish(&mut Saves).expect("a snapshot");
}

/// The lengths of the prefixes the slots hold: the points of the prompts, and the end of the last reply.
fn held(cache: &PrefixCache) -> Vec<usize> {
    let mut v: Vec<usize> = cache.slot_lens().into_iter().flatten().collect();
    v.sort_unstable();
    v
}

#[test]
fn follow_up_reuses_longest_prefix() {
    let mut e = toy();
    let mut cache = cache_for(&e);
    let p1 = toks(1, 40);
    let r1 = cached(&mut cache, &mut e, &p1, &[10, 30]);
    assert_eq!(r1.cached_tokens, 0);
    assert_eq!(held(&cache), [10, 30, 40 + 15]);

    // The follow-up repeats the first prompt but not its reply, then adds more.
    let mut p2 = p1.clone();
    p2.extend(toks(2, 36));
    let pts2 = [10, 30, 50];

    let plan = cache.clone().plan(&p2, &pts2);
    assert_eq!(plan.start, 30, "the longest slot that starts the prompt");
    let slot30 = plan.restore.expect("a slot to restore");
    assert_eq!(cache.slot_lens()[slot30], Some(30));
    assert_eq!(
        plan.snaps.len(),
        1,
        "the points the cache holds are not taken again"
    );
    assert_eq!(plan.snaps[0].pos, 50);
    assert_ne!(plan.snaps[0].slot, slot30);

    let r2 = cached(&mut cache, &mut e, &p2, &pts2);
    assert_eq!(r2.cached_tokens, 30);
    assert_eq!(
        r2.out.tokens,
        fresh(&p2).tokens,
        "a restore equals a fresh run"
    );
    assert_eq!(held(&cache), [10, 30, 50, 76 + 15]);

    // And again: the newest point wins.
    let mut p3 = p2.clone();
    p3.extend(toks(3, 24));
    let r3 = cached(&mut cache, &mut e, &p3, &[10, 30, 50, 90]);
    assert_eq!(r3.cached_tokens, 50);
    assert_eq!(r3.out.tokens, fresh(&p3).tokens);
}

#[test]
fn divergent_prompt_starts_fresh() {
    let mut e = toy();
    let mut cache = cache_for(&e);
    let p1 = toks(1, 40);
    cached(&mut cache, &mut e, &p1, &[10, 30]);

    // Diverges before every slot: nothing to restore.
    let mut early = p1.clone();
    early[5] = (early[5] + 1) % 64;
    let plan = cache.clone().plan(&early, &[10, 30]);
    assert_eq!(plan.restore, None);
    assert_eq!(plan.start, 0);
    assert_eq!(
        plan.snaps.iter().map(|s| s.pos).collect::<Vec<_>>(),
        [10, 30]
    );
    let r = cached(&mut cache, &mut e, &early, &[10, 30]);
    assert_eq!(r.cached_tokens, 0);
    assert_eq!(r.out.tokens, fresh(&early).tokens);
    assert_eq!(held(&cache), [10, 30, 40 + 15]);

    // The old prompt's slots are gone and the new prompt's are in.
    let again = cached(&mut cache, &mut e, &early, &[10, 30]);
    assert_eq!(
        again.cached_tokens, 30,
        "the same prompt again restores its own slot"
    );
    let mut longer = early.clone();
    longer.extend(toks(4, 10));
    assert_eq!(
        cached(&mut cache, &mut e, &longer, &[10, 30]).cached_tokens,
        30
    );

    // Diverges after the first slot but before the second: the shorter slot serves it.
    let mut mid = longer.clone();
    mid[20] = (mid[20] + 1) % 64;
    let r = cached(&mut cache, &mut e, &mid, &[10, 30]);
    assert_eq!(r.cached_tokens, 10);
    assert_eq!(r.out.tokens, fresh(&mid).tokens);
}

#[test]
fn lru_evicts_oldest() {
    let mut cache = PrefixCache::new(3);
    let p1 = toks(7, 30);
    let r1 = cache.plan(&p1, &[3, 6, 9]);
    assert_eq!(r1.restore, None);
    assert_eq!(r1.snaps.len(), 3);
    save(&mut cache, &p1, &r1, &ended(p1.len(), &[]));
    assert_eq!(held(&cache), [3, 6, 9]);

    // Restores the 9-slot (now the newest) and has to evict for 12: slot 6 is the oldest that is
    // not in use.
    let mut p2 = p1.clone();
    p2.extend(toks(8, 10));
    let r2 = cache.plan(&p2, &[3, 12]);
    assert_eq!(r2.start, 9);
    assert_eq!(r2.snaps.len(), 1);
    let evicted = r2.snaps[0].slot;
    assert_eq!(
        cache.slot_lens()[evicted],
        None,
        "the slot is forgotten when it is overwritten"
    );
    save(&mut cache, &p2, &r2, &ended(p2.len(), &[]));
    assert_eq!(held(&cache), [3, 9, 12]);
    assert_eq!(
        r1.snaps.iter().find(|s| s.slot == evicted).map(|s| s.pos),
        Some(6)
    );

    // Now 3 is the least recently used.
    let mut p3 = p2.clone();
    p3.extend(toks(9, 10));
    let r3 = cache.plan(&p3, &[12, 15]);
    assert_eq!(r3.start, 12);
    let evicted = r3.snaps[0].slot;
    assert_eq!(
        r1.snaps.iter().find(|s| s.slot == evicted).map(|s| s.pos),
        Some(3)
    );
    save(&mut cache, &p3, &r3, &ended(p3.len(), &[]));
    assert_eq!(held(&cache), [9, 12, 15]);
}

/// The follow-up's tokens after a restore equal a fresh run's, step by step through the engine.
#[test]
fn toy_restore_equals_fresh() {
    let mut e = toy();
    let mut cache = cache_for(&e);
    let p1 = toks(11, 64);
    let r1 = cached(&mut cache, &mut e, &p1, &[16, 48]);
    let mut p2 = p1.clone();
    p2.extend(&r1.out.tokens);
    p2.extend(toks(12, 12));

    let reuse = cache.plan(&p2, &[16, 48, 70, 85]);
    assert_eq!(reuse.start, 64 + 15);
    assert_eq!(reuse.snaps.len(), 1);
    let planned = GenRequest {
        reuse: Some(reuse.clone()),
        ..req(&p2, 24)
    };
    let got = generate(&mut e, &planned, &mut |_| ControlFlow::Continue(())).expect("generate");
    save(&mut cache, &p2, &reuse, &got);

    let mut f = toy();
    let want = generate(&mut f, &req(&p2, 24), &mut |_| ControlFlow::Continue(())).expect("fresh");
    assert_eq!(got.tokens, want.tokens);
    assert_eq!(got.finish, want.finish);
}

#[test]
fn a_failed_generation_records_nothing() {
    let mut e = toy();
    let mut cache = cache_for(&e);
    let p1 = toks(1, 40);
    cached(&mut cache, &mut e, &p1, &[10, 30]);
    assert_eq!(held(&cache), [10, 30, 40 + 15]);

    // The engine refuses a token outside its vocabulary after the cache planned a restore: the
    // engine forgets its sequence, so the cache forgets everything.
    let mut bad = p1.clone();
    bad.extend(toks(5, 10));
    bad[45] = 99;
    let err = cache
        .generate(&mut e, &req(&bad, 8), &[10, 30, 45], &mut |_| {
            ControlFlow::Continue(())
        })
        .expect_err("token 99 is outside the toy vocabulary");
    assert!(matches!(err, RuntimeError::Engine(_)), "{err:?}");
    assert!(held(&cache).is_empty(), "{:?}", cache.slot_lens());
    // The next request runs fresh and is right.
    let r = cached(&mut cache, &mut e, &p1, &[10, 30]);
    assert_eq!(r.cached_tokens, 0);
    assert_eq!(r.out.tokens, fresh(&p1).tokens);
    assert_eq!(held(&cache), [10, 30, 40 + 15]);
}

#[test]
fn a_refused_request_leaves_the_cache_alone() {
    let mut e = toy();
    let mut cache = cache_for(&e);
    let p1 = toks(1, 40);
    cached(&mut cache, &mut e, &p1, &[10, 30]);
    let mut p2 = p1.clone();
    p2.extend(toks(2, 10));
    // Too long for the context: refused before the engine runs.
    let huge = GenRequest {
        max_new: MAX_SEQ,
        ..req(&p2, 1)
    };
    let err = cache
        .generate(&mut e, &huge, &[10, 30, 45], &mut |_| {
            ControlFlow::Continue(())
        })
        .expect_err("context length");
    assert!(matches!(err, RuntimeError::ContextLength { .. }), "{err:?}");
    assert_eq!(held(&cache), [10, 30, 40 + 15]);
    assert_eq!(cached(&mut cache, &mut e, &p2, &[10, 30]).cached_tokens, 30);

    // A request that carries its own reuse is not the cache's to plan.
    let own = GenRequest {
        reuse: Some(Reuse::default()),
        ..req(&p2, 4)
    };
    let err = cache
        .generate(&mut e, &own, &[], &mut |_| ControlFlow::Continue(()))
        .expect_err("own reuse");
    assert!(matches!(err, RuntimeError::Invalid(_)), "{err:?}");
}

/// An agent's tool loop needs four slots: those of the three points that `snap_points` gives, and the one it goes on
/// from. That is the end of the last reply if the client sent it back unchanged, and else the last of the points.
/// More find no longer prefix, fewer do (qwen4exp's default rests on this).
#[test]
fn four_slots_serve_an_agent() {
    const STEPS: usize = 6;
    type Same = fn(usize) -> bool;
    // The prefix that each request finds and the request's length, for three user messages with a tool loop after each.
    // same: whether the client sends the reply of a step back as it was, and not without its reasoning.
    // same_past: the template renders what came before a new user message as before (Qwen4), and not anew (Qwen3.8).
    let found = |slots: usize, same: Same, same_past: bool| {
        let mut cache = PrefixCache::new(slots);
        let system = 40;
        let mut ids = toks(1, system);
        let mut found = Vec::new();
        for turn in 0..3 {
            ids.extend(toks(10 + turn, 20));
            let after_user = ids.len();
            for step in 0..STEPS {
                let prompt = ids.len();
                let seed = 10 * turn + step as u64;
                ids.extend(toks(100 + seed, 3));
                let reuse = cache.plan(&ids, &[system, after_user, prompt]);
                let reply = toks(200 + seed, 15);
                save(&mut cache, &ids, &reuse, &ended(ids.len(), &reply));
                found.push((reuse.start, ids.len()));
                ids.extend(&reply[if same(step) { 0 } else { 9 }..]);
                ids.extend(toks(400 + seed, 5));
            }
            if !same_past {
                ids.truncate(after_user);
                ids.extend(toks(300 + turn, 50));
            }
        }
        found
    };
    let replies: [(&str, Same); 3] = [
        ("all the same", |_| true),
        ("all changed", |_| false),
        ("one changed", |step| step != 1),
    ];
    for (what, same) in replies {
        for same_past in [false, true] {
            let four = found(4, same, same_past);
            let case = format!("{what}, same past {same_past}: {four:?}");
            assert_eq!(four, found(16, same, same_past), "{case}");
            assert!(four[1..].iter().all(|&(start, _)| start > 0), "{case}");
            // In a tool loop a step reads what is new since the last reply, and that reply as well if it has changed.
            for (i, (start, len)) in four.iter().enumerate().filter(|(i, _)| i % STEPS != 0) {
                let new = if same(i % STEPS - 1) {
                    5 + 3
                } else {
                    3 + 6 + 5 + 3
                };
                assert_eq!(len - start, new, "step {i}, {case}");
            }
        }
    }
    let changed = replies[1].1;
    assert_ne!(found(3, changed, false), found(4, changed, false));
}

/// The state at the end of a reply takes a slot that holds nothing any more, else that of the last reply it goes on
/// from, else the one that was used longest ago, else the restored one. The slots of this request's points stay.
#[test]
fn the_end_of_a_reply_takes_a_slot_nothing_needs() {
    let mut cache = PrefixCache::new(4);
    let mut ids = toks(1, 30);
    let mut say = |cache: &mut PrefixCache, new: usize, points: &[usize]| {
        ids.extend(toks(2, new));
        let reuse = cache.plan(&ids, points);
        let before = cache.slot_lens();
        save(cache, &ids, &reuse, &ended(ids.len(), &toks(3, 10)));
        ids.extend(toks(3, 10));
        (reuse, before)
    };
    let (first, before) = say(&mut cache, 0, &[10, 20]);
    assert_eq!(before[first.end.expect("an empty slot")], None);
    assert_eq!(held(&cache), [10, 20, 40]);

    // One slot is empty. Then none is, and the reply gone on from gives its own.
    let (second, before) = say(&mut cache, 5, &[10, 20]);
    assert_eq!((second.start, second.restore), (40, first.end));
    assert_eq!(before[second.end.unwrap()], None);
    assert_eq!(held(&cache), [10, 20, 40, 55]);
    let (third, _) = say(&mut cache, 5, &[10, 20]);
    assert_eq!((third.start, third.end), (55, second.end));
    assert_eq!(held(&cache), [10, 20, 40, 70]);

    // A changed reply goes on from a point, whose slot stays. The replies that no longer match give theirs.
    let mut cache = PrefixCache::new(3);
    let p = toks(5, 60);
    let r = cache.plan(&p[..30], &[10, 20]);
    save(&mut cache, &p[..30], &r, &ended(30, &toks(6, 10)));
    let reply = r.end;
    let r = cache.plan(&p[..50], &[20]);
    assert_eq!((r.start, r.end), (20, reply));
    save(&mut cache, &p[..50], &r, &ended(50, &p[50..]));
    assert_eq!(held(&cache), [10, 20, 60]);

    // All are valid, and the restored one is a point: the one used longest ago goes, or else the restored one if this
    // request does not name it. If all are named, none does.
    let same = [&p[..], &toks(7, 1)].concat();
    let mut points = PrefixCache::new(3);
    let r = points.plan(&p, &[10, 20, 30]);
    assert_eq!(r.end, None, "the points come first");
    save(&mut points, &p, &r, &ended(60, &[]));
    let oldest = points.slot_lens().iter().position(|&n| n == Some(10));
    assert_eq!(points.clone().plan(&same, &[20]).end, oldest);
    let r = points.clone().plan(&same, &[10, 20]);
    assert_eq!((r.start, r.end), (30, r.restore));
    assert_eq!(points.clone().plan(&same, &[10, 20, 30]).end, None);

    // The same for a restored end of a reply: it stays if it is one of this request's points.
    let mut one = PrefixCache::new(1);
    let r = one.plan(&p[..30], &[]);
    save(&mut one, &p[..30], &r, &ended(30, &p[30..40]));
    let r = one.clone().plan(&p, &[]);
    assert_eq!((r.start, r.end), (40, Some(0)));
    assert_eq!(one.clone().plan(&p, &[40]).end, None);
}

/// A reply that starts with a stop token has no end worth keeping. The slot meant for it holds what it held: the end of
/// the last reply, or a point.
#[test]
fn an_empty_reply_leaves_the_restored_state() {
    for (points, holds) in [(&[][..], 40 + 15), (&[30][..], 30)] {
        let mut e = toy();
        let mut cache = PrefixCache::new(1);
        let first = toks(21, 40);
        let r = cached(&mut cache, &mut e, &first, points);
        assert_eq!(held(&cache), [holds]);
        let next = [&first[..], &r.out.tokens, &toks(22, 5)].concat();
        let want = fresh(&next).tokens;
        let stop = [want[0]];
        for _ in 0..2 {
            let req = GenRequest {
                stop: &stop,
                ..req(&next, 16)
            };
            let mut go = |_: &[i32]| ControlFlow::Continue(());
            let r = cache.generate(&mut e, &req, &[], &mut go).expect("stop");
            assert_eq!((r.out.tokens.len(), r.out.kept), (0, None));
            assert_eq!(r.cached_tokens, holds);
        }
        // With a reply its end takes the slot.
        let r = cached(&mut cache, &mut e, &next, &[]);
        assert_eq!((r.cached_tokens, r.out.tokens), (holds, want));
        assert_eq!(held(&cache), [next.len() + 15]);
    }
}

/// The follow-up's prompt is the last one, the reply, its stop token and what is new: only the last two are read.
#[test]
fn a_reply_that_comes_back_is_not_read_again() {
    let mut e = toy();
    let mut cache = PrefixCache::new(4);
    let p1 = toks(31, 50);
    let all = fresh(&p1).tokens;
    let at = (2..all.len())
        .rev()
        .find(|&j| !all[..j].contains(&all[j]))
        .expect("a token that comes once");
    let stop = [all[at]];
    let mut ask = |prompt: &[i32]| {
        let req = GenRequest {
            stop: &stop,
            ..req(prompt, 40)
        };
        let points = [10, prompt.len() - 3];
        cache
            .generate(&mut e, &req, &points, &mut |_| ControlFlow::Continue(()))
            .expect("generate")
    };
    let r1 = ask(&p1);
    assert_eq!(r1.out.tokens, all[..at]);
    let p2 = [&p1[..], &all[..=at], &toks(32, 5)].concat();
    let r2 = ask(&p2);
    assert_eq!(r2.cached_tokens, p1.len() + at);
    let whole = generate(
        &mut toy(),
        &GenRequest {
            stop: &stop,
            ..req(&p2, 40)
        },
        &mut |_| ControlFlow::Continue(()),
    )
    .expect("fresh");
    assert_eq!(r2.out.tokens, whole.tokens);
}

/// A client may drop the reasoning or rewrite the reply. The points inside the prompt still serve it.
#[test]
fn a_changed_reply_falls_back() {
    let mut e = toy();
    let mut cache = PrefixCache::new(4);
    let p1 = toks(41, 50);
    let reply = cached(&mut cache, &mut e, &p1, &[10, 47]).out.tokens;
    assert_eq!(held(&cache), [10, 47, 65]);
    let mut changed = reply.clone();
    changed[7] = (changed[7] + 1) % 64;
    for (reply, what) in [(&reply[6..], "cut"), (&changed[..], "rewritten")] {
        let p2 = [&p1[..], reply, &toks(42, 8)].concat();
        let r = cached(&mut cache, &mut e, &p2, &[10, 47]);
        assert_eq!(r.cached_tokens, 47, "{what}");
        assert_eq!(r.out.tokens, fresh(&p2).tokens, "{what}");
        assert_eq!(held(&cache), [10, 47, p2.len() + 15], "{what}");
    }
}

#[test]
fn plan_skips_points_it_cannot_use() {
    let mut cache = PrefixCache::new(4);
    let p = toks(3, 20);
    // 0 and 20 (the end) and 99 are outside (0, n); 5 is repeated.
    let r = cache.plan(&p, &[0, 5, 5, 20, 99, 12]);
    assert_eq!(r.snaps.iter().map(|s| s.pos).collect::<Vec<_>>(), [5, 12]);
    let slots: Vec<usize> = r.snaps.iter().map(|s| s.slot).collect();
    assert_ne!(slots[0], slots[1]);
    // More points than slots: the extra points are dropped.
    let mut small = PrefixCache::new(2);
    let r = small.plan(&p, &[3, 6, 9]);
    assert_eq!(r.snaps.len(), 2);
    assert_eq!(PrefixCache::new(0).plan(&p, &[3]).snaps, Vec::<Snap>::new());
}

// ---------------------------------------------------------------------------------------------
// snap_points

const IM_START: i32 = 100;
const SYSTEM: i32 = 1;
const USER: i32 = 7;
const NL: i32 = 8;
const TOOL_RESPONSE: i32 = 9;

#[test]
fn snap_points_pick_system_end_last_user_reply_and_generation_prompt() {
    let system = [SYSTEM];
    let user = [USER];
    let tool_user = [USER, NL, TOOL_RESPONSE];
    // system | user | assistant | tool response (a "user" message) | assistant | generation prompt
    let ids = [
        IM_START,
        SYSTEM,
        NL,
        2,
        2, //  0: system
        IM_START,
        USER,
        NL,
        3,
        3, //  5: user
        IM_START,
        4,
        NL,
        4, //  10: assistant
        IM_START,
        USER,
        NL,
        TOOL_RESPONSE,
        5, //  14: tool response
        IM_START,
        4,
        NL,
        4, //  19: assistant
        IM_START,
        4,
        NL, //  23: generation prompt
    ];
    assert_eq!(
        snap_points(&ids, IM_START, &system, &user, &tool_user),
        [5, 10, 23]
    );

    // No real user message: the first reply point is absent, the others stay.
    let tool_only = [
        IM_START,
        SYSTEM,
        NL,
        IM_START,
        USER,
        NL,
        TOOL_RESPONSE,
        5,
        IM_START,
        4,
        NL,
    ];
    assert_eq!(
        snap_points(&tool_only, IM_START, &system, &user, &tool_user),
        [3, 8]
    );
    // The last message is never the "last user message": its successor does not exist.
    let ends_user = [IM_START, SYSTEM, NL, IM_START, USER, NL, 3];
    assert_eq!(
        snap_points(&ends_user, IM_START, &system, &user, &tool_user),
        [3]
    );
    // One message, or none.
    assert_eq!(
        snap_points(
            &[IM_START, SYSTEM, NL],
            IM_START,
            &system,
            &user,
            &tool_user
        ),
        [0]
    );
    assert_eq!(
        snap_points(&[1, 2, 3], IM_START, &system, &user, &tool_user),
        Vec::<usize>::new()
    );
    // The head window is 4 ids: `user` must come first in it.
    let late = [IM_START, SYSTEM, NL, IM_START, 2, USER, 3, IM_START, 4];
    assert_eq!(
        snap_points(&late, IM_START, &system, &user, &tool_user),
        [3, 7]
    );
}

/// Qwen4 puts its tools into a system message of its own, before the conversation's. The system prompt ends after both:
/// a point between them would have another conversation read its instructions again.
#[test]
fn a_system_prompt_of_two_messages_ends_after_the_second() {
    let (system, user, tool_user) = ([SYSTEM], [USER], [USER, NL, TOOL_RESPONSE]);
    let ids = [
        IM_START, SYSTEM, NL, 5, //  0: system, the tools
        IM_START, SYSTEM, NL, 6, //  4: system, the instructions
        IM_START, USER, NL, 3, //  8: user
        IM_START, 4, NL, 4, // 12: assistant
        IM_START, USER, NL, 3, // 16: user
        IM_START, 4, NL, // 20: generation prompt
    ];
    let points = |ids: &[i32]| snap_points(ids, IM_START, &system, &user, &tool_user);
    assert_eq!(points(&ids), [8, 20]);
    assert_eq!(points(&ids[..15]), [8, 12]);
    // Without any system message the point stays where the first reply begins, in longer conversations too.
    assert_eq!(points(&ids[8..]), [4, 12]);
    // Two system messages followed by a tool response or assistant message (no real user message).
    let no_user = [
        IM_START,
        SYSTEM,
        NL,
        5, //  0: system, tools
        IM_START,
        SYSTEM,
        NL,
        6, //  4: system, instructions
        IM_START,
        USER,
        NL,
        TOOL_RESPONSE,
        5, //  8: tool response
        IM_START,
        4,
        NL, // 13: generation prompt
    ];
    assert_eq!(points(&no_user), [8, 13]);
    let sys_then_asst = [
        IM_START, SYSTEM, NL, 5, //  0: system
        IM_START, 4, NL, 4, //  4: assistant
        IM_START, USER, NL, 3, //  8: user
        IM_START, 4, NL, // 12: generation prompt
    ];
    assert_eq!(points(&sys_then_asst), [4, 12]);
    // Opening with a tool_user (no system prompt) followed by assistant and later user keeps starts[1].
    let tool_first = [
        IM_START,
        USER,
        NL,
        TOOL_RESPONSE,
        5, //  0: tool response
        IM_START,
        4,
        NL,
        4, //  5: assistant
        IM_START,
        USER,
        NL,
        3, //  9: user
        IM_START,
        4,
        NL, // 13: generation prompt
    ];
    assert_eq!(points(&tool_first), [5, 13]);
}

/// Qwen4 puts a tool result in its own `<|im_start|>tool` message, not in a `user` one. Such a
/// message is not a real user message, so the reply after the last real user message is still the
/// point, and the tool message itself is no snap point.
#[test]
fn snap_points_treat_a_tool_message_as_not_a_user_message() {
    const TOOL: i32 = 11;
    let system = [SYSTEM];
    let user = [USER];
    let tool_user = [USER, NL, TOOL_RESPONSE];
    // system | user | assistant | tool | assistant | generation prompt
    let ids = [
        IM_START, SYSTEM, NL, 2, //  0: system
        IM_START, USER, NL, 3, //  4: user
        IM_START, 4, NL, 4, //  8: assistant (the reply after the last real user message)
        IM_START, TOOL, NL, 5, //  12: tool
        IM_START, 4, NL, 4, //  16: assistant
        IM_START, 4, NL, //  20: generation prompt
    ];
    assert_eq!(
        snap_points(&ids, IM_START, &system, &user, &tool_user),
        [4, 8, 20]
    );
}

// ---------------------------------------------------------------------------------------------
// The Qwen3.8 tokenizer and chat template

fn tools() -> Vec<Value> {
    vec![
        json!({"type": "function", "function": {
            "name": "read", "description": "Read a file",
            "parameters": {"type": "object", "properties": {
                "filePath": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "integer"}},
                "required": ["filePath"]}}}),
        json!({"type": "function", "function": {
            "name": "edit", "description": "Edit a file",
            "parameters": {"type": "object", "properties": {
                "filePath": {"type": "string"}, "oldString": {"type": "string"},
                "newString": {"type": "string"}, "replaceAll": {"type": "boolean"}}}}}),
        json!({"type": "function", "function": {
            "name": "todowrite", "description": "Write todos",
            "parameters": {"type": "object", "properties": {
                "todos": {"type": "array", "items": {"type": "object"}}}}}}),
    ]
}

/// The agent session of `test_serve.py`'s `_conv()`.
fn conversation() -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "You are opencode, a coding agent."}),
        json!({"role": "system", "content": "Working directory: C:/proj"}),
        json!({"role": "user", "content": [{"type": "text", "text": "Fix the bug in main.py"}]}),
        json!({"role": "assistant", "content": "Let me look.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read",
                "arguments": json!({"filePath": "main.py"}).to_string()}}]}),
        json!({"role": "tool", "tool_call_id": "c1", "content": "print('hi'\n"}),
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "edit",
                "arguments": json!({"filePath": "main.py", "oldString": "print('hi'",
                    "newString": "print('hi')"}).to_string()}}]}),
        json!({"role": "tool", "tool_call_id": "c2", "content": "ok"}),
        json!({"role": "assistant", "content": "Fixed the missing parenthesis."}),
        json!({"role": "user", "content": "Thanks, now add a test."}),
    ]
}

fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Port of `test_prefix_cache_points_survive_followups`: every turn of an agent session must share,
/// with the next turn's prompt, at least the snapshot points the server takes, or the cache cannot
/// help. The prompts are rendered by the model's chat template, with a TOOLS block in the system
/// prompt.
#[test]
#[ignore = "needs HYPERBURN_QWEN35_GGUF"]
fn prefix_cache_points_survive_followups() {
    let m = ModelText::load();
    let tools = tools();
    let conv = conversation();
    // The system messages plus the first 1, 3, 5 and 7 chat messages.
    let ids: Vec<Vec<i32>> = [3, 5, 7, 9]
        .iter()
        .map(|&n| m.render(&conv[..n], Some(&tools)))
        .collect();
    let im_start = m.im_start;
    for a in &ids {
        assert_eq!(a[0], im_start);
    }
    let pts: Vec<Vec<usize>> = ids.iter().map(|a| m.points(a)).collect();
    for ((a, b), p) in ids.iter().zip(ids.iter().skip(1)).zip(&pts) {
        let common = common_prefix(a, b);
        assert!(
            p.iter().any(|&x| x <= common),
            "points {p:?}, common prefix {common}"
        );
    }
    // Within the tool loop (no new user message) the newest point is reusable.
    let common = common_prefix(&ids[1], &ids[2]);
    assert!(
        *pts[1].iter().max().unwrap() <= common,
        "{:?} {common}",
        pts[1]
    );
    // After the new user message, the reply-after-last-user point of the previous turn still
    // matches.
    let common = common_prefix(&ids[2], &ids[3]);
    let mut p = pts[2].clone();
    p.sort_unstable();
    assert!(p[p.len() - 2] <= common, "{p:?} {common}");
    // The points are im_starts, and distinct turns give the cache real work to do.
    for (a, p) in ids.iter().zip(&pts) {
        assert!(p.iter().all(|&x| a[x] == im_start), "{p:?}");
    }

    // Through the cache: each turn restores a slot, and a follow-up never restores one that does
    // not start its prompt.
    let mut cache = PrefixCache::new(4);
    for (a, p) in ids.iter().zip(&pts) {
        let reuse = cache.plan(a, p);
        assert!(reuse.start < a.len());
        if let Some(slot) = reuse.restore {
            assert!(cache.slot_lens()[slot] == Some(reuse.start));
        }
        save(&mut cache, a, &reuse, &ended(a.len(), &[]));
    }
    assert!(held(&cache).iter().all(|&l| l > 0));
}

/// `snap_points` matches ids where `serve.py` decodes text. They must pick the same points on
/// rendered chats, including tool-response turns, so check them against each other and against
/// the points Python computed (frozen in the tokenizer crate's `qwen35_render.json`).
#[test]
#[ignore = "needs HYPERBURN_QWEN35_GGUF"]
fn snap_points_by_ids_equal_snap_points_by_text() {
    let m = ModelText::load();
    // The standalone encodings match the tokens inside a rendered prompt.
    let tools = tools();
    let ids = m.render(&conversation()[..5], Some(&tools));
    let starts: Vec<usize> = (0..ids.len()).filter(|&i| ids[i] == m.im_start).collect();
    let after = |j: usize| &ids[starts[j] + 1..];
    assert!(
        after(1).starts_with(&m.user),
        "the user message starts with the `user` ids"
    );
    assert!(
        after(3).starts_with(&m.tool_user),
        "the tool response turn starts with the `user\n<tool_response>` ids: {:?} vs {:?}",
        &after(3)[..m.tool_user.len()],
        m.tool_user
    );
    println!("user = {:?}, tool_user = {:?}", m.user, m.tool_user);

    let mut checked = 0;
    let frozen = read_json("../hyperburn-tokenizer/tests/data/qwen35_render.json");
    for case in frozen["cases"].as_array().unwrap() {
        let messages = case["messages"].as_array().unwrap();
        let tools = case["tools"].as_array();
        let ids = m.render(messages, tools.map(Vec::as_slice));
        let want: Vec<usize> = case["snap_points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_u64().unwrap() as usize)
            .collect();
        let name = case["name"].as_str().unwrap();
        assert_eq!(m.points_by_text(&ids), want, "text rule on {name}");
        assert_eq!(m.points(&ids), want, "id rule on {name}");
        checked += 1;
    }
    // The agent session at every length, with and without tools.
    let conv = conversation();
    for n in 3..=conv.len() {
        for t in [None, Some(&tools[..])] {
            let ids = m.render(&conv[..n], t);
            assert_eq!(m.points(&ids), m.points_by_text(&ids), "{n} messages");
            checked += 1;
        }
    }
    println!("{checked} rendered chats agree");
}
