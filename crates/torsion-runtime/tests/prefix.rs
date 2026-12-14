//! The prefix cache: the toy engine on any machine, and one test over the real Qwen3.8 vocabulary.

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use torsion_gguf::GgufFile;
use torsion_runtime::{
    CachedGen, GenOutput, GenRequest, PrefixCache, Reuse, RuntimeError, generate, snap_points,
};
use torsion_sys::engine::{Engine, NativeEngine, Snap, builtin_engines};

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
    }
}

fn cached(
    cache: &mut PrefixCache,
    e: &mut NativeEngine,
    prompt: &[i32],
    pts: &[usize],
) -> CachedGen {
    cache
        .generate(e, &req(prompt, 16), pts, &mut |_| ControlFlow::Continue(()))
        .expect("generate through the cache")
}

/// The tokens a fresh engine generates for `prompt`, with no cache.
fn fresh(prompt: &[i32]) -> GenOutput {
    let mut e = toy();
    generate(&mut e, &req(prompt, 16), &mut |_| ControlFlow::Continue(())).expect("generate")
}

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
    assert_eq!(held(&cache), [10, 30]);

    // The follow-up repeats the first prompt and its reply, then adds more.
    let mut p2 = p1.clone();
    p2.extend(&r1.out.tokens);
    p2.extend(toks(2, 20));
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
    assert_eq!(held(&cache), [10, 30, 50]);

    // And again: the newest point wins.
    let mut p3 = p2.clone();
    p3.extend(&r2.out.tokens);
    p3.extend(toks(3, 8));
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
    assert_eq!(held(&cache), [10, 30]);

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
    cache.committed(&p1, &r1);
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
    cache.committed(&p2, &r2);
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
    cache.committed(&p3, &r3);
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

    let reuse = cache.plan(&p2, &[16, 48, 70]);
    assert_eq!(reuse.start, 48);
    let planned = GenRequest {
        reuse: Some(reuse.clone()),
        ..req(&p2, 24)
    };
    let got = generate(&mut e, &planned, &mut |_| ControlFlow::Continue(())).expect("generate");
    cache.committed(&p2, &reuse);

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
    assert_eq!(held(&cache), [10, 30]);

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
    assert_eq!(held(&cache), [10, 30]);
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
    assert_eq!(held(&cache), [10, 30]);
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
const USER: i32 = 7;
const NL: i32 = 8;
const TOOL_RESPONSE: i32 = 9;

#[test]
fn snap_points_pick_system_end_last_user_reply_and_generation_prompt() {
    let user = [USER];
    let tool_user = [USER, NL, TOOL_RESPONSE];
    // system | user | assistant | tool response (a "user" message) | assistant | generation prompt
    let ids = [
        IM_START,
        1,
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
    assert_eq!(snap_points(&ids, IM_START, &user, &tool_user), [5, 10, 23]);

    // No real user message: the first reply point is absent, the others stay.
    let tool_only = [
        IM_START,
        1,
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
    assert_eq!(snap_points(&tool_only, IM_START, &user, &tool_user), [3, 8]);
    // The last message is never the "last user message": its successor does not exist.
    let ends_user = [IM_START, 1, NL, IM_START, USER, NL, 3];
    assert_eq!(snap_points(&ends_user, IM_START, &user, &tool_user), [3]);
    // One message, or none.
    assert_eq!(
        snap_points(&[IM_START, 1, NL], IM_START, &user, &tool_user),
        [0]
    );
    assert_eq!(
        snap_points(&[1, 2, 3], IM_START, &user, &tool_user),
        Vec::<usize>::new()
    );
    // The head window is 4 ids: `user` must come first in it.
    let late = [IM_START, 1, NL, IM_START, 2, USER, 3, IM_START, 4];
    assert_eq!(snap_points(&late, IM_START, &user, &tool_user), [3, 7]);
}

// ---------------------------------------------------------------------------------------------
// The Qwen3.8 vocabulary

/// Token strings of the model's GGUF, to build prompts without the tokenizer (Task 6).
struct Vocab(HashMap<String, i32>);

impl Vocab {
    fn load() -> Self {
        let path = std::env::var_os("TORSION_QWEN35_GGUF")
            .map(PathBuf::from)
            .expect("set TORSION_QWEN35_GGUF to the Qwen3.8 9B GGUF (architecture qwen35)");
        let gguf = GgufFile::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let tokens = gguf
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .expect("the GGUF has tokenizer.ggml.tokens");
        Vocab(
            tokens
                .iter()
                .enumerate()
                .map(|(i, t)| (t.as_str().expect("token string").to_string(), i as i32))
                .collect(),
        )
    }

    /// The id of the token whose text is exactly `piece` (byte-level BPE: a space is `Ġ`, a
    /// newline `Ċ`).
    fn id(&self, piece: &str) -> i32 {
        *self
            .0
            .get(piece)
            .unwrap_or_else(|| panic!("no token {piece:?} in the vocabulary"))
    }

    /// Plain English words as one token each, the first without a leading space.
    fn words(&self, text: &str) -> Vec<i32> {
        text.split(' ')
            .enumerate()
            .map(|(i, w)| {
                self.id(&if i == 0 {
                    w.to_string()
                } else {
                    format!("Ġ{w}")
                })
            })
            .collect()
    }
}

enum Msg {
    User(&'static str),
    Assistant(&'static str),
    /// A tool result, which the template renders as a user message.
    Tool(&'static str),
}

/// Renders a chat the way the Qwen3.8 template does, as ids: assistant replies after the last user
/// message keep their (empty) think block, earlier ones lose it, and the generation prompt closes
/// the prompt.
fn render(v: &Vocab, system: &str, msgs: &[Msg]) -> Vec<i32> {
    let (im_start, im_end) = (v.id("<|im_start|>"), v.id("<|im_end|>"));
    let nl = v.id("Ċ");
    let (think, unthink, blank) = (v.id("<think>"), v.id("</think>"), v.id("ĊĊ"));
    let mut out = vec![im_start, v.id("system"), nl];
    out.extend(v.words(system));
    out.extend([im_end, nl]);
    let last_user = msgs.iter().rposition(|m| matches!(m, Msg::User(_)));
    for (i, m) in msgs.iter().enumerate() {
        match m {
            Msg::User(t) => {
                out.extend([im_start, v.id("user"), nl]);
                out.extend(v.words(t));
            }
            Msg::Tool(t) => {
                out.extend([im_start, v.id("user"), nl, v.id("<tool_response>"), nl]);
                out.extend(v.words(t));
                out.extend([nl, v.id("</tool_response>")]);
            }
            Msg::Assistant(t) => {
                out.extend([im_start, v.id("assistant"), nl]);
                if last_user.is_none_or(|l| i > l) {
                    out.extend([think, blank, unthink, blank]);
                }
                out.extend(v.words(t));
            }
        }
        out.extend([im_end, nl]);
    }
    out.extend([
        im_start,
        v.id("assistant"),
        nl,
        think,
        blank,
        unthink,
        blank,
    ]);
    out
}

fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Port of `test_prefix_cache_points_survive_followups`: every turn of an agent session must share,
/// with the next turn's prompt, at least the snapshot points the server takes, or the cache cannot
/// help. The prompts are built from vocabulary ids (see [`render`]) because the tokenizer and chat
/// template are not part of this crate yet.
#[test]
#[ignore = "needs TORSION_QWEN35_GGUF (reads only its vocabulary)"]
fn prefix_cache_points_survive_followups() {
    let v = Vocab::load();
    let im_start = v.id("<|im_start|>");
    let user = [v.id("user")];
    let tool_user = [v.id("user"), v.id("Ċ"), v.id("<tool_response>")];
    let system = "You are a coding agent";
    let msgs = [
        Msg::User("Fix the bug in the file"),
        Msg::Assistant("Let me look"),
        Msg::Tool("print the file"),
        Msg::Assistant("Let me change the line"),
        Msg::Tool("the line is changed"),
        Msg::Assistant("Fixed the missing line"),
        Msg::User("Thanks now add a test"),
    ];
    let ids: Vec<Vec<i32>> = [1, 3, 5, 7]
        .iter()
        .map(|&n| render(&v, system, &msgs[..n]))
        .collect();
    for a in &ids {
        assert_eq!(a[0], im_start);
    }
    let pts: Vec<Vec<usize>> = ids
        .iter()
        .map(|a| snap_points(a, im_start, &user, &tool_user))
        .collect();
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
        cache.committed(a, &reuse);
    }
    assert!(held(&cache).iter().all(|&l| l > 0));
}
