//! The prefix cache: the toy engine on any machine, and one test over the real Qwen3.8 vocabulary.

use std::ops::ControlFlow;
use std::path::Path;

use torsion_runtime::{
    CachedGen, GenOutput, GenRequest, PrefixCache, Reuse, RuntimeError, generate, snap_points,
};
use torsion_sys::engine::{Engine, NativeEngine, Snap, builtin_engines};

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

/// Qwen4 puts a tool result in its own `<|im_start|>tool` message, not in a `user` one. Such a
/// message is not a real user message, so the reply after the last real user message is still the
/// point, and the tool message itself is no snap point.
#[test]
fn snap_points_treat_a_tool_message_as_not_a_user_message() {
    const TOOL: i32 = 11;
    let user = [USER];
    let tool_user = [USER, NL, TOOL_RESPONSE];
    // system | user | assistant | tool | assistant | generation prompt
    let ids = [
        IM_START, 1, NL, 2, //  0: system
        IM_START, USER, NL, 3, //  4: user
        IM_START, 4, NL, 4, //  8: assistant (the reply after the last real user message)
        IM_START, TOOL, NL, 5, //  12: tool
        IM_START, 4, NL, 4, //  16: assistant
        IM_START, 4, NL, //  20: generation prompt
    ];
    assert_eq!(snap_points(&ids, IM_START, &user, &tool_user), [4, 8, 20]);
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
#[ignore = "needs TORSION_QWEN35_GGUF"]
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
        cache.committed(a, &reuse);
    }
    assert!(held(&cache).iter().all(|&l| l > 0));
}

/// `snap_points` matches ids where `serve.py` decodes text. They must pick the same points on
/// rendered chats, including tool-response turns, so check them against each other and against
/// the points Python computed (frozen in the tokenizer crate's `qwen35_render.json`).
#[test]
#[ignore = "needs TORSION_QWEN35_GGUF"]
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
    let frozen = read_json("../torsion-tokenizer/tests/data/qwen35_render.json");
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
