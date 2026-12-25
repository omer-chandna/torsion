//! GPU tests of the runtime on the `qwen35` / `cuda` engine, against the reference frozen from
//! qwen-coder-kernel in `bench/data/qwen38_9b_reference.json`.
//!
//! Ignored by default: they need an NVIDIA GPU (sm_80 or newer), a `cuda` build, and the Qwen3.8 9B
//! GGUF named by `TORSION_QWEN35_GGUF`. Run them in a release build (the speed test measures):
//! `cargo test -p torsion-runtime --features cuda --release -- --ignored`.
//!
//! Every test holds `GPU` while it runs: cargo runs tests on parallel threads, and two 9B instances
//! do not fit in 8 GB.
#![cfg(feature = "cuda")]

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

mod common;

use common::{ModelText, read_json};
use serde_json::json;
use torsion_runtime::policy::DRAFT_VOCAB;
use torsion_runtime::{
    Finish, GenOutput, GenRequest, PrefixCache, RuntimeError, generate, greedy_reference,
};
use torsion_sys::engine::{Engine, EngineDesc, NativeEngine, Prefill};
use torsion_sys::plugin::CudaPlugin;

/// The context qwen-coder-kernel's speed baseline ran at (`decode_bench.py --ctx 32768`).
const MAX_SEQ: usize = 32768;

/// qwen-coder-kernel's decode tok/s per task, measured on this machine on 2026-12-14
/// (`decode_bench.py --ctx 32768`), and their geometric mean.
const QCK_TPS: [(&str, f64); 6] = [
    ("write tests", 97.4),
    ("refactor", 350.3),
    ("explain", 106.6),
    ("add comments", 206.9),
    ("implement", 115.7),
    ("to python", 111.4),
];
const QCK_GEOMEAN_TPS: f64 = 146.0;
/// A coarse guard: Task 10's interleaved run is the real gate.
const SPEED_FLOOR: f64 = 0.97;

static GPU: Mutex<()> = Mutex::new(());

fn gpu() -> MutexGuard<'static, ()> {
    // A failed test must not poison the lock for the others.
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn model_path() -> PathBuf {
    std::env::var_os("TORSION_QWEN35_GGUF")
        .map(PathBuf::from)
        .expect("set TORSION_QWEN35_GGUF to the Qwen3.8 9B GGUF (architecture qwen35)")
}

fn qwen35() -> EngineDesc {
    let plugin = CudaPlugin::load().expect("torsion_cuda plugin loads");
    plugin
        .engines()
        .into_iter()
        .find(|d| d.name() == "qwen35")
        .expect("the CUDA plugin lists the qwen35 engine")
}

/// An engine with the default tunables, as qwen-coder-kernel's benchmark ran.
fn create() -> NativeEngine {
    create_with(MAX_SEQ)
}

fn create_with(max_seq: usize) -> NativeEngine {
    let desc = qwen35();
    let draft_vocab = desc
        .tunables()
        .into_iter()
        .find(|t| t.name == "draft_vocab")
        .expect("qwen35 has a draft_vocab tunable");
    assert_eq!(draft_vocab.default, DRAFT_VOCAB, "the policy's draft vocab");
    desc.create(&model_path(), max_seq, &[])
        .expect("qwen35 engine creates")
}

struct Task {
    name: String,
    prompt: Vec<i32>,
    greedy: Vec<i32>,
}

fn ids(v: &serde_json::Value) -> Vec<i32> {
    v.as_array()
        .expect("token array")
        .iter()
        .map(|t| i32::try_from(t.as_i64().expect("token id")).expect("token id fits i32"))
        .collect()
}

fn tasks() -> Vec<Task> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen38_9b_reference.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&text).expect("reference is JSON");
    let tasks: Vec<Task> = v["tasks"]
        .as_array()
        .expect("tasks")
        .iter()
        .map(|t| Task {
            name: t["name"].as_str().expect("task name").to_string(),
            prompt: ids(&t["prompt_ids"]),
            greedy: ids(&t["greedy_tokens"]),
        })
        .collect();
    assert_eq!(tasks.len(), 6, "six coding tasks");
    assert!(tasks.iter().all(|t| t.greedy.len() == 256));
    tasks
}

fn run(e: &mut NativeEngine, prompt: &[i32], max_new: usize) -> GenOutput {
    let req = GenRequest {
        prompt,
        max_new,
        stop: &[],
        reuse: None,
    };
    generate(e, &req, &mut |_| ControlFlow::Continue(())).expect("generate")
}

/// Decode tok/s as qwen-coder-kernel reports it: tokens after the first, over the decode time.
fn decode_tps(out: &GenOutput) -> f64 {
    (out.tokens.len() - 1) as f64 * 1000.0 / out.decode_ms
}

#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn spec_matches_reference_tokens() {
    let _gpu = gpu();
    let mut e = create();
    for task in tasks() {
        let out = run(&mut e, &task.prompt, task.greedy.len());
        assert_eq!(out.finish, Finish::Length, "task {}", task.name);
        let mismatch = out
            .tokens
            .iter()
            .zip(&task.greedy)
            .position(|(a, b)| a != b);
        assert_eq!(
            mismatch, None,
            "task {}: speculative tokens differ from the greedy reference",
            task.name
        );
        assert_eq!(out.tokens.len(), task.greedy.len(), "task {}", task.name);
        println!("{:12} {:?}", task.name, out.stats);
    }
}

/// The prompt plus `max_new` may fill the context exactly (the last token is never fed back), and
/// one more token is refused before the engine runs. qwen-coder-kernel kept 12 positions spare;
/// the runtime clamps every round to the tokens left, so the engine's own round bound holds.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn fills_the_context_exactly() {
    let _gpu = gpu();
    let tasks = tasks();
    let task = tasks
        .iter()
        .find(|t| t.name == "refactor")
        .expect("task refactor");
    let max_new = 100;
    let max_seq = task.prompt.len() + max_new;
    let mut e = create_with(max_seq);
    let out = run(&mut e, &task.prompt, max_new);
    assert_eq!(out.finish, Finish::Length);
    assert_eq!(out.tokens, task.greedy[..max_new]);
    let req = GenRequest {
        prompt: &task.prompt,
        max_new: max_new + 1,
        stop: &[],
        reuse: None,
    };
    let err = generate(&mut e, &req, &mut |_| ControlFlow::Continue(()));
    assert_eq!(
        err,
        Err(RuntimeError::ContextLength {
            prompt: task.prompt.len(),
            max_new: max_new + 1,
            max_seq
        })
    );
}

/// Mirrors `decode_bench.py`: per task a warm-up on the first 64 prompt tokens, then the best of two
/// 256-token runs.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn decode_speed_close_to_qck() {
    let _gpu = gpu();
    let mut e = create();
    let mut log_sum = 0.0;
    let tasks = tasks();
    for task in &tasks {
        run(&mut e, &task.prompt[..64], 8);
        let runs: Vec<GenOutput> = (0..2)
            .map(|_| run(&mut e, &task.prompt, task.greedy.len()))
            .collect();
        let best = runs
            .iter()
            .max_by(|a, b| decode_tps(a).total_cmp(&decode_tps(b)))
            .expect("two runs");
        let tps = decode_tps(best);
        let qck = QCK_TPS
            .iter()
            .find(|(name, _)| *name == task.name)
            .map(|(_, t)| *t)
            .expect("a qwen-coder-kernel figure for every task");
        let s = best.stats;
        println!(
            "{:12} {:5} tok | decode {:6.1} tok/s ({}) | qck {:6.1} ({:+5.1}%) | mean_draft {:.2} \
             tokens/round {:.2} acceptance {:.3} | lookup {} rounds, {}/{} accepted | gate {} \
             ({} rejected) | prefill {:.0} ms",
            task.name,
            task.prompt.len(),
            tps,
            runs.iter()
                .map(|r| format!("{:.1}", decode_tps(r)))
                .collect::<Vec<_>>()
                .join(" / "),
            qck,
            (tps / qck - 1.0) * 100.0,
            s.mean_draft,
            s.tokens_per_round,
            s.acceptance,
            s.lookup_rounds,
            s.lookup_accepted,
            s.lookup_drafted,
            s.gate_rounds,
            s.gate_rejects,
            best.prompt_ms,
        );
        log_sum += tps.ln();
    }
    let geomean = (log_sum / tasks.len() as f64).exp();
    let floor = SPEED_FLOOR * QCK_GEOMEAN_TPS;
    println!(
        "geomean {geomean:.1} tok/s (qck {QCK_GEOMEAN_TPS}, floor {floor:.1}): {:+.1}%",
        (geomean / QCK_GEOMEAN_TPS - 1.0) * 100.0
    );
    assert!(
        geomean >= floor,
        "decode geomean {geomean:.1} tok/s is below {floor:.1} ({SPEED_FLOOR} x {QCK_GEOMEAN_TPS})"
    );
}

// ---------------------------------------------------------------------------------------------
// Prefix cache

/// A two-turn chat rendered by the model's chat template: task `refactor`'s prompt (which must equal
/// the reference ids), the reference reply to it, and a short follow-up. The template renders the
/// reply without its (empty) think block once a user message follows it.
struct Chat {
    model: ModelText,
    turn1: Vec<i32>,
    turn2: Vec<i32>,
}

fn chat() -> Chat {
    let tasks = tasks();
    let task = tasks
        .iter()
        .find(|t| t.name == "refactor")
        .expect("task refactor");
    let model = ModelText::load();
    let prompts = read_json("../../bench/data/coding_prompts.json");
    let mut messages = prompts["tasks"]
        .as_array()
        .expect("tasks")
        .iter()
        .find(|t| t["name"] == "refactor")
        .expect("prompts for task refactor")["messages"]
        .as_array()
        .expect("messages")
        .clone();
    let turn1 = model.render(&messages, None);
    assert_eq!(turn1, task.prompt, "the template renders the reference ids");
    messages.push(json!({"role": "assistant", "content": model.tok.decode(&task.greedy)}));
    messages.push(json!({"role": "user", "content": "Thanks, now add a test."}));
    let turn2 = model.render(&messages, None);
    Chat {
        model,
        turn1,
        turn2,
    }
}

fn points(c: &Chat, ids: &[i32]) -> Vec<usize> {
    c.model.points(ids)
}

/// Plans, restores and prefills `ids` by hand (what `generate` does up to the first token), with
/// the logits.
fn prefill_cached(
    e: &mut NativeEngine,
    cache: &mut PrefixCache,
    ids: &[i32],
    pts: &[usize],
) -> (usize, Prefill) {
    let reuse = cache.plan(ids, pts);
    if let Some(slot) = reuse.restore {
        e.restore(slot).expect("restore");
    }
    let p = e
        .prefill(ids, reuse.start, &reuse.snaps, true)
        .expect("prefill");
    cache.committed(ids, &reuse);
    (reuse.start, p)
}

/// What the two-turn chat produces on one engine: the second turn's first-token logits and its
/// tokens, through the cache and from the start.
struct Turn2 {
    start: usize,
    logits: Vec<f32>,
    first: i32,
    tokens: Vec<i32>,
}

/// `with_cache`: turn 1 runs first and the second turn restores its snapshot. Without it the
/// second turn runs on an empty cache, taking snapshots at `pts` (so the prefill splits at the same
/// places as the first run's two turns did).
fn two_turns(e: &mut NativeEngine, c: &Chat, pts: &[usize], with_cache: bool, n: usize) -> Turn2 {
    let slots = e.info().n_snapshot_slots;
    // A cache holding turn 1's snapshots (or nothing), on an engine that just ran turn 1.
    let primed = |e: &mut NativeEngine| {
        let mut cache = PrefixCache::new(slots);
        if with_cache {
            let r = cache
                .generate(e, &req(&c.turn1, 8), &points(c, &c.turn1), &mut |_| {
                    ControlFlow::Continue(())
                })
                .expect("turn 1");
            assert_eq!(r.cached_tokens, 0);
        }
        cache
    };
    let mut cache = primed(e);
    let (start, p) = prefill_cached(e, &mut cache, &c.turn2, pts);
    // The tokens: the same two turns again, through `generate`.
    let mut cache = primed(e);
    let r = cache
        .generate(
            e,
            &req(&c.turn2, n),
            pts,
            &mut |_| ControlFlow::Continue(()),
        )
        .expect("turn 2");
    assert_eq!(r.cached_tokens, start);
    assert_eq!(r.out.tokens[0], p.first);
    Turn2 {
        start,
        logits: p.logits.expect("logits"),
        first: p.first,
        tokens: r.out.tokens,
    }
}

fn req(prompt: &[i32], max_new: usize) -> GenRequest<'_> {
    GenRequest {
        prompt,
        max_new,
        stop: &[],
        reuse: None,
    }
}

fn first_diff<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// Asserts that a request served from a restored prefix gave the same bits as the same request on
/// a pristine engine: the first-token logits bitwise, and the tokens.
fn assert_restore_equals_fresh(what: &str, reused: &Turn2, fresh: &Turn2, n_ids: usize) {
    println!(
        "{what}: {n_ids} ids, restored at {} (remainder {})",
        reused.start,
        n_ids - reused.start
    );
    assert!(reused.start > 0, "{what}: the request restored a slot");
    assert_eq!(fresh.start, 0, "{what}: the pristine engine ran from 0");
    let logit_diff = first_diff(
        &reused
            .logits
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        &fresh.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    );
    let max_abs = reused
        .logits
        .iter()
        .zip(&fresh.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "{what}: first token {} vs {}; first differing logit {:?}, max |diff| {}",
        reused.first, fresh.first, logit_diff, max_abs
    );
    let tok_diff = first_diff(&reused.tokens, &fresh.tokens);
    println!(
        "{what}: first differing token {tok_diff:?} of {}",
        fresh.tokens.len()
    );
    assert_eq!(
        logit_diff, None,
        "{what}: first-token logits differ bitwise"
    );
    assert_eq!(tok_diff, None, "{what}: the tokens differ");
    assert_eq!(reused.tokens.len(), fresh.tokens.len(), "{what}");
}

/// A restored prefix plus the suffix prefill gives the same bits as one pass over the whole
/// prompt, which the batched prefill puts at risk: it chooses its GEMM kernels by chunk length. The
/// baseline is truly fresh: a new engine and a new cache fed only turn 2's ids, so it splits at
/// turn 2's own snapshot points, not at the ones turn 1 added. Compares the first-token logits bitwise and the tokens.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn prefix_restore_equals_fresh() {
    let _gpu = gpu();
    let c = chat();
    let (p1, p2) = (points(&c, &c.turn1), points(&c, &c.turn2));
    let n = 128;
    let reused = {
        let mut e = create();
        two_turns(&mut e, &c, &p2, true, n)
    };
    let fresh = {
        let mut e = create();
        two_turns(&mut e, &c, &p2, false, n)
    };
    println!(
        "turn 1 {} ids, turn 2 {} ids; points {:?} then {:?}",
        c.turn1.len(),
        c.turn2.len(),
        p1,
        p2,
    );
    assert_restore_equals_fresh("full reply", &reused, &fresh, c.turn2.len());
}

/// What one request gives through a prefix cache on `e`, after the `history` prompts ran on the
/// same engine through the same cache (8 tokens each): the first-token logits of a hand-run
/// prefill, and `n` tokens through `PrefixCache::generate`. Each run replays the history on a new
/// cache, so both see the same slots.
fn through_cache(
    e: &mut NativeEngine,
    model: &ModelText,
    history: &[&[i32]],
    ids: &[i32],
    n: usize,
) -> Turn2 {
    let slots = e.info().n_snapshot_slots;
    let primed = |e: &mut NativeEngine| {
        let mut cache = PrefixCache::new(slots);
        for h in history {
            cache
                .generate(e, &req(h, 8), &model.points(h), &mut |_| {
                    ControlFlow::Continue(())
                })
                .expect("an earlier request");
        }
        cache
    };
    let pts = model.points(ids);
    let mut cache = primed(e);
    let (start, p) = prefill_cached(e, &mut cache, ids, &pts);
    let mut cache = primed(e);
    let r = cache
        .generate(e, &req(ids, n), &pts, &mut |_| ControlFlow::Continue(()))
        .expect("the request");
    assert_eq!(r.cached_tokens, start);
    assert_eq!(r.out.tokens[0], p.first);
    Turn2 {
        start,
        logits: p.logits.expect("logits"),
        first: p.first,
        tokens: r.out.tokens,
    }
}

/// `ids` after `history` on one engine, then `ids` alone on a pristine engine (a new `create`).
fn restored_and_fresh(
    model: &ModelText,
    history: &[&[i32]],
    ids: &[i32],
    n: usize,
) -> (Turn2, Turn2) {
    let reused = {
        let mut e = create();
        through_cache(&mut e, model, history, ids, n)
    };
    let fresh = {
        let mut e = create();
        through_cache(&mut e, model, &[], ids, n)
    };
    (reused, fresh)
}

/// The messages of one coding task in `bench/data/coding_prompts.json`.
fn task_messages(name: &str) -> Vec<serde_json::Value> {
    read_json("../../bench/data/coding_prompts.json")["tasks"]
        .as_array()
        .expect("tasks")
        .iter()
        .find(|t| t["name"] == name)
        .unwrap_or_else(|| panic!("prompts for task {name}"))["messages"]
        .as_array()
        .expect("messages")
        .clone()
}

/// The reference reply of a task, as text.
fn reference_reply(model: &ModelText, name: &str, tokens: usize) -> String {
    let tasks = tasks();
    let t = tasks
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("task {name}"));
    model.tok.decode(&t.greedy[..tokens])
}

/// A client resends the same conversation: the request restores the snapshot at the start of the
/// generation prompt and prefills only the few ids after it (at most 9, the GEMV path's range).
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn restore_of_a_resent_prompt_equals_fresh() {
    let _gpu = gpu();
    let model = ModelText::load();
    let ids = model.render(&task_messages("refactor"), None);
    let (reused, fresh) = restored_and_fresh(&model, &[&ids], &ids, 64);
    let rest = ids.len() - reused.start;
    assert!(
        (1..=9).contains(&rest),
        "the resent prompt left {rest} ids to prefill"
    );
    assert_restore_equals_fresh("resent prompt", &reused, &fresh, ids.len());
}

/// An agent step that adds a few dozen ids: a short reply and a short follow-up after a long
/// first turn, so the restored request prefills one chunk of 30-120 ids.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn restore_with_a_short_remainder_equals_fresh() {
    let _gpu = gpu();
    let model = ModelText::load();
    let mut messages = task_messages("refactor");
    let turn1 = model.render(&messages, None);
    messages.push(json!({"role": "assistant", "content": reference_reply(&model, "refactor", 48)}));
    messages.push(json!({"role": "user", "content": "Thanks, now add a test."}));
    let turn2 = model.render(&messages, None);
    let (reused, fresh) = restored_and_fresh(&model, &[&turn1], &turn2, 64);
    let rest = turn2.len() - reused.start;
    assert!(
        (30..=120).contains(&rest),
        "the follow-up left {rest} ids to prefill"
    );
    assert_restore_equals_fresh("short remainder", &reused, &fresh, turn2.len());
}

/// A first turn of at most 128 ids, then a long second turn: the restored prefix was computed in a
/// short chunk, the fresh run computes it inside long ones.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn restore_after_a_short_first_turn_equals_fresh() {
    let _gpu = gpu();
    let model = ModelText::load();
    let mut messages = task_messages("implement");
    let turn1 = model.render(&messages, None);
    assert!(turn1.len() <= 128, "turn 1 has {} ids", turn1.len());
    messages
        .push(json!({"role": "assistant", "content": reference_reply(&model, "implement", 256)}));
    let follow_up = task_messages("refactor")
        .iter()
        .find(|m| m["role"] == "user")
        .expect("a user message")["content"]
        .clone();
    messages.push(json!({"role": "user", "content": follow_up}));
    let turn2 = model.render(&messages, None);
    assert!(turn2.len() > 1024, "turn 2 has {} ids", turn2.len());
    let (reused, fresh) = restored_and_fresh(&model, &[&turn1], &turn2, 64);
    assert_restore_equals_fresh("short first turn", &reused, &fresh, turn2.len());
}

/// qwen-coder-kernel's `benchmarks/llama_match.py` prompts: plain text, no chat template.
const LLAMA_PROMPTS: [&str; 6] = [
    "The capital of France is",
    "def quicksort(arr):\n    \"\"\"Sort a list.\"\"\"\n",
    "Explain why the sky is blue in two sentences.",
    "Write a short story about a robot learning to paint.",
    "#include <vector>\n// Return the indices of the two numbers that add up to target.\nstd::vector<int> two_sum(",
    "import json\n\ndef load_config(path):\n",
];

/// llama-completion's stdout as text: the colour escape it prints around the (hidden) prompt dropped, and
/// the console's CRLF line ends as LF, as Python's text mode reads them.
fn plain_text(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            for d in chars.by_ref() {
                if d.is_ascii_alphabetic() {
                    break;
                }
            }
        } else if c != '\r' {
            out.push(c);
        }
    }
    out
}

/// What may follow the agreed text: llama-completion's own closing, `"\n\n"` once CRLF is LF, or a
/// part of it. Any other whitespace is a difference.
fn is_llama_closing(rest: &str) -> bool {
    rest.len() <= 2 && rest.chars().all(|c| c == '\n')
}

#[test]
fn only_llama_completions_closing_may_follow() {
    for ok in ["", "\n", "\n\n"] {
        assert!(is_llama_closing(ok), "{ok:?}");
    }
    for bad in ["\n\n\n", " ", "\t", " \n", "\n \n", "\u{a0}", "\n\nx"] {
        assert!(!is_llama_closing(bad), "{bad:?}");
    }
}

/// The spec's agreement criterion, the same check as qwen-coder-kernel's `llama_match.py`: the first
/// 64 greedy tokens of each prompt, decoded, equal `llama-completion --temp 0`'s text. Needs
/// `LLAMA_CPP_BIN` (llama.cpp's `build/bin`); on Windows llama.cpp also needs its CUDA runtime DLLs
/// on PATH, which `LLAMA_CPP_DLL_DIR` adds.
#[test]
#[ignore = "needs an NVIDIA GPU, TORSION_QWEN35_GGUF and LLAMA_CPP_BIN"]
fn llama_agreement_on_reference_prompts() {
    let (Some(bin), Some(model)) = (
        std::env::var_os("LLAMA_CPP_BIN"),
        std::env::var_os("TORSION_QWEN35_GGUF"),
    ) else {
        eprintln!("skipped: set LLAMA_CPP_BIN and TORSION_QWEN35_GGUF to run the llama.cpp check");
        return;
    };
    const N: usize = 64;
    let exe = Path::new(&bin).join(format!("llama-completion{}", std::env::consts::EXE_SUFFIX));
    assert!(exe.is_file(), "{} not found", exe.display());
    let text = ModelText::load();
    let _gpu = gpu();
    let mut e = create();
    let mut ours = Vec::new();
    for p in LLAMA_PROMPTS {
        let ids = text.tok.encode(p);
        let spec = run(&mut e, &ids, N);
        let plain = greedy_reference(&mut e, &ids, N).expect("greedy reference");
        assert_eq!(
            spec.tokens, plain,
            "speculative tokens differ from greedy for {p:?}"
        );
        ours.push(text.tok.decode(&spec.tokens));
    }
    // llama.cpp loads the model itself, so ours must give the GPU back first.
    drop(e);
    let mut path = std::env::var_os("PATH").unwrap_or_default();
    if let Some(dll) = std::env::var_os("LLAMA_CPP_DLL_DIR") {
        let mut v = std::env::split_paths(&dll).collect::<Vec<_>>();
        v.extend(std::env::split_paths(&path));
        path = std::env::join_paths(v).expect("PATH");
    }
    let mut total = 0;
    let mut disagree = Vec::new();
    for (p, ours) in LLAMA_PROMPTS.iter().zip(&ours) {
        let out = std::process::Command::new(&exe)
            .args(["-m"])
            .arg(&model)
            .args([
                "-p", p, "-n", "64", "--temp", "0", "-ngl", "99", "-fa", "on",
            ])
            .args(["-no-cnv", "--no-warmup", "--no-display-prompt"])
            .env("PATH", &path)
            .stdin(std::process::Stdio::null())
            .output()
            .expect("run llama-completion");
        assert!(
            out.status.success(),
            "llama-completion failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let theirs = plain_text(&String::from_utf8_lossy(&out.stdout));
        let n = ours
            .chars()
            .zip(theirs.chars())
            .take_while(|(a, b)| a == b)
            .count();
        total += n;
        println!(
            "{n:4} / {:4} chars agree (llama.cpp wrote {}) | {:?}",
            ours.chars().count(),
            theirs.chars().count(),
            &p[..p.len().min(40)]
        );
        let rest: String = theirs.chars().skip(n).collect();
        if n != ours.chars().count() || !is_llama_closing(&rest) {
            let at = |t: &str| {
                t.chars()
                    .skip(n.saturating_sub(20))
                    .take(60)
                    .collect::<String>()
            };
            println!("   Torsion: {:?}\n   llama:   {:?}", at(ours), at(&theirs));
            disagree.push(*p);
        }
    }
    println!("total agreeing chars: {total}");
    assert!(
        disagree.is_empty(),
        "llama.cpp and Torsion differ on: {disagree:?}"
    );
}
