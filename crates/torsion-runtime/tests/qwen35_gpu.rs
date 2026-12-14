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

use torsion_runtime::policy::DRAFT_VOCAB;
use torsion_runtime::{Finish, GenOutput, GenRequest, RuntimeError, generate};
use torsion_sys::engine::{EngineDesc, NativeEngine};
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
