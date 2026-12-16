//! Times prompt reading in the `qwen35` engine and prints JSON on stdout:
//! `{"fresh": [{"name", "tokens", "ms"}], "restored": [{"left", "ms"}]}`.
//!
//! `ms` is the minimum of `--reps` runs (default 7) after one warm-up. "fresh" prefills each prompt of
//! `bench/data/qwen38_9b_reference.json` from position 0; "restored" prefills the last 1, 7 and 70 tokens of the
//! "refactor" prompt from a restored snapshot, the shape of a prefix-cache hit.
//!
//! ```text
//! cargo run --release --features cuda -p torsion-sys --example prompt_timing -- [--reps N] [--set name=value]...
//! ```
//!
//! Needs an NVIDIA GPU and `TORSION_QWEN35_GGUF`. `--set` overrides an engine tunable (repeatable), so one kernel
//! configuration can be timed against another.

use std::path::{Path, PathBuf};
use std::time::Instant;

use torsion_sys::engine::{Engine, NativeEngine, Snap};
use torsion_sys::plugin::CudaPlugin;

const MAX_SEQ: usize = 4096;
const LEFT: [usize; 3] = [1, 7, 70];

fn die(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(2);
}

fn ids(v: &serde_json::Value) -> Vec<i32> {
    v.as_array()
        .expect("token array")
        .iter()
        .map(|t| t.as_i64().expect("token id") as i32)
        .collect()
}

/// Minimum wall time in ms of `reps` runs after one warm-up; `prep` runs untimed before each.
fn time(
    e: &mut NativeEngine,
    reps: usize,
    prep: impl Fn(&mut NativeEngine),
    run: impl Fn(&mut NativeEngine),
) -> f64 {
    prep(e);
    run(e);
    let mut best = f64::MAX;
    for _ in 0..reps {
        prep(e);
        let t = Instant::now();
        run(e);
        best = best.min(t.elapsed().as_secs_f64() * 1000.0);
    }
    best
}

fn main() {
    let mut reps = 7usize;
    let mut sets: Vec<(String, i32)> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--reps" => {
                reps = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or_else(|| die("--reps needs a positive integer"));
            }
            "--set" => {
                let v = args.next().unwrap_or_else(|| die("--set needs name=value"));
                let (name, value) = v
                    .split_once('=')
                    .and_then(|(n, x)| Some((n.to_string(), x.parse().ok()?)))
                    .unwrap_or_else(|| die("--set needs name=value with an integer value"));
                sets.push((name, value));
            }
            other => die(&format!("unknown argument {other}")),
        }
    }
    let model = std::env::var_os("TORSION_QWEN35_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| die("set TORSION_QWEN35_GGUF to the Qwen3.8 9B GGUF"));

    let reference =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen38_9b_reference.json");
    let text = std::fs::read_to_string(&reference)
        .unwrap_or_else(|e| die(&format!("read reference: {e}")));
    let v: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| die(&format!("reference: {e}")));
    let tasks: Vec<(String, Vec<i32>)> = v["tasks"]
        .as_array()
        .expect("tasks")
        .iter()
        .map(|t| {
            (
                t["name"].as_str().expect("name").to_string(),
                ids(&t["prompt_ids"]),
            )
        })
        .collect();

    let plugin =
        CudaPlugin::load().unwrap_or_else(|e| die(&format!("load the CUDA plugin: {e:?}")));
    let desc = plugin
        .engines()
        .into_iter()
        .find(|d| d.name() == "qwen35")
        .unwrap_or_else(|| die("the CUDA plugin lists no qwen35 engine"));
    let tunables: Vec<i32> = desc
        .tunables()
        .iter()
        .map(|t| {
            sets.iter()
                .find(|(n, _)| *n == t.name)
                .map_or(t.default, |(_, v)| *v)
        })
        .collect();
    for (name, _) in &sets {
        if !desc.tunables().iter().any(|t| t.name == *name) {
            die(&format!("no tunable {name}"));
        }
    }
    let mut e = desc
        .create(&model, MAX_SEQ, &tunables)
        .unwrap_or_else(|e| die(&format!("create the engine: {e:?}")));

    let mut fresh = Vec::new();
    for (name, p) in &tasks {
        let ms = time(
            &mut e,
            reps,
            |_| {},
            |e| {
                e.prefill(p, 0, &[], false).expect("prefill");
            },
        );
        fresh.push(serde_json::json!({"name": name, "tokens": p.len(), "ms": ms}));
    }

    let refactor = &tasks
        .iter()
        .find(|(n, _)| n == "refactor")
        .unwrap_or_else(|| die("no refactor task"))
        .1;
    let mut restored = Vec::new();
    for left in LEFT {
        let pos = refactor.len() - left;
        e.prefill(refactor, 0, &[Snap { pos, slot: 0 }], false)
            .expect("prefill with a snapshot");
        let ms = time(
            &mut e,
            reps,
            |e| e.restore(0).expect("restore"),
            |e| {
                e.prefill(refactor, pos, &[], false)
                    .expect("restored prefill");
            },
        );
        restored.push(serde_json::json!({"left": left, "ms": ms}));
    }
    println!(
        "{}",
        serde_json::json!({"fresh": fresh, "restored": restored})
    );
}
