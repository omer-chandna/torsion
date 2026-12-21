//! GPU tests of the `qwen4exp` / `cuda` engine against the llama.cpp `b13259` reference in
//! `bench/data/qwen4_35b_reference.json`, plus the GPU-free PLE n-gram hash check against
//! `bench/ple_hash_ref.py`.
//!
//! GPU tests are ignored by default: they need an NVIDIA GPU (sm_80 or newer), a `cuda` build,
//! and the Qwen4 35B-A3B `UD-Q4_K_M` GGUF shard 1 named by `TORSION_QWEN4_GGUF` (shard 2 sits
//! beside it). Run them with `cargo test --release --features cuda -p torsion-sys --test
//! qwen4exp_gpu -- --ignored --test-threads=1`.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex, MutexGuard};

#[cfg(feature = "cuda")]
use torsion_sys::engine::{Engine, EngineDesc, NativeEngine, Status};
#[cfg(feature = "cuda")]
use torsion_sys::io::{Placement, ShardIo};
#[cfg(feature = "cuda")]
use torsion_sys::plugin::CudaPlugin;

/// Context for unit tests that do not test 32K placement.
#[cfg(feature = "cuda")]
const MAX_SEQ: usize = 4096;

#[cfg(feature = "cuda")]
static GPU: Mutex<()> = Mutex::new(());

#[cfg(feature = "cuda")]
fn gpu() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(feature = "cuda")]
fn shard_paths() -> Vec<PathBuf> {
    let shard1 = std::env::var_os("TORSION_QWEN4_GGUF")
        .map(PathBuf::from)
        .expect(
            "set TORSION_QWEN4_GGUF to shard 1 of the Qwen4 35B-A3B GGUF (architecture qwen4exp)",
        );
    let s = shard1.to_string_lossy();
    let shard2 = PathBuf::from(s.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"));
    assert_ne!(
        shard1,
        shard2,
        "expected TORSION_QWEN4_GGUF to end with -00001-of-00002.gguf, got {}",
        shard1.display()
    );
    assert!(
        shard2.is_file(),
        "shard 2 not found beside shard 1 at {}",
        shard2.display()
    );
    vec![shard1, shard2]
}

#[cfg(feature = "cuda")]
fn qwen4exp() -> EngineDesc {
    let plugin = CudaPlugin::load().expect("torsion_cuda plugin loads");
    plugin
        .engines()
        .into_iter()
        .find(|d| d.name() == "qwen4exp")
        .expect("the CUDA plugin lists the qwen4exp engine")
}

#[cfg(feature = "cuda")]
fn tunables(desc: &EngineDesc, overrides: &[(&str, i32)]) -> Vec<i32> {
    let all = desc.tunables();
    for (name, _) in overrides {
        assert!(all.iter().any(|t| t.name == *name), "no tunable {name}");
    }
    all.iter()
        .map(|t| {
            overrides
                .iter()
                .find(|(n, _)| *n == t.name)
                .map_or(t.default, |(_, v)| *v)
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn create(desc: &EngineDesc, max_seq: usize, overrides: &[(&str, i32)]) -> NativeEngine {
    let files = shard_paths();
    let io = Arc::new(ShardIo::open(&files).expect("open shards"));
    let placement = Placement::new(files.clone());
    desc.create_with(
        &files[0],
        max_seq,
        &tunables(desc, overrides),
        Some(&placement),
        Some(io),
    )
    .expect("qwen4exp engine creates")
}

struct RefTask {
    #[cfg(feature = "cuda")]
    name: String,
    prompt_tokens: Vec<i32>,
    #[cfg(feature = "cuda")]
    greedy_tokens: Vec<i32>,
}

fn ids(v: &serde_json::Value) -> Vec<i32> {
    v.as_array()
        .expect("token array")
        .iter()
        .map(|t| i32::try_from(t.as_i64().expect("token id")).expect("token id fits i32"))
        .collect()
}

fn load_reference() -> Vec<RefTask> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen4_35b_reference.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&text).expect("reference is JSON");
    v["tasks"]
        .as_array()
        .expect("tasks")
        .iter()
        .map(|t| RefTask {
            #[cfg(feature = "cuda")]
            name: t["name"].as_str().expect("task name").to_string(),
            prompt_tokens: ids(&t["prompt_tokens"]),
            #[cfg(feature = "cuda")]
            greedy_tokens: ids(&t["greedy_tokens"]),
        })
        .collect()
}

fn run_python_ple_ref(sequences: &[Vec<i32>]) -> Vec<Vec<[i32; 16]>> {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/ple_hash_ref.py");
    let input = serde_json::json!({ "sequences": sequences }).to_string();
    let candidates = if cfg!(windows) {
        ["python", "python3"]
    } else {
        ["python3", "python"]
    };
    let mut last_err = String::new();
    for py in candidates {
        match Command::new(py)
            .arg(&script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(mut child) => {
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(input.as_bytes());
                }
                let out = child.wait_with_output().expect("wait for ple_hash_ref.py");
                if !out.status.success() {
                    last_err = format!(
                        "{py} exited {}: {}",
                        out.status,
                        String::from_utf8_lossy(&out.stderr)
                    );
                    continue;
                }
                let v: serde_json::Value =
                    serde_json::from_slice(&out.stdout).expect("parse ple_hash_ref.py JSON");
                return v["rows"]
                    .as_array()
                    .expect("rows")
                    .iter()
                    .map(|seq| {
                        seq.as_array()
                            .expect("seq rows")
                            .iter()
                            .map(|r| {
                                let arr = r.as_array().expect("16 rows");
                                assert_eq!(arr.len(), 16);
                                let mut out = [0i32; 16];
                                for (i, x) in arr.iter().enumerate() {
                                    out[i] = i32::try_from(x.as_i64().unwrap()).unwrap();
                                }
                                out
                            })
                            .collect()
                    })
                    .collect();
            }
            Err(e) => last_err = format!("{py}: {e}"),
        }
    }
    panic!("could not run bench/ple_hash_ref.py: {last_err}");
}

#[test]
fn ple_rows_match_python_port() {
    const PLE_EOS: i32 = 248_044;
    let tasks = load_reference();
    let mut seqs: Vec<Vec<i32>> = tasks
        .iter()
        .map(|t| {
            let n = t.prompt_tokens.len().min(300);
            t.prompt_tokens[..n].to_vec()
        })
        .collect();
    // Synthetic sequences with 248044 (<|endoftext|>) at ranks 0, 1, 2 and mid-sequence, plus
    // consecutive EOS tokens and <|im_end|> (248046, which must NOT cut the window).
    seqs.push(vec![PLE_EOS, 10, 20, 30, 40]);
    seqs.push(vec![10, PLE_EOS, 20, 30, 40]);
    seqs.push(vec![10, 20, PLE_EOS, 30, 40]);
    seqs.push(vec![10, 20, 30, 40, PLE_EOS, 50, 60, 70]);
    seqs.push(vec![10, 248_046, 20, PLE_EOS, PLE_EOS, 30, 248_319, 0]);

    let expected = run_python_ple_ref(&seqs);
    assert_eq!(expected.len(), seqs.len());
    for (si, (seq, want_seq)) in seqs.iter().zip(&expected).enumerate() {
        for (rank, want) in want_seq.iter().enumerate() {
            let got = torsion_sys::qwen4exp_ple_rows(seq, rank);
            assert_eq!(
                &got, want,
                "PLE row mismatch at sequence {si} rank {rank} (tok={})",
                seq[rank]
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_loads_and_reports_info() {
    let _g = gpu();
    let desc = qwen4exp();
    assert_eq!(desc.backend(), "cuda");
    assert_eq!(desc.architectures(), ["qwen4exp"]);
    assert_eq!(desc.min_compute(), 80);

    let files = shard_paths();
    let placement = Placement::new(files.clone());
    let vram = desc
        .vram_bytes_with(&files[0], MAX_SEQ, &tunables(&desc, &[]), Some(&placement))
        .expect("vram_bytes_with");
    assert!(
        vram > 2_500_000_000,
        "unexpectedly small vram_bytes: {vram}"
    );

    let mut eng = create(&desc, MAX_SEQ, &[]);
    let info = eng.info().clone();
    assert_eq!(info.vocab, 248_320);
    assert_eq!(info.n_layers, 40);
    assert_eq!(info.d_model, 2048);
    assert_eq!(info.max_seq, MAX_SEQ);
    assert!(!info.has_mtp);
    assert_eq!(info.n_snapshot_slots, 0);
    assert_eq!(info.vram_bytes, vram);

    // Greedy-only engine refuses snapshot / restore / commit / round.
    assert_eq!(eng.snapshot(0).unwrap_err().status, Status::Unsupported);
    assert_eq!(eng.restore(0).unwrap_err().status, Status::Unsupported);
    assert_eq!(eng.commit(1).unwrap_err().status, Status::Unsupported);

    // One-token smoke prefill produces finite logits and a valid argmax.
    let pf = eng
        .prefill(&[248045], 0, &[], true)
        .expect("1-token prefill");
    assert!((0..info.vocab as i32).contains(&pf.first));
    let logits = pf.logits.expect("logits");
    assert_eq!(logits.len(), info.vocab);
    assert!(logits.iter().all(|x| x.is_finite()));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs Tasks 7 (PLE) and 8 (MoE tiers) before matching llama.cpp"]
fn qwen4exp_short_prompt_matches_llama() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let task = tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement task in reference");
    let mut eng = create(&desc, MAX_SEQ, &[]);
    let pf = eng
        .prefill(&task.prompt_tokens, 0, &[], false)
        .expect("prefill implement");
    let mut got = vec![pf.first];
    let mut pos = task.prompt_tokens.len();
    while got.len() < task.greedy_tokens.len() {
        let last = *got.last().unwrap();
        let next = eng.forward(&[last], pos).expect("forward");
        got.push(next[0]);
        pos += 1;
    }
    let mismatch = got
        .iter()
        .zip(&task.greedy_tokens)
        .position(|(a, b)| a != b);
    assert!(
        mismatch.is_none(),
        "implement diverged at token {:?}: got={:?} want={:?}",
        mismatch,
        &got[..mismatch.unwrap().min(got.len()) + 1],
        &task.greedy_tokens[..mismatch.unwrap().min(task.greedy_tokens.len()) + 1]
    );
}
