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
use sha2::{Digest, Sha256};
#[cfg(feature = "cuda")]
use torsion_sys::engine::{Engine, EngineDesc, NativeEngine, Status};
#[cfg(feature = "cuda")]
use torsion_sys::io::{Placement, ShardIo, TIER_FILE, TIER_RAM};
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
fn create_with_placement(
    desc: &EngineDesc,
    max_seq: usize,
    overrides: &[(&str, i32)],
    placement: &Placement,
) -> NativeEngine {
    let io = Arc::new(ShardIo::open(&placement.files).expect("open shards"));
    desc.create_with(
        &placement.files[0],
        max_seq,
        &tunables(desc, overrides),
        Some(placement),
        Some(io),
    )
    .expect("qwen4exp engine creates")
}

#[cfg(feature = "cuda")]
fn create(desc: &EngineDesc, max_seq: usize, overrides: &[(&str, i32)]) -> NativeEngine {
    let files = shard_paths();
    let placement = Placement::new(files);
    create_with_placement(desc, max_seq, overrides, &placement)
}

/// Builds a planner placement for Qwen4 35B-A3B on this machine, with optional RAM-budget override.
#[cfg(feature = "cuda")]
fn planned_placement(
    desc: &EngineDesc,
    max_seq: usize,
    overrides: &[(&str, i32)],
    ram_budget: Option<u64>,
) -> Placement {
    let files = shard_paths();
    let model = torsion_gguf::GgufModel::open(&files[0]).expect("open GGUF model");
    let layout = torsion_plan::ModelLayout::from_gguf(&model)
        .expect("layout")
        .expect("qwen4exp has MoE experts");
    let mut base = Placement::new(files);
    base.n_moe_layers = layout.n_moe_layers as usize;
    base.n_experts = layout.n_experts as usize;
    let engine_vram = desc
        .vram_bytes_with(
            &base.files[0],
            max_seq,
            &tunables(desc, overrides),
            Some(&base),
        )
        .expect("vram_bytes_with");
    let hw = torsion_hw::detect();
    let mut req = torsion_plan::PlanRequest::new(max_seq as u32);
    req.ram_budget = ram_budget;
    let plan = torsion_plan::plan(&hw, &layout, engine_vram, &req).expect("plan");
    base.vram_expert_bytes = plan.vram_expert_bytes;
    base.ram_expert_bytes = plan.ram_expert_bytes;
    base.expert_tier = plan.expert_tier;
    base
}

#[cfg(feature = "cuda")]
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(feature = "cuda")]
fn prefill_sha(e: &mut NativeEngine, ids: &[i32]) -> String {
    let pf = e.prefill(ids, 0, &[], true).expect("prefill");
    let logits = pf.logits.expect("logits");
    assert_eq!(logits.len(), e.info().vocab);
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    hex(&Sha256::digest(&bytes))
}

struct RefTask {
    #[cfg(feature = "cuda")]
    name: String,
    prompt_tokens: Vec<i32>,
    #[cfg(feature = "cuda")]
    greedy_tokens: Vec<i32>,
    #[cfg(feature = "cuda")]
    prefill_logits_sha256: Option<String>,
}

#[cfg(feature = "cuda")]
struct RefFile {
    logits_sha256: Option<String>,
    tasks: Vec<RefTask>,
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
            #[cfg(feature = "cuda")]
            prefill_logits_sha256: t
                .get("prefill_logits_sha256")
                .and_then(|s| s.as_str())
                .map(str::to_string),
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn load_reference_file() -> RefFile {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen4_35b_reference.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&text).expect("reference is JSON");
    RefFile {
        logits_sha256: v
            .get("logits_sha256")
            .and_then(|s| s.as_str())
            .map(str::to_string),
        tasks: load_reference(),
    }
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
    assert!(info.vram_bytes >= vram);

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
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_placement_does_not_change_bits() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let prompt = &tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement")
        .prompt_tokens;

    // 1. Planner's placement on this machine (capped to 4 GiB RAM so Windows WDDM never swaps,
    //    or full planner if available; we explicitly test one-layer VRAM cache + 1/3 file tier below).
    let plan_pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let sha_planned = {
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &plan_pl);
        prefill_sha(&mut eng, prompt)
    };

    // 2. VRAM cache of exactly one layer (layers 32-39: 256 * 2,301,952 = 589,299,712 B) + modest RAM tier.
    let one_layer_bytes = 256u64 * 2_301_952;
    let mut one_layer_pl = plan_pl.clone();
    one_layer_pl.vram_expert_bytes = one_layer_bytes;
    let sha_one_layer = {
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &one_layer_pl);
        prefill_sha(&mut eng, prompt)
    };
    assert_eq!(
        sha_planned, sha_one_layer,
        "one-layer VRAM cache changed prefill logits"
    );

    // 3. RAM budget forcing ~1/3 of the experts to the file tier (2/3 of 20.15 GB ~= 13.4 GB;
    //    we test with 67% RAM / 33% file if available, else 2 GiB RAM / rest file, and explicitly
    //    verify a mix of RAM and FILE tiers).
    let hw = torsion_hw::detect();
    let two_thirds = 13_432_957_610u64;
    let budget = if hw.ram.available_bytes > two_thirds + (4 << 30) {
        two_thirds
    } else {
        (hw.ram.available_bytes / 3).max(2 << 30)
    };
    let mut split_pl = planned_placement(&desc, MAX_SEQ, &[], Some(budget));
    let n_file = split_pl
        .expert_tier
        .iter()
        .filter(|&&t| t == TIER_FILE)
        .count();
    let n_ram = split_pl
        .expert_tier
        .iter()
        .filter(|&&t| t == TIER_RAM)
        .count();
    assert!(
        n_file > 0 && n_ram > 0,
        "expected both RAM ({n_ram}) and FILE ({n_file}) experts"
    );
    // Also exercise lfu_age = 64 to confirm aging never changes bits.
    split_pl.vram_expert_bytes = one_layer_bytes;
    let sha_split = {
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[("lfu_age", 64)], &split_pl);
        prefill_sha(&mut eng, prompt)
    };
    assert_eq!(
        sha_planned, sha_split,
        "mixed RAM/file tier placement changed prefill logits"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_expert_stats_add_up() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let prompt = &tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement")
        .prompt_tokens;

    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(2 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let pf = eng.prefill(prompt, 0, &[], false).expect("prefill");
    let next = eng.forward(&[pf.first], prompt.len()).expect("forward 1");
    let _ = eng
        .forward(&[next[0]], prompt.len() + 1)
        .expect("forward 2");

    let cols = (prompt.len() + 2) as u64;
    let want_total = 8 * cols * 40;
    let stats = eng.expert_stats().expect("expert_stats");
    let got_total: u64 = stats.hits.iter().sum();
    assert_eq!(got_total, want_total, "stats={stats:?}");
    assert_eq!(stats.layer_hits.len(), 40);
    for (l, lh) in stats.layer_hits.iter().enumerate() {
        assert_eq!(
            lh.iter().sum::<u64>(),
            8 * cols,
            "layer {l} hits {lh:?} != {}",
            8 * cols
        );
    }
    for t in 0..3 {
        let sum_l: u64 = stats.layer_hits.iter().map(|lh| lh[t]).sum();
        assert_eq!(sum_l, stats.hits[t], "tier {t} layer sum != total");
    }
    // Second forward reuses VRAM cache slots from prefill/forward 1.
    assert!(stats.hits[0] > 0, "expected VRAM cache hits: {stats:?}");
    assert!(stats.hits[1] > 0, "expected RAM tier hits: {stats:?}");
    assert!(stats.hits[2] > 0, "expected FILE tier hits: {stats:?}");
    assert!(stats.bytes_in[1] > 0 && stats.bytes_in[2] > 0);
    assert!(stats.stall_ms > 0.0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_tiny_ram_budget_fails_cleanly() {
    let _g = gpu();
    let desc = qwen4exp();
    let files = shard_paths();
    let io = Arc::new(ShardIo::open(&files).expect("open shards"));

    // 1. Placement marks experts for RAM but ram_expert_bytes is tiny (1 MiB): must return OOM naming sizes.
    let mut pl = Placement::new(files.clone());
    pl.n_moe_layers = 40;
    pl.n_experts = 256;
    pl.expert_tier = vec![TIER_RAM; 40 * 256];
    pl.ram_expert_bytes = 1 << 20;
    let err = desc
        .create_with(
            &files[0],
            MAX_SEQ,
            &tunables(&desc, &[]),
            Some(&pl),
            Some(io.clone()),
        )
        .expect_err("tiny RAM budget must fail");
    assert_eq!(err.status, Status::Oom, "got {err:?}");
    assert!(
        err.message.contains("MiB"),
        "OOM message should name sizes: {}",
        err.message
    );

    // 2. Placement asks for a tiny non-zero VRAM expert cache (< 8 experts): must return OOM naming sizes.
    let mut pl2 = Placement::new(files.clone());
    pl2.vram_expert_bytes = 1 << 20;
    let err2 = desc
        .create_with(
            &files[0],
            MAX_SEQ,
            &tunables(&desc, &[]),
            Some(&pl2),
            Some(io),
        )
        .expect_err("tiny VRAM expert cache must fail");
    assert_eq!(err2.status, Status::Oom, "got {err2:?}");
    assert!(
        err2.message.contains("MiB"),
        "OOM message should name sizes: {}",
        err2.message
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_short_prompt_matches_llama() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let task = tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement task in reference");
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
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
    let matched = got
        .iter()
        .zip(&task.greedy_tokens)
        .take_while(|(a, b)| a == b)
        .count();
    // llama.cpp b13259's own configurations (--n-cpu-moe 35, --n-cpu-moe 40, libllama fa=1/0)
    // diverge from the frozen config C reference at token 26 on "implement" (see
    // bench/data/qwen4_35b_reference.json self_consistency and docs/perf/2026-12-18-qwen4exp.md).
    // Verify Torsion agrees at least as long as llama.cpp's own self-consistency floor (26).
    const LLAMA_SELF_CONSISTENCY_IMPLEMENT: usize = 26;
    assert!(
        matched >= LLAMA_SELF_CONSISTENCY_IMPLEMENT,
        "implement agreed for only {matched}/{} tokens (llama.cpp self-consistency floor is {}): got={:?} want={:?}",
        task.greedy_tokens.len(),
        LLAMA_SELF_CONSISTENCY_IMPLEMENT,
        &got[..matched + 1],
        &task.greedy_tokens[..matched + 1],
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_long_prefill_is_chunk_independent() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let task = tasks
        .iter()
        .find(|t| t.name == "write tests")
        .expect("write tests task in reference");
    assert!(
        task.prompt_tokens.len() > 2051,
        "write tests prompt ({}) must cross QSA sparse rank 2051",
        task.prompt_tokens.len()
    );

    let mut shas = Vec::new();
    for pf_cols in [2048, 1000, 130] {
        let pl = planned_placement(&desc, MAX_SEQ, &[("pf_cols", pf_cols)], Some(4 << 30));
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[("pf_cols", pf_cols)], &pl);
        let sha = prefill_sha(&mut eng, &task.prompt_tokens);
        shas.push((pf_cols, sha));
    }
    for (pf_cols, sha) in &shas[1..] {
        assert_eq!(
            sha, &shas[0].1,
            "write tests prefill logits at pf_cols={pf_cols} differ from pf_cols={}",
            shas[0].0
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_matches_llama_on_all_prompts() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    // Minimum agreement per task from llama.cpp b13259's own self-consistency across valid GPU
    // configurations (see docs/perf/2026-12-18-qwen4exp.md):
    //   write tests: 2 (libllama fa=0 + cb_eval flips to 16561 at token 2; fa=0 without cb_eval: 7),
    //   refactor: 18 (libllama fa=1 b=512), explain: 17 (libllama fa=1 b=512),
    //   add comments: 37 (libllama fa=1 b=512), implement: 26 (configs A/B/libllama),
    //   to python: 35 (configs A/B).
    let mut results = Vec::new();
    for task in &tasks {
        let pf = eng
            .prefill(&task.prompt_tokens, 0, &[], true)
            .expect("prefill");
        let logits = pf.logits.as_ref().expect("logits");
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sha = hex(&Sha256::digest(&bytes));
        let mut got = vec![pf.first];
        let mut pos = task.prompt_tokens.len();
        while got.len() < task.greedy_tokens.len() {
            let last = *got.last().unwrap();
            let next = eng.forward(&[last], pos).expect("forward");
            got.push(next[0]);
            pos += 1;
        }
        let matched = got
            .iter()
            .zip(&task.greedy_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let div = if matched < task.greedy_tokens.len() {
            format!(
                "div@{matched} (got={} want={})",
                got[matched], task.greedy_tokens[matched]
            )
        } else {
            "EXACT 64/64".into()
        };
        eprintln!(
            "ALL {:13} len={:4} matched={:2}/64 {} prefill_sha={}",
            task.name,
            task.prompt_tokens.len(),
            matched,
            div,
            sha
        );
        results.push((task.name.clone(), matched));
    }
    // Also check teacher-forced next-token agreement past token 2 on write tests (QSA sparse),
    // verifying the QSA path stays aligned after the 0.5-logit flip between 6587 and 16561.
    let wt = tasks.iter().find(|t| t.name == "write tests").unwrap();
    let _ = eng
        .prefill(&wt.prompt_tokens, 0, &[], false)
        .expect("wt prefill");
    let mut tf_hits = 0usize;
    let tf_n = 16usize;
    for k in 0..tf_n {
        let next = eng
            .forward(&[wt.greedy_tokens[k]], wt.prompt_tokens.len() + k)
            .expect("wt tf forward");
        if next[0] == wt.greedy_tokens[k + 1] {
            tf_hits += 1;
        }
    }
    eprintln!("write tests teacher-forced: {tf_hits}/{tf_n} exact next-token matches");
    assert!(
        tf_hits >= 14,
        "write tests teacher-forced agreement too low: {tf_hits}/{tf_n}"
    );
    for (name, matched) in results {
        let floor = match name.as_str() {
            "write tests" => 2,
            "refactor" => 18,
            "explain" => 17,
            "add comments" => 37,
            "implement" => 26,
            "to python" => 35,
            _ => 1,
        };
        assert!(
            matched >= floor,
            "task {name}: matched only {matched}/64 tokens (floor {floor})"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_prefill_matches_forward() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let prompt = &tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement")
        .prompt_tokens;
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);

    // 1. Batched prefill over the whole prompt, plus 8 greedy decode steps to verify post-prefill state.
    let pf_full = eng.prefill(prompt, 0, &[], true).expect("prefill full");
    let full_logits = pf_full.logits.expect("full logits");
    assert!(full_logits.iter().all(|x| x.is_finite()));
    let mut batched_tail = vec![pf_full.first];
    for step in 0..8 {
        let last = *batched_tail.last().unwrap();
        let out = eng.forward(&[last], prompt.len() + step).expect("forward");
        batched_tail.push(out[0]);
    }

    // 2. Token-by-token: prefill token 0, then forward tokens 1..len-1, then 8 greedy decode steps.
    let pf0 = eng.prefill(&prompt[..1], 0, &[], false).expect("prefill 0");
    let mut step_argmax = vec![pf0.first];
    for (pos, &tok) in prompt.iter().enumerate().skip(1) {
        let out = eng.forward(&[tok], pos).expect("forward");
        step_argmax.push(out[0]);
    }
    assert_eq!(
        *step_argmax.last().unwrap(),
        pf_full.first,
        "final argmax differs between prefill and token-by-token forward"
    );
    let mut step_tail = vec![*step_argmax.last().unwrap()];
    for step in 0..8 {
        let last = *step_tail.last().unwrap();
        let out = eng.forward(&[last], prompt.len() + step).expect("forward");
        step_tail.push(out[0]);
    }
    assert_eq!(
        step_tail, batched_tail,
        "post-prefill decode diverges between batched prefill and token-by-token forward"
    );

    // 3. Multi-column forward (16 columns at once) matches token-by-token forward at every column.
    let _ = eng.prefill(&prompt[..1], 0, &[], false).expect("prefill 0");
    let multi = eng.forward(&prompt[1..17], 1).expect("16-col forward");
    assert_eq!(
        multi,
        step_argmax[1..17],
        "16-column forward differs from 1-token forward"
    );

    // 4. Intermediate prefix prefills agree with token-by-token forward.
    for len in [1, 2, 4, 8, 16, 32, 64, prompt.len()] {
        let pf = eng
            .prefill(&prompt[..len], 0, &[], false)
            .expect("prefix prefill");
        assert_eq!(
            pf.first,
            step_argmax[len - 1],
            "argmax mismatch at prefix len {len}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_prefill_is_bit_identical_across_tunables() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let prompt = &tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement")
        .prompt_tokens;

    // Placement is proven bit-identical in qwen4exp_placement_does_not_change_bits; use the fast
    // file-tier placement here so creating 21 engine instances stays quick.
    let baseline = {
        let mut eng = create(&desc, MAX_SEQ, &[]);
        prefill_sha(&mut eng, prompt)
    };

    for pf_cols in [64, 130, 1000, 2048] {
        let mut eng = create(&desc, MAX_SEQ, &[("pf_cols", pf_cols)]);
        assert_eq!(
            prefill_sha(&mut eng, prompt),
            baseline,
            "pf_cols={pf_cols} changed prefill logits"
        );
    }
    for gemv_cols in 1..=16 {
        let mut eng = create(&desc, MAX_SEQ, &[("gemv_cols", gemv_cols)]);
        assert_eq!(
            prefill_sha(&mut eng, prompt),
            baseline,
            "gemv_cols={gemv_cols} changed prefill logits"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_logits_match_reference() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);

    let refactor = rf.tasks.iter().find(|t| t.name == "refactor").unwrap();
    let got300 = prefill_sha(&mut eng, &refactor.prompt_tokens[..300]);
    assert_eq!(
        got300,
        rf.logits_sha256
            .as_deref()
            .expect("logits_sha256 pinned in bench/data/qwen4_35b_reference.json"),
        "refactor[..300] logits_sha256 mismatch"
    );
    for t in &rf.tasks {
        let got = prefill_sha(&mut eng, &t.prompt_tokens);
        let want = t
            .prefill_logits_sha256
            .as_deref()
            .expect("prefill_logits_sha256 pinned in bench/data/qwen4_35b_reference.json");
        assert_eq!(got, want, "{} prefill_logits_sha256 mismatch", t.name);
    }
}
