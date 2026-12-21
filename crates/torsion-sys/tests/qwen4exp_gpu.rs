//! GPU tests of the `qwen4exp` / `cuda` engine (Qwen4 35B-A3B, M3) against the frozen llama.cpp
//! reference in `bench/data/qwen4_35b_reference.json`.
//!
//! Ignored by default: they need an NVIDIA GPU (sm_80+), a `cuda` build, and shard 1 of the
//! Qwen4 35B-A3B `UD-Q4_K_M` split GGUF named by `TORSION_QWEN4_GGUF`. Run them with:
//! `cargo test --release --features cuda -p torsion-sys --test qwen4exp_gpu -- --ignored --test-threads=1`
//!
//! Every test holds `GPU` while it runs: the `qwen4exp` engine allows one live instance per process.
#![cfg(feature = "cuda")]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use sha2::{Digest, Sha256};
use torsion_gguf::GgufModel;
use torsion_plan::{ModelLayout, PlanRequest};
use torsion_sys::engine::{Engine, EngineDesc, NativeEngine, Status};
use torsion_sys::io::{Placement, ShardIo, TIER_FILE, TIER_RAM};
use torsion_sys::plugin::CudaPlugin;

/// Context for the M3 gate and tests (facts §4; longest prompt is 2378 tokens).
const GATE_CTX: usize = 32768;

static GPU: Mutex<()> = Mutex::new(());

fn gpu() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn model_path() -> PathBuf {
    std::env::var_os("TORSION_QWEN4_GGUF")
        .map(PathBuf::from)
        .expect(
            "set TORSION_QWEN4_GGUF to shard 1 of Qwen4-35B-A3B-UD-Q4_K_M (architecture qwen4exp)",
        )
}

fn qwen4exp() -> EngineDesc {
    let plugin = CudaPlugin::load().expect("torsion_cuda plugin loads");
    plugin
        .engines()
        .into_iter()
        .find(|d| d.name() == "qwen4exp")
        .expect("the CUDA plugin lists the qwen4exp engine")
}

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

fn planned_create(
    desc: &EngineDesc,
    ctx: usize,
    overrides: &[(&str, i32)],
    ram_budget: Option<u64>,
) -> NativeEngine {
    let path = model_path();
    let model = GgufModel::open(&path).expect("open split GGUF");
    let layout = ModelLayout::from_gguf(&model)
        .expect("parse model layout")
        .expect("qwen4exp has MoE experts");
    let tun = tunables(desc, overrides);
    let mut base_pl = Placement::new(model.shards.clone());
    base_pl.n_moe_layers = layout.n_moe_layers as usize;
    base_pl.n_experts = layout.n_experts as usize;
    let engine_vram = desc
        .vram_bytes_with(&path, ctx, &tun, Some(&base_pl))
        .expect("vram_bytes_with");
    let hw = torsion_hw::detect();
    let mut req = PlanRequest::new(u32::try_from(ctx).expect("ctx fits u32"));
    req.ram_budget = ram_budget;
    let plan = torsion_plan::plan(&hw, &layout, engine_vram, &req).expect("plan placement");

    base_pl.vram_expert_bytes = plan.vram_expert_bytes;
    base_pl.ram_expert_bytes = plan.ram_expert_bytes;
    base_pl.expert_tier = plan.expert_tier;

    let io = Arc::new(ShardIo::open(&base_pl.files).expect("open shard io"));
    desc.create_with(&path, plan.ctx as usize, &tun, Some(&base_pl), Some(io))
        .expect("qwen4exp engine creates")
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

fn reference_tasks() -> Vec<Task> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen4_35b_reference.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&text).expect("reference is JSON");
    v["tasks"]
        .as_array()
        .expect("tasks array")
        .iter()
        .map(|t| Task {
            name: t["name"].as_str().expect("task name").to_string(),
            prompt: ids(&t["prompt_tokens"]),
            greedy: ids(&t["greedy_tokens"]),
        })
        .collect()
}

fn task_by_name<'a>(tasks: &'a [Task], name: &str) -> &'a Task {
    tasks
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no task {name} in qwen4_35b_reference.json"))
}

fn sha256_f32(vals: &[f32]) -> String {
    let mut h = Sha256::new();
    for f in vals {
        h.update(f.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

fn greedy_decode(eng: &mut NativeEngine, prompt: &[i32], n_tokens: usize) -> Vec<i32> {
    let pf = eng.prefill(prompt, 0, &[], false).expect("prefill");
    let mut out = Vec::with_capacity(n_tokens);
    let mut tok = pf.first;
    out.push(tok);
    let mut pos = prompt.len();
    while out.len() < n_tokens {
        let next = eng.forward(&[tok], pos).expect("forward");
        tok = next[0];
        out.push(tok);
        pos += 1;
    }
    out
}

#[test]
#[ignore]
fn qwen4exp_loads_and_reports_info() {
    let _g = gpu();
    let desc = qwen4exp();
    assert_eq!(desc.architectures(), vec!["qwen4exp"]);
    assert_eq!(desc.min_compute(), 80);

    let eng = planned_create(&desc, GATE_CTX, &[], None);
    let info = eng.info();
    assert_eq!(info.vocab, 248_320);
    assert_eq!(info.n_layers, 40);
    assert_eq!(info.d_model, 2048);
    assert!(!info.has_mtp);
    assert_eq!(info.n_snapshot_slots, 0);
    assert!(info.vram_bytes > 0);
}

#[test]
#[ignore]
fn qwen4exp_short_prompt_matches_llama() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = reference_tasks();
    let task = task_by_name(&tasks, "implement");
    let mut eng = planned_create(&desc, GATE_CTX, &[], None);
    let got = greedy_decode(&mut eng, &task.prompt, task.greedy.len());
    assert_eq!(got, task.greedy, "implement prompt greedy mismatch");
}

#[test]
#[ignore]
fn qwen4exp_placement_does_not_change_bits() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = reference_tasks();
    let task = task_by_name(&tasks, "implement");
    let path = model_path();
    let model = GgufModel::open(&path).expect("open split GGUF");
    let layout = ModelLayout::from_gguf(&model)
        .expect("layout")
        .expect("MoE layout");
    let tun = tunables(&desc, &[]);

    // 1. Default planner placement
    let sha_default = {
        let mut eng = planned_create(&desc, 4096, &[], None);
        let pf = eng.prefill(&task.prompt, 0, &[], true).expect("prefill");
        sha256_f32(pf.logits.as_deref().expect("logits"))
    };

    // 2. VRAM cache of exactly one layer's 256 experts
    let max_layer_bytes = *layout.expert_bytes.iter().max().expect("layers");
    let sha_one_layer = {
        let mut pl = Placement::new(model.shards.clone());
        pl.n_moe_layers = layout.n_moe_layers as usize;
        pl.n_experts = layout.n_experts as usize;
        pl.vram_expert_bytes = max_layer_bytes;
        pl.ram_expert_bytes = 0;
        pl.expert_tier = vec![TIER_FILE; pl.n_moe_layers * pl.n_experts];
        let io = Arc::new(ShardIo::open(&pl.files).expect("io"));
        let mut eng = desc
            .create_with(&path, 4096, &tun, Some(&pl), Some(io))
            .expect("create 1-layer cache");
        let pf = eng.prefill(&task.prompt, 0, &[], true).expect("prefill");
        sha256_f32(pf.logits.as_deref().expect("logits"))
    };

    // 3. RAM budget forcing roughly a third of the experts to the file tier
    let total_exp: u64 = layout.expert_bytes.iter().sum();
    let two_thirds = total_exp * 2 / 3;
    let sha_two_thirds_ram = {
        let mut eng = planned_create(&desc, 4096, &[], Some(two_thirds));
        let pf = eng.prefill(&task.prompt, 0, &[], true).expect("prefill");
        sha256_f32(pf.logits.as_deref().expect("logits"))
    };

    assert_eq!(
        sha_default, sha_one_layer,
        "1-layer VRAM cache changed bits"
    );
    assert_eq!(
        sha_default, sha_two_thirds_ram,
        "2/3 RAM budget changed bits"
    );
}

#[test]
#[ignore]
fn qwen4exp_expert_stats_add_up() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = reference_tasks();
    let task = task_by_name(&tasks, "implement");
    let mut eng = planned_create(&desc, 4096, &[], None);
    let pf = eng.prefill(&task.prompt, 0, &[], false).expect("prefill");
    let _ = eng
        .forward(&[pf.first], task.prompt.len())
        .expect("forward");

    let stats = eng.expert_stats().expect("expert_stats");
    let cols = (task.prompt.len() + 1) as u64;
    let expected_total = 8 * cols * 40;
    let total_hits = stats.hits[0] + stats.hits[1] + stats.hits[2];
    assert_eq!(
        total_hits, expected_total,
        "hits {:?} != 8 * {cols} * 40",
        stats.hits
    );
    assert_eq!(stats.layer_hits.len(), 40);
    for (l, lh) in stats.layer_hits.iter().enumerate() {
        assert_eq!(lh[0] + lh[1] + lh[2], 8 * cols, "layer {l} hits mismatch");
    }
}

#[test]
#[ignore]
fn qwen4exp_tiny_ram_budget_fails_cleanly() {
    let _g = gpu();
    let desc = qwen4exp();
    let path = model_path();
    let model = GgufModel::open(&path).expect("open split GGUF");
    let layout = ModelLayout::from_gguf(&model)
        .expect("layout")
        .expect("MoE layout");
    let max_layer_bytes = *layout.expert_bytes.iter().max().expect("layers");

    let mut pl = Placement::new(model.shards.clone());
    pl.n_moe_layers = layout.n_moe_layers as usize;
    pl.n_experts = layout.n_experts as usize;
    pl.vram_expert_bytes = max_layer_bytes;
    // Mark all experts TIER_RAM while giving a tiny 1 MiB RAM budget: must fail cleanly with Oom.
    pl.ram_expert_bytes = 1 << 20;
    pl.expert_tier = vec![TIER_RAM; pl.n_moe_layers * pl.n_experts];
    let io = Arc::new(ShardIo::open(&pl.files).expect("io"));
    let err = match desc.create_with(&path, 4096, &tunables(&desc, &[]), Some(&pl), Some(io)) {
        Ok(_) => panic!("expected tiny RAM budget to fail with Status::Oom"),
        Err(e) => e,
    };
    assert_eq!(err.status, Status::Oom, "got {err}");
}

#[test]
#[ignore]
fn qwen4exp_long_prefill_is_chunk_independent() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = reference_tasks();
    // "write tests" is 2378 tokens -> crosses rank 2050 (sparse QSA indexer active).
    let task = task_by_name(&tasks, "write tests");
    assert!(task.prompt.len() > 2051);

    let mut shas = Vec::new();
    for pf_cols in [2048, 1000, 130] {
        let mut eng = planned_create(&desc, 4096, &[("pf_cols", pf_cols)], None);
        let pf = eng.prefill(&task.prompt, 0, &[], true).expect("prefill");
        shas.push((pf_cols, sha256_f32(pf.logits.as_deref().expect("logits"))));
    }
    assert_eq!(shas[0].1, shas[1].1, "pf_cols 2048 vs 1000 mismatch");
    assert_eq!(shas[0].1, shas[2].1, "pf_cols 2048 vs 130 mismatch");
}

#[test]
#[ignore]
fn qwen4exp_matches_llama_on_all_prompts() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = reference_tasks();
    let mut eng = planned_create(&desc, GATE_CTX, &[], None);
    for task in &tasks {
        let got = greedy_decode(&mut eng, &task.prompt, task.greedy.len());
        assert_eq!(got, task.greedy, "task `{}` greedy mismatch", task.name);
    }
}

#[test]
#[ignore]
fn qwen4exp_prefill_matches_forward() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = reference_tasks();
    let task = task_by_name(&tasks, "implement");
    let mut eng = planned_create(&desc, 4096, &[], None);

    let pf = eng.prefill(&task.prompt, 0, &[], false).expect("prefill");
    // Drop and recreate fresh engine to run token-by-token forward from pos = 0.
    drop(eng);
    let mut eng = planned_create(&desc, 4096, &[], None);
    let mut last_argmax = -1;
    for (pos, &tok) in task.prompt.iter().enumerate() {
        let out = eng.forward(&[tok], pos).expect("forward");
        last_argmax = out[0];
    }
    assert_eq!(
        pf.first, last_argmax,
        "prefill argmax != token-by-token forward argmax"
    );
}

#[test]
#[ignore]
fn qwen4exp_prefill_is_bit_identical_across_tunables() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = reference_tasks();
    let task = task_by_name(&tasks, "implement");

    let base = {
        let mut eng = planned_create(&desc, 4096, &[("pf_cols", 2048), ("gemv_cols", 8)], None);
        let pf = eng.prefill(&task.prompt, 0, &[], true).expect("prefill");
        sha256_f32(pf.logits.as_deref().expect("logits"))
    };

    for pf_cols in [64, 130, 1000] {
        let mut eng = planned_create(&desc, 4096, &[("pf_cols", pf_cols)], None);
        let pf = eng.prefill(&task.prompt, 0, &[], true).expect("prefill");
        let sha = sha256_f32(pf.logits.as_deref().expect("logits"));
        assert_eq!(sha, base, "pf_cols={pf_cols} differed from default");
    }

    for gemv_cols in [1, 2, 3, 4, 8, 16] {
        let mut eng = planned_create(&desc, 4096, &[("gemv_cols", gemv_cols)], None);
        let pf = eng.prefill(&task.prompt, 0, &[], true).expect("prefill");
        let sha = sha256_f32(pf.logits.as_deref().expect("logits"));
        assert_eq!(sha, base, "gemv_cols={gemv_cols} differed from default");
    }
}
