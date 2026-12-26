use torsion_gguf::testutil::GgufBuilder;
use torsion_gguf::{GgmlType, GgufModel, Value};
use torsion_hw::{CpuInfo, GpuBackend, GpuInfo, HardwareProfile, RamInfo};
use torsion_plan::{
    HOST_RUNTIME_BYTES, ModelLayout, Plan, PlanError, PlanRequest, TIER_FILE, TIER_RAM, TIER_VRAM,
    pinned_ram_cap, plan,
};

const GB: u64 = 1_000_000_000;
const MIB: u64 = 1 << 20;

/// A Windows machine whose physical RAM is `ram_available` + 8 GB.
fn hw(vram_total: u64, vram_free: Option<u64>, ram_available: u64) -> HardwareProfile {
    HardwareProfile {
        os: "windows".into(),
        arch: "x86_64".into(),
        cpu: CpuInfo {
            vendor: "x".into(),
            brand: "x".into(),
            physical_cores: 8,
            logical_cores: 16,
            features: vec![],
        },
        ram: RamInfo {
            total_bytes: ram_available + 8 * GB,
            available_bytes: ram_available,
        },
        gpus: vec![GpuInfo {
            index: 0,
            backend: GpuBackend::Cuda,
            name: "gpu".into(),
            compute_capability: (8, 9),
            vram_total_bytes: vram_total,
            vram_free_bytes: vram_free,
            sm_count: 46,
            mem_bus_width_bits: 128,
            mem_clock_khz: 9_000_000,
            pcie_gen: Some(4),
            pcie_width: Some(16),
            driver_version: "1".into(),
        }],
        notes: vec![],
        measured: None,
    }
}

/// Qwen4 Q4_K_M trunk (facts 2.2): 8 layers of 1,835,008 B experts, 24 of 1,900,544 B, 8 of
/// 2,301,952 B; 256 experts each.
fn q4_layout() -> ModelLayout {
    let per = |b: u64| 256 * b;
    let mut expert_bytes = Vec::new();
    expert_bytes.extend(std::iter::repeat_n(per(1_835_008), 8));
    expert_bytes.extend(std::iter::repeat_n(per(1_900_544), 24));
    expert_bytes.extend(std::iter::repeat_n(per(2_301_952), 8));
    ModelLayout {
        dense_vram_bytes: 2_560_365_056,
        n_moe_layers: 40,
        n_experts: 256,
        expert_bytes,
        table_bytes: 11_869_892_608,
        kv_bytes_per_token: 25_600,
        // token_embd (Q5_K, 248,320 x 1,408 B) + 16 x 2,301,952 B of staging + 64 MiB.
        host_pinned_bytes: 349_634_560 + 16 * 2_301_952 + 64 * MIB,
    }
}

/// The author's machine: 32 GB of RAM (33,412,775,936 B physical) with `ram_available` free.
fn author_hw(ram_available: u64) -> HardwareProfile {
    let mut h = hw(8_600_000_000, None, ram_available);
    h.ram.total_bytes = 33_412_775_936;
    h
}

fn total_experts(l: &ModelLayout) -> u64 {
    l.expert_bytes.iter().sum()
}

fn req(ctx: u32) -> PlanRequest {
    PlanRequest {
        ctx,
        ram_budget: None,
        ram_safety: 2 * GB,
        vram_reserve: 256 * MIB,
        expert_uses: None,
    }
}

fn count(tiers: &[u8], t: u8) -> usize {
    tiers.iter().filter(|x| **x == t).count()
}

fn ram_bytes_of(l: &ModelLayout, tiers: &[u8]) -> u64 {
    let n = l.n_experts as usize;
    tiers
        .iter()
        .enumerate()
        .filter(|(_, t)| **t == TIER_RAM)
        .map(|(i, _)| l.expert_bytes[i / n] / n as u64)
        .sum()
}

/// The RAM tier takes `budget` bytes to within one expert per layer: pinned memory up to `pin_cap`,
/// ordinary memory for the rest.
fn assert_split(p: &Plan, l: &ModelLayout, pin_cap: u64, budget: u64) {
    let slack = 40 * 2_301_952;
    let total = ram_bytes_of(l, &p.expert_tier);
    assert_eq!(p.ram_bytes(), total);
    assert_eq!(p.ram_expert_bytes + p.ram_pageable_bytes, total);
    assert!(total <= budget && total + slack > budget, "{total}");
    let pinned = pin_cap.min(total);
    assert!(
        p.ram_expert_bytes <= pinned && p.ram_expert_bytes + slack > pinned,
        "{} of {pinned} pinned",
        p.ram_expert_bytes
    );
}

/// 20 GB free, of which 2 GB stay free and the engine itself takes some: as much as the cap allows is
/// pinned, and the rest of the budget is ordinary memory. An explicit budget is the experts' alone.
#[test]
fn ordinary_memory_takes_what_may_not_be_pinned() {
    let l = q4_layout();
    let pin_cap = 33_412_775_936 * 45 / 100 - l.host_pinned_bytes;
    let hw = author_hw(20 * GB);
    let p = plan(&hw, &l, 4 * GB, &req(32768)).unwrap();
    let own = l.host_pinned_bytes + HOST_RUNTIME_BYTES;
    assert_split(&p, &l, pin_cap, 18 * GB - own);
    assert!(p.ram_pageable_bytes > 2 * GB, "{p:?}");

    // The plan prints both sizes.
    let line = p.to_string();
    for part in [
        format!("RAM tier {} MiB", p.ram_bytes() >> 20),
        format!("{} MiB pinned", p.ram_expert_bytes >> 20),
        format!("{} MiB ordinary", p.ram_pageable_bytes >> 20),
    ] {
        assert!(line.contains(&part), "no `{part}` in: {line}");
    }

    // `--ram-budget` bounds the sum of the two, above the cap and below it.
    let mut r = req(32768);
    r.ram_budget = Some(17 * GB);
    assert_split(&plan(&hw, &l, 4 * GB, &r).unwrap(), &l, pin_cap, 17 * GB);
    r.ram_budget = Some(6 * GB);
    let p = plan(&hw, &l, 4 * GB, &r).unwrap();
    assert_split(&p, &l, pin_cap, 6 * GB);
    assert_eq!(p.ram_pageable_bytes, 0);
}

/// With little free RAM the whole tier stays within it, less the margin, and can all be pinned.
#[test]
fn the_ram_tier_stays_within_the_free_ram() {
    let l = q4_layout();
    let p = plan(&author_hw(8 * GB), &l, 4 * GB, &req(32768)).unwrap();
    let own = l.host_pinned_bytes + HOST_RUNTIME_BYTES;
    assert_split(&p, &l, u64::MAX, 6 * GB - own);
    assert_eq!(p.ram_pageable_bytes, 0);
    // Less than the margin: no RAM tier.
    let p = plan(&author_hw(GB), &l, 4 * GB, &req(32768)).unwrap();
    assert_eq!(p.ram_bytes(), 0);
    assert!(p.expert_tier.iter().all(|t| *t == TIER_FILE));
}

/// The engine pins experts in the order (expert, layer) until the pinned size is used up. The plan's
/// pinned size is exactly what that order fills, so the rest fits the ordinary size exactly.
#[test]
fn the_pinned_size_ends_between_two_experts_of_the_engines_order() {
    let l = q4_layout();
    let mut counted = req(32768);
    counted.expert_uses = Some((0..40 * 256).map(|i| i * 7919 % 1009).collect());
    for r in [req(32768), counted] {
        let p = plan(&author_hw(20 * GB), &l, 4 * GB, &r).unwrap();
        let mut left = p.ram_expert_bytes;
        let mut rest = 0;
        for x in 0..256 {
            for layer in 0..40 {
                if p.expert_tier[layer * 256 + x] != TIER_RAM {
                    continue;
                }
                let bytes = l.expert_bytes[layer] / 256;
                if left == 0 {
                    rest += bytes;
                } else {
                    left = left.checked_sub(bytes).expect("ends between two experts");
                }
            }
        }
        assert_eq!((left, rest), (0, p.ram_pageable_bytes));
    }
}

/// With use counts, each layer keeps its share of the RAM and gives it to its most used experts; equal
/// ones go by number. The pinned size still ends between two experts of the engine's order.
#[test]
fn the_most_used_experts_of_each_layer_get_ram_first() {
    let l = q4_layout();
    let hw = author_hw(12 * GB);
    let plain = plan(&hw, &l, 4 * GB, &req(32768)).unwrap();
    let mut r = req(32768);
    // Layer 0 has no counts; elsewhere the last experts are used most.
    let uses = |i: usize| if i < 256 { 0 } else { (i % 256) as u64 };
    r.expert_uses = Some((0..40 * 256).map(uses).collect());
    let p = plan(&hw, &l, 4 * GB, &r).unwrap();
    for layer in 0..40 {
        let tiers = &p.expert_tier[layer * 256..][..256];
        let n = count(tiers, TIER_RAM);
        assert_eq!(n, count(&plain.expert_tier[layer * 256..][..256], TIER_RAM));
        assert!(n > 0 && n < 256);
        let first = if layer == 0 { 0 } else { 256 - n };
        let want = |x: usize| (first..first + n).contains(&x);
        assert!((0..256).all(|x| (tiers[x] == TIER_RAM) == want(x)));
    }
    assert_eq!(p.ram_bytes(), plain.ram_bytes());
    assert_eq!(p.ram_bytes(), ram_bytes_of(&l, &p.expert_tier));
}

/// Counts of another model are refused, not guessed at.
#[test]
fn use_counts_must_have_the_models_shape() {
    let mut r = req(32768);
    r.expert_uses = Some(vec![1; 40 * 256 - 1]);
    let e = plan(&author_hw(12 * GB), &q4_layout(), 4 * GB, &r).unwrap_err();
    assert!(matches!(e, PlanError::BadRequest(_)), "{e}");
}

#[test]
fn author_machine_q4() {
    let l = q4_layout();
    // 8.6 GB card, 20.3 GB of RAM available; the engine needs 4.0 GB at context 32768.
    let p = plan(&author_hw(20_300_000_000), &l, 4 * GB, &req(32768)).unwrap();
    assert_eq!(p.ctx, 32768);
    assert!(p.vram_expert_bytes >= l.expert_bytes[39], "{p:?}");
    assert_eq!(p.vram_expert_bytes, 8_600_000_000 - 4 * GB - 256 * MIB);
    // RAM tier: 20.3 - 2 = 18.3 GB, less 453.6 MB the engine pins for itself and 268.4 MB for the
    // CUDA runtime. Windows pins at most 45% of 33.4 GB (15.04 GB), less the
    // engine's 453.6 MB of other pinned memory: 14.58 GB. The rest is ordinary memory.
    let pin_cap = 33_412_775_936 * 45 / 100 - l.host_pinned_bytes;
    assert_eq!(pin_cap, 14_582_174_515);
    assert_split(&p, &l, pin_cap, 18_300_000_000 - 453_574_656 - 268_435_456);
    assert!(
        p.notes.iter().any(|n| n.contains("45% of physical RAM")),
        "{:?}",
        p.notes
    );
    assert!(count(&p.expert_tier, TIER_FILE) > 0);
    assert_eq!(count(&p.expert_tier, TIER_VRAM), 0);
    assert!(!p.all_in_vram());
    // The lowest ids of each layer are the RAM ones.
    for layer in p.expert_tier.chunks(256) {
        let k = layer.iter().filter(|t| **t == TIER_RAM).count();
        assert!(layer[..k].iter().all(|t| *t == TIER_RAM));
        assert!(layer[k..].iter().all(|t| *t == TIER_FILE));
    }
}

#[test]
fn big_gpu_everything_in_vram() {
    let l = q4_layout();
    let p = plan(
        &hw(40 * GB, Some(38 * GB), 20 * GB),
        &l,
        4 * GB,
        &req(32768),
    )
    .unwrap();
    assert_eq!(p.vram_expert_bytes, total_experts(&l));
    assert_eq!(p.ram_bytes(), 0);
    assert!(p.expert_tier.iter().all(|t| *t == TIER_VRAM));
    assert!(p.all_in_vram());
}

#[test]
fn ram_budget_override() {
    let l = q4_layout();
    let mut r = req(32768);
    r.ram_budget = Some(5 * GB);
    let p = plan(&hw(8_600_000_000, None, 20_300_000_000), &l, 4 * GB, &r).unwrap();
    assert!(p.ram_bytes() <= 5 * GB && p.ram_bytes() > 5 * GB - 40 * 2_301_952);
    // A zero budget puts everything in the file tier.
    r.ram_budget = Some(0);
    let p = plan(&hw(8_600_000_000, None, 20_300_000_000), &l, 4 * GB, &r).unwrap();
    assert_eq!(p.ram_bytes(), 0);
    assert!(p.expert_tier.iter().all(|t| *t == TIER_FILE));
    // A budget above the available RAM is taken, with a note.
    r.ram_budget = Some(30 * GB);
    let p = plan(&hw(8_600_000_000, None, 20_300_000_000), &l, 4 * GB, &r).unwrap();
    assert_eq!(p.ram_bytes(), total_experts(&l));
    assert!(
        p.notes.iter().any(|n| n.contains("available")),
        "{:?}",
        p.notes
    );
}

#[test]
fn too_small_vram_does_not_fit() {
    let l = q4_layout();
    // Room for the engine but not one layer's experts (589,299,712 B) on top.
    let err = plan(&hw(4_500_000_000, None, 20 * GB), &l, 4 * GB, &req(32768)).unwrap_err();
    match &err {
        PlanError::DoesNotFit {
            needed_vram,
            available_vram,
            ctx,
            ..
        } => {
            assert_eq!(*available_vram, 4_500_000_000);
            assert_eq!(*ctx, 32768);
            assert_eq!(*needed_vram, 4 * GB + 256 * MIB + 589_299_712);
        }
        e => panic!("{e:?}"),
    }
    let msg = err.to_string();
    assert!(msg.contains("4500000000") || msg.contains("4.5"), "{msg}");
    // No GPU at all.
    let mut h = hw(8 * GB, None, 20 * GB);
    h.gpus.clear();
    assert!(matches!(
        plan(&h, &l, 4 * GB, &req(32768)),
        Err(PlanError::NoGpu)
    ));
}

#[test]
fn context_falls_back_to_power_of_two() {
    let l = q4_layout();
    let kv = l.kv_bytes_per_token;
    // The engine needs 4 GB at 262144 tokens; each halving frees kv * delta bytes.
    let engine_at_256k = 4 * GB + 262_144 * kv; // grows with ctx
    let p = plan(
        &hw(9 * GB, None, 20 * GB),
        &l,
        engine_at_256k,
        &req(262_144),
    )
    .unwrap();
    // Cache must hold one layer: 9e9 - 256MiB - need(c) >= 589,299,712.
    assert!(
        p.ctx.is_power_of_two() && p.ctx >= 32768 && p.ctx < 262_144,
        "{}",
        p.ctx
    );
    let need = |c: u64| engine_at_256k - (262_144 - c) * kv + 256 * MIB + l.expert_bytes[39];
    assert!(need(p.ctx as u64) <= 9 * GB);
    assert!(need(2 * p.ctx as u64) > 9 * GB, "not the largest that fits");
    assert!(
        p.notes.iter().any(|n| n.contains("context")),
        "{:?}",
        p.notes
    );
    // A non power of two request that fits is kept as it is.
    let p = plan(&hw(40 * GB, None, 20 * GB), &l, 4 * GB, &req(40_000)).unwrap();
    assert_eq!(p.ctx, 40_000);
    // Never below 32768: a card that fits only 16384 does not fit.
    let engine = 4 * GB + 32_768 * kv;
    let avail = engine + 256 * MIB + l.expert_bytes[39] - 1;
    let err = plan(&hw(avail, None, 20 * GB), &l, engine, &req(32768)).unwrap_err();
    assert!(
        matches!(err, PlanError::DoesNotFit { ctx: 32768, .. }),
        "{err:?}"
    );
}

#[test]
fn tiers_are_exclusive_and_cover_every_expert() {
    let l = q4_layout();
    for (vram, ram, budget) in [
        (8_600_000_000u64, 20_300_000_000u64, None),
        (8_600_000_000, 20_300_000_000, Some(7 * GB)),
        (8_600_000_000, 100 * GB, None),
        (40 * GB, 20 * GB, None),
    ] {
        let mut r = req(32768);
        r.ram_budget = budget;
        let p = plan(&hw(vram, None, ram), &l, 4 * GB, &r).unwrap();
        assert_eq!(p.expert_tier.len(), 40 * 256);
        let (v, m, f) = (
            count(&p.expert_tier, TIER_VRAM),
            count(&p.expert_tier, TIER_RAM),
            count(&p.expert_tier, TIER_FILE),
        );
        assert_eq!(v + m + f, 40 * 256);
        assert_eq!(p.expert_tier.iter().filter(|t| **t > TIER_FILE).count(), 0);
    }
}

#[test]
fn free_vram_is_used_when_known() {
    let l = q4_layout();
    let p = plan(
        &hw(8_600_000_000, Some(7 * GB), 20 * GB),
        &l,
        4 * GB,
        &req(32768),
    )
    .unwrap();
    assert_eq!(p.vram_expert_bytes, 7 * GB - 4 * GB - 256 * MIB);
}

fn synthetic_gguf(dir: &std::path::Path) -> GgufModel {
    // 3 trunk layers + 1 MTP layer; 8 experts. Layer 1 is the full-attention one.
    let mut b = GgufBuilder::new()
        .kv("general.architecture", Value::String("qwen4exp".into()))
        .kv("qwen4exp.block_count", Value::U32(4))
        .kv("qwen4exp.nextn_predict_layers", Value::U32(1))
        .kv("qwen4exp.expert_count", Value::U32(8))
        .kv("qwen4exp.attention.head_count_kv", Value::U32(2))
        .kv("qwen4exp.attention.key_length", Value::U32(32))
        .kv("qwen4exp.attention.value_length", Value::U32(32))
        .kv("qwen4exp.attention.indexer.key_length", Value::U32(32))
        .tensor("token_embd.weight", &[32, 10], GgmlType::Q8_0)
        .tensor("per_layer_token_embd.weight", &[32, 100], GgmlType::Q8_0)
        .tensor("output.weight", &[32, 10], GgmlType::Q8_0);
    for l in 0..4u32 {
        b = b
            .tensor(
                &format!("blk.{l}.ffn_gate_inp.weight"),
                &[32, 8],
                GgmlType::F32,
            )
            .tensor(
                &format!("blk.{l}.ffn_gate_exps.weight"),
                &[32, 16, 8],
                GgmlType::Q8_0,
            )
            .tensor(
                &format!("blk.{l}.ffn_up_exps.weight"),
                &[32, 16, 8],
                GgmlType::Q8_0,
            )
            .tensor(
                &format!("blk.{l}.ffn_down_exps.weight"),
                &[16, 32, 8],
                GgmlType::Q8_0,
            );
    }
    b = b
        .tensor("blk.1.attn_k.weight", &[32, 64], GgmlType::Q8_0)
        .tensor("blk.1.indexer.k_proj.weight", &[32, 32], GgmlType::F16)
        .tensor("blk.3.attn_k.weight", &[32, 64], GgmlType::Q8_0);
    let p = dir.join("m.gguf");
    std::fs::write(&p, b.build()).unwrap();
    GgufModel::open(&p).unwrap()
}

#[test]
fn layout_from_gguf_skips_the_mtp_layer() {
    let dir = tempfile::tempdir().unwrap();
    let m = synthetic_gguf(dir.path());
    let l = ModelLayout::from_gguf(&m)
        .unwrap()
        .expect("a model with experts");
    assert_eq!(l.n_moe_layers, 3);
    assert_eq!(l.n_experts, 8);
    // Q8_0: 34 B per 32 values; gate 32*16*8 = 16 blocks... = 512*8/32 blocks.
    let one = 3 * (32 * 16 * 8 / 32) * 34;
    assert_eq!(l.expert_bytes, vec![one; 3]);
    // Tables: token_embd (10 rows) + the n-gram table (100 rows) of one block each.
    assert_eq!(l.table_bytes, (10 + 100) * 34);
    // Dense = output + routers of the trunk + layer 1's attention + indexer; no MTP tensors.
    let dense = 10 * 34 + 3 * (8 * 32 * 4) + (64 * 32 / 32) * 34 + 32 * 32 * 2;
    assert_eq!(l.dense_vram_bytes, dense as u64);
    // One full-attention trunk layer: K and V of 2 heads x 32 x 2 B each, plus the indexer's
    // 2 x 32 halves of 2 B.
    assert_eq!(l.kv_bytes_per_token, 2 * (32 + 32) * 2 + 2 * 32 * 2);
    // Pinned besides the RAM tier: token_embd, 16 staging slots of one expert, the host buffers.
    assert_eq!(
        l.host_pinned_bytes,
        10 * 34 + 16 * (one / 8) + torsion_plan::HOST_BUFFER_BYTES
    );
}

#[test]
fn a_dense_model_has_no_layout() {
    let dir = tempfile::tempdir().unwrap();
    let b = GgufBuilder::new()
        .kv("general.architecture", Value::String("qwen35".into()))
        .tensor("blk.0.ffn_down.weight", &[32, 32], GgmlType::Q8_0);
    let p = dir.path().join("d.gguf");
    std::fs::write(&p, b.build()).unwrap();
    let m = GgufModel::open(&p).unwrap();
    assert!(ModelLayout::from_gguf(&m).unwrap().is_none());
}

#[test]
fn pinned_memory_is_capped_by_os() {
    let l = q4_layout();
    // Windows, 32 GB with 30 GB free: 45% is 14.4 GB.
    let mut h = hw(8_600_000_000, None, 30 * GB);
    h.ram.total_bytes = 32 * GB;
    assert_eq!(pinned_ram_cap(&h), 14_400_000_000);
    let p = plan(&h, &l, 4 * GB, &req(32768)).unwrap();
    // Every expert is in RAM, 14.4 GB less the engine's other pinned memory of them pinned.
    assert_split(
        &p,
        &l,
        14_400_000_000 - l.host_pinned_bytes,
        total_experts(&l),
    );
    assert!(count(&p.expert_tier, TIER_FILE) == 0);
    // Linux keeps 70%: 22.4 GB, more than the 20.15 GB of experts, so every expert is pinned.
    h.os = "linux".into();
    assert_eq!(pinned_ram_cap(&h), 22_400_000_000);
    let p = plan(&h, &l, 4 * GB, &req(32768)).unwrap();
    assert_eq!(p.ram_expert_bytes, total_experts(&l));
    assert!(
        !p.notes.iter().any(|n| n.contains("physical RAM")),
        "{:?}",
        p.notes
    );
    // ...unless less is free: then the available RAM less the safety margin and the engine's own
    // memory is the bound.
    h.ram.available_bytes = 12 * GB;
    let p = plan(&h, &l, 4 * GB, &req(32768)).unwrap();
    let own = l.host_pinned_bytes + HOST_RUNTIME_BYTES;
    assert_split(&p, &l, u64::MAX, 10 * GB - own);
    // An explicit budget above the cap is taken; what may not be pinned is ordinary memory, with a
    // note.
    let mut r = req(32768);
    r.ram_budget = Some(19 * GB);
    let p = plan(&author_hw(20 * GB), &l, 4 * GB, &r).unwrap();
    assert_split(&p, &l, 14_582_174_515, 19 * GB);
    assert!(
        p.notes.iter().any(|n| n.contains("45% of physical RAM")),
        "{:?}",
        p.notes
    );
}

#[test]
fn ram_safety_margin_is_configurable() {
    let l = q4_layout();
    let mut r = req(32768);
    r.ram_safety = 6 * GB; // 20.3 - 6 = 14.3 GB for the engine, below the 45% cap of 64 GB
    let mut h = hw(8_600_000_000, None, 20_300_000_000);
    h.ram.total_bytes = 64 * GB;
    let p = plan(&h, &l, 4 * GB, &r).unwrap();
    let own = l.host_pinned_bytes + HOST_RUNTIME_BYTES;
    assert_split(&p, &l, u64::MAX, 14_300_000_000 - own);
    // An explicit budget wins over the margin.
    r.ram_budget = Some(5 * GB);
    let p = plan(&hw(8_600_000_000, None, 20_300_000_000), &l, 4 * GB, &r).unwrap();
    assert!(p.ram_expert_bytes <= 5 * GB);
}

#[test]
fn a_zero_context_is_a_request_error() {
    let l = q4_layout();
    let err = plan(&hw(8 * GB, None, 20 * GB), &l, 4 * GB, &req(0)).unwrap_err();
    assert!(matches!(err, PlanError::BadRequest(_)), "{err:?}");
}

#[test]
fn does_not_fit_reports_the_smallest_context_tried() {
    let l = q4_layout();
    let kv = l.kv_bytes_per_token;
    let engine_at_256k = 4 * GB + 262_144 * kv;
    let err = plan(
        &hw(4_500_000_000, None, 20 * GB),
        &l,
        engine_at_256k,
        &req(262_144),
    )
    .unwrap_err();
    let PlanError::DoesNotFit {
        ctx,
        needed_vram,
        engine_vram,
        ..
    } = err
    else {
        panic!("{err:?}")
    };
    assert_eq!(ctx, 32768);
    assert_eq!(engine_vram, 4 * GB + 32_768 * kv);
    assert_eq!(needed_vram, engine_vram + 256 * MIB + l.expert_bytes[39]);
}
