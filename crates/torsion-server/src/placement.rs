//! Placement for engines with routed experts: maps a model and the hardware to the
//! [`Placement`] the engine receives and the host read callback over the shards.
//!
//! Shared by `torsion serve` and `torsion bench`. A model without routed experts gets `None` and
//! is created the way it always was.

use std::path::Path;
use std::sync::Arc;

use torsion_gguf::{GgufFile, GgufModel};
use torsion_hw::HardwareProfile;
use torsion_plan::{ModelLayout, Plan, PlanError, PlanRequest};
use torsion_sys::engine::{EngineDesc, Tunable};
use torsion_sys::{Placement, ShardIo};

/// A placement ready to create an engine with.
pub struct Placed {
    pub placement: Placement,
    /// The tunables to create the engine with: those given to [`place`], and the RAM margin.
    pub tunables: Vec<i32>,
    pub io: Arc<ShardIo>,
    pub plan: Plan,
}

/// What a placement is asked for.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlaceRequest<'a> {
    pub ctx: usize,
    /// The tunables the engine will be created with; empty = the defaults.
    pub tunables: &'a [i32],
    /// See [`PlanRequest`].
    pub ram_budget: Option<u64>,
    pub ram_safety: u64,
    pub expert_uses: Option<&'a [u64]>,
}

/// Why no placement could be made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaceError {
    /// The model cannot run on this machine; the message names the sizes.
    DoesNotFit(String),
    /// Anything else (the engine's need could not be read, a shard could not be opened).
    Failed(String),
}

impl std::fmt::Display for PlaceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::DoesNotFit(m) | Self::Failed(m)) = self;
        f.write_str(m)
    }
}

/// Plans the placement of `model` on `hw`. `engine_vram` returns the engine's VRAM need at the
/// requested context for a placement with no expert cache (the engine's `vram_bytes_with`).
/// `None` for a model without routed experts. `hw` is called only for a model that has some (a dense
/// model never pays for hardware detection).
pub fn plan_placement(
    model: &GgufModel,
    hw: &dyn Fn() -> HardwareProfile,
    want: &PlaceRequest<'_>,
    engine_vram: &mut dyn FnMut(&Placement) -> Result<u64, String>,
) -> Result<Option<(Placement, Plan)>, PlaceError> {
    let layout = match ModelLayout::from_gguf(model) {
        Ok(Some(l)) => l,
        Ok(None) => return Ok(None),
        Err(e) => return Err(PlaceError::Failed(e.to_string())),
    };
    let mut placement = Placement::new(model.shards.clone());
    placement.n_moe_layers = layout.n_moe_layers as usize;
    placement.n_experts = layout.n_experts as usize;
    let need = engine_vram(&placement).map_err(PlaceError::Failed)?;
    let ctx =
        u32::try_from(want.ctx).map_err(|_| PlaceError::Failed(format!("context {}", want.ctx)))?;
    let mut req = PlanRequest::new(ctx);
    req.ram_budget = want.ram_budget;
    req.ram_safety = want.ram_safety;
    req.expert_uses = want.expert_uses.map(<[u64]>::to_vec);
    let plan = torsion_plan::plan(&hw(), &layout, need, &req).map_err(|e| match e {
        PlanError::BadLayout(_) | PlanError::BadRequest(_) => PlaceError::Failed(e.to_string()),
        e => PlaceError::DoesNotFit(e.to_string()),
    })?;
    placement.vram_expert_bytes = plan.vram_expert_bytes;
    placement.ram_expert_bytes = plan.ram_expert_bytes;
    placement.ram_pageable_bytes = plan.ram_pageable_bytes;
    placement.expert_tier = plan.expert_tier.clone();
    Ok(Some((placement, plan)))
}

/// [`plan_placement`] for the GGUF at `gguf` on this machine's current hardware, with the shard
/// reader opened.
///
/// When the model cannot be opened (a missing or bad shard, say), a model that needs a placement
/// (its first file names routed experts or a split) gets that error; anything else gets `None`,
/// and the engine reports the file itself, as for a dense model.
pub fn place(
    engine: &EngineDesc,
    gguf: &Path,
    hw: &dyn Fn() -> HardwareProfile,
    want: &PlaceRequest<'_>,
) -> Result<Option<Placed>, PlaceError> {
    let model = match GgufModel::open(gguf) {
        Ok(m) => m,
        Err(e) if needs_placement(gguf) => {
            return Err(PlaceError::Failed(format!(
                "cannot open the model `{}`: {e}",
                gguf.display()
            )));
        }
        Err(_) => return Ok(None),
    };
    let mut need = |p: &Placement| {
        engine
            .vram_bytes_with(gguf, want.ctx, want.tunables, Some(p))
            .map_err(|e| format!("cannot size the engine for `{}`: {e}", gguf.display()))
    };
    let Some((placement, plan)) = plan_placement(&model, hw, want, &mut need)? else {
        return Ok(None);
    };
    let io = ShardIo::open(&placement.files)
        .map_err(|e| PlaceError::Failed(format!("cannot open the model files: {e}")))?;
    Ok(Some(Placed {
        placement,
        tunables: with_ram_margin(&engine.tunables(), want.tunables, want.ram_safety),
        io: Arc::new(io),
        plan,
    }))
}

/// `values` (empty = the defaults) with the engine's `ram_margin_mib` set to `margin` bytes, if it has
/// that tunable. An engine that looks at the available RAM again when it allocates its RAM tier then
/// leaves the margin the tier was planned with, or gives an explicit budget less than it asks for.
fn with_ram_margin(tunables: &[Tunable], values: &[i32], margin: u64) -> Vec<i32> {
    let mut v = values.to_vec();
    if let Some(i) = tunables.iter().position(|t| t.name == "ram_margin_mib") {
        if v.is_empty() {
            v = tunables.iter().map(|t| t.default).collect();
        }
        v[i] = i32::try_from(margin.div_ceil(1 << 20))
            .unwrap_or(i32::MAX)
            .clamp(tunables[i].min, tunables[i].max);
    }
    v
}

/// Whether the first file of a model whose shards could not all be opened belongs to a model with
/// routed experts (or a split model, whose experts may sit in a later shard).
fn needs_placement(gguf: &Path) -> bool {
    let Ok(head) = GgufFile::open(gguf) else {
        return false;
    };
    let split = head
        .get("split.count")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        > 1;
    let experts = head.arch_u64("expert_count").unwrap_or(0) > 0
        || head.tensors.iter().any(|t| t.name.contains("_exps."));
    split || experts
}

#[cfg(test)]
mod tests {
    use super::*;
    use torsion_gguf::testutil::GgufBuilder;
    use torsion_gguf::{GgmlType, Value};
    use torsion_hw::{CpuInfo, GpuBackend, GpuInfo, RamInfo};
    use torsion_sys::engine::TunableKind;

    fn hw(vram: u64, ram: u64) -> HardwareProfile {
        HardwareProfile {
            os: "x".into(),
            arch: "x".into(),
            cpu: CpuInfo {
                vendor: "x".into(),
                brand: "x".into(),
                physical_cores: 1,
                logical_cores: 1,
                features: vec![],
            },
            ram: RamInfo {
                total_bytes: ram,
                available_bytes: ram,
            },
            gpus: vec![GpuInfo {
                index: 0,
                backend: GpuBackend::Cuda,
                name: "g".into(),
                compute_capability: (8, 9),
                vram_total_bytes: vram,
                vram_free_bytes: None,
                sm_count: 1,
                mem_bus_width_bits: 1,
                mem_clock_khz: 1,
                pcie_gen: None,
                pcie_width: None,
                driver_version: "1".into(),
            }],
            notes: vec![],
            measured: None,
        }
    }

    fn moe(dir: &Path) -> GgufModel {
        let mut b = GgufBuilder::new()
            .kv("general.architecture", Value::String("qwen4exp".into()))
            .kv("qwen4exp.block_count", Value::U32(3))
            .kv("qwen4exp.nextn_predict_layers", Value::U32(1))
            .tensor("output.weight", &[32, 10], GgmlType::Q8_0);
        for l in 0..3u32 {
            for n in ["gate", "up"] {
                b = b.tensor(
                    &format!("blk.{l}.ffn_{n}_exps.weight"),
                    &[32, 16, 8],
                    GgmlType::Q8_0,
                );
            }
            b = b.tensor(
                &format!("blk.{l}.ffn_down_exps.weight"),
                &[16, 32, 8],
                GgmlType::Q8_0,
            );
        }
        let p = dir.join("m.gguf");
        std::fs::write(&p, b.build()).unwrap();
        GgufModel::open(&p).unwrap()
    }

    #[test]
    fn a_model_with_experts_gets_a_placement() {
        let dir = tempfile::tempdir().unwrap();
        let m = moe(dir.path());
        // Two trunk layers of 8 experts x 3 x 544 B = 13,056 B each.
        let layer = 8 * 3 * 544u64;
        let mut seen = None;
        let mut need = |p: &Placement| {
            seen = Some((p.n_moe_layers, p.n_experts, p.vram_expert_bytes));
            Ok(1000)
        };
        // VRAM for the engine, the reserve and exactly one layer plus a half.
        let vram = 1000 + torsion_plan::DEFAULT_VRAM_RESERVE + layer + layer / 2;
        let (p, plan) = plan_placement(
            &m,
            &|| hw(vram, 1 << 30),
            &want(Some(10_000), 2_000_000_000),
            &mut need,
        )
        .unwrap()
        .expect("placement");
        assert_eq!(seen, Some((2, 8, 0)), "the engine is sized with no cache");
        assert_eq!(p.files, m.shards);
        assert_eq!((p.n_moe_layers, p.n_experts), (2, 8));
        assert_eq!(p.expert_tier.len(), 16);
        assert_eq!(p.vram_expert_bytes, layer + layer / 2);
        assert_eq!(p.ram_expert_bytes, plan.ram_expert_bytes);
        assert!(p.ram_expert_bytes <= 10_000 && p.ram_expert_bytes > 0);
        assert_eq!(plan.ctx, 32768);
    }

    /// What the plan puts in ordinary memory reaches the engine as such.
    #[test]
    fn a_placement_has_both_parts_of_the_ram_tier() {
        let dir = tempfile::tempdir().unwrap();
        let m = moe(dir.path());
        let vram = 1000 + torsion_plan::DEFAULT_VRAM_RESERVE + 8 * 3 * 544;
        // 30,000 B of RAM: this OS lets at most 70% of it be pinned.
        let (p, plan) = plan_placement(
            &m,
            &|| hw(vram, 30_000),
            &want(Some(26_112), 0),
            &mut |_: &Placement| Ok(1000),
        )
        .unwrap()
        .expect("placement");
        assert!(plan.ram_pageable_bytes > 0, "{plan:?}");
        assert_eq!(p.ram_expert_bytes, plan.ram_expert_bytes);
        assert_eq!(p.ram_pageable_bytes, plan.ram_pageable_bytes);
        assert_eq!(p.ram_expert_bytes + p.ram_pageable_bytes, 26_112);
    }

    #[test]
    fn the_engine_gets_the_margin_the_plan_was_made_with() {
        let t = |name: &str, default| Tunable {
            name: name.into(),
            kind: TunableKind::Int,
            min: 0,
            max: 1 << 20,
            default,
        };
        let ts = [t("a", 7), t("ram_margin_mib", 1908)];
        assert_eq!(with_ram_margin(&ts, &[], 4_000_000_000), [7, 3815]);
        assert_eq!(with_ram_margin(&ts, &[5, 1908], 0), [5, 0]);
        // A margin that the user gave in MiB comes out as it was.
        assert_eq!(with_ram_margin(&ts, &[5, 3001], 3001 << 20), [5, 3001]);
        // An engine without it is created with what was given.
        assert!(with_ram_margin(&ts[..1], &[], 4_000_000_000).is_empty());
    }

    #[test]
    fn a_model_that_does_not_fit_names_the_sizes() {
        let dir = tempfile::tempdir().unwrap();
        let m = moe(dir.path());
        let mut need = |_: &Placement| Ok(5_000_000_000u64);
        let e = plan_placement(
            &m,
            &|| hw(1_000_000_000, 1 << 30),
            &want(None, 2_000_000_000),
            &mut need,
        )
        .expect_err("does not fit");
        let PlaceError::DoesNotFit(msg) = e else {
            panic!("{e:?}")
        };
        assert!(
            msg.contains("5000000000") && msg.contains("1000000000"),
            "{msg}"
        );
    }

    fn want(ram_budget: Option<u64>, ram_safety: u64) -> PlaceRequest<'static> {
        PlaceRequest {
            ctx: 32768,
            ram_budget,
            ram_safety,
            ..PlaceRequest::default()
        }
    }

    /// What a tuning run counted decides which experts start in RAM.
    #[test]
    fn the_use_counts_reach_the_plan() {
        let dir = tempfile::tempdir().unwrap();
        let m = moe(dir.path());
        let vram = 1000 + torsion_plan::DEFAULT_VRAM_RESERVE + 8 * 3 * 544;
        let mut uses = vec![0; 16];
        uses[5] = 9;
        uses[8 + 7] = 9;
        let mut w = want(Some(2 * 3 * 544), 0);
        w.expert_uses = Some(&uses);
        let (p, _) = plan_placement(&m, &|| hw(vram, 1 << 30), &w, &mut |_| Ok(1000))
            .unwrap()
            .expect("placement");
        let ram: Vec<usize> = (0..16)
            .filter(|i| p.expert_tier[*i] == torsion_plan::TIER_RAM)
            .collect();
        assert_eq!(ram, [5, 8 + 7]);
    }

    fn toy() -> EngineDesc {
        torsion_sys::engine::builtin_engines()
            .into_iter()
            .next()
            .expect("a built-in engine")
    }

    #[test]
    fn a_split_model_with_a_missing_shard_reports_the_open_error() {
        let dir = tempfile::tempdir().unwrap();
        let b = GgufBuilder::new()
            .kv("general.architecture", Value::String("qwen4exp".into()))
            .split(0, 2, 2)
            .tensor("output.weight", &[32, 10], GgmlType::Q8_0);
        let p = dir.path().join("m-00001-of-00002.gguf");
        std::fs::write(&p, b.build()).unwrap();
        let e = place(
            &toy(),
            &p,
            &|| panic!("no hardware detection for a model that cannot be opened"),
            &want(None, 2_000_000_000),
        )
        .err()
        .expect("the missing shard is an error");
        let PlaceError::Failed(msg) = e else {
            panic!("{e:?}")
        };
        assert!(msg.contains("missing shard 2 of 2"), "{msg}");
    }

    #[test]
    fn a_file_that_is_not_a_gguf_is_left_to_the_engine() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.gguf");
        std::fs::write(&p, b"not a gguf").unwrap();
        let got = place(
            &toy(),
            &p,
            &|| panic!("not detected"),
            &want(None, 2_000_000_000),
        );
        assert!(matches!(got, Ok(None)));
    }

    #[test]
    fn a_dense_model_gets_none() {
        let dir = tempfile::tempdir().unwrap();
        let b = GgufBuilder::new()
            .kv("general.architecture", Value::String("qwen35".into()))
            .tensor("blk.0.ffn_down.weight", &[32, 32], GgmlType::Q8_0);
        let p = dir.path().join("d.gguf");
        std::fs::write(&p, b.build()).unwrap();
        let m = GgufModel::open(&p).unwrap();
        let mut need = |_: &Placement| -> Result<u64, String> { panic!("not sized") };
        assert!(
            plan_placement(
                &m,
                &|| hw(1 << 33, 1 << 33),
                &want(None, 2_000_000_000),
                &mut need
            )
            .unwrap()
            .is_none()
        );
    }
}
