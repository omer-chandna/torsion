use torsion_catalog::{
    Budget, Catalog, CatalogFile, CatalogModel, CatalogQuant, Filters, FitClass, FitFilter,
    Recommendation, WeightBreakdown, estimate_tok_s, plan_preview,
};
use torsion_hw::{CpuInfo, GpuBackend, GpuInfo, HardwareProfile, RamInfo};

/// With nothing measured.
fn recommend(c: &Catalog, b: &Budget, f: &Filters) -> Vec<Recommendation> {
    torsion_catalog::recommend(c, b, f, &|_, _| None)
}

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

fn quant(name: &str, label: &str, dense: u64, expert: u64, table: u64) -> CatalogQuant {
    CatalogQuant {
        name: name.into(),
        label: label.into(),
        repo: "r/r".into(),
        revision: "rev".into(),
        files: vec![CatalogFile {
            path: format!("{name}.gguf"),
            size: dense + expert + table,
            sha256: "0".repeat(64),
        }],
        weights: WeightBreakdown {
            dense_bytes: dense,
            expert_bytes: expert,
            table_bytes: table,
        },
    }
}

fn model(id: &str, experts: u32, quants: Vec<CatalogQuant>) -> CatalogModel {
    CatalogModel {
        id: id.into(),
        family: "Fam".into(),
        architecture: "arch".into(),
        engine: "eng".into(),
        license: "apache-2.0".into(),
        max_context: 1 << 20,
        kv_bytes_per_token_fp16: 16384,
        experts,
        experts_per_token: if experts > 0 { 8 } else { 0 },
        quants,
    }
}

fn moe() -> CatalogModel {
    model(
        "moe",
        256,
        vec![quant("Q6_K", "Q6_K", 2 * GIB, 20 * GIB, 4 * GIB)],
    )
}

fn budget(vram_gib: f64, ram_gib: u64) -> Budget {
    Budget {
        vram_bytes: (vram_gib * GIB as f64) as u64,
        ram_bytes: ram_gib * GIB,
        gpu_bw: 200e9,
        ram_bw: 40e9,
        ssd_bw: 4e9,
    }
}

fn gib(x: f64) -> u64 {
    (x * GIB as f64) as u64
}

#[test]
fn moe_fits_in_gpu_and_ram() {
    let m = moe();
    let b = budget(8.0, 16);
    let (fit, p, ctx) = plan_preview(&m, &m.quants[0], &b);
    assert_eq!(fit, FitClass::GpuRam);
    assert_eq!(
        (p.expert_vram, p.expert_ram, p.expert_ssd),
        (gib(4.75), gib(15.25), 0)
    );
    assert_eq!(ctx, 262_144);
    let t = estimate_tok_s(&m, &m.quants[0], &p, &b);
    assert!((t - 41.107).abs() < 0.01, "{t}");
}

#[test]
fn moe_spills_to_ssd_with_8_gib_ram() {
    let m = moe();
    let b = budget(8.0, 8);
    let (fit, p, _) = plan_preview(&m, &m.quants[0], &b);
    assert_eq!(fit, FitClass::GpuRamSsd);
    assert_eq!(
        (p.expert_vram, p.expert_ram, p.expert_ssd),
        (gib(4.75), 8 * GIB, gib(7.25))
    );
    let t = estimate_tok_s(&m, &m.quants[0], &p, &b);
    assert!((t - 12.648).abs() < 0.01, "{t}");
}

#[test]
fn moe_without_room_for_dense_weights_does_not_fit() {
    let c = Catalog {
        models: vec![moe()],
    };
    let b = budget(2.5, 16);
    let (fit, _, _) = plan_preview(&c.models[0], &c.models[0].quants[0], &b);
    assert_eq!(fit, FitClass::DoesntFit);
    let any = Filters {
        quant: None,
        fit: FitFilter::Any,
        ..Filters::default()
    };
    let rows = recommend(&c, &b, &any);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].est_tok_s, None);
    assert_eq!(rows[0].context, 0);
    let rows = recommend(
        &c,
        &b,
        &Filters {
            quant: None,
            ..Filters::default()
        },
    );
    assert!(rows.is_empty());
}

#[test]
fn dense_model_is_gpu_or_does_not_fit() {
    let m = model("dense", 0, vec![quant("Q6_K", "Q6_K", 5 * GIB, 0, 0)]);
    let (fit, p, _) = plan_preview(&m, &m.quants[0], &budget(8.0, 16));
    assert_eq!(fit, FitClass::Gpu);
    assert_eq!((p.expert_vram, p.expert_ram, p.expert_ssd), (0, 0, 0));
    let (fit, _, _) = plan_preview(&m, &m.quants[0], &budget(4.0, 16));
    assert_eq!(fit, FitClass::DoesntFit);
}

fn profile(available: u64, gpus: Vec<GpuInfo>) -> HardwareProfile {
    HardwareProfile {
        os: "x".into(),
        arch: "x".into(),
        cpu: CpuInfo {
            vendor: "v".into(),
            brand: "b".into(),
            physical_cores: 1,
            logical_cores: 1,
            features: vec![],
        },
        ram: RamInfo {
            total_bytes: 32 * GIB,
            available_bytes: available,
        },
        gpus,
        notes: vec![],
        measured: None,
    }
}

fn gpu(free: Option<u64>) -> GpuInfo {
    GpuInfo {
        index: 0,
        backend: GpuBackend::Cuda,
        name: "g".into(),
        compute_capability: (8, 9),
        vram_total_bytes: 8 * GIB,
        vram_free_bytes: free,
        sm_count: 24,
        mem_bus_width_bits: 128,
        mem_clock_khz: 8_500_000,
        pcie_gen: None,
        pcie_width: None,
        driver_version: "1".into(),
    }
}

#[test]
fn ram_budget_saturates_at_zero() {
    let b = Budget::from_profile(&profile(GIB, vec![gpu(None)]), 2 * GIB);
    assert_eq!(b.ram_bytes, 0);
    assert_eq!(b.vram_bytes, 8 * GIB - 600 * MIB);
    assert_eq!(b.ram_bw, 40e9);
    assert_eq!(b.ssd_bw, 3e9);
    let b = Budget::from_profile(&profile(8 * GIB, vec![gpu(Some(5 * GIB))]), 2 * GIB);
    assert_eq!(b.ram_bytes, 6 * GIB);
    assert_eq!(b.vram_bytes, 5 * GIB);
}

#[test]
fn low_vram_never_underflows() {
    let m = moe();
    let b = Budget {
        vram_bytes: 100 * MIB,
        ram_bytes: 0,
        ..budget(8.0, 16)
    };
    let (fit, p, ctx) = plan_preview(&m, &m.quants[0], &b);
    assert_eq!(fit, FitClass::DoesntFit);
    assert_eq!(p.expert_vram, 0);
    assert_eq!(ctx, 0);
}

#[test]
fn no_gpu_means_moe_does_not_fit() {
    let b = Budget::from_profile(&profile(16 * GIB, vec![]), 2 * GIB);
    assert_eq!((b.vram_bytes, b.gpu_bw), (0, 0.0));
    let m = moe();
    let (fit, p, _) = plan_preview(&m, &m.quants[0], &b);
    assert_eq!(fit, FitClass::DoesntFit);
    assert_eq!(estimate_tok_s(&m, &m.quants[0], &p, &b), 0.0);
    let c = Catalog { models: vec![m] };
    assert!(
        recommend(
            &c,
            &b,
            &Filters {
                quant: None,
                ..Filters::default()
            }
        )
        .is_empty()
    );
}

fn three_quants() -> Catalog {
    Catalog {
        models: vec![model(
            "m",
            0,
            vec![
                quant("UD-Q6_K", "Q6_K", 3 * GIB, 0, 0),
                quant("UD-Q5_K_M", "Q5_K_M", 2 * GIB, 0, 0),
                quant("UD-Q4_K_M", "Q4_K_M", GIB, 0, 0),
            ],
        )],
    }
}

fn names(rows: &[Recommendation]) -> Vec<&str> {
    rows.iter().map(|r| r.quant_label.as_str()).collect()
}

#[test]
fn default_quant_filter_keeps_only_q6k() {
    let rows = recommend(&three_quants(), &budget(8.0, 16), &Filters::default());
    assert_eq!(names(&rows), ["Q6_K"]);
    let f = Filters {
        quant: Some("q6_k".into()),
        ..Filters::default()
    };
    assert_eq!(
        names(&recommend(&three_quants(), &budget(8.0, 16), &f)),
        ["Q6_K"]
    );
}

#[test]
fn min_quant_filter_uses_rank() {
    let f = Filters {
        quant: None,
        min_quant: Some("q5_k_m".into()),
        ..Filters::default()
    };
    let rows = recommend(&three_quants(), &budget(8.0, 16), &f);
    let mut n = names(&rows);
    n.sort();
    assert_eq!(n, ["Q5_K_M", "Q6_K"]);
    let f = Filters {
        quant: None,
        max_quant: Some("q5_k_m".into()),
        ..Filters::default()
    };
    let rows = recommend(&three_quants(), &budget(8.0, 16), &f);
    let mut n = names(&rows);
    n.sort();
    assert_eq!(n, ["Q4_K_M", "Q5_K_M"]);
}

#[test]
fn min_speed_family_and_ctx_filters() {
    let mut other = model("other", 0, vec![quant("Q6_K", "Q6_K", 6 * GIB, 0, 0)]);
    other.family = "Other".into();
    other.license = "mit".into();
    let c = Catalog {
        models: vec![model("m", 0, vec![quant("Q6_K", "Q6_K", GIB, 0, 0)]), other],
    };
    let b = budget(8.0, 16);
    let base = Filters {
        quant: None,
        ..Filters::default()
    };
    assert_eq!(recommend(&c, &b, &base).len(), 2);
    let f = Filters {
        family: Some("other".into()),
        ..base.clone()
    };
    assert_eq!(recommend(&c, &b, &f)[0].model_id, "other");
    let f = Filters {
        license: Some("MIT".into()),
        ..base.clone()
    };
    assert_eq!(recommend(&c, &b, &f)[0].model_id, "other");
    // Dense 1 GiB model: 200e9 / 1 GiB = ~186 tok/s; 6 GiB model: ~31.
    let f = Filters {
        min_speed: Some(100.0),
        ..base.clone()
    };
    let rows = recommend(&c, &b, &f);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].model_id, "m");
    // Context: 1 GiB dense leaves more room for kv than the 6 GiB one.
    let ctx_m = recommend(&c, &b, &base)
        .iter()
        .find(|r| r.model_id == "m")
        .unwrap()
        .context;
    let ctx_o = recommend(&c, &b, &base)
        .iter()
        .find(|r| r.model_id == "other")
        .unwrap()
        .context;
    assert!(ctx_m > ctx_o);
    let f = Filters {
        min_ctx: Some(ctx_m),
        ..base
    };
    let rows = recommend(&c, &b, &f);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].model_id, "m");
}

#[test]
fn rows_sort_by_fit_then_speed() {
    let c = Catalog {
        models: vec![
            moe(),
            model("slow", 0, vec![quant("Q6_K", "Q6_K", 6 * GIB, 0, 0)]),
            model("fast", 0, vec![quant("Q6_K", "Q6_K", GIB, 0, 0)]),
        ],
    };
    let rows = recommend(
        &c,
        &budget(8.0, 16),
        &Filters {
            quant: None,
            ..Filters::default()
        },
    );
    let ids: Vec<_> = rows.iter().map(|r| (r.model_id.as_str(), r.fit)).collect();
    assert_eq!(
        ids,
        [
            ("fast", FitClass::Gpu),
            ("slow", FitClass::Gpu),
            ("moe", FitClass::GpuRam)
        ]
    );
}

#[test]
fn fit_class_strings_and_filter_parsing() {
    assert_eq!(FitClass::GpuRamSsd.to_string(), "gpu+ram+ssd");
    assert_eq!(FitClass::DoesntFit.to_string(), "doesn't fit");
    assert_eq!(
        serde_json::to_string(&FitClass::GpuRam).unwrap(),
        "\"gpu+ram\""
    );
    assert_eq!("any".parse::<FitFilter>().unwrap(), FitFilter::Any);
    assert_eq!("gpu+ram".parse::<FitFilter>().unwrap(), FitFilter::GpuRam);
    assert!("nope".parse::<FitFilter>().is_err());
    assert!(FitClass::Gpu < FitClass::DoesntFit);
}

fn measured(ram: f64, disk: f64) -> torsion_hw::Measurements {
    torsion_hw::Measurements {
        measured_at_unix: 0,
        disk: Some(torsion_hw::DiskMeasurement {
            path: "x".into(),
            seq_read_bytes_per_s: disk,
            rand_read_bytes_per_s: 1.0,
            direct: true,
        }),
        disk_error: None,
        ram_copy_bytes_per_s: ram,
        gpus: vec![],
    }
}

#[test]
fn zero_measured_bandwidth_uses_defaults() {
    for bad in [0.0, f64::NAN, -5.0, f64::INFINITY] {
        let mut p = profile(16 * GIB, vec![gpu(None)]);
        p.measured = Some(measured(bad, bad));
        let b = Budget::from_profile(&p, 2 * GIB);
        assert_eq!(b.ram_bw, 40e9, "{bad}");
        assert_eq!(b.ssd_bw, 3e9, "{bad}");
    }
    let mut p = profile(16 * GIB, vec![gpu(None)]);
    p.measured = Some(measured(10e9, 2e9));
    let b = Budget::from_profile(&p, 2 * GIB);
    assert_eq!((b.ram_bw, b.ssd_bw), (7e9, 2e9));
}

#[test]
fn zero_estimate_is_none() {
    let c = Catalog {
        models: vec![moe()],
    };
    let b = Budget {
        gpu_bw: 0.0,
        ..budget(8.0, 16)
    };
    let rows = recommend(
        &c,
        &b,
        &Filters {
            quant: None,
            fit: FitFilter::Any,
            ..Filters::default()
        },
    );
    assert!(!rows.is_empty());
    for r in rows.iter().filter(|r| r.fit != FitClass::DoesntFit) {
        assert_eq!(r.est_tok_s, None);
    }
}

#[test]
fn whole_moe_on_gpu_is_gpu_fit() {
    let m = moe();
    let (fit, p, _) = plan_preview(&m, &m.quants[0], &budget(40.0, 0));
    assert_eq!(fit, FitClass::Gpu);
    assert_eq!(
        (p.expert_vram, p.expert_ram, p.expert_ssd),
        (20 * GIB, 0, 0)
    );
}

#[test]
fn context_grows_with_spare_vram() {
    let m = moe();
    let kv = |c: u64| c * m.kv_bytes_per_token_fp16;
    // dense + scratch + kv(32768) + 1 GiB headroom is the 32768 floor.
    let base = 2 * GIB + 768 * MIB + kv(32_768) + GIB;
    let at = |vram: u64| {
        let b = Budget {
            vram_bytes: vram,
            ..budget(8.0, 16)
        };
        plan_preview(&m, &m.quants[0], &b).2
    };
    assert_eq!(at(base), 32_768);
    assert_eq!(at(base + kv(65_536) - kv(32_768) - 1), 32_768);
    assert_eq!(at(base + kv(65_536) - kv(32_768)), 65_536);
}

#[test]
fn unranked_quant_is_excluded_by_bounds() {
    let c = Catalog {
        models: vec![model("dense", 0, vec![quant("TQ1_0", "TQ1_0", GIB, 0, 0)])],
    };
    let b = budget(8.0, 16);
    let with = |min: Option<&str>, max: Option<&str>| {
        recommend(
            &c,
            &b,
            &Filters {
                quant: None,
                min_quant: min.map(Into::into),
                max_quant: max.map(Into::into),
                ..Filters::default()
            },
        )
        .len()
    };
    assert_eq!(with(None, None), 1);
    assert_eq!(with(Some("IQ1_S"), None), 0);
    assert_eq!(with(None, Some("Q8_0")), 0);
}

/// Where a speed was measured, that is what is shown, so it is also what counts.
#[test]
fn a_measured_speed_counts_in_place_of_the_estimate() {
    let six = |name: &str| model(name, 0, vec![quant("Q6_K", "Q6_K", 6 * GIB, 0, 0)]);
    let c = Catalog {
        models: vec![six("a"), six("b"), six("c")],
    };
    // All three are estimated at ~31 tok/s; b was measured below 30 and c above 40.
    let measured = |m: &str, q: &str| match (m, q) {
        ("b", "Q6_K") => Some(28.0),
        ("c", "Q6_K") => Some(43.0),
        _ => None,
    };
    let get = |min_speed| {
        let f = Filters {
            min_speed,
            ..Filters::default()
        };
        let rows = torsion_catalog::recommend(&c, &budget(8.0, 16), &f, &measured);
        let row = |r: &Recommendation| (r.model_id.clone(), r.measured_tok_s);
        rows.iter().map(row).collect::<Vec<_>>()
    };
    let (a, b, c) = (None, Some(28.0), Some(43.0));
    let rows = |rows: &[(&str, Option<f64>)]| -> Vec<(String, Option<f64>)> {
        rows.iter().map(|(m, s)| (m.to_string(), *s)).collect()
    };
    assert_eq!(get(Some(30.0)), rows(&[("c", c), ("a", a)]), "b is slow");
    assert_eq!(get(Some(40.0)), rows(&[("c", c)]), "c is fast enough");
    assert_eq!(get(None), rows(&[("c", c), ("a", a), ("b", b)]));
}
