use torsion_hw::{GpuBackend, GpuInfo, HardwareProfile, HwError, NvidiaApi, detect, detect_with};

struct NoDriver;
impl NvidiaApi for NoDriver {
    fn devices(&self) -> Result<Vec<GpuInfo>, HwError> {
        Err(HwError::DriverNotFound)
    }
}

fn rtx_4060() -> GpuInfo {
    GpuInfo {
        index: 0,
        backend: GpuBackend::Cuda,
        name: "NVIDIA GeForce RTX 4060".into(),
        compute_capability: (8, 9),
        vram_total_bytes: 8 * 1024 * 1024 * 1024,
        vram_free_bytes: Some(7 * 1024 * 1024 * 1024),
        sm_count: 24,
        mem_bus_width_bits: 128,
        mem_clock_khz: 8_501_000,
        pcie_gen: Some(4),
        pcie_width: Some(8),
        driver_version: "570.00".into(),
    }
}

fn within(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() / expected < 0.001,
        "{actual} vs {expected}"
    );
}

#[test]
fn profile_without_nvidia_driver_has_no_gpus_and_a_note() {
    let p = detect_with(&NoDriver);
    assert!(p.gpus.is_empty());
    assert!(p.notes.iter().any(|n| n == "NVIDIA driver not found"));
}

#[test]
fn theoretical_bandwidth_of_rtx_4060() {
    within(rtx_4060().theoretical_bandwidth(), 272.03e9);
}

#[test]
fn pcie_bandwidth_gen4_x8() {
    within(rtx_4060().pcie_bandwidth().unwrap(), 15.752e9);
    let mut g = rtx_4060();
    g.pcie_gen = None;
    assert!(g.pcie_bandwidth().is_none());
}

#[test]
fn real_detection_is_sane() {
    let p = detect();
    assert!(p.cpu.logical_cores >= p.cpu.physical_cores);
    assert!(p.cpu.physical_cores >= 1);
    assert!(p.ram.total_bytes > 0);
    assert!(p.ram.available_bytes <= p.ram.total_bytes);
    assert!(!p.cpu.brand.is_empty());
    if p.gpus.is_empty() {
        assert!(!p.notes.is_empty());
    }
}

#[test]
fn profile_round_trips_through_json() {
    let mut p = detect_with(&NoDriver);
    p.gpus.push(rtx_4060());
    let json = serde_json::to_string(&p).unwrap();
    let back: HardwareProfile = serde_json::from_str(&json).unwrap();
    assert_eq!(p, back);
    // notes may be omitted
    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    v.as_object_mut().unwrap().remove("notes");
    let no_notes: HardwareProfile = serde_json::from_value(v).unwrap();
    assert!(no_notes.notes.is_empty());
}

#[test]
#[ignore]
fn prints_local_profile() {
    println!("{}", serde_json::to_string_pretty(&detect()).unwrap());
}
