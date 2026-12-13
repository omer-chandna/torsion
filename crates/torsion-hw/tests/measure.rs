use std::time::Duration;
use torsion_hw::{
    CpuInfo, DiskMeasurement, HardwareProfile, Measurements, RamInfo, fingerprint, load_or_measure,
    measure_disk, measure_gpu, measure_ram,
};

fn profile() -> HardwareProfile {
    HardwareProfile {
        os: "test".into(),
        arch: "test".into(),
        cpu: CpuInfo {
            vendor: "V".into(),
            brand: "Test CPU".into(),
            physical_cores: 4,
            logical_cores: 8,
            features: vec![],
        },
        ram: RamInfo {
            total_bytes: 16 << 30,
            available_bytes: 8 << 30,
        },
        gpus: vec![],
        notes: vec![],
        measured: None,
    }
}

fn cached(ram: f64) -> Measurements {
    Measurements {
        measured_at_unix: 1,
        disk: None::<DiskMeasurement>,
        disk_error: None,
        ram_copy_bytes_per_s: ram,
        gpus: vec![],
    }
}

fn write_cache(path: &std::path::Path, fp: &str, m: &Measurements) {
    let v = serde_json::json!({ "fingerprint": fp, "measurements": m });
    std::fs::write(path, serde_json::to_vec(&v).unwrap()).unwrap();
}

/// A models dir that cannot be created: its parent is a regular file.
fn blocked_models_dir(dir: &std::path::Path) -> std::path::PathBuf {
    let file = dir.join("not-a-dir");
    std::fs::write(&file, b"x").unwrap();
    file.join("models")
}

#[test]
fn disk_measurement_on_temp_dir_is_positive_and_cleans_up() {
    let dir = tempfile::tempdir().unwrap();
    let m = measure_disk(dir.path(), Duration::from_millis(200)).unwrap();
    assert!(m.seq_read_bytes_per_s > 0.0);
    assert!(m.rand_read_bytes_per_s > 0.0);
    assert!(!dir.path().join(".torsion-bench.tmp").exists());
}

#[test]
fn missing_models_dir_is_created_and_the_disk_is_measured() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("hw.json");
    let models = dir.path().join("fresh").join("models");
    let m = load_or_measure(
        &cache,
        &profile(),
        &models,
        true,
        Duration::from_millis(100),
    )
    .unwrap();
    assert!(m.disk.is_some(), "{:?}", m.disk_error);
    assert!(m.disk_error.is_none());
    assert!(models.is_dir());
    assert!(!models.join(".torsion-bench.tmp").exists());
}

#[test]
fn old_cache_files_without_disk_error_still_load() {
    let m: Measurements = serde_json::from_value(serde_json::json!({
        "measured_at_unix": 1, "disk": null, "ram_copy_bytes_per_s": 1.0, "gpus": []
    }))
    .unwrap();
    assert_eq!(m.disk_error, None);
}

#[test]
fn ram_measurement_is_positive() {
    assert!(measure_ram(2, Duration::from_millis(100)) > 0.0);
}

#[test]
fn cache_is_reused_when_fingerprint_matches() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("sub").join("hw.json");
    std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
    let p = profile();
    write_cache(&cache, &fingerprint(&p), &cached(1.0));
    let m = load_or_measure(
        &cache,
        &p,
        &blocked_models_dir(dir.path()),
        false,
        Duration::from_millis(50),
    )
    .unwrap();
    assert_eq!(m.ram_copy_bytes_per_s, 1.0);
}

#[test]
fn cache_is_refreshed_when_fingerprint_changes() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("new-dir").join("hw.json");
    std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
    let p = profile();
    write_cache(&cache, "some other machine", &cached(1.0));
    let m = load_or_measure(
        &cache,
        &p,
        &blocked_models_dir(dir.path()),
        false,
        Duration::from_millis(50),
    )
    .unwrap();
    assert_ne!(m.ram_copy_bytes_per_s, 1.0);
    assert!(m.disk.is_none());
    assert!(m.disk_error.as_deref().is_some_and(|e| !e.is_empty()));
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(&cache).unwrap()).unwrap();
    assert_eq!(saved["fingerprint"], fingerprint(&p));
}

#[test]
fn cache_dir_is_created_and_force_remeasures() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("a").join("b").join("hw.json");
    let p = profile();
    let models = blocked_models_dir(dir.path());
    let first = load_or_measure(&cache, &p, &models, false, Duration::from_millis(50)).unwrap();
    assert!(cache.exists());
    let forced = load_or_measure(&cache, &p, &models, true, Duration::from_millis(50)).unwrap();
    assert!(forced.ram_copy_bytes_per_s > 0.0 && first.ram_copy_bytes_per_s > 0.0);
}

#[test]
#[ignore = "needs a local NVIDIA GPU; thresholds are for the author's RTX 4060 (PCIe 3.0, negotiated x4)"]
fn gpu_copy_bandwidth_on_local_gpu() {
    let m = measure_gpu(0).unwrap();
    eprintln!(
        "h2d {:.2} GB/s, d2d {:.2} GB/s",
        m.h2d_pinned_bytes_per_s / 1e9,
        m.d2d_bytes_per_s / 1e9
    );
    // nvidia-smi reports the link as gen 3 x4 (3.9 GB/s peak) even under load.
    assert!(m.h2d_pinned_bytes_per_s > 3e9);
    assert!(m.d2d_bytes_per_s > 200e9);
}
