//! Fingerprinted cache of hardware measurements.

use crate::measure::{Measurements, measure_disk, measure_gpu, measure_ram, now_unix};
use crate::profile::{HardwareProfile, HwError};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Duration;

#[derive(Serialize, Deserialize)]
struct CacheFile {
    fingerprint: String,
    measurements: Measurements,
}

/// Identifies the machine configuration a measurement belongs to:
/// CPU brand | RAM total in GiB (rounded) | each GPU name and driver.
pub fn fingerprint(p: &HardwareProfile) -> String {
    let gib = (p.ram.total_bytes as f64 / (1u64 << 30) as f64).round() as u64;
    let gpus: Vec<String> = p
        .gpus
        .iter()
        .map(|g| format!("{} {}", g.name, g.driver_version))
        .collect();
    format!("{} | {} GiB | {}", p.cpu.brand, gib, gpus.join(" | "))
}

fn read_cache(path: &Path) -> Option<CacheFile> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let name = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cache path has no file name",
        )
    })?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut tmp_name = name.to_os_string();
    tmp_name.push(format!(".{}.tmp", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let result = std::fs::write(&tmp, data).and_then(|()| std::fs::rename(&tmp, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Reads the cached measurements without ever measuring; `None` when there is
/// no cache file or its fingerprint belongs to a different machine configuration.
pub fn load_cached(cache: &Path, profile: &HardwareProfile) -> Option<Measurements> {
    let c = read_cache(cache)?;
    (c.fingerprint == fingerprint(profile)).then_some(c.measurements)
}

/// Returns cached measurements when the fingerprint still matches (and `force`
/// is false); otherwise measures, stores the result and returns it.
///
/// `models_dir` is created when missing. A failing disk benchmark gives
/// `disk: None` and the reason in `disk_error`; a GPU
/// whose benchmark fails is left out of `gpus`.
pub fn load_or_measure(
    cache: &Path,
    profile: &HardwareProfile,
    models_dir: &Path,
    force: bool,
    budget: Duration,
) -> Result<Measurements, HwError> {
    let fp = fingerprint(profile);
    if !force
        && let Some(c) = read_cache(cache)
        && c.fingerprint == fp
    {
        return Ok(c.measurements);
    }

    let (disk, disk_error) =
        match std::fs::create_dir_all(models_dir).and_then(|()| measure_disk(models_dir, budget)) {
            Ok(d) => (Some(d), None),
            Err(e) => (None, Some(format!("{}: {e}", models_dir.display()))),
        };
    let threads = (profile.cpu.physical_cores as usize).clamp(1, 8);
    let ram_copy_bytes_per_s = measure_ram(threads, budget);
    let gpus = profile
        .gpus
        .iter()
        .filter_map(|g| measure_gpu(g.index).ok())
        .collect();
    let measurements = Measurements {
        measured_at_unix: now_unix(),
        disk,
        disk_error,
        ram_copy_bytes_per_s,
        gpus,
    };

    let file = CacheFile {
        fingerprint: fp,
        measurements: measurements.clone(),
    };
    let json = serde_json::to_vec_pretty(&file).map_err(std::io::Error::other)?;
    write_atomic(cache, &json)?;
    Ok(measurements)
}
