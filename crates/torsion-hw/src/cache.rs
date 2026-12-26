//! Fingerprinted cache of hardware measurements.

use crate::measure::{
    MeasureOptions, Measurements, measure_disk, measure_gpu, measure_ram, now_unix,
};
use crate::profile::{HardwareProfile, HwError};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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

/// Writes `path`, creating its folder, through a temporary file beside it that is then renamed: a reader or
/// an interrupted write never leaves half a file there.
pub fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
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
    // Unique per call, so concurrent writers never share a temp file.
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    tmp_name.push(format!(".{}.{nanos}.{n}.tmp", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let result = std::fs::write(&tmp, data).and_then(|()| std::fs::rename(&tmp, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

const OTHER_FOLDER: &str = "measured for another folder; run `torsion hw --measure`";

/// Drops a disk figure measured somewhere other than under `models_dir`.
/// Returns true when it did.
fn drop_foreign_disk(m: &mut Measurements, models_dir: &Path) -> bool {
    if m.disk
        .as_ref()
        .is_some_and(|d| !d.path.starts_with(models_dir))
    {
        m.disk = None;
        m.disk_error = Some(OTHER_FOLDER.to_string());
        return true;
    }
    false
}

/// Reads the cached measurements without ever measuring; `None` when there is
/// no cache file or its fingerprint belongs to a different machine configuration.
///
/// A disk figure measured outside `models_dir` is dropped (`disk: None` with
/// an explanation in `disk_error`), so a changed models folder never inherits
/// another drive's speed.
pub fn load_cached(
    cache: &Path,
    profile: &HardwareProfile,
    models_dir: &Path,
) -> Option<Measurements> {
    let c = read_cache(cache)?;
    if c.fingerprint != fingerprint(profile) {
        return None;
    }
    let mut m = c.measurements;
    drop_foreign_disk(&mut m, models_dir);
    Some(m)
}

/// The measurements plus a warning when they could not be saved.
#[derive(Debug, Clone)]
pub struct Measured {
    pub measurements: Measurements,
    pub cache_warning: Option<String>,
}

fn run_disk(
    models_dir: &Path,
    opts: &MeasureOptions,
) -> (Option<crate::DiskMeasurement>, Option<String>) {
    match std::fs::create_dir_all(models_dir).and_then(|()| measure_disk(models_dir, opts)) {
        Ok(d) => (Some(d), None),
        Err(e) => (None, Some(format!("{}: {e}", models_dir.display()))),
    }
}

/// Returns cached measurements when the fingerprint still matches (and `force`
/// is false); otherwise measures, stores the result and returns it.
///
/// A cache hit still measures what is missing: the disk when it was never
/// measured or was measured for another folder, and any profile GPU without a
/// figure; the cache is rewritten when that changed anything.
///
/// `models_dir` is created when missing. A failing disk benchmark gives
/// `disk: None` and the reason in `disk_error`; a GPU whose benchmark fails is
/// left out of `gpus`. Failing to save the cache is not an error: the
/// measurements are returned with `cache_warning` set.
pub fn load_or_measure(
    cache: &Path,
    profile: &HardwareProfile,
    models_dir: &Path,
    force: bool,
    opts: &MeasureOptions,
) -> Result<Measured, HwError> {
    let fp = fingerprint(profile);
    let hit = if force {
        None
    } else {
        read_cache(cache).filter(|c| c.fingerprint == fp)
    };

    let measurements = match hit {
        Some(c) => {
            let before = c.measurements;
            let mut m = before.clone();
            drop_foreign_disk(&mut m, models_dir);
            if m.disk.is_none() {
                (m.disk, m.disk_error) = run_disk(models_dir, opts);
            }
            for g in &profile.gpus {
                if !m.gpus.iter().any(|x| x.index == g.index)
                    && let Ok(x) = measure_gpu(g.index)
                {
                    m.gpus.push(x);
                }
            }
            if m == before {
                return Ok(Measured {
                    measurements: m,
                    cache_warning: None,
                });
            }
            m
        }
        None => {
            let (disk, disk_error) = run_disk(models_dir, opts);
            let threads = (profile.cpu.physical_cores as usize).clamp(1, 8);
            Measurements {
                measured_at_unix: now_unix(),
                disk,
                disk_error,
                ram_copy_bytes_per_s: measure_ram(threads, opts),
                gpus: profile
                    .gpus
                    .iter()
                    .filter_map(|g| measure_gpu(g.index).ok())
                    .collect(),
            }
        }
    };

    let file = CacheFile {
        fingerprint: fp,
        measurements: measurements.clone(),
    };
    let saved = serde_json::to_vec_pretty(&file)
        .map_err(std::io::Error::other)
        .and_then(|json| write_atomic(cache, &json));
    let cache_warning = saved
        .err()
        .map(|e| format!("could not save measurements to {}: {e}", cache.display()));
    Ok(Measured {
        measurements,
        cache_warning,
    })
}
