//! The `torsion` subcommands and what they share.

pub mod config;
pub mod hw;
pub mod models;
pub mod pull;
pub mod recommend;

use crate::{config::Config, paths};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use torsion_catalog::Catalog;
use torsion_hw::HardwareProfile;

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

pub fn load_config() -> Result<Config> {
    Config::load(&paths::config_path())
}

/// The folder downloaded models go to.
pub fn models_dir(cfg: &Config) -> PathBuf {
    cfg.paths
        .models_dir
        .clone()
        .unwrap_or_else(paths::default_models_dir)
}

/// The catalog: the file named by `TORSION_CATALOG`, else the built-in one.
pub fn load_catalog() -> Result<Catalog> {
    match env_path("TORSION_CATALOG") {
        Some(p) => Catalog::load(&p).with_context(|| format!("loading catalog {}", p.display())),
        None => Ok(Catalog::builtin()),
    }
}

/// The hardware profile and whether it came from the `TORSION_HW_PROFILE` file.
///
/// A fixture is used as-is. A detected profile gets the cached measurements
/// attached when they were measured under `models_dir`; nothing is ever
/// benchmarked here.
pub fn load_profile(models_dir: &Path) -> Result<(HardwareProfile, bool)> {
    if let Some(p) = env_path("TORSION_HW_PROFILE") {
        let bytes = std::fs::read(&p)
            .with_context(|| format!("reading hardware profile {}", p.display()))?;
        let profile = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing hardware profile {}", p.display()))?;
        return Ok((profile, true));
    }
    let mut profile = torsion_hw::detect();
    profile.measured = torsion_hw::load_cached(&paths::hw_cache_path(), &profile, models_dir);
    Ok((profile, false))
}

/// Free bytes on the volume that holds (or would hold) `dir`.
pub fn disk_free_near(dir: &Path) -> Result<u64> {
    let existing = dir
        .ancestors()
        .find(|a| a.is_dir())
        .unwrap_or_else(|| Path::new("."));
    torsion_fetch::disk_free(existing)
        .with_context(|| format!("checking free disk space at {}", existing.display()))
}
