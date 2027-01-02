//! The `hyperburn` subcommands and what they share.

pub mod bench;
pub mod config;
pub mod connect;
pub mod conversations;
pub mod hw;
pub mod models;
pub mod pull;
pub mod recommend;
pub mod serve;
pub mod service;
pub mod tune;
pub mod usage;

use crate::model_source::CliModelSource;
use crate::{config::Config, paths};
use anyhow::{Context, Result};
use hyperburn_catalog::Catalog;
use hyperburn_fetch::env_path;
use hyperburn_gguf::GgufFile;
use hyperburn_hw::HardwareProfile;
use hyperburn_server::{ModelSource, ModelSpec, ServeError};
use hyperburn_tokenizer::{ChatTemplate, Tokenizer};
use std::path::{Path, PathBuf};

/// Loads the config, warning on stderr about each key the file has that Hyperburn does not know.
/// Every command calls this once, so each warning prints once.
pub fn load_config() -> Result<Config> {
    load_config_warning("ignored")
}

/// Like [`load_config`] for a command that rewrites the file: unknown keys are
/// not just ignored, they are dropped on save.
pub fn load_config_for_save() -> Result<Config> {
    load_config_warning("will be removed when the file is saved")
}

fn load_config_warning(fate: &str) -> Result<Config> {
    let path = paths::config_path();
    let cfg = Config::load(&path)?;
    if let Ok(text) = std::fs::read_to_string(&path) {
        for key in crate::config::unknown_keys(&text) {
            eprintln!("warning: {}: unknown key '{key}' {fate}", path.display());
        }
    }
    Ok(cfg)
}

/// The folder downloaded models go to.
pub fn models_dir(cfg: &Config) -> PathBuf {
    cfg.paths
        .models_dir
        .clone()
        .unwrap_or_else(paths::default_models_dir)
}

/// The catalog: the file named by `HYPERBURN_CATALOG` (or legacy `TORSION_CATALOG`), else the
/// built-in one.
pub fn load_catalog() -> Result<Catalog> {
    match env_path("HYPERBURN_CATALOG").or_else(|| env_path("TORSION_CATALOG")) {
        Some(p) => Catalog::load(&p).with_context(|| format!("loading catalog {}", p.display())),
        None => Ok(Catalog::builtin()),
    }
}

/// The model `name` stands for, for a command that runs it itself.
pub fn resolve(source: &CliModelSource, name: &str) -> Result<ModelSpec> {
    source.resolve(name).map_err(|e| match e {
        ServeError::Load(m) | ServeError::Unusable(_, m) => anyhow::anyhow!(m),
        other => anyhow::anyhow!(other),
    })
}

/// The token ids of conversations, each with a name for the error, as the model at `gguf` reads them when its chat
/// template gets the variables in `kwargs`.
pub fn encode<'a>(
    gguf: &Path,
    conversations: impl Iterator<Item = (&'a str, &'a [serde_json::Value])>,
    kwargs: &serde_json::Value,
) -> Result<Vec<Vec<i32>>> {
    let gguf = GgufFile::open(gguf).with_context(|| gguf.display().to_string())?;
    let tok = Tokenizer::from_gguf(&gguf).context("tokenizer")?;
    let template = ChatTemplate::from_gguf(&gguf).context("chat template")?;
    conversations
        .map(|(name, messages)| {
            let text = template
                .render(messages, None, kwargs)
                .with_context(|| format!("rendering `{name}`"))?;
            Ok(tok.encode(&text))
        })
        .collect()
}

/// Parses `--ram-budget`: decimal gigabytes (`18`, `18.5`), as `memory.ram_safety_gb` is given.
pub fn parse_ram_budget(s: &str) -> Result<u64, String> {
    let gb: f64 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid size '{s}' (expected GB, e.g. 18.5)"))?;
    if !gb.is_finite() || gb < 0.0 {
        return Err(format!("invalid size '{s}' (expected GB, e.g. 18.5)"));
    }
    Ok((gb * 1e9) as u64)
}

/// The hardware profile and whether it came from the `HYPERBURN_HW_PROFILE` (or legacy
/// `TORSION_HW_PROFILE`) file.
///
/// A fixture is used as-is. A detected profile gets the cached measurements
/// attached when they were measured under `models_dir`; nothing is ever
/// benchmarked here.
pub fn load_profile(models_dir: &Path) -> Result<(HardwareProfile, bool)> {
    if let Some(p) = env_path("HYPERBURN_HW_PROFILE").or_else(|| env_path("TORSION_HW_PROFILE")) {
        let bytes = std::fs::read(&p)
            .with_context(|| format!("reading hardware profile {}", p.display()))?;
        let profile = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing hardware profile {}", p.display()))?;
        return Ok((profile, true));
    }
    let mut profile = hyperburn_hw::detect();
    profile.measured = hyperburn_hw::load_cached(&paths::hw_cache_path(), &profile, models_dir);
    Ok((profile, false))
}

#[cfg(test)]
mod tests {
    use super::parse_ram_budget;

    #[test]
    fn ram_budget_is_decimal_gigabytes() {
        assert_eq!(parse_ram_budget("18"), Ok(18_000_000_000));
        assert_eq!(parse_ram_budget("18.5"), Ok(18_500_000_000));
        assert_eq!(parse_ram_budget("0"), Ok(0));
        for bad in ["", "-1", "abc", "inf", "NaN"] {
            assert!(parse_ram_budget(bad).is_err(), "{bad}");
        }
    }
}
