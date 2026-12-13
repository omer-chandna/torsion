//! Where Torsion keeps its configuration, caches and downloaded models.

use std::path::PathBuf;

/// `TORSION_HOME`, else `%APPDATA%\torsion` on Windows, else `~/.torsion`.
pub fn torsion_home() -> PathBuf {
    if let Some(h) = std::env::var_os("TORSION_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(h);
    }
    if cfg!(windows)
        && let Some(c) = dirs::config_dir()
    {
        return c.join("torsion");
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".torsion")
}

pub fn config_path() -> PathBuf {
    torsion_home().join("config.toml")
}

pub fn hw_cache_path() -> PathBuf {
    torsion_home().join("hw.json")
}

pub fn default_models_dir() -> PathBuf {
    torsion_home().join("models")
}
