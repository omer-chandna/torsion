//! Environment lookups shared by discovery, downloads and the CLI.

use std::path::PathBuf;

/// The path in environment variable `key`; unset or empty gives `None`.
pub fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// The Hugging Face home: `HF_HOME`, else `~/.cache/huggingface`.
pub fn hf_home() -> Option<PathBuf> {
    env_path("HF_HOME").or_else(|| dirs::home_dir().map(|h| h.join(".cache").join("huggingface")))
}
