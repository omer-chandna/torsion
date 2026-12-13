//! Hugging Face downloads (resumable, SHA-256 verified) and remote GGUF headers.

mod discover;
mod download;
mod env;
mod hf;
mod remote;

pub use discover::{DiscoveryRoots, LocalModel, LocalSource, discover, ftype_name};
pub use download::{Downloader, Progress, disk_free, remaining_bytes};
pub use env::{env_path, hf_home};
pub use hf::HfFile;
pub use remote::read_remote_header;

use std::io;
use std::path::PathBuf;
use torsion_gguf::GgufError;

/// Errors produced while fetching.
#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    #[error("HTTP {status} from {url}")]
    Http { status: u16, url: String },
    #[error("unsafe repository or file path: {0}")]
    UnsafePath(String),
    #[error("network error: {0}")]
    Network(String),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("SHA-256 mismatch for {}: expected {expected}, got {actual}", .path.display())]
    HashMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("not enough disk space: need {needed} bytes, {available} available")]
    InsufficientSpace { needed: u64, available: u64 },
    #[error("another torsion pull is downloading {}", .0.display())]
    Busy(PathBuf),
    #[error("GGUF error: {0}")]
    Gguf(#[from] GgufError),
}
