//! Usage accounting: one JSONL record per completed request, written by a background thread so
//! recording never blocks a handler, the engine thread or a forwarded stream.
//!
//! Records hold only timestamps, agent/model names, local-vs-upstream and token counts — never
//! prompts, completions, headers or credentials.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};

use serde::{Deserialize, Serialize};

/// Which coding agent (or front door) originated the request.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Agent {
    ClaudeCode,
    Opencode,
    #[default]
    Other,
}

/// Whether Torsion served the request on a local model or forwarded it upstream.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Served {
    Local,
    Upstream,
}

/// One line in `usage.jsonl`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Record {
    /// Unix timestamp in seconds.
    pub ts: u64,
    pub agent: Agent,
    pub model: String,
    pub served: Served,
    pub input: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub output: u64,
}

/// Non-blocking handle to the background usage writer thread.
#[derive(Clone)]
pub(crate) struct UsageLog {
    tx: Option<Sender<Record>>,
}

impl UsageLog {
    /// Starts the writer thread when `path` is `Some`; with `None`, [`record`](Self::record) is a
    /// no-op.
    pub(crate) fn open(path: Option<PathBuf>) -> Self {
        let Some(path) = path else {
            return Self { tx: None };
        };
        let (tx, rx) = mpsc::channel::<Record>();
        let started = std::thread::Builder::new()
            .name("torsion-usage".into())
            .spawn(move || write_loop(&path, rx));
        match started {
            Ok(_) => Self { tx: Some(tx) },
            Err(e) => {
                eprintln!(
                    "[serve] cannot start the usage writer thread: {e}; usage is not recorded"
                );
                Self { tx: None }
            }
        }
    }

    /// Whether a usage log is configured.
    #[allow(dead_code)]
    pub(crate) fn is_enabled(&self) -> bool {
        self.tx.is_some()
    }

    /// Queues `r` without blocking. Drops silently if disabled or the writer failed.
    pub(crate) fn record(&self, r: Record) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(r);
        }
    }
}

fn open_append(path: &Path) -> std::io::Result<File> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    OpenOptions::new().create(true).append(true).open(path)
}

fn write_loop(path: &Path, rx: mpsc::Receiver<Record>) {
    let mut file: Option<File> = None;
    for r in rx {
        let Ok(mut line) = serde_json::to_string(&r) else {
            continue;
        };
        line.push('\n');
        let res = (|| -> std::io::Result<()> {
            let f = match &mut file {
                Some(f) => f,
                None => file.insert(open_append(path)?),
            };
            f.write_all(line.as_bytes())?;
            f.flush()
        })();
        if let Err(e) = res {
            eprintln!(
                "[serve] cannot write the usage log {}: {e}; usage is not recorded",
                path.display()
            );
            return;
        }
    }
}
