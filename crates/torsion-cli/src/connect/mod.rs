//! `torsion connect`: point a coding agent at `torsion serve` and install the `torsion-coder` subagent.
//!
//! An agent target turns settings into [`Edit`]s; the store applies them, keeps a backup of every file it
//! touches, and undoes them.

pub mod block;
pub mod claude_code;
pub mod coder;
pub mod codex;
pub mod jsonc;
pub mod opencode;
pub mod store;
pub mod toml_doc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// Where an agent's configuration is written: the user's own (under their home) or one project's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Scope {
    /// `config` is the XDG config home (`$XDG_CONFIG_HOME`, else `home/.config`), where OpenCode looks on every OS;
    /// `claude` is Claude Code's config dir (`$CLAUDE_CONFIG_DIR`, else `home/.claude`).
    User {
        home: PathBuf,
        config: PathBuf,
        claude: PathBuf,
    },
    Project {
        dir: PathBuf,
    },
}

#[cfg(test)]
impl Scope {
    /// User scope with the config home at `home/.config` and Claude Code's at `home/.claude`, as when
    /// `XDG_CONFIG_HOME` and `CLAUDE_CONFIG_DIR` are unset.
    pub fn user(home: PathBuf) -> Scope {
        let config = home.join(".config");
        let claude = home.join(".claude");
        Scope::User {
            home,
            config,
            claude,
        }
    }
}

/// One change to one file that a connect needs.
#[derive(Debug, Clone, PartialEq)]
pub enum Edit {
    /// `path` holds exactly `contents`.
    File { path: PathBuf, contents: String },
    /// The member at `keys` in the JSON/JSONC file `path` equals `value`; the file is created as `{}` if missing.
    JsonMember {
        path: PathBuf,
        keys: Vec<String>,
        value: serde_json::Value,
    },
    /// The member at `keys` in the TOML file `path` equals `value`; the file is created if missing.
    /// Values in `allow_overwrite` (such as Codex's built-in `"openai"` provider) may be replaced
    /// without `--force` and are still restored on undo.
    TomlMember {
        path: PathBuf,
        keys: Vec<String>,
        value: serde_json::Value,
        allow_overwrite: Vec<serde_json::Value>,
    },
    /// `path` holds the agent's marked block with `body`; the file is created if missing.
    Block { path: PathBuf, body: String },
}

impl Edit {
    pub fn path(&self) -> &PathBuf {
        match self {
            Edit::File { path, .. }
            | Edit::JsonMember { path, .. }
            | Edit::TomlMember { path, .. }
            | Edit::Block { path, .. } => path,
        }
    }
}

/// What a connection was made with, shown by `--status`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Meta {
    pub model: String,
    pub port: u16,
    pub ctx: u64,
    /// The project dir, or the home dir for a user-scope connection.
    pub scope: PathBuf,
    /// Optional default upstream chosen at connect time (e.g. `https://api.openai.com/v1` for
    /// `torsion connect codex --api-key`). Overridden by `connect.*_upstream` in config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<String>,
}

/// The store key of a connection: `opencode` for user scope, `opencode@<12 hex>` for a project, so a user-level
/// and a project-level connect keep separate backups.
pub fn key(agent: &str, scope: &Scope) -> String {
    match scope {
        Scope::User { .. } => agent.to_string(),
        Scope::Project { dir } => {
            let digest = Sha256::digest(dir.to_string_lossy().as_bytes());
            let hex: String = digest.iter().take(6).map(|b| format!("{b:02x}")).collect();
            format!("{agent}@{hex}")
        }
    }
}

/// The agent id in a store key.
pub fn agent_of(key: &str) -> &str {
    key.split('@').next().unwrap_or(key)
}
