//! The OpenAI Codex CLI target: configures `[model_providers.torsion]` in `$CODEX_HOME/config.toml`
//! (pointing Codex at `http://127.0.0.1:<port>/codex` over the Responses API), installs the native
//! `torsion-coder` subagent (`agents/torsion-coder.toml`), and writes the delegation block in `AGENTS.md`.

use super::{Edit, Scope, coder};
use serde_json::json;
use std::path::{Path, PathBuf};

pub const ID: &str = "codex";

/// Default Codex upstream for ChatGPT Plus/Pro/Team subscription logins.
pub const CHATGPT_UPSTREAM: &str = "https://chatgpt.com/backend-api/codex";
/// Codex upstream when connected with `--api-key` (`OPENAI_API_KEY` / `codex login --with-api-key`).
pub const OPENAI_API_UPSTREAM: &str = "https://api.openai.com/v1";

/// Resolves Codex's user config directory: `$CODEX_HOME` (when set and absolute), else `<home>/.codex`.
pub fn codex_home(home: &Path) -> PathBuf {
    std::env::var_os("CODEX_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| home.join(".codex"))
}

/// The edits for `torsion connect codex`.
///
/// Codex only honors `model_provider` and `[model_providers.*]` in user-level
/// `$CODEX_HOME/config.toml`, so `config.toml` is always edited under `codex_dir` while
/// `torsion-coder.toml` and `AGENTS.md` follow user vs `--project` scope.
pub fn edits(scope: &Scope, codex_dir: &Path, model: &str, port: u16) -> Vec<Edit> {
    let config = codex_dir.join("config.toml");
    let (agents, instructions) = match scope {
        Scope::User { .. } => (codex_dir.join("agents"), codex_dir.join("AGENTS.md")),
        Scope::Project { dir } => (dir.join(".codex").join("agents"), dir.join("AGENTS.md")),
    };
    vec![
        Edit::TomlMember {
            path: config.clone(),
            keys: vec!["model_provider".into()],
            value: json!("torsion"),
            // Replacing Codex's built-in default ("openai") is safe without --force and restored on undo.
            allow_overwrite: vec![json!("openai")],
        },
        Edit::TomlMember {
            path: config,
            keys: vec!["model_providers".into(), "torsion".into()],
            value: json!({
                "name": "Torsion",
                "base_url": format!("http://127.0.0.1:{port}/codex"),
                "wire_api": "responses",
                "requires_openai_auth": true,
                "supports_websockets": false,
            }),
            allow_overwrite: Vec::new(),
        },
        Edit::File {
            path: agents.join("torsion-coder.toml"),
            contents: agent_file(model),
        },
        Edit::Block {
            path: instructions,
            body: coder::DELEGATION.to_string(),
        },
    ]
}

fn agent_file(model: &str) -> String {
    let mut doc = toml_edit::DocumentMut::new();
    doc["name"] = toml_edit::value("torsion-coder");
    doc["description"] = toml_edit::value(coder::DESCRIPTION.trim_end());
    doc["model"] = toml_edit::value(model);
    let instructions = format!(
        "{}\nRun one torsion-coder task at a time, never in parallel.\n",
        coder::SYSTEM.trim_end()
    );
    doc["developer_instructions"] = toml_edit::value(instructions);
    doc.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn user_scope_writes_config_agent_and_agents_md() {
        let scope = Scope::user("/h".into());
        let codex_dir = Path::new("/h/.codex");
        let e = edits(&scope, codex_dir, "qwen35-9b:q4_k_m", 8123);
        assert_eq!(e.len(), 4);
        assert_eq!(e[0].path(), Path::new("/h/.codex/config.toml"));
        assert_eq!(e[1].path(), Path::new("/h/.codex/config.toml"));
        assert_eq!(
            e[2].path(),
            Path::new("/h/.codex/agents/torsion-coder.toml")
        );
        assert_eq!(e[3].path(), Path::new("/h/.codex/AGENTS.md"));
        let Edit::TomlMember { value, .. } = &e[1] else {
            unreachable!()
        };
        assert_eq!(value["base_url"], "http://127.0.0.1:8123/codex");
        assert_eq!(value["wire_api"], "responses");
        assert_eq!(value["requires_openai_auth"], true);
        assert_eq!(value["supports_websockets"], false);
    }

    #[test]
    fn project_scope_keeps_user_config_and_writes_project_agent_and_agents_md() {
        let scope = Scope::Project {
            dir: "/proj".into(),
        };
        let codex_dir = Path::new("/h/.codex");
        let e = edits(&scope, codex_dir, "m", 8090);
        assert_eq!(e[0].path(), Path::new("/h/.codex/config.toml"));
        assert_eq!(e[1].path(), Path::new("/h/.codex/config.toml"));
        assert_eq!(
            e[2].path(),
            Path::new("/proj/.codex/agents/torsion-coder.toml")
        );
        assert_eq!(e[3].path(), Path::new("/proj/AGENTS.md"));
    }

    #[test]
    fn agent_toml_is_valid_for_special_model_names() {
        let text = agent_file("a: b #\"c\"");
        let parsed: toml::Value = toml::from_str(&text).unwrap();
        assert_eq!(parsed["name"].as_str(), Some("torsion-coder"));
        assert_eq!(parsed["model"].as_str(), Some("a: b #\"c\""));
        assert!(
            parsed["description"]
                .as_str()
                .unwrap()
                .contains("Run one torsion-coder at a time")
        );
        assert!(
            parsed["developer_instructions"]
                .as_str()
                .unwrap()
                .contains("one torsion-coder task at a time")
        );
    }
}
