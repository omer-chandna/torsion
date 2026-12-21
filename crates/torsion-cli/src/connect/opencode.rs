//! The OpenCode target: Torsion as a provider (V1 config shape, which OpenCode 1 and 2 both read), the
//! `torsion-coder` subagent file, and the delegation block in the instructions file OpenCode already reads.

use super::{Edit, Scope, coder};
use serde_json::json;
use std::path::{Path, PathBuf};

pub const ID: &str = "opencode";

pub fn edits(scope: &Scope, model: &str, port: u16, ctx: u64) -> Vec<Edit> {
    let (conf, agents, instructions) = match scope {
        Scope::User { home, config, .. } => {
            let conf = config.join("opencode");
            let agents = conf.join("agents");
            // Without a global AGENTS.md, OpenCode reads ~/.claude/CLAUDE.md: never hide it.
            let instructions = first_existing(&[
                conf.join("AGENTS.md"),
                home.join(".claude").join("CLAUDE.md"),
            ])
            .unwrap_or_else(|| conf.join("AGENTS.md"));
            (conf, agents, instructions)
        }
        Scope::Project { dir } => {
            let agents = dir.join(".opencode").join("agents");
            let instructions = first_existing(&[dir.join("AGENTS.md"), dir.join("CLAUDE.md")])
                .unwrap_or_else(|| dir.join("AGENTS.md"));
            (dir.clone(), agents, instructions)
        }
    };
    let config = first_existing(&[conf.join("opencode.jsonc")])
        .unwrap_or_else(|| conf.join("opencode.json"));
    let provider = json!({
        "name": "Torsion",
        "npm": "@ai-sdk/openai-compatible",
        "options": {
            "baseURL": format!("http://127.0.0.1:{port}/v1"),
            "headers": { "X-Torsion-Agent": "opencode" },
        },
        "models": {
            model: {
                "name": format!("{model} (Torsion)"),
                "limit": { "context": ctx, "output": (ctx / 4).min(8192) },
            }
        },
    });
    vec![
        Edit::JsonMember {
            path: config,
            keys: vec!["provider".into(), "torsion".into()],
            value: provider,
        },
        Edit::File {
            path: agents.join("torsion-coder.md"),
            contents: agent_file(model),
        },
        Edit::Block {
            path: instructions,
            body: coder::DELEGATION.to_string(),
        },
    ]
}

fn agent_file(model: &str) -> String {
    let mut out = String::from("---\ndescription: |-\n");
    for line in coder::DESCRIPTION.trim_end().lines() {
        out.push_str("  ");
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(&format!(
        "mode: subagent\nmodel: {}\n---\n\n",
        // A JSON string is a valid YAML scalar, whatever the model name holds.
        serde_json::Value::from(format!("torsion/{model}"))
    ));
    out.push_str(coder::SYSTEM);
    out
}

fn first_existing(paths: &[PathBuf]) -> Option<PathBuf> {
    paths.iter().find(|p| Path::new(p).is_file()).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn by_kind(e: &[Edit]) -> (&Edit, &Edit, &Edit) {
        let j = e
            .iter()
            .find(|x| matches!(x, Edit::JsonMember { .. }))
            .unwrap();
        let f = e.iter().find(|x| matches!(x, Edit::File { .. })).unwrap();
        let b = e.iter().find(|x| matches!(x, Edit::Block { .. })).unwrap();
        (j, f, b)
    }

    #[test]
    fn provider_entry_matches_the_spike() {
        let e = edits(&Scope::user("/h".into()), "qwen35-9b:q4_k_m", 8090, 32768);
        assert_eq!(e.len(), 3);
        let Edit::JsonMember { path, keys, value } = by_kind(&e).0 else {
            unreachable!()
        };
        assert_eq!(path, &Path::new("/h/.config/opencode/opencode.json"));
        assert_eq!(keys, &["provider", "torsion"]);
        assert_eq!(value["npm"], "@ai-sdk/openai-compatible");
        assert_eq!(value["name"], "Torsion");
        assert_eq!(value["options"]["baseURL"], "http://127.0.0.1:8090/v1");
        assert_eq!(
            value["options"]["headers"],
            json!({"X-Torsion-Agent": "opencode"})
        );
        assert_eq!(
            value["models"]["qwen35-9b:q4_k_m"]["name"],
            "qwen35-9b:q4_k_m (Torsion)"
        );
        assert_eq!(
            value["models"]["qwen35-9b:q4_k_m"]["limit"],
            json!({"context": 32768, "output": 8192})
        );
    }

    #[test]
    fn output_limit_is_a_quarter_of_a_small_context() {
        let e = edits(&Scope::user("/h".into()), "m", 8090, 16384);
        let Edit::JsonMember { value, .. } = by_kind(&e).0 else {
            unreachable!()
        };
        assert_eq!(
            value["models"]["m"]["limit"],
            json!({"context": 16384, "output": 4096})
        );
    }

    #[test]
    fn an_existing_jsonc_file_is_the_one_edited() {
        let tmp = tempfile::tempdir().unwrap();
        let conf = tmp.path().join(".config/opencode");
        fs::create_dir_all(&conf).unwrap();
        fs::write(conf.join("opencode.jsonc"), "{}").unwrap();
        let e = edits(&Scope::user(tmp.path().into()), "m", 8090, 32768);
        assert_eq!(by_kind(&e).0.path(), &conf.join("opencode.jsonc"));
    }

    #[test]
    fn agent_file_frontmatter_parses() {
        let e = edits(&Scope::user("/h".into()), "qwen35-9b:q4_k_m", 8090, 32768);
        let Edit::File { path, contents } = by_kind(&e).1 else {
            unreachable!()
        };
        assert_eq!(
            path,
            &Path::new("/h/.config/opencode/agents/torsion-coder.md")
        );
        let rest = contents
            .strip_prefix("---\n")
            .expect("starts with frontmatter");
        let (front, body) = rest.split_once("\n---\n\n").expect("frontmatter ends");
        assert_eq!(body, coder::SYSTEM);
        let lines: Vec<&str> = front.lines().collect();
        assert_eq!(lines[0], "description: |-");
        let desc: Vec<&str> = lines
            .iter()
            .skip(1)
            .take_while(|l| l.starts_with("  "))
            .map(|l| &l[2..])
            .collect();
        assert_eq!(desc.join("\n"), coder::DESCRIPTION.trim_end());
        assert!(lines.contains(&"mode: subagent"), "{front}");
        assert!(
            lines.contains(&"model: \"torsion/qwen35-9b:q4_k_m\""),
            "{front}"
        );
    }

    #[test]
    fn user_scope_follows_the_xdg_config_home() {
        let scope = Scope::User {
            home: "/h".into(),
            config: "/x/cfg".into(),
            claude: "/h/.claude".into(),
        };
        let e = edits(&scope, "m", 8090, 32768);
        let (j, f, b) = by_kind(&e);
        assert_eq!(j.path(), &Path::new("/x/cfg/opencode/opencode.json"));
        assert_eq!(
            f.path(),
            &Path::new("/x/cfg/opencode/agents/torsion-coder.md")
        );
        assert_eq!(b.path(), &Path::new("/x/cfg/opencode/AGENTS.md"));
    }

    #[test]
    fn a_model_name_with_yaml_syntax_stays_one_string() {
        let e = edits(&Scope::user("/h".into()), "a: b #c", 8090, 32768);
        let Edit::File { contents, .. } = by_kind(&e).1 else {
            unreachable!()
        };
        assert!(
            contents.contains("\nmodel: \"torsion/a: b #c\"\n"),
            "{contents}"
        );
    }

    #[test]
    fn block_goes_where_opencode_already_reads() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_path_buf();
        let user = Scope::user(home.clone());
        let conf = home.join(".config/opencode");
        let block_path = |s: &Scope| by_kind(&edits(s, "m", 8090, 32768)).2.path().clone();
        assert_eq!(block_path(&user), conf.join("AGENTS.md"));
        fs::create_dir_all(home.join(".claude")).unwrap();
        fs::write(home.join(".claude/CLAUDE.md"), "mine").unwrap();
        assert_eq!(block_path(&user), home.join(".claude/CLAUDE.md"));
        fs::create_dir_all(&conf).unwrap();
        fs::write(conf.join("AGENTS.md"), "mine").unwrap();
        assert_eq!(block_path(&user), conf.join("AGENTS.md"));

        let dir = home.join("proj");
        fs::create_dir_all(&dir).unwrap();
        let proj = Scope::Project { dir: dir.clone() };
        assert_eq!(block_path(&proj), dir.join("AGENTS.md"));
        fs::write(dir.join("CLAUDE.md"), "mine").unwrap();
        assert_eq!(block_path(&proj), dir.join("CLAUDE.md"));
        fs::write(dir.join("AGENTS.md"), "mine").unwrap();
        assert_eq!(block_path(&proj), dir.join("AGENTS.md"));
    }

    #[test]
    fn project_scope_puts_the_agent_under_dot_opencode() {
        let e = edits(&Scope::Project { dir: "/p".into() }, "m", 8090, 32768);
        let (j, f, b) = by_kind(&e);
        assert_eq!(j.path(), &Path::new("/p/opencode.json"));
        assert_eq!(f.path(), &Path::new("/p/.opencode/agents/torsion-coder.md"));
        assert_eq!(b.path(), &Path::new("/p/AGENTS.md"));
        let Edit::Block { body, .. } = b else {
            unreachable!()
        };
        assert_eq!(body, coder::DELEGATION);
    }
}
