//! The Claude Code target: `ANTHROPIC_BASE_URL` points Claude Code at `torsion serve`, which forwards its own
//! conversation to Anthropic unchanged and runs the `torsion-coder` subagent locally; the subagent file; and the
//! delegation block in the `CLAUDE.md` Claude Code already reads.

use super::{Edit, Scope, coder};
use serde_json::Value;
use std::io::{self, BufRead, Write};

pub const ID: &str = "claude-code";

/// The settings, the subagent and the delegation block. User scope writes into Claude Code's config dir; project
/// scope into the project's `.claude/settings.local.json` (the settings file Claude Code reads and that is not
/// committed), `.claude/agents/` and `CLAUDE.md`.
pub fn edits(scope: &Scope, model: &str, port: u16, ctx: u64) -> Vec<Edit> {
    let (settings, agents, instructions) = match scope {
        Scope::User { claude, .. } => (
            claude.join("settings.json"),
            claude.join("agents"),
            claude.join("CLAUDE.md"),
        ),
        Scope::Project { dir } => (
            dir.join(".claude").join("settings.local.json"),
            dir.join(".claude").join("agents"),
            dir.join("CLAUDE.md"),
        ),
    };
    let env = |name: &str, value: String| Edit::JsonMember {
        path: settings.clone(),
        keys: vec!["env".into(), name.into()],
        value: Value::from(value),
    };
    vec![
        env("ANTHROPIC_BASE_URL", format!("http://127.0.0.1:{port}")),
        // Meant for the coder on the local model. That it leaves the main conversation's window alone is not yet
        // verified (spec §10 c): the live checklist checks it, and if it does not, this setting goes.
        env("CLAUDE_CODE_MAX_CONTEXT_TOKENS", ctx.to_string()),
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
    // A JSON string is a valid YAML scalar, whatever the text holds.
    format!(
        "---\nname: torsion-coder\ndescription: {}\nmodel: {}\ndisallowedTools: Agent\n---\n\n{}",
        Value::from(coder::DESCRIPTION.trim_end()),
        Value::from(model),
        coder::SYSTEM
    )
}

/// A Claude Code feature that stops working behind a gateway and that Torsion cannot turn back on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lost {
    pub feature: &'static str,
    /// What the user loses, as one clause.
    pub loss: &'static str,
    /// The Claude Code version this was checked against.
    pub checked: &'static str,
}

/// Spec §5.9 (findings in §10 f). Update it here when Claude Code changes.
pub const LOST: &[Lost] = &[Lost {
    feature: "settings sync",
    loss: "your Claude Code settings do not sync to your other devices while connected",
    checked: "2.1.350",
}];

/// The answer to "continue without them?".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    Yes,
    No,
    /// Yes, and do not ask again.
    Always,
}

/// Prints the features lost behind a gateway.
pub fn print_lost(lost: &[Lost], out: &mut dyn Write) -> io::Result<()> {
    writeln!(
        out,
        "  ! Claude Code turns these off when it talks to a gateway, and Torsion cannot turn them back on:"
    )?;
    for l in lost {
        writeln!(out, "      - {}: {}", l.feature, l.loss)?;
    }
    Ok(())
}

/// Prints the features lost and asks whether to continue. Anything but yes or always, an empty line and the end
/// of input included, is no.
pub fn ask(lost: &[Lost], input: &mut dyn BufRead, out: &mut dyn Write) -> io::Result<Answer> {
    print_lost(lost, out)?;
    write!(
        out,
        "  Continue without them? [y]es / [n]o / [a]lways (don't ask again): "
    )?;
    out.flush()?;
    let mut line = String::new();
    input.read_line(&mut line)?;
    Ok(match line.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => Answer::Yes,
        "a" | "always" => Answer::Always,
        _ => Answer::No,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connect::coder;
    use std::path::Path;

    fn by_kind(e: &[Edit]) -> (Vec<&Edit>, &Edit, &Edit) {
        let j = e
            .iter()
            .filter(|x| matches!(x, Edit::JsonMember { .. }))
            .collect();
        let f = e.iter().find(|x| matches!(x, Edit::File { .. })).unwrap();
        let b = e.iter().find(|x| matches!(x, Edit::Block { .. })).unwrap();
        (j, f, b)
    }

    fn user() -> Scope {
        Scope::User {
            home: "/h".into(),
            config: "/h/.config".into(),
            claude: "/c".into(),
        }
    }

    #[test]
    fn user_scope_files() {
        let e = edits(&user(), "qwen35-9b:q4_k_m", 8123, 81920);
        assert_eq!(e.len(), 4);
        let (j, f, b) = by_kind(&e);
        let members: Vec<(&Path, Vec<&str>, &serde_json::Value)> = j
            .iter()
            .map(|x| match x {
                Edit::JsonMember { path, keys, value } => (
                    path.as_path(),
                    keys.iter().map(String::as_str).collect(),
                    value,
                ),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(
            members,
            [
                (
                    Path::new("/c/settings.json"),
                    vec!["env", "ANTHROPIC_BASE_URL"],
                    &serde_json::json!("http://127.0.0.1:8123")
                ),
                (
                    Path::new("/c/settings.json"),
                    vec!["env", "CLAUDE_CODE_MAX_CONTEXT_TOKENS"],
                    &serde_json::json!("81920")
                ),
            ]
        );
        assert_eq!(f.path(), Path::new("/c/agents/torsion-coder.md"));
        assert_eq!(b.path(), Path::new("/c/CLAUDE.md"));
        let Edit::Block { body, .. } = b else {
            unreachable!()
        };
        assert_eq!(body, coder::DELEGATION);
    }

    #[test]
    fn project_scope_uses_settings_local() {
        let e = edits(&Scope::Project { dir: "/p".into() }, "m", 8090, 32768);
        let (j, f, b) = by_kind(&e);
        for m in j {
            assert_eq!(m.path(), Path::new("/p/.claude/settings.local.json"));
        }
        assert_eq!(f.path(), Path::new("/p/.claude/agents/torsion-coder.md"));
        assert_eq!(b.path(), Path::new("/p/CLAUDE.md"));
    }

    #[test]
    fn agent_file_frontmatter() {
        let e = edits(&user(), "a: b #c", 8090, 32768);
        let Edit::File { contents, .. } = by_kind(&e).1 else {
            unreachable!()
        };
        let rest = contents.strip_prefix("---\n").expect("frontmatter");
        let (front, body) = rest.split_once("\n---\n\n").expect("frontmatter ends");
        assert_eq!(body, coder::SYSTEM);
        let lines: Vec<&str> = front.lines().collect();
        assert_eq!(lines.len(), 4, "{front}");
        assert_eq!(lines[0], "name: torsion-coder");
        let desc: String =
            serde_json::from_str(lines[1].strip_prefix("description: ").unwrap()).unwrap();
        assert_eq!(desc, coder::DESCRIPTION.trim_end());
        assert_eq!(lines[2], "model: \"a: b #c\"");
        assert_eq!(lines[3], "disallowedTools: Agent");
    }

    #[test]
    fn ask_reads_yes_no_always_and_defaults_to_no() {
        let lost = [Lost {
            feature: "f",
            loss: "you lose f",
            checked: "1.0",
        }];
        for (input, want) in [
            ("y\n", Answer::Yes),
            ("yes\n", Answer::Yes),
            (" Y \r\n", Answer::Yes),
            ("a\n", Answer::Always),
            ("always\n", Answer::Always),
            ("n\n", Answer::No),
            ("\n", Answer::No),
            ("", Answer::No),
            ("maybe\n", Answer::No),
        ] {
            let mut out = Vec::new();
            let got = ask(&lost, &mut input.as_bytes(), &mut out).unwrap();
            assert_eq!(got, want, "{input:?}");
            let out = String::from_utf8(out).unwrap();
            assert_eq!(
                out,
                "  ! Claude Code turns these off when it talks to a gateway, and Torsion cannot turn them back on:\n\
                 \x20     - f: you lose f\n\
                 \x20 Continue without them? [y]es / [n]o / [a]lways (don't ask again): "
            );
        }
    }

    #[test]
    fn settings_sync_is_the_one_known_loss() {
        assert_eq!(LOST.len(), 1);
        assert_eq!(LOST[0].feature, "settings sync");
        assert_eq!(LOST[0].checked, "2.1.350");
    }
}
