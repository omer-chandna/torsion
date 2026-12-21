//! `torsion connect`: wire a coding agent to `torsion serve`, and undo it.

use crate::connect::claude_code::{self, Answer};
use crate::connect::store::{ConnectError, Outcome, Store};
use crate::connect::{self, Meta, Scope, codex, opencode};
use crate::model_source::CliModelSource;
use crate::{commands, paths, table};
use anyhow::{Result, anyhow, bail};
use clap::{Parser, ValueEnum};
use std::io::IsTerminal;
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::Duration;
use torsion_server::ModelSource;

#[derive(Parser)]
#[command(group(clap::ArgGroup::new("what").required(true).args(["agent", "status"])))]
pub struct Args {
    /// The agent to connect.
    agent: Option<Agent>,
    /// The model the coder runs [default: the only model torsion serve can run here].
    #[arg(long, conflicts_with_all = ["undo", "status"])]
    model: Option<String>,
    /// The port torsion serve listens on [default: config `serve.port`, else 8090].
    #[arg(long, conflicts_with_all = ["undo", "status"])]
    port: Option<u16>,
    /// The context length torsion serve runs with [default: config `serve.ctx`, else 32768].
    #[arg(long, value_parser = parse_ctx, conflicts_with_all = ["undo", "status"])]
    ctx: Option<u64>,
    /// Connect only the current directory's project, not every project.
    #[arg(long, conflicts_with = "status")]
    project: bool,
    /// Use OpenAI API key upstream (https://api.openai.com/v1) for Codex instead of ChatGPT login.
    #[arg(long, conflicts_with_all = ["undo", "status"])]
    api_key: bool,
    /// Overwrite files and settings that torsion did not write.
    #[arg(long, conflicts_with_all = ["undo", "status"])]
    force: bool,
    /// Accept the Claude Code features lost behind a gateway without asking.
    #[arg(long, conflicts_with_all = ["undo", "status"])]
    yes: bool,
    /// Put back what connect changed.
    #[arg(long, requires = "agent", conflicts_with = "status")]
    undo: bool,
    /// Show which agents are connected.
    #[arg(long, conflicts_with = "agent")]
    status: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Agent {
    Opencode,
    ClaudeCode,
    Codex,
}

impl Agent {
    const ALL: [Agent; 3] = [Agent::Opencode, Agent::ClaudeCode, Agent::Codex];

    fn id(self) -> &'static str {
        match self {
            Agent::Opencode => opencode::ID,
            Agent::ClaudeCode => claude_code::ID,
            Agent::Codex => codex::ID,
        }
    }

    /// The smallest context the coder can work in: its fixed prefix (instructions and tools) is about 4K tokens
    /// in OpenCode and 7K in Claude Code / Codex (spec §10), and it needs room left to read code and answer
    /// (Torsion keeps 1024 tokens for the answer of a Messages / Responses request).
    fn min_ctx(self) -> (u64, &'static str) {
        match self {
            Agent::Opencode => (8192, "4K"),
            Agent::ClaudeCode | Agent::Codex => (16384, "7K"),
        }
    }
}

fn parse_ctx(s: &str) -> Result<u64, String> {
    crate::config::parse_ctx(s).map_err(|e| e.to_string())
}

/// Where user-scope agent config lives: `TORSION_AGENT_HOME` (for tests), else the home directory.
fn agent_home() -> Result<PathBuf> {
    match std::env::var_os("TORSION_AGENT_HOME") {
        Some(h) if !h.is_empty() => Ok(PathBuf::from(h)),
        _ => dirs::home_dir().ok_or_else(|| anyhow!("cannot find the home directory")),
    }
}

fn scope(project: bool) -> Result<Scope> {
    Ok(if project {
        Scope::Project {
            dir: std::env::current_dir()?,
        }
    } else {
        let home = agent_home()?;
        // OpenCode reads its global config from $XDG_CONFIG_HOME on every OS when it is set (and absolute).
        let config = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or_else(|| home.join(".config"));
        // Claude Code reads its user config from $CLAUDE_CONFIG_DIR when it is set.
        let claude = std::env::var_os("CLAUDE_CONFIG_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or_else(|| home.join(".claude"));
        Scope::User {
            home,
            config,
            claude,
        }
    })
}

fn scope_dir(scope: &Scope) -> PathBuf {
    match scope {
        Scope::User { home, .. } => home.clone(),
        Scope::Project { dir } => dir.clone(),
    }
}

fn server_up(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(500)).is_ok()
}

pub fn run(args: Args) -> Result<()> {
    if args.status {
        return status();
    }
    let agent = args.agent.expect("clap requires an agent without --status");
    if args.api_key && !matches!(agent, Agent::Codex) {
        bail!("--api-key is only used with `torsion connect codex`");
    }
    let scope = scope(args.project)?;
    let key = connect::key(agent.id(), &scope);
    let store = Store::new(paths::connect_dir());
    if args.undo {
        return undo(&store, &key, agent);
    }

    let cfg = commands::load_config()?;
    let port = args.port.unwrap_or(cfg.serve_port());
    let ctx = args.ctx.unwrap_or(cfg.serve_ctx());
    let catalog = commands::load_catalog()?;
    let (min_ctx, prefix) = agent.min_ctx();
    if ctx < min_ctx {
        bail!(
            "a context of {ctx} tokens is too small for the coder: its instructions and tools alone take \
             about {prefix} tokens; use at least {min_ctx}"
        );
    }
    let accepted = cfg.connect.accept_feature_loss == Some(true);
    let codex_upstream_override = cfg.connect.codex_upstream.clone();
    let source = CliModelSource::from_config(cfg, catalog);
    let runnable = source.list();
    if runnable.is_empty()
        && args.model.is_none()
        && let Some(note) = source.plugin_note()
    {
        eprintln!("note: no GPU engine: {note}");
    }
    let model = choose_model(args.model, &runnable)?;

    let mut save_accept = false;
    let mut meta_upstream: Option<String> = None;
    let edits = match agent {
        Agent::Opencode => opencode::edits(&scope, &model, port, ctx),
        Agent::ClaudeCode => {
            save_accept = accept_feature_loss(accepted, args.yes)?;
            claude_code::edits(&scope, &model, port, ctx)
        }
        Agent::Codex => {
            let default_up = if args.api_key {
                codex::OPENAI_API_UPSTREAM
            } else {
                codex::CHATGPT_UPSTREAM
            };
            meta_upstream = Some(default_up.to_string());
            let codex_dir = codex::codex_home(&agent_home()?);
            codex::edits(&scope, &codex_dir, &model, port)
        }
    };
    let was_connected = store.status(&key).is_some();
    let meta = Meta {
        model,
        port,
        ctx,
        scope: scope_dir(&scope),
        upstream: meta_upstream.clone(),
    };
    match store.connect(&key, &edits, &meta, args.force) {
        Ok(Outcome::Unchanged) if was_connected => {
            if save_accept {
                save_accept_feature_loss()?;
            }
            println!("already connected");
        }
        Ok(Outcome::Unchanged) => {
            if save_accept {
                save_accept_feature_loss()?;
            }
            println!(
                "already set up, but not by torsion connect: --undo will not remove these settings"
            );
        }
        Ok(Outcome::Applied { changed }) => {
            if save_accept {
                save_accept_feature_loss()?;
            }
            for path in changed {
                println!("  ✓ {}", path.display());
            }
            let flag = if args.project { " --project" } else { "" };
            println!("undo: torsion connect {}{flag} --undo", agent.id());
            match agent {
                Agent::ClaudeCode => {
                    println!(
                        "Claude models pass through to Anthropic unchanged. Keep torsion serve running while you \
                         use Claude Code."
                    );
                    if !was_connected && server_up(port) {
                        println!("restart torsion serve so it starts forwarding");
                    }
                }
                Agent::Codex => {
                    let effective = codex_upstream_override
                        .as_deref()
                        .or(meta_upstream.as_deref())
                        .unwrap_or(codex::CHATGPT_UPSTREAM);
                    println!(
                        "OpenAI / ChatGPT models pass through to {effective} unchanged (HTTP SSE; WebSockets disabled). \
                         Keep torsion serve running while you use Codex."
                    );
                    if !was_connected && server_up(port) {
                        println!("restart torsion serve so it starts forwarding");
                    }
                }
                Agent::Opencode => {}
            }
        }
        Err(e @ ConnectError::Conflict { .. }) => {
            let gateway = match &e {
                ConnectError::Conflict { detail, .. } if detail.contains("ANTHROPIC_BASE_URL") => {
                    "\nto keep that gateway, set it as Torsion's upstream: torsion config set \
                     connect.anthropic_upstream <url>"
                }
                ConnectError::Conflict { detail, .. } if detail.contains("model_provider") => {
                    "\nto keep that gateway, set it as Torsion's upstream: torsion config set \
                     connect.codex_upstream <url>"
                }
                _ => "",
            };
            bail!("{e}; rerun with --force to overwrite{gateway}")
        }
        Err(e) => return Err(e.into()),
    }
    if !server_up(port) {
        eprintln!(
            "note: no torsion serve on port {port}; start it with: torsion serve --port {port} --ctx {ctx}"
        );
    }
    Ok(())
}

/// Tells the user which Claude Code features stop working behind a gateway, and goes on only if they accept:
/// already (config), with `--yes`, or when asked at a terminal. Returns `true` when the user chose "always",
/// so the caller can save it once the connect itself succeeds.
fn accept_feature_loss(accepted: bool, yes: bool) -> Result<bool> {
    let lost = claude_code::LOST;
    let mut err = std::io::stderr();
    if accepted || yes {
        claude_code::print_lost(lost, &mut err)?;
        return Ok(false);
    }
    if !std::io::stdin().is_terminal() {
        claude_code::print_lost(lost, &mut err)?;
        bail!("Claude Code loses the features above behind a gateway; rerun with --yes to accept");
    }
    match claude_code::ask(lost, &mut std::io::stdin().lock(), &mut err)? {
        Answer::Yes => Ok(false),
        Answer::Always => Ok(true),
        Answer::No => bail!("stopped; nothing was changed"),
    }
}

fn save_accept_feature_loss() -> Result<()> {
    let mut cfg = commands::load_config_for_save()?;
    cfg.connect.accept_feature_loss = Some(true);
    cfg.save(&paths::config_path())?;
    Ok(())
}

fn choose_model(asked: Option<String>, runnable: &[String]) -> Result<String> {
    if let Some(name) = asked {
        if !runnable.contains(&name) {
            eprintln!("note: '{name}' is not among the models torsion serve can run here");
        }
        return Ok(name);
    }
    match runnable {
        [] => bail!("no model to run the coder: download one with `torsion pull`, or pass --model"),
        [only] => Ok(only.clone()),
        many => bail!(
            "several models can run the coder ({}); choose one with --model",
            many.join(", ")
        ),
    }
}

fn undo(store: &Store, key: &str, agent: Agent) -> Result<()> {
    let report = match store.undo(key) {
        Ok(r) => r,
        Err(ConnectError::NotConnected) => bail!("{} is not connected", agent.id()),
        Err(e) => return Err(e.into()),
    };
    for path in &report.restored {
        println!("  ✓ {}", path.display());
    }
    for (path, reason) in &report.kept {
        eprintln!(
            "kept {}: {reason}; remove the torsion entries by hand",
            path.display()
        );
    }
    Ok(())
}

fn status() -> Result<()> {
    let store = Store::new(paths::connect_dir());
    let connected = store.list();
    let mut rows: Vec<Vec<String>> = Vec::new();
    for (key, meta) in &connected {
        let scope = if key.contains('@') {
            meta.scope.display().to_string()
        } else {
            "user".to_string()
        };
        let server = if server_up(meta.port) { "up" } else { "down" };
        rows.push(vec![
            connect::agent_of(key).to_string(),
            scope,
            meta.model.clone(),
            meta.port.to_string(),
            meta.ctx.to_string(),
            server.to_string(),
        ]);
    }
    for agent in Agent::ALL {
        if !connected
            .iter()
            .any(|(k, _)| connect::agent_of(k) == agent.id())
        {
            rows.push(vec![
                agent.id().to_string(),
                "-".to_string(),
                "not connected".to_string(),
                String::new(),
                String::new(),
                String::new(),
            ]);
        }
    }
    let headers = ["AGENT", "SCOPE", "CODER MODEL", "PORT", "CTX", "SERVER"];
    print!("{}", table::render(&headers, &rows));
    Ok(())
}
