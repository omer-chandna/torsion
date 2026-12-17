//! `torsion connect`: wire a coding agent to `torsion serve`, and undo it.

use crate::connect::store::{ConnectError, Outcome, Store};
use crate::connect::{self, Meta, Scope, opencode};
use crate::model_source::CliModelSource;
use crate::{commands, paths, table};
use anyhow::{Result, anyhow, bail};
use clap::{Parser, ValueEnum};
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
    /// Overwrite files and settings that torsion did not write.
    #[arg(long, conflicts_with_all = ["undo", "status"])]
    force: bool,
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
}

impl Agent {
    const ALL: [Agent; 1] = [Agent::Opencode];

    fn id(self) -> &'static str {
        match self {
            Agent::Opencode => opencode::ID,
        }
    }
}

/// The smallest context `torsion connect` accepts: the coder's fixed prefix in OpenCode is about 4K tokens
/// (spec §10), and it needs room left to read code and answer.
const MIN_CODER_CTX: u64 = 8192;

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
        Scope::User { home, config }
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
    if ctx < MIN_CODER_CTX {
        bail!(
            "a context of {ctx} tokens is too small for the coder: its instructions and tools alone take \
             about 4K tokens; use at least {MIN_CODER_CTX}"
        );
    }
    let source = CliModelSource::from_config(cfg, catalog);
    let runnable = source.list();
    if runnable.is_empty()
        && args.model.is_none()
        && let Some(note) = source.plugin_note()
    {
        eprintln!("note: no GPU engine: {note}");
    }
    let model = choose_model(args.model, &runnable)?;

    let edits = match agent {
        Agent::Opencode => opencode::edits(&scope, &model, port, ctx),
    };
    let meta = Meta {
        model,
        port,
        ctx,
        scope: scope_dir(&scope),
    };
    match store.connect(&key, &edits, &meta, args.force) {
        Ok(Outcome::Unchanged) if store.status(&key).is_some() => println!("already connected"),
        Ok(Outcome::Unchanged) => println!(
            "already set up, but not by torsion connect: --undo will not remove these settings"
        ),
        Ok(Outcome::Applied { changed }) => {
            for path in changed {
                println!("  ✓ {}", path.display());
            }
            let flag = if args.project { " --project" } else { "" };
            println!("undo: torsion connect {}{flag} --undo", agent.id());
        }
        Err(e @ ConnectError::Conflict { .. }) => bail!("{e}; rerun with --force to overwrite"),
        Err(e) => return Err(e.into()),
    }
    if !server_up(port) {
        eprintln!(
            "note: no torsion serve on port {port}; start it with: torsion serve --port {port} --ctx {ctx}"
        );
    }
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
