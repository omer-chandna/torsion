use crate::commands;
use crate::config::Config;
use crate::connect::store::Store;
use crate::connect::{self, Meta, claude_code, codex};
use crate::model_source::CliModelSource;
use crate::paths;
use anyhow::{Context, Result};
use clap::Parser;
use std::sync::Arc;
use torsion_server::{KvMode, ServerConfig};

/// Serve an OpenAI-compatible API (`/v1/chat/completions`). Each request's `model` is a name
/// from `torsion models`, a catalog id of a downloaded model, or the absolute path of a `.gguf`
/// file; the model loads on its first request and unloads after an hour without any.
#[derive(Parser)]
pub struct Args {
    /// Address to listen on. Anything but a loopback address lets other machines use the API,
    /// which has no authentication.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to listen on [default: config `serve.port`, else 8090].
    #[arg(long)]
    port: Option<u16>,
    /// Context length in tokens: the most a prompt plus its answer can take [default: config `serve.ctx`, else
    /// 32768].
    #[arg(long, value_parser = parse_ctx)]
    ctx: Option<usize>,
    /// KV cache precision: fp16, or kv8 for half the memory [default: config `serve.kv`, else fp16].
    #[arg(long, value_parser = clap::value_parser!(KvMode))]
    kv: Option<KvMode>,
    /// RAM for the experts' RAM tier, in GB (models with routed experts), pinned and ordinary memory
    /// together. Default: the RAM available at load minus `memory.ram_safety_gb` (2 GB) and what the
    /// engine takes for itself. The tier gets less if it would leave less than that margin free.
    #[arg(long, value_name = "GB", value_parser = commands::parse_ram_budget)]
    ram_budget: Option<u64>,
}

/// What to say when `host` lets other machines in.
fn host_warning(host: &str) -> Option<String> {
    (!torsion_server::is_loopback_host(host)).then(|| {
        format!(
            "warning: --host {host} is not a loopback address: anyone who can reach it can use \
             the API, which has no authentication, and run any model on this machine"
        )
    })
}

/// Anthropic's API, where Claude Code's own traffic goes unless `connect.anthropic_upstream` says otherwise.
const ANTHROPIC_API: &str = "https://api.anthropic.com";

/// Where to forward Anthropic models this server does not run: only while Claude Code is connected (at any scope).
pub fn upstream_for(cfg: &Config, connections: &[(String, Meta)]) -> Option<String> {
    connections
        .iter()
        .any(|(key, _)| connect::agent_of(key) == claude_code::ID)
        .then(|| {
            cfg.connect
                .anthropic_upstream
                .clone()
                .unwrap_or_else(|| ANTHROPIC_API.to_string())
        })
}

/// Where to forward Codex models this server does not run: only while Codex is connected (at any scope).
pub fn codex_upstream_for(cfg: &Config, connections: &[(String, Meta)]) -> Option<String> {
    let conn = connections
        .iter()
        .find(|(key, _)| key == codex::ID)
        .or_else(|| {
            connections
                .iter()
                .find(|(key, _)| connect::agent_of(key) == codex::ID)
        })?;
    if let Some(u) = &cfg.connect.codex_upstream {
        return Some(u.clone());
    }
    Some(
        conn.1
            .upstream
            .clone()
            .unwrap_or_else(|| codex::CHATGPT_UPSTREAM.to_string()),
    )
}

/// Accepts what `serve.ctx` accepts: a number, `80K` or `1M`.
fn parse_ctx(s: &str) -> Result<usize, String> {
    match crate::config::parse_ctx(s) {
        Ok(0) => Err("invalid context length '0'".to_string()),
        Ok(n) => usize::try_from(n).map_err(|_| format!("context length '{s}' is too large")),
        Err(e) => Err(e.to_string()),
    }
}

pub fn run(args: Args) -> Result<()> {
    if let Some(w) = host_warning(&args.host) {
        eprintln!("{w}");
    }
    let cfg = commands::load_config()?;
    let ram_safety = cfg.ram_safety_bytes();
    let catalog = commands::load_catalog()?;
    let port = args.port.unwrap_or(cfg.serve_port());
    let ctx = args.ctx.unwrap_or(cfg.serve_ctx() as usize);
    let kv = match args.kv {
        Some(kv) => kv,
        None => cfg.serve_kv().parse().map_err(anyhow::Error::msg)?,
    };
    let connections = Store::new(paths::connect_dir()).list();
    let upstream = upstream_for(&cfg, &connections);
    let codex_upstream = codex_upstream_for(&cfg, &connections);
    if upstream.is_some() && !torsion_server::is_loopback_host(&args.host) {
        eprintln!(
            "warning: Claude Code is connected, but its own requests are not forwarded to Anthropic while --host \
             {} is not a loopback address",
            args.host
        );
    }
    if codex_upstream.is_some() && !torsion_server::is_loopback_host(&args.host) {
        eprintln!(
            "warning: Codex is connected, but its own requests are not forwarded upstream while --host \
             {} is not a loopback address",
            args.host
        );
    }
    let source = CliModelSource::from_config(cfg, catalog);
    if let Some(note) = source.plugin_note() {
        eprintln!("note: no GPU engine: {note}");
    }
    let server = ServerConfig {
        host: args.host,
        port,
        ctx,
        kv,
        ram_budget: args.ram_budget,
        ram_safety,
        upstream,
        codex_upstream,
        usage_log: Some(paths::usage_path()),
        tune_dir: Some(paths::tune_dir()),
        ..ServerConfig::default()
    };
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")?
        .block_on(torsion_server::serve(server, Arc::new(source)))
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_meta(upstream: Option<&str>) -> Meta {
        Meta {
            model: "m".into(),
            port: 8090,
            ctx: 32768,
            scope: "/h".into(),
            upstream: upstream.map(str::to_owned),
        }
    }

    #[test]
    fn upstream_only_while_claude_code_is_connected() {
        let meta = test_meta(None);
        let mut cfg = Config::default();
        let conn = |keys: &[&str]| -> Vec<(String, Meta)> {
            keys.iter().map(|k| (k.to_string(), meta.clone())).collect()
        };
        assert_eq!(upstream_for(&cfg, &[]), None);
        assert_eq!(upstream_for(&cfg, &conn(&["opencode"])), None);
        assert_eq!(
            upstream_for(&cfg, &conn(&["opencode", "claude-code"])).as_deref(),
            Some("https://api.anthropic.com")
        );
        assert_eq!(
            upstream_for(&cfg, &conn(&["claude-code@0123456789ab"])).as_deref(),
            Some("https://api.anthropic.com")
        );
        cfg.set("connect.anthropic_upstream", "https://llm.corp.example")
            .unwrap();
        assert_eq!(
            upstream_for(&cfg, &conn(&["claude-code"])).as_deref(),
            Some("https://llm.corp.example")
        );
        assert_eq!(upstream_for(&cfg, &conn(&["opencode"])), None);
    }

    #[test]
    fn codex_upstream_respects_mode_and_config_override() {
        let mut cfg = Config::default();
        assert_eq!(codex_upstream_for(&cfg, &[]), None);
        assert_eq!(
            codex_upstream_for(&cfg, &[("claude-code".into(), test_meta(None))]),
            None
        );
        // Default ChatGPT subscription mode.
        assert_eq!(
            codex_upstream_for(&cfg, &[("codex".into(), test_meta(None))]).as_deref(),
            Some("https://chatgpt.com/backend-api/codex")
        );
        // Connected with --api-key.
        assert_eq!(
            codex_upstream_for(
                &cfg,
                &[(
                    "codex@0123456789ab".into(),
                    test_meta(Some("https://api.openai.com/v1"))
                )]
            )
            .as_deref(),
            Some("https://api.openai.com/v1")
        );
        // Explicit config override wins over connection mode.
        cfg.set("connect.codex_upstream", "https://gw.corp.example/codex")
            .unwrap();
        assert_eq!(
            codex_upstream_for(
                &cfg,
                &[("codex".into(), test_meta(Some("https://api.openai.com/v1")))]
            )
            .as_deref(),
            Some("https://gw.corp.example/codex")
        );
    }

    #[test]
    fn only_a_non_loopback_host_is_warned_about() {
        for host in [
            "127.0.0.1",
            "127.0.0.2",
            "localhost",
            "LOCALHOST",
            "::1",
            "[::1]",
        ] {
            assert_eq!(host_warning(host), None, "{host}");
        }
        for host in ["0.0.0.0", "::", "192.168.1.5", "example.com", "my-pc"] {
            let w = host_warning(host).unwrap_or_else(|| panic!("{host}: no warning"));
            assert!(
                w.contains(host) && w.contains("not a loopback address"),
                "{w}"
            );
        }
    }
}
