use crate::commands;
use crate::config::{Config, KeepRam, KeepSsd};
use crate::connect::store::Store;
use crate::connect::{self, Meta, claude_code, codex, orca};
use crate::model_source::CliModelSource;
use crate::paths;
use anyhow::{Context, Result};
use clap::Parser;
use hyperburn_server::{KvMode, ServerConfig};
use std::sync::Arc;
use std::time::Duration;

/// Serve an OpenAI-compatible API (`/v1/chat/completions`). Each request's `model` is a name
/// from `hyperburn models`, a catalog id of a downloaded model, or the absolute path of a `.gguf`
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
    /// KV cache precision: auto (engine default), fp16, kv8, or k8v4 [default: config `serve.kv`, else auto].
    #[arg(long, value_parser = clap::value_parser!(KvMode))]
    kv: Option<KvMode>,
    /// RAM for the experts' RAM tier, in GB (models with routed experts), pinned and ordinary memory
    /// together, and for what `--keep-ram` takes of it. Default: the RAM available at load minus
    /// `memory.ram_safety_gb` (2 GB) and what the engine takes for itself. The tier gets less if it would leave less
    /// than that margin free.
    #[arg(long, value_name = "GB", value_parser = commands::parse_ram_budget)]
    ram_budget: Option<u64>,
    /// RAM in which conversations wait while another one is in the engine, so that their prompts are not read again
    /// when they go on: `auto`, `off`, or a size such as `1.5GB` or `512MiB`. `auto` takes what is left once every
    /// expert has a place in RAM, 2 GiB at most, and none while experts are read from the SSD. A size comes out of the
    /// experts' RAM [default: config `serve.keep_ram`, else auto].
    #[arg(long, value_name = "SIZE")]
    keep_ram: Option<KeepRam>,
    /// Disk budget for conversations kept on the SSD across switches and restarts: `off` (default) or a size such as
    /// `20GB`. Conversations are stored unencrypted in a folder readable only by this user, written only between
    /// requests or on unload; delete them with `hyperburn conversations --clear`
    /// [default: config `serve.keep_ssd`, else off].
    #[arg(long, value_name = "SIZE")]
    keep_ssd: Option<KeepSsd>,
    /// Unload the loaded model after this long without requests, e.g. `15m`, `1h`
    /// [default: config `serve.idle_timeout`, else 1h].
    #[arg(long, value_name = "DURATION", value_parser = parse_idle_timeout)]
    idle_timeout: Option<Duration>,
}

/// What to say when `host` lets other machines in.
fn host_warning(host: &str) -> Option<String> {
    (!hyperburn_server::is_loopback_host(host)).then(|| {
        format!(
            "warning: --host {host} is not a loopback address: anyone who can reach it can use \
             the API, which has no authentication, and run any model on this machine"
        )
    })
}

/// Anthropic's API, where Claude Code's own traffic goes unless `connect.anthropic_upstream` says otherwise.
pub(crate) const ANTHROPIC_API: &str = "https://api.anthropic.com";

/// Where to forward Anthropic models this server does not run: while Claude Code is connected
/// (at any scope), or while Orca is connected with `--claude-profile` (`meta.upstream` set).
pub fn upstream_for(cfg: &Config, connections: &[(String, Meta)]) -> Option<String> {
    connections
        .iter()
        .any(|(key, meta)| {
            connect::agent_of(key) == claude_code::ID
                || (connect::agent_of(key) == orca::ID && meta.upstream.is_some())
        })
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

fn parse_idle_timeout(s: &str) -> Result<Duration, String> {
    crate::config::parse_duration(s).map_err(|e| e.to_string())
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
    let keep_ram = match args.keep_ram {
        Some(k) => k,
        None => cfg.serve_keep_ram()?,
    };
    let keep_ssd = match args.keep_ssd {
        Some(k) => k,
        None => cfg.serve_keep_ssd()?,
    };
    let idle_unload = match args.idle_timeout {
        Some(d) => d,
        None => cfg.serve_idle_timeout()?,
    };
    let connections = Store::new(paths::connect_dir()).list();
    let upstream = upstream_for(&cfg, &connections);
    let codex_upstream = codex_upstream_for(&cfg, &connections);
    if upstream.is_some() && !hyperburn_server::is_loopback_host(&args.host) {
        eprintln!(
            "warning: Anthropic forwarding is enabled (Claude Code / Orca Claude profile), but \
             requests are not forwarded upstream while --host {} is not a loopback address",
            args.host
        );
    }
    if codex_upstream.is_some() && !hyperburn_server::is_loopback_host(&args.host) {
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
        keep_ram: keep_ram.0,
        keep_ssd: keep_ssd.0,
        conversations_dir: (keep_ssd.0 > 0).then(paths::conversations_dir),
        idle_unload,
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
        .block_on(hyperburn_server::serve(server, Arc::new(source)))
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
        // Orca without --claude-profile does not turn on Anthropic pass-through; with it, it does.
        assert_eq!(
            upstream_for(&cfg, &[("orca".into(), test_meta(None))]),
            None
        );
        assert_eq!(
            upstream_for(&cfg, &[("orca".into(), test_meta(Some(ANTHROPIC_API)))]).as_deref(),
            Some("https://llm.corp.example")
        );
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
