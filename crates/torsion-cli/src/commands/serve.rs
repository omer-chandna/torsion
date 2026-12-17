use crate::commands;
use crate::model_source::CliModelSource;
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
    let catalog = commands::load_catalog()?;
    let port = args.port.unwrap_or(cfg.serve_port());
    let ctx = args.ctx.unwrap_or(cfg.serve_ctx() as usize);
    let kv = match args.kv {
        Some(kv) => kv,
        None => cfg.serve_kv().parse().map_err(anyhow::Error::msg)?,
    };
    let source = CliModelSource::from_config(cfg, catalog);
    if let Some(note) = source.plugin_note() {
        eprintln!("note: no GPU engine: {note}");
    }
    let server = ServerConfig {
        host: args.host,
        port,
        ctx,
        kv,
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
