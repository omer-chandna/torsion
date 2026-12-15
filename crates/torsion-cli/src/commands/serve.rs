use crate::commands;
use crate::model_source::CliModelSource;
use anyhow::{Context, Result};
use clap::Parser;
use std::sync::Arc;
use torsion_server::{KvMode, ServerConfig};

/// Serve an OpenAI-compatible API (`/v1/chat/completions`). Each request's `model` is a name
/// from `torsion models`, a catalog id of a downloaded model, or the path of a GGUF file; the
/// model loads on its first request and unloads after an hour without any.
#[derive(Parser)]
pub struct Args {
    /// Address to listen on.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to listen on.
    #[arg(long, default_value_t = 8090)]
    port: u16,
    /// Context length in tokens: the most a prompt plus its answer can take.
    #[arg(long, default_value_t = 32768)]
    ctx: usize,
    /// KV cache precision: fp16, or kv8 for half the memory.
    #[arg(long, default_value = "fp16", value_parser = clap::value_parser!(KvMode))]
    kv: KvMode,
}

pub fn run(args: Args) -> Result<()> {
    let cfg = commands::load_config()?;
    let catalog = commands::load_catalog()?;
    let source = CliModelSource::from_config(cfg, catalog);
    if let Some(note) = source.plugin_note() {
        eprintln!("note: no GPU engine: {note}");
    }
    let server = ServerConfig {
        host: args.host,
        port: args.port,
        ctx: args.ctx,
        kv: args.kv,
        ..ServerConfig::default()
    };
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")?
        .block_on(torsion_server::serve(server, Arc::new(source)))
        .map_err(Into::into)
}
