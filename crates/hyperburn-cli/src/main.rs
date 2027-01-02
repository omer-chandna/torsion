mod commands;
mod config;
mod connect;
mod model_source;
mod paths;
mod service;
mod table;

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};

/// Hyperburn: an open source inference engine for your PC.
#[derive(Parser)]
#[command(name = "hyperburn")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show this machine's hardware.
    Hw(commands::hw::Args),
    /// Recommend catalog models for this machine.
    Recommend(commands::recommend::Args),
    /// List the GGUF models found on this machine.
    Models(commands::models::Args),
    /// Download a catalog model, e.g. `qwen4-35b-a3b:q6_k`.
    Pull(commands::pull::Args),
    /// Read and change the configuration.
    Config(commands::config::Args),
    /// Serve an OpenAI-compatible API.
    Serve(commands::serve::Args),
    /// Manage `hyperburn serve` as a background login service.
    Service(commands::service::Args),
    /// Measure decode speed on a model.
    Bench(commands::bench::Args),
    /// Find the fastest settings for a model on this machine, and keep them for serve and bench.
    Tune(commands::tune::Args),
    /// Connect a coding agent to hyperburn serve, e.g. `hyperburn connect opencode`.
    Connect(commands::connect::Args),
    Conversations(commands::conversations::Args),
    /// Show tokens generated locally and sent to frontier models, e.g. `hyperburn usage --since 7d`.
    Usage(commands::usage::Args),
}

fn version_string() -> String {
    format!(
        "{} (native abi {})",
        env!("CARGO_PKG_VERSION"),
        hyperburn_sys::abi_version()
    )
}

fn main() {
    if let Err(e) = hyperburn_sys::check_abi(hyperburn_sys::abi_version()) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    let matches = Cli::command()
        .version(&*version_string().leak())
        .get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    let result = match cli.command {
        Command::Hw(a) => commands::hw::run(a),
        Command::Recommend(a) => commands::recommend::run(a),
        Command::Models(a) => commands::models::run(a),
        Command::Pull(a) => commands::pull::run(a),
        Command::Config(a) => commands::config::run(a),
        Command::Serve(a) => commands::serve::run(a),
        Command::Service(a) => commands::service::run(a),
        Command::Bench(a) => commands::bench::run(a),
        Command::Tune(a) => commands::tune::run(a),
        Command::Connect(a) => commands::connect::run(a),
        Command::Conversations(a) => commands::conversations::run(a),
        Command::Usage(a) => commands::usage::run(a),
    };
    if let Err(e) = result {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}
