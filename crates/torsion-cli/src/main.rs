use clap::{CommandFactory, FromArgMatches, Parser};

/// Torsion: an open source inference engine for your PC.
#[derive(Parser)]
#[command(name = "torsion")]
struct Cli {}

fn version_string() -> String {
    format!(
        "{} (native abi {})",
        env!("CARGO_PKG_VERSION"),
        torsion_sys::abi_version()
    )
}

fn main() {
    let matches = Cli::command()
        .version(&*version_string().leak())
        .get_matches();
    let _cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
}
