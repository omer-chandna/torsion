use clap::Parser;

/// Torsion: an open source inference engine for your PC.
#[derive(Parser)]
#[command(name = "torsion", version)]
struct Cli {}

fn main() {
    let _cli = Cli::parse();
}
