//! Dev-only catalog scan: `cargo run -p torsion-catalog --example scan -- <repo> <revision> <file>...`
//! Prints the quant's `[weights]` TOML (plus a file listing for cross-checking).
use torsion_catalog::scan_hf;
use torsion_fetch::Downloader;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: scan <repo> <revision> <file>...");
        std::process::exit(2);
    }
    let dl = Downloader::new().expect("downloader");
    match scan_hf(&dl, &args[0], &args[1], &args[2..]) {
        Ok(q) => {
            for f in &q.files {
                println!("# {} {} {}", f.path, f.size, f.sha256);
            }
            println!("[weights]");
            println!("dense_bytes = {}", q.weights.dense_bytes);
            println!("expert_bytes = {}", q.weights.expert_bytes);
            println!("table_bytes = {}", q.weights.table_bytes);
        }
        Err(e) => {
            eprintln!("scan failed: {e}");
            std::process::exit(1);
        }
    }
}
