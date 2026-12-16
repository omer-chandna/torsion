use crate::config::Config;
use crate::{commands, table};
use anyhow::Result;
use clap::Parser;
use serde::Serialize;
use torsion_catalog::{Catalog, CatalogModel, CatalogQuant};
use torsion_fetch::{DiscoveryRoots, LocalModel, LocalSource, discover};

#[derive(Parser)]
pub struct Args {
    /// Print JSON instead of a table.
    #[arg(long)]
    json: bool,
}

#[derive(Serialize)]
struct Row {
    name: String,
    source: &'static str,
    path: String,
    architecture: String,
    quant: String,
    size_bytes: u64,
    status: &'static str,
}

fn source_name(s: &LocalSource) -> &'static str {
    match s {
        LocalSource::Torsion => "torsion",
        LocalSource::Ollama { .. } => "ollama",
        LocalSource::LmStudio => "lmstudio",
        LocalSource::HuggingFaceCache { .. } => "hf-cache",
        LocalSource::LlamaCpp => "llama.cpp",
    }
}

/// The name `torsion models` prints for `m`, and the one a request's `model` field uses.
pub fn display_name(m: &LocalModel) -> String {
    match &m.source {
        LocalSource::Ollama { name } => name.clone(),
        _ => m.name.clone().unwrap_or_else(|| {
            m.path
                .file_stem()
                .map_or_else(String::new, |s| s.to_string_lossy().into_owned())
        }),
    }
}

/// `incomplete` > `catalog` > `untested` > `unsupported`.
fn classify(complete: bool, in_catalog: bool, architecture: &str) -> &'static str {
    if !complete {
        "incomplete"
    } else if in_catalog {
        "catalog"
    } else if matches!(architecture, "qwen35" | "qwen4exp") {
        "untested"
    } else {
        "unsupported"
    }
}

/// The catalog model and quant that `m` is a download of: same first file name and total size.
pub fn catalog_match<'a>(
    m: &LocalModel,
    catalog: &'a Catalog,
) -> Option<(&'a CatalogModel, &'a CatalogQuant)> {
    let file = m.path.file_name().and_then(|f| f.to_str());
    catalog.models.iter().find_map(|c| {
        c.quants
            .iter()
            .find(|q| {
                q.total_bytes() == m.total_bytes
                    && q.files
                        .first()
                        .is_some_and(|f| f.path.rsplit('/').next() == file)
            })
            .map(|q| (c, q))
    })
}

fn status(m: &LocalModel, catalog: &Catalog) -> &'static str {
    classify(
        m.complete,
        catalog_match(m, catalog).is_some(),
        &m.architecture,
    )
}

/// Every GGUF model found on this machine, warning on stderr about what cannot be read.
pub fn discover_local(cfg: &Config) -> Vec<LocalModel> {
    discover_local_with(cfg, &mut |w| eprintln!("warning: {w}"))
}

/// As [`discover_local`], giving each warning to `warn`.
pub fn discover_local_with(cfg: &Config, warn: &mut dyn FnMut(String)) -> Vec<LocalModel> {
    let mut roots = DiscoveryRoots::default_for_user(&commands::models_dir(cfg));
    let p = &cfg.paths;
    if let Some(d) = &p.ollama_dir {
        roots.ollama = Some(d.clone());
    }
    if !p.lmstudio_dirs.is_empty() {
        roots.lmstudio = p.lmstudio_dirs.clone();
    }
    if let Some(d) = &p.hf_hub_dir {
        roots.hf_hub = Some(d.clone());
    }
    if let Some(d) = &p.llama_cpp_dir {
        roots.llama_cpp = Some(d.clone());
    }
    discover(&roots, warn)
}

pub fn run(args: Args) -> Result<()> {
    let cfg = commands::load_config()?;
    let catalog = commands::load_catalog()?;
    let found = discover_local(&cfg);
    let rows: Vec<Row> = found
        .iter()
        .map(|m| Row {
            name: display_name(m),
            source: source_name(&m.source),
            path: m.path.display().to_string(),
            architecture: m.architecture.clone(),
            quant: m.quant.clone(),
            size_bytes: m.total_bytes,
            status: status(m, &catalog),
        })
        .collect();

    if args.json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    if rows.is_empty() {
        println!("No models found.");
        return Ok(());
    }
    let cells: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            vec![
                r.name.clone(),
                r.source.to_string(),
                r.architecture.clone(),
                r.quant.clone(),
                table::size_g(r.size_bytes),
                r.status.to_string(),
            ]
        })
        .collect();
    print!(
        "{}",
        table::render(
            &["NAME", "SOURCE", "ARCH", "QUANT", "SIZE", "STATUS"],
            &cells
        )
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::classify;

    #[test]
    fn status_precedence() {
        // Incomplete wins over everything, even a catalog match.
        assert_eq!(classify(false, true, "qwen4exp"), "incomplete");
        assert_eq!(classify(false, false, "llama"), "incomplete");
        assert_eq!(classify(true, true, "qwen4exp"), "catalog");
        assert_eq!(classify(true, false, "qwen35"), "untested");
        assert_eq!(classify(true, false, "qwen4exp"), "untested");
        assert_eq!(classify(true, false, "llama"), "unsupported");
    }
}
