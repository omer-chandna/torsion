use crate::CatalogError;
use crate::classify::{WeightBreakdown, breakdown};
use crate::schema::{CatalogFile, CatalogQuant};
use torsion_fetch::{Downloader, read_remote_header};

/// Build a catalog quant from Hugging Face: sizes and sha256 from the tree API,
/// the weight breakdown from each shard's remote GGUF header. `name` and
/// `label` are derived from the first file name and may be edited by hand.
pub fn scan_hf(
    dl: &Downloader,
    repo: &str,
    revision: &str,
    files: &[String],
) -> Result<CatalogQuant, CatalogError> {
    let mut trees: Vec<(String, Vec<torsion_fetch::HfFile>)> = Vec::new();
    let mut out_files = Vec::new();
    let mut total = WeightBreakdown::default();
    for path in files {
        let dir = path.rsplit_once('/').map_or("", |(d, _)| d).to_string();
        if !trees.iter().any(|(d, _)| *d == dir) {
            let tree = dl.hf_tree(repo, revision, &dir)?;
            trees.push((dir.clone(), tree));
        }
        let tree = &trees
            .iter()
            .find(|(d, _)| *d == dir)
            .expect("just inserted")
            .1;
        let hf = tree
            .iter()
            .find(|f| f.path == *path)
            .ok_or_else(|| CatalogError::MissingFile(path.clone()))?;
        let header = read_remote_header(dl, &hf.url(dl.endpoint()))?;
        let b = breakdown(&header.tensors);
        total.dense_bytes += b.dense_bytes;
        total.expert_bytes += b.expert_bytes;
        total.table_bytes += b.table_bytes;
        out_files.push(CatalogFile {
            path: hf.path.clone(),
            size: hf.size,
            sha256: hf.sha256.clone(),
        });
    }
    let (name, label) = names_from(files.first().map(String::as_str).unwrap_or(""));
    Ok(CatalogQuant {
        name,
        label,
        repo: repo.to_string(),
        revision: revision.to_string(),
        files: out_files,
        weights: total,
    })
}

/// `dir/Model-UD-Q6_K-00001-of-00002.gguf` -> (`Q6_K`, `UD-Q6_K`).
fn names_from(path: &str) -> (String, String) {
    let file = path.rsplit('/').next().unwrap_or(path);
    let stem = file.strip_suffix(".gguf").unwrap_or(file);
    let stem = match stem.rfind("-of-") {
        Some(i) if i >= 6 => &stem[..i - 6],
        _ => stem,
    };
    let label = stem.rsplit_once("-UD-").map_or_else(
        || stem.rsplit('-').next().unwrap_or(stem).to_string(),
        |(_, q)| format!("UD-{q}"),
    );
    (crate::normalize_quant(&label), label)
}
