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
        if hf.sha256.is_empty() {
            return Err(CatalogError::MissingHash(path.clone()));
        }
        let header = read_remote_header(dl, &hf.url(dl.endpoint()))?;
        let b = breakdown(&header.tensors);
        total.dense_bytes = total.dense_bytes.saturating_add(b.dense_bytes);
        total.expert_bytes = total.expert_bytes.saturating_add(b.expert_bytes);
        total.table_bytes = total.table_bytes.saturating_add(b.table_bytes);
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

/// Drop a trailing `-NNNNN-of-MMMMM` shard suffix, if the stem has one.
fn strip_shard_suffix(stem: &str) -> &str {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    stem.rsplit_once("-of-")
        .filter(|(_, total)| digits(total))
        .and_then(|(head, _)| head.rsplit_once('-'))
        .filter(|(_, no)| digits(no))
        .map_or(stem, |(base, _)| base)
}

/// `dir/Model-UD-Q6_K-00001-of-00002.gguf` -> (`Q6_K`, `UD-Q6_K`).
fn names_from(path: &str) -> (String, String) {
    let file = path.rsplit('/').next().unwrap_or(path);
    let stem = file.strip_suffix(".gguf").unwrap_or(file);
    let stem = strip_shard_suffix(stem);
    let label = stem.rsplit_once("-UD-").map_or_else(
        || stem.rsplit('-').next().unwrap_or(stem).to_string(),
        |(_, q)| format!("UD-{q}"),
    );
    (crate::normalize_quant(&label), label)
}

#[cfg(test)]
mod tests {
    use super::names_from;

    fn n(p: &str) -> (String, String) {
        names_from(p)
    }

    #[test]
    fn names_from_shards_and_plain_files() {
        assert_eq!(
            n("dir/Model-UD-Q6_K-00001-of-00002.gguf"),
            ("Q6_K".to_string(), "UD-Q6_K".to_string())
        );
        assert_eq!(
            n("Model-Q4_K_M.gguf"),
            ("Q4_K_M".to_string(), "Q4_K_M".to_string())
        );
    }

    #[test]
    fn names_from_never_panics() {
        for p in [
            "x-of-y.gguf",
            "ab-of-00002.gguf",
            "\u{e9}-of-1.gguf",
            "-of-.gguf",
            "",
        ] {
            let _ = n(p);
        }
    }
}
