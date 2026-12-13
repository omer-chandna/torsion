use crate::FetchError;
use crate::download::Downloader;
use serde::Deserialize;

/// A file in a Hugging Face repository at a pinned revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfFile {
    pub repo: String,
    pub revision: String,
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

impl HfFile {
    /// Download URL under `endpoint`.
    pub fn url(&self, endpoint: &str) -> String {
        format!(
            "{}/{}/resolve/{}/{}",
            endpoint.trim_end_matches('/'),
            self.repo,
            self.revision,
            self.path
        )
    }
}

#[derive(Deserialize)]
struct TreeEntry {
    path: String,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

impl Downloader {
    /// List the LFS files directly under `dir` of `repo` at `revision`.
    /// Entries without an `lfs` object (plain files, directories) are skipped.
    pub fn hf_tree(
        &self,
        repo: &str,
        revision: &str,
        dir: &str,
    ) -> Result<Vec<HfFile>, FetchError> {
        let url = format!(
            "{}/api/models/{repo}/tree/{revision}/{dir}",
            self.endpoint()
        );
        let resp = self.send(self.get(&url))?;
        let entries: Vec<TreeEntry> = resp.json().map_err(|e| {
            FetchError::Network(format!(
                "bad tree response from {}: {e}",
                crate::download::redact_str(&url)
            ))
        })?;
        Ok(entries
            .into_iter()
            .filter_map(|e| {
                let lfs = e.lfs?;
                Some(HfFile {
                    repo: repo.to_string(),
                    revision: revision.to_string(),
                    path: e.path,
                    size: lfs.size,
                    sha256: lfs.oid,
                })
            })
            .collect())
    }
}
