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
    /// Download URL under `endpoint`, every path segment percent-encoded and
    /// the revision sent as a single segment.
    pub fn url(&self, endpoint: &str) -> String {
        let mut segs: Vec<&str> = self.repo.split('/').collect();
        segs.push("resolve");
        segs.push(&self.revision);
        segs.extend(self.path.split('/'));
        match build_url(endpoint, &segs) {
            Some(u) => u.to_string(),
            None => format!(
                "{}/{}/resolve/{}/{}",
                endpoint.trim_end_matches('/'),
                self.repo,
                self.revision,
                self.path
            ),
        }
    }
}

/// `endpoint` with each of `segs` appended as one percent-encoded path
/// segment; `None` when `endpoint` is not a usable base URL.
fn build_url(endpoint: &str, segs: &[&str]) -> Option<reqwest::Url> {
    let mut url = reqwest::Url::parse(endpoint).ok()?;
    {
        let mut path = url.path_segments_mut().ok()?;
        path.pop_if_empty();
        for seg in segs {
            path.push(seg);
        }
    }
    Some(url)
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
