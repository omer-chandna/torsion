use crate::FetchError;
use crate::download::{Downloader, redact_url, same_origin, scrub_urls};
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

/// Most pages `hf_tree` follows before it stops.
const MAX_PAGES: usize = 100;

/// The `rel="next"` target of the `Link` headers, resolved against `base`.
fn next_link(resp: &reqwest::blocking::Response, base: &reqwest::Url) -> Option<reqwest::Url> {
    for value in resp.headers().get_all(reqwest::header::LINK) {
        let mut rest = value.to_str().ok()?;
        while let Some(start) = rest.find('<') {
            let after = &rest[start + 1..];
            let end = after.find('>')?;
            let target = &after[..end];
            let tail = &after[end + 1..];
            let params = &tail[..tail.find('<').unwrap_or(tail.len())];
            let is_next = params.split([';', ',']).any(|p| {
                let p = p.trim().to_ascii_lowercase().replace('"', "");
                p.strip_prefix("rel=")
                    .is_some_and(|v| v.split_whitespace().any(|r| r == "next"))
            });
            if is_next {
                return base.join(target).ok();
            }
            rest = tail;
        }
    }
    None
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
        let endpoint = reqwest::Url::parse(self.endpoint()).map_err(|_| {
            FetchError::Network("the Hugging Face endpoint is not a valid URL".into())
        })?;
        let mut segs = vec!["api", "models"];
        segs.extend(repo.split('/'));
        segs.push("tree");
        segs.push(revision);
        segs.extend(dir.split('/').filter(|s| !s.is_empty()));
        let mut next = build_url(self.endpoint(), &segs);
        let mut entries: Vec<TreeEntry> = Vec::new();
        for _ in 0..MAX_PAGES {
            let Some(url) = next.take() else { break };
            let resp = self.send(self.get(url.as_str()))?;
            next = next_link(&resp, &url).filter(|n| same_origin(n, &endpoint));
            let page: Vec<TreeEntry> = resp.json().map_err(|e| {
                FetchError::Network(format!(
                    "bad tree response from {}: {}",
                    redact_url(&url),
                    scrub_urls(&e.to_string())
                ))
            })?;
            entries.extend(page);
        }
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
