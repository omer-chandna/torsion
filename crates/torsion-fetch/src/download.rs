use crate::FetchError;
use crate::hf::HfFile;
use reqwest::blocking::{Client, RequestBuilder, Response};
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const SPARE: u64 = 1 << 30;
const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// Download progress events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Progress {
    Started {
        total: u64,
        resumed_from: u64,
    },
    Advanced {
        bytes: u64,
    },
    /// Re-reading an existing `.part` to hash it: `done` of `total` bytes.
    Rehashing {
        done: u64,
        total: u64,
    },
    Verifying,
    Done,
}

type SpaceFn = fn(&Path) -> io::Result<u64>;

/// Resumable, verified downloader for Hugging Face files.
pub struct Downloader {
    client: Client,
    endpoint: String,
    token: Option<String>,
    space_fn: SpaceFn,
}

const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// The blocking reqwest client applies `timeout` to the wait for the response
/// headers and to each individual body `read`, not to the whole transfer. So a
/// dead peer fails within `read_timeout` while a multi-hour download of a
/// healthy connection is never cut off.
fn build_client(read_timeout: Duration) -> Result<Client, FetchError> {
    Client::builder()
        .timeout(Some(read_timeout))
        .connect_timeout(Duration::from_secs(30))
        .user_agent(concat!("torsion/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(net)
}

/// Bytes still to download for `file` under `dest_dir`: 0 when the finished
/// file is already there, else its size minus the length of a `.part`.
pub fn remaining_bytes(file: &HfFile, dest_dir: &Path) -> u64 {
    let dest = dest_dir.join(file.repo.replace('/', "__")).join(&file.path);
    if fs::metadata(&dest).is_ok_and(|m| m.is_file() && m.len() == file.size) {
        return 0;
    }
    let part_len = fs::metadata(with_suffix(&dest, ".part")).map_or(0, |m| m.len());
    // A part longer than the file is discarded by `download`: no progress.
    if part_len > file.size {
        return file.size;
    }
    file.size - part_len
}

/// Free bytes on the volume holding `dir`; `TORSION_DISK_FREE` (bytes) overrides it.
pub fn disk_free(dir: &Path) -> io::Result<u64> {
    if let Some(v) = std::env::var("TORSION_DISK_FREE")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        return Ok(v);
    }
    fs4::available_space(dir)
}

fn token_from_env() -> Option<String> {
    let clean = |s: String| {
        let s = s.trim().to_string();
        (!s.is_empty()).then_some(s)
    };
    if let Some(t) = std::env::var("HF_TOKEN").ok().and_then(clean) {
        return Some(t);
    }
    let home = crate::env::hf_home()?;
    fs::read_to_string(home.join("token")).ok().and_then(clean)
}

fn check_segments(what: &str, value: &str) -> Result<(), FetchError> {
    let bad = |why: &str| FetchError::UnsafePath(format!("{what} {value:?}: {why}"));
    if value.is_empty() {
        return Err(bad("empty"));
    }
    for seg in value.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(bad("empty, `.` or `..` segment"));
        }
        if seg.contains([':', '\\', '\0']) {
            return Err(bad("contains `:`, `\\` or NUL"));
        }
        if seg.ends_with(['.', ' ']) {
            return Err(bad("ends with `.` or a space"));
        }
        let stem = seg.split('.').next().unwrap_or(seg).to_ascii_uppercase();
        let digit = |p: &str| {
            stem.strip_prefix(p)
                .is_some_and(|d| matches!(d.as_bytes(), [b'1'..=b'9']))
        };
        if matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL") || digit("COM") || digit("LPT") {
            return Err(bad("reserved device name"));
        }
        let mut comps = Path::new(seg).components();
        if !matches!(
            (comps.next(), comps.next()),
            (Some(std::path::Component::Normal(_)), None)
        ) {
            return Err(bad("not a plain name"));
        }
    }
    Ok(())
}

/// Reject repo and file paths that could leave the download directory.
pub(crate) fn check_hf_file(file: &HfFile) -> Result<(), FetchError> {
    check_segments("repo", &file.repo)?;
    check_segments("path", &file.path)
}

fn with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut s: OsString = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

fn net(e: impl std::fmt::Display) -> FetchError {
    FetchError::Network(e.to_string())
}

/// Network error text without the request URL, which may carry a signed query.
fn net_req(e: reqwest::Error) -> FetchError {
    net(e.without_url())
}

/// `url` without credentials, query or fragment, safe to show in an error.
pub(crate) fn redact_url(url: &reqwest::Url) -> String {
    let mut u = url.clone();
    u.set_query(None);
    u.set_fragment(None);
    let _ = u.set_username("");
    let _ = u.set_password(None);
    u.to_string()
}

/// Cuts the query and fragment off every URL inside free-form error text.
pub(crate) fn scrub_urls(text: &str) -> String {
    text.split(' ')
        .map(|w| match w.find("://") {
            Some(_) => w.split(['?', '#']).next().unwrap_or(w).to_string(),
            None => w.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Same for a URL held as text; unparsable text is cut at the first `?` or `#`.
pub(crate) fn redact_str(url: &str) -> String {
    match reqwest::Url::parse(url) {
        Ok(u) => redact_url(&u),
        Err(_) => url.split(['?', '#']).next().unwrap_or("").to_string(),
    }
}

/// Same scheme, host and port (the scheme's default port when none is given).
pub(crate) fn same_origin(a: &reqwest::Url, b: &reqwest::Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str() == b.host_str()
        && a.port_or_known_default() == b.port_or_known_default()
}

impl Downloader {
    /// Endpoint from `HF_ENDPOINT` (default `https://huggingface.co`), token from
    /// `HF_TOKEN` or `<HF_HOME or ~/.cache/huggingface>/token`.
    pub fn new() -> Result<Self, FetchError> {
        let client = build_client(DEFAULT_READ_TIMEOUT)?;
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .filter(|e| !e.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_ENDPOINT.to_string());
        Ok(Downloader {
            client,
            endpoint: endpoint.trim_end_matches('/').to_string(),
            token: token_from_env(),
            space_fn: disk_free,
        })
    }

    pub fn with_endpoint(mut self, endpoint: &str) -> Self {
        self.endpoint = endpoint.trim_end_matches('/').to_string();
        self
    }

    /// Replace the token (`None` sends no `Authorization` header at all).
    pub fn with_token(mut self, token: Option<String>) -> Self {
        self.token = token;
        self
    }

    /// How long a response header or a single body read may stall before the
    /// call fails with `Network` (default 60 s). The `.part` is kept.
    pub fn with_read_timeout(mut self, timeout: Duration) -> Self {
        self.client = build_client(timeout).expect("the same client config built once already");
        self
    }

    pub fn with_space_fn(mut self, f: SpaceFn) -> Self {
        self.space_fn = f;
        self
    }

    /// Fail with `InsufficientSpace` unless the volume under `dest_dir` has room
    /// for everything still to download in `files`, plus 1 GiB spare (no spare
    /// is asked for when nothing remains). Makes no
    /// request and creates nothing.
    pub fn check_space(&self, files: &[HfFile], dest_dir: &Path) -> Result<(), FetchError> {
        let mut missing = 0u64;
        for f in files {
            check_hf_file(f)?;
            missing = missing.saturating_add(remaining_bytes(f, dest_dir));
        }
        if missing == 0 {
            return Ok(());
        }
        let needed = missing.saturating_add(SPARE);
        let existing = dest_dir
            .ancestors()
            .find(|a| a.is_dir())
            .unwrap_or_else(|| Path::new("."));
        let available = (self.space_fn)(existing)?;
        if available < needed {
            return Err(FetchError::InsufficientSpace { needed, available });
        }
        Ok(())
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// A GET request; the bearer token is attached only when `url` has the
    /// endpoint's exact origin (scheme, host and port).
    pub(crate) fn get(&self, url: &str) -> RequestBuilder {
        let req = self.client.get(url);
        let Some(token) = &self.token else { return req };
        match (
            reqwest::Url::parse(url),
            reqwest::Url::parse(&self.endpoint),
        ) {
            (Ok(a), Ok(b)) if same_origin(&a, &b) => req.bearer_auth(token),
            _ => req,
        }
    }

    /// Send, mapping transport failures to `Network` and non-2xx to `Http`.
    pub(crate) fn send(&self, req: RequestBuilder) -> Result<Response, FetchError> {
        let resp = req.send().map_err(net_req)?;
        if resp.status().is_success() {
            Ok(resp)
        } else {
            Err(FetchError::Http {
                status: resp.status().as_u16(),
                url: redact_url(resp.url()),
            })
        }
    }

    /// Download `file` into `dest_dir/<repo with "/" as "__">/<path>`, resuming a
    /// `.part` file when present, and verify its SHA-256.
    pub fn download(
        &self,
        file: &HfFile,
        dest_dir: &Path,
        on: &mut dyn FnMut(Progress),
    ) -> Result<PathBuf, FetchError> {
        check_hf_file(file)?;
        let dest = dest_dir.join(file.repo.replace('/', "__")).join(&file.path);
        if fs::metadata(&dest).is_ok_and(|m| m.is_file() && m.len() == file.size) {
            return Ok(dest);
        }
        let parent = dest.parent().expect("dest has a parent");
        fs::create_dir_all(parent)?;

        // A sidecar lock, never the `.part` itself: on Windows a lock on the
        // part would block this call's own writes.
        let lock_path = with_suffix(&dest, ".lock");
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => return Err(FetchError::Busy(dest)),
            // A file system without locking (e.g. smbfs): go on unlocked.
            Err(fs::TryLockError::Error(e)) if e.kind() == io::ErrorKind::Unsupported => {}
            Err(fs::TryLockError::Error(e)) => return Err(e.into()),
        }
        // Whoever held the lock may have finished the file while we were
        // checking above.
        if fs::metadata(&dest).is_ok_and(|m| m.is_file() && m.len() == file.size) {
            drop(lock);
            let _ = fs::remove_file(&lock_path);
            return Ok(dest);
        }
        let result = self.download_locked(file, &dest, on);
        drop(lock);
        if result.is_ok() {
            let _ = fs::remove_file(&lock_path);
        }
        result
    }

    fn download_locked(
        &self,
        file: &HfFile,
        dest: &Path,
        on: &mut dyn FnMut(Progress),
    ) -> Result<PathBuf, FetchError> {
        let parent = dest.parent().expect("dest has a parent");
        let part = with_suffix(dest, ".part");

        let mut part_len = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if part_len > file.size {
            fs::remove_file(&part)?;
            part_len = 0;
        }

        if part_len < file.size {
            let needed = (file.size - part_len).saturating_add(SPARE);
            let available = (self.space_fn)(parent)?;
            if available < needed {
                return Err(FetchError::InsufficientSpace { needed, available });
            }
        }

        let mut hasher = Sha256::new();
        let mut written = 0u64;
        let mut out: Option<BufWriter<File>> = None;

        if part_len < file.size {
            // Hash the existing part before any request goes out, so the connection
            // is never left idle while a multi-GB part is read. A 200 discards it.
            if part_len > 0 {
                hash_file(&part, &mut hasher, on)?;
            }
            let url = file.url(&self.endpoint);
            let mut resume_from = part_len;
            let (resp, resume) = loop {
                let mut req = self.get(&url);
                if resume_from > 0 {
                    req = req.header("Range", format!("bytes={resume_from}-"));
                }
                let resp = req.send().map_err(net_req)?;
                let status = resp.status().as_u16();
                match (resume_from > 0, status) {
                    (true, 206) => {
                        let range = resp
                            .headers()
                            .get(reqwest::header::CONTENT_RANGE)
                            .and_then(|v| v.to_str().ok())
                            .and_then(parse_content_range);
                        if range.is_some_and(|(s, t)| s == resume_from && t == file.size) {
                            break (resp, true);
                        }
                        // The bytes are not the ones asked for: start over with a plain GET.
                        hasher = Sha256::new();
                        resume_from = 0;
                    }
                    (_, 200) => break (resp, false),
                    _ => {
                        return Err(FetchError::Http {
                            status,
                            url: redact_url(resp.url()),
                        });
                    }
                }
            };
            let f = if resume {
                written = part_len;
                OpenOptions::new().append(true).open(&part)?
            } else {
                hasher = Sha256::new();
                OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(&part)?
            };
            on(Progress::Started {
                total: file.size,
                resumed_from: written,
            });
            let mut w = BufWriter::with_capacity(1 << 20, f);
            let mut resp = resp;
            let mut buf = vec![0u8; 256 * 1024];
            let result = loop {
                // Never take more than the file's size; the hash then decides.
                let want = (file.size - written).min(buf.len() as u64) as usize;
                if want == 0 {
                    break Ok(());
                }
                match resp.read(&mut buf[..want]) {
                    Ok(0) => break Ok(()),
                    Ok(n) => {
                        hasher.update(&buf[..n]);
                        if let Err(e) = w.write_all(&buf[..n]) {
                            break Err(FetchError::Io(e));
                        }
                        written += n as u64;
                        on(Progress::Advanced { bytes: n as u64 });
                    }
                    Err(e) => break Err(FetchError::Network(scrub_urls(&e.to_string()))),
                }
            };
            // Keep whatever arrived, even on failure, so the next run resumes.
            w.flush()?;
            if result.is_ok() {
                w.get_ref().sync_all()?;
            }
            out = Some(w);
            result?;
            if written < file.size {
                return Err(FetchError::Network(format!(
                    "connection closed after {written} of {} bytes",
                    file.size
                )));
            }
        } else {
            // The part is already complete; only verification is left.
            hash_file(&part, &mut hasher, on)?;
            on(Progress::Started {
                total: file.size,
                resumed_from: part_len,
            });
        }
        drop(out);

        on(Progress::Verifying);
        let actual = hex(&hasher.finalize());
        if !actual.eq_ignore_ascii_case(&file.sha256) {
            let _ = fs::remove_file(&part);
            return Err(FetchError::HashMismatch {
                path: dest.to_path_buf(),
                expected: file.sha256.clone(),
                actual,
            });
        }
        if dest.exists() {
            fs::remove_file(dest)?;
        }
        fs::rename(&part, dest)?;
        on(Progress::Done);
        Ok(dest.to_path_buf())
    }
}

/// `bytes S-E/T` -> `(S, T)`; `None` when malformed (including an unknown total).
fn parse_content_range(v: &str) -> Option<(u64, u64)> {
    let (range, total) = v.trim().strip_prefix("bytes ")?.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    let (start, end): (u64, u64) = (start.trim().parse().ok()?, end.trim().parse().ok()?);
    (start <= end).then_some((start, total.trim().parse().ok()?))
}

/// Hash `path` into `hasher`, reporting `Rehashing` every 64 MiB and at the end.
fn hash_file(path: &Path, hasher: &mut Sha256, on: &mut dyn FnMut(Progress)) -> io::Result<()> {
    const STEP: u64 = 64 << 20;
    let mut f = File::open(path)?;
    let total = f.metadata()?.len();
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut reported) = (0u64, 0u64);
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            on(Progress::Rehashing { done, total });
            return Ok(());
        }
        hasher.update(&buf[..n]);
        done += n as u64;
        if done - reported >= STEP {
            reported = done;
            on(Progress::Rehashing { done, total });
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_auth(endpoint: &str, url: &str) -> bool {
        let d = Downloader::new()
            .unwrap()
            .with_endpoint(endpoint)
            .with_token(Some("tok".into()));
        let req = d.get(url).build().unwrap();
        req.headers().contains_key("authorization")
    }

    #[test]
    fn token_is_sent_only_to_the_exact_origin() {
        assert!(has_auth("https://h", "https://h/x"));
        assert!(has_auth("https://h", "https://h:443/x"));
        assert!(!has_auth("https://h", "http://h/x"));
        assert!(!has_auth("https://h", "https://h:8443/x"));
        assert!(!has_auth("https://h", "https://other/x"));
    }

    #[test]
    fn disk_free_reports_free_space() {
        let dir = tempfile::tempdir().unwrap();
        // Skip when a developer has the hidden hook set.
        if std::env::var_os("TORSION_DISK_FREE").is_none() {
            assert!(disk_free(dir.path()).unwrap() > 0);
        }
    }
}
