use crate::FetchError;
use crate::download::Downloader;
use std::io::{Cursor, Read};
use torsion_gguf::{GgufError, GgufFile};

const START: u64 = 8 << 20;
const MAX: u64 = 256 << 20;

/// Read the header of a remote GGUF file without downloading it: ranged GETs of
/// the first 8 MiB, doubling up to 256 MiB while parsing fails with `Truncated`.
pub fn read_remote_header(dl: &Downloader, url: &str) -> Result<GgufFile, FetchError> {
    let mut n = START;
    loop {
        let resp = dl.send(dl.get(url).header("Range", format!("bytes=0-{}", n - 1)))?;
        let total = if resp.status().as_u16() == 206 {
            resp.headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.rsplit('/').next())
                .and_then(|t| t.trim().parse::<u64>().ok())
        } else {
            resp.content_length()
        }
        .ok_or_else(|| {
            FetchError::Network(format!(
                "no total length from {}",
                crate::download::redact_str(url)
            ))
        })?;

        let mut buf = Vec::new();
        resp.take(n)
            .read_to_end(&mut buf)
            .map_err(|e| FetchError::Network(e.to_string()))?;

        match GgufFile::read(&mut Cursor::new(buf), total) {
            Ok(f) => return Ok(f),
            Err(GgufError::Truncated { .. }) if n < total && n < MAX => n *= 2,
            Err(e) => return Err(e.into()),
        }
    }
}
