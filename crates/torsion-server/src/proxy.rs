//! Forwarding to Anthropic: requests for models this server does not run, and paths it does not
//! serve, go to the upstream unchanged, and its answer comes back unchanged and unbuffered.
//!
//! Nothing here looks at, logs or keeps what passes through: no headers, prompts or completions.
//! For metered `/v1/messages` responses, only token counts are read from a side copy as chunks
//! stream past.

use std::io::{self, Write};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use brotli_decompressor::DecompressorWriter;
use flate2::write::{GzDecoder, ZlibDecoder};
use serde_json::Value;
use tokio_stream::Stream;

use crate::anthropic::AnthropicError;
use crate::model::ServeError;
use crate::openai::{ApiError, now};
use crate::usage::{Agent, Record, Served, UsageLog};

/// Headers that describe one connection, not the message: never passed on, in either direction.
const HOP_BY_HOP: [HeaderName; 8] = [
    header::CONNECTION,
    HeaderName::from_static("keep-alive"),
    header::PROXY_AUTHENTICATE,
    header::PROXY_AUTHORIZATION,
    header::TE,
    header::TRAILER,
    header::TRANSFER_ENCODING,
    header::UPGRADE,
];

/// Largest single SSE line buffered while scanning for usage events.
const MAX_SSE_LINE: usize = 1 << 20;
/// Largest non-streaming JSON response buffered for usage extraction.
const MAX_JSON_BODY: usize = 8 << 20;

/// Wire format of a forwarded upstream API, for usage tapping and 502 error formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TapFormat {
    Anthropic,
    Responses,
}

/// Metadata attached to a forwarded request so its response can be metered.
pub(crate) struct Meter {
    pub agent: Agent,
    pub model: String,
    pub format: TapFormat,
    pub log: UsageLog,
}

/// Token counts read from a forwarded frontier response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub input: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub output: u64,
}

/// The upstream API and the client that reaches it.
pub(crate) struct Upstream {
    base: String,
    /// `host[:port]` of `base`, for error messages.
    host: String,
    format: TapFormat,
    client: reqwest::Client,
}

impl Upstream {
    pub(crate) fn new(base: &str, format: TapFormat) -> Result<Self, ServeError> {
        let base = base.trim_end_matches('/').to_string();
        let url = reqwest::Url::parse(&base)
            .map_err(|e| ServeError::Bind(format!("bad upstream URL `{base}`: {e}")))?;
        let host = match (url.host_str(), url.port()) {
            (Some(h), Some(p)) => format!("{h}:{p}"),
            (Some(h), None) => h.to_string(),
            _ => {
                return Err(ServeError::Bind(format!(
                    "bad upstream URL `{base}`: no host"
                )));
            }
        };
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| ServeError::Bind(format!("cannot set up forwarding to {host}: {e}")))?;
        Ok(Self {
            base,
            host,
            format,
            client,
        })
    }

    pub(crate) fn base(&self) -> &str {
        &self.base
    }

    /// Sends the request on and answers with the upstream's status, headers and body stream. A
    /// connection or TLS failure is a 502 the client retries.
    pub(crate) async fn forward(
        &self,
        method: Method,
        path_and_query: &str,
        headers: &HeaderMap,
        body: Bytes,
        meter: Option<Meter>,
    ) -> Response {
        let resp = match self.send(method, path_and_query, headers, body).await {
            Ok(r) => r,
            Err(e) => return self.unreachable(&e),
        };
        let status = resp.status();
        let mut out = Response::builder().status(status);
        if let Some(h) = out.headers_mut() {
            copy_headers(resp.headers(), h);
        }
        let tap = meter
            .filter(|m| m.log.is_enabled())
            .and_then(|m| start_tap(status, resp.headers(), m));
        // The body is passed on as it arrives. If the client leaves, the response is dropped, and
        // with it the stream and the upstream connection.
        let body = match tap {
            Some(state) => Body::from_stream(TappedStream {
                inner: Box::pin(resp.bytes_stream()),
                state: Some(state),
            }),
            None => Body::from_stream(resp.bytes_stream()),
        };
        out.body(body)
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
    }

    /// Sends the request and returns the upstream's response as it is.
    pub(crate) async fn send(
        &self,
        method: Method,
        path_and_query: &str,
        headers: &HeaderMap,
        body: Bytes,
    ) -> Result<reqwest::Response, reqwest::Error> {
        let mut h = HeaderMap::with_capacity(headers.len());
        copy_headers(headers, &mut h);
        h.remove(header::HOST);
        h.remove(header::CONTENT_LENGTH);
        self.client
            .request(method, format!("{}{path_and_query}", self.base))
            .headers(h)
            .body(body)
            .send()
            .await
    }

    /// The 502 for a request that could not reach the upstream. It names the upstream, never the
    /// request.
    fn unreachable(&self, e: &reqwest::Error) -> Response {
        let mut cause: &dyn std::error::Error = e;
        while let Some(inner) = cause.source() {
            cause = inner;
        }
        let what = if e.is_timeout() {
            "timed out".to_string()
        } else {
            cause.to_string()
        };
        let mut r = match self.format {
            TapFormat::Anthropic => AnthropicError {
                status: StatusCode::BAD_GATEWAY,
                kind: "api_error",
                message: format!("cannot reach the Anthropic API at {}: {what}", self.host),
            }
            .into_response(),
            TapFormat::Responses => ApiError {
                status: StatusCode::BAD_GATEWAY,
                kind: "server_error",
                param: None,
                code: Some("upstream_unreachable"),
                message: format!("cannot reach the Codex upstream at {}: {what}", self.host),
            }
            .into_response(),
        };
        r.headers_mut()
            .insert("x-should-retry", HeaderValue::from_static("true"));
        r
    }
}

/// Copies every header line from `from` to `to`, repeats and their order included, except the
/// hop-by-hop ones and any `from` names in its `Connection` header.
fn copy_headers(from: &HeaderMap, to: &mut HeaderMap) {
    let named: Vec<String> = from
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .map(|n| n.trim().to_ascii_lowercase())
        .collect();
    for (name, value) in from {
        if HOP_BY_HOP.contains(name) || named.iter().any(|n| n == name.as_str()) {
            continue;
        }
        to.append(name.clone(), value.clone());
    }
}

// ----------------------------------------------------------------------------- response metering

/// Extracts `usage` counts from either an SSE stream or a JSON body without buffering or altering
/// the client's copy.
pub(crate) struct UsageTap {
    format: TapFormat,
    kind: TapKind,
}

enum TapKind {
    Sse {
        pending: Vec<u8>,
        skip_line: bool,
        seen: bool,
        counts: Counts,
    },
    Json {
        buf: Vec<u8>,
        over_limit: bool,
    },
}

impl UsageTap {
    pub(crate) fn sse(format: TapFormat) -> Self {
        Self {
            format,
            kind: TapKind::Sse {
                pending: Vec::new(),
                skip_line: false,
                seen: false,
                counts: Counts::default(),
            },
        }
    }

    pub(crate) fn json(format: TapFormat) -> Self {
        Self {
            format,
            kind: TapKind::Json {
                buf: Vec::new(),
                over_limit: false,
            },
        }
    }

    pub(crate) fn feed(&mut self, bytes: &[u8]) {
        let format = self.format;
        match &mut self.kind {
            TapKind::Sse {
                pending,
                skip_line,
                seen,
                counts,
            } => {
                let mut rest = bytes;
                while let Some(nl) = rest.iter().position(|&b| b == b'\n') {
                    let part = &rest[..nl];
                    rest = &rest[nl + 1..];
                    if *skip_line {
                        *skip_line = false;
                        pending.clear();
                        continue;
                    }
                    if pending.len() + part.len() <= MAX_SSE_LINE {
                        pending.extend_from_slice(part);
                        parse_sse_line(format, pending, seen, counts);
                    }
                    pending.clear();
                }
                if !rest.is_empty() && !*skip_line {
                    if pending.len() + rest.len() > MAX_SSE_LINE {
                        pending.clear();
                        *skip_line = true;
                    } else {
                        pending.extend_from_slice(rest);
                    }
                }
            }
            TapKind::Json { buf, over_limit } => {
                if *over_limit {
                    return;
                }
                if buf.len() + bytes.len() > MAX_JSON_BODY {
                    buf.clear();
                    *over_limit = true;
                } else {
                    buf.extend_from_slice(bytes);
                }
            }
        }
    }

    pub(crate) fn finish(self, complete: bool) -> Option<Counts> {
        let format = self.format;
        match self.kind {
            TapKind::Sse {
                pending,
                skip_line,
                mut seen,
                mut counts,
            } => {
                if complete && !skip_line && !pending.is_empty() {
                    parse_sse_line(format, &pending, &mut seen, &mut counts);
                }
                seen.then_some(counts)
            }
            TapKind::Json { buf, over_limit } => {
                if !complete || over_limit {
                    return None;
                }
                let v: Value = serde_json::from_slice(&buf).ok()?;
                parse_json_usage(format, &v)
            }
        }
    }
}

impl Write for UsageTap {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.feed(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn parse_sse_line(format: TapFormat, line: &[u8], seen: &mut bool, counts: &mut Counts) {
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    let Ok(s) = std::str::from_utf8(line) else {
        return;
    };
    let Some(payload) = s.strip_prefix("data:") else {
        return;
    };
    let payload = payload.trim_start();
    match format {
        TapFormat::Anthropic => {
            if !payload.contains("\"message_start\"") && !payload.contains("\"message_delta\"") {
                return;
            }
            let Ok(v) = serde_json::from_str::<Value>(payload) else {
                return;
            };
            match v["type"].as_str() {
                Some("message_start") => {
                    *seen = true;
                    apply_anthropic_usage(&v["message"]["usage"], counts);
                }
                Some("message_delta") => {
                    apply_anthropic_usage(&v["usage"], counts);
                }
                _ => {}
            }
        }
        TapFormat::Responses => {
            if !payload.contains("\"response.completed\"")
                && !payload.contains("\"response.incomplete\"")
            {
                return;
            }
            let Ok(v) = serde_json::from_str::<Value>(payload) else {
                return;
            };
            if matches!(
                v["type"].as_str(),
                Some("response.completed" | "response.incomplete")
            ) && let Some(c) = extract_responses_usage(&v["response"]["usage"])
            {
                *seen = true;
                *counts = c;
            }
        }
    }
}

fn apply_anthropic_usage(u: &Value, counts: &mut Counts) {
    if let Some(n) = u["input_tokens"].as_u64() {
        counts.input = n;
    }
    if let Some(n) = u["cache_read_input_tokens"].as_u64() {
        counts.cache_read = n;
    }
    if let Some(n) = u["cache_creation_input_tokens"].as_u64() {
        counts.cache_write = n;
    }
    if let Some(n) = u["output_tokens"].as_u64() {
        counts.output = n;
    }
}

/// OpenAI Responses usage: `input_tokens` includes `input_tokens_details.cached_tokens`, so we
/// store non-overlapping `input = input_tokens - cached` and `cache_read = cached`.
fn extract_responses_usage(u: &Value) -> Option<Counts> {
    if !u.is_object() {
        return None;
    }
    let input_total = u["input_tokens"].as_u64();
    let output = u["output_tokens"].as_u64();
    let cached = u["input_tokens_details"]["cached_tokens"].as_u64();
    if input_total.is_none() && output.is_none() && cached.is_none() {
        return None;
    }
    let cached = cached.unwrap_or(0);
    Some(Counts {
        input: input_total.unwrap_or(0).saturating_sub(cached),
        cache_read: cached,
        cache_write: 0,
        output: output.unwrap_or(0),
    })
}

fn parse_json_usage(format: TapFormat, v: &Value) -> Option<Counts> {
    let u = v.get("usage")?;
    match format {
        TapFormat::Anthropic => {
            if !u.is_object() {
                return None;
            }
            let has_any = u["input_tokens"].as_u64().is_some()
                || u["output_tokens"].as_u64().is_some()
                || u["cache_read_input_tokens"].as_u64().is_some()
                || u["cache_creation_input_tokens"].as_u64().is_some();
            if !has_any {
                return None;
            }
            let mut counts = Counts::default();
            apply_anthropic_usage(u, &mut counts);
            Some(counts)
        }
        TapFormat::Responses => extract_responses_usage(u),
    }
}

enum Decoder {
    Plain(UsageTap),
    Gzip(GzDecoder<UsageTap>),
    Deflate(ZlibDecoder<UsageTap>),
    Brotli(Box<DecompressorWriter<UsageTap>>),
    Failed,
}

impl Decoder {
    fn for_encoding(encoding: Option<&str>, tap: UsageTap) -> Option<Self> {
        let Some(raw) = encoding else {
            return Some(Self::Plain(tap));
        };
        let parts: Vec<&str> = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        match parts.as_slice() {
            [] => Some(Self::Plain(tap)),
            [one] if one.eq_ignore_ascii_case("identity") => Some(Self::Plain(tap)),
            [one] if one.eq_ignore_ascii_case("gzip") || one.eq_ignore_ascii_case("x-gzip") => {
                Some(Self::Gzip(GzDecoder::new(tap)))
            }
            [one] if one.eq_ignore_ascii_case("deflate") => {
                Some(Self::Deflate(ZlibDecoder::new(tap)))
            }
            [one] if one.eq_ignore_ascii_case("br") => {
                Some(Self::Brotli(Box::new(DecompressorWriter::new(tap, 4096))))
            }
            _ => {
                warn_unsupported_encoding(raw);
                None
            }
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        let ok = match self {
            Self::Plain(t) => {
                t.feed(bytes);
                true
            }
            Self::Gzip(d) => d.write_all(bytes).is_ok() && d.flush().is_ok(),
            Self::Deflate(d) => d.write_all(bytes).is_ok() && d.flush().is_ok(),
            Self::Brotli(d) => d.write_all(bytes).is_ok() && d.flush().is_ok(),
            Self::Failed => false,
        };
        if !ok {
            *self = Self::Failed;
        }
    }

    fn finish(self, complete: bool) -> Option<Counts> {
        match self {
            Self::Plain(t) => t.finish(complete),
            Self::Gzip(mut d) => {
                if complete {
                    d.finish().ok()?.finish(true)
                } else {
                    let _ = d.flush();
                    std::mem::replace(d.get_mut(), UsageTap::sse(TapFormat::Anthropic))
                        .finish(false)
                }
            }
            Self::Deflate(mut d) => {
                if complete {
                    d.finish().ok()?.finish(true)
                } else {
                    let _ = d.flush();
                    std::mem::replace(d.get_mut(), UsageTap::sse(TapFormat::Anthropic))
                        .finish(false)
                }
            }
            Self::Brotli(mut d) => {
                if complete {
                    d.flush().ok()?;
                    d.into_inner().ok()?.finish(true)
                } else {
                    let _ = d.flush();
                    d.into_inner().unwrap_or_else(|t| t).finish(false)
                }
            }
            Self::Failed => None,
        }
    }
}

fn warn_unsupported_encoding(value: &str) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        eprintln!("[serve] usage is not counted for responses with content-encoding {value}");
    }
}

fn content_encoding(headers: &HeaderMap) -> Option<String> {
    let mut vals = headers
        .get_all(header::CONTENT_ENCODING)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let first = vals.next()?;
    let mut out = first.to_string();
    for v in vals {
        out.push_str(", ");
        out.push_str(v);
    }
    Some(out)
}

fn start_tap(status: StatusCode, headers: &HeaderMap, meter: Meter) -> Option<TapState> {
    if !status.is_success() {
        return None;
    }
    let ct = headers
        .get(header::CONTENT_TYPE)?
        .to_str()
        .ok()?
        .split(';')
        .next()?
        .trim();
    let tap = if ct.eq_ignore_ascii_case("text/event-stream") {
        UsageTap::sse(meter.format)
    } else if ct.eq_ignore_ascii_case("application/json") {
        UsageTap::json(meter.format)
    } else {
        return None;
    };
    let enc = content_encoding(headers);
    let decoder = Decoder::for_encoding(enc.as_deref(), tap)?;
    let expected_len = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());
    Some(TapState {
        meter,
        decoder,
        expected_len,
        bytes_seen: 0,
    })
}

struct TapState {
    meter: Meter,
    decoder: Decoder,
    /// `Content-Length` from the upstream response, if given. Hyper drops the stream once all
    /// `Content-Length` bytes have been written, without polling once more for `None`.
    expected_len: Option<u64>,
    bytes_seen: u64,
}

impl TapState {
    fn finish(self, complete: bool) {
        if let Some(c) = self.decoder.finish(complete) {
            self.meter.log.record(Record {
                ts: now(),
                agent: self.meter.agent,
                model: self.meter.model,
                served: Served::Upstream,
                input: c.input,
                cache_read: c.cache_read,
                cache_write: c.cache_write,
                output: c.output,
            });
        }
    }
}

type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

struct TappedStream {
    inner: ByteStream,
    state: Option<TapState>,
}

impl Stream for TappedStream {
    type Item = Result<Bytes, reqwest::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Ok(chunk))) => {
                if let Some(s) = self.state.as_mut() {
                    s.bytes_seen = s.bytes_seen.saturating_add(chunk.len() as u64);
                    s.decoder.feed(&chunk);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(e))) => {
                if let Some(s) = self.state.take() {
                    s.finish(false);
                }
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                if let Some(s) = self.state.take() {
                    s.finish(true);
                }
                Poll::Ready(None)
            }
        }
    }
}

impl Drop for TappedStream {
    fn drop(&mut self) {
        if let Some(s) = self.state.take() {
            let complete = s.expected_len.is_some_and(|n| s.bytes_seen >= n);
            s.finish(complete);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::{GzEncoder, ZlibEncoder};

    const SAMPLE_SSE: &str = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-opus-5-5\",\"content\":[],\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":20,\"cache_creation_input_tokens\":5,\"output_tokens\":1}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":42}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );

    const EXPECTED: Counts = Counts {
        input: 10,
        cache_read: 20,
        cache_write: 5,
        output: 42,
    };

    #[test]
    fn hop_by_hop_and_connection_named_headers_are_dropped() {
        let mut from = HeaderMap::new();
        from.append("anthropic-beta", HeaderValue::from_static("a"));
        from.append(
            header::CONNECTION,
            HeaderValue::from_static("keep-alive, x-private"),
        );
        from.append("x-private", HeaderValue::from_static("p"));
        from.append(
            header::TRANSFER_ENCODING,
            HeaderValue::from_static("chunked"),
        );
        from.append("anthropic-beta", HeaderValue::from_static("b"));
        let mut to = HeaderMap::new();
        copy_headers(&from, &mut to);
        let lines: Vec<(&str, &str)> = to
            .iter()
            .map(|(n, v)| (n.as_str(), v.to_str().unwrap()))
            .collect();
        assert_eq!(lines, [("anthropic-beta", "a"), ("anthropic-beta", "b")]);
    }

    #[test]
    fn sse_usage_is_read_from_start_and_delta() {
        let mut tap = UsageTap::sse(TapFormat::Anthropic);
        tap.feed(SAMPLE_SSE.as_bytes());
        assert_eq!(tap.finish(true), Some(EXPECTED));
    }

    #[test]
    fn usage_lines_split_anywhere_are_read() {
        let crlf = SAMPLE_SSE.replace('\n', "\r\n");
        let bytes = crlf.as_bytes();
        // Fed one byte at a time.
        let mut one = UsageTap::sse(TapFormat::Anthropic);
        for b in bytes {
            one.feed(std::slice::from_ref(b));
        }
        assert_eq!(one.finish(true), Some(EXPECTED));
        // Cut right inside the message_start JSON payload.
        let cut = crlf.find("\"cache_read_input_tokens\"").unwrap() + 5;
        let mut two = UsageTap::sse(TapFormat::Anthropic);
        two.feed(&bytes[..cut]);
        two.feed(&bytes[cut..]);
        assert_eq!(two.finish(true), Some(EXPECTED));
    }

    #[test]
    fn json_usage_is_read_from_the_whole_body() {
        let body = br#"{"id":"msg_1","type":"message","usage":{"input_tokens":10,"cache_read_input_tokens":20,"cache_creation_input_tokens":5,"output_tokens":42}}"#;
        let mut complete = UsageTap::json(TapFormat::Anthropic);
        complete.feed(body);
        assert_eq!(complete.finish(true), Some(EXPECTED));

        let mut incomplete = UsageTap::json(TapFormat::Anthropic);
        incomplete.feed(body);
        assert_eq!(incomplete.finish(false), None);
    }

    #[test]
    fn compressed_responses_are_read_from_a_side_copy() {
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(SAMPLE_SSE.as_bytes()).unwrap();
        let gz_bytes = gz.finish().unwrap();

        let mut zl = ZlibEncoder::new(Vec::new(), Compression::default());
        zl.write_all(SAMPLE_SSE.as_bytes()).unwrap();
        let zl_bytes = zl.finish().unwrap();

        let mut br_bytes = Vec::new();
        {
            let mut br = brotli::CompressorWriter::new(&mut br_bytes, 4096, 4, 22);
            br.write_all(SAMPLE_SSE.as_bytes()).unwrap();
        }

        for (enc, data) in [("gzip", gz_bytes), ("deflate", zl_bytes), ("br", br_bytes)] {
            let mut dec =
                Decoder::for_encoding(Some(enc), UsageTap::sse(TapFormat::Anthropic)).unwrap();
            for chunk in data.chunks(7) {
                dec.feed(chunk);
            }
            assert_eq!(dec.finish(true), Some(EXPECTED), "encoding={enc}");
        }
    }

    #[test]
    fn unreadable_responses_record_nothing() {
        // SSE stream with no message_start.
        let mut no_start = UsageTap::sse(TapFormat::Anthropic);
        no_start.feed(b"event: ping\ndata: {\"type\":\"ping\"}\n\n");
        assert_eq!(no_start.finish(true), None);

        // Non-JSON garbage.
        let mut garbage = UsageTap::json(TapFormat::Anthropic);
        garbage.feed(b"not json at all");
        assert_eq!(garbage.finish(true), None);

        // Gzip stream cut and corrupted halfway.
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(SAMPLE_SSE.as_bytes()).unwrap();
        let mut bad = gz.finish().unwrap();
        bad.truncate(bad.len() / 2);
        for b in bad.iter_mut().skip(12) {
            *b ^= 0xFF;
        }
        let mut dec =
            Decoder::for_encoding(Some("gzip"), UsageTap::sse(TapFormat::Anthropic)).unwrap();
        dec.feed(&bad);
        assert_eq!(dec.finish(true), None);
    }

    #[test]
    fn responses_tap_subtracts_cached_tokens_from_input() {
        let sse = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\"}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"sequence_number\":1,\"response\":{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":1000,\"input_tokens_details\":{\"cached_tokens\":600},\"output_tokens\":80,\"total_tokens\":1080}}}\n\n",
        );
        let mut tap = UsageTap::sse(TapFormat::Responses);
        tap.feed(sse.as_bytes());
        assert_eq!(
            tap.finish(true),
            Some(Counts {
                input: 400,
                cache_read: 600,
                cache_write: 0,
                output: 80,
            })
        );

        let incomplete_sse = concat!(
            "event: response.incomplete\n",
            "data: {\"type\":\"response.incomplete\",\"sequence_number\":2,\"response\":{\"id\":\"resp_2\",\"usage\":{\"input_tokens\":500,\"input_tokens_details\":{\"cached_tokens\":100},\"output_tokens\":20}}}\n\n",
        );
        let mut tap = UsageTap::sse(TapFormat::Responses);
        tap.feed(incomplete_sse.as_bytes());
        assert_eq!(
            tap.finish(true),
            Some(Counts {
                input: 400,
                cache_read: 100,
                cache_write: 0,
                output: 20,
            })
        );

        // Without completed/incomplete, SSE records nothing.
        let mut dropped = UsageTap::sse(TapFormat::Responses);
        dropped.feed(b"event: response.created\ndata: {\"type\":\"response.created\"}\n\n");
        assert_eq!(dropped.finish(false), None);

        // JSON response body.
        let body = br#"{"id":"resp_3","object":"response","usage":{"input_tokens":300,"input_tokens_details":{"cached_tokens":120},"output_tokens":45}}"#;
        let mut jtap = UsageTap::json(TapFormat::Responses);
        jtap.feed(body);
        assert_eq!(
            jtap.finish(true),
            Some(Counts {
                input: 180,
                cache_read: 120,
                cache_write: 0,
                output: 45,
            })
        );
    }
}
