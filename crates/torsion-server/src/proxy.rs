//! Forwarding to Anthropic: requests for models this server does not run, and paths it does not
//! serve, go to the upstream unchanged, and its answer comes back unchanged and unbuffered.
//!
//! Nothing here looks at, logs or keeps what passes through: no headers, prompts or completions.

use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};

use crate::anthropic::AnthropicError;
use crate::model::ServeError;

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

/// The upstream API and the client that reaches it.
pub(crate) struct Upstream {
    base: String,
    /// `host[:port]` of `base`, for error messages.
    host: String,
    client: reqwest::Client,
}

impl Upstream {
    pub(crate) fn new(base: &str) -> Result<Self, ServeError> {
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
        Ok(Self { base, host, client })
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
    ) -> Response {
        let resp = match self.send(method, path_and_query, headers, body).await {
            Ok(r) => r,
            Err(e) => return self.unreachable(&e),
        };
        let mut out = Response::builder().status(resp.status());
        if let Some(h) = out.headers_mut() {
            copy_headers(resp.headers(), h);
        }
        // The body is passed on as it arrives. If the client leaves, the response is dropped, and
        // with it the stream and the upstream connection.
        out.body(Body::from_stream(resp.bytes_stream()))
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
        let mut r = AnthropicError {
            status: StatusCode::BAD_GATEWAY,
            kind: "api_error",
            message: format!("cannot reach the Anthropic API at {}: {what}", self.host),
        }
        .into_response();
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
