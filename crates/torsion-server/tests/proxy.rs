//! Forwarding Claude Code's own traffic to Anthropic. The fake upstream is a plain TCP server on a
//! thread, so the test sees the request's header lines and body exactly as they arrived, and
//! decides when each byte of the answer is written.

mod common;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::*;
use serde_json::{Value, json};
use tokio::sync::mpsc::unbounded_channel;
use tokio::time::timeout;
use torsion_server::{Event, Hook, ServerConfig};

/// A request as the upstream received it.
#[derive(Debug, Clone)]
struct Seen {
    method: String,
    target: String,
    /// Header lines, names lowercased, in order.
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Seen {
    fn all(&self, name: &str) -> Vec<&str> {
        self.headers
            .iter()
            .filter(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
            .collect()
    }
}

fn read_request(sock: &mut TcpStream) -> Option<Seen> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 65536];
    let end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        let n = sock.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8(buf[..end].to_vec()).unwrap();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap().split(' ');
    let (method, target) = (first.next().unwrap(), first.next().unwrap());
    let headers: Vec<(String, String)> = lines
        .map(|l| {
            let (n, v) = l.split_once(':').unwrap();
            (n.trim().to_lowercase(), v.trim().to_string())
        })
        .collect();
    let len: usize = headers
        .iter()
        .find(|(n, _)| n == "content-length")
        .map_or(0, |(_, v)| v.parse().unwrap());
    let mut body = buf[end + 4..].to_vec();
    while body.len() < len {
        let n = sock.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    Some(Seen {
        method: method.into(),
        target: target.into(),
        headers,
        body,
    })
}

type Script = Arc<dyn Fn(&Seen, &mut TcpStream) + Send + Sync>;

/// Starts the fake upstream: every request is reported on the receiver, then answered by
/// `script`, then the connection is closed. Returns its base URL.
fn upstream(script: Script) -> (String, Receiver<Seen>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for sock in listener.incoming() {
            let Ok(mut sock) = sock else { return };
            let (tx, script) = (tx.clone(), script.clone());
            std::thread::spawn(move || {
                if let Some(seen) = read_request(&mut sock) {
                    let _ = tx.send(seen.clone());
                    script(&seen, &mut sock);
                }
            });
        }
    });
    (base, rx)
}

/// A script that answers every request with `status`, these headers and `body`.
fn answer(
    status: &'static str,
    headers: &'static [(&'static str, &'static str)],
    body: &'static str,
) -> Script {
    Arc::new(move |seen: &Seen, sock: &mut TcpStream| {
        let mut out = format!("HTTP/1.1 {status}\r\n");
        for (n, v) in headers {
            out.push_str(&format!("{n}: {v}\r\n"));
        }
        out.push_str(&format!(
            "content-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        ));
        if seen.method != "HEAD" {
            out.push_str(body);
        }
        let _ = sock.write_all(out.as_bytes());
    })
}

fn chunk(sock: &mut TcpStream, data: &str) -> std::io::Result<()> {
    sock.write_all(format!("{:x}\r\n{data}\r\n", data.len()).as_bytes())?;
    sock.flush()
}

const SSE_HEAD: &str = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n";

fn with_upstream(base: &str) -> ServerConfig {
    let mut cfg = config(8192);
    cfg.upstream = Some(base.to_string());
    cfg
}

fn claude(extra: Value) -> String {
    let mut v = json!({"model": "claude-opus-5-5", "max_tokens": 16,
                       "messages": [{"role": "user", "content": "hi"}]});
    if let (Some(o), Some(e)) = (v.as_object_mut(), extra.as_object()) {
        for (k, x) in e {
            o.insert(k.clone(), x.clone());
        }
    }
    v.to_string()
}

/// Whether the upstream saw another request within a moment.
fn saw_more(rx: &Receiver<Seen>) -> bool {
    rx.recv_timeout(Duration::from_millis(300)).is_ok()
}

#[tokio::test]
async fn forwarded_request_is_byte_identical() {
    let (base, seen) = upstream(answer(
        "200 OK",
        &[
            ("content-type", "application/json"),
            ("request-id", "req_1"),
            ("anthropic-ratelimit-requests-remaining", "5"),
        ],
        r#"{"ok":true}"#,
    ));
    let addr = start(with_upstream(&base), None).await;
    let body = claude(json!({"pad": "a".repeat(3 << 20)}));
    let r = request_headers(
        addr,
        "POST",
        "/v1/messages?beta=true",
        &body,
        &[
            ("Authorization", "Bearer t"),
            ("anthropic-beta", "a-1,b-2"),
            ("anthropic-version", "2023-06-01"),
            ("anthropic-beta", "c-3"),
            ("x-api-key", "k"),
        ],
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("request-id"), Some("req_1"));
    assert_eq!(
        r.header("anthropic-ratelimit-requests-remaining"),
        Some("5")
    );
    assert_eq!(r.body().await, br#"{"ok":true}"#);
    let s = seen.recv_timeout(deadline()).unwrap();
    assert_eq!(s.method, "POST");
    assert_eq!(s.target, "/v1/messages?beta=true");
    assert_eq!(s.all("authorization"), ["Bearer t"]);
    assert_eq!(s.all("anthropic-beta"), ["a-1,b-2", "c-3"]);
    assert_eq!(s.all("anthropic-version"), ["2023-06-01"]);
    assert_eq!(s.all("x-api-key"), ["k"]);
    assert_eq!(s.all("content-type"), ["application/json"]);
    // The upstream's own name, not this server's.
    assert_eq!(s.all("host"), [base.strip_prefix("http://").unwrap()]);
    assert!(s.body == body.as_bytes(), "the body changed on the way");
}

#[tokio::test]
async fn an_upstream_path_prefix_is_kept() {
    let (base, seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        "{}",
    ));
    let addr = start(with_upstream(&format!("{base}/gw/anthropic")), None).await;
    let r = request(
        addr,
        "POST",
        "/v1/messages?beta=true",
        Some(&claude(json!({}))),
    )
    .await;
    assert_eq!(r.status, 200);
    let s = seen.recv_timeout(deadline()).unwrap();
    assert_eq!(s.target, "/gw/anthropic/v1/messages?beta=true");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_stream_arrives_chunk_by_chunk() {
    let (release_tx, release_rx) = channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let (base, _seen) = upstream(Arc::new(move |_: &Seen, sock: &mut TcpStream| {
        sock.write_all(SSE_HEAD.as_bytes()).unwrap();
        chunk(sock, "event: ping\n\n").unwrap();
        release_rx.lock().unwrap().recv().unwrap();
        chunk(sock, "event: message_stop\n\n").unwrap();
        sock.write_all(b"0\r\n\r\n").unwrap();
    }));
    let addr = start(with_upstream(&base), None).await;
    let mut r = request(
        addr,
        "POST",
        "/v1/messages",
        Some(&claude(json!({"stream": true}))),
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-type"), Some("text/event-stream"));
    let first = timeout(deadline(), r.next_chunk()).await.unwrap().unwrap();
    assert_eq!(first, b"event: ping\n\n");
    release_tx.send(()).unwrap();
    let mut rest = Vec::new();
    while let Some(c) = r.next_chunk().await {
        rest.extend_from_slice(&c);
    }
    assert_eq!(rest, b"event: message_stop\n\n");
}

#[tokio::test]
async fn upstream_errors_pass_unchanged() {
    const BODY: &str =
        r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#;
    let (base, _seen) = upstream(answer(
        "429 Too Many Requests",
        &[
            ("content-type", "application/json"),
            ("retry-after", "7"),
            ("x-should-retry", "true"),
        ],
        BODY,
    ));
    let addr = start(with_upstream(&base), None).await;
    let r = request(addr, "POST", "/v1/messages", Some(&claude(json!({})))).await;
    assert_eq!(r.status, 429);
    assert_eq!(r.header("retry-after"), Some("7"));
    assert_eq!(r.header("x-should-retry"), Some("true"));
    assert_eq!(r.body().await, BODY.as_bytes());
}

#[tokio::test]
async fn unreachable_upstream_is_a_502_to_retry() {
    let addr = start(with_upstream("http://127.0.0.1:1"), None).await;
    let r = request(
        addr,
        "POST",
        "/v1/messages?beta=true",
        Some(&claude(json!({}))),
    )
    .await;
    assert_eq!(r.status, 502);
    assert_eq!(r.header("x-should-retry"), Some("true"));
    let j: Value = serde_json::from_slice(&r.body().await).unwrap();
    assert_eq!(j["type"], "error");
    assert_eq!(j["error"]["type"], "api_error");
    let m = j["error"]["message"].as_str().unwrap();
    assert!(m.contains("127.0.0.1:1"), "{m}");
    assert!(!m.contains("/v1/messages"), "{m}");
}

#[tokio::test(flavor = "multi_thread")]
async fn forwarding_does_not_wait_for_the_engine() {
    let (base, _seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        "{}",
    ));
    let (ev_tx, mut ev_rx) = unbounded_channel::<()>();
    let (go_tx, go_rx) = channel::<()>();
    let go_rx = Mutex::new(go_rx);
    let held = AtomicBool::new(false);
    let hook: Hook = Arc::new(move |e| {
        if let Event::Started = e
            && !held.swap(true, Ordering::SeqCst)
        {
            let _ = ev_tx.send(());
            go_rx.lock().unwrap().recv().unwrap();
        }
    });
    let addr = start(with_upstream(&base), Some(hook)).await;
    let local = json!({"model": "toy-a", "max_tokens": 4,
                       "messages": [{"role": "user", "content": "hi"}]});
    let a = tokio::spawn(async move { post_json(addr, "/v1/messages", &local).await });
    timeout(deadline(), ev_rx.recv()).await.unwrap().unwrap();
    let r = timeout(
        Duration::from_secs(5),
        request(addr, "POST", "/v1/messages", Some(&claude(json!({})))),
    )
    .await
    .expect("the forwarded request waited for the engine");
    assert_eq!(r.status, 200);
    go_tx.send(()).unwrap();
    assert_eq!(a.await.unwrap().0, 200);
}

#[tokio::test]
async fn a_non_loopback_bind_refuses_to_forward() {
    let (base, seen) = upstream(answer("200 OK", &[], "{}"));
    let mut cfg = with_upstream(&base);
    cfg.host = "0.0.0.0".into();
    let port = start(cfg, None).await.port();
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let (status, j) = post_json(
        addr,
        "/v1/messages",
        &serde_json::from_str(&claude(json!({}))).unwrap(),
    )
    .await;
    assert_eq!(status, 403, "{j}");
    assert_eq!(j["error"]["type"], "permission_error");
    assert!(
        j["error"]["message"].as_str().unwrap().contains("loopback"),
        "{j}"
    );
    let r = request(addr, "HEAD", "/api/hello", None).await;
    assert_eq!(r.status, 404);
    assert!(!saw_more(&seen), "a request reached the upstream");
}

#[tokio::test]
async fn a_claude_model_without_an_upstream_says_to_restart() {
    let addr = start(config(8192), None).await;
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let (status, j) = post_json(
            addr,
            path,
            &serde_json::from_str(&claude(json!({}))).unwrap(),
        )
        .await;
        assert_eq!(status, 404, "{j}");
        assert_eq!(j["type"], "error");
        assert_eq!(j["error"]["type"], "not_found_error");
        let m = j["error"]["message"].as_str().unwrap();
        assert!(m.contains("claude-opus-5-5"), "{m}");
        assert!(m.contains("torsion connect claude-code"), "{m}");
        assert!(m.contains("restart `torsion serve`"), "{m}");
    }
}

#[tokio::test]
async fn other_paths_are_forwarded_and_chat_stays_local() {
    let (base, seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        "{}",
    ));
    let addr = start(with_upstream(&base), None).await;
    let r = request_with(
        addr,
        "HEAD",
        "/api/hello",
        None,
        Some(&addr.to_string()),
        None,
    )
    .await;
    assert_eq!(r.status, 200);
    let s = seen.recv_timeout(deadline()).unwrap();
    assert_eq!(
        (s.method.as_str(), s.target.as_str()),
        ("HEAD", "/api/hello")
    );
    let chat = json!({"model": "claude-x", "messages": [{"role": "user", "content": "hi"}]});
    let (status, j) = post_json(addr, "/v1/chat/completions", &chat).await;
    assert_eq!(status, 404, "{j}");
    assert!(
        j["error"]["message"].as_str().unwrap().contains("claude-x"),
        "{j}"
    );
    assert!(!saw_more(&seen), "chat completions reached the upstream");
}

#[tokio::test]
async fn models_merge_local_first() {
    let (base, seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        r#"{"data":[{"type":"model","id":"claude-opus-5-5","display_name":"Claude Opus 5.5","created_at":"2026-01-01T00:00:00Z"}],"has_more":false,"first_id":"claude-opus-5-5","last_id":"claude-opus-5-5"}"#,
    ));
    let addr = start(with_upstream(&base), None).await;
    let r = request_headers(
        addr,
        "GET",
        "/v1/models?limit=1000",
        "",
        &[("anthropic-version", "2023-06-01"), ("x-api-key", "k")],
    )
    .await;
    assert_eq!(r.status, 200);
    let j: Value = serde_json::from_slice(&r.body().await).unwrap();
    let ids: Vec<&str> = j["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        ["toy-a", "toy-b", "toy-think", "toy-cut", "claude-opus-5-5"]
    );
    assert_eq!(
        j["data"][0],
        json!({"type": "model", "id": "toy-a", "display_name": "toy-a", "created_at": "1970-01-01T00:00:00Z"})
    );
    assert_eq!(j["data"][4]["display_name"], "Claude Opus 5.5");
    assert_eq!(j["has_more"], false);
    let s = seen.recv_timeout(deadline()).unwrap();
    assert_eq!(s.target, "/v1/models?limit=1000");
    assert_eq!(s.all("x-api-key"), ["k"]);
    // Without `anthropic-version`, today's OpenAI list, and nothing is fetched.
    let (status, j) = {
        let r = request(addr, "GET", "/v1/models", None).await;
        (r.status, r.json().await)
    };
    assert_eq!(status, 200);
    assert_eq!(j["object"], "list");
    assert_eq!(j["data"].as_array().unwrap().len(), 4);
    assert!(!saw_more(&seen));
}

#[tokio::test(flavor = "multi_thread")]
async fn client_disconnect_drops_the_upstream() {
    let (dropped_tx, dropped_rx): (Sender<usize>, Receiver<usize>) = channel();
    let dropped_tx = Mutex::new(dropped_tx);
    let (base, _seen) = upstream(Arc::new(move |_: &Seen, sock: &mut TcpStream| {
        sock.write_all(SSE_HEAD.as_bytes()).unwrap();
        // Writes until a write fails, which it does once the reader closed its end; gives up
        // after about 40 s.
        for i in 0..2000 {
            if chunk(sock, "event: ping\ndata: {\"type\":\"ping\"}\n\n").is_err() {
                let _ = dropped_tx.lock().unwrap().send(i);
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }));
    let addr = start(with_upstream(&base), None).await;
    let mut r = request(
        addr,
        "POST",
        "/v1/messages",
        Some(&claude(json!({"stream": true}))),
    )
    .await;
    assert_eq!(r.status, 200);
    timeout(deadline(), r.next_chunk()).await.unwrap().unwrap();
    drop(r);
    let gone = tokio::task::spawn_blocking(move || dropped_rx.recv_timeout(deadline()))
        .await
        .unwrap();
    assert!(gone.is_ok(), "the upstream connection outlived the client");
}

#[tokio::test]
async fn a_large_local_request_is_413() {
    let (base, seen) = upstream(answer("200 OK", &[], "{}"));
    let addr = start(with_upstream(&base), None).await;
    let body = json!({"model": "toy-a", "max_tokens": 4, "pad": "a".repeat(3 << 20),
                      "messages": [{"role": "user", "content": "hi"}]});
    let (status, j) = post_json(addr, "/v1/messages", &body).await;
    assert_eq!(status, 413, "{j}");
    assert_eq!(j["error"]["type"], "request_too_large");
    assert!(!saw_more(&seen));
}

#[tokio::test]
async fn models_merge_does_not_repeat_local_on_paginated_page() {
    let (base, seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        r#"{"data":[{"type":"model","id":"claude-sonnet-5-5","display_name":"Claude Sonnet 5.5","created_at":"2026-01-01T00:00:00Z"}],"has_more":false,"first_id":"claude-sonnet-5-5","last_id":"claude-sonnet-5-5"}"#,
    ));
    let addr = start(with_upstream(&base), None).await;
    let r = request_headers(
        addr,
        "GET",
        "/v1/models?limit=1000&after_id=claude-opus-5-5",
        "",
        &[("anthropic-version", "2023-06-01")],
    )
    .await;
    assert_eq!(r.status, 200);
    let j: Value = serde_json::from_slice(&r.body().await).unwrap();
    let ids: Vec<&str> = j["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["claude-sonnet-5-5"]);
    let s = seen.recv_timeout(deadline()).unwrap();
    assert_eq!(s.target, "/v1/models?limit=1000&after_id=claude-opus-5-5");
}

#[tokio::test(flavor = "multi_thread")]
async fn models_merge_times_out_and_returns_local_models() {
    let (release_tx, release_rx) = channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let (base, _seen) = upstream(Arc::new(move |_: &Seen, _sock: &mut TcpStream| {
        let _ = release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5));
    }));
    let mut cfg = with_upstream(&base);
    cfg.models_timeout = Duration::from_millis(150);
    let addr = start(cfg, None).await;
    let r = timeout(
        Duration::from_secs(2),
        request_headers(
            addr,
            "GET",
            "/v1/models",
            "",
            &[("anthropic-version", "2023-06-01")],
        ),
    )
    .await
    .expect("GET /v1/models did not time out");
    let _ = release_tx.send(());
    assert_eq!(r.status, 200);
    let j: Value = serde_json::from_slice(&r.body().await).unwrap();
    let ids: Vec<&str> = j["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["toy-a", "toy-b", "toy-think", "toy-cut"]);
}

// ----------------------------------------------------------------------------- frontier usage

async fn wait_usage(path: &std::path::Path, want: usize) -> Vec<torsion_server::Record> {
    let end = std::time::Instant::now() + deadline();
    loop {
        if let Ok(text) = std::fs::read_to_string(path) {
            let recs: Vec<torsion_server::Record> = text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
            if recs.len() >= want {
                return recs;
            }
        }
        assert!(
            std::time::Instant::now() < end,
            "timed out waiting for {want} usage records"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn with_upstream_and_usage(base: &str, log: std::path::PathBuf) -> ServerConfig {
    let mut cfg = with_upstream(base);
    cfg.usage_log = Some(log);
    cfg
}

const METER_SSE_START: &str = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-opus-5-5\",\"content\":[],\"usage\":{\"input_tokens\":100,\"cache_read_input_tokens\":500,\"cache_creation_input_tokens\":25,\"output_tokens\":1}}}\n\n";
const METER_SSE_DELTA: &str = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":77}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

#[tokio::test(flavor = "multi_thread")]
async fn forwarded_stream_usage_is_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let (base, _seen) = upstream(Arc::new(|_: &Seen, sock: &mut TcpStream| {
        sock.write_all(SSE_HEAD.as_bytes()).unwrap();
        chunk(sock, METER_SSE_START).unwrap();
        chunk(sock, METER_SSE_DELTA).unwrap();
        sock.write_all(b"0\r\n\r\n").unwrap();
    }));
    let addr = start(with_upstream_and_usage(&base, log.clone()), None).await;
    let r = request(
        addr,
        "POST",
        "/v1/messages",
        Some(&claude(json!({"stream": true}))),
    )
    .await;
    assert_eq!(r.status, 200);
    let body = r.body().await;
    let expected_body = format!("{METER_SSE_START}{METER_SSE_DELTA}");
    assert_eq!(body, expected_body.as_bytes());

    let recs = wait_usage(&log, 1).await;
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].agent, torsion_server::Agent::ClaudeCode);
    assert_eq!(recs[0].model, "claude-opus-5-5");
    assert_eq!(recs[0].served, torsion_server::Served::Upstream);
    assert_eq!(
        (
            recs[0].input,
            recs[0].cache_read,
            recs[0].cache_write,
            recs[0].output
        ),
        (100, 500, 25, 77)
    );
}

#[tokio::test]
async fn forwarded_json_usage_is_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    const BODY: &str = r#"{"id":"msg_2","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":12,"cache_read_input_tokens":34,"cache_creation_input_tokens":56,"output_tokens":78}}"#;
    let (base, _seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        BODY,
    ));
    let addr = start(with_upstream_and_usage(&base, log.clone()), None).await;
    let r = request(addr, "POST", "/v1/messages", Some(&claude(json!({})))).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body().await, BODY.as_bytes());

    let recs = wait_usage(&log, 1).await;
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].agent, torsion_server::Agent::ClaudeCode);
    assert_eq!(recs[0].model, "claude-opus-5-5");
    assert_eq!(recs[0].served, torsion_server::Served::Upstream);
    assert_eq!(
        (
            recs[0].input,
            recs[0].cache_read,
            recs[0].cache_write,
            recs[0].output
        ),
        (12, 34, 56, 78)
    );
}

#[tokio::test]
async fn a_gzip_stream_is_metered_and_passed_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let plain = format!("{METER_SSE_START}{METER_SSE_DELTA}");
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gz.write_all(plain.as_bytes()).unwrap();
    let compressed = Arc::new(gz.finish().unwrap());
    let payload = compressed.clone();
    let (base, _seen) = upstream(Arc::new(move |_: &Seen, sock: &mut TcpStream| {
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-encoding: gzip\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            payload.len()
        );
        sock.write_all(head.as_bytes()).unwrap();
        sock.write_all(&payload).unwrap();
    }));
    let addr = start(with_upstream_and_usage(&base, log.clone()), None).await;
    let r = request(
        addr,
        "POST",
        "/v1/messages",
        Some(&claude(json!({"stream": true}))),
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-encoding"), Some("gzip"));
    assert_eq!(r.body().await, *compressed);

    let recs = wait_usage(&log, 1).await;
    assert_eq!(recs.len(), 1);
    assert_eq!(
        (
            recs[0].input,
            recs[0].cache_read,
            recs[0].cache_write,
            recs[0].output
        ),
        (100, 500, 25, 77)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dropped_stream_records_what_it_saw() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let (base, _seen) = upstream(Arc::new(|_: &Seen, sock: &mut TcpStream| {
        sock.write_all(SSE_HEAD.as_bytes()).unwrap();
        if chunk(sock, METER_SSE_START).is_err() {
            return;
        }
        for _ in 0..2000 {
            if chunk(sock, "event: ping\ndata: {\"type\":\"ping\"}\n\n").is_err() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }));
    let addr = start(with_upstream_and_usage(&base, log.clone()), None).await;
    let mut r = request(
        addr,
        "POST",
        "/v1/messages",
        Some(&claude(json!({"stream": true}))),
    )
    .await;
    assert_eq!(r.status, 200);
    let first = timeout(deadline(), r.next_chunk()).await.unwrap().unwrap();
    assert_eq!(first, METER_SSE_START.as_bytes());
    drop(r);

    let recs = wait_usage(&log, 1).await;
    assert_eq!(recs.len(), 1);
    assert_eq!(
        (
            recs[0].input,
            recs[0].cache_read,
            recs[0].cache_write,
            recs[0].output
        ),
        (100, 500, 25, 1)
    );
}

#[tokio::test]
async fn an_upstream_error_records_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let (base, _seen) = upstream(Arc::new(|seen: &Seen, sock: &mut TcpStream| {
        let (status, headers, body) = if seen.method == "HEAD" {
            ("200 OK", vec![], "")
        } else if seen.target.contains("count_tokens") {
            (
                "200 OK",
                vec![("content-type", "application/json")],
                r#"{"input_tokens":999,"usage":{"input_tokens":999,"output_tokens":1}}"#,
            )
        } else if seen.all("x-case") == ["429"] {
            (
                "429 Too Many Requests",
                vec![("content-type", "application/json")],
                r#"{"type":"error","usage":{"input_tokens":5,"output_tokens":5}}"#,
            )
        } else if seen.all("x-case") == ["zstd"] {
            (
                "200 OK",
                vec![
                    ("content-type", "application/json"),
                    ("content-encoding", "zstd"),
                ],
                r#"{"usage":{"input_tokens":5,"output_tokens":5}}"#,
            )
        } else {
            (
                "200 OK",
                vec![("content-type", "application/json")],
                r#"{"usage":{"input_tokens":1,"output_tokens":2}}"#,
            )
        };
        let mut out = format!("HTTP/1.1 {status}\r\n");
        for (n, v) in headers {
            out.push_str(&format!("{n}: {v}\r\n"));
        }
        out.push_str(&format!(
            "content-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        ));
        if seen.method != "HEAD" {
            out.push_str(body);
        }
        let _ = sock.write_all(out.as_bytes());
    }));
    let addr = start(with_upstream_and_usage(&base, log.clone()), None).await;

    // 1. 429 JSON with usage-looking body
    let r = request_headers(
        addr,
        "POST",
        "/v1/messages",
        &claude(json!({})),
        &[("x-case", "429")],
    )
    .await;
    assert_eq!(r.status, 429);
    let _ = r.body().await;

    // 2. 200 with unsupported content-encoding: zstd
    let r = request_headers(
        addr,
        "POST",
        "/v1/messages",
        &claude(json!({})),
        &[("x-case", "zstd")],
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-encoding"), Some("zstd"));
    assert_eq!(
        r.body().await,
        br#"{"usage":{"input_tokens":5,"output_tokens":5}}"#
    );

    // 3. HEAD /api/hello
    let r = request_with(
        addr,
        "HEAD",
        "/api/hello",
        None,
        Some(&addr.to_string()),
        None,
    )
    .await;
    assert_eq!(r.status, 200);

    // 4. Forwarded count_tokens
    let r = request(
        addr,
        "POST",
        "/v1/messages/count_tokens",
        Some(&claude(json!({}))),
    )
    .await;
    assert_eq!(r.status, 200);
    let _ = r.body().await;

    // 5. One valid /v1/messages at the end: must be the only record written.
    let r = request(addr, "POST", "/v1/messages", Some(&claude(json!({})))).await;
    assert_eq!(r.status, 200);
    let _ = r.body().await;

    let recs = wait_usage(&log, 1).await;
    assert_eq!(recs.len(), 1, "{recs:?}");
    assert_eq!((recs[0].input, recs[0].output), (1, 2));
}
