//! Forwarding Codex CLI traffic under `/codex/*` and metering Responses API usage.

mod common;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::*;
use serde_json::{Value, json};
use tokio::time::timeout;
use torsion_server::{Agent, Record, Served, ServerConfig};

#[derive(Debug, Clone)]
struct Seen {
    method: String,
    target: String,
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

fn with_codex(base: &str) -> ServerConfig {
    let mut cfg = config(8192);
    cfg.codex_upstream = Some(base.to_string());
    cfg
}

fn gpt_req(extra: Value) -> String {
    let mut v = json!({
        "model": "gpt-5.2-codex",
        "input": "hello",
    });
    if let (Some(o), Some(e)) = (v.as_object_mut(), extra.as_object()) {
        for (k, x) in e {
            o.insert(k.clone(), x.clone());
        }
    }
    v.to_string()
}

async fn wait_usage(path: &std::path::Path, want: usize) -> Vec<Record> {
    let end = std::time::Instant::now() + deadline();
    loop {
        if let Ok(text) = std::fs::read_to_string(path) {
            let recs: Vec<Record> = text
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

#[tokio::test]
async fn codex_local_model_is_served_locally_and_recorded_under_codex() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let (base, seen) = upstream(answer(
        "500 Internal Server Error",
        &[("content-type", "application/json")],
        "{}",
    ));
    let mut cfg = with_codex(&base);
    cfg.usage_log = Some(log.clone());
    let addr = start(cfg, None).await;

    let body = json!({
        "model": "toy-a",
        "input": "hello world",
        "max_output_tokens": 8,
    });
    let (status, j) = post_json(addr, "/codex/responses", &body).await;
    assert_eq!(status, 200, "{j}");
    assert_eq!(j["object"], "response");
    assert_eq!(j["model"], "toy-a");
    assert!(
        seen.recv_timeout(Duration::from_millis(200)).is_err(),
        "local model should not hit upstream"
    );

    let recs = wait_usage(&log, 1).await;
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].agent, Agent::Codex);
    assert_eq!(recs[0].model, "toy-a");
    assert_eq!(recs[0].served, Served::Local);
    assert_eq!(
        recs[0].input + recs[0].cache_read,
        j["usage"]["input_tokens"].as_u64().unwrap()
    );
    assert_eq!(
        recs[0].output,
        j["usage"]["output_tokens"].as_u64().unwrap()
    );
}

#[tokio::test]
async fn codex_frontier_request_forwards_headers_and_body_byte_identically() {
    let (base, seen) = upstream(answer(
        "200 OK",
        &[
            ("content-type", "application/json"),
            ("x-request-id", "req_codex_1"),
        ],
        r#"{"id":"resp_up","object":"response","status":"completed"}"#,
    ));
    let addr = start(with_codex(&format!("{base}/backend-api/codex")), None).await;
    // Exceeds the 2 MiB local limit to verify forwarded bodies have no size cap.
    let body = gpt_req(json!({"pad": "a".repeat(3 << 20)}));
    let r = request_headers(
        addr,
        "POST",
        "/codex/responses?beta=1",
        &body,
        &[
            ("Authorization", "Bearer chatgpt-token"),
            ("ChatGPT-Account-ID", "acct_12345"),
            ("OpenAI-Beta", "responses=experimental"),
        ],
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("x-request-id"), Some("req_codex_1"));
    assert_eq!(
        r.body().await,
        br#"{"id":"resp_up","object":"response","status":"completed"}"#
    );

    let s = seen.recv_timeout(deadline()).unwrap();
    assert_eq!(s.method, "POST");
    assert_eq!(s.target, "/backend-api/codex/responses?beta=1");
    assert_eq!(s.all("authorization"), ["Bearer chatgpt-token"]);
    assert_eq!(s.all("chatgpt-account-id"), ["acct_12345"]);
    assert_eq!(s.all("openai-beta"), ["responses=experimental"]);
    assert_eq!(s.all("host"), [base.strip_prefix("http://").unwrap()]);
    assert!(s.body == body.as_bytes(), "forwarded body changed");

    // Auxiliary path under /codex/* also forwards with prefix stripped.
    let r2 = request_headers(
        addr,
        "POST",
        "/codex/responses/compact?v=2",
        r#"{"input":"x"}"#,
        &[("Authorization", "Bearer chatgpt-token")],
    )
    .await;
    assert_eq!(r2.status, 200);
    let s2 = seen.recv_timeout(deadline()).unwrap();
    assert_eq!(s2.target, "/backend-api/codex/responses/compact?v=2");
}

const CODEX_SSE_CREATED: &str = "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n";
const CODEX_SSE_COMPLETED: &str = "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":1,\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":1000,\"input_tokens_details\":{\"cached_tokens\":650},\"output_tokens\":90,\"total_tokens\":1090}}}\n\n";

#[tokio::test(flavor = "multi_thread")]
async fn codex_frontier_sse_and_json_usage_are_recorded_including_cached_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let (base, _seen) = upstream(Arc::new(|seen: &Seen, sock: &mut TcpStream| {
        let req: Value = serde_json::from_slice(&seen.body).unwrap();
        if req["stream"] == true {
            sock.write_all(SSE_HEAD.as_bytes()).unwrap();
            chunk(sock, CODEX_SSE_CREATED).unwrap();
            chunk(sock, CODEX_SSE_COMPLETED).unwrap();
            sock.write_all(b"0\r\n\r\n").unwrap();
        } else {
            let body = r#"{"id":"resp_2","object":"response","status":"completed","usage":{"input_tokens":500,"input_tokens_details":{"cached_tokens":200},"output_tokens":40,"total_tokens":540}}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).unwrap();
        }
    }));
    let mut cfg = with_codex(&base);
    cfg.usage_log = Some(log.clone());
    let addr = start(cfg, None).await;

    // 1. Streaming SSE response.
    let r = request(
        addr,
        "POST",
        "/codex/responses",
        Some(&gpt_req(json!({"stream": true}))),
    )
    .await;
    assert_eq!(r.status, 200);
    let body = r.body().await;
    assert_eq!(
        body,
        format!("{CODEX_SSE_CREATED}{CODEX_SSE_COMPLETED}").as_bytes()
    );

    // 2. Non-streaming JSON response.
    let r2 = request(
        addr,
        "POST",
        "/codex/responses",
        Some(&gpt_req(json!({"stream": false}))),
    )
    .await;
    assert_eq!(r2.status, 200);
    let _ = r2.body().await;

    let recs = wait_usage(&log, 2).await;
    assert_eq!(recs[0].agent, Agent::Codex);
    assert_eq!(recs[0].model, "gpt-5.2-codex");
    assert_eq!(recs[0].served, Served::Upstream);
    // input_tokens (1000) includes cached_tokens (650), so non-overlapping input = 350.
    assert_eq!(
        (
            recs[0].input,
            recs[0].cache_read,
            recs[0].cache_write,
            recs[0].output
        ),
        (350, 650, 0, 90)
    );

    assert_eq!(recs[1].agent, Agent::Codex);
    assert_eq!(recs[1].served, Served::Upstream);
    assert_eq!(
        (
            recs[1].input,
            recs[1].cache_read,
            recs[1].cache_write,
            recs[1].output
        ),
        (300, 200, 0, 40)
    );
}

#[tokio::test]
async fn codex_compressed_sse_usage_is_recorded_without_altering_client_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let plain = format!("{CODEX_SSE_CREATED}{CODEX_SSE_COMPLETED}");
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
    let mut cfg = with_codex(&base);
    cfg.usage_log = Some(log.clone());
    let addr = start(cfg, None).await;

    let r = request(
        addr,
        "POST",
        "/codex/responses",
        Some(&gpt_req(json!({"stream": true}))),
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-encoding"), Some("gzip"));
    assert_eq!(r.body().await, *compressed);

    let recs = wait_usage(&log, 1).await;
    assert_eq!(recs[0].agent, Agent::Codex);
    assert_eq!(
        (
            recs[0].input,
            recs[0].cache_read,
            recs[0].cache_write,
            recs[0].output
        ),
        (350, 650, 0, 90)
    );
}

#[tokio::test]
async fn codex_and_claude_code_coexist_without_cross_routing() {
    let (anth_base, anth_seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        r#"{"from":"anthropic"}"#,
    ));
    let (codex_base, codex_seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        r#"{"from":"codex"}"#,
    ));
    let mut cfg = config(8192);
    cfg.upstream = Some(anth_base);
    cfg.codex_upstream = Some(codex_base);
    let addr = start(cfg, None).await;

    // Claude Code hits /v1/messages -> Anthropic only.
    let (st, j) = post_json(
        addr,
        "/v1/messages",
        &json!({"model": "claude-opus-5-5", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(j["from"], "anthropic");
    assert_eq!(
        anth_seen.recv_timeout(deadline()).unwrap().target,
        "/v1/messages"
    );
    assert!(codex_seen.recv_timeout(Duration::from_millis(150)).is_err());

    // Codex hits /codex/responses -> Codex upstream only.
    let (st, j) = post_json(
        addr,
        "/codex/responses",
        &json!({"model": "gpt-5.2-codex", "input": "hi"}),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(j["from"], "codex");
    assert_eq!(
        codex_seen.recv_timeout(deadline()).unwrap().target,
        "/responses"
    );
    assert!(anth_seen.recv_timeout(Duration::from_millis(150)).is_err());

    // /v1/chat/completions stays local-only (404 for unknown frontier model).
    let (st, _) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({"model": "gpt-5.2-codex", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(st, 404);
    assert!(anth_seen.recv_timeout(Duration::from_millis(150)).is_err());
    assert!(codex_seen.recv_timeout(Duration::from_millis(150)).is_err());
}

#[tokio::test]
async fn codex_non_loopback_bind_refuses_forwarding_with_403() {
    let (base, seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        "{}",
    ));
    let mut cfg = with_codex(&base);
    cfg.host = "0.0.0.0".into();
    let addr = start(cfg, None).await;
    let connect_addr = std::net::SocketAddr::from(([127, 0, 0, 1], addr.port()));

    let (status, j) = post_json(
        connect_addr,
        "/codex/responses",
        &json!({"model": "gpt-5.2-codex", "input": "hi"}),
    )
    .await;
    assert_eq!(status, 403, "{j}");
    assert_eq!(j["error"]["type"], "permission_error");
    assert!(
        j["error"]["message"].as_str().unwrap().contains("loopback"),
        "{j}"
    );
    assert!(seen.recv_timeout(Duration::from_millis(200)).is_err());
}

#[tokio::test]
async fn codex_without_upstream_says_to_restart_torsion_serve() {
    let addr = start(config(8192), None).await;
    let (status, j) = post_json(
        addr,
        "/codex/responses",
        &json!({"model": "gpt-5.2-codex", "input": "hi"}),
    )
    .await;
    assert_eq!(status, 404, "{j}");
    assert_eq!(j["error"]["code"], "model_not_found");
    let msg = j["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("torsion connect codex") && msg.contains("restart `torsion serve`"),
        "{msg}"
    );
}

const CATALOG: &str = r#"{"models":[{"slug":"gpt-5.2-codex","display_name":"GPT-5.2 Codex","context_window":272000}]}"#;

#[tokio::test(flavor = "multi_thread")]
async fn codex_models_merges_openai_lists_passes_chatgpt_catalogs_and_survives_timeout() {
    // 1. OpenAI {"object":"list","data":[...]} shape.
    let (base, seen) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        r#"{"object":"list","data":[{"id":"gpt-5.2-codex","object":"model"}]}"#,
    ));
    let addr = start(with_codex(&base), None).await;
    let r = request_headers(
        addr,
        "GET",
        "/codex/models?client_version=0.1",
        "",
        &[("Authorization", "Bearer k")],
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
        ["toy-a", "toy-b", "toy-think", "toy-cut", "gpt-5.2-codex"]
    );
    assert_eq!(
        seen.recv_timeout(deadline()).unwrap().target,
        "/models?client_version=0.1"
    );

    // 2. ChatGPT {"models":[...]} catalog shape: passed through unchanged. Codex 0.179 parses every entry
    // strictly and drops the whole catalog over one entry missing its fields; an agent role pins the local
    // model, and Codex runs a model missing from the catalog with generic settings.
    let (base2, _seen2) = upstream(answer(
        "200 OK",
        &[("content-type", "application/json")],
        CATALOG,
    ));
    let addr2 = start(with_codex(&base2), None).await;
    let r2 = request(addr2, "GET", "/codex/models", None).await;
    assert_eq!(r2.status, 200);
    assert_eq!(r2.body().await, CATALOG.as_bytes());

    // 3. Upstream timeout falls back to local models only.
    let (release_tx, release_rx) = channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let (slow_base, _) = upstream(Arc::new(move |_: &Seen, sock: &mut TcpStream| {
        let _ = release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5));
        let _ = sock.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}");
    }));
    let mut cfg = with_codex(&slow_base);
    cfg.models_timeout = Duration::from_millis(200);
    let addr3 = start(cfg, None).await;
    let r3 = timeout(
        Duration::from_secs(3),
        request(addr3, "GET", "/codex/models", None),
    )
    .await
    .expect("GET /codex/models did not time out");
    let _ = release_tx.send(());
    assert_eq!(r3.status, 200);
    let j3: Value = serde_json::from_slice(&r3.body().await).unwrap();
    let ids3: Vec<&str> = j3["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids3, ["toy-a", "toy-b", "toy-think", "toy-cut"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn codex_client_disconnect_drops_upstream_and_records_nothing_without_completed() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let (closed_tx, closed_rx) = channel::<()>();
    let closed_tx = Mutex::new(Some(closed_tx));
    let (base, _seen) = upstream(Arc::new(move |_: &Seen, sock: &mut TcpStream| {
        sock.write_all(SSE_HEAD.as_bytes()).unwrap();
        if chunk(sock, CODEX_SSE_CREATED).is_err() {
            return;
        }
        for _ in 0..2000 {
            if chunk(
                sock,
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n\n",
            )
            .is_err()
            {
                if let Some(tx) = closed_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }));
    let mut cfg = with_codex(&base);
    cfg.usage_log = Some(log.clone());
    let addr = start(cfg, None).await;

    let mut r = request(
        addr,
        "POST",
        "/codex/responses",
        Some(&gpt_req(json!({"stream": true}))),
    )
    .await;
    assert_eq!(r.status, 200);
    let first = timeout(deadline(), r.next_chunk()).await.unwrap().unwrap();
    assert_eq!(first, CODEX_SSE_CREATED.as_bytes());
    drop(r);

    // Upstream observes closed client connection promptly.
    closed_rx
        .recv_timeout(deadline())
        .expect("upstream did not notice client disconnect");
    tokio::time::sleep(Duration::from_millis(150)).await;
    // Without response.completed / response.incomplete, no usage record is written.
    let contents = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(
        contents.trim().is_empty(),
        "expected no usage record on premature disconnect, got: {contents}"
    );
}
