//! The Anthropic Messages front door over the CPU toy engine.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::*;
use serde_json::{Value, json};
use tokio::sync::mpsc::unbounded_channel;
use tokio::time::timeout;
use torsion_server::{Event, Hook};

fn message(user: &str, max_tokens: u64) -> Value {
    json!({"model": "toy-a", "max_tokens": max_tokens,
           "messages": [{"role": "user", "content": user}]})
}

/// `prompt is too long: N tokens > M maximum`, as (N, M).
fn too_long(message: &str) -> Option<(u64, u64)> {
    let rest = message.strip_prefix("prompt is too long: ")?;
    let (n, rest) = rest.split_once(" tokens > ")?;
    let m = rest.strip_suffix(" maximum")?;
    Some((n.parse().ok()?, m.parse().ok()?))
}

#[tokio::test]
async fn messages_non_stream_returns_a_message() {
    let addr = start(config(8192), None).await;
    let (status, j) = post_json(addr, "/v1/messages", &message("hello world", 24)).await;
    assert_eq!(status, 200, "{j}");
    assert_eq!(j["type"], "message");
    assert_eq!(j["role"], "assistant");
    assert_eq!(j["model"], "toy-a");
    assert!(j["id"].as_str().unwrap().starts_with("msg_"), "{j}");
    assert_eq!(j["content"][0]["type"], "text");
    let reason = j["stop_reason"].as_str().unwrap();
    assert!(reason == "end_turn" || reason == "max_tokens", "{j}");
    let out = j["usage"]["output_tokens"].as_u64().unwrap();
    assert!((1..=24).contains(&out), "{j}");
    // The same conversation through Chat Completions has the same prompt.
    let chat = json!({"model": "toy-a", "max_tokens": 24,
                      "messages": [{"role": "user", "content": "hello world"}]});
    let fresh = start(config(8192), None).await;
    let (_, c) = post_json(fresh, "/v1/chat/completions", &chat).await;
    let input = j["usage"]["input_tokens"].as_u64().unwrap()
        + j["usage"]["cache_read_input_tokens"].as_u64().unwrap();
    assert_eq!(input, c["usage"]["prompt_tokens"].as_u64().unwrap());
    assert_eq!(
        j["content"][0]["text"],
        c["choices"][0]["message"]["content"]
    );
}

#[tokio::test]
async fn messages_tool_use_round_trip() {
    let addr = start(config(8192), None).await;
    let tools = json!([{"name": "read", "description": "Read a file",
        "input_schema": {"type": "object", "properties": {"filePath": {"type": "string"}},
                         "required": ["filePath"]}}]);
    let mut found = None;
    for n in 1..200 {
        let body = json!({"model": "toy-a", "max_tokens": 1, "tools": tools,
                          "messages": [{"role": "user", "content": "a".repeat(n)}]});
        let (status, j) = post_json(addr, "/v1/messages", &body).await;
        assert_eq!(status, 200, "{j}");
        if j["stop_reason"] == "tool_use" {
            found = Some((body, j));
            break;
        }
    }
    let (body, j) = found.expect("no prompt gave a tool call");
    let call = j["content"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(call["type"], "tool_use");
    assert!(call["id"].as_str().unwrap().starts_with("toolu_"), "{j}");
    assert_eq!(call["name"], "read");
    assert_eq!(call["input"], json!({"filePath": "README.md"}));
    let mut follow = body.clone();
    follow["max_tokens"] = json!(4);
    follow["messages"] = json!([
        body["messages"][0],
        {"role": "assistant", "content": j["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "hello"}]}
    ]);
    let (status, j2) = post_json(addr, "/v1/messages", &follow).await;
    assert_eq!(status, 200, "{j2}");
}

#[tokio::test]
async fn max_tokens_above_the_context_is_clamped() {
    let addr = start(config(2048), None).await;
    let (status, j) = post_json(addr, "/v1/messages", &message("hello world", 32000)).await;
    assert_eq!(status, 200, "{j}");
    let used = j["usage"]["input_tokens"].as_u64().unwrap()
        + j["usage"]["cache_read_input_tokens"].as_u64().unwrap()
        + j["usage"]["output_tokens"].as_u64().unwrap();
    assert!(used <= 2048, "{j}");
}

#[tokio::test]
async fn too_long_prompt_uses_claude_codes_wording() {
    let addr = start(config(2048), None).await;
    let (status, j) = post_json(addr, "/v1/messages", &message(&"a".repeat(1500), 32000)).await;
    assert_eq!(status, 400, "{j}");
    assert_eq!(j["type"], "error");
    assert_eq!(j["error"]["type"], "invalid_request_error");
    let msg = j["error"]["message"].as_str().unwrap();
    let (n, m) = too_long(msg).unwrap_or_else(|| panic!("{msg}"));
    assert_eq!(m, 2048 - 1024);
    assert!(n > m, "{msg}");
}

#[tokio::test]
async fn count_tokens_matches_the_prompt() {
    let addr = start(config(8192), None).await;
    let body = message("hello world", 24);
    let (status, c) = post_json(addr, "/v1/messages/count_tokens", &body).await;
    assert_eq!(status, 200, "{c}");
    let fresh = start(config(8192), None).await;
    let (_, j) = post_json(fresh, "/v1/messages", &body).await;
    let input = j["usage"]["input_tokens"].as_u64().unwrap()
        + j["usage"]["cache_read_input_tokens"].as_u64().unwrap();
    assert_eq!(c, json!({"input_tokens": input}));
}

#[tokio::test]
async fn unknown_model_is_an_anthropic_404() {
    let addr = start(config(8192), None).await;
    let mut body = message("hi", 4);
    body["model"] = json!("no-such-model");
    let (status, j) = post_json(addr, "/v1/messages", &body).await;
    assert_eq!(status, 404, "{j}");
    assert_eq!(j["type"], "error");
    assert_eq!(j["error"]["type"], "not_found_error");
}

#[tokio::test]
async fn messages_stream_matches_non_stream() {
    let body = message("hello world", 24);
    let whole = post_json(start(config(8192), None).await, "/v1/messages", &body)
        .await
        .1;
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let addr = start(config(8192), None).await;
    let r = request(addr, "POST", "/v1/messages", Some(&streamed.to_string())).await;
    assert_eq!(r.status, 200);
    let events = r.sse().await;
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(&names[names.len() - 2..], ["message_delta", "message_stop"]);
    let text: String = events
        .iter()
        .filter(|(n, _)| n == "content_block_delta")
        .map(|(_, d)| d["delta"]["text"].as_str().unwrap())
        .collect();
    assert_eq!(text, whole["content"][0]["text"].as_str().unwrap_or(""));
    let delta = &events[events.len() - 2].1;
    assert_eq!(delta["delta"]["stop_reason"], whole["stop_reason"]);
    assert_eq!(
        delta["usage"]["output_tokens"],
        whole["usage"]["output_tokens"]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_ping_arrives_while_the_engine_is_busy() {
    let (ev_tx, mut ev_rx) = unbounded_channel::<&'static str>();
    let (go_tx, go_rx) = channel::<()>();
    let go_rx = Mutex::new(go_rx);
    let held = AtomicBool::new(false);
    let hook: Hook = Arc::new(move |e| match e {
        Event::Tokens { .. } => {
            if !held.swap(true, Ordering::SeqCst) {
                let _ = ev_tx.send("holding");
                go_rx.lock().unwrap().recv().unwrap();
            }
        }
        Event::Enqueued => {
            let _ = ev_tx.send("enqueued");
        }
        _ => {}
    });
    let mut cfg = config(8192);
    cfg.ping_every = Duration::from_millis(200);
    let addr = start(cfg, Some(hook)).await;
    let a = tokio::spawn(async move {
        post_json(addr, "/v1/messages", &message("first request", 40)).await
    });
    while timeout(deadline(), ev_rx.recv()).await.unwrap().unwrap() != "holding" {}
    let mut b_body = message("second", 8);
    b_body["stream"] = json!(true);
    let mut b = request(addr, "POST", "/v1/messages", Some(&b_body.to_string())).await;
    assert_eq!(b.status, 200);
    let first = timeout(deadline(), b.next_sse()).await.unwrap().unwrap();
    assert_eq!(first, ("ping".to_string(), json!({"type": "ping"})));
    go_tx.send(()).unwrap();
    assert_eq!(a.await.unwrap().0, 200);
    let rest = b.sse().await;
    let start_at = rest.iter().position(|(n, _)| n == "message_start").unwrap();
    assert!(rest[..start_at].iter().all(|(n, _)| n == "ping"));
    assert_eq!(rest.last().unwrap().0, "message_stop");
}

#[tokio::test]
async fn claude_code_coder_fixture_runs_end_to_end() {
    let addr = start(config(8192), None).await;
    let raw = include_str!("fixtures/claude_code_coder.json");
    let exact: Value = serde_json::from_str(raw).unwrap();
    // Exact fixture passes through to_chat, check(), chat template rendering and tokenization.
    let (status, c) = post_json(addr, "/v1/messages/count_tokens", &exact).await;
    assert_eq!(status, 200, "{c}");
    assert!(c["input_tokens"].as_u64().unwrap() > 0, "{c}");
    // The toy engine's 64-token vocabulary is lowercase without '&' (and `is_error` adds "Error:").
    let mut lower: Value =
        serde_json::from_str(&raw.to_ascii_lowercase().replace('&', " ")).unwrap();
    lower["messages"][6]["content"][0]["is_error"] = json!(false);
    lower["max_tokens"] = json!(4);
    let (status, j) = post_json(addr, "/v1/messages", &lower).await;
    assert_eq!(status, 200, "{j}");
    assert_eq!(j["type"], "message");
    assert_eq!(j["role"], "assistant");
    assert_eq!(j["model"], "toy-a");
}

#[tokio::test]
async fn guard_errors_on_messages_are_anthropic_shaped() {
    let addr = start(config(8192), None).await;
    let host = addr.to_string();
    let r = request_with(
        addr,
        "POST",
        "/v1/messages",
        Some("hi"),
        Some(&host),
        Some("text/plain"),
    )
    .await;
    assert_eq!(r.status, 415);
    let j = r.json().await;
    assert_eq!(j["type"], "error", "{j}");
    assert_eq!(j["error"]["type"], "invalid_request_error", "{j}");

    let r = request_with(
        addr,
        "POST",
        "/v1/messages",
        Some("{}"),
        Some("evil.example"),
        Some("application/json"),
    )
    .await;
    assert_eq!(r.status, 403);
    let j = r.json().await;
    assert_eq!(j["type"], "error", "{j}");
    assert_eq!(j["error"]["type"], "permission_error", "{j}");
}

#[tokio::test]
async fn large_body_without_forwarding_is_rejected_with_413() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let addr = start(config(8192), None).await;
    // Declare a 3 MiB body without sending it: when forwarding is off, the server must reject
    // with 413 immediately instead of waiting to buffer the whole body (also avoids racing a
    // half-written 3 MiB body against socket close on Windows).
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        3usize << 20
    );
    sock.write_all(head.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    timeout(Duration::from_secs(5), sock.read_to_end(&mut raw))
        .await
        .expect("server waited for the oversized body instead of rejecting immediately")
        .unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (resp_head, resp_body) = text.split_once("\r\n\r\n").unwrap();
    assert!(resp_head.starts_with("HTTP/1.1 413 "), "{resp_head}");
    let j: Value = serde_json::from_str(resp_body).unwrap();
    assert_eq!(j["type"], "error", "{j}");
    assert_eq!(j["error"]["type"], "request_too_large", "{j}");
}
