//! Local usage logging: one JSONL line per completed local generation.

mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use torsion_server::{Agent, Record, Served, ServerConfig};

fn with_usage(path: std::path::PathBuf) -> ServerConfig {
    let mut cfg = config(8192);
    cfg.usage_log = Some(path);
    cfg
}

async fn read_lines(path: &Path, want: usize) -> Vec<String> {
    let end = Instant::now() + deadline();
    loop {
        if let Ok(text) = std::fs::read_to_string(path) {
            let lines: Vec<String> = text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(str::to_string)
                .collect();
            if lines.len() >= want {
                return lines;
            }
        }
        assert!(
            Instant::now() < end,
            "timed out waiting for {want} lines in {}",
            path.display()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn local_requests_are_recorded_per_front_door() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("nested").join("usage.jsonl");
    let addr = start(with_usage(log.clone()), None).await;

    // 1. /v1/messages → claude-code
    let msg = json!({"model": "toy-a", "max_tokens": 8,
                     "messages": [{"role": "user", "content": "hello world"}]});
    let (status, m) = post_json(addr, "/v1/messages", &msg).await;
    assert_eq!(status, 200, "{m}");

    // 2. /v1/chat/completions with X-Torsion-Agent: opencode → opencode
    let chat = json!({"model": "toy-a", "max_tokens": 8,
                      "messages": [{"role": "user", "content": "hello world"}]});
    let r = request_headers(
        addr,
        "POST",
        "/v1/chat/completions",
        &chat.to_string(),
        &[("X-Torsion-Agent", "opencode")],
    )
    .await;
    assert_eq!(r.status, 200);
    let c2 = r.json().await;

    // 3. /v1/chat/completions with User-Agent naming opencode → opencode
    let r = request_headers(
        addr,
        "POST",
        "/v1/chat/completions",
        &chat.to_string(),
        &[("User-Agent", "opencode/1.19.6 ai-sdk/x")],
    )
    .await;
    assert_eq!(r.status, 200);
    let _ = r.json().await;

    // 4. /v1/chat/completions with neither → other
    let (status, _) = post_json(addr, "/v1/chat/completions", &chat).await;
    assert_eq!(status, 200);

    let lines = read_lines(&log, 4).await;
    assert_eq!(lines.len(), 4);
    let recs: Vec<Record> = lines
        .iter()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        recs.iter().map(|r| r.agent).collect::<Vec<_>>(),
        [
            Agent::ClaudeCode,
            Agent::Opencode,
            Agent::Opencode,
            Agent::Other
        ]
    );
    for r in &recs {
        assert_eq!(r.served, Served::Local);
        assert_eq!(r.model, "toy-a");
        assert_eq!(r.cache_write, 0);
        assert!(r.ts > 0);
    }
    // Check counts match the chat completion usage response.
    let rec = &recs[1];
    assert_eq!(
        rec.input + rec.cache_read,
        c2["usage"]["prompt_tokens"].as_u64().unwrap()
    );
    assert_eq!(
        rec.cache_read,
        c2["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    );
    assert_eq!(
        rec.output,
        c2["usage"]["completion_tokens"].as_u64().unwrap()
    );
}

#[tokio::test]
async fn a_record_holds_only_counts() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let addr = start(with_usage(log.clone()), None).await;
    let secret = "super secret prompt phrase";
    let body = json!({"model": "toy-a", "max_tokens": 6,
                      "messages": [{"role": "user", "content": secret}]});
    let (status, _) = post_json(addr, "/v1/messages", &body).await;
    assert_eq!(status, 200);

    let lines = read_lines(&log, 1).await;
    let raw = std::fs::read_to_string(&log).unwrap();
    assert!(!raw.contains(secret), "{raw}");
    let v: Value = serde_json::from_str(&lines[0]).unwrap();
    let keys: BTreeSet<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    let expected: BTreeSet<&str> = [
        "ts",
        "agent",
        "model",
        "served",
        "input",
        "cache_read",
        "cache_write",
        "output",
    ]
    .into_iter()
    .collect();
    assert_eq!(keys, expected);
}

#[tokio::test]
async fn count_tokens_and_refused_requests_record_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("usage.jsonl");
    let mut cfg = with_usage(log.clone());
    cfg.ctx = 2048;
    let addr = start(cfg, None).await;

    let ok_msg = json!({"model": "toy-a", "max_tokens": 4,
                        "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(
        post_json(addr, "/v1/messages/count_tokens", &ok_msg)
            .await
            .0,
        200
    );
    let unknown = json!({"model": "no-such-model", "max_tokens": 4,
                         "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(post_json(addr, "/v1/messages", &unknown).await.0, 404);
    let too_long = json!({"model": "toy-a", "max_tokens": 4,
                          "messages": [{"role": "user", "content": "a".repeat(1500)}]});
    assert_eq!(post_json(addr, "/v1/messages", &too_long).await.0, 400);

    // One good request at the end: its line must be the only line in the log.
    assert_eq!(post_json(addr, "/v1/messages", &ok_msg).await.0, 200);
    let lines = read_lines(&log, 1).await;
    assert_eq!(lines.len(), 1, "{lines:?}");
}

#[tokio::test]
async fn an_unwritable_usage_log_does_not_fail_requests() {
    let dir = tempfile::tempdir().unwrap();
    let blocker = dir.path().join("a-file");
    std::fs::write(&blocker, "not a directory").unwrap();
    let log = blocker.join("usage.jsonl");
    let addr = start(with_usage(log), None).await;

    let body = json!({"model": "toy-a", "max_tokens": 4,
                      "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(post_json(addr, "/v1/messages", &body).await.0, 200);
    assert_eq!(post_json(addr, "/v1/messages", &body).await.0, 200);
}

#[tokio::test]
async fn no_usage_log_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let addr = start(config(8192), None).await;
    let body = json!({"model": "toy-a", "max_tokens": 4,
                      "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(post_json(addr, "/v1/messages", &body).await.0, 200);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}
