//! The Anthropic Messages front door over the CPU toy engine.

mod common;

use common::*;
use serde_json::{Value, json};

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
