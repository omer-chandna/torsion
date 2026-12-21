//! The OpenAI Responses API front door over the CPU toy engine.

mod common;

use common::*;
use serde_json::{Value, json};

fn req_body(input: &str, max_output_tokens: u64) -> Value {
    json!({
        "model": "toy-a",
        "input": input,
        "max_output_tokens": max_output_tokens,
    })
}

#[tokio::test]
async fn string_input_and_instructions_translate() {
    let addr = start(config(8192), None).await;
    let body = json!({
        "model": "toy-a",
        "instructions": "be brief",
        "input": "hello world",
        "max_output_tokens": 24,
    });
    let (status, j) = post_json(addr, "/v1/responses", &body).await;
    assert_eq!(status, 200, "{j}");
    assert_eq!(j["object"], "response");
    let st = j["status"].as_str().unwrap();
    assert!(st == "completed" || st == "incomplete", "{j}");
    if st == "incomplete" {
        assert_eq!(j["incomplete_details"]["reason"], "max_output_tokens");
    } else {
        assert!(j["incomplete_details"].is_null(), "{j}");
    }
    assert_eq!(j["model"], "toy-a");
    assert!(j["id"].as_str().unwrap().starts_with("resp_"), "{j}");
    assert_eq!(j["output"][0]["type"], "message");
    assert_eq!(j["output"][0]["role"], "assistant");
    assert_eq!(j["output"][0]["content"][0]["type"], "output_text");
    let out = j["usage"]["output_tokens"].as_u64().unwrap();
    assert!((1..=24).contains(&out), "{j}");

    // Same prompt through Chat Completions produces identical text and token counts.
    let chat = json!({
        "model": "toy-a",
        "max_tokens": 24,
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello world"},
        ],
    });
    let fresh = start(config(8192), None).await;
    let (_, c) = post_json(fresh, "/v1/chat/completions", &chat).await;
    assert_eq!(
        j["usage"]["input_tokens"].as_u64().unwrap(),
        c["usage"]["prompt_tokens"].as_u64().unwrap()
    );
    assert_eq!(
        j["output"][0]["content"][0]["text"],
        c["choices"][0]["message"]["content"]
    );
}

#[tokio::test]
async fn multi_turn_function_call_and_output_round_trip() {
    let addr = start(config(8192), None).await;
    let tools = json!([{
        "type": "function",
        "name": "read",
        "description": "Read a file",
        "parameters": {
            "type": "object",
            "properties": {"filePath": {"type": "string"}},
            "required": ["filePath"],
        },
    }]);
    let mut found = None;
    for n in 1..200 {
        let body = json!({
            "model": "toy-a",
            "max_output_tokens": 1,
            "tools": tools,
            "input": "a".repeat(n),
        });
        let (status, j) = post_json(addr, "/v1/responses", &body).await;
        assert_eq!(status, 200, "{j}");
        if j["output"]
            .as_array()
            .unwrap()
            .iter()
            .any(|it| it["type"] == "function_call")
        {
            found = Some((body, j));
            break;
        }
    }
    let (body, j) = found.expect("no prompt gave a tool call");
    let call = j["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|it| it["type"] == "function_call")
        .unwrap()
        .clone();
    assert!(call["id"].as_str().unwrap().starts_with("fc_"), "{j}");
    assert!(
        call["call_id"].as_str().unwrap().starts_with("call_"),
        "{j}"
    );
    assert_eq!(call["name"], "read");
    let args: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"filePath": "README.md"}));

    let follow = json!({
        "model": "toy-a",
        "max_output_tokens": 4,
        "tools": tools,
        "input": [
            {"type": "message", "role": "user", "content": body["input"]},
            call,
            {"type": "function_call_output", "call_id": call["call_id"], "output": "hello"},
        ],
    });
    let (status, j2) = post_json(addr, "/v1/responses", &follow).await;
    assert_eq!(status, 200, "{j2}");
    assert_eq!(j2["object"], "response");
}

#[tokio::test]
async fn codex_coder_fixture_translates_and_runs_end_to_end() {
    let addr = start(config(8192), None).await;
    let raw = include_str!("fixtures/codex_coder.json");
    // The toy engine's 64-token vocabulary is lowercase without '&'.
    let mut lower: Value =
        serde_json::from_str(&raw.to_ascii_lowercase().replace('&', " ")).unwrap();
    lower["max_output_tokens"] = json!(4);
    let (status, j) = post_json(addr, "/v1/responses", &lower).await;
    assert_eq!(status, 200, "{j}");
    assert_eq!(j["object"], "response");
    assert_eq!(j["model"], "toy-a");
    assert!(j["usage"]["input_tokens"].as_u64().unwrap() > 0, "{j}");
}

#[tokio::test]
async fn oversized_max_output_tokens_is_clamped() {
    let addr = start(config(2048), None).await;
    let (status, j) = post_json(addr, "/v1/responses", &req_body("hello world", 32000)).await;
    assert_eq!(status, 200, "{j}");
    let total = j["usage"]["total_tokens"].as_u64().unwrap();
    assert!(total <= 2048, "{j}");
}

#[tokio::test]
async fn prompt_exceeding_ctx_returns_context_length_exceeded() {
    let addr = start(config(2048), None).await;
    let (status, j) = post_json(addr, "/v1/responses", &req_body(&"a".repeat(1500), 32000)).await;
    assert_eq!(status, 400, "{j}");
    assert_eq!(j["error"]["type"], "invalid_request_error");
    assert_eq!(j["error"]["code"], "context_length_exceeded");
    assert_eq!(j["error"]["param"], "input");
}

#[tokio::test]
async fn previous_response_id_is_rejected_clearly() {
    let addr = start(config(8192), None).await;
    let body = json!({
        "model": "toy-a",
        "input": "hi",
        "previous_response_id": "resp_abc123",
    });
    let (status, j) = post_json(addr, "/v1/responses", &body).await;
    assert_eq!(status, 400, "{j}");
    assert_eq!(j["error"]["type"], "invalid_request_error");
    assert_eq!(j["error"]["param"], "previous_response_id");
}

#[tokio::test]
async fn hosted_server_tools_are_dropped_and_reasoning_items_ignored() {
    let addr = start(config(8192), None).await;
    let body = json!({
        "model": "toy-a",
        "max_output_tokens": 8,
        "tools": [
            {"type": "web_search"},
            {"type": "file_search", "vector_store_ids": ["vs_1"]},
        ],
        "input": [
            {"type": "message", "role": "user", "content": "hello"},
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "skip"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "world"}]},
            {"type": "message", "role": "user", "content": "again"},
        ],
    });
    let (status, j) = post_json(addr, "/v1/responses", &body).await;
    assert_eq!(status, 200, "{j}");
    assert_eq!(j["object"], "response");
}

#[tokio::test]
async fn unknown_model_returns_openai_404() {
    let addr = start(config(8192), None).await;
    let body = json!({"model": "no-such-model", "input": "hi"});
    let (status, j) = post_json(addr, "/v1/responses", &body).await;
    assert_eq!(status, 404, "{j}");
    assert_eq!(j["error"]["code"], "model_not_found");
    assert_eq!(j["error"]["param"], "model");
}
