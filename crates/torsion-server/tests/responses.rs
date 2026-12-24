//! The OpenAI Responses API front door over the CPU toy engine.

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
    // The toy engine's vocabulary spells only these characters: map every string onto them.
    fn toy_text(v: &mut Value) {
        const TOY: &str = "abcdefghijklmnopqrstuvwxyz0123456789 \n<>/_=-.,:\"{}[]()|!?'*#";
        match v {
            Value::String(s) => {
                *s = s
                    .to_ascii_lowercase()
                    .chars()
                    .map(|c| if TOY.contains(c) { c } else { ' ' })
                    .collect();
            }
            Value::Array(a) => a.iter_mut().for_each(toy_text),
            Value::Object(o) => o.values_mut().for_each(toy_text),
            _ => {}
        }
    }
    let mut lower: Value = serde_json::from_str(raw).unwrap();
    toy_text(&mut lower);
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

#[tokio::test]
async fn streaming_text_emits_monotonic_sequence_numbers_and_completed_usage() {
    let body = req_body("hello world", 24);
    let whole = post_json(start(config(8192), None).await, "/v1/responses", &body)
        .await
        .1;

    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let addr = start(config(8192), None).await;
    let r = request(addr, "POST", "/v1/responses", Some(&streamed.to_string())).await;
    assert_eq!(r.status, 200);
    let events = r.sse().await;
    assert!(events.len() >= 3, "{events:?}");
    assert_eq!(events[0].0, "response.created");
    assert_eq!(events[1].0, "response.in_progress");
    for (i, (name, data)) in events.iter().enumerate() {
        assert_eq!(data["type"], *name);
        assert_eq!(data["sequence_number"], i as u64, "{events:?}");
    }
    let text: String = events
        .iter()
        .filter(|(n, _)| n == "response.output_text.delta")
        .map(|(_, d)| d["delta"].as_str().unwrap())
        .collect();
    assert_eq!(
        text,
        whole["output"][0]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
    );
    let (last_name, last_data) = events.last().unwrap();
    let expected_end = if whole["status"] == "incomplete" {
        "response.incomplete"
    } else {
        "response.completed"
    };
    assert_eq!(last_name, expected_end);
    assert_eq!(last_data["response"]["usage"], whole["usage"]);
    assert_eq!(last_data["response"]["status"], whole["status"]);
}

#[tokio::test]
async fn streaming_tool_calls_emit_function_call_events_in_order() {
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
            "stream": true,
            "tools": tools,
            "input": "a".repeat(n),
        });
        let r = request(addr, "POST", "/v1/responses", Some(&body.to_string())).await;
        assert_eq!(r.status, 200);
        let events = r.sse().await;
        if events.iter().any(|(name, d)| {
            name == "response.output_item.added" && d["item"]["type"] == "function_call"
        }) {
            found = Some(events);
            break;
        }
    }
    let events = found.expect("no prompt gave a streamed tool call");
    for (i, (name, data)) in events.iter().enumerate() {
        assert_eq!(data["type"], *name);
        assert_eq!(data["sequence_number"], i as u64);
    }
    let start_fc = events
        .iter()
        .position(|(n, d)| {
            n == "response.output_item.added" && d["item"]["type"] == "function_call"
        })
        .unwrap();
    let fc_names: Vec<&str> = events[start_fc..].iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        fc_names,
        [
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let added = &events[start_fc].1;
    assert!(added["item"]["id"].as_str().unwrap().starts_with("fc_"));
    assert!(
        added["item"]["call_id"]
            .as_str()
            .unwrap()
            .starts_with("call_")
    );
    assert_eq!(added["item"]["name"], "read");
    let args: Value =
        serde_json::from_str(events[start_fc + 1].1["delta"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"filePath": "README.md"}));
    assert_eq!(
        events[start_fc + 2].1["arguments"],
        events[start_fc + 1].1["delta"]
    );
}

#[tokio::test]
async fn streaming_length_limit_emits_response_incomplete() {
    let addr = start(config(8192), None).await;
    let mut body = req_body("hello world", 1);
    body["stream"] = json!(true);
    let r = request(addr, "POST", "/v1/responses", Some(&body.to_string())).await;
    assert_eq!(r.status, 200);
    let events = r.sse().await;
    let (last_name, last_data) = events.last().unwrap();
    assert_eq!(last_name, "response.incomplete", "{events:?}");
    assert_eq!(last_data["response"]["status"], "incomplete");
    assert_eq!(
        last_data["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(last_data["response"]["usage"]["output_tokens"], 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn streaming_sends_keepalive_during_slow_prefill() {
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
        post_json(addr, "/v1/responses", &req_body("first request", 40)).await
    });
    while timeout(deadline(), ev_rx.recv()).await.unwrap().unwrap() != "holding" {}

    let mut b_body = req_body("second", 8);
    b_body["stream"] = json!(true);
    let mut b = request(addr, "POST", "/v1/responses", Some(&b_body.to_string())).await;
    assert_eq!(b.status, 200);

    let first_chunk = timeout(deadline(), b.next_chunk()).await.unwrap().unwrap();
    let first_text = String::from_utf8(first_chunk).unwrap();
    assert!(
        first_text.starts_with(": keepalive"),
        "expected keepalive comment, got {first_text:?}"
    );

    go_tx.send(()).unwrap();
    assert_eq!(a.await.unwrap().0, 200);

    // Drain remaining chunks (skip any additional keepalive comments) and parse SSE events.
    let mut rest_events = Vec::new();
    while let Some(chunk) = b.next_chunk().await {
        let text = String::from_utf8(chunk).unwrap();
        if text.starts_with(':') {
            continue;
        }
        let mut name = String::new();
        let mut data = String::new();
        for line in text.lines() {
            if let Some(n) = line.strip_prefix("event: ") {
                name = n.to_string();
            } else if let Some(d) = line.strip_prefix("data: ") {
                data.push_str(d);
            }
        }
        rest_events.push((name, serde_json::from_str::<Value>(&data).unwrap()));
    }
    assert_eq!(rest_events.first().unwrap().0, "response.created");
    let end_name = &rest_events.last().unwrap().0;
    assert!(
        end_name == "response.completed" || end_name == "response.incomplete",
        "{rest_events:?}"
    );
}
