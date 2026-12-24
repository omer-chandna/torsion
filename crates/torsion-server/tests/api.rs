//! The server over the CPU toy engine and a synthetic tokenizer.

mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::*;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc::unbounded_channel;
use tokio::time::timeout;
use torsion_server::{Event, Hook};

fn chat(user: &str, max_tokens: u64) -> Value {
    json!({"model": "toy-a", "max_tokens": max_tokens,
           "messages": [{"role": "user", "content": user}]})
}

/// The response to a request on a server of its own (so no cache, no history).
async fn fresh(body: &Value) -> Value {
    let addr = start(config(8192), None).await;
    let (status, j) = post_json(addr, "/v1/chat/completions", body).await;
    assert_eq!(status, 200, "{j}");
    j
}

fn content(j: &Value) -> &str {
    j["choices"][0]["message"]["content"].as_str().unwrap_or("")
}

#[tokio::test]
async fn models_lists_sources() {
    let addr = start(config(8192), None).await;
    let r = request(addr, "GET", "/v1/models", None).await;
    assert_eq!(r.status, 200);
    let j = r.json().await;
    assert_eq!(j["object"], "list");
    let ids: Vec<&str> = j["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["toy-a", "toy-b", "toy-think", "toy-cut"]);
    assert_eq!(j["data"][0]["object"], "model");
}

#[tokio::test]
async fn non_stream_completion() {
    let body = chat("hello world", 24);
    let j = fresh(&body).await;
    assert_eq!(j["object"], "chat.completion");
    assert_eq!(j["model"], "toy-a");
    assert!(j["id"].as_str().unwrap().starts_with("chatcmpl-"));
    let choice = &j["choices"][0];
    assert_eq!(choice["message"]["role"], "assistant");
    let n = j["usage"]["completion_tokens"].as_u64().unwrap();
    assert!((1..=24).contains(&n), "{j}");
    // <|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n
    // = 1 + 4 + 1 + 11 + 1 + 1 + 1 + 9 + 1 tokens
    assert_eq!(j["usage"]["prompt_tokens"], 30);
    assert_eq!(j["usage"]["total_tokens"].as_u64().unwrap(), 30 + n);
    // The stop token is neither counted nor part of the text.
    let finish = choice["finish_reason"].as_str().unwrap();
    assert_eq!(finish == "length", n == 24, "{j}");
    assert!(!content(&j).contains("<|im_end|>"));
    // The same request twice on one server: the second has its prompt cached, same completion.
    let addr = start(config(8192), None).await;
    let a = post_json(addr, "/v1/chat/completions", &body).await.1;
    let b = post_json(addr, "/v1/chat/completions", &body).await.1;
    assert_eq!(content(&a), content(&j));
    assert_eq!(content(&b), content(&j));
    assert_eq!(
        b["usage"]["completion_tokens"],
        j["usage"]["completion_tokens"]
    );
}

#[tokio::test]
async fn stream_completion_chunks_then_done() {
    let mut body = chat("hello world", 24);
    let whole = fresh(&body).await;
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let addr = start(config(8192), None).await;
    let r = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&body.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    let events = r.events().await;
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert!(
        chunks
            .iter()
            .all(|c| c["object"] == "chat.completion.chunk")
    );
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, content(&whole));
    let finals: Vec<&Value> = chunks
        .iter()
        .filter(|c| !c["choices"][0]["finish_reason"].is_null())
        .collect();
    assert_eq!(finals.len(), 1);
    assert_eq!(
        finals[0]["choices"][0]["finish_reason"],
        whole["choices"][0]["finish_reason"]
    );
    let usage = chunks.last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"], whole["usage"]);
}

fn read_tool() -> Value {
    json!([{"type": "function", "function": {"name": "read", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}},
                       "required": ["filePath"]}}}])
}

/// A user text for which the toy engine's first token is the one that spells a whole tool call.
/// The toy's next token depends on the last three tokens and the position, so the length of the
/// text is what to vary.
async fn prompt_giving_tool_call(addr: std::net::SocketAddr, tools: &Value) -> String {
    for n in 1..200 {
        let user = "a".repeat(n);
        let body = json!({"model": "toy-a", "max_tokens": 1, "tools": tools,
                          "messages": [{"role": "user", "content": user}]});
        let j = post_json(addr, "/v1/chat/completions", &body).await.1;
        if j["choices"][0]["message"]["tool_calls"].is_array() {
            return user;
        }
    }
    panic!("no prompt found");
}

#[tokio::test]
async fn tool_call_round_trip() {
    let addr = start(config(8192), None).await;
    let tools = read_tool();
    let user = prompt_giving_tool_call(addr, &tools).await;
    let body = json!({"model": "toy-a", "max_tokens": 1, "tools": tools,
                      "messages": [{"role": "user", "content": user}]});
    let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{j}");
    let choice = &j["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert!(choice["message"]["content"].is_null());
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(call["function"]["name"], "read");
    let args: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"filePath": "README.md"}));
    assert_eq!(j["usage"]["completion_tokens"], 1);

    // The same, streamed: one tool_calls delta, then the finish chunk.
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let r = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&streamed.to_string()),
    )
    .await;
    let events = r.events().await;
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let deltas: Vec<&Value> = chunks
        .iter()
        .filter(|c| c["choices"][0]["delta"]["tool_calls"].is_array())
        .collect();
    assert_eq!(deltas.len(), 1);
    let tc = &deltas[0]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(tc["index"], 0);
    assert_eq!(tc["function"]["name"], "read");
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );

    // The result goes back to the model as a tool message.
    let follow = json!({"model": "toy-a", "max_tokens": 4, "tools": tools, "messages": [
        {"role": "user", "content": user},
        {"role": "assistant", "content": null, "tool_calls": [call.clone()]},
        {"role": "tool", "tool_call_id": call["id"], "content": "hello"}]});
    let (status, j2) = post_json(addr, "/v1/chat/completions", &follow).await;
    assert_eq!(status, 200, "{j2}");
    assert!(j2["usage"]["prompt_tokens"].as_u64() > j["usage"]["prompt_tokens"].as_u64());
}

/// A tool call that `max_tokens` cut off is not a call: its text is the content and the finish is
/// `length`, streamed or not.
#[tokio::test]
async fn a_tool_call_cut_off_by_max_tokens_is_content() {
    let addr = start(config(8192), None).await;
    let tools = read_tool();
    // A prompt whose first token is the one that spells the start of a call.
    let mut found = None;
    for n in 1..200 {
        let body = json!({"model": "toy-cut", "max_tokens": 1, "tools": tools,
                          "messages": [{"role": "user", "content": "a".repeat(n)}]});
        let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
        assert_eq!(status, 200, "{j}");
        let m = &j["choices"][0]["message"];
        let args = m["tool_calls"][0]["function"]["arguments"].as_str();
        if m["content"] == CUT_CALL_TEXT || args == Some(r#"{"filePath":"README"}"#) {
            found = Some((body, j));
            break;
        }
    }
    let (body, j) = found.expect("no prompt found");
    let choice = &j["choices"][0];
    assert_eq!(choice["finish_reason"], "length", "{j}");
    assert_eq!(choice["message"]["content"], CUT_CALL_TEXT, "{j}");
    assert!(choice["message"].get("tool_calls").is_none(), "{j}");
    assert_eq!(j["usage"]["completion_tokens"], 1);

    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let r = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&streamed.to_string()),
    )
    .await;
    let events = r.events().await;
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert!(
        chunks
            .iter()
            .all(|c| c["choices"][0]["delta"].get("tool_calls").is_none()),
        "{events:?}"
    );
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, CUT_CALL_TEXT);
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "length"
    );
}

#[tokio::test]
async fn reasoning_goes_to_reasoning_content() {
    let addr = start(config(8192), None).await;
    let mut body = chat("hello", 6);
    body["model"] = json!("toy-think");
    let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{j}");
    // The template ends the prompt inside `<think>`, so what the model says is reasoning.
    let m = &j["choices"][0]["message"];
    assert_eq!(m["content"], "");
    assert!(!m["reasoning_content"].as_str().unwrap().is_empty(), "{j}");
    body["stream"] = json!(true);
    let events = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&body.to_string()),
    )
    .await
    .events()
    .await;
    let reasoning: String = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str::<Value>(e).unwrap())
        .filter_map(|c| {
            c["choices"][0]["delta"]["reasoning_content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    assert_eq!(reasoning, m["reasoning_content"].as_str().unwrap());
}

#[tokio::test]
async fn errors_are_openai_objects() {
    let addr = start(config(8192), None).await;
    let r = request(addr, "POST", "/v1/chat/completions", Some("{nope")).await;
    assert_eq!(r.status, 400);
    let j = r.json().await;
    assert_eq!(j["error"]["type"], "invalid_request_error");
    assert!(j["error"]["message"].is_string() && j["error"].get("param").is_some());

    let mut body = chat("hi", 4);
    body["model"] = json!("no-such-model");
    let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(
        (status, j["error"]["code"].as_str()),
        (404, Some("model_not_found"))
    );

    let (status, j) = post_json(addr, "/v1/chat/completions", &chat("hi", 0)).await;
    assert_eq!(status, 400, "{j}");

    let r = request(addr, "GET", "/nope", None).await;
    assert_eq!(r.status, 404);
    assert!(r.json().await["error"]["message"].is_string());

    // Odd messages are an answer, never a crash; the next request works.
    let odd =
        json!({"model": "toy-a", "max_tokens": 2, "messages": [1, "x", null, {"role": 5}, {}]});
    let (status, j) = post_json(addr, "/v1/chat/completions", &odd).await;
    // (The toy engine refuses some of what such a conversation renders to: an error, not a panic.)
    assert!(!j.to_string().contains("internal error"), "{status} {j}");
    let (status, _) = post_json(addr, "/v1/chat/completions", &chat("hi", 4)).await;
    assert_eq!(status, 200);

    // A body over the limit is refused (with a 413, or by dropping the connection: the server
    // closes while the client is still sending, and the reset can overtake the response).
    let big = "a".repeat(3 << 20);
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        big.len()
    );
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    let (mut rd, mut wr) = sock.split();
    let send = async {
        let _ = wr.write_all(head.as_bytes()).await;
        let _ = wr.write_all(big.as_bytes()).await;
    };
    let mut reply = Vec::new();
    let read = async { while matches!(rd.read_buf(&mut reply).await, Ok(n) if n > 0) {} };
    timeout(deadline(), async { tokio::join!(send, read) })
        .await
        .unwrap();
    assert!(
        reply.is_empty() || reply.starts_with(b"HTTP/1.1 413"),
        "{reply:?}"
    );
}

/// One choice per request, and at least one message.
#[tokio::test]
async fn n_above_one_and_empty_messages_are_400() {
    let addr = start(config(8192), None).await;
    let mut body = chat("hi", 4);
    for n in [2, 5] {
        body["n"] = json!(n);
        let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
        assert_eq!(status, 400, "{j}");
        assert_eq!(j["error"]["type"], "invalid_request_error", "{j}");
        assert_eq!(j["error"]["param"], "n", "{j}");
    }
    for n in [json!(1), json!(null)] {
        body["n"] = n;
        let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
        assert_eq!(status, 200, "{j}");
    }
    for body in [
        json!({"model": "toy-a", "max_tokens": 4, "messages": []}),
        json!({"model": "toy-a", "max_tokens": 4}),
    ] {
        let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
        assert_eq!(status, 400, "{body}: {j}");
        assert_eq!(j["error"]["param"], "messages", "{j}");
    }
}

/// A body just over the limit gets a 413 OpenAI error object.
#[tokio::test]
async fn an_oversized_body_is_a_413_error_object() {
    let addr = start(config(8192), None).await;
    let big = format!("{{\"pad\": \"{}\"}}", "a".repeat(2 << 20));
    let r = request(addr, "POST", "/v1/chat/completions", Some(&big)).await;
    assert_eq!(r.status, 413);
    let j = r.json().await;
    assert_eq!(j["error"]["type"], "invalid_request_error", "{j}");
    assert_eq!(j["error"]["code"], "request_too_large", "{j}");
    assert!(
        j["error"]["message"].as_str().unwrap().contains("2 MiB"),
        "{j}"
    );
}

/// A model that cannot run here is a 400 with the problem as its `code` (SDKs retry 5xx); other
/// failures stay 500.
#[tokio::test]
async fn permanent_model_problems_are_400() {
    let addr = start(config(8192), None).await;
    let mut body = chat("hi", 4);
    body["model"] = json!("toy-half");
    let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 400, "{j}");
    assert_eq!(j["error"]["type"], "invalid_request_error", "{j}");
    assert_eq!(j["error"]["code"], "incomplete_model", "{j}");
    assert_eq!(j["error"]["param"], "model", "{j}");
    body["model"] = json!("toy-broken");
    let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 500, "{j}");
}

/// A cross-origin page can POST `text/plain` without a preflight; only `application/json` (with
/// parameters) is read.
#[tokio::test]
async fn posts_need_a_json_content_type() {
    let addr = start(config(8192), None).await;
    let host = addr.to_string();
    let body = chat("hi", 4).to_string();
    for ct in [
        Some("text/plain"),
        Some("text/plain; charset=utf-8"),
        Some("application/x-www-form-urlencoded"),
        Some("multipart/form-data; boundary=x"),
        Some("application/jsonx"),
        None,
    ] {
        let r = request_with(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body),
            Some(&host),
            ct,
        )
        .await;
        assert_eq!(r.status, 415, "{ct:?}");
        let j = r.json().await;
        assert_eq!(j["error"]["type"], "invalid_request_error", "{j}");
        assert_eq!(j["error"]["code"], "unsupported_media_type", "{j}");
    }
    for ct in [
        "application/json",
        "application/json; charset=utf-8",
        "Application/JSON",
    ] {
        let r = request_with(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body),
            Some(&host),
            Some(ct),
        )
        .await;
        assert_eq!(r.status, 200, "{ct}");
    }
}

/// On a loopback bind only the loopback names may be the `Host`: a page on another name that
/// resolves to 127.0.0.1 (DNS rebinding) is refused.
#[tokio::test]
async fn a_foreign_host_is_refused_on_a_loopback_bind() {
    let addr = start(config(8192), None).await;
    let port = addr.port();
    let body = chat("hi", 4).to_string();
    let foreign = [
        "evil.example".to_string(),
        format!("evil.example:{port}"),
        "localhost.evil.example".into(),
        "127.0.0.1.nip.io".into(),
        "192.168.1.5".into(),
        format!("localhost:{port}x"),
        String::new(),
    ];
    for host in foreign.iter().map(|h| Some(h.as_str())).chain([None]) {
        for (method, path, b) in [
            ("POST", "/v1/chat/completions", Some(body.as_str())),
            ("GET", "/v1/models", None),
        ] {
            let r = request_with(addr, method, path, b, host, Some("application/json")).await;
            assert_eq!(r.status, 403, "{method} {path} with Host {host:?}");
            let j = r.json().await;
            assert_eq!(j["error"]["type"], "invalid_request_error", "{j}");
            assert_eq!(j["error"]["code"], "forbidden_host", "{j}");
        }
    }
    for host in [
        "localhost".to_string(),
        format!("localhost:{port}"),
        "LocalHost".into(),
        "127.0.0.1".into(),
        format!("127.0.0.1:{port}"),
        "[::1]".into(),
        format!("[::1]:{port}"),
    ] {
        let r = request_with(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body),
            Some(&host),
            Some("application/json"),
        )
        .await;
        assert_eq!(r.status, 200, "Host {host}");
    }
}

#[tokio::test]
async fn context_overflow_is_400() {
    let tokens = Arc::new(AtomicUsize::new(0));
    let loads = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let (t, l) = (tokens.clone(), loads.clone());
    let hook: Hook = Arc::new(move |e| match e {
        Event::Tokens { .. } => {
            t.fetch_add(1, Ordering::SeqCst);
        }
        Event::Loaded => l.lock().unwrap().push("loaded"),
        Event::Unloaded => l.lock().unwrap().push("unloaded"),
        _ => {}
    });
    let addr = start(config(64), Some(hook)).await;
    // The prompt alone is longer than the context.
    let (status, j) = post_json(addr, "/v1/chat/completions", &chat(&"a".repeat(100), 4)).await;
    assert_eq!(status, 400);
    assert_eq!(j["error"]["code"], "context_length_exceeded");
    assert_eq!(j["error"]["type"], "invalid_request_error");
    // The prompt fits, the prompt plus max_tokens does not.
    let (status, j) = post_json(addr, "/v1/chat/completions", &chat("hi", 100)).await;
    assert_eq!(status, 400);
    assert_eq!(j["error"]["code"], "context_length_exceeded");
    // A stream request gets an error response, not a stream.
    let mut body = chat("hi", 100);
    body["stream"] = json!(true);
    let r = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&body.to_string()),
    )
    .await;
    assert_eq!(r.status, 400);
    assert_eq!(
        tokens.load(Ordering::SeqCst),
        0,
        "the engine was not touched"
    );
    // On a cold server nothing was loaded for those requests.
    assert!(
        loads.lock().unwrap().is_empty(),
        "{:?}",
        loads.lock().unwrap()
    );
    // A later request works, and loads the engine.
    let (status, j) = post_json(addr, "/v1/chat/completions", &chat("hi", 8)).await;
    assert_eq!(status, 200, "{j}");
    assert!(tokens.load(Ordering::SeqCst) > 0);
    assert_eq!(*loads.lock().unwrap(), ["loaded"]);
    // With toy-a loaded, an overflowing request naming toy-b swaps nothing.
    let mut over = chat("hi", 100);
    over["model"] = json!("toy-b");
    let (status, j) = post_json(addr, "/v1/chat/completions", &over).await;
    assert_eq!(status, 400);
    assert_eq!(j["error"]["code"], "context_length_exceeded");
    assert_eq!(*loads.lock().unwrap(), ["loaded"]);
    // toy-a is still warm: no reload for the next request.
    let (status, _) = post_json(addr, "/v1/chat/completions", &chat("hi", 8)).await;
    assert_eq!(status, 200);
    assert_eq!(*loads.lock().unwrap(), ["loaded"]);
}

/// The text a request streams, content or reasoning.
async fn streamed_text(addr: std::net::SocketAddr, body: &Value, field: &str) -> String {
    let mut body = body.clone();
    body["stream"] = json!(true);
    let events = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&body.to_string()),
    )
    .await
    .events()
    .await;
    events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str::<Value>(e).unwrap())
        .filter_map(|c| c["choices"][0]["delta"][field].as_str().map(str::to_owned))
        .collect()
}

/// A generation that ends on `<`, which the parser holds back in case it is a tag, is not
/// doubled at the end: the whole message equals the streamed deltas, for content and reasoning.
#[tokio::test]
async fn held_back_tail_is_not_duplicated() {
    let addr = start(config(8192), None).await;
    for (model, field) in [("toy-a", "content"), ("toy-think", "reasoning_content")] {
        let mut found = false;
        // The toy's next token depends on the position, so vary the length of the prompt.
        for n in 1..200 {
            let mut body = chat(&"a".repeat(n), 1);
            body["model"] = json!(model);
            if streamed_text(addr, &body, field).await != "<" {
                continue;
            }
            found = true;
            let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
            assert_eq!(status, 200, "{j}");
            assert_eq!(j["choices"][0]["message"][field], "<", "{model}: {j}");
            break;
        }
        assert!(found, "no prompt of {model} ends on `<`");
    }
}

#[tokio::test]
async fn stop_strings_end_the_content() {
    let body = chat("hello world", 40);
    let whole = fresh(&body).await;
    let text = content(&whole);
    assert!(text.len() > 6, "{text:?}");
    let stop = &text[4..6];
    let mut with_stop = body.clone();
    with_stop["stop"] = json!(stop);
    let j = fresh(&with_stop).await;
    assert_eq!(content(&j), &text[..text.find(stop).unwrap()]);
    assert_eq!(j["choices"][0]["finish_reason"], "stop");
}

#[tokio::test(flavor = "multi_thread")]
async fn disconnect_stops_generation() {
    // A prompt whose completion is long enough that there is something to stop.
    let mut found = None;
    for n in 1..100 {
        let body = chat(&"a".repeat(n), 200);
        let j = fresh(&body).await;
        if j["usage"]["completion_tokens"].as_u64().unwrap() >= 50 {
            found = Some((body, j));
            break;
        }
    }
    let (body, want) = found.expect("a prompt that runs 50 tokens");

    // The engine thread holds at its second report until the test has read the first chunk and
    // dropped the connection, then waits for the server to notice that the client is gone.
    let (blocked_tx, mut blocked_rx) = unbounded_channel();
    let (idle_tx, mut idle_rx) = unbounded_channel();
    let (go_tx, go_rx) = channel::<()>();
    let go_rx = Mutex::new(go_rx);
    let calls = AtomicUsize::new(0);
    let hook: Hook = Arc::new(move |e| match e {
        Event::Tokens { total, gone } => {
            if calls.fetch_add(1, Ordering::SeqCst) == 1 {
                blocked_tx.send(total).unwrap();
                go_rx.lock().unwrap().recv().unwrap();
                let end = Instant::now() + deadline();
                while !gone() && Instant::now() < end {
                    std::thread::yield_now();
                }
            }
            let _ = idle_tx.send(total);
        }
        Event::Idle => {
            let _ = idle_tx.send(usize::MAX);
        }
        _ => {}
    });
    let addr = start(config(8192), Some(hook)).await;
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let mut r = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&streamed.to_string()),
    )
    .await;
    loop {
        let e = r.next_event().await.unwrap();
        let c: Value = serde_json::from_str(&e).unwrap();
        if c["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|t| !t.is_empty())
        {
            break;
        }
    }
    let at_block = timeout(deadline(), blocked_rx.recv())
        .await
        .unwrap()
        .unwrap();
    drop(r);
    go_tx.send(()).unwrap();
    // The engine thread is idle again once the round that was running is over.
    let mut last = 0;
    loop {
        let v = timeout(deadline(), idle_rx.recv()).await.unwrap().unwrap();
        if v == usize::MAX {
            break;
        }
        last = v;
    }
    assert!(last <= at_block, "generation went on to {last} tokens");
    assert!(last < 50, "generation ran to the end ({last} tokens)");

    // The next request is the same as on a server that never saw a disconnect.
    let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200);
    assert_eq!(content(&j), content(&want));
    assert_eq!(
        j["usage"]["completion_tokens"],
        want["usage"]["completion_tokens"]
    );
}

/// The handler reports a request as queued before the engine thread can take it, however slow
/// the hook.
#[tokio::test(flavor = "multi_thread")]
async fn enqueued_comes_before_started() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let l = log.clone();
    let hook: Hook = Arc::new(move |e| match e {
        Event::Enqueued => {
            std::thread::sleep(Duration::from_millis(100));
            l.lock().unwrap().push("enqueued");
        }
        Event::Started => l.lock().unwrap().push("started"),
        _ => {}
    });
    let addr = start(config(8192), Some(hook)).await;
    let (status, j) = post_json(addr, "/v1/chat/completions", &chat("hi", 2)).await;
    assert_eq!(status, 200, "{j}");
    assert_eq!(*log.lock().unwrap(), ["enqueued", "started"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_requests_serialize() {
    let (a_body, b_body) = (chat("first request", 40), chat("second one", 40));
    let (a_solo, b_solo) = (fresh(&a_body).await, fresh(&b_body).await);

    let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let (ev_tx, mut ev_rx) = unbounded_channel::<&'static str>();
    let (go_tx, go_rx) = channel::<()>();
    let go_rx = Mutex::new(go_rx);
    let held = AtomicBool::new(false);
    let l = log.clone();
    let hook: Hook = Arc::new(move |e| {
        let name = match e {
            Event::Enqueued => "enqueued",
            Event::Started => "started",
            Event::Idle => "idle",
            Event::Loaded => "loaded",
            Event::Unloaded => "unloaded",
            Event::Stopping => "stopping",
            Event::Tokens { .. } => {
                if !held.swap(true, Ordering::SeqCst) {
                    let _ = ev_tx.send("holding");
                    go_rx.lock().unwrap().recv().unwrap();
                }
                return;
            }
        };
        l.lock().unwrap().push(name);
        let _ = ev_tx.send(name);
    });
    let addr = start(config(8192), Some(hook)).await;

    let a = tokio::spawn(async move { post_json(addr, "/v1/chat/completions", &a_body).await });
    while timeout(deadline(), ev_rx.recv()).await.unwrap().unwrap() != "holding" {}
    // A is in the middle of its generation. B queues behind it.
    let b = tokio::spawn(async move { post_json(addr, "/v1/chat/completions", &b_body).await });
    while timeout(deadline(), ev_rx.recv()).await.unwrap().unwrap() != "enqueued" {}
    go_tx.send(()).unwrap();
    let (a, b) = (a.await.unwrap(), b.await.unwrap());
    assert_eq!((a.0, b.0), (200, 200));
    for (got, solo) in [(&a.1, &a_solo), (&b.1, &b_solo)] {
        assert_eq!(content(got), content(solo));
        assert_eq!(
            got["usage"]["completion_tokens"],
            solo["usage"]["completion_tokens"]
        );
    }
    // The engine thread reports a request idle just after its reply is sent: wait for B's.
    let mut idles = 0;
    while idles < 2 {
        if timeout(deadline(), ev_rx.recv()).await.unwrap().unwrap() == "idle" {
            idles += 1;
        }
    }
    // One at a time: A started and finished before B started.
    assert_eq!(
        *log.lock().unwrap(),
        [
            "enqueued", "started", "loaded", "enqueued", "idle", "started", "idle"
        ]
    );
}

#[tokio::test]
async fn idle_unload_then_reload() {
    let (ev_tx, mut ev_rx) = unbounded_channel::<&'static str>();
    let hook: Hook = Arc::new(move |e| {
        let _ = ev_tx.send(match e {
            Event::Loaded => "loaded",
            Event::Unloaded => "unloaded",
            _ => return,
        });
    });
    let mut cfg = config(8192);
    cfg.idle_unload = Duration::from_millis(200);
    let addr = start(cfg, Some(hook)).await;
    let body = chat("hello world", 16);
    let first = post_json(addr, "/v1/chat/completions", &body).await.1;
    assert_eq!(
        timeout(deadline(), ev_rx.recv()).await.unwrap(),
        Some("loaded")
    );
    // Nothing happens until the timer fires; then the engine is dropped.
    assert_eq!(
        timeout(deadline(), ev_rx.recv()).await.unwrap(),
        Some("unloaded")
    );
    let second = post_json(addr, "/v1/chat/completions", &body).await.1;
    assert_eq!(
        timeout(deadline(), ev_rx.recv()).await.unwrap(),
        Some("loaded")
    );
    assert_eq!(content(&second), content(&first));
}

#[tokio::test]
async fn model_is_chosen_per_request() {
    let (ev_tx, mut ev_rx) = unbounded_channel::<&'static str>();
    let hook: Hook = Arc::new(move |e| {
        let _ = ev_tx.send(match e {
            Event::Loaded => "loaded",
            Event::Unloaded => "unloaded",
            _ => return,
        });
    });
    let addr = start(config(8192), Some(hook)).await;
    let mut body = chat("hello", 4);
    let mut seen = Vec::new();
    for model in ["toy-a", "toy-a", "toy-b", "toy-a"] {
        body["model"] = json!(model);
        let (status, j) = post_json(addr, "/v1/chat/completions", &body).await;
        assert_eq!((status, j["model"].as_str()), (200, Some(model)));
        while let Ok(e) = ev_rx.try_recv() {
            seen.push(e);
        }
    }
    // The same model is not reloaded; another one replaces it.
    assert_eq!(seen, ["loaded", "unloaded", "loaded", "unloaded", "loaded"]);
}

#[tokio::test]
async fn binds_localhost_by_default() {
    let cfg = torsion_server::ServerConfig::default();
    assert_eq!((cfg.host.as_str(), cfg.port), ("127.0.0.1", 8090));
    assert_eq!(cfg.ctx, 32768);
    assert_eq!(cfg.idle_unload, Duration::from_secs(3600));
    let listener = torsion_server::bind(&torsion_server::ServerConfig { port: 0, ..cfg })
        .await
        .unwrap();
    let addr = listener.local_addr().unwrap();
    assert!(addr.ip().is_loopback() && addr.is_ipv4(), "{addr}");
}

/// The order of a streamed tool-call answer: role, content (if any), the call, the finish, the usage, `[DONE]`.
#[tokio::test]
async fn stream_with_tool_call_keeps_chunk_order() {
    let addr = start(config(8192), None).await;
    let tools = read_tool();
    let user = prompt_giving_tool_call(addr, &tools).await;
    let body = json!({"model": "toy-a", "max_tokens": 1, "tools": tools, "stream": true,
                      "stream_options": {"include_usage": true},
                      "messages": [{"role": "user", "content": user}]});
    let r = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&body.to_string()),
    )
    .await;
    let events = r.events().await;
    let kinds: Vec<&str> = events
        .iter()
        .map(|e| {
            if e == "[DONE]" {
                return "done";
            }
            let c: Value = serde_json::from_str(e).unwrap();
            let ch = &c["choices"][0];
            if c["choices"] == json!([]) {
                "usage"
            } else if !ch["finish_reason"].is_null() {
                "finish"
            } else if ch["delta"]["tool_calls"].is_array() {
                "tool_calls"
            } else if ch["delta"]["role"] == "assistant" {
                "role"
            } else {
                "content"
            }
        })
        .collect();
    let mut want = vec!["role"];
    want.extend(kinds.iter().skip(1).take_while(|k| **k == "content"));
    want.extend(["tool_calls", "finish", "usage", "done"]);
    assert_eq!(kinds, want, "{events:?}");
}
