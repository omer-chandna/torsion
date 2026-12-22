//! The Anthropic Messages front door for local models: requests are translated into the internal
//! [`ChatRequest`] (the shape the template and the engine thread take), and the engine's output back into
//! Messages responses and errors.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::model::Msg;
use crate::openai::{ApiError, ChatRequest, Completion, fold_system};
use crate::render::Rendered;

/// Output tokens a Messages request must leave room for; past it the prompt is too long.
pub(crate) const OUTPUT_FLOOR: usize = 1024;

/// An Anthropic error: `{"type": "error", "error": {"type", "message"}}`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AnthropicError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub message: String,
}

impl AnthropicError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: message.into(),
        }
    }

    pub fn body(&self) -> Value {
        json!({"type": "error", "error": {"type": self.kind, "message": self.message}})
    }
}

impl From<ApiError> for AnthropicError {
    fn from(e: ApiError) -> Self {
        let (status, kind) = match e.status.as_u16() {
            400 | 415 => (e.status, "invalid_request_error"),
            403 => (e.status, "permission_error"),
            404 => (e.status, "not_found_error"),
            413 => (e.status, "request_too_large"),
            // Anthropic's "overloaded": Claude Code retries it.
            503 => (
                StatusCode::from_u16(529).expect("529 is a valid status"),
                "overloaded_error",
            ),
            _ => (StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
        };
        Self {
            status,
            kind,
            message: e.message,
        }
    }
}

impl IntoResponse for AnthropicError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

/// A Messages request as the internal chat request (spec §5.4). Fields it does not use (`thinking`, `metadata`,
/// `temperature`, `cache_control`, ...) are ignored.
pub(crate) fn to_chat(body: &Value) -> Result<ChatRequest, AnthropicError> {
    let turns = body
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| AnthropicError::invalid("`messages` must be a non-empty array"))?;
    let mut messages = Vec::new();
    let system = match body.get("system") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter(|b| b["type"] == "text")
            .filter_map(|b| b["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => String::new(),
    };
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    for turn in turns {
        match turn["role"].as_str() {
            Some("assistant") => messages.push(assistant(&turn["content"])),
            Some("user") => user(&turn["content"], &mut messages),
            Some("system") => {
                messages.push(json!({"role": "system", "content": joined(&turn["content"])}));
            }
            other => {
                return Err(AnthropicError::invalid(format!(
                    "unknown message role {}",
                    other.map_or("(none)".into(), |r| format!("`{r}`"))
                )));
            }
        }
    }
    let tools: Vec<Value> = body
        .get("tools")
        .and_then(Value::as_array)
        .map(|ts| ts.iter().filter_map(function).collect())
        .unwrap_or_default();
    let none = body.pointer("/tool_choice/type").and_then(Value::as_str) == Some("none");
    Ok(ChatRequest {
        model: body.get("model").and_then(Value::as_str).map(str::to_owned),
        messages: fold_system(messages),
        tools: (!tools.is_empty()).then_some(tools),
        tool_choice: none.then(|| json!("none")),
        stream: body.get("stream").and_then(Value::as_bool),
        max_tokens: body.get("max_tokens").and_then(Value::as_u64),
        stop: body.get("stop_sequences").cloned(),
        output_floor: Some(OUTPUT_FLOOR),
        ..ChatRequest::default()
    })
}

/// Text of the blocks a model can read; images and documents are named, thinking is dropped.
fn block_text(b: &Value) -> Option<String> {
    match b["type"].as_str()? {
        "text" => b["text"].as_str().map(str::to_owned),
        "image" => Some("[image omitted]".into()),
        "document" => Some("[document omitted]".into()),
        _ => None,
    }
}

fn joined(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(block_text)
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn assistant(content: &Value) -> Value {
    let calls: Vec<Value> = content
        .as_array()
        .map(|blocks| {
            blocks
                .iter()
                .filter(|b| b["type"] == "tool_use")
                .map(|b| {
                    json!({"id": b["id"], "type": "function",
                           "function": {"name": b["name"], "arguments": b["input"]}})
                })
                .collect()
        })
        .unwrap_or_default();
    let mut m = json!({"role": "assistant", "content": joined(content)});
    if !calls.is_empty() {
        m["tool_calls"] = Value::Array(calls);
    }
    m
}

/// A user turn: its tool results become `tool` messages, its other blocks user text, in their order.
fn user(content: &Value, out: &mut Vec<Value>) {
    let Some(blocks) = content.as_array() else {
        out.push(json!({"role": "user", "content": joined(content)}));
        return;
    };
    let mut text: Vec<String> = Vec::new();
    let flush = |text: &mut Vec<String>, out: &mut Vec<Value>| {
        if !text.is_empty() {
            out.push(json!({"role": "user", "content": text.join("\n")}));
            text.clear();
        }
    };
    for b in blocks {
        if b["type"] == "tool_result" {
            flush(&mut text, out);
            let mut result = joined(&b["content"]);
            if b["is_error"] == true {
                result = format!("Error: {result}");
            }
            out.push(json!({"role": "tool", "tool_call_id": b["tool_use_id"], "content": result}));
        } else if let Some(t) = block_text(b) {
            text.push(t);
        }
    }
    flush(&mut text, out);
}

/// A client tool as an OpenAI function; server tools (no `input_schema`) are dropped.
fn function(tool: &Value) -> Option<Value> {
    let schema = tool.get("input_schema").filter(|s| s.is_object())?;
    let mut f = json!({"name": tool.get("name")?.as_str()?});
    if let Some(d) = tool.get("description") {
        f["description"] = d.clone();
    }
    f["parameters"] = schema.clone();
    Some(json!({"type": "function", "function": f}))
}

/// `msg_` and the engine id's digits.
pub(crate) fn message_id(engine_id: &str) -> String {
    format!(
        "msg_{}",
        engine_id.strip_prefix("chatcmpl-").unwrap_or(engine_id)
    )
}

/// `toolu_` and the parser's call id digits.
pub(crate) fn tool_use_id(call_id: &str) -> String {
    format!("toolu_{}", call_id.strip_prefix("call_").unwrap_or(call_id))
}

pub(crate) fn stop_reason(c: &Completion) -> &'static str {
    match c.finish {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ if c.stop_sequence.is_some() => "stop_sequence",
        _ => "end_turn",
    }
}

/// Anthropic's usage: `input_tokens` excludes what the prefix cache reused.
pub(crate) fn usage(c: &Completion) -> Value {
    json!({
        "input_tokens": c.prompt_tokens.saturating_sub(c.cached_tokens),
        "output_tokens": c.completion_tokens,
        "cache_read_input_tokens": c.cached_tokens,
        "cache_creation_input_tokens": 0,
    })
}

pub(crate) fn tool_use_block(call: &crate::parse::ToolCall) -> Value {
    json!({"type": "tool_use", "id": tool_use_id(&call.id), "name": call.name, "input": call.arguments})
}

/// The non-streaming Messages response for a finished completion. The model's reasoning is not sent.
pub(crate) fn message_json(c: &Completion) -> Value {
    let mut content = Vec::new();
    if !c.content.is_empty() {
        content.push(json!({"type": "text", "text": c.content}));
    }
    content.extend(c.tool_calls.iter().map(tool_use_block));
    json!({
        "id": message_id(&c.id),
        "type": "message",
        "role": "assistant",
        "model": c.model,
        "content": content,
        "stop_reason": stop_reason(c),
        "stop_sequence": c.stop_sequence,
        "usage": usage(c),
    })
}

/// The streaming Messages response as a state machine: each engine message becomes zero or more
/// `(event name, data)` pairs.
pub(crate) struct SseState {
    text_open: bool,
    next_index: usize,
}

impl SseState {
    pub fn new() -> Self {
        Self {
            text_open: false,
            next_index: 0,
        }
    }

    pub fn on(&mut self, m: Msg) -> Rendered<(&'static str, Value)> {
        let mut items = Vec::new();
        let mut end = false;
        match m {
            Msg::Started {
                id,
                model,
                prompt_tokens,
                ..
            } => items.push((
                "message_start",
                json!({"type": "message_start", "message": {
                    "id": message_id(&id), "type": "message", "role": "assistant", "model": model,
                    "content": [], "stop_reason": null, "stop_sequence": null,
                    "usage": {"input_tokens": prompt_tokens, "output_tokens": 0}}}),
            )),
            Msg::Delta(d) => {
                if !d.content.is_empty() {
                    if !self.text_open {
                        items.push((
                            "content_block_start",
                            json!({"type": "content_block_start", "index": 0,
                                   "content_block": {"type": "text", "text": ""}}),
                        ));
                        self.text_open = true;
                        self.next_index = 1;
                    }
                    items.push((
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": 0,
                               "delta": {"type": "text_delta", "text": d.content}}),
                    ));
                }
            }
            Msg::Done(c) => {
                if self.text_open {
                    items.push((
                        "content_block_stop",
                        json!({"type": "content_block_stop", "index": 0}),
                    ));
                }
                for call in &c.tool_calls {
                    let index = self.next_index;
                    self.next_index += 1;
                    let mut block = tool_use_block(call);
                    block["input"] = json!({});
                    items.push((
                        "content_block_start",
                        json!({"type": "content_block_start", "index": index, "content_block": block}),
                    ));
                    items.push((
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": index,
                               "delta": {"type": "input_json_delta", "partial_json": call.arguments_json()}}),
                    ));
                    items.push((
                        "content_block_stop",
                        json!({"type": "content_block_stop", "index": index}),
                    ));
                }
                items.push((
                    "message_delta",
                    json!({"type": "message_delta",
                           "delta": {"stop_reason": stop_reason(&c), "stop_sequence": c.stop_sequence},
                           "usage": usage(&c)}),
                ));
                items.push(("message_stop", json!({"type": "message_stop"})));
                end = true;
            }
            Msg::Fail(e) => {
                items.push(("error", AnthropicError::from(e).body()));
                end = true;
            }
            Msg::Count(_) => {}
        }
        Rendered { items, end }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::ToolCall;

    fn chat(body: Value) -> ChatRequest {
        to_chat(&body).unwrap()
    }

    fn completion(content: &str, calls: Vec<ToolCall>, finish: &'static str) -> Completion {
        Completion {
            id: "chatcmpl-0123456789abcdef01234567".into(),
            created: 0,
            model: "toy-a".into(),
            content: content.into(),
            reasoning: "thought".into(),
            tool_calls: calls,
            finish,
            stop_sequence: None,
            prompt_tokens: 100,
            completion_tokens: 7,
            cached_tokens: 60,
        }
    }

    #[test]
    fn system_string_and_blocks_become_one_system_message() {
        let r =
            chat(json!({"system": "Be brief.", "messages": [{"role": "user", "content": "hi"}]}));
        assert_eq!(
            r.messages,
            vec![
                json!({"role": "system", "content": "Be brief."}),
                json!({"role": "user", "content": "hi"})
            ]
        );
        let r = chat(json!({
            "system": [{"type": "text", "text": "One."}, {"type": "text", "text": "Two.", "cache_control": {}}],
            "messages": [{"role": "user", "content": "hi"}]}));
        assert_eq!(
            r.messages[0],
            json!({"role": "system", "content": "One.\n\nTwo."})
        );
    }

    #[test]
    fn a_mid_conversation_system_message_becomes_a_reminder_in_place() {
        // Claude Code 2.1 sends these to subagents (deferred tools, environment); templates that allow only a
        // leading system message would reject them, so they become user turns where they stood.
        let r = chat(json!({"system": "Be brief.", "messages": [
            {"role": "user", "content": "task"},
            {"role": "system", "content": [{"type": "text", "text": "Deferred tools: Monitor"}]},
            {"role": "assistant", "content": "ok"},
        ]}));
        assert_eq!(
            r.messages,
            vec![
                json!({"role": "system", "content": "Be brief."}),
                json!({"role": "user", "content": "task"}),
                json!({"role": "user", "content": "<system-reminder>\nDeferred tools: Monitor\n</system-reminder>"}),
                json!({"role": "assistant", "content": "ok"}),
            ]
        );
    }

    #[test]
    fn a_leading_system_message_joins_the_system_prompt() {
        let r = chat(json!({"system": "Be brief.", "messages": [
            {"role": "system", "content": "Use tabs."},
            {"role": "user", "content": "task"},
        ]}));
        assert_eq!(
            r.messages,
            vec![
                json!({"role": "system", "content": "Be brief.\n\nUse tabs."}),
                json!({"role": "user", "content": "task"}),
            ]
        );
    }

    #[test]
    fn tool_use_and_tool_result_map_to_tool_calls_and_tool_messages() {
        let r = chat(json!({"messages": [
            {"role": "user", "content": "read a"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "a"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1",
                 "content": [{"type": "text", "text": "x"}, {"type": "image", "source": {}}]},
                {"type": "text", "text": "next"}]}
        ]}));
        assert_eq!(
            r.messages,
            vec![
                json!({"role": "user", "content": "read a"}),
                json!({"role": "assistant", "content": "ok", "tool_calls": [{"id": "toolu_1", "type": "function",
                       "function": {"name": "Read", "arguments": {"file_path": "a"}}}]}),
                json!({"role": "tool", "tool_call_id": "toolu_1", "content": "x\n[image omitted]"}),
                json!({"role": "user", "content": "next"}),
            ]
        );
    }

    #[test]
    fn thinking_blocks_are_dropped_and_images_omitted() {
        let r = chat(json!({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image", "source": {}},
                                         {"type": "document", "source": {}}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "s"},
                                              {"type": "redacted_thinking", "data": "d"},
                                              {"type": "text", "text": "done"}]}
        ]}));
        assert_eq!(
            r.messages,
            vec![
                json!({"role": "user", "content": "see\n[image omitted]\n[document omitted]"}),
                json!({"role": "assistant", "content": "done"}),
            ]
        );
    }

    #[test]
    fn tools_become_functions_and_server_tools_are_dropped() {
        let schema = json!({"type": "object", "properties": {"p": {"type": "string"}}});
        let r = chat(
            json!({"messages": [{"role": "user", "content": "x"}], "tools": [
            {"name": "Read", "description": "Reads.", "input_schema": schema},
            {"type": "web_search_20250305", "name": "web_search"}]}),
        );
        assert_eq!(
            r.tools,
            Some(vec![
                json!({"type": "function", "function": {"name": "Read", "description": "Reads.",
                                                               "parameters": schema}})
            ])
        );
        assert_eq!(r.active_tools().len(), 1);
        let r = chat(
            json!({"messages": [{"role": "user", "content": "x"}], "tool_choice": {"type": "none"},
                            "tools": [{"name": "Read", "input_schema": schema}]}),
        );
        assert!(r.active_tools().is_empty());
    }

    #[test]
    fn max_tokens_stop_sequences_and_ignored_fields() {
        let r = chat(
            json!({"model": "m", "max_tokens": 32000, "stop_sequences": ["END", ""],
            "messages": [{"role": "user", "content": "x"}], "thinking": {"type": "enabled"},
            "metadata": {}, "output_config": {}, "context_management": {}, "temperature": 0.5, "top_k": 3}),
        );
        assert_eq!(r.model.as_deref(), Some("m"));
        assert_eq!(r.max_new(), Some(32000));
        assert_eq!(r.output_floor, Some(OUTPUT_FLOOR));
        assert_eq!(r.stop_strings(), vec!["END".to_string()]);
        assert!(!r.count_only);
        assert!(to_chat(&json!({"messages": []})).is_err());
        assert!(to_chat(&json!({"messages": "no"})).is_err());
    }

    #[test]
    fn claude_code_transcript_translates() {
        let body: Value =
            serde_json::from_str(include_str!("../tests/fixtures/claude_code_coder.json")).unwrap();
        let r = chat(body);
        let roles: Vec<&str> = r
            .messages
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(
            roles,
            [
                "system",
                "user",
                "assistant",
                "tool",
                "assistant",
                "tool",
                "assistant",
                "tool",
                "user"
            ]
        );
        assert_eq!(
            r.messages[0]["content"],
            "You are Claude Code, Anthropic's official CLI for Claude.\n\nImplement exactly the task given."
        );
        assert_eq!(r.messages[2]["content"], "Reading the file.");
        assert_eq!(r.messages[3]["content"], "pub fn parse_ctx(s: &str) {}");
        assert_eq!(r.messages[4]["content"], "");
        assert_eq!(r.messages[4]["tool_calls"][0]["function"]["name"], "Bash");
        assert_eq!(r.messages[5]["content"], "test result: ok\n[image omitted]");
        assert_eq!(r.messages[7]["content"], "Error: error: unused variable");
        assert_eq!(r.messages[8]["content"], "Keep going.");
        assert_eq!(r.tools.as_ref().unwrap().len(), 4);
        assert_eq!(r.max_new(), Some(32000));
    }

    #[test]
    fn errors_map_to_anthropic_types() {
        let map = |status: u16| {
            let mut e = ApiError::invalid("m");
            e.status = StatusCode::from_u16(status).unwrap();
            let a = AnthropicError::from(e);
            (a.status.as_u16(), a.kind)
        };
        assert_eq!(map(400), (400, "invalid_request_error"));
        assert_eq!(map(415), (415, "invalid_request_error"));
        assert_eq!(map(403), (403, "permission_error"));
        assert_eq!(map(404), (404, "not_found_error"));
        assert_eq!(map(413), (413, "request_too_large"));
        assert_eq!(map(503), (529, "overloaded_error"));
        assert_eq!(map(500), (500, "api_error"));
        let a = AnthropicError::from(ApiError::context_length(
            "prompt is too long: 9 tokens > 8 maximum",
        ));
        assert_eq!(
            a.body(),
            json!({"type": "error", "error": {"type": "invalid_request_error",
                                    "message": "prompt is too long: 9 tokens > 8 maximum"}})
        );
    }

    #[test]
    fn message_json_shapes_text_tool_use_and_stop_reasons() {
        let j = message_json(&completion("hello", vec![], "stop"));
        assert_eq!(
            j,
            json!({"id": "msg_0123456789abcdef01234567", "type": "message", "role": "assistant",
                   "model": "toy-a", "content": [{"type": "text", "text": "hello"}],
                   "stop_reason": "end_turn", "stop_sequence": null,
                   "usage": {"input_tokens": 40, "output_tokens": 7, "cache_read_input_tokens": 60,
                             "cache_creation_input_tokens": 0}})
        );
        let call = ToolCall {
            id: "call_abcdefabcdefabcdefabcdef".into(),
            name: "Read".into(),
            arguments: json!({"file_path": "a"}),
        };
        let j = message_json(&completion("", vec![call], "tool_calls"));
        assert_eq!(
            j["content"],
            json!([{"type": "tool_use", "id": "toolu_abcdefabcdefabcdefabcdef", "name": "Read",
                    "input": {"file_path": "a"}}])
        );
        assert_eq!(j["stop_reason"], "tool_use");
        assert_eq!(
            message_json(&completion("x", vec![], "length"))["stop_reason"],
            "max_tokens"
        );
        let mut c = completion("x", vec![], "stop");
        c.stop_sequence = Some("END".into());
        let j = message_json(&c);
        assert_eq!(
            (&j["stop_reason"], &j["stop_sequence"]),
            (&json!("stop_sequence"), &json!("END"))
        );
    }

    fn started() -> Msg {
        Msg::Started {
            id: "chatcmpl-0123456789abcdef01234567".into(),
            created: 0,
            model: "toy-a".into(),
            prompt_tokens: 100,
        }
    }

    fn delta(content: &str, reasoning: &str) -> Msg {
        Msg::Delta(crate::parse::Delta {
            content: content.into(),
            reasoning: reasoning.into(),
            tool_text: String::new(),
        })
    }

    /// Runs `msgs` through a fresh state: the events in order, and whether the last one ended the stream.
    fn run(msgs: Vec<Msg>) -> (Vec<(&'static str, Value)>, bool) {
        let mut st = SseState::new();
        let mut all = Vec::new();
        let mut end = false;
        for m in msgs {
            let r = st.on(m);
            all.extend(r.items);
            end = r.end;
        }
        (all, end)
    }

    fn names(events: &[(&'static str, Value)]) -> Vec<&'static str> {
        events.iter().map(|(n, _)| *n).collect()
    }

    #[test]
    fn sse_text_only_sequence() {
        let (ev, end) = run(vec![
            started(),
            delta("he", ""),
            delta("llo", ""),
            Msg::Done(Box::new(completion("hello", vec![], "stop"))),
        ]);
        assert!(end);
        assert_eq!(
            names(&ev),
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        for (name, data) in &ev {
            assert_eq!(data["type"], *name);
        }
        assert_eq!(
            ev[0].1["message"],
            json!({"id": "msg_0123456789abcdef01234567", "type": "message", "role": "assistant",
                   "model": "toy-a", "content": [], "stop_reason": null, "stop_sequence": null,
                   "usage": {"input_tokens": 100, "output_tokens": 0}})
        );
        assert_eq!(ev[1].1["index"], 0);
        assert_eq!(
            ev[1].1["content_block"],
            json!({"type": "text", "text": ""})
        );
        assert_eq!(
            ev[2].1["delta"],
            json!({"type": "text_delta", "text": "he"})
        );
        assert_eq!(ev[4].1["index"], 0);
        assert_eq!(
            ev[5].1["delta"],
            json!({"stop_reason": "end_turn", "stop_sequence": null})
        );
        assert_eq!(ev[5].1["usage"]["output_tokens"], 7);
        assert_eq!(ev[5].1["usage"]["cache_read_input_tokens"], 60);
    }

    #[test]
    fn sse_tool_use_after_text() {
        let call = ToolCall {
            id: "call_abcdefabcdefabcdefabcdef".into(),
            name: "Read".into(),
            arguments: json!({"file_path": "a"}),
        };
        let (ev, _) = run(vec![
            started(),
            delta("ok", ""),
            Msg::Done(Box::new(completion("ok", vec![call], "tool_calls"))),
        ]);
        assert_eq!(
            names(&ev),
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(ev[4].1["index"], 1);
        assert_eq!(
            ev[4].1["content_block"],
            json!({"type": "tool_use", "id": "toolu_abcdefabcdefabcdefabcdef", "name": "Read", "input": {}})
        );
        assert_eq!(
            ev[5].1["delta"],
            json!({"type": "input_json_delta", "partial_json": "{\"file_path\":\"a\"}"})
        );
        assert_eq!(ev[6].1["index"], 1);
        assert_eq!(ev[7].1["delta"]["stop_reason"], "tool_use");
    }

    #[test]
    fn sse_reasoning_only_opens_no_block() {
        let (ev, _) = run(vec![
            started(),
            delta("", "thinking"),
            Msg::Done(Box::new(completion("", vec![], "length"))),
        ]);
        assert_eq!(
            names(&ev),
            ["message_start", "message_delta", "message_stop"]
        );
        assert_eq!(ev[1].1["delta"]["stop_reason"], "max_tokens");
    }

    #[test]
    fn sse_fail_after_start_is_an_error_event() {
        let (ev, end) = run(vec![started(), Msg::Fail(ApiError::server("boom"))]);
        assert!(end);
        assert_eq!(names(&ev), ["message_start", "error"]);
        assert_eq!(
            ev[1].1,
            json!({"type": "error", "error": {"type": "api_error", "message": "boom"}})
        );
    }
}
