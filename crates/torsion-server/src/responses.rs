//! The OpenAI Responses API front door for local models: requests are translated into the internal
//! [`ChatRequest`] (the shape the chat template and engine thread take), and finished completions
//! back into Responses JSON objects and errors.

use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::anthropic::OUTPUT_FLOOR;
use crate::openai::{ApiError, ChatRequest, Completion};
use crate::usage::Agent;

/// An OpenAI Responses error: `{"error": {"message", "type", "param", "code"}}`.
#[derive(Debug, Clone)]
pub(crate) struct ResponsesError(pub ApiError);

impl ResponsesError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self(ApiError::invalid(message))
    }

    pub fn invalid_param(param: &'static str, message: impl Into<String>) -> Self {
        Self(ApiError {
            param: Some(param),
            ..ApiError::invalid(message)
        })
    }
}

impl From<ApiError> for ResponsesError {
    fn from(mut e: ApiError) -> Self {
        if e.code == Some("context_length_exceeded") && e.param == Some("messages") {
            e.param = Some("input");
        }
        Self(e)
    }
}

impl IntoResponse for ResponsesError {
    fn into_response(self) -> Response {
        self.0.into_response()
    }
}

/// Translates an OpenAI Responses API request body into the internal [`ChatRequest`] and whether
/// the caller requested SSE streaming.
///
/// Unused fields (`reasoning`, `store`, `truncation`, `temperature`, `top_p`, `parallel_tool_calls`,
/// `metadata`, `prompt_cache_key`, `include`, `service_tier`, ...) are accepted and ignored.
pub(crate) fn to_chat(body: &[u8], agent: Agent) -> Result<(ChatRequest, bool), ResponsesError> {
    let v: Value = serde_json::from_slice(body)
        .map_err(|e| ResponsesError::invalid(format!("bad JSON: {e}")))?;
    if !v.is_object() {
        return Err(ResponsesError::invalid(
            "request body must be a JSON object",
        ));
    }
    if v.get("previous_response_id").is_some_and(|p| !p.is_null()) {
        return Err(ResponsesError::invalid_param(
            "previous_response_id",
            "local models do not support `previous_response_id`; send the full conversation in `input` instead",
        ));
    }
    let max_output_tokens = match v.get("max_output_tokens") {
        None | Some(Value::Null) => None,
        Some(n) => match n.as_u64() {
            Some(0) => {
                return Err(ResponsesError::invalid_param(
                    "max_output_tokens",
                    "`max_output_tokens` must be at least 1",
                ));
            }
            Some(k) => Some(k),
            None => {
                return Err(ResponsesError::invalid_param(
                    "max_output_tokens",
                    "`max_output_tokens` must be a positive integer",
                ));
            }
        },
    };

    let mut messages = Vec::new();
    if let Some(inst) = v.get("instructions").and_then(Value::as_str)
        && !inst.is_empty()
    {
        messages.push(json!({"role": "system", "content": inst}));
    }

    match v.get("input") {
        Some(Value::String(s)) => {
            messages.push(json!({"role": "user", "content": s}));
        }
        Some(Value::Array(items)) if !items.is_empty() => {
            for item in items {
                push_input_item(item, &mut messages)?;
            }
        }
        _ => {
            return Err(ResponsesError::invalid_param(
                "input",
                "`input` must be a string or a non-empty array",
            ));
        }
    }

    if messages.is_empty() {
        return Err(ResponsesError::invalid_param(
            "input",
            "`input` must contain at least one message or tool item",
        ));
    }

    let tools: Vec<Value> = v
        .get("tools")
        .and_then(Value::as_array)
        .map(|ts| ts.iter().filter_map(translate_tool).collect())
        .unwrap_or_default();
    let none = v.get("tool_choice").and_then(Value::as_str) == Some("none");
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let req = ChatRequest {
        model: v.get("model").and_then(Value::as_str).map(str::to_owned),
        messages,
        tools: (!tools.is_empty()).then_some(tools),
        tool_choice: none.then(|| json!("none")),
        stream: Some(stream),
        max_tokens: max_output_tokens,
        output_floor: Some(OUTPUT_FLOOR),
        agent,
        ..ChatRequest::default()
    };
    req.check()?;
    Ok((req, stream))
}

fn push_input_item(item: &Value, out: &mut Vec<Value>) -> Result<(), ResponsesError> {
    let kind = item.get("type").and_then(Value::as_str);
    match kind {
        Some("message") | None => {
            let role = match item.get("role").and_then(Value::as_str) {
                Some("developer" | "system") => "system",
                Some("user") => "user",
                Some("assistant") => "assistant",
                other => {
                    return Err(ResponsesError::invalid_param(
                        "input",
                        format!(
                            "unknown message role {}",
                            other.map_or("(none)".into(), |r| format!("`{r}`"))
                        ),
                    ));
                }
            };
            let content = item_content(item.get("content").unwrap_or(&Value::Null));
            out.push(json!({"role": role, "content": content}));
        }
        Some("function_call") => {
            let name = item.get("name").and_then(Value::as_str).ok_or_else(|| {
                ResponsesError::invalid_param("input", "`function_call` missing `name`")
            })?;
            let call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let args = parse_arguments(item.get("arguments"));
            push_assistant_call(out, call_id, name, args);
        }
        Some("custom_tool_call") => {
            let name = item.get("name").and_then(Value::as_str).ok_or_else(|| {
                ResponsesError::invalid_param("input", "`custom_tool_call` missing `name`")
            })?;
            let call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let input = item.get("input").and_then(Value::as_str).unwrap_or("");
            push_assistant_call(out, call_id, name, json!({"input": input}));
        }
        Some("function_call_output" | "custom_tool_call_output") => {
            let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
            let content = item_content(item.get("output").unwrap_or(&Value::Null));
            out.push(json!({"role": "tool", "tool_call_id": call_id, "content": content}));
        }
        // Reasoning items (including encrypted summaries) and hosted server tool items are ignored.
        Some("reasoning") | Some(_) => {}
    }
    Ok(())
}

fn push_assistant_call(out: &mut Vec<Value>, call_id: &str, name: &str, arguments: Value) {
    let call = json!({
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    });
    if let Some(last) = out.last_mut()
        && last["role"] == "assistant"
    {
        if let Some(arr) = last.get_mut("tool_calls").and_then(Value::as_array_mut) {
            arr.push(call);
        } else {
            last["tool_calls"] = Value::Array(vec![call]);
        }
    } else {
        out.push(json!({"role": "assistant", "content": "", "tool_calls": [call]}));
    }
}

fn parse_arguments(raw: Option<&Value>) -> Value {
    match raw {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) => {
            serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
        }
        Some(other) => other.clone(),
    }
}

fn part_text(p: &Value) -> Option<String> {
    match p.get("type").and_then(Value::as_str)? {
        "input_text" | "output_text" | "text" => {
            p.get("text").and_then(Value::as_str).map(str::to_owned)
        }
        "refusal" => p.get("refusal").and_then(Value::as_str).map(str::to_owned),
        "input_image" | "image" => Some("[image omitted]".into()),
        "input_file" | "file" => Some("[file omitted]".into()),
        "input_audio" | "audio" => Some("[audio omitted]".into()),
        _ => None,
    }
}

fn item_content(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(part_text)
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Translates a Responses API tool definition into an OpenAI Chat Completions function tool.
/// Hosted server tools (`web_search`, `file_search`, `code_interpreter`, ...) are dropped.
fn translate_tool(tool: &Value) -> Option<Value> {
    match tool.get("type").and_then(Value::as_str)? {
        "function" => {
            let src = tool
                .get("function")
                .filter(|v| v.is_object())
                .unwrap_or(tool);
            let name = src.get("name")?.as_str()?;
            let mut f = json!({"name": name});
            if let Some(d) = src.get("description") {
                f["description"] = d.clone();
            }
            let params = src
                .get("parameters")
                .filter(|p| p.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            f["parameters"] = params;
            Some(json!({"type": "function", "function": f}))
        }
        "custom" => {
            let name = tool.get("name")?.as_str()?;
            let mut f = json!({"name": name});
            if let Some(d) = tool.get("description") {
                f["description"] = d.clone();
            }
            f["parameters"] = json!({
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
            });
            Some(json!({"type": "function", "function": f}))
        }
        _ => None,
    }
}

/// `resp_` and the engine id's digits.
pub(crate) fn response_id(engine_id: &str) -> String {
    format!(
        "resp_{}",
        engine_id.strip_prefix("chatcmpl-").unwrap_or(engine_id)
    )
}

/// `msg_` and the engine id's digits.
pub(crate) fn message_item_id(engine_id: &str) -> String {
    format!(
        "msg_{}",
        engine_id.strip_prefix("chatcmpl-").unwrap_or(engine_id)
    )
}

/// `fc_` and the call id's digits.
pub(crate) fn fc_item_id(call_id: &str) -> String {
    format!("fc_{}", call_id.strip_prefix("call_").unwrap_or(call_id))
}

/// OpenAI Responses usage: `input_tokens` includes `input_tokens_details.cached_tokens`.
pub(crate) fn usage(c: &Completion) -> Value {
    json!({
        "input_tokens": c.prompt_tokens,
        "input_tokens_details": {
            "cached_tokens": c.cached_tokens,
        },
        "output_tokens": c.completion_tokens,
        "output_tokens_details": {
            "reasoning_tokens": 0,
        },
        "total_tokens": c.prompt_tokens + c.completion_tokens,
    })
}

/// Non-streaming Responses API object for a finished completion. Model `<think>` reasoning is not
/// emitted.
pub(crate) fn response_json(c: &Completion) -> Value {
    let incomplete = c.finish == "length";
    let status = if incomplete {
        "incomplete"
    } else {
        "completed"
    };
    let incomplete_details = if incomplete {
        json!({"reason": "max_output_tokens"})
    } else {
        Value::Null
    };
    let mut output = Vec::new();
    if !c.content.is_empty() {
        output.push(json!({
            "id": message_item_id(&c.id),
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": c.content,
                "annotations": [],
            }],
        }));
    }
    for call in &c.tool_calls {
        output.push(json!({
            "id": fc_item_id(&call.id),
            "type": "function_call",
            "status": "completed",
            "call_id": call.id,
            "name": call.name,
            "arguments": call.arguments_json(),
        }));
    }
    json!({
        "id": response_id(&c.id),
        "object": "response",
        "created_at": c.created,
        "status": status,
        "error": null,
        "incomplete_details": incomplete_details,
        "model": c.model,
        "output": output,
        "usage": usage(c),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::ToolCall;

    fn chat(body: Value) -> (ChatRequest, bool) {
        let bytes = serde_json::to_vec(&body).unwrap();
        to_chat(&bytes, Agent::Codex).unwrap()
    }

    fn completion(content: &str, calls: Vec<ToolCall>, finish: &'static str) -> Completion {
        Completion {
            id: "chatcmpl-0123456789abcdef01234567".into(),
            created: 1700000000,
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
    fn string_input_and_instructions_translate() {
        let (r, stream) = chat(json!({
            "model": "toy-a",
            "instructions": "Be brief.",
            "input": "hello world",
            "max_output_tokens": 512,
            "reasoning": {"effort": "high"},
            "store": false,
            "truncation": "auto",
            "temperature": 0.2,
            "top_p": 0.9,
            "parallel_tool_calls": true,
            "metadata": {"k": "v"},
            "prompt_cache_key": "sess-1",
            "include": ["reasoning.encrypted_content"],
            "service_tier": "default",
        }));
        assert!(!stream);
        assert_eq!(r.model.as_deref(), Some("toy-a"));
        assert_eq!(r.agent, Agent::Codex);
        assert_eq!(r.max_new(), Some(512));
        assert_eq!(r.output_floor, Some(OUTPUT_FLOOR));
        assert_eq!(
            r.messages,
            vec![
                json!({"role": "system", "content": "Be brief."}),
                json!({"role": "user", "content": "hello world"}),
            ]
        );
    }

    #[test]
    fn hosted_server_tools_are_dropped_and_reasoning_items_ignored() {
        let schema = json!({"type": "object", "properties": {"p": {"type": "string"}}});
        let (r, _) = chat(json!({
            "model": "toy-a",
            "tools": [
                {"type": "function", "name": "read_file", "description": "Reads.", "parameters": schema},
                {"type": "custom", "name": "apply_patch", "description": "Patches."},
                {"type": "web_search"},
                {"type": "file_search", "vector_store_ids": ["vs_1"]},
                {"type": "code_interpreter"},
            ],
            "input": [
                {"type": "message", "role": "developer", "content": "Follow style."},
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "inspect"},
                    {"type": "input_image", "image_url": "https://example.invalid/a.png"},
                    {"type": "input_file", "file_id": "f_1"},
                ]},
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "thinking"}]},
                {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]},
            ],
        }));
        assert_eq!(
            r.messages,
            vec![
                json!({"role": "system", "content": "Follow style."}),
                json!({"role": "user", "content": "inspect\n[image omitted]\n[file omitted]"}),
                json!({"role": "assistant", "content": "done"}),
            ]
        );
        let tools = r.tools.as_ref().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(
            tools[0],
            json!({"type": "function", "function": {
                "name": "read_file", "description": "Reads.", "parameters": schema
            }})
        );
        assert_eq!(tools[1]["function"]["name"], "apply_patch");
        assert_eq!(
            tools[1]["function"]["parameters"]["required"],
            json!(["input"])
        );
    }

    #[test]
    fn previous_response_id_is_rejected_clearly() {
        let bytes = serde_json::to_vec(&json!({
            "model": "toy-a",
            "input": "continue",
            "previous_response_id": "resp_123",
        }))
        .unwrap();
        let err = to_chat(&bytes, Agent::Codex).unwrap_err();
        assert_eq!(err.0.status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(err.0.kind, "invalid_request_error");
        assert_eq!(err.0.param, Some("previous_response_id"));
        assert!(err.0.message.contains("previous_response_id"));

        // Explicit null is allowed.
        let bytes = serde_json::to_vec(&json!({
            "model": "toy-a",
            "input": "continue",
            "previous_response_id": null,
        }))
        .unwrap();
        assert!(to_chat(&bytes, Agent::Codex).is_ok());
    }

    #[test]
    fn codex_coder_fixture_translates() {
        let raw = include_bytes!("../tests/fixtures/codex_coder.json");
        let (r, stream) = to_chat(raw, Agent::Codex).unwrap();
        assert!(!stream);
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
                "user",
            ]
        );
        assert_eq!(r.messages[2]["content"], "Reading the file.");
        assert_eq!(
            r.messages[2]["tool_calls"][0]["function"]["name"],
            "read_file"
        );
        assert_eq!(r.messages[3]["content"], "pub fn parse_ctx(s: &str) {}");
        assert_eq!(
            r.messages[4]["tool_calls"][0]["function"]["name"],
            "apply_patch"
        );
        assert_eq!(r.messages[5]["content"], "Success. Updated 1 file.");
        assert_eq!(
            r.messages[6]["tool_calls"][0]["function"]["name"],
            "shell_command"
        );
        assert_eq!(r.messages[7]["content"], "test result: ok\n[image omitted]");
        assert_eq!(r.messages[8]["content"], "Keep going.");
        assert_eq!(r.tools.as_ref().unwrap().len(), 3);
        assert_eq!(r.max_new(), Some(32000));
    }

    #[test]
    fn response_json_shapes_text_tools_incomplete_and_usage() {
        let j = response_json(&completion("hello", vec![], "stop"));
        assert_eq!(j["id"], "resp_0123456789abcdef01234567");
        assert_eq!(j["object"], "response");
        assert_eq!(j["created_at"], 1700000000);
        assert_eq!(j["status"], "completed");
        assert_eq!(j["incomplete_details"], Value::Null);
        assert_eq!(j["model"], "toy-a");
        assert_eq!(
            j["output"],
            json!([{
                "id": "msg_0123456789abcdef01234567",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello", "annotations": []}],
            }])
        );
        assert_eq!(
            j["usage"],
            json!({
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 60},
                "output_tokens": 7,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 107,
            })
        );

        let call = ToolCall {
            id: "call_abcdefabcdefabcdefabcdef".into(),
            name: "read".into(),
            arguments: json!({"filePath": "a"}),
        };
        let j = response_json(&completion("", vec![call], "tool_calls"));
        assert_eq!(j["status"], "completed");
        assert_eq!(
            j["output"],
            json!([{
                "id": "fc_abcdefabcdefabcdefabcdef",
                "type": "function_call",
                "status": "completed",
                "call_id": "call_abcdefabcdefabcdefabcdef",
                "name": "read",
                "arguments": "{\"filePath\":\"a\"}",
            }])
        );

        let j = response_json(&completion("cut", vec![], "length"));
        assert_eq!(j["status"], "incomplete");
        assert_eq!(
            j["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(j["output"][0]["status"], "incomplete");
    }
}
