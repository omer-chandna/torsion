//! OpenAI wire types: the chat request, the response and stream chunks, and the error object.

use std::hash::{BuildHasher, Hasher, RandomState};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::model::Msg;
use crate::parse::ToolCall;
use crate::render::Rendered;
use crate::usage::Agent;

/// A chat completion request. Unknown fields (`temperature`, ...) are accepted and ignored.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub max_tokens: Option<u64>,
    pub max_completion_tokens: Option<u64>,
    pub stop: Option<Value>,
    /// Choices to generate; only 1 is served.
    pub n: Option<u64>,
    /// Set by the Messages front door: `max_tokens` is clamped to the context the prompt leaves, and the prompt is
    /// refused only when it does not leave this many tokens for output.
    #[serde(skip)]
    pub output_floor: Option<usize>,
    /// Set by `count_tokens`: render and tokenize, answer the count, generate nothing.
    #[serde(skip)]
    pub count_only: bool,
    /// Which coding agent sent the request, for usage accounting.
    #[serde(skip)]
    pub agent: Agent,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct StreamOptions {
    pub include_usage: bool,
}

impl ChatRequest {
    /// The tools the template sees: none when `tool_choice` is `"none"`.
    pub fn active_tools(&self) -> Vec<Value> {
        match self.tool_choice.as_ref().and_then(Value::as_str) {
            Some("none") => Vec::new(),
            _ => self.tools.clone().unwrap_or_default(),
        }
    }

    /// The `stop` strings (a string or an array of strings; anything else is ignored).
    pub fn stop_strings(&self) -> Vec<String> {
        match &self.stop {
            Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
            _ => Vec::new(),
        }
    }

    pub fn max_new(&self) -> Option<u64> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    /// What the request asks that the server cannot do, before it is queued.
    pub fn check(&self) -> Result<(), ApiError> {
        if self.messages.is_empty() {
            return Err(ApiError {
                param: Some("messages"),
                ..ApiError::invalid("`messages` must hold at least one message")
            });
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err(ApiError {
                param: Some("n"),
                ..ApiError::invalid("this server returns one choice per request; `n` must be 1")
            });
        }
        Ok(())
    }
}

/// A finished (non-streamed) completion.
#[derive(Debug)]
pub struct Completion {
    pub id: String,
    pub created: u64,
    pub model: String,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish: &'static str,
    /// The stop string that ended generation, if one did.
    pub stop_sequence: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

impl Completion {
    pub fn usage(&self) -> Value {
        json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens},
        })
    }

    pub fn to_json(&self) -> Value {
        let mut msg = json!({
            "role": "assistant",
            "content": if self.content.is_empty() && !self.tool_calls.is_empty() {
                Value::Null
            } else {
                Value::String(self.content.clone())
            },
        });
        if !self.reasoning.is_empty() {
            msg["reasoning_content"] = json!(self.reasoning);
        }
        if !self.tool_calls.is_empty() {
            msg["tool_calls"] = Value::Array(
                self.tool_calls
                    .iter()
                    .map(|c| tool_call_json(c, None))
                    .collect(),
            );
        }
        json!({
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "message": msg, "finish_reason": self.finish}],
            "usage": self.usage(),
        })
    }
}

/// One leading system message for the agent front doors: system messages before the first other turn join it,
/// and a later one becomes a user turn wrapped in `<system-reminder>` where it stood. Agents send system messages
/// mid-conversation (Claude Code's deferred tools and environment, Codex's developer messages), and chat
/// templates that allow a system message only at the start would reject them.
pub(crate) fn fold_system(messages: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len());
    let mut leading: Vec<String> = Vec::new();
    for m in messages {
        if m["role"] != "system" {
            if out.is_empty() && !leading.is_empty() {
                out.push(json!({"role": "system", "content": leading.join("\n\n")}));
            }
            out.push(m);
            continue;
        }
        let text = m["content"].as_str().unwrap_or_default().to_owned();
        if out.is_empty() {
            leading.push(text);
        } else {
            out.push(json!({"role": "user", "content": format!("<system-reminder>\n{text}\n</system-reminder>")}));
        }
    }
    if out.is_empty() && !leading.is_empty() {
        out.push(json!({"role": "system", "content": leading.join("\n\n")}));
    }
    out
}

pub fn tool_call_json(c: &ToolCall, index: Option<usize>) -> Value {
    let mut v = json!({
        "id": c.id,
        "type": "function",
        "function": {"name": c.name, "arguments": c.arguments_json()},
    });
    if let Some(i) = index {
        v["index"] = json!(i);
    }
    v
}

/// One `chat.completion.chunk` as the JSON text of an SSE `data:` line.
pub fn chunk(id: &str, created: u64, model: &str, delta: Value, finish: Option<&str>) -> String {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    })
    .to_string()
}

/// The closing chunk of `stream_options.include_usage`.
pub fn usage_chunk(c: &Completion) -> String {
    json!({
        "id": c.id, "object": "chat.completion.chunk", "created": c.created, "model": c.model,
        "choices": [], "usage": c.usage(),
    })
    .to_string()
}

pub fn new_id() -> String {
    let mut s = String::from("chatcmpl-");
    for _ in 0..2 {
        let h = RandomState::new().build_hasher().finish();
        s.push_str(&format!("{h:016x}")[..12]);
    }
    s
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// An OpenAI error: `{"error": {"message", "type", "param", "code"}}`.
#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
    pub kind: &'static str,
    pub param: Option<&'static str>,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            kind: "invalid_request_error",
            param: None,
            code: None,
        }
    }

    pub fn context_length(message: impl Into<String>) -> Self {
        Self {
            param: Some("messages"),
            code: Some("context_length_exceeded"),
            ..Self::invalid(message)
        }
    }

    pub fn model_not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            param: Some("model"),
            code: Some("model_not_found"),
            ..Self::invalid(message)
        }
    }

    /// 413: a body over the server's limit.
    pub fn too_large(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            code: Some("request_too_large"),
            ..Self::invalid(message)
        }
    }

    /// 415: a POST whose body is not declared as JSON.
    pub fn unsupported_media_type(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            code: Some("unsupported_media_type"),
            ..Self::invalid(message)
        }
    }

    /// 403: a request to a loopback server addressed to another host name.
    pub fn forbidden_host(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            code: Some("forbidden_host"),
            ..Self::invalid(message)
        }
    }

    /// 503: the server is shutting down.
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            ..Self::server(message)
        }
    }

    pub fn server(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
            kind: "server_error",
            param: None,
            code: None,
        }
    }

    pub fn body(&self) -> Value {
        json!({"error": {
            "message": self.message, "type": self.kind, "param": self.param, "code": self.code,
        }})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

/// Renders the engine's messages as Chat Completions stream payloads (the text of each `data:` line): the role
/// chunk on `Started`, a chunk per delta, then the tool-call chunks, the finish chunk, the usage chunk (with
/// `include_usage`) and `[DONE]`. A failure after the start is the error body, then `[DONE]`.
pub(crate) fn openai_render(include_usage: bool) -> impl FnMut(Msg) -> Rendered<String> + Unpin {
    let mut head: Option<(String, u64, String)> = None;
    move |m| {
        let mut items = Vec::new();
        let mut end = false;
        match m {
            Msg::Started {
                id, created, model, ..
            } => {
                items.push(chunk(
                    &id,
                    created,
                    &model,
                    json!({"role": "assistant", "content": ""}),
                    None,
                ));
                head = Some((id, created, model));
            }
            Msg::Delta(d) => {
                if let Some((id, created, model)) = &head {
                    let mut delta = serde_json::Map::new();
                    if !d.reasoning.is_empty() {
                        delta.insert("reasoning_content".into(), json!(d.reasoning));
                    }
                    if !d.content.is_empty() {
                        delta.insert("content".into(), json!(d.content));
                    }
                    if !delta.is_empty() {
                        items.push(chunk(id, *created, model, Value::Object(delta), None));
                    }
                }
            }
            Msg::Done(c) => {
                for (i, call) in c.tool_calls.iter().enumerate() {
                    let delta = json!({"tool_calls": [tool_call_json(call, Some(i))]});
                    items.push(chunk(&c.id, c.created, &c.model, delta, None));
                }
                items.push(chunk(&c.id, c.created, &c.model, json!({}), Some(c.finish)));
                if include_usage {
                    items.push(usage_chunk(&c));
                }
                items.push("[DONE]".into());
                end = true;
            }
            Msg::Fail(e) => {
                items.push(e.body().to_string());
                items.push("[DONE]".into());
                end = true;
            }
            Msg::Count(_) => {}
        }
        Rendered { items, end }
    }
}
