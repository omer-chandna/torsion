//! OpenAI- and Anthropic-compatible server for Torsion.
//!
//! `GET /v1/models`, `POST /v1/chat/completions`, the OpenAI Responses API (`POST /v1/responses`,
//! `POST /codex/responses`; see `responses.rs`), and the Anthropic Messages API (`POST /v1/messages`,
//! `POST /v1/messages/count_tokens`; see `anthropic.rs`), all served by one engine thread: it owns
//! the engine, the tokenizer and the prefix cache, takes requests off a queue one at a time, loads
//! the model a request names when it first needs it, and drops it after `idle_unload` without
//! requests. The HTTP side never blocks on the engine.
//!
//! Decoding is greedy and speculative; `temperature`, `top_p` and `top_k` are accepted and
//! ignored (ruling R3). So are `response_format` and a `tool_choice` that forces a call: the model
//! may answer in plain text. `n` other than 1 and an empty `messages` are 400s.
//!
//! # Forwarding to Anthropic and OpenAI / ChatGPT (Codex)
//!
//! With [`ServerConfig::upstream`] set and a loopback bind, Messages requests for models this
//! server does not run ([`ModelSource::route`]), and every path it does not serve, are forwarded to
//! the upstream unchanged: headers (less the hop-by-hop ones), body, status and error bodies, with
//! the answer streamed back as it arrives. This is how Claude Code's own conversation reaches
//! Anthropic while its `torsion-coder` subagent runs here. Forwarded traffic is never logged or
//! kept, and its bodies have no size limit. `GET /v1/models` with an `anthropic-version` header
//! lists the local models, then the upstream's. Chat Completions is never forwarded.
//!
//! Independently, with [`ServerConfig::codex_upstream`] set and a loopback bind, `/codex/*` routes
//! Codex traffic: `POST /codex/responses` runs local models through `responses.rs` and forwards
//! non-local models to `{codex_upstream}/responses` unchanged (metered under [`Agent::Codex`]),
//! `GET /codex/models` passes a ChatGPT catalog from `{codex_upstream}/models` through unchanged
//! (local models go ahead of an OpenAI list), and any other `/codex/<path>` forwards to
//! `{codex_upstream}/<path>`. Claude Code and Codex can both be connected to one `torsion serve`
//! instance without route collisions.
//!
//! # Web pages
//!
//! A page open in the user's browser can send requests to a server on this machine. POST bodies
//! must be declared `Content-Type: application/json`, which a cross-origin page cannot send without
//! a CORS preflight (the server answers none), else 415. A server bound to a loopback address also
//! answers only requests whose `Host` is `localhost`, `127.0.0.1` or `[::1]` (any port), else 403:
//! a page on a name that resolves to 127.0.0.1 (DNS rebinding) sends its own name.
//!
//! # Special tokens in user text
//!
//! The tokenizer parses special tokens everywhere, as llama.cpp and qwen-coder-kernel do: user or
//! tool text that contains `<|im_start|>` becomes the control token, not plain text. The prompt ids
//! must match those references, so this is kept on purpose. The request body is limited to 2 MiB
//! (byte-pair merging is quadratic in the length of one pre-token word).

mod anthropic;
mod app;
mod model;
mod openai;
pub mod parse;
pub mod placement;
mod proxy;
mod render;
mod responses;
pub mod settings;
mod usage;

pub use app::{AppState, bind, is_loopback_host, router, serve, serve_listener, serve_until};
pub use model::{
    Event, Hook, KvMode, ModelSource, ModelSpec, Route, ServeError, ServerConfig, Unusable,
};
pub use usage::{Agent, Record, Served};
