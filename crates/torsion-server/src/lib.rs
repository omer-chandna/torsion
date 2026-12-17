//! OpenAI- and Anthropic-compatible server for Torsion.
//!
//! `GET /v1/models`, `POST /v1/chat/completions` (streaming and not, with tools) and the Anthropic Messages API
//! (`POST /v1/messages`, `POST /v1/messages/count_tokens`; see `anthropic.rs`), served by one
//! engine thread: it owns the engine, the tokenizer and the prefix cache, takes requests off a
//! queue one at a time, loads the model a request names when it first needs it, and drops it
//! after `idle_unload` without requests. The HTTP side never blocks on the engine.
//!
//! Decoding is greedy and speculative; `temperature`, `top_p` and `top_k` are accepted and
//! ignored (ruling R3). So are `response_format` and a `tool_choice` that forces a call: the model
//! may answer in plain text. `n` other than 1 and an empty `messages` are 400s.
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
mod render;

pub use app::{AppState, bind, is_loopback_host, router, serve, serve_listener, serve_until};
pub use model::{Event, Hook, KvMode, ModelSource, ModelSpec, ServeError, ServerConfig, Unusable};
