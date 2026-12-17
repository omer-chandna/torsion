//! The HTTP side: the router and its handlers. Nothing here blocks on the engine.

use std::convert::Infallible;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, Method, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::mpsc::unbounded_channel;
use tokio_stream::StreamExt;

use crate::anthropic::{AnthropicError, SseState, message_json, to_chat};
use crate::model::{Event, Hook, Job, ModelSource, Msg, ServeError, ServerConfig, spawn};
use crate::openai::{ApiError, ChatRequest, openai_render};
use crate::render::MsgStream;

/// Largest request body. It bounds the length of one word, not the work: merging a word is
/// quadratic in its length, so a body that is one long word still costs seconds of CPU.
const BODY_LIMIT: usize = 2 * 1024 * 1024;
const BODY_LIMIT_TEXT: &str = "2 MiB";

/// What the handlers share: the queue to the engine thread and the model source.
#[derive(Clone)]
pub struct AppState {
    queue: Sender<Job>,
    source: Arc<dyn ModelSource>,
    ctx: usize,
    ping_every: Duration,
    hook: Hook,
    /// Bound to a loopback address: requests must name a loopback host (see [`guard`]).
    loopback: bool,
    /// Set when shutdown begins: the engine thread stops the request in progress.
    stopping: Arc<AtomicBool>,
    /// The engine thread, joined when the server has shut down.
    engine: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl AppState {
    /// Starts the engine thread. The model loads on the first request.
    pub fn new(cfg: &ServerConfig, source: Arc<dyn ModelSource>) -> Result<Self, ServeError> {
        Self::with_hook(cfg, source, Arc::new(|_| {}))
    }

    #[doc(hidden)]
    pub fn with_hook(
        cfg: &ServerConfig,
        source: Arc<dyn ModelSource>,
        hook: Hook,
    ) -> Result<Self, ServeError> {
        let stopping = Arc::new(AtomicBool::new(false));
        let (queue, engine) = spawn(cfg, source.clone(), hook.clone(), stopping.clone())?;
        Ok(Self {
            queue,
            source,
            ctx: cfg.ctx,
            ping_every: cfg.ping_every,
            hook,
            loopback: is_loopback_host(&cfg.host),
            stopping,
            engine: Arc::new(Mutex::new(Some(engine))),
        })
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(health))
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/chat/completions", post(chat))
        .route("/v1/messages", post(messages))
        .route("/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/messages/count_tokens", post(count_tokens))
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(BODY_LIMIT))
        .layer(middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state)
}

/// Whether `host`, a `--host` value, is a loopback address or `localhost`.
pub fn is_loopback_host(host: &str) -> bool {
    let h = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    h.eq_ignore_ascii_case("localhost")
        || h.parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Whether `authority` (a `Host` header or a request URI's authority) is `localhost`,
/// `127.0.0.1` or `[::1]`, with an optional port.
fn loopback_authority(authority: &str) -> bool {
    let (name, rest) = match authority.find(']') {
        Some(i) if authority.starts_with('[') => authority.split_at(i + 1),
        _ => authority.split_at(authority.find(':').unwrap_or(authority.len())),
    };
    let port = rest.is_empty()
        || rest
            .strip_prefix(':')
            .is_some_and(|p| (1..=5).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_digit()));
    port && (name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1" || name == "[::1]")
}

/// Whether every host the request names (its `Host` headers and its URI's authority, at least
/// one of them) is a loopback one.
fn addressed_to_loopback(req: &Request) -> bool {
    let mut named = false;
    for v in req.headers().get_all(header::HOST) {
        named = true;
        if !v.to_str().is_ok_and(loopback_authority) {
            return false;
        }
    }
    if let Some(a) = req.uri().authority() {
        named = true;
        if !loopback_authority(a.as_str()) {
            return false;
        }
    }
    named
}

/// Whether the body is declared as JSON: one `Content-Type`, `application/json` with any
/// parameters.
fn declared_json(headers: &HeaderMap) -> bool {
    let mut all = headers.get_all(header::CONTENT_TYPE).iter();
    match (all.next(), all.next()) {
        (Some(v), None) => v.to_str().is_ok_and(|v| {
            v.split(';')
                .next()
                .is_some_and(|t| t.trim().eq_ignore_ascii_case("application/json"))
        }),
        _ => false,
    }
}

/// Keeps web pages out. A page in the user's browser can send requests here: a `text/plain`
/// POST needs no CORS preflight, so only JSON bodies are read; and a page on a name that
/// resolves to 127.0.0.1 (DNS rebinding) shows its own name in `Host`, so a server bound to a
/// loopback address answers only requests addressed to a loopback name.
async fn guard(State(s): State<AppState>, req: Request, next: Next) -> Response {
    if s.loopback && !addressed_to_loopback(&req) {
        return ApiError::forbidden_host(
            "this server listens on a loopback address and answers only requests addressed to \
             localhost, 127.0.0.1 or [::1]",
        )
        .into_response();
    }
    if req.method() == Method::POST && !declared_json(req.headers()) {
        return ApiError::unsupported_media_type(
            "the request body must be JSON, sent with `Content-Type: application/json`",
        )
        .into_response();
    }
    next.run(req).await
}

/// Binds `cfg.host:cfg.port`.
pub async fn bind(cfg: &ServerConfig) -> Result<TcpListener, ServeError> {
    let addr = (cfg.host.as_str(), cfg.port);
    TcpListener::bind(addr)
        .await
        .map_err(|e| ServeError::Bind(format!("cannot listen on {}:{}: {e}", cfg.host, cfg.port)))
}

/// How long the shutdown after the first Ctrl-C may take before the process quits anyway.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(10);

/// Serves on an already bound listener until Ctrl-C (see [`serve_until`]). A second Ctrl-C, or a
/// shutdown that takes longer than 10 s, exits the process.
pub async fn serve_listener(
    listener: TcpListener,
    cfg: ServerConfig,
    source: Arc<dyn ModelSource>,
) -> Result<(), ServeError> {
    let state = AppState::new(&cfg, source)?;
    let ctrl_c = || async {
        let _ = tokio::signal::ctrl_c().await;
    };
    serve_until(listener, state, ctrl_c, SHUTDOWN_GRACE, || {
        eprintln!("[serve] quitting without waiting for the engine");
        std::process::exit(130)
    })
    .await
}

/// Serves until `stop()` completes, then shuts down: no new connections, the request in
/// progress ends at its next step (queued ones get a 503), open responses finish, and the engine
/// thread is joined after it drops the model. If `stop()` completes again, or the shutdown takes
/// longer than `grace`, `quit` runs (the CLI's exits the process).
#[doc(hidden)]
pub async fn serve_until<F, Fut>(
    listener: TcpListener,
    state: AppState,
    mut stop: F,
    grace: Duration,
    quit: impl FnOnce() + Send + 'static,
) -> Result<(), ServeError>
where
    F: FnMut() -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    if let Ok(addr) = listener.local_addr() {
        eprintln!("[serve] OpenAI-compatible API on http://{addr}/v1");
    }
    let (stopping, engine, hook) = (
        state.stopping.clone(),
        state.engine.clone(),
        state.hook.clone(),
    );
    // Dropped when this function returns, which tells the watchdog the shutdown finished.
    let (done, finished) = tokio::sync::oneshot::channel::<()>();
    let first = stop();
    let shutdown = async move {
        first.await;
        eprintln!(
            "[serve] shutting down: the request in progress stops at its next step; press \
             Ctrl-C again to quit at once"
        );
        stopping.store(true, Ordering::SeqCst);
        hook(Event::Stopping);
        let again = stop();
        tokio::spawn(async move {
            tokio::select! {
                _ = finished => return,
                _ = again => {}
                _ = tokio::time::sleep(grace) => {}
            }
            quit();
        });
    };
    axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(|e| ServeError::Bind(format!("server error: {e}")))?;
    // Every handler, and with it every sender of the queue, is gone: the engine thread finishes,
    // drops the model and ends.
    let thread = engine.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(t) = thread {
        let _ = tokio::task::spawn_blocking(move || t.join()).await;
    }
    drop(done);
    Ok(())
}

/// Binds and serves.
pub async fn serve(cfg: ServerConfig, source: Arc<dyn ModelSource>) -> Result<(), ServeError> {
    let listener = bind(&cfg).await?;
    serve_listener(listener, cfg, source).await
}

async fn health() -> impl IntoResponse {
    axum::Json(json!({"status": "ok"}))
}

async fn not_found() -> ApiError {
    let mut e = ApiError::invalid("not found");
    e.status = axum::http::StatusCode::NOT_FOUND;
    e
}

async fn models(State(s): State<AppState>) -> Response {
    let source = s.source.clone();
    let names = tokio::task::spawn_blocking(move || source.list())
        .await
        .unwrap_or_default();
    let data: Vec<_> = names
        .iter()
        .map(|n| json!({"id": n, "object": "model", "created": 0, "owned_by": "torsion", "context_length": s.ctx}))
        .collect();
    axum::Json(json!({"object": "list", "data": data})).into_response()
}

async fn chat(State(s): State<AppState>, body: Result<Bytes, BytesRejection>) -> Response {
    let body = match body {
        Ok(b) => b,
        Err(e) if e.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE => {
            return ApiError::too_large(format!(
                "the request body is over the {BODY_LIMIT_TEXT} limit"
            ))
            .into_response();
        }
        Err(e) => return ApiError::invalid(e.body_text()).into_response(),
    };
    let req: ChatRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return ApiError::invalid(format!("bad JSON: {e}")).into_response(),
    };
    if let Err(e) = req.check() {
        return e.into_response();
    }
    let stream = req.stream.unwrap_or(false);
    let s_include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let (tx, mut rx) = unbounded_channel();
    // Before the send: once queued, the engine thread may take the job (and report it started).
    (s.hook)(Event::Enqueued);
    if s.queue.send(Job { req, tx }).is_err() {
        return ApiError::server("the engine thread is not running").into_response();
    }
    // Dropping `rx` (the client left) is how the engine thread learns to stop.
    if stream {
        let first = match rx.recv().await {
            Some(Msg::Fail(e)) => return e.into_response(),
            Some(m) => m,
            None => return ApiError::server("the request was dropped").into_response(),
        };
        let include_usage = s_include_usage;
        let events = MsgStream::new(Some(first), rx, openai_render(include_usage))
            .map(|d| Ok::<_, Infallible>(SseEvent::default().data(d)));
        return Sse::new(events).into_response();
    }
    loop {
        match rx.recv().await {
            Some(Msg::Done(c)) => return axum::Json(c.to_json()).into_response(),
            Some(Msg::Fail(e)) => return e.into_response(),
            Some(_) => {}
            None => return ApiError::server("the request was dropped").into_response(),
        }
    }
}

/// A Messages request off the wire, translated and checked, or the Anthropic error to answer with.
fn messages_request(body: Result<Bytes, BytesRejection>) -> Result<ChatRequest, AnthropicError> {
    let body = match body {
        Ok(b) => b,
        Err(e) if e.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE => {
            return Err(ApiError::too_large(format!(
                "the request body is over the {BODY_LIMIT_TEXT} limit"
            ))
            .into());
        }
        Err(e) => return Err(AnthropicError::invalid(e.body_text())),
    };
    let v: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|e| AnthropicError::invalid(format!("bad JSON: {e}")))?;
    let req = to_chat(&v)?;
    req.check()?;
    Ok(req)
}

/// Queues `req` on the engine thread; the receiver gets its messages.
fn enqueue(
    s: &AppState,
    req: ChatRequest,
) -> Result<tokio::sync::mpsc::UnboundedReceiver<Msg>, ApiError> {
    let (tx, rx) = unbounded_channel();
    // Before the send: once queued, the engine thread may take the job (and report it started).
    (s.hook)(Event::Enqueued);
    s.queue
        .send(Job { req, tx })
        .map_err(|_| ApiError::server("the engine thread is not running"))?;
    Ok(rx)
}

async fn messages(State(s): State<AppState>, body: Result<Bytes, BytesRejection>) -> Response {
    let req = match messages_request(body) {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    let stream = req.stream.unwrap_or(false);
    let mut rx = match enqueue(&s, req) {
        Ok(rx) => rx,
        Err(e) => return AnthropicError::from(e).into_response(),
    };
    if stream {
        // A failure before the first `ping_every` keeps its HTTP status; a request still queued behind
        // another starts its stream so the client gets pings (and any later failure as an `error` event).
        let first = match tokio::time::timeout(s.ping_every, rx.recv()).await {
            Ok(Some(Msg::Fail(e))) => return AnthropicError::from(e).into_response(),
            Ok(Some(m)) => Some(m),
            Ok(None) => {
                return AnthropicError::from(ApiError::server("the request was dropped"))
                    .into_response();
            }
            Err(_) => None,
        };
        let mut state = SseState::new();
        let events = MsgStream::new(first, rx, move |m| state.on(m))
            .with_ping(s.ping_every, || ("ping", json!({"type": "ping"})))
            .map(|(name, data)| {
                Ok::<_, Infallible>(SseEvent::default().event(name).data(data.to_string()))
            });
        return Sse::new(events).into_response();
    }
    loop {
        match rx.recv().await {
            Some(Msg::Done(c)) => return axum::Json(message_json(&c)).into_response(),
            Some(Msg::Fail(e)) => return AnthropicError::from(e).into_response(),
            Some(_) => {}
            None => {
                return AnthropicError::from(ApiError::server("the request was dropped"))
                    .into_response();
            }
        }
    }
}

async fn count_tokens(State(s): State<AppState>, body: Result<Bytes, BytesRejection>) -> Response {
    let mut req = match messages_request(body) {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    req.count_only = true;
    req.stream = Some(false);
    let mut rx = match enqueue(&s, req) {
        Ok(rx) => rx,
        Err(e) => return AnthropicError::from(e).into_response(),
    };
    loop {
        match rx.recv().await {
            Some(Msg::Count(n)) => return axum::Json(json!({"input_tokens": n})).into_response(),
            Some(Msg::Fail(e)) => return AnthropicError::from(e).into_response(),
            Some(_) => {}
            None => {
                return AnthropicError::from(ApiError::server("the request was dropped"))
                    .into_response();
            }
        }
    }
}
