//! The HTTP side: the router and its handlers. Nothing here blocks on the engine.

use std::convert::Infallible;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc::unbounded_channel;
use tokio_stream::StreamExt;

use crate::anthropic::{AnthropicError, SseState, message_json, to_chat};
use crate::model::{Event, Hook, Job, ModelSource, Msg, Route, ServeError, ServerConfig, spawn};
use crate::openai::{ApiError, ChatRequest, openai_render};
use crate::proxy::{Meter, Upstream};
use crate::render::MsgStream;
use crate::responses::{self, ResponsesError};
use crate::usage::{Agent, UsageLog};

/// Largest request body served here (forwarded bodies have no limit). It bounds the length of one word, not the work: merging a word is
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
    models_timeout: Duration,
    hook: Hook,
    /// Bound to a loopback address: requests must name a loopback host (see [`guard`]).
    loopback: bool,
    /// Where requests for other models go; used only on a loopback bind (see [`AppState::forwarding`]).
    upstream: Option<Arc<Upstream>>,
    /// Background JSONL usage logger (no-op when disabled).
    usage: UsageLog,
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
        let upstream = match &cfg.upstream {
            Some(base) => Some(Arc::new(Upstream::new(base)?)),
            None => None,
        };
        let usage = UsageLog::open(cfg.usage_log.clone());
        let stopping = Arc::new(AtomicBool::new(false));
        let (queue, engine) = spawn(
            cfg,
            source.clone(),
            hook.clone(),
            stopping.clone(),
            usage.clone(),
        )?;
        Ok(Self {
            queue,
            source,
            ctx: cfg.ctx,
            ping_every: cfg.ping_every,
            models_timeout: cfg.models_timeout,
            hook,
            loopback: is_loopback_host(&cfg.host),
            upstream,
            usage,
            stopping,
            engine: Arc::new(Mutex::new(Some(engine))),
        })
    }

    /// The upstream to forward to: only on a loopback bind, where no other machine can reach this
    /// server and spend the user's Anthropic login.
    fn forwarding(&self) -> Option<&Upstream> {
        self.upstream.as_deref().filter(|_| self.loopback)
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
        .route("/v1/responses", post(responses_local))
        .route("/responses", post(responses_local))
        // Forwarded bodies have no size limit; `routed` applies it to the ones served here.
        .route(
            "/v1/messages",
            post(messages).layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/messages",
            post(messages).layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/v1/messages/count_tokens",
            post(count_tokens).layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/messages/count_tokens",
            post(count_tokens).layer(DefaultBodyLimit::disable()),
        )
        .fallback(fallback)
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

fn is_messages_path(path: &str) -> bool {
    matches!(
        path,
        "/v1/messages" | "/messages" | "/v1/messages/count_tokens" | "/messages/count_tokens"
    )
}

fn guard_error(path: &str, err: ApiError) -> Response {
    if is_messages_path(path) {
        AnthropicError::from(err).into_response()
    } else {
        err.into_response()
    }
}

/// Keeps web pages out. A page in the user's browser can send requests here: a `text/plain`
/// POST needs no CORS preflight, so only JSON bodies are read; and a page on a name that
/// resolves to 127.0.0.1 (DNS rebinding) shows its own name in `Host`, so a server bound to a
/// loopback address answers only requests addressed to a loopback name.
async fn guard(State(s): State<AppState>, req: Request, next: Next) -> Response {
    let path = req.uri().path();
    if s.loopback && !addressed_to_loopback(&req) {
        return guard_error(
            path,
            ApiError::forbidden_host(
                "this server listens on a loopback address and answers only requests addressed to \
                 localhost, 127.0.0.1 or [::1]",
            ),
        );
    }
    if req.method() == Method::POST && !declared_json(req.headers()) {
        return guard_error(
            path,
            ApiError::unsupported_media_type(
                "the request body must be JSON, sent with `Content-Type: application/json`",
            ),
        );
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
        let forwarding = match (state.forwarding(), &state.upstream) {
            (Some(u), _) => format!(", forwarding other models to {}", u.base()),
            (None, Some(u)) => format!(
                "; not forwarding other models to {}: the server is not on a loopback address",
                u.base()
            ),
            (None, None) => String::new(),
        };
        eprintln!("[serve] OpenAI-compatible API on http://{addr}/v1{forwarding}");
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

fn not_found() -> ApiError {
    let mut e = ApiError::invalid("not found");
    e.status = StatusCode::NOT_FOUND;
    e
}

/// Paths this server does not serve: forwarded when forwarding is on, else a 404.
async fn fallback(State(s): State<AppState>, req: Request) -> Response {
    let Some(up) = s.forwarding() else {
        return not_found().into_response();
    };
    let (parts, body) = req.into_parts();
    let body = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(b) => b,
        Err(e) => return AnthropicError::invalid(e.to_string()).into_response(),
    };
    up.forward(
        parts.method,
        path_and_query(&parts.uri),
        &parts.headers,
        body,
        None,
    )
    .await
}

fn path_and_query(uri: &Uri) -> &str {
    uri.path_and_query().map_or("/", |p| p.as_str())
}

async fn models(State(s): State<AppState>, uri: Uri, headers: HeaderMap) -> Response {
    let source = s.source.clone();
    let names = tokio::task::spawn_blocking(move || source.list())
        .await
        .unwrap_or_default();
    if let Some(up) = s.forwarding()
        && headers.contains_key("anthropic-version")
    {
        return anthropic_models(up, &names, &uri, &headers, s.models_timeout).await;
    }
    let data: Vec<_> = names
        .iter()
        .map(|n| json!({"id": n, "object": "model", "created": 0, "owned_by": "torsion", "context_length": s.ctx}))
        .collect();
    axum::Json(json!({"object": "list", "data": data})).into_response()
}

fn is_paginated(uri: &Uri) -> bool {
    uri.query().is_some_and(|q| {
        q.split('&')
            .any(|p| p.starts_with("after_id=") || p.starts_with("before_id="))
    })
}

/// The Anthropic model list Claude Code asks for: the local models first (on page 1), then the
/// upstream's (fetched with the client's own headers). If the upstream fails or times out, the
/// local models alone.
async fn anthropic_models(
    up: &Upstream,
    names: &[String],
    uri: &Uri,
    headers: &HeaderMap,
    limit: Duration,
) -> Response {
    let mut data: Vec<Value> = if is_paginated(uri) {
        Vec::new()
    } else {
        names
            .iter()
            .map(|n| json!({"type": "model", "id": n, "display_name": n, "created_at": "1970-01-01T00:00:00Z"}))
            .collect()
    };
    let mut has_more = false;
    // This answer is read here, and the client has no decompression: ask for it plain.
    let mut h = headers.clone();
    h.remove(header::ACCEPT_ENCODING);
    let fetch = async {
        let r = up
            .send(Method::GET, path_and_query(uri), &h, Bytes::new())
            .await
            .ok()?;
        if !r.status().is_success() {
            return None;
        }
        let bytes = r.bytes().await.ok()?;
        serde_json::from_slice::<Value>(&bytes).ok()
    };
    if let Ok(Some(v)) = tokio::time::timeout(limit, fetch).await
        && let Some(theirs) = v["data"].as_array()
    {
        data.extend(theirs.iter().cloned());
        has_more = v["has_more"].as_bool().unwrap_or(false);
    }
    let first = data.first().map(|m| m["id"].clone()).unwrap_or(Value::Null);
    let last = data.last().map(|m| m["id"].clone()).unwrap_or(Value::Null);
    axum::Json(json!({"data": data, "has_more": has_more, "first_id": first, "last_id": last}))
        .into_response()
}

/// Which coding agent sent a Chat Completions request: `X-Torsion-Agent: opencode` (written by
/// `torsion connect opencode`), else a `User-Agent` naming OpenCode (for hand-edited setups), else
/// `Other`.
fn chat_agent(headers: &HeaderMap) -> Agent {
    let explicit = headers.get_all("x-torsion-agent").iter().any(|v| {
        v.to_str()
            .is_ok_and(|s| s.trim().eq_ignore_ascii_case("opencode"))
    });
    if explicit {
        return Agent::Opencode;
    }
    let ua = headers.get_all(header::USER_AGENT).iter().any(|v| {
        v.to_str()
            .is_ok_and(|s| s.to_ascii_lowercase().contains("opencode"))
    });
    if ua { Agent::Opencode } else { Agent::Other }
}

async fn chat(
    State(s): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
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
    let mut req: ChatRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return ApiError::invalid(format!("bad JSON: {e}")).into_response(),
    };
    if let Err(e) = req.check() {
        return e.into_response();
    }
    req.agent = chat_agent(&headers);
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

/// A Messages request whose model is served here, or the response already given: forwarded, or
/// refused. Reads only `model` from the body.
async fn routed(
    s: &AppState,
    method: Method,
    uri: &Uri,
    headers: &HeaderMap,
    body: Body,
    meter: bool,
) -> Result<Bytes, Response> {
    #[derive(Deserialize)]
    struct Pick {
        model: Option<String>,
    }
    let limit = if s.forwarding().is_some() {
        usize::MAX
    } else {
        if headers
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<usize>().ok())
            .is_some_and(|n| n > BODY_LIMIT)
        {
            return Err(AnthropicError::from(ApiError::too_large(format!(
                "the request body is over the {BODY_LIMIT_TEXT} limit"
            )))
            .into_response());
        }
        BODY_LIMIT
    };
    let body = match axum::body::to_bytes(body, limit).await {
        Ok(b) => b,
        Err(e) if limit == BODY_LIMIT && e.to_string().contains("length limit exceeded") => {
            return Err(AnthropicError::from(ApiError::too_large(format!(
                "the request body is over the {BODY_LIMIT_TEXT} limit"
            )))
            .into_response());
        }
        Err(e) => return Err(AnthropicError::invalid(e.to_string()).into_response()),
    };
    let pick: Pick = serde_json::from_slice(&body)
        .map_err(|e| AnthropicError::invalid(format!("bad JSON: {e}")).into_response())?;
    let Some(model) = pick.model else {
        return local_body(body);
    };
    let source = s.source.clone();
    let name = model.clone();
    let route = tokio::task::spawn_blocking(move || source.route(&name))
        .await
        .unwrap_or(Route::Local);
    match (route, &s.upstream, s.forwarding()) {
        (Route::Local, _, _) => local_body(body),
        (Route::Upstream, _, Some(up)) => {
            let m = meter.then(|| Meter {
                agent: Agent::ClaudeCode,
                model,
                log: s.usage.clone(),
            });
            Err(up
                .forward(method, path_and_query(uri), headers, body, m)
                .await)
        }
        (Route::Upstream, Some(_), None) => Err(AnthropicError {
            status: StatusCode::FORBIDDEN,
            kind: "permission_error",
            message: "forwarding to Anthropic is off because torsion serve is not on a loopback \
                      address"
                .into(),
        }
        .into_response()),
        (Route::Upstream, None, _) => Err(AnthropicError {
            status: StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: format!(
                "`{model}` is not a model torsion serve runs, and forwarding to Anthropic is off: \
                 run `torsion connect claude-code`, then restart `torsion serve`"
            ),
        }
        .into_response()),
    }
}

fn local_body(body: Bytes) -> Result<Bytes, Response> {
    if body.len() > BODY_LIMIT {
        return Err(AnthropicError::from(ApiError::too_large(format!(
            "the request body is over the {BODY_LIMIT_TEXT} limit"
        )))
        .into_response());
    }
    Ok(body)
}

/// A Messages request off the wire, translated and checked, or the Anthropic error to answer with.
fn messages_request(body: &[u8]) -> Result<ChatRequest, AnthropicError> {
    let v: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| AnthropicError::invalid(format!("bad JSON: {e}")))?;
    let mut req = to_chat(&v)?;
    req.check()?;
    req.agent = Agent::ClaudeCode;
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

async fn messages(
    State(s): State<AppState>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let body = match routed(&s, method, &uri, &headers, body, true).await {
        Ok(b) => b,
        Err(r) => return r,
    };
    let req = match messages_request(&body) {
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

async fn count_tokens(
    State(s): State<AppState>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let body = match routed(&s, method, &uri, &headers, body, false).await {
        Ok(b) => b,
        Err(r) => return r,
    };
    let mut req = match messages_request(&body) {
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

fn responses_agent(headers: &HeaderMap) -> Agent {
    let explicit = headers.get_all("x-torsion-agent").iter().any(|v| {
        v.to_str()
            .is_ok_and(|s| s.trim().eq_ignore_ascii_case("codex"))
    });
    if explicit {
        return Agent::Codex;
    }
    let ua = headers.get_all(header::USER_AGENT).iter().any(|v| {
        v.to_str()
            .is_ok_and(|s| s.to_ascii_lowercase().contains("codex"))
    });
    if ua { Agent::Codex } else { Agent::Other }
}

async fn responses_local(
    State(s): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let body = match body {
        Ok(b) => b,
        Err(e) if e.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE => {
            return ResponsesError::from(ApiError::too_large(format!(
                "the request body is over the {BODY_LIMIT_TEXT} limit"
            )))
            .into_response();
        }
        Err(e) => return ResponsesError::invalid(e.body_text()).into_response(),
    };
    serve_responses_local(&s, &body, responses_agent(&headers)).await
}

async fn serve_responses_local(s: &AppState, body: &[u8], agent: Agent) -> Response {
    let (req, stream) = match responses::to_chat(body, agent) {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    let mut rx = match enqueue(s, req) {
        Ok(rx) => rx,
        Err(e) => return ResponsesError::from(e).into_response(),
    };
    if stream {
        let first = match tokio::time::timeout(s.ping_every, rx.recv()).await {
            Ok(Some(Msg::Fail(e))) => return ResponsesError::from(e).into_response(),
            Ok(Some(m)) => Some(m),
            Ok(None) => {
                return ResponsesError::from(ApiError::server("the request was dropped"))
                    .into_response();
            }
            Err(_) => None,
        };
        let mut state = responses::SseState::new();
        let events = MsgStream::new(first, rx, move |m| state.on(m))
            .with_ping(s.ping_every, || responses::SseFrame::Keepalive)
            .map(|frame| {
                let ev = match frame {
                    responses::SseFrame::Event(name, data) => {
                        SseEvent::default().event(name).data(data.to_string())
                    }
                    responses::SseFrame::Keepalive => SseEvent::default().comment("keepalive"),
                };
                Ok::<_, Infallible>(ev)
            });
        return Sse::new(events).into_response();
    }
    loop {
        match rx.recv().await {
            Some(Msg::Done(c)) => return axum::Json(responses::response_json(&c)).into_response(),
            Some(Msg::Fail(e)) => return ResponsesError::from(e).into_response(),
            Some(_) => {}
            None => {
                return ResponsesError::from(ApiError::server("the request was dropped"))
                    .into_response();
            }
        }
    }
}
