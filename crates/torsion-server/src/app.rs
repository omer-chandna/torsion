//! The HTTP side: the router and its handlers. Nothing here blocks on the engine.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::mpsc::Sender;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::mpsc::unbounded_channel;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::model::{Event, Hook, Job, ModelSource, Msg, ServeError, ServerConfig, spawn};
use crate::openai::{ApiError, ChatRequest};

/// Largest request body. Tokenizing is quadratic in the length of one word, so this is also what
/// bounds the work a request can cause.
const BODY_LIMIT: usize = 2 * 1024 * 1024;

/// What the handlers share: the queue to the engine thread and the model source.
#[derive(Clone)]
pub struct AppState {
    queue: Sender<Job>,
    source: Arc<dyn ModelSource>,
    ctx: usize,
    hook: Hook,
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
        Ok(Self {
            queue: spawn(cfg, source.clone(), hook.clone())?,
            source,
            ctx: cfg.ctx,
            hook,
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
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(BODY_LIMIT))
        .with_state(state)
}

/// Binds `cfg.host:cfg.port`.
pub async fn bind(cfg: &ServerConfig) -> Result<TcpListener, ServeError> {
    let addr = (cfg.host.as_str(), cfg.port);
    TcpListener::bind(addr)
        .await
        .map_err(|e| ServeError::Bind(format!("cannot listen on {}:{}: {e}", cfg.host, cfg.port)))
}

/// Serves on an already bound listener until Ctrl-C.
pub async fn serve_listener(
    listener: TcpListener,
    cfg: ServerConfig,
    source: Arc<dyn ModelSource>,
) -> Result<(), ServeError> {
    let app = router(AppState::new(&cfg, source)?);
    if let Ok(addr) = listener.local_addr() {
        eprintln!("[serve] OpenAI-compatible API on http://{addr}/v1");
    }
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .map_err(|e| ServeError::Bind(format!("server error: {e}")))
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

async fn chat(State(s): State<AppState>, body: Bytes) -> Response {
    let req: ChatRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return ApiError::invalid(format!("bad JSON: {e}")).into_response(),
    };
    let stream = req.stream.unwrap_or(false);
    let (tx, mut rx) = unbounded_channel();
    if s.queue.send(Job { req, tx }).is_err() {
        return ApiError::server("the engine thread is not running").into_response();
    }
    (s.hook)(Event::Enqueued);
    // Dropping `rx` (the client left) is how the engine thread learns to stop.
    if stream {
        let first = match rx.recv().await {
            Some(Msg::Fail(e)) => return e.into_response(),
            Some(m) => m,
            None => return ApiError::server("the request was dropped").into_response(),
        };
        let events = tokio_stream::once(first)
            .chain(UnboundedReceiverStream::new(rx))
            .filter_map(|m| match m {
                Msg::Data(d) => Some(Ok::<_, Infallible>(SseEvent::default().data(d))),
                _ => None,
            });
        return Sse::new(events).into_response();
    }
    loop {
        match rx.recv().await {
            Some(Msg::Final(c)) => return axum::Json(c.to_json()).into_response(),
            Some(Msg::Fail(e)) => return e.into_response(),
            Some(Msg::Data(_)) => {}
            None => return ApiError::server("the request was dropped").into_response(),
        }
    }
}
