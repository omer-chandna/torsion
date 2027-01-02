//! The engine thread: model loading, request execution and idle unload.
//!
//! One OS thread owns the engine (it is `Send`, not `Sync`), the tokenizer, the chat
//! template and the prefix cache. Requests reach it through a queue and run one at a time. The
//! thread waits on the queue with the idle timeout, so unloading can never overlap a request.

use std::cell::OnceCell;
use std::fmt;
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hyperburn_gguf::{GgufFile, SamplingDefaults};
use hyperburn_runtime::{
    Finish, GenRequest, Kept, KeptFiles, ModelStamp, PrefixCache, RuntimeError, snap_points,
};
use hyperburn_sys::engine::{Engine, EngineDesc, ExpertStats, ModelInfo, Status};
use hyperburn_tokenizer::{ChatTemplate, Tokenizer};
use tokio::sync::mpsc::UnboundedSender;

use crate::openai::{ApiError, ChatRequest, Completion, new_id, now};
use crate::parse::{Delta, OutputParser, extract_tool_calls, split_cut_off_call};
use crate::placement::{self, PlaceError, PlaceRequest};
use crate::settings::settings;
use crate::usage::{Record, Served, UsageLog};

// --------------------------------------------------------------------------------- public types

/// A model a request can name: where its weights are and which engine runs them.
#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub name: String,
    pub gguf: PathBuf,
    pub engine: EngineDesc,
}

/// Turns the `model` of a request into a [`ModelSpec`].
pub trait ModelSource: Send + Sync {
    /// Called on the engine thread, for every request.
    fn resolve(&self, name: &str) -> Result<ModelSpec, ServeError>;
    /// Names for `GET /v1/models`.
    fn list(&self) -> Vec<String>;
    /// Whether a request for `name` is served here or forwarded to the upstream. Called for every
    /// Messages request, off the engine thread: it must answer from what is already known and
    /// never scan the disk. By default, `Local` iff [`list`](Self::list) has `name`.
    fn route(&self, name: &str) -> Route {
        if self.list().iter().any(|n| n == name) {
            Route::Local
        } else {
            Route::Upstream
        }
    }
}

/// Where a Messages request goes (see [`ModelSource::route`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// A model this server runs.
    Local,
    /// Anyone else's: forwarded to the upstream, when forwarding is on.
    Upstream,
}

/// KV cache precision (`--kv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvMode {
    /// Engine default (`kv8` on `qwen4exp`, `fp16` on `qwen35`).
    #[default]
    Auto,
    /// 16-bit floating-point KV cache (`kv_mode = 0`).
    Fp16,
    /// 8-bit KV cache (`kv8` or `kv_mode = 1`).
    Kv8,
    /// 8-bit keys, 4-bit values (`kv_mode = 2`).
    K8v4,
}

impl FromStr for KvMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "fp16" => Ok(Self::Fp16),
            "kv8" => Ok(Self::Kv8),
            "k8v4" => Ok(Self::K8v4),
            other => Err(format!(
                "unknown KV mode `{other}` (auto, fp16, kv8 or k8v4)"
            )),
        }
    }
}

/// How `hyperburn serve` runs.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    /// Context length in tokens (the engine's KV cache size).
    pub ctx: usize,
    pub kv: KvMode,
    /// RAM for an engine's expert tier (`--ram-budget`), pinned and ordinary memory together;
    /// `None` = RAM available at load minus `ram_safety` and what the engine takes for itself.
    pub ram_budget: Option<u64>,
    /// RAM kept free of model data (`memory.ram_safety_gb`). An explicit `ram_budget` is planned
    /// without it, but the engine takes no more than leaves this much free.
    pub ram_safety: u64,
    /// RAM for conversations that are not in the engine (`serve.keep_ram`), out of the same budget. `None` = what is
    /// left once every expert has a place (see [`hyperburn_plan::PlanRequest::keep_ram`]).
    pub keep_ram: Option<u64>,
    /// Disk budget for conversations kept on the SSD (`serve.keep_ssd`), in bytes. 0 = off (default; no folder or
    /// file is created).
    pub keep_ssd: u64,
    /// Where kept conversations are stored when `keep_ssd > 0`. `None` disables disk storage.
    pub conversations_dir: Option<PathBuf>,
    /// Where `hyperburn tune` keeps its results. `None` = engines run with their default settings.
    pub tune_dir: Option<PathBuf>,
    /// The engine is dropped after this long without a request.
    pub idle_unload: Duration,
    /// Streaming responses send a keepalive / ping event when nothing else was sent for this long.
    #[doc(hidden)]
    pub ping_every: Duration,
    /// How long `GET /v1/models` waits for the upstream list before returning local models alone.
    #[doc(hidden)]
    pub models_timeout: Duration,
    /// Where Messages requests for models this server does not run, and paths it does not serve,
    /// are forwarded unchanged: a base URL such as `https://api.anthropic.com`, with no trailing
    /// slash. `None` turns forwarding off; so does a bind that is not a loopback address.
    pub upstream: Option<String>,
    /// Where Codex `/codex/*` requests for models this server does not run are forwarded unchanged:
    /// a base URL such as `https://chatgpt.com/backend-api/codex` or `https://api.openai.com/v1`,
    /// with no trailing slash. `None` turns Codex forwarding off; so does a non-loopback bind.
    pub codex_upstream: Option<String>,
    /// Where per-request token counts are appended as JSONL. `None` disables usage logging.
    pub usage_log: Option<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8090,
            ctx: 32768,
            kv: KvMode::Auto,
            ram_budget: None,
            ram_safety: hyperburn_plan::RAM_SAFETY_BYTES,
            keep_ram: None,
            keep_ssd: 0,
            conversations_dir: None,
            tune_dir: None,
            idle_unload: Duration::from_secs(3600),
            ping_every: Duration::from_secs(10),
            models_timeout: Duration::from_secs(5),
            upstream: None,
            codex_upstream: None,
            usage_log: None,
        }
    }
}

/// Why the server could not start, or a model could not be found or loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeError {
    Bind(String),
    UnknownModel(String),
    /// The name matches more than one model; the message says which names to use instead.
    Ambiguous(String),
    /// The model cannot run here, and asking again will not change that.
    Unusable(Unusable, String),
    Load(String),
}

/// What makes a model unusable. The server answers these with a 400 whose `code` is
/// [`Unusable::code`], so clients do not retry them as they retry 5xx.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unusable {
    /// No engine runs the model's architecture.
    UnsupportedArchitecture,
    /// The engine that would run it is not in this build (the CUDA plugin is missing).
    NoEngine,
    /// A shard of the download is missing.
    Incomplete,
    /// The file is not a readable GGUF, or names no architecture.
    NotGguf,
    /// The engine or the tokenizer refuses the file.
    Unsupported,
}

impl Unusable {
    pub fn code(self) -> &'static str {
        match self {
            Self::UnsupportedArchitecture => "unsupported_architecture",
            Self::NoEngine => "engine_unavailable",
            Self::Incomplete => "incomplete_model",
            Self::NotGguf => "invalid_gguf",
            Self::Unsupported => "unsupported_model",
        }
    }
}

impl fmt::Display for ServeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bind(m) | Self::Load(m) | Self::Ambiguous(m) | Self::Unusable(_, m) => {
                f.write_str(m)
            }
            Self::UnknownModel(m) => write!(
                f,
                "unknown model `{m}`; run `hyperburn models` to list the models on this machine, \
                 or give the absolute path of a .gguf file"
            ),
        }
    }
}

impl std::error::Error for ServeError {}

/// Things that happen on the server, for tests that need to wait for them or hold the engine
/// thread at a known point. Not part of the stable API.
#[doc(hidden)]
pub enum Event<'a> {
    /// The handler queued a request.
    Enqueued,
    /// The engine thread took a request.
    Started,
    Loaded,
    Unloaded,
    /// New tokens were reported; `gone` says whether the client has disconnected. The engine
    /// thread checks it again after the hook returns.
    Tokens {
        total: usize,
        gone: &'a dyn Fn() -> bool,
    },
    /// The request is over (finished, failed or cancelled).
    Idle,
    /// The server began shutting down.
    Stopping,
}

#[doc(hidden)]
pub type Hook = Arc<dyn Fn(Event<'_>) + Send + Sync>;

// --------------------------------------------------------------------------------- queue

/// What the engine thread sends back for a request, in no wire format: each front door renders it.
pub(crate) enum Msg {
    /// Every check passed and generation is starting; a stream may begin.
    Started {
        id: String,
        created: u64,
        model: String,
        prompt_tokens: usize,
    },
    /// Text as it is decoded (content and reasoning; either may be empty).
    Delta(Delta),
    /// The request finished: content, tool calls, finish reason and usage.
    Done(Box<Completion>),
    /// The request failed; before `Started` the HTTP side answers with the error's status.
    Fail(ApiError),
    /// A `count_only` request: the rendered prompt's token count.
    Count(usize),
}

/// Point-in-time snapshot of the loaded engine and its expert-tier instrumentation for
/// `GET /hyperburn/stats`.
#[derive(Debug, Clone)]
pub(crate) struct ServerStats {
    pub loaded: bool,
    pub model: Option<String>,
    pub engine: Option<String>,
    pub ctx: Option<usize>,
    pub vram_bytes: Option<u64>,
    pub experts: Option<ExpertStats>,
}

pub(crate) enum Job {
    Chat {
        req: Box<ChatRequest>,
        tx: UnboundedSender<Msg>,
    },
    Stats {
        tx: tokio::sync::oneshot::Sender<ServerStats>,
    },
}

/// Starts the engine thread. It ends, dropping the model, when every sender of the returned queue
/// is dropped. Once `stopping` is set, the request in progress ends at its next step and queued
/// ones are refused.
pub(crate) fn spawn(
    cfg: &ServerConfig,
    source: Arc<dyn ModelSource>,
    hook: Hook,
    stopping: Arc<AtomicBool>,
    usage: UsageLog,
) -> Result<(Sender<Job>, JoinHandle<()>), ServeError> {
    let (tx, rx) = channel();
    let worker = Worker {
        rx,
        cfg: cfg.clone(),
        source,
        hook,
        stopping,
        usage,
        loaded: None,
        text: None,
    };
    let thread = std::thread::Builder::new()
        .name("hyperburn-engine".into())
        .spawn(move || worker.run())
        .map_err(|e| ServeError::Load(format!("cannot start the engine thread: {e}")))?;
    Ok((tx, thread))
}

// --------------------------------------------------------------------------------- worker

/// What turns a conversation into prompt ids. It needs the GGUF's metadata, not the engine, so a
/// request is checked against it before any engine is loaded or swapped.
struct Text {
    tok: Tokenizer,
    template: ChatTemplate,
    im_start: Option<i32>,
    system: Vec<i32>,
    user: Vec<i32>,
    tool_user: Vec<i32>,
    sampling: SamplingDefaults,
}

struct Loaded {
    /// Identifies the model: the same weights on the same engine are not reloaded.
    key: (PathBuf, String),
    name: String,
    engine: Box<dyn Engine + Send>,
    cache: PrefixCache,
}

struct Worker {
    rx: Receiver<Job>,
    cfg: ServerConfig,
    source: Arc<dyn ModelSource>,
    hook: Hook,
    stopping: Arc<AtomicBool>,
    usage: UsageLog,
    loaded: Option<Loaded>,
    /// The text side of the model last asked for, by gguf path.
    text: Option<(PathBuf, Arc<Text>)>,
}

/// Where a request's output goes.
struct Out {
    tx: UnboundedSender<Msg>,
}

impl Out {
    fn send(&self, m: Msg) {
        // A closed receiver means the client left; the generation notices through `gone`.
        let _ = self.tx.send(m);
    }

    fn gone(&self) -> bool {
        self.tx.is_closed()
    }

    fn fail(&self, e: ApiError) {
        self.send(Msg::Fail(e));
    }
}

impl Worker {
    fn run(mut self) {
        let mut last_active = Instant::now();
        loop {
            let job = if self.loaded.is_some() {
                let wait = self.cfg.idle_unload.saturating_sub(last_active.elapsed());
                match self.rx.recv_timeout(wait) {
                    Ok(j) => j,
                    Err(RecvTimeoutError::Timeout) => {
                        self.unload_saving();
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match self.rx.recv() {
                    Ok(j) => j,
                    Err(_) => break,
                }
            };
            match job {
                Job::Chat { req, tx } => {
                    self.handle(*req, tx);
                    last_active = Instant::now();
                }
                Job::Stats { tx } => {
                    let _ = tx.send(self.stats());
                }
            }
        }
        self.unload_saving();
    }

    fn stats(&mut self) -> ServerStats {
        let Some(l) = &mut self.loaded else {
            return ServerStats {
                loaded: false,
                model: None,
                engine: None,
                ctx: None,
                vram_bytes: None,
                experts: None,
            };
        };
        let info = l.engine.info().clone();
        ServerStats {
            loaded: true,
            model: Some(l.name.clone()),
            engine: Some(l.key.1.clone()),
            ctx: Some(info.max_seq),
            vram_bytes: Some(info.vram_bytes),
            experts: l.engine.expert_stats().ok(),
        }
    }

    fn unload(&mut self) {
        if self.loaded.take().is_some() {
            (self.hook)(Event::Unloaded);
        }
    }

    /// Saves the active conversation to the SSD store (when opt-in is enabled) before unloading a healthy engine.
    fn unload_saving(&mut self) {
        if let Some(l) = &mut self.loaded
            && let Err(e) = l.cache.save_current(l.engine.as_mut())
        {
            eprintln!("[serve] cannot save conversation before unload: {e}");
        }
        self.unload();
    }

    fn handle(&mut self, req: ChatRequest, tx: UnboundedSender<Msg>) {
        let out = Out { tx };
        if out.gone() {
            return;
        }
        if self.stopping.load(Ordering::SeqCst) {
            out.fail(ApiError::unavailable("the server is shutting down"));
            return;
        }
        (self.hook)(Event::Started);
        let run = catch_unwind(AssertUnwindSafe(|| {
            self.chat(&req, &out)?;
            self.keep_end();
            Ok(())
        }));
        match run {
            Ok(Ok(())) => {}
            Ok(Err(e)) => out.fail(e),
            Err(_) => {
                // Whatever state the engine is in, start the next request from a fresh load.
                self.unload();
                out.fail(ApiError::server("internal error while serving the request"));
            }
        }
        (self.hook)(Event::Idle);
    }

    /// Saves the state at the end of a reply that its client already has. A device error ends the engine, as one in a
    /// request does.
    fn keep_end(&mut self) {
        let Some(l) = &mut self.loaded else { return };
        if let Err(e) = l.cache.finish(l.engine.as_mut()) {
            eprintln!("[serve] cannot keep the state at the end of the reply: {e}");
            if e.status == Status::Device {
                self.unload();
            }
        }
    }

    fn resolve(&self, req: &ChatRequest) -> Result<ModelSpec, ApiError> {
        let name = match (&req.model, &self.loaded) {
            (Some(n), _) if !n.is_empty() => n.clone(),
            (_, Some(l)) => l.name.clone(),
            _ => self.source.list().into_iter().next().ok_or_else(|| {
                ApiError::model_not_found("the request names no model and none is available")
            })?,
        };
        self.source.resolve(&name).map_err(|e| match e {
            ServeError::UnknownModel(_) => ApiError::model_not_found(e.to_string()),
            ServeError::Ambiguous(_) => {
                let mut a = ApiError::invalid(e.to_string());
                a.param = Some("model");
                a.code = Some("ambiguous_model");
                a
            }
            ServeError::Unusable(kind, m) => unusable(kind, m),
            other => ApiError::server(other.to_string()),
        })
    }

    fn ensure_loaded(&mut self, spec: &ModelSpec) -> Result<(), ApiError> {
        let key = (spec.gguf.clone(), spec.engine.name());
        if self.loaded.as_ref().is_some_and(|l| l.key == key) {
            return Ok(());
        }
        self.unload_saving();
        let l = load(spec, key, &self.cfg)?;
        self.loaded = Some(l);
        (self.hook)(Event::Loaded);
        Ok(())
    }

    /// The tokenizer and template of `spec`, read once per gguf path.
    fn text_for(&mut self, spec: &ModelSpec) -> Result<Arc<Text>, ApiError> {
        if let Some((path, t)) = &self.text
            && *path == spec.gguf
        {
            return Ok(t.clone());
        }
        let t = Arc::new(load_text(&spec.gguf).map_err(|(kind, m)| unusable(kind, m))?);
        self.text = Some((spec.gguf.clone(), t.clone()));
        Ok(t)
    }

    fn chat(&mut self, req: &ChatRequest, out: &Out) -> Result<(), ApiError> {
        let spec = self.resolve(req)?;
        let t = self.text_for(&spec)?;
        let hook = self.hook.clone();
        let stopping = self.stopping.clone();
        let ctx = self.cfg.ctx;

        let tools = req.active_tools();
        let text = t
            .template
            .render(&req.messages, Some(&tools), &serde_json::json!({}))
            .map_err(|e| ApiError::invalid(format!("cannot render the conversation: {e}")))?;
        let ids = t.tok.encode(&text);
        let prompt = ids.len();
        if req.count_only {
            out.send(Msg::Count(prompt));
            return Ok(());
        }
        let room = ctx.saturating_sub(prompt);
        let mut max_new = match req.max_new() {
            Some(0) => return Err(ApiError::invalid("max_tokens must be at least 1")),
            Some(n) => usize::try_from(n).unwrap_or(usize::MAX),
            None => room,
        };
        if let Some(floor) = req.output_floor {
            if prompt.saturating_add(floor) > ctx {
                return Err(prompt_too_long(prompt, floor, ctx));
            }
            max_new = max_new.min(room);
        }
        if prompt.saturating_add(max_new) > ctx || max_new == 0 {
            return Err(ApiError::context_length(format!(
                "this request needs {prompt} prompt tokens plus {max_new} completion tokens, but the \
                 context is {ctx} tokens; shorten the conversation or lower max_tokens"
            )));
        }

        // Everything that can be refused is refused above; only now may an engine be loaded or
        // swapped.
        self.ensure_loaded(&spec)?;
        let l = self.loaded.as_mut().expect("loaded above");
        max_new = fit_engine_ctx(
            prompt,
            max_new,
            req.max_new().is_some(),
            req.output_floor,
            l.engine.info().max_seq,
        )?;

        let mut parser = parser_for_prompt(&text);
        let stops = req.stop_strings();
        let (id, created) = (new_id(), now());
        let model = spec.name.clone();
        let points = match t.im_start {
            Some(im) => snap_points(&ids, im, &t.system, &t.user, &t.tool_user),
            None => Vec::new(),
        };
        out.send(Msg::Started {
            id: id.clone(),
            created,
            model: model.clone(),
            prompt_tokens: prompt,
        });

        let send_delta = |d: &Delta| {
            if d.content.is_empty() && d.reasoning.is_empty() {
                return;
            }
            out.send(Msg::Delta(Delta {
                content: d.content.clone(),
                reasoning: d.reasoning.clone(),
                tool_text: String::new(),
            }));
        };

        let mut detok = t.tok.detokenizer();
        let mut total = 0;
        let mut stopped = false;
        let mut stop_sequence: Option<String> = None;
        let mut on_tokens = |toks: &[i32]| -> ControlFlow<()> {
            total += toks.len();
            let text = detok.feed(toks);
            if !text.is_empty() {
                let mut d = parser.feed(&text);
                if !stops.is_empty() && !parser.in_tools {
                    let hit = stops
                        .iter()
                        .filter_map(|s| parser.content.find(s.as_str()).map(|at| (at, s)))
                        .min_by_key(|(at, _)| *at);
                    if let Some((hit, which)) = hit {
                        stop_sequence = Some(which.clone());
                        let cut = parser.content.len() - hit;
                        d.content.truncate(d.content.len().saturating_sub(cut));
                        parser.content.truncate(hit);
                        stopped = true;
                    }
                }
                send_delta(&d);
            }
            hook(Event::Tokens {
                total,
                gone: &|| out.gone(),
            });
            if stopped || out.gone() || stopping.load(Ordering::SeqCst) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let gen_req = GenRequest {
            prompt: &ids,
            max_new,
            stop: t.tok.stop_ids(),
            reuse: None,
            sampling: req.resolve_sampling(t.sampling),
        };
        let run = l
            .cache
            .generate(l.engine.as_mut(), &gen_req, &points, &mut on_tokens);
        let gen_out = match run {
            Ok(g) => g,
            Err(e) => {
                if matches!(&e, RuntimeError::Engine(x) if x.status == Status::Device) {
                    self.unload();
                }
                return Err(match e {
                    RuntimeError::ContextLength { .. } => ApiError::context_length(e.to_string()),
                    RuntimeError::Invalid(_) => ApiError::invalid(e.to_string()),
                    other => ApiError::server(other.to_string()),
                });
            }
        };
        if stopped {
            // The client gets less than the model made, so its next prompt does not repeat this reply.
            l.cache.skip_end();
        }
        self.usage.record(Record {
            ts: now(),
            agent: req.agent,
            model: spec.name.clone(),
            served: Served::Local,
            input: prompt.saturating_sub(gen_out.cached_tokens) as u64,
            cache_read: gen_out.cached_tokens as u64,
            cache_write: 0,
            output: gen_out.out.tokens.len() as u64,
        });
        if out.gone() {
            return Ok(());
        }

        // The end of the text: bytes the detokenizer held back, then what the parser held back.
        // The parser records what it emits in `content` and `reasoning` itself; `tail` is only
        // what is still to be streamed.
        let mut tail = Delta::default();
        if !stopped {
            let rest = detok.finish();
            if !rest.is_empty() {
                let d = parser.feed(&rest);
                tail.content.push_str(&d.content);
                tail.reasoning.push_str(&d.reasoning);
            }
            let d = parser.flush();
            tail.content.push_str(&d.content);
            tail.reasoning.push_str(&d.reasoning);
        }
        let mut calls = Vec::new();
        let mut cut_off = false;
        if parser.in_tools {
            let tool_text = std::mem::take(&mut parser.tool_text);
            let (whole, cut) = if gen_out.out.finish == Finish::Length {
                split_cut_off_call(&tool_text)
            } else {
                (tool_text.as_str(), None)
            };
            let parsed = extract_tool_calls(whole, &tools);
            calls = parsed.calls;
            // A malformed call, or one the token limit cut off, comes back as plain content.
            let mut text = parsed.leftover;
            if let Some(cut) = cut {
                text.push_str(cut);
                cut_off = true;
            }
            tail.content.push_str(&text);
            parser.content.push_str(&text);
        }
        send_delta(&tail);
        let finish = if cut_off {
            "length"
        } else if !calls.is_empty() {
            "tool_calls"
        } else if stopped || gen_out.out.finish == Finish::Stop {
            "stop"
        } else {
            "length"
        };
        let done = Completion {
            id,
            created,
            model,
            content: parser.content.clone(),
            reasoning: parser.reasoning.clone(),
            tool_calls: calls,
            finish,
            prompt_tokens: prompt,
            completion_tokens: gen_out.out.tokens.len(),
            cached_tokens: gen_out.cached_tokens,
            stop_sequence,
        };
        out.send(Msg::Done(Box::new(done)));
        Ok(())
    }
}

// --------------------------------------------------------------------------------- loading

/// What `kv` sets on an engine. `Auto` leaves the engine's own default; `Fp16` needs nothing on
/// one without KV tunables; asking for a mode the engine does not support is an error.
fn kv_setting(desc: &EngineDesc, kv: KvMode) -> Result<Vec<(String, i32)>, String> {
    if kv == KvMode::Auto {
        return Ok(Vec::new());
    }
    let tunables = desc.tunables();
    if tunables.iter().any(|t| t.name == "kv_mode") {
        let v = match kv {
            KvMode::Auto => unreachable!(),
            KvMode::Fp16 => 0,
            KvMode::Kv8 => 1,
            KvMode::K8v4 => 2,
        };
        return Ok(vec![("kv_mode".into(), v)]);
    }
    let has_kv8 = tunables.iter().any(|t| t.name == "kv8");
    match kv {
        KvMode::Auto => Ok(Vec::new()),
        KvMode::Fp16 if !has_kv8 => Ok(Vec::new()),
        KvMode::Kv8 if !has_kv8 => Err(format!(
            "engine `{}` has no 8-bit KV cache (kv8)",
            desc.name()
        )),
        KvMode::K8v4 => Err(format!(
            "engine `{}` has no 8/4-bit KV cache (k8v4)",
            desc.name()
        )),
        _ => Ok(vec![("kv8".into(), i32::from(kv == KvMode::Kv8))]),
    }
}

/// A 400 for a model that cannot run here: `code` says what is wrong, `param` is `model`.
fn unusable(kind: Unusable, message: String) -> ApiError {
    let mut e = ApiError::invalid(message);
    e.param = Some("model");
    e.code = Some(kind.code());
    e
}

fn load_text(path: &Path) -> Result<Text, (Unusable, String)> {
    let show = |kind, e: &dyn std::fmt::Display| (kind, format!("{}: {e}", path.display()));
    let gguf = GgufFile::open(path).map_err(|e| show(Unusable::NotGguf, &e))?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(|e| show(Unusable::Unsupported, &e))?;
    let template = ChatTemplate::from_gguf(&gguf).map_err(|e| show(Unusable::Unsupported, &e))?;
    let sampling = gguf.sampling_defaults();
    Ok(Text {
        im_start: tok.id("<|im_start|>"),
        system: tok.encode("system"),
        user: tok.encode("user"),
        tool_user: tok.encode("user\n<tool_response>"),
        tok,
        template,
        sampling,
    })
}

/// The output parser for a rendered prompt: one that ends inside `<think>` (the generation prompt
/// of Qwen3.5, `<think>\n`, or of Qwen4, `<think>`) starts in the thinking section.
fn parser_for_prompt(text: &str) -> OutputParser {
    if text.ends_with("<think>\n") || text.ends_with("<think>") {
        OutputParser::starting_in_think()
    } else {
        OutputParser::new()
    }
}

/// What a created engine must offer for the server to use it: at least one decode column, or two
/// when speculative decoding (`has_mtp`) is enabled. Without a draft head
/// (`has_mtp == false`), plain `forward` steps are enough.
fn check_loaded(name: &str, info: &ModelInfo) -> Result<(), ApiError> {
    if info.max_cols < 1 || (info.has_mtp && info.max_cols < 2) {
        Err(unusable(
            Unusable::Unsupported,
            format!(
                "`{name}` reports max_cols = {} (has_mtp = {}), which cannot decode",
                info.max_cols, info.has_mtp
            ),
        ))
    } else {
        Ok(())
    }
}

/// The refusal of an agent request whose prompt leaves less than `floor` tokens of a context of
/// `ctx`. The wording Claude Code recognizes, so it compacts the conversation (spec §10 d).
fn prompt_too_long(prompt: usize, floor: usize, ctx: usize) -> ApiError {
    ApiError::context_length(format!(
        "prompt is too long: {prompt} tokens > {} maximum",
        ctx.saturating_sub(floor)
    ))
}

/// The completion budget once the engine is loaded: its context can be smaller than the one
/// asked for (the placement planner lowers it when VRAM is short). A budget the user did not set
/// is cut to fit; one they set that does not fit is refused. An agent request (`floor`, the output
/// it must have room for) always sets a budget: it is cut too, and past the floor the agent is told
/// that its prompt is too long, exactly as before the load.
fn fit_engine_ctx(
    prompt: usize,
    max_new: usize,
    explicit: bool,
    floor: Option<usize>,
    engine_ctx: usize,
) -> Result<usize, ApiError> {
    if let Some(floor) = floor {
        if prompt.saturating_add(floor) > engine_ctx {
            return Err(prompt_too_long(prompt, floor, engine_ctx));
        }
        return Ok(max_new.min(engine_ctx - prompt));
    }
    if prompt.saturating_add(max_new) <= engine_ctx {
        return Ok(max_new);
    }
    if !explicit && prompt < engine_ctx {
        return Ok(engine_ctx - prompt);
    }
    Err(ApiError::context_length(format!(
        "this request needs {prompt} prompt tokens plus {max_new} completion tokens, but the \
         model is loaded with a context of {engine_ctx} tokens (the context was lowered to fit \
         the GPU's memory); shorten the conversation or lower max_tokens"
    )))
}

/// A 500 for a load that failed in a way that may not last (memory, the device, I/O).
fn load_failed(message: String) -> ApiError {
    let mut e = ApiError::server(message);
    e.code = Some("model_load_failed");
    e
}

/// Creates the engine. A file the engine refuses as unsupported is a 400; out of memory and
/// other engine failures are 500s.
fn load(spec: &ModelSpec, key: (PathBuf, String), cfg: &ServerConfig) -> Result<Loaded, ApiError> {
    let detected = OnceCell::new();
    let hw = || detected.get_or_init(hyperburn_hw::detect).clone();
    let kv = kv_setting(&spec.engine, cfg.kv).map_err(load_failed)?;
    let set = settings(
        &spec.engine,
        &spec.name,
        &spec.gguf,
        &hw,
        cfg.tune_dir.as_deref(),
        &kv,
    )
    .map_err(load_failed)?;
    for n in &set.notes {
        eprintln!("[serve] {n}");
    }
    // An engine with routed experts gets a placement; the planner may lower the context.
    let placed = placement::place(
        &spec.engine,
        &spec.gguf,
        &hw,
        &PlaceRequest {
            ctx: cfg.ctx,
            tunables: &set.values,
            ram_budget: cfg.ram_budget,
            ram_safety: cfg.ram_safety,
            keep_ram: cfg.keep_ram,
            expert_uses: set.expert_uses.as_deref(),
            ..PlaceRequest::default()
        },
    )
    .map_err(|e| match e {
        PlaceError::DoesNotFit(m) => unusable(
            Unusable::Unsupported,
            format!("`{}` does not fit this machine: {m}", spec.name),
        ),
        PlaceError::Failed(m) => load_failed(format!("cannot load `{}`: {m}", spec.name)),
    })?;
    let created = match &placed {
        None => spec.engine.create(&spec.gguf, cfg.ctx, &set.values),
        Some(p) => {
            eprintln!("[serve] placement: {}", p.plan);
            for n in &p.plan.notes {
                eprintln!("[serve] note: {n}");
            }
            spec.engine.create_with(
                &spec.gguf,
                p.plan.ctx as usize,
                &p.tunables,
                Some(&p.placement),
                Some(p.io.clone()),
            )
        }
    };
    let mut engine = created.map_err(|e| {
        let m = format!("cannot load `{}`: {e}", spec.name);
        if e.status == Status::Unsupported {
            unusable(Unusable::Unsupported, m)
        } else {
            load_failed(m)
        }
    })?;
    let info = engine.info();
    // On failure `engine` is dropped here, so nothing stays loaded.
    check_loaded(&spec.name, info)?;
    eprintln!(
        "[serve] loaded {} on {} (context {}, {} MiB of VRAM)",
        spec.name,
        spec.engine.name(),
        info.max_seq,
        info.vram_bytes >> 20
    );
    // Without a placement there are no experts to share the RAM with, and no plan that says what is left.
    let keep = match &placed {
        Some(p) => p.plan.keep_ram_bytes,
        None => cfg.keep_ram.unwrap_or(0),
    };
    let mut cache = PrefixCache::new(info.n_snapshot_slots).with_kept(Kept::new(keep));
    if keep > 0 && (info.state_format.is_empty() || info.n_snapshot_slots == 0) {
        eprintln!(
            "[serve] note: `serve.keep_ram` has no effect: engine `{}` cannot keep conversations",
            spec.engine.name()
        );
    }
    if cfg.keep_ssd > 0
        && let Some(dir) = &cfg.conversations_dir
    {
        if info.state_format.is_empty() || info.n_snapshot_slots == 0 {
            eprintln!(
                "[serve] note: `serve.keep_ssd` has no effect: engine `{}` cannot keep conversations",
                spec.engine.name()
            );
        } else {
            let owned_shards: Vec<PathBuf>;
            let files: &[PathBuf] = match &placed {
                Some(p) => &p.placement.files,
                None => {
                    owned_shards = hyperburn_gguf::GgufModel::open(&spec.gguf)
                        .map(|m| m.shards)
                        .unwrap_or_else(|_| vec![spec.gguf.clone()]);
                    &owned_shards
                }
            };
            match ModelStamp::from_files(files) {
                Ok(stamp) => {
                    let kf = KeptFiles::open(
                        dir.clone(),
                        cfg.keep_ssd,
                        stamp,
                        info.state_format.clone(),
                    );
                    eprintln!(
                        "[serve] keeping conversations on SSD (up to {} MiB in {})",
                        cfg.keep_ssd >> 20,
                        dir.display()
                    );
                    cache = cache.with_kept_files(kf);
                }
                Err(e) => {
                    eprintln!("[serve] cannot fingerprint model files for `serve.keep_ssd`: {e}");
                }
            }
        }
    }
    if let Ok(st) = engine.expert_stats() {
        eprintln!("[serve] {}", st.ram_tier());
    }
    Ok(Loaded {
        key,
        name: spec.name.clone(),
        engine: Box::new(engine),
        cache,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use hyperburn_gguf::Value;
    use hyperburn_gguf::testutil::GgufBuilder;
    use hyperburn_sys::engine::{
        EngineError, KvPart, NativeEngine, Prefill, RoundIn, RoundOut, Sampling, Snap,
    };
    use hyperburn_sys::{Completion, HostIo, Placement, Request};
    use std::io;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use tokio::sync::mpsc::UnboundedReceiver;

    /// The user asked for a KV precision, not for a setting called `kv8`.
    #[test]
    fn kv8_on_an_engine_without_it_is_refused_in_the_users_words() {
        let spec = ModelSpec {
            name: "m".into(),
            gguf: PathBuf::from("none.gguf"),
            engine: hyperburn_sys::engine::builtin_engines().remove(0),
        };
        let cfg = ServerConfig {
            kv: KvMode::Kv8,
            ..ServerConfig::default()
        };
        let e = load(&spec, (spec.gguf.clone(), "m".into()), &cfg);
        let e = e.err().expect("the toy engine has no kv8");
        assert_eq!(e.message, "engine `toy` has no 8-bit KV cache (kv8)");

        assert_eq!("k8v4".parse::<KvMode>().unwrap(), KvMode::K8v4);
        let cfg4 = ServerConfig {
            kv: KvMode::K8v4,
            ..ServerConfig::default()
        };
        let e4 = load(&spec, (spec.gguf.clone(), "m".into()), &cfg4)
            .err()
            .expect("the toy engine has no k8v4");
        assert_eq!(e4.message, "engine `toy` has no 8/4-bit KV cache (k8v4)");
    }

    fn info(has_mtp: bool) -> ModelInfo {
        ModelInfo {
            vocab: 64,
            n_layers: 1,
            d_model: 1,
            max_seq: 4096,
            has_mtp,
            max_cols: 16,
            n_snapshot_slots: 8,
            vram_bytes: 0,
            slot_bytes: 0,
            state_format: String::new(),
            routed_experts: false,
            decodes_as_prefill: true,
        }
    }

    #[test]
    fn a_lowered_engine_context_cuts_or_refuses_the_budget() {
        // Fits: untouched.
        assert_eq!(fit_engine_ctx(10, 100, true, None, 4096).unwrap(), 100);
        // A default budget is cut to what the engine has.
        assert_eq!(fit_engine_ctx(10, 5000, false, None, 4096).unwrap(), 4086);
        // An explicit one that does not fit, or a prompt that fills the context, is refused.
        assert!(fit_engine_ctx(10, 5000, true, None, 4096).is_err());
        assert!(fit_engine_ctx(4096, 5000, false, None, 4096).is_err());
    }

    /// Agents always send a large `max_tokens`. When the planner lowered the context, their budget is
    /// cut to it, and a prompt that leaves too little room gets the wording that makes Claude Code
    /// compact, with the engine's context and not the configured one.
    #[test]
    fn a_lowered_engine_context_cuts_or_compacts_an_agent_request() {
        let fit = |prompt| fit_engine_ctx(prompt, 32000, true, Some(1024), 16384);
        assert_eq!(fit(10_000).unwrap(), 6384);
        assert_eq!(fit(15_360).unwrap(), 1024);
        let e = fit(15_361).unwrap_err();
        assert_eq!(e.status, StatusCode::BAD_REQUEST);
        assert_eq!(
            e.message,
            "prompt is too long: 15361 tokens > 15360 maximum"
        );
    }

    #[test]
    fn a_greedy_only_engine_is_accepted_at_load() {
        assert!(check_loaded("m", &info(false)).is_ok());
        assert!(check_loaded("m", &info(true)).is_ok());
        let mut bad = info(true);
        bad.max_cols = 1;
        let e = check_loaded("m", &bad).unwrap_err();
        assert_eq!(e.status, StatusCode::BAD_REQUEST);
        assert_eq!(e.code, Some("unsupported_model"));
        assert_eq!(e.param, Some("model"));
    }

    #[test]
    fn a_prompt_ending_in_think_starts_in_the_thinking_section() {
        for prompt in [
            "<|im_start|>assistant\n<think>\n",
            "<|im_start|>assistant\n<think>",
        ] {
            let d = parser_for_prompt(prompt).feed("plan</think>done");
            assert_eq!(
                (d.reasoning.as_str(), d.content.as_str()),
                ("plan", "done"),
                "{prompt:?}"
            );
        }
        let d = parser_for_prompt("<|im_start|>assistant\n").feed("plain");
        assert_eq!((d.reasoning.as_str(), d.content.as_str()), ("", "plain"));
    }

    /// Every read ends at once: with zeros, or as a failure while `broken`.
    #[derive(Default)]
    struct TestIo {
        broken: AtomicBool,
        ended: Mutex<Vec<Completion>>,
    }

    impl TestIo {
        fn result(&self) -> io::Result<()> {
            if self.broken.load(Ordering::SeqCst) {
                Err(io::Error::other("the drive is asleep"))
            } else {
                Ok(())
            }
        }
    }

    impl HostIo for TestIo {
        fn read_at(&self, _: i32, _: u64, dst: &mut [u8]) -> io::Result<()> {
            dst.fill(0);
            self.result()
        }

        unsafe fn submit(&self, r: Request) -> io::Result<()> {
            // SAFETY: the caller lets us write `len` bytes to `dst`.
            unsafe { r.dst.write_bytes(0, r.len) };
            let ended = Completion {
                tag: r.tag,
                result: self.result(),
            };
            self.ended.lock().unwrap().push(ended);
            Ok(())
        }

        fn poll(&self, out: &mut Vec<Completion>, max: usize, _: Duration) -> usize {
            let mut ended = self.ended.lock().unwrap();
            let n = ended.len().min(max);
            out.extend(ended.drain(..n));
            n
        }

        fn cancel(&self) {
            self.ended.lock().unwrap().clear();
        }
    }

    /// A tokenizer with one token per byte, a-z first: the toy engine has 64 ids.
    fn letters() -> Vec<u8> {
        let mut others = 256..;
        let mut chars: Vec<char> = (0..=255u8)
            .map(|b| match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
                _ => char::from_u32(others.next().unwrap()).unwrap(),
            })
            .collect();
        chars.sort_by_key(|c| !c.is_ascii_lowercase());
        let tokens: Vec<Value> = chars.into_iter().map(|c| Value::String(c.into())).collect();
        let types = vec![Value::I32(1); tokens.len()];
        let template = "{% for m in messages %}{{ m.content }}{% endfor %}";
        GgufBuilder::new()
            .kv("general.architecture", Value::String("qwen35".into()))
            .kv("tokenizer.ggml.model", Value::String("gpt2".into()))
            .kv("tokenizer.ggml.pre", Value::String("qwen35".into()))
            .kv("tokenizer.ggml.tokens", Value::Array(tokens))
            .kv("tokenizer.ggml.token_type", Value::Array(types))
            .kv("tokenizer.ggml.merges", Value::Array(vec![]))
            .kv("tokenizer.chat_template", Value::String(template.into()))
            .build()
    }

    struct OneModel(ModelSpec);

    impl ModelSource for OneModel {
        fn resolve(&self, _: &str) -> Result<ModelSpec, ServeError> {
            Ok(self.0.clone())
        }
        fn list(&self) -> Vec<String> {
            vec![self.0.name.clone()]
        }
    }

    /// A worker with `engine` loaded for the toy model in `gguf`, which it is also asked for by any name.
    fn worker(gguf: PathBuf, engine: Box<dyn Engine + Send>, hook: Hook) -> Worker {
        let spec = ModelSpec {
            name: "m".into(),
            gguf: gguf.clone(),
            engine: hyperburn_sys::engine::builtin_engines().remove(0),
        };
        Worker {
            rx: channel().1,
            cfg: ServerConfig {
                ctx: engine.info().max_seq,
                ..ServerConfig::default()
            },
            source: Arc::new(OneModel(spec.clone())),
            hook,
            stopping: Arc::new(AtomicBool::new(false)),
            usage: UsageLog::open(None),
            loaded: Some(Loaded {
                key: (gguf, spec.engine.name()),
                name: "m".into(),
                cache: PrefixCache::new(engine.info().n_snapshot_slots),
                engine,
            }),
            text: None,
        }
    }

    fn hello() -> ChatRequest {
        ChatRequest {
            messages: vec![serde_json::json!({"role": "user", "content": "hello"})],
            max_tokens: Some(8),
            ..ChatRequest::default()
        }
    }

    /// Loading takes long, and from a slow drive longest: a read that failed or came too late fails its
    /// request, and the next one finds the model where it was.
    #[test]
    fn a_failed_read_does_not_unload_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("m.gguf");
        std::fs::write(&gguf, letters()).unwrap();
        let toy = hyperburn_sys::engine::builtin_engines().remove(0);
        let drive = Arc::new(TestIo::default());
        let placement = Placement::new(vec![gguf.clone()]);
        let engine = toy
            .create_with(&gguf, 256, &[], Some(&placement), Some(drive.clone()))
            .unwrap();
        let unloads = Arc::new(AtomicUsize::new(0));
        let seen = unloads.clone();
        let hook: Hook = Arc::new(move |e| {
            if matches!(e, Event::Loaded | Event::Unloaded) {
                seen.fetch_add(1, Ordering::SeqCst);
            }
        });
        let mut worker = worker(gguf, Box::new(engine), hook);
        let mut ask = || {
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            worker.handle(hello(), tx);
            let mut last = None;
            while let Ok(m) = rx.try_recv() {
                last = Some(m);
            }
            match last.expect("an answer") {
                Msg::Done(c) => Ok(c.completion_tokens),
                Msg::Fail(e) => Err(e),
                _ => panic!("the request did not end"),
            }
        };

        let n = ask().unwrap();
        assert!(n > 0);
        drive.broken.store(true, Ordering::SeqCst);
        let e = ask().unwrap_err();
        assert_eq!(e.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(
            e.message.contains("reading the model files"),
            "{}",
            e.message
        );
        drive.broken.store(false, Ordering::SeqCst);
        assert_eq!(ask().unwrap(), n);
        assert_eq!(
            unloads.load(Ordering::SeqCst),
            0,
            "the model was loaded again"
        );
    }

    /// What happens to a request, in order: the end of its answer as the client's side gets it, the snapshots between
    /// passes, and the server's events.
    #[derive(Default)]
    struct Log {
        rx: Option<UnboundedReceiver<Msg>>,
        seen: Vec<&'static str>,
        /// The text of the last answer.
        content: String,
        /// How much of its prompt was cached.
        cached: usize,
        /// The client leaves at the first token.
        leaves: bool,
    }

    impl Log {
        fn note(&mut self, what: &'static str) {
            while let Some(m) = self.rx.as_mut().and_then(|rx| rx.try_recv().ok()) {
                match m {
                    Msg::Done(c) => {
                        self.seen.push("done");
                        self.content = c.content;
                        self.cached = c.cached_tokens;
                    }
                    Msg::Fail(_) => self.seen.push("fail"),
                    _ => {}
                }
            }
            self.seen.push(what);
        }
    }

    /// The toy engine, which logs its snapshots between passes and what is saved of a conversation. The first fail with
    /// `fails`, the others with `keep_fails`.
    struct Watched {
        e: NativeEngine,
        log: Arc<Mutex<Log>>,
        fails: Option<Status>,
        keep_fails: Option<Status>,
    }

    impl Engine for Watched {
        fn info(&self) -> &ModelInfo {
            self.e.info()
        }
        fn prefill(
            &mut self,
            tokens: &[i32],
            start: usize,
            snaps: &[Snap],
            want_logits: bool,
        ) -> Result<Prefill, EngineError> {
            self.e.prefill(tokens, start, snaps, want_logits)
        }
        fn forward(&mut self, tokens: &[i32], pos: usize) -> Result<Vec<i32>, EngineError> {
            self.e.forward(tokens, pos)
        }
        fn round(&mut self, r: &RoundIn) -> Result<RoundOut, EngineError> {
            self.e.round(r)
        }
        fn commit(&mut self, n: usize) -> Result<(), EngineError> {
            self.e.commit(n)
        }
        fn snapshot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.log.lock().unwrap().note("snapshot");
            match self.fails {
                None => self.e.snapshot(slot),
                Some(status) => Err(EngineError {
                    status,
                    message: "the copy failed".into(),
                }),
            }
        }
        fn restore(&mut self, slot: usize) -> Result<(), EngineError> {
            self.e.restore(slot)
        }
        fn drop_slot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.e.drop_slot(slot)
        }
        fn profile(&mut self) -> Result<Vec<(f32, i32)>, EngineError> {
            self.e.profile()
        }
        fn set_sampling(&mut self, sampling: Option<Sampling>) -> Result<(), EngineError> {
            self.e.set_sampling(sampling)
        }
        fn kv_bytes(&self, from: usize, to: usize) -> Result<usize, EngineError> {
            self.e.kv_bytes(from, to)
        }
        fn kv_save(&mut self, from: usize, to: usize, dst: &mut [u8]) -> Result<(), EngineError> {
            self.log.lock().unwrap().note("kv_save");
            match self.keep_fails {
                None => self.e.kv_save(from, to, dst),
                Some(status) => Err(EngineError {
                    status,
                    message: "the copy failed".into(),
                }),
            }
        }
        fn kv_load(&mut self, tokens: &[i32], parts: &[KvPart]) -> Result<(), EngineError> {
            self.log.lock().unwrap().note("kv_load");
            self.e.kv_load(tokens, parts)
        }
        fn slot_save(&mut self, slot: usize, dst: &mut [u8]) -> Result<(), EngineError> {
            self.e.slot_save(slot, dst)
        }
        fn slot_load(&mut self, slot: usize, pos: usize, src: &[u8]) -> Result<(), EngineError> {
            self.e.slot_load(slot, pos, src)
        }
    }

    /// A worker over a [`Watched`] toy, and what sends it a request and returns what happened and the answer's text.
    struct Watch {
        worker: Worker,
        log: Arc<Mutex<Log>>,
        _dir: tempfile::TempDir,
    }

    impl Watch {
        fn new(fails: Option<Status>) -> Self {
            Self::with(256, fails, None)
        }

        /// One that keeps conversations.
        fn keeping(keep_fails: Option<Status>) -> Self {
            let mut w = Self::with(8192, None, keep_fails);
            w.worker.cfg.keep_ram = Some(1 << 20);
            let l = w.worker.loaded.as_mut().unwrap();
            l.cache = PrefixCache::new(8).with_kept(Kept::new(1 << 20));
            w
        }

        fn with(ctx: usize, fails: Option<Status>, keep_fails: Option<Status>) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let gguf = dir.path().join("m.gguf");
            std::fs::write(&gguf, letters()).unwrap();
            let log = Arc::new(Mutex::new(Log::default()));
            let engine = Watched {
                e: hyperburn_sys::engine::builtin_engines()
                    .remove(0)
                    .create(&gguf, ctx, &[])
                    .unwrap(),
                log: log.clone(),
                fails,
                keep_fails,
            };
            let events = log.clone();
            let hook: Hook = Arc::new(move |e| {
                let what = match e {
                    Event::Tokens { .. } => {
                        let mut log = events.lock().unwrap();
                        if log.leaves {
                            log.rx = None;
                        }
                        return;
                    }
                    Event::Loaded => "loaded",
                    Event::Unloaded => "unloaded",
                    Event::Idle => "idle",
                    _ => return,
                };
                events.lock().unwrap().note(what);
            });
            Self {
                worker: worker(gguf, Box::new(engine), hook),
                log,
                _dir: dir,
            }
        }

        fn ask(&mut self, req: ChatRequest) -> (Vec<&'static str>, String) {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            self.log.lock().unwrap().rx = Some(rx);
            self.worker.handle(req, tx);
            let mut log = self.log.lock().unwrap();
            (std::mem::take(&mut log.seen), log.content.clone())
        }
    }

    /// The client does not wait for what only its next request needs.
    #[test]
    fn a_reply_is_done_before_its_snapshot() {
        let mut w = Watch::new(None);
        let (seen, content) = w.ask(hello());
        assert_eq!(seen, ["done", "snapshot", "idle"]);
        assert!(!content.is_empty());
    }

    /// A client that left may come back with what it got so far.
    #[test]
    fn a_reply_whose_client_left_has_its_state_saved() {
        let mut w = Watch::new(None);
        w.log.lock().unwrap().leaves = true;
        assert_eq!(w.ask(hello()).0, ["snapshot", "idle"]);
    }

    /// The engine is gone after a device error, as after one in a request, but the client has its whole reply, and the
    /// next request loads the model again. After another error the engine goes on.
    #[test]
    fn a_device_error_in_the_snapshot_unloads_the_engine_after_the_reply() {
        let (_, want) = Watch::new(None).ask(hello());
        let mut w = Watch::new(Some(Status::Device));
        let (seen, content) = w.ask(hello());
        assert_eq!(seen, ["done", "snapshot", "unloaded", "idle"]);
        assert_eq!(content, want);
        let (seen, content) = w.ask(hello());
        assert_eq!(seen, ["loaded", "done", "idle"]);
        assert_eq!(content, want);

        let mut w = Watch::new(Some(Status::Oom));
        for _ in 0..2 {
            let (seen, content) = w.ask(hello());
            assert_eq!(seen, ["done", "snapshot", "idle"]);
            assert_eq!(content, want);
        }
    }

    /// The client gets less than the model made, and sends back what it got: nothing goes on from the engine's state.
    #[test]
    fn a_reply_cut_by_a_stop_string_takes_no_snapshot() {
        let mut w = Watch::new(None);
        let (_, whole) = w.ask(hello());
        let stop = whole.chars().nth(3).unwrap().to_string();
        let (seen, content) = w.ask(ChatRequest {
            stop: Some(serde_json::json!(stop)),
            ..hello()
        });
        assert_eq!(content, whole[..whole.find(&stop).unwrap()]);
        assert_eq!(seen, ["done", "idle"]);
        // The reply that is not cut has its state saved again.
        assert_eq!(w.ask(hello()), (vec!["done", "snapshot", "idle"], whole));
    }

    /// Requests of two agents in turn: each conversation's messages so far.
    struct Chat(Vec<serde_json::Value>);

    impl Chat {
        fn new(letter: &str) -> Self {
            Self(vec![
                serde_json::json!({"role": "user", "content": letter.repeat(2000)}),
            ])
        }

        /// Sends it. Returns what happened, and how many tokens of the prompt the engine did not read.
        fn ask(&mut self, w: &mut Watch) -> (Vec<&'static str>, usize) {
            let (seen, content) = w.ask(ChatRequest {
                messages: self.0.clone(),
                ..hello()
            });
            if seen.contains(&"done") {
                self.0
                    .push(serde_json::json!({"role": "assistant", "content": content}));
                self.0
                    .push(serde_json::json!({"role": "user", "content": "more"}));
            }
            (seen, w.log.lock().unwrap().cached)
        }
    }

    /// An agent's conversation is there when it comes back, also if the other's client has left in between. An unload,
    /// which another model causes too, gives back the memory of all.
    #[test]
    fn two_agents_in_turn_go_on_where_they_were() {
        let mut w = Watch::keeping(None);
        let (mut a, mut b) = (Chat::new("a"), Chat::new("b"));
        let done = vec!["done", "snapshot", "idle"];
        assert_eq!(a.ask(&mut w), (done.clone(), 0));
        assert_eq!(b.ask(&mut w).1, 0);
        let back = vec!["kv_save", "kv_save", "kv_load", "done", "snapshot", "idle"];
        assert_eq!(a.ask(&mut w), (back.clone(), 2007));
        w.log.lock().unwrap().leaves = true;
        assert!(!b.ask(&mut w).0.contains(&"done"));
        w.log.lock().unwrap().leaves = false;
        assert_eq!(a.ask(&mut w).1, 2007 + 1 + 4 + 7);

        w.worker.unload();
        assert_eq!(a.ask(&mut w).1, 0);
        // The engine is now one that `load` made, with the configured size.
        b.ask(&mut w);
        let before = a.ask(&mut w).1;
        assert!(before > 2000, "{before} tokens cached");
        let l = w.worker.loaded.as_ref().unwrap();
        assert_eq!(l.cache.kept().unwrap().count(), 2);
    }

    /// As in any request, a device error ends the engine, and the next request gets a new one. Any other failure to
    /// keep a conversation is nobody's loss but its own.
    #[test]
    fn a_conversation_that_cannot_be_kept_fails_only_if_the_device_did() {
        let mut w = Watch::keeping(Some(Status::Oom));
        let (mut a, mut b) = (Chat::new("a"), Chat::new("b"));
        for c in [&mut a, &mut b] {
            let (seen, cached) = c.ask(&mut w);
            assert!(seen.ends_with(&["done", "snapshot", "idle"]), "{seen:?}");
            assert_eq!(cached, 0);
        }
        assert_eq!(a.ask(&mut w).1, 0);

        let mut w = Watch::keeping(Some(Status::Device));
        let (mut a, mut b) = (Chat::new("a"), Chat::new("b"));
        a.ask(&mut w);
        assert_eq!(b.ask(&mut w).0, ["kv_save", "unloaded", "fail", "idle"]);
        assert_eq!(b.ask(&mut w).0, ["loaded", "done", "idle"]);
    }

    /// With `keep_ssd = 0` no folder is created even across switches and unloads; with `keep_ssd > 0`
    /// the active conversation is saved on clean unload and resumes after reloading.
    #[test]
    fn ssd_conversations_survive_unload_and_off_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let conv_dir = dir.path().join("conversations");
        let mut w = Watch::with(8192, None, None);
        w.worker.cfg.keep_ram = Some(0);
        w.worker.cfg.keep_ssd = 0;
        w.worker.cfg.conversations_dir = Some(conv_dir.clone());
        let (mut a, mut b) = (Chat::new("a"), Chat::new("b"));
        a.ask(&mut w);
        b.ask(&mut w);
        w.worker.unload_saving();
        assert!(!conv_dir.exists(), "off must create no folder");

        // Turn SSD keeping on: unload saves active conversation, reload restores it from SSD.
        w.worker.cfg.keep_ssd = 16 << 20;
        let (mut a, mut b) = (Chat::new("a"), Chat::new("b"));
        assert_eq!(a.ask(&mut w).1, 0);
        assert_eq!(b.ask(&mut w).1, 0);
        w.worker.unload_saving();
        assert!(conv_dir.is_dir());

        // After unload, reload picks up both A (saved on switch) and B (saved on unload) from SSD.
        assert_eq!(b.ask(&mut w).1, 2007);
        assert_eq!(a.ask(&mut w).1, 2007);
    }
}
