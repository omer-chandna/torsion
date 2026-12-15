//! A GPU smoke test of the server on the real `qwen35` / `cuda` engine.
//!
//! Ignored by default: it needs an NVIDIA GPU (sm_80 or newer), a `cuda` build, and the Qwen3.8 9B
//! GGUF named by `TORSION_QWEN35_GGUF`. Run it in a release build:
//! `cargo test -p torsion-server --features cuda --release -- --ignored`.
//!
//! It holds `GPU` while it runs: two 9B instances do not fit in 8 GB.
#![cfg(feature = "cuda")]

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use common::{post_json, request};
use serde_json::{Value, json};
use torsion_server::{AppState, ModelSource, ModelSpec, ServeError, ServerConfig, router};
use torsion_sys::plugin::CudaPlugin;

static GPU: Mutex<()> = Mutex::new(());

fn gpu() -> MutexGuard<'static, ()> {
    // A failed test must not poison the lock for the others.
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

struct Qwen35 {
    gguf: PathBuf,
}

impl ModelSource for Qwen35 {
    fn resolve(&self, name: &str) -> Result<ModelSpec, ServeError> {
        if name != "qwen35" {
            return Err(ServeError::UnknownModel(name.into()));
        }
        let plugin = CudaPlugin::load().map_err(|e| ServeError::Load(e.to_string()))?;
        let engine = plugin
            .engines()
            .into_iter()
            .find(|d| d.name() == "qwen35")
            .ok_or_else(|| ServeError::Load("the CUDA plugin lists no qwen35 engine".into()))?;
        Ok(ModelSpec {
            name: name.into(),
            gguf: self.gguf.clone(),
            engine,
        })
    }

    fn list(&self) -> Vec<String> {
        vec!["qwen35".into()]
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a GPU and TORSION_QWEN35_GGUF"]
async fn chat_completion_streaming_equals_non_streaming() {
    let _gpu = gpu();
    let gguf = std::env::var_os("TORSION_QWEN35_GGUF")
        .map(PathBuf::from)
        .expect("set TORSION_QWEN35_GGUF to the Qwen3.8 9B GGUF (architecture qwen35)");
    let cfg = ServerConfig {
        port: 0,
        ctx: 4096,
        ..ServerConfig::default()
    };
    let source: Arc<dyn ModelSource> = Arc::new(Qwen35 { gguf });
    let state = AppState::new(&cfg, source).unwrap();
    let listener = torsion_server::bind(&cfg).await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router(state)).await });

    let body = json!({"model": "qwen35", "max_tokens": 48,
        "messages": [{"role": "user", "content": "Write a one-line Python function that adds two numbers."}]});
    let (status, whole) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{whole}");
    let text = whole["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    let reasoning = whole["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or("");
    assert!(!(text.is_empty() && reasoning.is_empty()), "{whole}");
    assert!(whole["usage"]["completion_tokens"].as_u64().unwrap() > 0);

    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let events = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&streamed.to_string()),
    )
    .await
    .events()
    .await;
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let field = |name: &str| -> String {
        chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"][name].as_str())
            .collect()
    };
    assert_eq!(field("content"), text);
    assert_eq!(field("reasoning_content"), reasoning);
}
