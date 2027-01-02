//! Helpers the test crates share.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use hyperburn_gguf::GgufFile;
use hyperburn_runtime::snap_points;
use hyperburn_tokenizer::{ChatTemplate, Tokenizer};
use serde_json::Value;

/// The model's tokenizer and chat template, to build prompts the way a server does.
pub struct ModelText {
    pub tok: Tokenizer,
    pub template: ChatTemplate,
    pub im_start: i32,
    /// The ids of `system`, `user` and `user\n<tool_response>`, which `snap_points` matches.
    pub system: Vec<i32>,
    pub user: Vec<i32>,
    pub tool_user: Vec<i32>,
}

impl ModelText {
    pub fn load() -> Self {
        let path = std::env::var_os("HYPERBURN_QWEN35_GGUF")
            .map(PathBuf::from)
            .expect("set HYPERBURN_QWEN35_GGUF to the Qwen3.8 9B GGUF (architecture qwen35)");
        let gguf = GgufFile::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
        let template = ChatTemplate::from_gguf(&gguf).expect("chat template");
        ModelText {
            im_start: tok.id("<|im_start|>").expect("<|im_start|>"),
            system: tok.encode("system"),
            user: tok.encode("user"),
            tool_user: tok.encode("user\n<tool_response>"),
            tok,
            template,
        }
    }

    /// The prompt ids of a chat, as a server renders and encodes them.
    pub fn render(&self, messages: &[Value], tools: Option<&[Value]>) -> Vec<i32> {
        let text = self
            .template
            .render(messages, tools, &serde_json::json!({}))
            .expect("render");
        self.tok.encode(&text)
    }

    /// The snapshot points of `ids`, matching ids as the runtime does.
    pub fn points(&self, ids: &[i32]) -> Vec<usize> {
        snap_points(
            ids,
            self.im_start,
            &self.system,
            &self.user,
            &self.tool_user,
        )
    }

    /// `ChatFormat.snap_points` of serve.py, which decodes the ids after each `<|im_start|>`.
    pub fn points_by_text(&self, ids: &[i32]) -> Vec<usize> {
        let starts: Vec<usize> = (0..ids.len())
            .filter(|&i| ids[i] == self.im_start)
            .collect();
        let mut pts = Vec::new();
        if starts.len() >= 2 {
            pts.push(starts[1]);
        }
        let mut last_user = None;
        for (j, &i) in starts[..starts.len().saturating_sub(1)].iter().enumerate() {
            let head = self.tok.decode(&ids[i + 1..ids.len().min(i + 5)]);
            if head.starts_with("user") && !head.starts_with("user\n<tool_response>") {
                last_user = Some(j);
            }
        }
        if let Some(j) = last_user {
            pts.push(starts[j + 1]);
        }
        if let Some(&last) = starts.last() {
            pts.push(last);
        }
        pts.sort_unstable();
        pts.dedup();
        pts
    }
}

/// A JSON file of the repository, by path relative to the runtime crate.
pub fn read_json(rel: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}
