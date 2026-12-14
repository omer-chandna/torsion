//! Helpers the test crates share.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;

use torsion_gguf::GgufFile;

/// Token strings of the model's GGUF, to build prompts without the tokenizer (Task 6).
pub struct Vocab(HashMap<String, i32>);

impl Vocab {
    pub fn load() -> Self {
        let path = std::env::var_os("TORSION_QWEN35_GGUF")
            .map(PathBuf::from)
            .expect("set TORSION_QWEN35_GGUF to the Qwen3.8 9B GGUF (architecture qwen35)");
        let gguf = GgufFile::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let tokens = gguf
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .expect("the GGUF has tokenizer.ggml.tokens");
        Vocab(
            tokens
                .iter()
                .enumerate()
                .map(|(i, t)| (t.as_str().expect("token string").to_string(), i as i32))
                .collect(),
        )
    }

    /// The id of the token whose text is exactly `piece` (byte-level BPE: a space is `Ġ`, a
    /// newline `Ċ`).
    pub fn id(&self, piece: &str) -> i32 {
        *self
            .0
            .get(piece)
            .unwrap_or_else(|| panic!("no token {piece:?} in the vocabulary"))
    }

    /// Plain English words as one token each, the first without a leading space.
    pub fn words(&self, text: &str) -> Vec<i32> {
        text.split(' ')
            .enumerate()
            .map(|(i, w)| {
                self.id(&if i == 0 {
                    w.to_string()
                } else {
                    format!("Ġ{w}")
                })
            })
            .collect()
    }
}
