//! Byte-level BPE tokenizer and chat template for Qwen GGUF models (architecture `qwen35`).
//!
//! Ported from `qwen_tokenizer.py` and `serve.py` (`ChatFormat`) in qwen-coder-kernel, whose
//! output matches llama.cpp's. The vocabulary, merges and chat template all come from the GGUF
//! metadata.

mod bpe;
mod pretok;
mod template;

pub use bpe::{Detokenizer, Tokenizer};
pub use template::{ChatTemplate, normalize_messages};

/// Why a tokenizer or chat template could not be built or used.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    /// A metadata key the tokenizer needs is not in the GGUF.
    #[error("GGUF has no `{0}`")]
    Missing(&'static str),
    /// A metadata key has the wrong type.
    #[error("GGUF `{key}` should be {expected}")]
    BadType {
        key: &'static str,
        expected: &'static str,
    },
    /// The vocabulary is inconsistent (for example it lacks a byte token).
    #[error("malformed tokenizer: {0}")]
    Malformed(String),
    /// A tokenizer type this crate does not implement.
    #[error("unsupported tokenizer: {0}")]
    Unsupported(String),
    /// The chat template failed to compile or render, or called `raise_exception`.
    #[error("chat template: {0}")]
    Template(String),
}
