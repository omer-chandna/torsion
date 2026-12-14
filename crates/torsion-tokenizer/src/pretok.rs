//! The pre-tokenizer: splits text into the "words" that BPE merges within.
//!
//! The patterns are those of `qwen_tokenizer.py`, which reproduces llama.cpp's `qwen2` and `qwen35`
//! pre-tokenizers. `\s` there is Python's `str.isspace`, which also counts U+001C to U+001F; the
//! regex crates' `\s` does not, so the class is widened here.

use fancy_regex::Regex;

use crate::TokenizerError;

/// Whitespace as Python's `re` sees it.
const WS: &str = r"\s\x1c-\x1f";

/// The pre-tokenizer kinds a GGUF `tokenizer.ggml.pre` may name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreKind {
    Qwen2,
    Qwen35,
}

impl PreKind {
    pub(crate) fn parse(name: &str) -> Result<Self, TokenizerError> {
        match name {
            "qwen2" => Ok(PreKind::Qwen2),
            "qwen35" => Ok(PreKind::Qwen35),
            other => Err(TokenizerError::Unsupported(format!(
                "pre-tokenizer type `{other}` (only qwen2 and qwen35 are supported)"
            ))),
        }
    }
}

pub(crate) struct PreTokenizer {
    re: Regex,
}

impl PreTokenizer {
    pub(crate) fn new(kind: PreKind) -> Self {
        let contractions = r"'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]";
        // qwen35 lets combining marks continue a word; qwen2 does not.
        let (word_lead, word) = match kind {
            PreKind::Qwen35 => (r"[^\r\n\p{L}\p{N}]?", r"[\p{L}\p{M}]+"),
            PreKind::Qwen2 => (r"[^\r\n\p{L}\p{N}]?", r"[\p{L}]+"),
        };
        let other = match kind {
            PreKind::Qwen35 => format!(r" ?[^{WS}\p{{L}}\p{{M}}\p{{N}}]+[\r\n]*"),
            PreKind::Qwen2 => format!(r" ?[^{WS}\p{{L}}\p{{N}}]+[\r\n]*"),
        };
        let pattern = format!(
            r"{contractions}|{word_lead}{word}|[\p{{N}}]|{other}|[{WS}]*[\r\n]+|[{WS}]+(?![^{WS}])|[{WS}]+"
        );
        PreTokenizer {
            re: Regex::new(&pattern).expect("the pre-tokenizer pattern is a constant"),
        }
    }

    /// The words of `text`, in order; together they cover it exactly.
    pub(crate) fn split<'a>(&'a self, text: &'a str) -> impl Iterator<Item = &'a str> {
        // A match error here is the backtracking limit; treat the rest as one word rather
        // than losing text.
        self.re
            .find_iter(text)
            .map_while(Result::ok)
            .map(|m| m.as_str())
    }
}
