//! The pre-tokenizer: splits text into the "words" that BPE merges within.
//!
//! The patterns are those of `qwen_tokenizer.py`, which reproduces llama.cpp's `qwen2` and `qwen35`
//! pre-tokenizers. `\s` there is Python's `str.isspace`, which also counts U+001C to U+001F; the
//! regex crates' `\s` does not, so the class is widened here.

use fancy_regex::{Regex, RegexBuilder};

use crate::TokenizerError;

/// Raised from fancy-regex's default (1,000,000) so long whitespace runs still match.
const BACKTRACK_LIMIT: usize = 100_000_000;

/// Whitespace as Python's `re` sees it.
const WS: &str = r"\s\x1c-\x1f";

/// The pre-tokenizer kinds a GGUF `tokenizer.ggml.pre` may name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreKind {
    Qwen2,
    Qwen35,
    /// `qwen35`'s regex; llama.cpp also sets `ignore_merges` for it, which the BPE here always does.
    Qwen4,
}

impl PreKind {
    pub(crate) fn parse(name: &str) -> Result<Self, TokenizerError> {
        match name {
            "qwen2" => Ok(PreKind::Qwen2),
            "qwen35" => Ok(PreKind::Qwen35),
            "qwen4" => Ok(PreKind::Qwen4),
            other => Err(TokenizerError::Unsupported(format!(
                "pre-tokenizer type `{other}` (only qwen2, qwen35 and qwen4 are supported)"
            ))),
        }
    }
}

pub(crate) struct PreTokenizer {
    re: Regex,
}

impl PreTokenizer {
    pub(crate) fn new(kind: PreKind) -> Self {
        Self::with_backtrack_limit(kind, BACKTRACK_LIMIT)
    }

    pub(crate) fn with_backtrack_limit(kind: PreKind, limit: usize) -> Self {
        let contractions = r"'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]";
        // qwen35 and qwen4 let combining marks continue a word; qwen2 does not.
        let (word_lead, word) = match kind {
            PreKind::Qwen35 | PreKind::Qwen4 => (r"[^\r\n\p{L}\p{N}]?", r"[\p{L}\p{M}]+"),
            PreKind::Qwen2 => (r"[^\r\n\p{L}\p{N}]?", r"[\p{L}]+"),
        };
        let other = match kind {
            PreKind::Qwen35 | PreKind::Qwen4 => format!(r" ?[^{WS}\p{{L}}\p{{M}}\p{{N}}]+[\r\n]*"),
            PreKind::Qwen2 => format!(r" ?[^{WS}\p{{L}}\p{{N}}]+[\r\n]*"),
        };
        let pattern = format!(
            r"{contractions}|{word_lead}{word}|[\p{{N}}]|{other}|[{WS}]*[\r\n]+|[{WS}]+(?![^{WS}])|[{WS}]+"
        );
        PreTokenizer {
            re: RegexBuilder::new(&pattern)
                .backtrack_limit(limit)
                .build()
                .expect("the pre-tokenizer pattern is a constant"),
        }
    }

    /// The words of `text`, in order; together they cover it exactly.
    ///
    /// If the regex engine gives up (its backtracking limit), the rest of the text is split
    /// into whitespace and non-whitespace runs instead, so no text is ever lost.
    pub(crate) fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut words = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            match self.re.find_from_pos(text, pos) {
                Ok(Some(m)) if m.end() > pos => {
                    words.push(&text[m.start()..m.end()]);
                    pos = m.end();
                }
                Ok(_) => break,
                Err(_) => {
                    split_runs(&text[pos..], &mut words);
                    return words;
                }
            }
        }
        words
    }
}

/// The fallback split: maximal runs of whitespace and of everything else.
fn split_runs<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let mut start = 0;
    let mut prev: Option<bool> = None;
    for (i, c) in text.char_indices() {
        let ws = c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
        if prev.is_some_and(|p| p != ws) {
            out.push(&text[start..i]);
            start = i;
        }
        prev = Some(ws);
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_regex_error_never_loses_text() {
        let text = format!("head {}tail word\u{1c}x", " ".repeat(5000));
        // A limit this small makes the lookahead alternative fail.
        let tiny = PreTokenizer::with_backtrack_limit(PreKind::Qwen35, 10);
        let words = tiny.split(&text);
        assert_eq!(words.concat(), text, "the pieces cover the text");
        // The default limit copes and gives the same coverage.
        let normal = PreTokenizer::new(PreKind::Qwen35);
        assert_eq!(normal.split(&text).concat(), text);
    }

    #[test]
    fn the_error_path_is_really_taken() {
        let text = format!("a{}b", " ".repeat(5000));
        let tiny = PreTokenizer::with_backtrack_limit(PreKind::Qwen35, 10);
        assert!(tiny.re.find_from_pos(&text, 1).is_err());
    }
}
