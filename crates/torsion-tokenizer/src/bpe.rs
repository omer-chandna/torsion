//! Byte-level BPE, ported from `QwenTokenizer` and `StreamDecoder` in `qwen_tokenizer.py`.

use std::collections::HashMap;
use std::sync::Mutex;

use fancy_regex::Regex;
use torsion_gguf::{GgufFile, Value};

use crate::TokenizerError;
use crate::pretok::{PreKind, PreTokenizer};

/// The cache stops growing here, as in the Python source.
const CACHE_LIMIT: usize = 500_000;
/// Longer words are not cached: a request can hold one of up to the server's body limit, and the
/// cache keeps what it stores for the life of the tokenizer. Real words are far shorter.
const CACHE_WORD_BYTES: usize = 256;
/// `token_type` of an ordinary token; every other type is matched as a special token.
const TYPE_NORMAL: i64 = 1;

/// GPT-2's byte to printable-char table.
fn byte_chars() -> [char; 256] {
    let mut keep: Vec<u32> = (0x21..=0x7E)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut chars = keep.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !keep.contains(&b) {
            keep.push(b);
            chars.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in keep.into_iter().zip(chars) {
        table[b as usize] = char::from_u32(c).expect("table values are scalar values");
    }
    table
}

fn array<'a>(
    file: &'a GgufFile,
    key: &'static str,
    expected: &'static str,
) -> Result<Option<&'a [Value]>, TokenizerError> {
    match file.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_array()
            .map(Some)
            .ok_or(TokenizerError::BadType { key, expected }),
    }
}

fn string_array(file: &GgufFile, key: &'static str) -> Result<Option<Vec<String>>, TokenizerError> {
    let bad = TokenizerError::BadType {
        key,
        expected: "an array of strings",
    };
    match array(file, key, "an array of strings")? {
        None => Ok(None),
        Some(a) => a
            .iter()
            .map(|v| v.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .map(Some)
            .ok_or(bad),
    }
}

/// A byte-level BPE tokenizer built from a GGUF's `tokenizer.ggml.*` metadata.
pub struct Tokenizer {
    tokens: Vec<String>,
    vocab: HashMap<String, i32>,
    /// `"a b"` merge line to its rank (position in the merge list).
    ranks: HashMap<String, u32>,
    /// Token text to id, for the tokens matched verbatim in text.
    special: HashMap<String, i32>,
    is_special: Vec<bool>,
    /// Matches any special token, longest first. `None` when there are none.
    split: Option<Regex>,
    pre: PreTokenizer,
    encode_byte: [char; 256],
    decode_char: HashMap<char, u8>,
    /// The ids of the 256 byte tokens, by byte value.
    byte_ids: [i32; 256],
    stops: Vec<i32>,
    cache: Mutex<HashMap<String, Vec<i32>>>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab", &self.tokens.len())
            .field("merges", &self.ranks.len())
            .finish()
    }
}

impl Tokenizer {
    /// Build a tokenizer from `tokenizer.ggml.{tokens,token_type,merges,pre,eos_token_id}`.
    ///
    /// Only the `qwen2`, `qwen35` and `qwen4` pre-tokenizers exist; a missing type means `qwen2`, as in
    /// the Python source.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, TokenizerError> {
        if let Some(m) = file.get("tokenizer.ggml.model") {
            match m.as_str() {
                Some("gpt2") => {}
                Some(other) => {
                    return Err(TokenizerError::Unsupported(format!(
                        "tokenizer model `{other}` (only the byte-level BPE `gpt2` is supported)"
                    )));
                }
                None => {
                    return Err(TokenizerError::BadType {
                        key: "tokenizer.ggml.model",
                        expected: "a string",
                    });
                }
            }
        }
        let pre = match file.get("tokenizer.ggml.pre") {
            None => PreKind::Qwen2,
            Some(v) => PreKind::parse(v.as_str().ok_or(TokenizerError::BadType {
                key: "tokenizer.ggml.pre",
                expected: "a string",
            })?)?,
        };
        let tokens = string_array(file, "tokenizer.ggml.tokens")?
            .ok_or(TokenizerError::Missing("tokenizer.ggml.tokens"))?;
        let merges = string_array(file, "tokenizer.ggml.merges")?
            .ok_or(TokenizerError::Missing("tokenizer.ggml.merges"))?;
        let types: Vec<i64> =
            match array(file, "tokenizer.ggml.token_type", "an array of integers")? {
                None => vec![TYPE_NORMAL; tokens.len()],
                Some(a) => a
                    .iter()
                    .map(Value::as_i64)
                    .collect::<Option<Vec<_>>>()
                    .ok_or(TokenizerError::BadType {
                        key: "tokenizer.ggml.token_type",
                        expected: "an array of integers",
                    })?,
            };
        if types.len() != tokens.len() {
            return Err(TokenizerError::Malformed(format!(
                "{} token types for {} tokens",
                types.len(),
                tokens.len()
            )));
        }
        if i32::try_from(tokens.len()).is_err() {
            return Err(TokenizerError::Malformed("vocabulary too large".into()));
        }

        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            // The Python dict keeps the last id of a repeated token.
            vocab.insert(t.clone(), i as i32);
        }
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.into_iter().enumerate() {
            ranks.insert(m, i as u32);
        }
        let mut special = HashMap::new();
        let mut is_special = vec![false; tokens.len()];
        for (i, t) in tokens.iter().enumerate() {
            if types[i] != TYPE_NORMAL && !t.is_empty() {
                special.insert(t.clone(), i as i32);
            }
        }
        // Special ids are those of the surviving dictionary entries, as in Python.
        for id in special.values() {
            is_special[*id as usize] = true;
        }
        let split = if special.is_empty() {
            None
        } else {
            let mut alts: Vec<&String> = special.keys().collect();
            alts.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            let pattern = alts
                .iter()
                .map(|t| fancy_regex::escape(t).into_owned())
                .collect::<Vec<_>>()
                .join("|");
            Some(
                Regex::new(&pattern)
                    .map_err(|e| TokenizerError::Malformed(format!("special tokens: {e}")))?,
            )
        };

        let encode_byte = byte_chars();
        let mut decode_char = HashMap::with_capacity(256);
        let mut byte_ids = [0i32; 256];
        for (b, c) in encode_byte.iter().enumerate() {
            decode_char.insert(*c, b as u8);
            let mut buf = [0u8; 4];
            byte_ids[b] = *vocab.get(&*c.encode_utf8(&mut buf)).ok_or_else(|| {
                TokenizerError::Malformed(format!("the vocabulary has no token for byte {b:#04x}"))
            })?;
        }

        let mut stops = Vec::new();
        for name in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&id) = vocab.get(name) {
                stops.push(id);
            }
        }
        if let Some(v) = file.get("tokenizer.ggml.eos_token_id") {
            let eos =
                v.as_i64()
                    .and_then(|x| i32::try_from(x).ok())
                    .ok_or(TokenizerError::BadType {
                        key: "tokenizer.ggml.eos_token_id",
                        expected: "an integer",
                    })?;
            stops.push(eos);
        }
        stops.sort_unstable();
        stops.dedup();

        Ok(Tokenizer {
            tokens,
            vocab,
            ranks,
            special,
            is_special,
            split,
            pre: PreTokenizer::new(pre),
            encode_byte,
            decode_char,
            byte_ids,
            stops,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// The id of a token with exactly this text.
    pub fn id(&self, text: &str) -> Option<i32> {
        self.vocab.get(text).copied()
    }

    /// The number of tokens in the vocabulary.
    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    /// Ids that end a generation: `<|im_end|>`, `<|endoftext|>` and the GGUF's EOS, sorted.
    pub fn stop_ids(&self) -> &[i32] {
        &self.stops
    }

    /// Tokenize `text`. Special tokens written out in it (`<|im_start|>`, `<tool_call>`, ...)
    /// become their ids, as llama.cpp does when it tokenizes a chat prompt.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        let Some(split) = &self.split else {
            self.encode_plain(text, &mut out);
            return out;
        };
        let mut at = 0;
        for m in split.find_iter(text).map_while(Result::ok) {
            self.encode_plain(&text[at..m.start()], &mut out);
            out.push(self.special[m.as_str()]);
            at = m.end();
        }
        self.encode_plain(&text[at..], &mut out);
        out
    }

    /// How many words the merge cache holds (for tests).
    #[doc(hidden)]
    pub fn cached_words(&self) -> usize {
        self.cache.lock().unwrap().len()
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<i32>) {
        let mut word = String::new();
        for piece in self.pre.split(text) {
            word.clear();
            word.extend(piece.bytes().map(|b| self.encode_byte[b as usize]));
            self.bpe(&word, out);
        }
    }

    /// Merge the symbols of one pre-tokenized word and append the resulting ids.
    fn bpe(&self, word: &str, out: &mut Vec<i32>) {
        if let Some(hit) = self.cache.lock().unwrap().get(word) {
            out.extend_from_slice(hit);
            return;
        }
        let ids = self.bpe_uncached(word);
        out.extend_from_slice(&ids);
        // One char of `word` per byte of the text.
        if word.chars().count() > CACHE_WORD_BYTES {
            return;
        }
        let mut cache = self.cache.lock().unwrap();
        if cache.len() < CACHE_LIMIT {
            cache.insert(word.to_owned(), ids);
        }
    }

    fn bpe_uncached(&self, word: &str) -> Vec<i32> {
        if let Some(&id) = self.vocab.get(word) {
            return vec![id];
        }
        let mut parts: Vec<String> = word.chars().map(String::from).collect();
        let mut key = String::new();
        while parts.len() > 1 {
            // The lowest-ranked adjacent pair; the leftmost one on a tie.
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len() - 1 {
                key.clear();
                key.push_str(&parts[i]);
                key.push(' ');
                key.push_str(&parts[i + 1]);
                if let Some(&r) = self.ranks.get(&key)
                    && best.is_none_or(|(b, _)| r < b)
                {
                    best = Some((r, i));
                }
            }
            let Some((_, at)) = best else { break };
            let (a, b) = (parts[at].clone(), parts[at + 1].clone());
            let mut merged = Vec::with_capacity(parts.len() - 1);
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i] == a && parts[i + 1] == b {
                    merged.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    merged.push(std::mem::take(&mut parts[i]));
                    i += 1;
                }
            }
            parts = merged;
        }
        let mut ids = Vec::with_capacity(parts.len());
        for p in &parts {
            match self.vocab.get(p) {
                Some(&t) => ids.push(t),
                // An unmergeable symbol: fall back to its single byte tokens. Every char of a
                // word is a byte char, so each has one.
                None => ids.extend(
                    p.chars()
                        .map(|c| self.byte_ids[self.decode_char[&c] as usize]),
                ),
            }
        }
        ids
    }

    /// The bytes one token stands for. Special tokens are their text; an id outside the
    /// vocabulary is nothing.
    fn token_bytes(&self, id: i32, out: &mut Vec<u8>) {
        let Some(tok) = usize::try_from(id).ok().and_then(|i| self.tokens.get(i)) else {
            return;
        };
        if self.is_special[id as usize] {
            out.extend_from_slice(tok.as_bytes());
            return;
        }
        for c in tok.chars() {
            match self.decode_char.get(&c) {
                Some(&b) => out.push(b),
                None => {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }

    /// The text of `ids`. Bytes that are not valid UTF-8 become U+FFFD.
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            self.token_bytes(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// A streaming decoder over this tokenizer.
    pub fn detokenizer(&self) -> Detokenizer<'_> {
        Detokenizer {
            tok: self,
            buf: Vec::new(),
        }
    }
}

/// Incremental decoding: feed ids as they are generated, get back the text that is complete.
///
/// A multi-byte character can span several tokens. Its unfinished bytes are held back until the
/// rest arrives, so the text returned never ends inside a UTF-8 sequence. Call
/// [`finish`](Self::finish) at the end to flush what is left.
pub struct Detokenizer<'a> {
    tok: &'a Tokenizer,
    buf: Vec<u8>,
}

impl Detokenizer<'_> {
    /// Add `ids` and return the newly completed text.
    pub fn feed(&mut self, ids: &[i32]) -> String {
        for &id in ids {
            self.tok.token_bytes(id, &mut self.buf);
        }
        let mut cut = self.buf.len();
        // Hold back up to 3 bytes of an unfinished multi-byte character.
        for back in 1..=self.buf.len().min(4) {
            let b = self.buf[self.buf.len() - back];
            if b & 0xC0 == 0x80 {
                continue;
            }
            let need = match b {
                _ if b & 0xE0 == 0xC0 => 2,
                _ if b & 0xF0 == 0xE0 => 3,
                _ if b & 0xF8 == 0xF0 => 4,
                _ => 1,
            };
            if need > back {
                cut = self.buf.len() - back;
            }
            break;
        }
        let text = String::from_utf8_lossy(&self.buf[..cut]).into_owned();
        self.buf.drain(..cut);
        text
    }

    /// Flush the held-back bytes (an unfinished character becomes U+FFFD).
    pub fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        text
    }
}
