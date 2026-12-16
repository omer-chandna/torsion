//! Output parsing for the chat server, ported from qwen-coder-kernel `adakernel/serve.py`
//! (`_convert`, `parse_tool_calls`, `OutputParser`).
//!
//! [`OutputParser`] splits the model's streamed text into user-visible content, reasoning
//! (`<think>...</think>`) and the tool-call section, holding back a suffix that could still become a
//! tag. [`parse_tool_calls`] turns the tool-call section into [`ToolCall`]s, typing each argument by
//! the tool's JSON schema.
//!
//! Differences from `serve.py` are listed in the task report. In short:
//! - `serve.py` has no `<think>` handling (it passes thinking through as content); this parser routes
//!   it to `reasoning`, as the plan asks.
//! - Malformed tool-call blocks are dropped by `serve.py`; [`extract_tool_calls`] also returns their
//!   text so the caller can show it as plain content.
//! - Python-only number and literal forms (`NaN`, huge ints, sets, ...) are handled as noted on
//!   [`convert`].

use serde_json::{Map, Number, Value};
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher, RandomState};

const TC_OPEN: &str = "<tool_call>";
const TC_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

// ------------------------------------------------------------------------------------ OutputParser

/// What one [`OutputParser::feed`] or [`OutputParser::flush`] released.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Delta {
    /// User-visible text.
    pub content: String,
    /// Text inside `<think>...</think>`.
    pub reasoning: String,
    /// Raw tool-call text (starting at `<tool_call>`), for the caller to collect.
    pub tool_text: String,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.reasoning.is_empty() && self.tool_text.is_empty()
    }
}

/// Splits streamed model text into content, reasoning and a trailing tool-call section.
///
/// The totals are public, as in `serve.py`: the server cuts `content` at a stop string.
#[derive(Debug, Default, Clone)]
pub struct OutputParser {
    /// All content released so far.
    pub content: String,
    /// All reasoning released so far.
    pub reasoning: String,
    /// The tool-call section, from the first `<tool_call>` on.
    pub tool_text: String,
    /// True once `<tool_call>` was seen; everything after it goes to `tool_text`.
    pub in_tools: bool,
    in_think: bool,
    held: String,
}

impl OutputParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// For a prompt that already ends with `<think>\n` (the Qwen generation prompt): the model emits
    /// the reasoning and only the closing tag.
    pub fn starting_in_think() -> Self {
        Self {
            in_think: true,
            ..Self::default()
        }
    }

    /// True while inside a `<think>` block.
    pub fn in_think(&self) -> bool {
        self.in_think
    }

    fn emit(&mut self, d: &mut Delta, s: &str) {
        if s.is_empty() {
            return;
        }
        if self.in_think {
            self.reasoning.push_str(s);
            d.reasoning.push_str(s);
        } else {
            self.content.push_str(s);
            d.content.push_str(s);
        }
    }

    pub fn feed(&mut self, text: &str) -> Delta {
        let mut d = Delta::default();
        if self.in_tools {
            self.tool_text.push_str(text);
            d.tool_text.push_str(text);
            return d;
        }
        let mut buf = std::mem::take(&mut self.held);
        buf.push_str(text);
        loop {
            let tags: [&str; 2] = if self.in_think {
                [TC_OPEN, THINK_CLOSE]
            } else {
                [TC_OPEN, THINK_OPEN]
            };
            let found = tags
                .iter()
                .filter_map(|t| buf.find(t).map(|i| (i, *t)))
                .min_by_key(|(i, _)| *i);
            match found {
                Some((i, TC_OPEN)) => {
                    let head = buf[..i].to_string();
                    self.emit(&mut d, &head);
                    self.in_tools = true;
                    self.tool_text = buf[i..].to_string();
                    d.tool_text = self.tool_text.clone();
                    return d;
                }
                Some((i, tag)) => {
                    let head = buf[..i].to_string();
                    self.emit(&mut d, &head);
                    self.in_think = !self.in_think;
                    buf = buf[i + tag.len()..].to_string();
                }
                None => {
                    // hold back a suffix that could still become a tag
                    let longest = tags.iter().map(|t| t.len()).max().unwrap_or(0) - 1;
                    let bytes = buf.as_bytes();
                    let keep = (1..=longest.min(bytes.len()))
                        .rev()
                        .find(|&k| {
                            tags.iter()
                                .any(|t| t.as_bytes().starts_with(&bytes[bytes.len() - k..]))
                        })
                        .unwrap_or(0);
                    let (emit, held) = buf.split_at(buf.len() - keep);
                    self.held = held.to_string();
                    self.emit(&mut d, emit);
                    return d;
                }
            }
        }
    }

    /// Releases whatever is held back (text that looked like the start of a tag but never became one).
    pub fn flush(&mut self) -> Delta {
        let mut d = Delta::default();
        let held = std::mem::take(&mut self.held);
        self.emit(&mut d, &held);
        d
    }
}

// ------------------------------------------------------------------------------------ tool calls

/// One parsed tool call, in the shape `serve.py` returns it: an id, the function name, and the
/// arguments. `serve.py` serialises the arguments to a JSON string for the OpenAI wire format; here
/// they stay a [`Value`] (an object with keys in the order the model wrote them) and
/// [`ToolCall::arguments_json`] gives the string.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// `call_` plus 24 hex digits.
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

impl ToolCall {
    /// The OpenAI `function.arguments` string. Compact JSON; non-ASCII text is not escaped, as with
    /// `json.dumps(..., ensure_ascii=False)`.
    pub fn arguments_json(&self) -> String {
        self.arguments.to_string()
    }
}

/// Result of [`extract_tool_calls`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParsedTools {
    pub calls: Vec<ToolCall>,
    /// Raw text of the `<tool_call>` blocks that held no `<function=...>`, for use as plain content.
    pub leftover: String,
}

fn call_id() -> String {
    // 96 random-ish bits without a rand dependency: RandomState is seeded from the OS per instance.
    let mut s = String::from("call_");
    for _ in 0..2 {
        let h = RandomState::new().build_hasher().finish();
        s.push_str(&format!("{h:016x}")[..12]);
    }
    s
}

/// `serve.py` `parse_tool_calls`.
pub fn parse_tool_calls(text: &str, tools: &[Value]) -> Vec<ToolCall> {
    extract_tool_calls(text, tools).calls
}

/// Splits a tool-call section whose last `<tool_call>` block has no `</tool_call>`: the text
/// before that block, and the block. A run that ended at its token limit there was cut off inside
/// the call, which is then no call at all.
pub fn split_cut_off_call(tool_text: &str) -> (&str, Option<&str>) {
    match tool_text.rfind(TC_OPEN) {
        Some(i) if !tool_text[i..].contains(TC_CLOSE) => (&tool_text[..i], Some(&tool_text[i..])),
        _ => (tool_text, None),
    }
}

/// Like [`parse_tool_calls`], and also returns the text of malformed blocks.
pub fn extract_tool_calls(text: &str, tools: &[Value]) -> ParsedTools {
    let mut schemas: HashMap<&str, &Value> = HashMap::new();
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        if let Some(name) = f.get("name").and_then(Value::as_str) {
            if let Some(props) = f.get("parameters").and_then(|p| p.get("properties")) {
                schemas.insert(name, props);
            } else {
                schemas.remove(name);
            }
        }
    }
    let mut out = ParsedTools::default();
    for raw in text.split(TC_OPEN).skip(1) {
        let block = raw.split(TC_CLOSE).next().unwrap_or("");
        let Some((name, body)) = find_function(block) else {
            out.leftover.push_str(TC_OPEN);
            out.leftover.push_str(raw);
            continue;
        };
        let props = schemas.get(name.as_str());
        let mut args = Map::new();
        for (key, val) in params(body) {
            let val = val.strip_prefix('\n').unwrap_or(val);
            let val = val.strip_suffix('\n').unwrap_or(val);
            let schema = props.and_then(|p| p.get(&key));
            args.insert(key, convert(val, schema));
        }
        out.calls.push(ToolCall {
            id: call_id(),
            name,
            arguments: Value::Object(args),
        });
    }
    out
}

/// Python `$` (no MULTILINE): the end of the text, or just before a final newline.
fn dollar(s: &str) -> usize {
    if s.ends_with('\n') {
        s.len() - 1
    } else {
        s.len()
    }
}

/// `<NAME>` after `tag`: name is one or more characters other than `>` and newline.
fn tag_name<'a>(s: &'a str, tag: &str, from: usize) -> Option<(usize, &'a str, usize)> {
    let mut at = from;
    while let Some(i) = s[at..].find(tag) {
        let start = at + i;
        let name_start = start + tag.len();
        let rest = &s[name_start..];
        let end = rest.find(['>', '\n']);
        if let Some(e) = end
            && e > 0
            && rest.as_bytes()[e] == b'>'
        {
            return Some((start, &rest[..e], name_start + e + 1));
        }
        at = name_start;
    }
    None
}

/// `<function=([^>\n]+)>(.*?)(?:</function>|$)` with DOTALL; returns (trimmed name, body).
fn find_function(block: &str) -> Option<(String, &str)> {
    let (_, name, body_start) = tag_name(block, "<function=", 0)?;
    let rest = &block[body_start..];
    let end = rest
        .find("</function>")
        .unwrap_or(rest.len())
        .min(dollar(rest));
    Some((name.trim().to_string(), &rest[..end]))
}

/// `<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)` over `body`.
fn params(body: &str) -> Vec<(String, &str)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some((_, name, vstart)) = tag_name(body, "<parameter=", pos) {
        let rest = &body[vstart..];
        let stop = [
            rest.find("</parameter>"),
            rest.find("<parameter="),
            rest.find("</function>"),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(rest.len())
        .min(dollar(rest));
        out.push((name.trim().to_string(), &rest[..stop]));
        pos = vstart
            + stop
            + if rest[stop..].starts_with("</parameter>") {
                "</parameter>".len()
            } else {
                0
            };
    }
    out
}

// ------------------------------------------------------------------------------------ _convert

/// Python `float(s)`: surrounding whitespace, `_` between digits, `inf`/`nan` spellings.
fn py_float(s: &str) -> Option<f64> {
    let s = s.trim();
    let b = s.as_bytes();
    if s.contains('_') {
        for (i, &c) in b.iter().enumerate() {
            if c == b'_'
                && !(i > 0
                    && b[i - 1].is_ascii_digit()
                    && b.get(i + 1).is_some_and(u8::is_ascii_digit))
            {
                return None;
            }
        }
    }
    s.replace('_', "").parse::<f64>().ok()
}

fn float_value(f: f64) -> Option<Value> {
    Number::from_f64(f).map(Value::Number)
}

/// `serve.py` `_convert`: type a parameter's text by its schema (`{"type": ...}`).
///
/// Observable differences from Python, none of which a schema-typed tool call should reach:
/// - `NaN`/`Infinity` (from `float()` or `json.loads`) stay as the original string; JSON cannot hold them.
/// - Integers beyond i64 become floats; Python keeps them exact.
/// - The `ast.literal_eval` fallback accepts lists, tuples, dicts, strings, numbers, `True`/`False`/`None`
///   (tuples become arrays, as `json.dumps` does). Sets, bytes, complex numbers, f-strings and
///   implicit string concatenation are not recognised and leave the text as is.
pub fn convert(value: &str, schema: Option<&Value>) -> Value {
    let mut t: Option<&str> = None;
    let mut known = true;
    match schema.and_then(|s| s.get("type")) {
        Some(Value::String(s)) => t = Some(s),
        Some(Value::Array(a)) => t = a.iter().filter_map(Value::as_str).find(|x| *x != "null"),
        Some(_) => known = false,
        None => {}
    }
    if !known {
        return Value::String(value.to_string());
    }
    if t == Some("string") {
        return Value::String(value.to_string());
    }
    if value.to_lowercase() == "null" {
        return Value::Null;
    }
    match t {
        Some("integer") | Some("number") => match py_float(value) {
            Some(f)
                if t == Some("integer")
                    && f.is_finite()
                    && f.fract() == 0.0
                    && f.abs() < 9.2e18 =>
            {
                Value::from(f as i64)
            }
            Some(f) => float_value(f).unwrap_or_else(|| Value::String(value.to_string())),
            None => Value::String(value.to_string()),
        },
        Some("boolean") => Value::Bool(matches!(
            value.trim().to_lowercase().as_str(),
            "true" | "1" | "yes"
        )),
        Some("object") | Some("array") | None => {
            if let Ok(v) = serde_json::from_str::<Value>(value) {
                return v;
            }
            if t.is_none() {
                return Value::String(value.to_string());
            }
            literal_eval(value).unwrap_or_else(|| Value::String(value.to_string()))
        }
        _ => Value::String(value.to_string()),
    }
}

/// A small `ast.literal_eval`.
fn literal_eval(s: &str) -> Option<Value> {
    let chars: Vec<char> = s.chars().collect();
    let mut p = Lit {
        c: &chars,
        i: 0,
        depth: 0,
    };
    let v = p.value()?;
    p.ws();
    (p.i == chars.len()).then_some(v)
}

struct Lit<'a> {
    c: &'a [char],
    i: usize,
    depth: usize,
}

impl Lit<'_> {
    fn ws(&mut self) {
        while self.c.get(self.i).is_some_and(|c| c.is_whitespace()) {
            self.i += 1;
        }
    }

    fn eat(&mut self, ch: char) -> bool {
        self.ws();
        if self.c.get(self.i) == Some(&ch) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn word(&mut self) -> String {
        let st = self.i;
        while self
            .c
            .get(self.i)
            .is_some_and(|c| c.is_alphanumeric() || *c == '_')
        {
            self.i += 1;
        }
        self.c[st..self.i].iter().collect()
    }

    fn value(&mut self) -> Option<Value> {
        self.depth += 1;
        let r = if self.depth > 64 {
            None
        } else {
            self.value_inner()
        };
        self.depth -= 1;
        r
    }

    fn value_inner(&mut self) -> Option<Value> {
        self.ws();
        match *self.c.get(self.i)? {
            '[' => {
                self.i += 1;
                Some(Value::Array(self.items(']')?))
            }
            '(' => {
                self.i += 1;
                let mut items = Vec::new();
                let mut comma = false;
                loop {
                    if self.eat(')') {
                        break;
                    }
                    items.push(self.value()?);
                    if self.eat(',') {
                        comma = true;
                    } else {
                        if !self.eat(')') {
                            return None;
                        }
                        break;
                    }
                }
                // `(x)` is just x; `(x,)` and `()` are tuples
                if items.len() == 1 && !comma {
                    items.pop()
                } else {
                    Some(Value::Array(items))
                }
            }
            '{' => {
                self.i += 1;
                let mut m = Map::new();
                loop {
                    if self.eat('}') {
                        break;
                    }
                    let k = match self.value()? {
                        Value::String(s) => s,
                        Value::Bool(b) => b.to_string(),
                        Value::Null => "null".into(),
                        Value::Number(n) => n.to_string(),
                        _ => return None,
                    };
                    if !self.eat(':') {
                        return None;
                    }
                    m.insert(k, self.value()?);
                    if !self.eat(',') {
                        if !self.eat('}') {
                            return None;
                        }
                        break;
                    }
                }
                Some(Value::Object(m))
            }
            q @ ('\'' | '"') => {
                self.i += 1;
                self.string(q)
            }
            c if c.is_ascii_digit() || c == '.' || c == '-' || c == '+' => self.number(),
            c if c.is_alphabetic() || c == '_' => match self.word().as_str() {
                "True" => Some(Value::Bool(true)),
                "False" => Some(Value::Bool(false)),
                "None" => Some(Value::Null),
                _ => None,
            },
            _ => None,
        }
    }

    fn items(&mut self, close: char) -> Option<Vec<Value>> {
        let mut items = Vec::new();
        loop {
            if self.eat(close) {
                return Some(items);
            }
            items.push(self.value()?);
            if !self.eat(',') {
                return self.eat(close).then_some(items);
            }
        }
    }

    fn string(&mut self, q: char) -> Option<Value> {
        let mut out = String::new();
        loop {
            let c = *self.c.get(self.i)?;
            self.i += 1;
            match c {
                c if c == q => return Some(Value::String(out)),
                '\n' => return None,
                '\\' => {
                    let e = *self.c.get(self.i)?;
                    self.i += 1;
                    match e {
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        'r' => out.push('\r'),
                        '\\' | '\'' | '"' => out.push(e),
                        '\n' => {}
                        'x' | 'u' | 'U' => {
                            let n = match e {
                                'x' => 2,
                                'u' => 4,
                                _ => 8,
                            };
                            let hex: String = self.c.get(self.i..self.i + n)?.iter().collect();
                            out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                            self.i += n;
                        }
                        _ => {
                            out.push('\\');
                            out.push(e);
                        }
                    }
                }
                c => out.push(c),
            }
        }
    }

    fn number(&mut self) -> Option<Value> {
        let st = self.i;
        while self.c.get(self.i).is_some_and(|c| matches!(c, '+' | '-')) {
            self.i += 1;
        }
        let digits = self.i;
        while self
            .c
            .get(self.i)
            .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_'))
        {
            // an exponent sign belongs to the number
            if matches!(self.c[self.i], 'e' | 'E')
                && matches!(self.c.get(self.i + 1), Some('+' | '-'))
            {
                self.i += 1;
            }
            self.i += 1;
        }
        let body: String = self.c[digits..self.i].iter().collect();
        if body.is_empty() || !body.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
            return None;
        }
        let neg = self.c[st..digits].iter().filter(|c| **c == '-').count() % 2 == 1;
        let clean = body.replace('_', "");
        if clean.bytes().all(|b| b.is_ascii_digit()) {
            let v = clean.parse::<i64>().ok().map(|n| if neg { -n } else { n });
            return v.map(Value::from).or_else(|| {
                float_value(clean.parse::<f64>().ok()? * if neg { -1.0 } else { 1.0 })
            });
        }
        let f: f64 = clean.parse().ok().filter(|f: &f64| f.is_finite())?;
        float_value(if neg { -f } else { f })
    }
}
