//! The chat template: the GGUF's Jinja template rendered with minijinja, and the message
//! normalization of `serve.py`.

use minijinja::value::Kwargs;
use minijinja::{Environment, Error, ErrorKind, State, Value as JValue};
use serde_json::{Map, Value, json};
use torsion_gguf::GgufFile;

use crate::TokenizerError;

/// Python's `str.isspace`, which counts U+001C to U+001F as well as Unicode whitespace.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::Bool(true)) => true,
    }
}

/// `_text` in `serve.py`: message content as plain text.
fn text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter(|p| p.is_object() && p.get("type").is_none_or(|t| t == "text"))
            .map(|p| p.get("text").and_then(Value::as_str).unwrap_or(""))
            .collect(),
        _ => String::new(),
    }
}

/// OpenAI chat messages to what the Qwen template expects: one leading system message,
/// tool-call arguments as objects, text-only content. Ported from `normalize_messages`.
///
/// A late system message becomes a user turn instead of breaking the template, and a
/// conversation with no user message gets a `Continue.` one.
pub fn normalize_messages(messages: &[Value]) -> Vec<Value> {
    let mut system: Vec<String> = Vec::new();
    let mut rest: Vec<Value> = Vec::new();
    for m in messages {
        let role = m.get("role");
        if matches!(role.and_then(Value::as_str), Some("system" | "developer")) {
            let t = text(m.get("content"));
            let t = t.trim_matches(is_py_space);
            if !t.is_empty() {
                if rest.is_empty() {
                    system.push(t.to_owned());
                } else {
                    rest.push(json!({"role": "user", "content": t}));
                }
            }
            continue;
        }
        let mut out = Map::new();
        out.insert("role".into(), role.cloned().unwrap_or(Value::Null));
        out.insert("content".into(), Value::String(text(m.get("content"))));
        if role.and_then(Value::as_str) == Some("assistant") {
            if truthy(m.get("reasoning_content")) {
                out.insert("reasoning_content".into(), m["reasoning_content"].clone());
            }
            let calls: Vec<Value> = m
                .get("tool_calls")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(normalize_call).collect())
                .unwrap_or_default();
            if !calls.is_empty() {
                out.insert("tool_calls".into(), Value::Array(calls));
            }
        }
        rest.push(Value::Object(out));
    }
    let mut msgs = Vec::with_capacity(rest.len() + 2);
    if !system.is_empty() {
        msgs.push(json!({"role": "system", "content": system.join("\n\n")}));
    }
    msgs.extend(rest);
    if !msgs.iter().any(|m| m["role"] == "user") {
        msgs.push(json!({"role": "user", "content": "Continue."}));
    }
    msgs
}

fn normalize_call(tc: &Value) -> Value {
    let f = tc.get("function").unwrap_or(tc);
    let args = match f.get("arguments") {
        None => Value::Object(Map::new()),
        Some(Value::String(s)) if s.trim_matches(is_py_space).is_empty() => {
            Value::Object(Map::new())
        }
        Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({"input": s})),
        Some(v) => v.clone(),
    };
    let args = if args.is_object() {
        args
    } else {
        json!({"input": args})
    };
    json!({"name": f.get("name").and_then(Value::as_str).unwrap_or(""), "arguments": args})
}

/// `json.dumps(x, ensure_ascii=False)`: `, ` and `: ` separators, no HTML escaping.
struct PyJson;

impl serde_json::ser::Formatter for PyJson {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(b": ")
    }
}

fn tojson(v: JValue) -> Result<String, Error> {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PyJson);
    serde::Serialize::serialize(&v, &mut ser)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    String::from_utf8(buf).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))
}

/// Python's `str(x)` for the scalar kinds that reach `| string` in the template.
fn py_string(v: JValue) -> String {
    use minijinja::value::ValueKind;
    match v.kind() {
        ValueKind::Bool => if v.is_true() { "True" } else { "False" }.into(),
        ValueKind::None => "None".into(),
        ValueKind::Undefined => String::new(),
        _ => v.to_string(),
    }
}

/// The Python methods the Qwen templates call on strings and dicts.
fn string_method(_: &State, value: &JValue, name: &str, args: &[JValue]) -> Result<JValue, Error> {
    if value.kind() == minijinja::value::ValueKind::Map {
        return map_method(value, name, args);
    }
    let Some(s) = value.as_str() else {
        return Err(Error::from(ErrorKind::UnknownMethod));
    };
    let arg = |i: usize| args.get(i).and_then(|a| a.as_str());
    let strip_set = |chars: Option<&str>| -> Box<dyn Fn(char) -> bool> {
        match chars {
            Some(set) => {
                let set = set.to_owned();
                Box::new(move |c| set.contains(c))
            }
            None => Box::new(is_py_space),
        }
    };
    Ok(match name {
        "startswith" => JValue::from(arg(0).is_some_and(|p| s.starts_with(p))),
        "endswith" => JValue::from(arg(0).is_some_and(|p| s.ends_with(p))),
        "lstrip" => JValue::from(s.trim_start_matches(strip_set(arg(0)))),
        "rstrip" => JValue::from(s.trim_end_matches(strip_set(arg(0)))),
        "strip" => JValue::from(s.trim_matches(strip_set(arg(0)))),
        "split" => match arg(0) {
            Some(sep) if !sep.is_empty() => JValue::from_iter(s.split(sep).map(JValue::from)),
            _ => JValue::from_iter(
                s.split(is_py_space)
                    .filter(|p| !p.is_empty())
                    .map(JValue::from),
            ),
        },
        _ => return Err(Error::from(ErrorKind::UnknownMethod)),
    })
}

/// `dict.get(key[, default])`: the entry, else the default, else `None`.
fn map_method(map: &JValue, name: &str, args: &[JValue]) -> Result<JValue, Error> {
    if name != "get" {
        return Err(Error::from(ErrorKind::UnknownMethod));
    }
    let Some(key) = args.first() else {
        return Err(Error::new(ErrorKind::MissingArgument, "get() needs a key"));
    };
    Ok(match map.get_item(key) {
        Ok(v) if !v.is_undefined() => v,
        _ => args.get(1).cloned().unwrap_or(JValue::from(())),
    })
}

/// minijinja has no `{% generation %}` tag (a Hugging Face extension that marks the assistant
/// tokens for training masks). It renders as its body, so the tags become `{% if true %}` and
/// `{% endif %}` with their whitespace control (`-`, `+`) kept.
fn lower_generation_tags(source: &str) -> String {
    let re = fancy_regex::Regex::new(r"\{%([-+]?)\s*(end)?generation\s*([-+]?)%\}")
        .expect("the tag pattern is a constant");
    re.replace_all(source, |c: &fancy_regex::Captures| {
        let tag = if c.get(2).is_some() {
            "endif"
        } else {
            "if true"
        };
        format!("{{%{} {tag} {}%}}", &c[1], &c[3])
    })
    .into_owned()
}

/// The chat template of a GGUF, with the globals and filters `ChatFormat` gives it.
pub struct ChatTemplate {
    env: Environment<'static>,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ChatTemplate")
    }
}

impl ChatTemplate {
    /// Compile `tokenizer.chat_template`.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, TokenizerError> {
        const KEY: &str = "tokenizer.chat_template";
        let source = file.get(KEY).ok_or(TokenizerError::Missing(KEY))?;
        let source = source.as_str().ok_or(TokenizerError::BadType {
            key: KEY,
            expected: "a string",
        })?;
        Self::new(source)
    }

    fn new(source: &str) -> Result<Self, TokenizerError> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.add_filter("tojson", |v: JValue, _kw: Kwargs| tojson(v));
        env.add_filter("string", py_string);
        env.add_function("raise_exception", |msg: String| -> Result<JValue, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.set_unknown_method_callback(string_method);
        env.add_template_owned("chat_template", lower_generation_tags(source))
            .map_err(|e| TokenizerError::Template(format!("{e:#}")))?;
        Ok(ChatTemplate { env })
    }

    /// Render the prompt for `messages` (OpenAI chat format) and `tools`, ending with the
    /// generation prompt. The messages are normalized first (see [`normalize_messages`]).
    ///
    /// `kwargs` are template variables such as `enable_thinking` or `reasoning_effort`: a JSON
    /// object, empty for the template's defaults. They cannot replace `messages`, `tools` or
    /// `add_generation_prompt`.
    pub fn render(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        kwargs: &Value,
    ) -> Result<String, TokenizerError> {
        let messages = normalize_messages(messages);
        let tools = tools.filter(|t| !t.is_empty());
        let tmpl = self
            .env
            .get_template("chat_template")
            .map_err(|e| TokenizerError::Template(format!("{e:#}")))?;
        let mut vars = match kwargs {
            Value::Object(o) => o.clone(),
            Value::Null => Map::new(),
            _ => {
                return Err(TokenizerError::Template(
                    "template kwargs must be an object".into(),
                ));
            }
        };
        vars.insert("messages".into(), Value::Array(messages));
        vars.insert(
            "tools".into(),
            tools.map_or(Value::Null, |t| t.to_vec().into()),
        );
        vars.insert("add_generation_prompt".into(), Value::Bool(true));
        tmpl.render(JValue::from_serialize(&vars))
            .map_err(|e| TokenizerError::Template(format!("{e:#}")))
    }
}
