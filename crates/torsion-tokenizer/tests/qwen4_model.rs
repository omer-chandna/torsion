//! Tests against the real Qwen4 35B-A3B GGUF (`TORSION_QWEN4_GGUF`): the tokenizer and the chat
//! template against the prompts llama.cpp saw (`bench/data/qwen4_35b_reference.json`).
//!
//! Each test prints a note and passes when the variable is unset, so CI stays green.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::{Value, json};
use torsion_gguf::GgufFile;
use torsion_tokenizer::{ChatTemplate, Tokenizer};

struct Fixture {
    tok: Tokenizer,
    template: ChatTemplate,
}

/// The fixture, or `None` (with a note) when `TORSION_QWEN4_GGUF` is unset.
fn fixture() -> Option<&'static Fixture> {
    static F: OnceLock<Option<Fixture>> = OnceLock::new();
    F.get_or_init(|| {
        let Some(path) = std::env::var_os("TORSION_QWEN4_GGUF").map(PathBuf::from) else {
            eprintln!("TORSION_QWEN4_GGUF is unset: skipping the Qwen4 model tests");
            return None;
        };
        let gguf = GgufFile::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Some(Fixture {
            tok: Tokenizer::from_gguf(&gguf).expect("tokenizer"),
            template: ChatTemplate::from_gguf(&gguf).expect("chat template"),
        })
    })
    .as_ref()
}

fn data(rel: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn ids(v: &Value) -> Vec<i32> {
    v.as_array()
        .expect("an array of ids")
        .iter()
        .map(|t| i32::try_from(t.as_i64().expect("an id")).expect("id fits i32"))
        .collect()
}

#[test]
fn qwen4_prompts_tokenize_like_llama_cpp() {
    let Some(f) = fixture() else { return };
    let reference = data("bench/data/qwen4_35b_reference.json");
    let tasks = reference["tasks"].as_array().expect("tasks");
    assert_eq!(tasks.len(), 6);
    for t in tasks {
        let text = t["prompt_text"].as_str().expect("prompt_text");
        assert_eq!(
            f.tok.encode(text),
            ids(&t["prompt_tokens"]),
            "task {}",
            t["name"]
        );
    }
}

#[test]
fn qwen4_template_renders_default_mode() {
    let Some(f) = fixture() else { return };
    let reference = data("bench/data/qwen4_35b_reference.json");
    let prompts = data("bench/data/coding_prompts.json");
    let tasks = reference["tasks"].as_array().expect("tasks");
    let chats = prompts["tasks"].as_array().expect("chats");
    assert_eq!(tasks.len(), chats.len());
    for (t, c) in tasks.iter().zip(chats) {
        assert_eq!(t["name"], c["name"]);
        let messages = c["messages"].as_array().expect("messages");
        let got = f.template.render(messages, None, &json!({})).unwrap();
        assert_eq!(
            got,
            t["prompt_text"].as_str().unwrap(),
            "task {}",
            t["name"]
        );
    }
}

#[test]
fn qwen4_template_thinking_off() {
    let Some(f) = fixture() else { return };
    let msgs = [json!({"role": "user", "content": "hi"})];
    let off = f
        .template
        .render(&msgs, None, &json!({"enable_thinking": false}))
        .unwrap();
    assert!(
        off.ends_with("<|im_start|>assistant\n<think></think>"),
        "{off}"
    );
    assert!(
        off.starts_with("<|im_start|>system\nReasoning effort is set to off."),
        "{off}"
    );
    let on = f.template.render(&msgs, None, &json!({})).unwrap();
    assert!(on.ends_with("<|im_start|>assistant\n<think>"), "{on}");
}

#[test]
fn qwen4_template_renders_tools_and_tool_results() {
    let Some(f) = fixture() else { return };
    let tools = vec![json!({"type": "function", "function": {
        "name": "read", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}},
            "required": ["filePath"]}}})];
    let msgs = [
        json!({"role": "user", "content": "Fix main.py"}),
        json!({"role": "assistant", "content": "Looking.", "reasoning_content": "need the file",
            "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "read", "arguments": json!({"filePath": "main.py"}).to_string()}}]}),
        json!({"role": "tool", "tool_call_id": "c1", "content": "print('hi'"}),
    ];
    let text = f.template.render(&msgs, Some(&tools), &json!({})).unwrap();
    assert!(text.contains("# Tools"), "{text}");
    assert!(
        text.contains(
            "<think>need the file</think>Looking.<tool_call>\n<function=read>\n<parameter=filePath>\nmain.py\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        ),
        "{text}"
    );
    assert!(
        text.contains("<|im_start|>tool\nprint('hi'\n<|im_end|>\n"),
        "{text}"
    );
    assert!(text.ends_with("<|im_start|>assistant\n<think>"), "{text}");
}
