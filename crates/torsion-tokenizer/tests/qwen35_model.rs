//! Tests against the real Qwen3.8 9B GGUF (`TORSION_QWEN35_GGUF`). Ignored by default.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use serde_json::{Value, json};
use torsion_gguf::GgufFile;
use torsion_tokenizer::{ChatTemplate, Tokenizer};

fn model_path() -> PathBuf {
    std::env::var_os("TORSION_QWEN35_GGUF")
        .map(PathBuf::from)
        .expect("set TORSION_QWEN35_GGUF to the Qwen3.8 9B GGUF (architecture qwen35)")
}

struct Fixture {
    tok: Tokenizer,
    template: ChatTemplate,
}

fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let path = model_path();
        let gguf = GgufFile::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Fixture {
            tok: Tokenizer::from_gguf(&gguf).expect("tokenizer"),
            template: ChatTemplate::from_gguf(&gguf).expect("chat template"),
        }
    })
}

fn data(rel: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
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

fn tools() -> Vec<Value> {
    vec![
        json!({"type": "function", "function": {
            "name": "read", "description": "Read a file",
            "parameters": {"type": "object", "properties": {
                "filePath": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "integer"}},
                "required": ["filePath"]}}}),
        json!({"type": "function", "function": {
            "name": "edit", "description": "Edit a file",
            "parameters": {"type": "object", "properties": {
                "filePath": {"type": "string"}, "oldString": {"type": "string"},
                "newString": {"type": "string"}, "replaceAll": {"type": "boolean"}}}}}),
        json!({"type": "function", "function": {
            "name": "todowrite", "description": "Write todos",
            "parameters": {"type": "object", "properties": {
                "todos": {"type": "array", "items": {"type": "object"}}}}}}),
    ]
}

/// The agent session of `test_serve.py`: two system messages, then a tool loop and a follow-up.
fn conversation() -> (Vec<Value>, Vec<Value>) {
    let sys = vec![
        json!({"role": "system", "content": "You are opencode, a coding agent."}),
        json!({"role": "system", "content": "Working directory: C:/proj"}),
    ];
    let msgs = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "Fix the bug in main.py"}]}),
        json!({"role": "assistant", "content": "Let me look.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read",
                "arguments": json!({"filePath": "main.py"}).to_string()}}]}),
        json!({"role": "tool", "tool_call_id": "c1", "content": "print('hi'\n"}),
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "edit",
                "arguments": json!({"filePath": "main.py", "oldString": "print('hi'",
                    "newString": "print('hi')"}).to_string()}}]}),
        json!({"role": "tool", "tool_call_id": "c2", "content": "ok"}),
        json!({"role": "assistant", "content": "Fixed the missing parenthesis."}),
        json!({"role": "user", "content": "Thanks, now add a test."}),
    ];
    (sys, msgs)
}

#[test]
#[ignore = "needs TORSION_QWEN35_GGUF"]
fn render_has_tools_and_calls() {
    let f = fixture();
    let (sys, msgs) = conversation();
    let all: Vec<Value> = sys.into_iter().chain(msgs.into_iter().take(3)).collect();
    let text = f.template.render(&all, Some(&tools()), &json!({})).unwrap();
    assert!(text.starts_with("<|im_start|>system\n# Tools"), "{text}");
    assert!(text.contains(r#""name": "read""#));
    assert!(text.contains("Working directory: C:/proj"));
    assert!(
        text.contains("<tool_call>\n<function=read>\n<parameter=filePath>\nmain.py\n</parameter>")
    );
    assert!(
        text.contains("<|im_start|>user\n<tool_response>\nprint('hi'\n</tool_response><|im_end|>")
    );
    assert!(text.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

#[test]
#[ignore = "needs TORSION_QWEN35_GGUF"]
fn chat_prompts_match_reference_ids() {
    let f = fixture();
    let prompts = data("../../bench/data/coding_prompts.json");
    let reference = data("../../bench/data/qwen38_9b_reference.json");
    let tasks = prompts["tasks"].as_array().expect("tasks");
    assert_eq!(tasks.len(), 6);
    for task in tasks {
        let name = task["name"].as_str().unwrap();
        let messages = task["messages"].as_array().expect("messages");
        let want = reference["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == *name)
            .unwrap_or_else(|| panic!("no reference for {name}"));
        let got = f
            .tok
            .encode(&f.template.render(messages, None, &json!({})).unwrap());
        assert_eq!(got, ids(&want["prompt_ids"]), "prompt ids of {name}");
    }
}

#[test]
#[ignore = "needs TORSION_QWEN35_GGUF"]
fn tricky_strings_match_python_tokenizer() {
    let f = fixture();
    let table = data("tests/data/qwen35_tricky.json");
    let cases = table["cases"].as_array().expect("cases");
    assert!(cases.len() >= 30);
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let want = ids(&case["ids"]);
        assert_eq!(f.tok.encode(text), want, "encode of {text:?}");
        // Special tokens decode to their text, so the round trip holds for every string.
        assert_eq!(f.tok.decode(&want), text, "decode of {text:?}");
    }
}

#[test]
#[ignore = "needs TORSION_QWEN35_GGUF"]
fn rendered_chats_match_python() {
    let f = fixture();
    let table = data("tests/data/qwen35_render.json");
    for case in table["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().unwrap();
        let messages = case["messages"].as_array().unwrap();
        let tools = case["tools"].as_array();
        let text = f
            .template
            .render(messages, tools.map(Vec::as_slice), &json!({}))
            .unwrap();
        assert_eq!(
            text,
            case["text"].as_str().unwrap(),
            "rendered text of {name}"
        );
        assert_eq!(f.tok.encode(&text), ids(&case["ids"]), "ids of {name}");
    }
}

#[test]
#[ignore = "needs TORSION_QWEN35_GGUF"]
fn stop_ids_are_the_chat_end_tokens() {
    let f = fixture();
    let end = f.tok.id("<|im_end|>").expect("<|im_end|>");
    assert!(f.tok.stop_ids().contains(&end));
    assert!(
        f.tok
            .stop_ids()
            .contains(&f.tok.id("<|endoftext|>").unwrap())
    );
}

/// `llama-tokenize` of `text`, or `None` (with a note) when `LLAMA_CPP_BIN` is unset.
fn llama_tokenize(text: &str) -> Option<Vec<i32>> {
    let Some(bin) = std::env::var_os("LLAMA_CPP_BIN") else {
        eprintln!(
            "skipping: set LLAMA_CPP_BIN to a llama.cpp bin folder to compare with llama-tokenize"
        );
        return None;
    };
    let file = std::env::temp_dir().join(format!("torsion-tokenize-{}.txt", std::process::id()));
    std::fs::write(&file, text).unwrap();
    let out = Command::new(Path::new(&bin).join("llama-tokenize"))
        .args(["-m"])
        .arg(model_path())
        .arg("-f")
        .arg(&file)
        .args(["--ids", "--log-disable", "--no-escape"])
        .stdin(Stdio::null())
        .output()
        .expect("run llama-tokenize");
    let _ = std::fs::remove_file(&file);
    assert!(
        out.status.success(),
        "llama-tokenize failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let line = stdout
        .lines()
        .rfind(|l| l.trim_start().starts_with('['))
        .expect("llama-tokenize printed an id list");
    Some(ids(&serde_json::from_str(line).unwrap()))
}

#[test]
#[ignore = "needs TORSION_QWEN35_GGUF and LLAMA_CPP_BIN"]
fn tokenizer_matches_llama_cpp() {
    let f = fixture();
    let (sys, msgs) = conversation();
    let all: Vec<Value> = sys.into_iter().chain(msgs).collect();
    let mut text = f.template.render(&all, Some(&tools()), &json!({})).unwrap();
    text += "naïve café 日本語 😀 x²  \r\n\t end";
    // Plenty of real code and prose, as the Python test does with serve.py.
    for src in [
        include_str!("../src/bpe.rs"),
        include_str!("../src/template.rs"),
        include_str!("synthetic.rs"),
    ] {
        text += src;
    }
    let Some(want) = llama_tokenize(&text) else {
        return;
    };
    assert_eq!(f.tok.encode(&text), want);
    for case in data("tests/data/qwen35_tricky.json")["cases"]
        .as_array()
        .unwrap()
    {
        let s = case["text"].as_str().unwrap();
        if s.is_empty() {
            continue;
        }
        assert_eq!(
            f.tok.encode(s),
            llama_tokenize(s).unwrap(),
            "llama.cpp on {s:?}"
        );
    }
}
