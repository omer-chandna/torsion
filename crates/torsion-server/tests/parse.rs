//! Ports of `test_tool_call_parsing` and `test_output_parser_holds_partial_tag` from
//! qwen-coder-kernel `tests/test_serve.py`, plus split-tag, two-call and malformed-call cases.

use serde_json::{Value, json};
use torsion_server::parse::{
    OutputParser, extract_tool_calls, parse_tool_calls, split_cut_off_call,
};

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

const TWO_CALLS: &str = "<tool_call>\n<function=edit>\n<parameter=filePath>\na.py\n</parameter>\n<parameter=oldString>\n\
x = 1\n\ny = 2\n</parameter>\n<parameter=replaceAll>\nfalse\n</parameter>\n</function>\n</tool_call>\n\
<tool_call>\n<function=read>\n<parameter=filePath>\nb.py\n</parameter>\n<parameter=limit>\n40\n\
</parameter>\n</function>\n</tool_call>";

#[test]
fn tool_call_parsing() {
    let calls = parse_tool_calls(TWO_CALLS, &tools());
    let names: Vec<_> = calls.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["edit", "read"]);
    assert_eq!(
        calls[0].arguments,
        json!({"filePath": "a.py", "oldString": "x = 1\n\ny = 2", "replaceAll": false})
    );
    assert_eq!(calls[1].arguments, json!({"filePath": "b.py", "limit": 40}));
    assert!(calls[0].id.starts_with("call_") && calls[0].id.len() == 5 + 24);
    assert_ne!(calls[0].id, calls[1].id);
    let args: Value = serde_json::from_str(&calls[1].arguments_json()).unwrap();
    assert_eq!(args, calls[1].arguments);
    let todo = parse_tool_calls(
        "<tool_call>\n<function=todowrite>\n<parameter=todos>\n[{\"content\": \"a\"}]\n</parameter>\n</function>\n</tool_call>",
        &tools(),
    );
    assert_eq!(todo[0].arguments, json!({"todos": [{"content": "a"}]}));
}

#[test]
fn output_parser_holds_partial_tag() {
    let mut p = OutputParser::new();
    let out: String = ["I'll read it.\n\n<to", "ol_c", "all>\n<function=read>"]
        .iter()
        .map(|s| p.feed(s).content)
        .collect();
    assert_eq!(out, "I'll read it.\n\n");
    assert!(p.in_tools && p.tool_text.starts_with("<tool_call>"));
    let mut q = OutputParser::new();
    assert_eq!(q.feed("a < b <t").content, "a < b ");
    assert_eq!(q.feed("x").content, "<tx");
}

#[test]
fn tag_split_at_every_position() {
    let full = "héllo <think>why</think>ok <tool_call>\n<function=read>\n</function>\n</tool_call>";
    for cut in (0..=full.len()).filter(|&i| full.is_char_boundary(i)) {
        let mut p = OutputParser::new();
        let (a, b) = full.split_at(cut);
        let (d1, d2) = (p.feed(a), p.feed(b));
        let tail = p.flush();
        assert_eq!(
            d1.content + &d2.content + &tail.content,
            "héllo ok ",
            "cut {cut}"
        );
        assert_eq!(d1.reasoning + &d2.reasoning, "why", "cut {cut}");
        assert!(p.tool_text.starts_with("<tool_call>"), "cut {cut}");
    }
    // byte at a time
    let mut p = OutputParser::new();
    let mut content = String::new();
    let mut buf = [0u8; 4];
    for ch in full.chars() {
        content += &p.feed(ch.encode_utf8(&mut buf)).content;
    }
    content += &p.flush().content;
    assert_eq!(content, "héllo ok ");
}

#[test]
fn trailing_lt_that_is_not_a_tag_is_released_by_flush_or_next_feed() {
    let mut p = OutputParser::new();
    assert_eq!(p.feed("1 <").content, "1 ");
    assert_eq!(p.flush().content, "<");
    assert_eq!(p.content, "1 <");
    let mut q = OutputParser::new();
    assert_eq!(q.feed("<").content, "");
    assert_eq!(q.feed(" ").content, "< ");
}

#[test]
fn think_routing() {
    let mut p = OutputParser::new();
    let d = p.feed("<think>\nhmm\n</think>\n\nanswer");
    assert_eq!(d.reasoning, "\nhmm\n");
    assert_eq!(d.content, "\n\nanswer");
    assert_eq!(p.reasoning, "\nhmm\n");
    // a prompt that ends inside <think>: only the closing tag appears
    let mut q = OutputParser::starting_in_think();
    let d = q.feed("plan</thi");
    assert_eq!((d.reasoning.as_str(), d.content.as_str()), ("plan", ""));
    let d = q.feed("nk>done");
    assert_eq!((d.reasoning.as_str(), d.content.as_str()), ("", "done"));
    // unfinished thinking is released as reasoning by flush
    let mut r = OutputParser::new();
    r.feed("<think>abc</th");
    assert_eq!(r.flush().reasoning, "</th");
    // a tool call ends the thinking too
    let mut s = OutputParser::new();
    let d = s.feed("<think>x<tool_call>y");
    assert_eq!(d.reasoning, "x");
    assert_eq!(d.tool_text, "<tool_call>y");
    assert_eq!(s.feed("z").tool_text, "z");
}

#[test]
fn two_tool_calls_in_one_reply() {
    let mut p = OutputParser::new();
    let reply = format!("Reading.\n{TWO_CALLS}");
    let mut content = String::new();
    for chunk in reply.as_bytes().chunks(7) {
        content += &p.feed(std::str::from_utf8(chunk).unwrap()).content;
    }
    assert_eq!(content, "Reading.\n");
    let parsed = extract_tool_calls(&p.tool_text, &tools());
    assert_eq!(parsed.calls.len(), 2);
    assert_eq!(parsed.leftover, "");
}

#[test]
fn malformed_tool_call_is_plain_content_and_does_not_panic() {
    let bad = "<tool_call>\nI changed my mind <function= nothing\n</tool_call>";
    assert!(parse_tool_calls(bad, &tools()).is_empty());
    let parsed = extract_tool_calls(bad, &tools());
    assert!(parsed.calls.is_empty());
    assert_eq!(parsed.leftover, bad);
    // one good, one bad
    let mixed = format!("{TWO_CALLS}\n<tool_call>\noops</tool_call>");
    let parsed = extract_tool_calls(&mixed, &tools());
    assert_eq!(parsed.calls.len(), 2);
    assert_eq!(parsed.leftover, "<tool_call>\noops</tool_call>");
    for s in [
        "",
        "<tool_call>",
        "<tool_call><function=",
        "<function=a>",
        "<tool_call><function=a><parameter=",
        "é<tool_call>é",
    ] {
        let _ = extract_tool_calls(s, &tools());
    }
}

/// The parser alone still recovers an unclosed call as `serve.py` does (a model that ends its turn
/// inside a call). A call that `max_tokens` cut off is split off first, by `split_cut_off_call`, and
/// the server returns its text as content.
#[test]
fn unclosed_call_is_recovered_like_python() {
    let calls = parse_tool_calls(
        "<tool_call>\n<function=read>\n<parameter=filePath>\nb.py\n",
        &tools(),
    );
    assert_eq!(calls[0].arguments, json!({"filePath": "b.py"}));
}

#[test]
fn a_cut_off_call_is_split_from_the_whole_ones() {
    let cut = "<tool_call>\n<function=read>\n<parameter=filePath>\nb.py\n";
    assert_eq!(split_cut_off_call(cut), ("", Some(cut)));
    let after = format!("{TWO_CALLS}\n{cut}");
    let (whole, rest) = split_cut_off_call(&after);
    assert_eq!(
        (whole, rest),
        (format!("{TWO_CALLS}\n").as_str(), Some(cut))
    );
    assert_eq!(extract_tool_calls(whole, &tools()).calls.len(), 2);
    // Closed blocks, and text after the last one, are not cut off.
    assert_eq!(split_cut_off_call(TWO_CALLS), (TWO_CALLS, None));
    let trailing = format!("{TWO_CALLS}\nmore");
    assert_eq!(split_cut_off_call(&trailing), (trailing.as_str(), None));
    assert_eq!(split_cut_off_call(""), ("", None));
}

fn conv(ty: Option<Value>, v: &str) -> Value {
    let schema = ty.map(|t| json!({"type": t})).unwrap_or(json!({}));
    let tool = json!({"name": "f", "parameters": {"properties": {"p": schema}}});
    let text = format!(
        "<tool_call>\n<function=f>\n<parameter=p>\n{v}\n</parameter>\n</function>\n</tool_call>"
    );
    parse_tool_calls(&text, &[tool])[0].arguments["p"].clone()
}

#[test]
fn convert_follows_python() {
    let s = |t: &str| Some(json!(t));
    assert_eq!(conv(s("string"), "null"), json!("null"));
    assert_eq!(conv(s("integer"), "null"), Value::Null);
    assert_eq!(conv(s("integer"), "3.0"), json!(3));
    assert_eq!(conv(s("integer"), "3.5"), json!(3.5));
    assert_eq!(conv(s("integer"), "abc"), json!("abc"));
    assert_eq!(conv(s("integer"), " 1_000 "), json!(1000));
    assert_eq!(conv(s("number"), "40"), json!(40.0));
    assert_eq!(conv(s("boolean"), "Yes"), json!(true));
    assert_eq!(conv(s("boolean"), "no"), json!(false));
    assert_eq!(conv(Some(json!(["null", "integer"])), "7"), json!(7));
    assert_eq!(conv(None, "[1, 2]"), json!([1, 2]));
    assert_eq!(conv(None, "{'a': 1}"), json!("{'a': 1}"));
    assert_eq!(conv(None, "plain text"), json!("plain text"));
    assert_eq!(
        conv(s("object"), "{'a': (1, 2), 'b': None, \"c\": True}"),
        json!({"a": [1, 2], "b": null, "c": true})
    );
    assert_eq!(conv(s("array"), "['x', -3, 2.5,]"), json!(["x", -3, 2.5]));
    assert_eq!(conv(s("array"), "[1, oops"), json!("[1, oops"));
    assert_eq!(conv(s("weird"), "5"), json!("5"));
}
