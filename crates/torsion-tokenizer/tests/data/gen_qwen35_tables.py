r"""Regenerate qwen35_tricky.json and qwen35_render.json from qwen-coder-kernel.

Needs a qwen-coder-kernel checkout at commit 8461273: set QCK_DIR (or ADAKERNEL_DIR) to it.
Model: TORSION_QWEN35_GGUF, defaulting to adakernel's DEFAULT_MODEL.
Run from the repository root, with Python 3.14 as `python` on PATH:
    python crates/torsion-tokenizer/tests/data/gen_qwen35_tables.py crates/torsion-tokenizer/tests/data
"""
import json, os, sys

if len(sys.argv) != 2:
    sys.exit("usage: python gen_qwen35_tables.py <output folder, normally crates/torsion-tokenizer/tests/data>")
qck = os.environ.get("QCK_DIR") or os.environ.get("ADAKERNEL_DIR")
if not qck:
    sys.exit("set QCK_DIR (or ADAKERNEL_DIR) to a qwen-coder-kernel checkout at commit 8461273")
if not os.path.isdir(os.path.join(qck, "adakernel")):
    sys.exit(f"QCK_DIR={qck} has no adakernel package; point it at a qwen-coder-kernel checkout")
sys.path.insert(0, qck)
from adakernel.serve import ChatFormat, DEFAULT_MODEL
model = os.environ.get("TORSION_QWEN35_GGUF", str(DEFAULT_MODEL))
if not os.path.isfile(model):
    sys.exit(f"model {model} not found; set TORSION_QWEN35_GGUF to the Qwen3.8 9B GGUF")
fmt = ChatFormat(model)
out_dir = sys.argv[1]
CMD = ("from the repository root: python crates/torsion-tokenizer/tests/data/gen_qwen35_tables.py "
       "crates/torsion-tokenizer/tests/data (python 3.14, qwen-coder-kernel at 8461273)")

strings = [
    "", "a", "Hello, world!", "  leading spaces", "trailing spaces   ", "a  b   c    d",
    "1234567890", "3.14159 and 1,000,000 and 0xDEADBEEF", "x² y³ ½ ٣٤ ①②", "it's we've I'm they'll she'd IT'S YOU'RE",
    "naïve café résumé", "日本語のテキスト、漢字とひらがな", "Привет, мир! Здравствуйте", "مرحبا بالعالم", "हिन्दी पाठ और संख्या १२३",
    "mixed English 中文 русский 한국어 ภาษาไทย", "emoji 😀🎉🚀 and ZWJ 👨‍👩‍👧‍👦 and flags 🇯🇵", "e\u0301 combining a\u0308\u0323 marks",
    "line1\nline2\r\nline3\r\n\r\n\n\nline4", "\t\ttabs\tand  spaces\t \n \t", "\u00a0nbsp\u2003em\u3000ideographic\u200bzwsp",
    "\x1c\x1d\x1e\x1f separators\x85next", "def f(x):\n    return x ** 2  # square\n\nprint(f(3))\n",
    "fn main() { let v: Vec<i32> = vec![1, 2, 3]; println!(\"{:?}\", v); }", "<tool_call>\n<function=read>\n<parameter=filePath>\nmain.py\n</parameter>\n</function>\n</tool_call>",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "path C:\\Users\\x\\file.txt and /usr/bin/env", "https://example.com/a?b=c&d=e#frag",
    "!!!??? ... --- === *** ~~~ ;;; ,,, ::: ((())) [[]] {{}}", "snake_case camelCase PascalCase kebab-case SCREAMING_CASE", "a\u200d\u200db  \n  c",
    "\U0001F600\n\n\U0001F600 \U0001F600", "   \n\n   x", "'s 't 're 've 'm 'll 'd 'S 'T 'RE 'VE 'M 'LL 'D", "don't won't can't y'all'd've", "tail with no newline  ",
    "```python\nx = [i for i in range(10)]\n```\n", "αβγ ΔΣΩ ß ǆ ﬁ", "한국어와 English와 日本語가 섞인", "\u0e01\u0e32\u0e23\u0e1a\u0e49\u0e32\u0e19",
]
tricky = {"comment": "Frozen from adakernel.qwen_tokenizer.QwenTokenizer.encode (special=True). Generated with: " + CMD,
          "cases": [{"text": s, "ids": fmt.tok.encode(s)} for s in strings]}
json.dump(tricky, open(os.path.join(out_dir, "qwen35_tricky.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)

TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "integer"}}, "required": ["filePath"]}}},
    {"type": "function", "function": {"name": "edit", "description": "Edit \"a\" file <b> é 日本",
        "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}, "replaceAll": {"type": "boolean"}}}}},
]
args = lambda d: json.dumps(d)
convs = {
 "agent_session": [
   {"role": "system", "content": "You are opencode, a coding agent."}, {"role": "system", "content": "Working directory: C:/proj"},
   {"role": "user", "content": [{"type": "text", "text": "Fix the bug in main.py"}]},
   {"role": "assistant", "content": "Let me look.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": args({"filePath": "main.py"})}}]},
   {"role": "tool", "tool_call_id": "c1", "content": "print('hi'\n"},
   {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "edit", "arguments": args({"filePath": "main.py", "replaceAll": True, "n": 3, "f": 2.5, "z": None, "list": [1, "a"], "obj": {"k": "é"}})}}]},
   {"role": "tool", "tool_call_id": "c2", "content": "ok"}, {"role": "tool", "tool_call_id": "c3", "content": "second result"},
   {"role": "assistant", "content": "<think>\nplan\n</think>\n\nFixed the missing parenthesis."},
   {"role": "user", "content": "Thanks, now add a test."},
   {"role": "assistant", "content": "x", "reasoning_content": "because", "tool_calls": [{"function": {"name": "read", "arguments": "oops"}}, {"function": {"name": "read", "arguments": ""}}]},
   {"role": "tool", "content": "r"}],
 "plain": [{"role": "user", "content": "hello"}],
 "late_system": [{"role": "user", "content": "a"}, {"role": "system", "content": "late"}, {"role": "assistant", "content": "b"}],
 "no_user": [{"role": "assistant", "content": "only assistant"}],
}
cases = []
for name, msgs in convs.items():
    for tools in (None, TOOLS):
        cases.append({"name": f"{name}{'_tools' if tools else ''}", "messages": msgs, "tools": tools, "text": fmt.render(msgs, tools),
                      "ids": fmt.tok.encode(fmt.render(msgs, tools)), "snap_points": fmt.snap_points(fmt.tok.encode(fmt.render(msgs, tools)))})
json.dump({"comment": "Frozen from adakernel.serve.ChatFormat.render / snap_points. Generated with: " + CMD, "cases": cases},
          open(os.path.join(out_dir, "qwen35_render.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
print(len(tricky["cases"]), len(cases))
