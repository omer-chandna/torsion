//! CPU tests on a synthetic GGUF: a byte-level vocab, a few merges and two special tokens.

use serde_json::json;
use torsion_gguf::testutil::GgufBuilder;
use torsion_gguf::{GgufFile, Value};
use torsion_tokenizer::{ChatTemplate, Tokenizer, TokenizerError};

/// GPT-2's byte-to-char table, spelled out independently of the crate.
fn byte_chars() -> Vec<char> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = vec!['\0'; 256];
    for (b, c) in bs.iter().zip(&cs) {
        table[*b as usize] = char::from_u32(*c).unwrap();
    }
    table
}

fn strings(v: &[String]) -> Value {
    Value::Array(v.iter().map(|s| Value::String(s.clone())).collect())
}

struct Spec {
    merges: Vec<&'static str>,
    extra_tokens: Vec<&'static str>,
    pre: Option<&'static str>,
    template: Option<&'static str>,
}

impl Default for Spec {
    fn default() -> Self {
        Spec {
            merges: vec![],
            extra_tokens: vec![],
            pre: Some("qwen35"),
            template: None,
        }
    }
}

/// 256 byte tokens, then `extra_tokens` (merge results), then `<|im_start|>`, `<|im_end|>` and
/// `<|endoftext|>` as control tokens.
fn gguf(spec: &Spec) -> GgufFile {
    let mut tokens: Vec<String> = byte_chars().iter().map(|c| c.to_string()).collect();
    let mut types = vec![1i32; 256];
    for t in &spec.extra_tokens {
        tokens.push((*t).into());
        types.push(1);
    }
    for t in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"] {
        tokens.push(t.into());
        types.push(3);
    }
    let merges: Vec<String> = spec.merges.iter().map(|m| (*m).to_string()).collect();
    let mut b = GgufBuilder::new()
        .kv("general.architecture", Value::String("qwen35".into()))
        .kv("tokenizer.ggml.model", Value::String("gpt2".into()))
        .kv("tokenizer.ggml.tokens", strings(&tokens))
        .kv(
            "tokenizer.ggml.token_type",
            Value::Array(types.into_iter().map(Value::I32).collect()),
        )
        .kv("tokenizer.ggml.merges", strings(&merges))
        .kv(
            "tokenizer.ggml.eos_token_id",
            Value::U32(tokens.len() as u32 - 1),
        );
    if let Some(p) = spec.pre {
        b = b.kv("tokenizer.ggml.pre", Value::String(p.into()));
    }
    if let Some(t) = spec.template {
        b = b.kv("tokenizer.chat_template", Value::String(t.into()));
    }
    let bytes = b.build();
    GgufFile::read(&mut std::io::Cursor::new(&bytes), bytes.len() as u64).unwrap()
}

fn tok(spec: &Spec) -> Tokenizer {
    Tokenizer::from_gguf(&gguf(spec)).unwrap()
}

fn byte_id(b: u8) -> i32 {
    // The first 256 tokens are in the order of `byte_chars`, which is not byte order.
    let c = byte_chars()[b as usize];
    byte_chars().iter().position(|x| *x == c).unwrap() as i32
}

/// Words over 256 bytes are not cached: a request can hold a word of up to 2 MiB, and the cache
/// keeps what it stores for the life of the tokenizer.
#[test]
fn long_words_are_not_cached() {
    let t = tok(&Spec::default());
    let long = "a".repeat(257);
    let ids = t.encode(&long);
    assert_eq!(ids.len(), 257);
    assert_eq!(t.cached_words(), 0);
    assert_eq!(t.encode(&long), ids);
    t.encode(&"b".repeat(256));
    assert_eq!(t.cached_words(), 1);
    // 256 bytes in multi-byte characters is 256 bytes too.
    t.encode(&"\u{e9}".repeat(128));
    assert_eq!(t.cached_words(), 2);
    t.encode(&"\u{e9}".repeat(129));
    assert_eq!(t.cached_words(), 2);
}

#[test]
fn bytes_are_single_tokens_without_merges() {
    let t = tok(&Spec::default());
    assert_eq!(t.encode("hi"), vec![byte_id(b'h'), byte_id(b'i')]);
    // A space is the byte-level char U+0120, still one token.
    assert_eq!(t.encode(" a").len(), 2);
}

#[test]
fn merges_apply_in_rank_order() {
    // "b c" has the lower rank, so "abc" becomes a + bc, not ab + c.
    let bc_first = Spec {
        merges: vec!["b c", "a b"],
        extra_tokens: vec!["bc", "ab"],
        ..Spec::default()
    };
    let t = tok(&bc_first);
    assert_eq!(
        t.encode("abc"),
        vec![t.id("a").unwrap(), t.id("bc").unwrap()]
    );
    let ab_first = Spec {
        merges: vec!["a b", "b c"],
        extra_tokens: vec!["bc", "ab"],
        ..Spec::default()
    };
    let t = tok(&ab_first);
    assert_eq!(
        t.encode("abc"),
        vec![t.id("ab").unwrap(), t.id("c").unwrap()]
    );
}

#[test]
fn merges_chain_into_longer_tokens() {
    let spec = Spec {
        merges: vec!["l l", "e ll", "h e", "he ll", "hell o"],
        extra_tokens: vec!["ll", "ell", "he", "hell", "hello"],
        ..Spec::default()
    };
    let t = tok(&spec);
    // he + ll (rank 0 first), then "he ll" -> hell, then "hell o" -> hello.
    assert_eq!(t.encode("hello"), vec![t.id("hello").unwrap()]);
    assert_eq!(
        t.encode("hell"),
        vec![t.id("hell").unwrap()],
        "intermediate merges stop where the next merge is missing"
    );
    // Repeated pairs are all merged in one pass.
    assert_eq!(
        t.encode("llll"),
        vec![t.id("ll").unwrap(), t.id("ll").unwrap()]
    );
}

#[test]
fn special_tokens_are_split_out() {
    let t = tok(&Spec::default());
    let ids = t.encode("<|im_start|>user\nhi<|im_end|>\n");
    assert_eq!(ids[0], t.id("<|im_start|>").unwrap());
    assert!(ids.contains(&t.id("<|im_end|>").unwrap()));
    assert_eq!(
        ids.iter()
            .filter(|&&i| i == t.id("<|im_start|>").unwrap())
            .count(),
        1
    );
    // The text between and around them is encoded normally.
    let plain: Vec<i32> = "user\nhi".bytes().map(byte_id).collect();
    assert_eq!(&ids[1..=plain.len()], &plain[..]);
    assert_eq!(t.decode(&ids), "<|im_start|>user\nhi<|im_end|>\n");
}

#[test]
fn the_longest_special_token_wins_and_adjacent_ones_are_kept() {
    let t = tok(&Spec::default());
    let a = t.id("<|im_start|>").unwrap();
    let b = t.id("<|im_end|>").unwrap();
    assert_eq!(t.encode("<|im_start|><|im_end|>"), vec![a, b]);
    assert_eq!(t.encode(""), Vec::<i32>::new());
}

#[test]
fn round_trips() {
    let t = tok(&Spec {
        merges: vec!["h e", "l l"],
        extra_tokens: vec!["he", "ll"],
        ..Spec::default()
    });
    for s in [
        "hello world",
        "The quick brown fox, 12345 times!",
        "日本語のテキスト",
        "mixed 日本 and ASCII ünïcödé",
        "emoji 😀🎉 and ZWJ 👨‍👩‍👧",
        "a\r\nb\r\n\r\nc\n\n\nd",
        "  leading and trailing  ",
        "\t tabs\t\tand   runs of spaces     x",
        "it's we've I'm they'll she'd",
        "x² naïve café",
        "\u{1c}\u{1f}\u{85}\u{a0}\u{2003}",
        "",
    ] {
        assert_eq!(t.decode(&t.encode(s)), s, "round trip of {s:?}");
    }
}

#[test]
fn detokenizer_holds_back_half_a_character() {
    let t = tok(&Spec::default());
    let ids = t.encode("a😀b");
    // Byte tokens: 'a', 4 bytes of the emoji, 'b'.
    assert_eq!(ids.len(), 6);
    let mut d = t.detokenizer();
    assert_eq!(d.feed(&ids[0..1]), "a");
    assert_eq!(d.feed(&ids[1..2]), "");
    assert_eq!(d.feed(&ids[2..4]), "");
    assert_eq!(d.feed(&ids[4..5]), "😀");
    assert_eq!(d.feed(&ids[5..6]), "b");
    assert_eq!(d.finish(), "");
}

#[test]
fn detokenizer_flushes_an_unfinished_sequence_at_the_end() {
    let t = tok(&Spec::default());
    let ids = t.encode("😀");
    let mut d = t.detokenizer();
    assert_eq!(d.feed(&ids[..2]), "");
    assert_eq!(d.finish(), "\u{FFFD}");
    assert_eq!(d.finish(), "");
}

#[test]
fn detokenizer_matches_decode_for_every_split() {
    let t = tok(&Spec::default());
    let ids = t.encode("日本語 😀 é <|im_end|>x");
    for step in 1..5 {
        let mut d = t.detokenizer();
        let mut out = String::new();
        for chunk in ids.chunks(step) {
            out += &d.feed(chunk);
        }
        out += &d.finish();
        assert_eq!(out, t.decode(&ids), "chunks of {step}");
    }
}

#[test]
fn stop_ids_and_lookup() {
    let t = tok(&Spec::default());
    let end = t.id("<|im_end|>").unwrap();
    let eot = t.id("<|endoftext|>").unwrap();
    let mut stops = t.stop_ids().to_vec();
    stops.sort_unstable();
    assert_eq!(stops, vec![end, eot]);
    assert_eq!(t.id("no such token"), None);
}

#[test]
fn other_pretokenizers_are_unsupported() {
    let f = gguf(&Spec {
        pre: Some("llama-bpe"),
        ..Spec::default()
    });
    assert!(matches!(
        Tokenizer::from_gguf(&f),
        Err(TokenizerError::Unsupported(_))
    ));
}

#[test]
fn qwen35_lets_marks_continue_a_word_and_qwen2_does_not() {
    // U+0301 is the bytes CC 81. "e" + CC merges only if they are in one word.
    let cc = byte_chars()[0xCC].to_string();
    let merge: &'static str = Box::leak(format!("e {cc}").into_boxed_str());
    let merged: &'static str = Box::leak(format!("e{cc}").into_boxed_str());
    let make = |pre| {
        tok(&Spec {
            merges: vec![merge],
            extra_tokens: vec![merged],
            pre,
            ..Spec::default()
        })
    };
    let s = "e\u{301}";
    let q35 = make(Some("qwen35"));
    assert_eq!(q35.encode(s).len(), 2, "merged e+CC, then 0x81");
    let q2 = make(Some("qwen2"));
    assert_eq!(q2.encode(s).len(), 3, "no merge across the word break");
    let none = make(None);
    assert_eq!(none.encode(s), q2.encode(s), "a missing pre type is qwen2");
}

#[test]
fn a_malformed_vocab_is_an_error_not_a_panic() {
    let read = |b: GgufBuilder| {
        let bytes = b.build();
        GgufFile::read(&mut std::io::Cursor::new(&bytes), bytes.len() as u64).unwrap()
    };
    // No tokens at all.
    let f = read(GgufBuilder::new().kv("general.architecture", Value::String("qwen35".into())));
    assert!(matches!(
        Tokenizer::from_gguf(&f),
        Err(TokenizerError::Missing(_))
    ));
    // Tokens but no merges.
    let tokens: Vec<String> = byte_chars().iter().map(|c| c.to_string()).collect();
    let f = read(GgufBuilder::new().kv("tokenizer.ggml.tokens", strings(&tokens)));
    assert!(matches!(
        Tokenizer::from_gguf(&f),
        Err(TokenizerError::Missing(k)) if k == "tokenizer.ggml.merges"
    ));
    // Tokens of the wrong element type.
    let f = read(
        GgufBuilder::new()
            .kv(
                "tokenizer.ggml.tokens",
                Value::Array(vec![Value::U32(1), Value::U32(2)]),
            )
            .kv("tokenizer.ggml.merges", Value::Array(vec![])),
    );
    assert!(matches!(
        Tokenizer::from_gguf(&f),
        Err(TokenizerError::BadType { .. })
    ));
    // Not an array.
    let f = read(
        GgufBuilder::new()
            .kv("tokenizer.ggml.tokens", Value::String("x".into()))
            .kv("tokenizer.ggml.merges", Value::Array(vec![])),
    );
    assert!(matches!(
        Tokenizer::from_gguf(&f),
        Err(TokenizerError::BadType { .. })
    ));
    // A vocab that lacks a byte token cannot encode everything.
    let f = read(
        GgufBuilder::new()
            .kv("tokenizer.ggml.tokens", strings(&tokens[..100]))
            .kv("tokenizer.ggml.merges", Value::Array(vec![])),
    );
    assert!(matches!(
        Tokenizer::from_gguf(&f),
        Err(TokenizerError::Malformed(_))
    ));
    // A token_type array of the wrong length.
    let f = read(
        GgufBuilder::new()
            .kv("tokenizer.ggml.tokens", strings(&tokens))
            .kv(
                "tokenizer.ggml.token_type",
                Value::Array(vec![Value::I32(1)]),
            )
            .kv("tokenizer.ggml.merges", Value::Array(vec![])),
    );
    assert!(matches!(
        Tokenizer::from_gguf(&f),
        Err(TokenizerError::Malformed(_))
    ));
}

// ------------------------------------------------------------------------------ chat template

const TEMPLATE: &str = "\
{%- if tools %}T:{% for t in tools %}{{ t | tojson }};{% endfor %}{% endif %}\n\
{%- for m in messages %}[{{ m.role }}|{{ m.content | trim }}]\
{%- if m.tool_calls %}{% for c in m.tool_calls %}{% for k, v in c.arguments | items %}<{{ k }}={{ v | string }}>{% endfor %}{% endfor %}{% endif %}\
{% endfor %}\
{%- if messages[0].role == 'bogus' %}{{ raise_exception('bogus role') }}{% endif %}\
{%- if add_generation_prompt %}A:{{ 'x<y>&z' | tojson }}{{ 'a,b\n' .split(',')[0] }}{{ 'Qq\n\n'.rstrip('\n') }}{% endif %}";

fn template() -> ChatTemplate {
    ChatTemplate::from_gguf(&gguf(&Spec {
        template: Some(TEMPLATE),
        ..Spec::default()
    }))
    .unwrap()
}

#[test]
fn render_uses_python_json_formatting_and_string_conversion() {
    let t = template();
    let tools = vec![
        json!({"type":"function","function":{"name":"f","description":"é <b>","parameters":{"z":1,"a":[1,2]}}}),
    ];
    let out = t
        .render(
            &[
                json!({"role":"user","content":[{"type":"text","text":" hi "}]}),
                json!({"role":"assistant","content":"ok","tool_calls":[
                    {"id":"1","type":"function","function":{"name":"f","arguments":"{\"flag\": true, \"n\": 3, \"s\": \"x\", \"none\": null}"}}]}),
            ],
            Some(&tools),
            &json!({}),
        )
        .unwrap();
    // Keys keep their order (z before a), separators are ", " and ": ", no HTML escaping.
    assert!(
        out.starts_with(r#"T:{"type": "function", "function": {"name": "f", "description": "é <b>", "parameters": {"z": 1, "a": [1, 2]}}};"#),
        "{out}"
    );
    assert!(out.contains("[user|hi]"), "{out}");
    // Python prints True / None; ints and strings as they are.
    assert!(
        out.contains("[assistant|ok]<flag=True><n=3><s=x><none=None>"),
        "{out}"
    );
    // Python-style string methods, and the generation prompt.
    assert!(out.ends_with(r#"A:"x<y>&z"aQq"#), "{out}");
}

#[test]
fn render_normalizes_messages_like_serve_py() {
    let t = template();
    // Two leading system messages merge; a late one becomes a user turn; no tools means no T:.
    let out = t
        .render(
            &[
                json!({"role":"system","content":"one"}),
                json!({"role":"developer","content":[{"type":"text","text":"two"}]}),
                json!({"role":"user","content":"u"}),
                json!({"role":"system","content":"late"}),
            ],
            None,
            &json!({}),
        )
        .unwrap();
    assert!(
        out.starts_with("[system|one\n\ntwo][user|u][user|late]"),
        "{out}"
    );
    // No user message gets a "Continue." one.
    let out = t
        .render(
            &[json!({"role":"assistant","content":"a"})],
            Some(&[]),
            &json!({}),
        )
        .unwrap();
    assert!(out.starts_with("[assistant|a][user|Continue.]"), "{out}");
    // Unparseable arguments become {"input": ...}; non-object JSON too.
    let out = t
        .render(
            &[
                json!({"role":"user","content":"u"}),
                json!({"role":"assistant","content":null,"tool_calls":[
                    {"function":{"name":"f","arguments":"not json"}},
                    {"function":{"name":"g","arguments":"  "}},
                    {"function":{"name":"h","arguments":"[1]"}}]}),
            ],
            None,
            &json!({}),
        )
        .unwrap();
    assert!(
        out.contains("[assistant|]<input=not json><input=[1]>"),
        "{out}"
    );
}

#[test]
fn render_surfaces_template_errors() {
    let t = template();
    let err = t
        .render(&[json!({"role":"bogus","content":"x"})], None, &json!({}))
        .unwrap_err();
    assert!(
        matches!(&err, TokenizerError::Template(m) if m.contains("bogus role")),
        "{err}"
    );
}

#[test]
fn a_gguf_without_a_template_is_an_error() {
    assert!(matches!(
        ChatTemplate::from_gguf(&gguf(&Spec::default())),
        Err(TokenizerError::Missing(k)) if k == "tokenizer.chat_template"
    ));
    let bad = ChatTemplate::from_gguf(&gguf(&Spec {
        template: Some("{% for %}"),
        ..Spec::default()
    }));
    assert!(matches!(bad, Err(TokenizerError::Template(_))));
}

#[test]
fn a_megabyte_of_spaces_is_not_truncated() {
    let t = tok(&Spec::default());
    let s = format!("{}word\n{}", " ".repeat(1 << 20), " ".repeat(1 << 16));
    let start = std::time::Instant::now();
    let ids = t.encode(&s);
    eprintln!("{} ids in {:?}", ids.len(), start.elapsed());
    assert_eq!(t.decode(&ids), s);
}

// ----------------------------------------------------------------------------- qwen4

/// With `ignore_merges` a pre-tokenized word that is itself a vocabulary token is that token, even
/// when the merge ranks would split it differently. Here `b c` outranks `a b`, so merging "abc"
/// gives a + bc; the vocabulary also holds "abc", which wins.
#[test]
fn ignore_merges_maps_whole_vocab_words() {
    let spec = Spec {
        merges: vec!["b c", "a b"],
        extra_tokens: vec!["bc", "ab", "abc"],
        pre: Some("qwen4"),
        ..Spec::default()
    };
    let t = tok(&spec);
    assert_eq!(t.encode("abc"), vec![t.id("abc").unwrap()]);
    // A word that is not a token still merges: "abcd" has no token, so a + bc + d.
    assert_eq!(
        t.encode("abcd"),
        vec![t.id("a").unwrap(), t.id("bc").unwrap(), t.id("d").unwrap()]
    );
}

/// `qwen4` splits text like `qwen35`.
#[test]
fn qwen4_pre_tokenizer_splits_like_qwen35() {
    let text = "Hello, world! x\u{301}y 12345 it's\n\n  done\u{1c}ok";
    let a = tok(&Spec::default()).encode(text);
    let b = tok(&Spec {
        pre: Some("qwen4"),
        ..Spec::default()
    })
    .encode(text);
    assert_eq!(a, b);
}

#[test]
fn template_generation_blocks_dict_get_and_kwargs() {
    let t = ChatTemplate::from_gguf(&gguf(&Spec {
        template: Some(
            "{%- generation -%}G{{ messages[0].get('content') }}{%- endgeneration -%}\
             {{ messages[0].get('nope', 'dflt') }}{{ messages[0].get('nope') is none }}\
             {%- if enable_thinking is defined and not enable_thinking %}OFF{% endif %}\
             {{ reasoning_effort | default('high') }}",
        ),
        ..Spec::default()
    }))
    .unwrap();
    let msgs = [json!({"role":"user","content":"hi"})];
    assert_eq!(
        t.render(&msgs, None, &json!({})).unwrap(),
        "GhidfltTruehigh"
    );
    assert_eq!(
        t.render(
            &msgs,
            None,
            &json!({"enable_thinking": false, "reasoning_effort": "low"})
        )
        .unwrap(),
        "GhidfltTrueOFFlow"
    );
}
