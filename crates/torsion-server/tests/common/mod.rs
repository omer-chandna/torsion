//! Shared test setup: a synthetic model whose ids fit the toy engine, a `ModelSource` over it,
//! and a small HTTP/1.1 client (the server's dependencies are all there is to build one from).
#![allow(dead_code)]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value as Json;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use torsion_gguf::Value;
use torsion_gguf::testutil::GgufBuilder;
use torsion_server::{
    AppState, Hook, ModelSource, ModelSpec, ServeError, ServerConfig, Unusable, router,
};
use torsion_sys::engine::builtin_engines;

pub const TOOL_CALL_TEXT: &str = "<tool_call>\n<function=read>\n<parameter=filePath>\nREADME.md\n</parameter>\n</function>\n</tool_call>";
/// The start of a tool call, with no closing tags: what `max_tokens` leaves of one.
pub const CUT_CALL_TEXT: &str = "<tool_call>\n<function=read>\n<parameter=filePath>\nREADME";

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

/// A tokenizer GGUF whose first 64 ids are what the toy engine accepts: four special tokens
/// (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, and one that is a whole tool call), then the
/// bytes of `a-z`, `0-9`, space, newline and some punctuation. `think` makes the template end the
/// generation prompt with `<think>\n`.
pub fn model_gguf(think: bool) -> Vec<u8> {
    model_gguf_with(think, false)
}

/// As [`model_gguf`]; with `cut`, id 63 is a special token that spells [`CUT_CALL_TEXT`] (and
/// `#`, which it displaces, is out of the toy's reach).
pub fn model_gguf_with(think: bool, cut: bool) -> Vec<u8> {
    let table = byte_chars();
    let preferred = "abcdefghijklmnopqrstuvwxyz0123456789 \n<>/_=-.,:\"{}[]()|!?'*#";
    assert_eq!(preferred.len(), 60);
    let mut order: Vec<u8> = preferred.bytes().collect();
    order.extend((0..=255u8).filter(|b| !preferred.as_bytes().contains(b)));
    let mut tokens: Vec<String> = vec![
        "<|im_start|>".into(),
        "<|im_end|>".into(),
        "<|endoftext|>".into(),
        TOOL_CALL_TEXT.into(),
    ];
    let mut types = vec![3, 3, 3, 4];
    for b in order {
        tokens.push(table[b as usize].to_string());
        types.push(1);
    }
    if cut {
        tokens.insert(63, CUT_CALL_TEXT.into());
        types.insert(63, 4);
    }
    let gen_prompt = if think {
        "assistant\n<think>\n"
    } else {
        "assistant\n"
    };
    let template = format!(
        "{{% if tools %}}<|im_start|>system\ntools:{{% for t in tools %}} {{{{ t.function.name }}}}{{% endfor %}}<|im_end|>\n{{% endif %}}\
         {{% for m in messages %}}<|im_start|>{{{{ m.role }}}}\n{{{{ m.content }}}}<|im_end|>\n{{% endfor %}}\
         {{% if add_generation_prompt %}}<|im_start|>{gen_prompt}{{% endif %}}"
    );
    GgufBuilder::new()
        .kv("general.architecture", Value::String("qwen35".into()))
        .kv("tokenizer.ggml.model", Value::String("gpt2".into()))
        .kv("tokenizer.ggml.pre", Value::String("qwen35".into()))
        .kv("tokenizer.ggml.tokens", strings(&tokens))
        .kv(
            "tokenizer.ggml.token_type",
            Value::Array(types.into_iter().map(Value::I32).collect()),
        )
        .kv("tokenizer.ggml.merges", Value::Array(vec![]))
        .kv("tokenizer.ggml.eos_token_id", Value::U32(1))
        .kv("tokenizer.chat_template", Value::String(template))
        .build()
}

/// Models `toy-a` and `toy-b` (the same tokenizer in two files), `toy-think` and `toy-cut`.
pub struct TestSource {
    _dir: TempDir,
    files: Vec<(&'static str, PathBuf)>,
}

impl TestSource {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut files = Vec::new();
        for (name, think, cut) in [
            ("toy-a", false, false),
            ("toy-b", false, false),
            ("toy-think", true, false),
            ("toy-cut", false, true),
        ] {
            let path = dir.path().join(format!("{name}.gguf"));
            std::fs::write(&path, model_gguf_with(think, cut)).unwrap();
            files.push((name, path));
        }
        Self { _dir: dir, files }
    }
}

impl ModelSource for TestSource {
    fn resolve(&self, name: &str) -> Result<ModelSpec, ServeError> {
        if name == "toy-half" {
            return Err(ServeError::Unusable(
                Unusable::Incomplete,
                "toy-half: a shard is missing".into(),
            ));
        }
        if name == "toy-broken" {
            return Err(ServeError::Load("toy-broken: something went wrong".into()));
        }
        let (n, gguf) = self
            .files
            .iter()
            .find(|(n, _)| *n == name)
            .ok_or_else(|| ServeError::UnknownModel(name.to_string()))?;
        let engine = builtin_engines()
            .into_iter()
            .find(|d| d.name() == "toy")
            .unwrap();
        Ok(ModelSpec {
            name: n.to_string(),
            gguf: gguf.clone(),
            engine,
        })
    }

    fn list(&self) -> Vec<String> {
        self.files.iter().map(|(n, _)| n.to_string()).collect()
    }
}

pub fn config(ctx: usize) -> ServerConfig {
    ServerConfig {
        port: 0,
        ctx,
        ..ServerConfig::default()
    }
}

/// Serves the test models on an ephemeral port. The server lives as long as the test's runtime.
pub async fn start(cfg: ServerConfig, hook: Option<Hook>) -> SocketAddr {
    let source: Arc<dyn ModelSource> = Arc::new(TestSource::new());
    let state = match hook {
        Some(h) => AppState::with_hook(&cfg, source, h),
        None => AppState::new(&cfg, source),
    }
    .unwrap();
    let listener = torsion_server::bind(&cfg).await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router(state)).await });
    addr
}

// ------------------------------------------------------------------------------------ client

pub struct Resp {
    pub status: u16,
    /// The response's header lines, names lowercased, in order.
    pub headers: Vec<(String, String)>,
    chunked: bool,
    len: usize,
    sock: OwnedReadHalf,
    /// The write half, open until the response is dropped: the server drops a connection whose
    /// client shuts its sending side before the response.
    _w: Writer,
    buf: Vec<u8>,
}

enum Writer {
    Here(OwnedWriteHalf),
    /// Still sending a large body; the task's output is the write half.
    Sending(tokio::task::JoinHandle<OwnedWriteHalf>),
}

/// The longest a read waits for the server (a GPU test's whole non-streamed answer included): a
/// hung server fails the test instead of hanging the run.
const READ_TIMEOUT: Duration = Duration::from_secs(120);

async fn read_some(sock: &mut OwnedReadHalf, buf: &mut [u8]) -> std::io::Result<usize> {
    tokio::time::timeout(READ_TIMEOUT, sock.read(buf))
        .await
        .unwrap_or_else(|_| panic!("the server sent nothing for {READ_TIMEOUT:?}"))
}

fn find(hay: &[u8], pat: &[u8]) -> Option<usize> {
    hay.windows(pat.len()).position(|w| w == pat)
}

/// Sends one request (`Connection: close`, `Host` the server's address, a JSON content type) and
/// reads the response head.
pub async fn request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> Resp {
    let host = addr.to_string();
    request_with(
        addr,
        method,
        path,
        body,
        Some(&host),
        Some("application/json"),
    )
    .await
}

/// As [`request`], with the `Host` and `Content-Type` headers given (`None` leaves one out).
pub async fn request_with(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    host: Option<&str>,
    content_type: Option<&str>,
) -> Resp {
    let mut head = String::new();
    if let Some(h) = host {
        head.push_str(&format!("Host: {h}\r\n"));
    }
    if let Some(c) = content_type {
        head.push_str(&format!("Content-Type: {c}\r\n"));
    }
    send(addr, method, path, body.unwrap_or(""), &head).await
}

/// As [`request`], with these header lines added after `Host` and `Content-Type`, in order.
pub async fn request_headers(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
    headers: &[(&str, &str)],
) -> Resp {
    let mut head = format!("Host: {addr}\r\nContent-Type: application/json\r\n");
    for (n, v) in headers {
        head.push_str(&format!("{n}: {v}\r\n"));
    }
    send(addr, method, path, body, &head).await
}

async fn send(addr: SocketAddr, method: &str, path: &str, body: &str, head: &str) -> Resp {
    let sock = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\n{head}Connection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let (mut sock, mut w) = sock.into_split();
    w.write_all(req.as_bytes()).await.unwrap();
    // A body over the server's limit is refused while it is still being sent: write it on the
    // side, so the response can be read.
    let w = if body.len() > 1 << 20 {
        let body = body.to_owned();
        Writer::Sending(tokio::spawn(async move {
            let _ = w.write_all(body.as_bytes()).await;
            w
        }))
    } else {
        w.write_all(body.as_bytes()).await.unwrap();
        Writer::Here(w)
    };
    let mut buf = Vec::new();
    let end = loop {
        if let Some(i) = find(&buf, b"\r\n\r\n") {
            break i;
        }
        let mut tmp = [0u8; 4096];
        let n = read_some(&mut sock, &mut tmp).await.unwrap();
        assert!(n > 0, "connection closed before the response head");
        buf.extend_from_slice(&tmp[..n]);
    };
    let raw = String::from_utf8_lossy(&buf[..end]).to_string();
    let headers = raw
        .lines()
        .skip(1)
        .filter_map(|l| l.split_once(':'))
        .map(|(n, v)| (n.trim().to_lowercase(), v.trim().to_string()))
        .collect();
    let head = raw.to_lowercase();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let len = head
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .map_or(0, |v| v.trim().parse().unwrap());
    let chunked = head.contains("transfer-encoding: chunked");
    buf.drain(..end + 4);
    Resp {
        status,
        headers,
        chunked,
        len,
        sock,
        _w: w,
        buf,
    }
}

impl Resp {
    async fn fill(&mut self) -> bool {
        let mut tmp = [0u8; 4096];
        let n = read_some(&mut self.sock, &mut tmp).await.unwrap_or(0);
        self.buf.extend_from_slice(&tmp[..n]);
        n > 0
    }

    /// The next chunk of a chunked body; `None` at the end.
    pub async fn next_chunk(&mut self) -> Option<Vec<u8>> {
        assert!(self.chunked, "not a chunked response");
        loop {
            if let Some(i) = find(&self.buf, b"\r\n") {
                let size = usize::from_str_radix(std::str::from_utf8(&self.buf[..i]).unwrap(), 16)
                    .unwrap();
                if size == 0 {
                    return None;
                }
                if self.buf.len() >= i + 2 + size + 2 {
                    let data = self.buf[i + 2..i + 2 + size].to_vec();
                    self.buf.drain(..i + 2 + size + 2);
                    return Some(data);
                }
            }
            if !self.fill().await {
                return None;
            }
        }
    }

    /// The next SSE `data:` payload; `None` at the end of the body.
    pub async fn next_event(&mut self) -> Option<String> {
        let chunk = self.next_chunk().await?;
        let text = String::from_utf8(chunk).unwrap();
        let data = text
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("not SSE: {text:?}"));
        Some(data.trim_end_matches('\n').to_string())
    }

    /// The next SSE event as (event name, JSON data); `None` at the end of the body.
    pub async fn next_sse(&mut self) -> Option<(String, Json)> {
        let chunk = self.next_chunk().await?;
        let text = String::from_utf8(chunk).unwrap();
        let mut name = String::new();
        let mut data = String::new();
        for line in text.lines() {
            if let Some(n) = line.strip_prefix("event: ") {
                name = n.to_string();
            } else if let Some(d) = line.strip_prefix("data: ") {
                data.push_str(d);
            }
        }
        Some((
            name,
            serde_json::from_str(&data).unwrap_or_else(|_| panic!("{text:?}")),
        ))
    }

    /// Every SSE event as (name, data), up to the end of the body.
    pub async fn sse(mut self) -> Vec<(String, Json)> {
        let mut all = Vec::new();
        while let Some(e) = self.next_sse().await {
            all.push(e);
        }
        all
    }

    /// Every SSE payload, up to the end of the body.
    pub async fn events(mut self) -> Vec<String> {
        let mut all = Vec::new();
        while let Some(e) = self.next_event().await {
            all.push(e);
        }
        all
    }

    /// The first value of header `name` (lowercase).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }

    /// The whole body: chunked, or `Content-Length` bytes.
    pub async fn body(mut self) -> Vec<u8> {
        if self.chunked {
            let mut all = Vec::new();
            while let Some(c) = self.next_chunk().await {
                all.extend_from_slice(&c);
            }
            return all;
        }
        while self.buf.len() < self.len {
            assert!(self.fill().await, "body ended early");
        }
        self.buf[..self.len].to_vec()
    }

    pub async fn json(mut self) -> Json {
        while self.buf.len() < self.len {
            assert!(self.fill().await, "body ended early");
        }
        serde_json::from_slice(&self.buf[..self.len]).unwrap()
    }
}

pub async fn post_json(addr: SocketAddr, path: &str, body: &Json) -> (u16, Json) {
    let r = request(addr, "POST", path, Some(&body.to_string())).await;
    (r.status, r.json().await)
}

/// A generous deadline for things that must happen but have no channel to wait on.
pub fn deadline() -> Duration {
    Duration::from_secs(20)
}
