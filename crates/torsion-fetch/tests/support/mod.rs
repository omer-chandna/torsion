//! A tiny local HTTP server for download tests. Binds port 0; never touches the network.
#![allow(dead_code)]

use std::io::Write;
use std::io::{self, Read};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use tiny_http::{Header, Request, Response, StatusCode};

#[derive(Debug, Clone)]
pub struct Logged {
    pub path: String,
    pub range: Option<String>,
    pub auth: Option<String>,
}

pub struct Server {
    pub port: u16,
    pub log: Arc<Mutex<Vec<Logged>>>,
    stop: Box<dyn Fn() + Send>,
    thread: Option<JoinHandle<()>>,
}

fn header_of(req: &Request, name: &'static str) -> Option<String> {
    req.headers()
        .iter()
        .find(|h| h.field.equiv(name))
        .map(|h| h.value.as_str().to_string())
}

impl Server {
    pub fn start<F>(handler: F) -> Server
    where
        F: Fn(Request, &Logged) + Send + 'static,
    {
        let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
        let port = server.server_addr().to_ip().unwrap().port();
        let log = Arc::new(Mutex::new(Vec::new()));
        let (s, l) = (server.clone(), log.clone());
        let stopper = server.clone();
        let thread = std::thread::spawn(move || {
            for req in s.incoming_requests() {
                let logged = Logged {
                    path: req.url().to_string(),
                    range: header_of(&req, "Range"),
                    auth: header_of(&req, "Authorization"),
                };
                l.lock().unwrap().push(logged.clone());
                handler(req, &logged);
            }
        });
        Server {
            port,
            log,
            stop: Box::new(move || stopper.unblock()),
            thread: Some(thread),
        }
    }

    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn requests(&self) -> Vec<Logged> {
        self.log.lock().unwrap().clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        (self.stop)();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Deterministic, non-repeating-looking test data.
pub fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 7) ^ (i >> 8) ^ (i >> 16)) as u8)
        .collect()
}

fn parse_range(h: &str, total: usize) -> Option<(usize, usize)> {
    let spec = h.strip_prefix("bytes=")?;
    let (a, b) = spec.split_once('-')?;
    let start: usize = a.parse().ok()?;
    let end = if b.is_empty() {
        total - 1
    } else {
        b.parse::<usize>().ok()?.min(total - 1)
    };
    Some((start, end))
}

fn hdr(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).unwrap()
}

/// Behaviour switches for [`file_server`].
#[derive(Default)]
pub struct FileOpts {
    pub ignore_range: bool,
    /// Drop the connection after this many body bytes, on the first request only.
    pub drop_first_after: Option<usize>,
}

/// Serves `data` at every path, with `Range` support.
pub fn file_server(data: Vec<u8>, opts: FileOpts) -> Server {
    if let Some(n) = opts.drop_first_after {
        return dropping_file_server(data, n);
    }
    Server::start(move |req, logged| {
        let total = data.len();
        let range = if opts.ignore_range {
            None
        } else {
            logged.range.as_deref().and_then(|h| parse_range(h, total))
        };
        let (status, start, end) = match range {
            Some((s, e)) => (206, s, e),
            None => (200, 0, total - 1),
        };
        let body = data[start..=end].to_vec();
        let mut headers = vec![hdr("Accept-Ranges", "bytes")];
        if status == 206 {
            headers.push(hdr(
                "Content-Range",
                &format!("bytes {start}-{end}/{total}"),
            ));
        }
        let len = body.len();
        let _ = req.respond(
            Response::new(
                StatusCode(status),
                headers,
                io::Cursor::new(body),
                Some(len),
                None,
            )
            .with_chunked_threshold(usize::MAX),
        );
    })
}

pub fn respond_json(req: Request, json: &str) {
    let _ = req
        .respond(Response::from_string(json).with_header(hdr("Content-Type", "application/json")));
}

pub fn respond_redirect(req: Request, to: &str) {
    let _ = req.respond(
        Response::from_string("")
            .with_status_code(302)
            .with_header(hdr("Location", to)),
    );
}

fn read_head(stream: &mut TcpStream) -> Option<String> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte).ok()? == 0 {
            return None;
        }
        head.push(byte[0]);
    }
    String::from_utf8(head).ok()
}

/// A raw TCP file server whose first response is cut off after `n` body bytes
/// (the headers promise the full length, then the socket is closed).
fn dropping_file_server(data: Vec<u8>, n: usize) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log = Arc::new(Mutex::new(Vec::new()));
    let stopped = Arc::new(AtomicBool::new(false));
    let (l, st) = (log.clone(), stopped.clone());
    let thread = std::thread::spawn(move || {
        let mut first = true;
        for stream in listener.incoming() {
            if st.load(Ordering::SeqCst) {
                break;
            }
            let Ok(mut stream) = stream else { continue };
            let Some(head) = read_head(&mut stream) else {
                continue;
            };
            let path = head
                .lines()
                .next()
                .and_then(|r| r.split(' ').nth(1))
                .unwrap_or("")
                .to_string();
            let find = |name: &str| {
                head.lines().find_map(|h| {
                    let (k, v) = h.split_once(':')?;
                    k.eq_ignore_ascii_case(name).then(|| v.trim().to_string())
                })
            };
            let logged = Logged {
                path,
                range: find("Range"),
                auth: find("Authorization"),
            };
            l.lock().unwrap().push(logged.clone());
            let total = data.len();
            let range = logged.range.as_deref().and_then(|h| parse_range(h, total));
            let (status, start, end) = match range {
                Some((s, e)) => ("206 Partial Content", s, e),
                None => ("200 OK", 0, total - 1),
            };
            let body = &data[start..=end];
            let mut resp = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
                body.len()
            );
            if range.is_some() {
                resp.push_str(&format!("Content-Range: bytes {start}-{end}/{total}\r\n"));
            }
            resp.push_str("\r\n");
            let _ = stream.write_all(resp.as_bytes());
            let send = if first { n.min(body.len()) } else { body.len() };
            first = false;
            let _ = stream.write_all(&body[..send]);
            let _ = stream.flush();
        }
    });
    Server {
        port,
        log,
        stop: Box::new(move || {
            stopped.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect(("127.0.0.1", port));
        }),
        thread: Some(thread),
    }
}
