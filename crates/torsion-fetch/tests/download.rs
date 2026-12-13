mod support;

use std::fs;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};
use support::{FileOpts, Server, file_server, pattern, respond_json, respond_redirect};
use torsion_fetch::{Downloader, FetchError, HfFile, Progress, read_remote_header};
use torsion_gguf::Value;
use torsion_gguf::testutil::GgufBuilder;

const MIB: usize = 1024 * 1024;

fn sha_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn plenty(_: &Path) -> io::Result<u64> {
    Ok(u64::MAX / 2)
}

fn dl(url: &str) -> Downloader {
    Downloader::new()
        .unwrap()
        .with_endpoint(url)
        .with_token(None)
        .with_space_fn(plenty)
}

fn hf_file(data: &[u8]) -> HfFile {
    HfFile {
        repo: "acme/model-GGUF".into(),
        revision: "abc123".into(),
        path: "model.gguf".into(),
        size: data.len() as u64,
        sha256: sha_hex(data),
    }
}

fn dest_of(dir: &Path) -> std::path::PathBuf {
    dir.join("acme__model-GGUF").join("model.gguf")
}

fn part_of(dir: &Path) -> std::path::PathBuf {
    dir.join("acme__model-GGUF").join("model.gguf.part")
}

#[test]
fn downloads_and_verifies_sha256() {
    let data = pattern(3 * MIB);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    let mut events = Vec::new();
    let out = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |p| events.push(p))
        .unwrap();
    assert_eq!(out, dest_of(tmp.path()));
    assert_eq!(fs::read(&out).unwrap(), data);
    assert!(!part_of(tmp.path()).exists());
    assert!(matches!(
        events.first(),
        Some(Progress::Started { total, resumed_from: 0 }) if *total == data.len() as u64
    ));
    assert!(matches!(events.last(), Some(Progress::Done)));
    assert!(events.iter().any(|e| matches!(e, Progress::Verifying)));
    let advanced: u64 = events
        .iter()
        .filter_map(|e| match e {
            Progress::Advanced { bytes } => Some(*bytes),
            _ => None,
        })
        .sum();
    assert_eq!(advanced, data.len() as u64);
    assert_eq!(
        server.requests()[0].path,
        "/acme/model-GGUF/resolve/abc123/model.gguf"
    );

    // An existing destination of the right size is returned without a request.
    let before = server.requests().len();
    dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(server.requests().len(), before);
}

#[test]
fn resumes_from_partial_file_with_range_request() {
    let data = pattern(3 * MIB);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    fs::create_dir_all(part_of(tmp.path()).parent().unwrap()).unwrap();
    fs::write(part_of(tmp.path()), &data[..MIB]).unwrap();
    let mut started = None;
    let out = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |p| {
            if let Progress::Started { resumed_from, .. } = p {
                started = Some(resumed_from);
            }
        })
        .unwrap();
    assert_eq!(fs::read(out).unwrap(), data);
    assert_eq!(started, Some(MIB as u64));
    let reqs = server.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].range.as_deref(), Some("bytes=1048576-"));
}

#[test]
fn interrupted_download_keeps_part_and_resumes() {
    let data = pattern(3 * MIB);
    let server = file_server(
        data.clone(),
        FileOpts {
            drop_first_after: Some(MIB + MIB / 2),
            ..FileOpts::default()
        },
    );
    let tmp = tempfile::tempdir().unwrap();
    let file = hf_file(&data);
    let err = dl(&server.url())
        .download(&file, tmp.path(), &mut |_| {})
        .unwrap_err();
    assert!(matches!(err, FetchError::Network(_)), "{err:?}");
    let part_len = fs::metadata(part_of(tmp.path())).unwrap().len();
    assert!(part_len > 0 && part_len < data.len() as u64);

    let out = dl(&server.url())
        .download(&file, tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(fs::read(out).unwrap(), data);
    assert!(!part_of(tmp.path()).exists());
    let reqs = server.requests();
    assert_eq!(
        reqs[1].range.as_deref(),
        Some(format!("bytes={part_len}-").as_str())
    );
}

#[test]
fn hash_mismatch_deletes_part() {
    let data = pattern(MIB);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    let mut file = hf_file(&data);
    file.sha256 = "0".repeat(64);
    let err = dl(&server.url())
        .download(&file, tmp.path(), &mut |_| {})
        .unwrap_err();
    match err {
        FetchError::HashMismatch {
            expected, actual, ..
        } => {
            assert_eq!(expected, "0".repeat(64));
            assert_eq!(actual, sha_hex(&data));
        }
        other => panic!("{other:?}"),
    }
    assert!(!part_of(tmp.path()).exists());
    assert!(!dest_of(tmp.path()).exists());
}

#[test]
fn insufficient_space_fails_before_any_request() {
    let data = pattern(MIB);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    let err = dl(&server.url())
        .with_space_fn(|_| Ok(10))
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap_err();
    match err {
        FetchError::InsufficientSpace { needed, available } => {
            assert_eq!(needed, MIB as u64 + (1 << 30));
            assert_eq!(available, 10);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(server.requests().len(), 0);
}

#[test]
fn server_ignoring_range_restarts_cleanly() {
    let data = pattern(3 * MIB);
    let server = file_server(
        data.clone(),
        FileOpts {
            ignore_range: true,
            ..FileOpts::default()
        },
    );
    let tmp = tempfile::tempdir().unwrap();
    fs::create_dir_all(part_of(tmp.path()).parent().unwrap()).unwrap();
    fs::write(part_of(tmp.path()), &data[..MIB]).unwrap();
    let mut started = None;
    let out = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |p| {
            if let Progress::Started { resumed_from, .. } = p {
                started = Some(resumed_from);
            }
        })
        .unwrap();
    assert_eq!(fs::read(out).unwrap(), data);
    assert_eq!(started, Some(0));
    assert_eq!(server.requests().len(), 1);
}

#[test]
fn http_error_status_is_reported() {
    let server = Server::start(|req, _| {
        let _ = req.respond(tiny_http::Response::from_string("no").with_status_code(404));
    });
    let tmp = tempfile::tempdir().unwrap();
    let data = pattern(1024);
    let err = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap_err();
    assert!(
        matches!(err, FetchError::Http { status: 404, .. }),
        "{err:?}"
    );
}

fn big_header_gguf() -> Vec<u8> {
    let strings: Vec<Value> = (0..200_000)
        .map(|i| Value::String(format!("token-{i:0>40}")))
        .collect();
    let bytes = GgufBuilder::new()
        .kv("general.architecture", Value::String("llama".into()))
        .kv("tokenizer.ggml.tokens", Value::Array(strings))
        .build();
    assert!(bytes.len() > 10 * MIB, "fixture is {} bytes", bytes.len());
    bytes
}

#[test]
fn read_remote_header_grows_range_until_parse() {
    let server = file_server(big_header_gguf(), FileOpts::default());
    let gguf = read_remote_header(&dl(&server.url()), &format!("{}/m.gguf", server.url())).unwrap();
    assert_eq!(
        gguf.metadata["general.architecture"].as_str(),
        Some("llama")
    );
    let reqs = server.requests();
    assert!(reqs.len() >= 2, "{reqs:?}");
    assert_eq!(reqs[0].range.as_deref(), Some("bytes=0-8388607"));
    assert_eq!(reqs[1].range.as_deref(), Some("bytes=0-16777215"));
}

#[test]
fn read_remote_header_handles_server_ignoring_range() {
    let server = file_server(
        big_header_gguf(),
        FileOpts {
            ignore_range: true,
            ..FileOpts::default()
        },
    );
    let gguf = read_remote_header(&dl(&server.url()), &format!("{}/m.gguf", server.url())).unwrap();
    assert!(gguf.metadata.contains_key("tokenizer.ggml.tokens"));
}

#[test]
fn read_remote_header_reports_non_gguf() {
    let server = file_server(pattern(1000), FileOpts::default());
    let err =
        read_remote_header(&dl(&server.url()), &format!("{}/m.gguf", server.url())).unwrap_err();
    assert!(matches!(err, FetchError::Gguf(_)), "{err:?}");
}

const TREE_JSON: &str = r#"[
  {"type":"file","oid":"x1","size":9,"path":"Q6/model-00001-of-00002.gguf",
   "lfs":{"oid":"aaaa1111","size":12345,"pointerSize":134}},
  {"type":"file","oid":"x2","size":300,"path":"Q6/README.md"},
  {"type":"directory","oid":"x3","size":0,"path":"Q6/sub"},
  {"type":"file","oid":"x4","size":9,"path":"Q6/model-00002-of-00002.gguf",
   "lfs":{"oid":"bbbb2222","size":678,"pointerSize":134}}
]"#;

#[test]
fn hf_tree_reads_size_and_sha256_from_lfs() {
    let server = Server::start(|req, _| respond_json(req, TREE_JSON));
    let files = dl(&server.url())
        .hf_tree("acme/m-GGUF", "rev1", "Q6")
        .unwrap();
    assert_eq!(
        server.requests()[0].path,
        "/api/models/acme/m-GGUF/tree/rev1/Q6"
    );
    assert_eq!(files.len(), 2);
    assert_eq!(files[0].repo, "acme/m-GGUF");
    assert_eq!(files[0].revision, "rev1");
    assert_eq!(files[0].path, "Q6/model-00001-of-00002.gguf");
    assert_eq!(files[0].size, 12345);
    assert_eq!(files[0].sha256, "aaaa1111");
    assert_eq!(files[1].size, 678);
    assert_eq!(files[1].sha256, "bbbb2222");
    assert_eq!(
        files[0].url("https://hf.example"),
        "https://hf.example/acme/m-GGUF/resolve/rev1/Q6/model-00001-of-00002.gguf"
    );
}

#[test]
fn token_is_not_forwarded_to_another_host_on_redirect() {
    let data = pattern(4096);
    let b = file_server(data.clone(), FileOpts::default());
    let b_url = b.url();
    let a = Server::start(move |req, logged| {
        if logged.path.contains("/resolve/") {
            respond_redirect(req, &format!("{b_url}/blob"));
        } else {
            respond_json(req, "[]");
        }
    });
    let endpoint = format!("http://localhost:{}", a.port);
    let d = Downloader::new()
        .unwrap()
        .with_endpoint(&endpoint)
        .with_token(Some("test-token".into()))
        .with_space_fn(plenty);
    d.hf_tree("acme/m", "r", "").unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let file = HfFile {
        repo: "acme/m".into(),
        revision: "r".into(),
        path: "model.gguf".into(),
        size: data.len() as u64,
        sha256: sha_hex(&data),
    };
    d.download(&file, tmp.path(), &mut |_| {}).unwrap();
    for r in a.requests() {
        assert_eq!(r.auth.as_deref(), Some("Bearer test-token"), "{r:?}");
    }
    assert_eq!(a.requests().len(), 2);
    let b_reqs = b.requests();
    assert_eq!(b_reqs.len(), 1);
    assert_eq!(b_reqs[0].auth, None);
}

#[test]
fn part_is_hashed_before_the_resume_request_is_sent() {
    // When the request arrives, the handler flips the first byte of the part on
    // disk. A downloader that hashed before sending sees the original bytes and
    // verifies; one that hashes after the response is open reads the flipped
    // byte and fails with HashMismatch.
    let data = pattern(3 * MIB);
    let tmp = tempfile::tempdir().unwrap();
    let part = part_of(tmp.path());
    fs::create_dir_all(part.parent().unwrap()).unwrap();
    fs::write(&part, &data[..MIB]).unwrap();
    let served = data.clone();
    let part_path = part.clone();
    let server = Server::start(move |req, _| {
        let mut bytes = fs::read(&part_path).unwrap();
        bytes[0] ^= 0xff;
        fs::write(&part_path, bytes).unwrap();
        let body = served[MIB..].to_vec();
        let len = body.len();
        let resp = tiny_http::Response::new(
            tiny_http::StatusCode(206),
            vec![
                tiny_http::Header::from_bytes(
                    "Content-Range".as_bytes(),
                    format!("bytes {MIB}-{}/{}", served.len() - 1, served.len()).as_bytes(),
                )
                .unwrap(),
            ],
            std::io::Cursor::new(body),
            Some(len),
            None,
        )
        .with_chunked_threshold(usize::MAX);
        let _ = req.respond(resp);
    });
    dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .expect("hash must cover the part as it was before the request");
}

fn redirecting_endpoint(target: String) -> Server {
    Server::start(move |req, _| respond_redirect(req, &target))
}

#[test]
fn signed_query_strings_never_appear_in_http_errors() {
    let b = Server::start(|req, _| {
        let _ = req.respond(tiny_http::Response::from_string("gone").with_status_code(404));
    });
    let a = redirecting_endpoint(format!("{}/blob?X-Amz-Signature=secret#frag", b.url()));
    let tmp = tempfile::tempdir().unwrap();
    let data = pattern(1024);
    let err = dl(&a.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap_err();
    assert!(
        matches!(err, FetchError::Http { status: 404, .. }),
        "{err:?}"
    );
    let text = format!("{err} {err:?}");
    assert!(!text.contains("secret"), "{text}");
    assert!(!text.contains("X-Amz"), "{text}");
    assert!(text.contains("/blob"), "{text}");
}

#[test]
fn signed_query_strings_never_appear_in_network_errors() {
    // Nothing listens on port 1: the redirect target refuses the connection.
    let a = redirecting_endpoint("http://127.0.0.1:1/blob?X-Amz-Signature=secret".into());
    let tmp = tempfile::tempdir().unwrap();
    let data = pattern(1024);
    let err = dl(&a.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap_err();
    assert!(matches!(err, FetchError::Network(_)), "{err:?}");
    let text = format!("{err} {err:?}");
    assert!(!text.contains("secret"), "{text}");
}

#[test]
fn signed_query_strings_never_appear_in_hf_tree_errors() {
    let b = Server::start(|req, _| {
        let _ = req.respond(tiny_http::Response::from_string("gone").with_status_code(404));
    });
    let a = redirecting_endpoint(format!("{}/blob?X-Amz-Signature=secret", b.url()));
    let err = dl(&a.url()).hf_tree("acme/m", "r", "").unwrap_err();
    let text = format!("{err} {err:?}");
    assert!(!text.contains("secret"), "{text}");
}

#[test]
fn unsafe_repo_and_path_are_rejected_before_any_request() {
    let data = pattern(1024);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    let dest_dir = tmp.path().join("models");
    let abs = tmp.path().join("abs.gguf").to_string_lossy().into_owned();
    let bad_paths = [
        "../evil.gguf",
        "a/../../evil.gguf",
        "a//b.gguf",
        "",
        "./a.gguf",
        "a/",
        "/etc/evil.gguf",
        "C:\\evil.gguf",
        "C:evil.gguf",
        "a\\b.gguf",
        "nul\0.gguf",
        abs.as_str(),
    ];
    for p in bad_paths {
        let mut f = hf_file(&data);
        f.path = p.into();
        let err = dl(&server.url())
            .download(&f, &dest_dir, &mut |_| {})
            .unwrap_err();
        assert!(matches!(err, FetchError::UnsafePath(_)), "{p:?}: {err:?}");
    }
    let bad_repos = [
        "../x", "acme/..", "/acme/m", "acme//m", "", "acme\\m", "C:/m",
    ];
    for r in bad_repos {
        let mut f = hf_file(&data);
        f.repo = r.into();
        let err = dl(&server.url())
            .download(&f, &dest_dir, &mut |_| {})
            .unwrap_err();
        assert!(matches!(err, FetchError::UnsafePath(_)), "{r:?}: {err:?}");
    }
    assert!(server.requests().is_empty());
    assert!(!dest_dir.exists());
    assert!(!tmp.path().join("evil.gguf").exists());
}

#[test]
fn nested_repo_file_paths_are_still_allowed() {
    let data = pattern(2048);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    let mut f = hf_file(&data);
    f.path = "Q4_K_M/model-00001-of-00002.gguf".into();
    let out = dl(&server.url())
        .download(&f, tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(
        out,
        tmp.path()
            .join("acme__model-GGUF")
            .join("Q4_K_M")
            .join("model-00001-of-00002.gguf")
    );
}

#[test]
fn check_space_counts_only_what_is_still_missing() {
    let data = pattern(2 * MIB);
    let tmp = tempfile::tempdir().unwrap();
    let f = hf_file(&data);
    let size = data.len() as u64;
    assert_eq!(torsion_fetch::remaining_bytes(&f, tmp.path()), size);
    fs::create_dir_all(part_of(tmp.path()).parent().unwrap()).unwrap();
    fs::write(part_of(tmp.path()), &data[..MIB]).unwrap();
    assert_eq!(
        torsion_fetch::remaining_bytes(&f, tmp.path()),
        size - MIB as u64
    );
    fs::write(dest_of(tmp.path()), &data).unwrap();
    assert_eq!(torsion_fetch::remaining_bytes(&f, tmp.path()), 0);

    fn one_gib_plus_2k(_: &Path) -> io::Result<u64> {
        Ok((1 << 30) + 2048)
    }
    let d = dl("http://127.0.0.1:1").with_space_fn(one_gib_plus_2k);
    // Finished file: nothing needed beyond the spare.
    d.check_space(std::slice::from_ref(&f), tmp.path()).unwrap();
    fs::remove_file(dest_of(tmp.path())).unwrap();
    let err = d
        .check_space(std::slice::from_ref(&f), tmp.path())
        .unwrap_err();
    assert!(
        matches!(err, FetchError::InsufficientSpace { .. }),
        "{err:?}"
    );
}

fn ranged_hdr(name: &str, value: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(name.as_bytes(), value.as_bytes()).unwrap()
}

/// Yields 1 KiB, then blocks (polling `release`) while the headers promised more.
struct Stalling {
    sent: bool,
    release: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl io::Read for Stalling {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        use std::sync::atomic::Ordering;
        if !self.sent {
            self.sent = true;
            let n = buf.len().min(1024);
            buf[..n].fill(7);
            return Ok(n);
        }
        let until = Instant::now() + Duration::from_secs(5);
        while Instant::now() < until && !self.release.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "stall over"))
    }
}

#[test]
fn stalled_server_times_out_and_keeps_the_part() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let release = Arc::new(AtomicBool::new(false));
    let r = release.clone();
    let server = Server::start(move |req, _| {
        let body = Stalling {
            sent: false,
            release: r.clone(),
        };
        let _ = req.respond(
            tiny_http::Response::new(tiny_http::StatusCode(200), vec![], body, Some(MIB), None)
                .with_chunked_threshold(usize::MAX),
        );
    });
    let tmp = tempfile::tempdir().unwrap();
    let data = pattern(MIB);
    let start = Instant::now();
    let err = dl(&server.url())
        .with_read_timeout(Duration::from_secs(1))
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap_err();
    let took = start.elapsed();
    release.store(true, Ordering::SeqCst);
    assert!(matches!(err, FetchError::Network(_)), "{err:?}");
    assert!(took < Duration::from_secs(4), "took {took:?}");
    assert_eq!(fs::metadata(part_of(tmp.path())).unwrap().len(), 1024);
}

/// Serves `data` in 64 KiB pieces, one every 200 ms; always finishes by itself.
struct Trickle {
    data: Vec<u8>,
    pos: usize,
}

impl io::Read for Trickle {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        if self.pos > 0 {
            std::thread::sleep(Duration::from_millis(200));
        }
        let n = buf.len().min(64 * 1024).min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

#[test]
fn slow_but_alive_server_is_not_cut_off() {
    let data = pattern(11 * 64 * 1024); // ~2 s of trickle, > 3x the timeout
    let body = data.clone();
    let server = Server::start(move |req, _| {
        let len = body.len();
        let trickle = Trickle {
            data: body.clone(),
            pos: 0,
        };
        let _ = req.respond(
            tiny_http::Response::new(tiny_http::StatusCode(200), vec![], trickle, Some(len), None)
                .with_chunked_threshold(usize::MAX),
        );
    });
    let tmp = tempfile::tempdir().unwrap();
    let start = Instant::now();
    let path = dl(&server.url())
        .with_read_timeout(Duration::from_millis(500))
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap();
    assert!(start.elapsed() > Duration::from_millis(1500));
    assert_eq!(fs::read(path).unwrap(), data);
}

/// Answers a Range request with 206 and the whole file under the given
/// `Content-Range`; answers a plain GET with 200 and the whole file.
fn lying_range_server(data: Vec<u8>, content_range: String) -> Server {
    Server::start(move |req, logged| {
        let body = data.clone();
        let len = body.len();
        let (status, headers) = if logged.range.is_some() {
            (206, vec![ranged_hdr("Content-Range", &content_range)])
        } else {
            (200, vec![])
        };
        let _ = req.respond(
            tiny_http::Response::new(
                tiny_http::StatusCode(status),
                headers,
                io::Cursor::new(body),
                Some(len),
                None,
            )
            .with_chunked_threshold(usize::MAX),
        );
    })
}

fn seed_part(dir: &Path, bytes: &[u8]) {
    fs::create_dir_all(part_of(dir).parent().unwrap()).unwrap();
    fs::write(part_of(dir), bytes).unwrap();
}

#[test]
fn resume_with_wrong_content_range_restarts() {
    let data = pattern(MIB);
    let n = data.len();
    let server = lying_range_server(data.clone(), format!("bytes 0-{}/{n}", n - 1));
    let tmp = tempfile::tempdir().unwrap();
    seed_part(tmp.path(), &data[..1000]);
    let out = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(fs::read(out).unwrap(), data);
    let reqs = server.requests();
    assert_eq!(reqs.len(), 2, "{reqs:?}");
    assert!(reqs[0].range.is_some() && reqs[1].range.is_none());
}

#[test]
fn malformed_content_range_restarts() {
    let data = pattern(MIB);
    let server = lying_range_server(data.clone(), "garbage".into());
    let tmp = tempfile::tempdir().unwrap();
    seed_part(tmp.path(), &data[..1000]);
    let out = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(fs::read(out).unwrap(), data);
    assert_eq!(server.requests().len(), 2);
}

#[test]
fn wrong_total_in_content_range_restarts() {
    let data = pattern(MIB);
    let n = data.len();
    let server = lying_range_server(data.clone(), format!("bytes 1000-{}/{}", n - 1, n + 5));
    let tmp = tempfile::tempdir().unwrap();
    seed_part(tmp.path(), &data[..1000]);
    let out = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(fs::read(out).unwrap(), data);
    assert_eq!(server.requests().len(), 2);
}

#[test]
fn oversized_body_is_cut_at_size() {
    let data = pattern(MIB);
    let mut served = data.clone();
    served.extend(std::iter::repeat_n(0xAB, 100));
    let server = file_server(served, FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    let out = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(fs::metadata(&out).unwrap().len(), data.len() as u64);
    assert_eq!(fs::read(out).unwrap(), data);
}

#[test]
fn rehash_reports_progress() {
    let data = pattern(4 * MIB);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    seed_part(tmp.path(), &data[..3 * MIB]);
    let mut events = Vec::new();
    dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |p| events.push(p))
        .unwrap();
    let first_rehash = events
        .iter()
        .position(|e| matches!(e, Progress::Rehashing { .. }))
        .expect("a Rehashing event");
    let started = events
        .iter()
        .position(|e| matches!(e, Progress::Started { .. }))
        .unwrap();
    assert!(first_rehash < started);
    assert!(events.iter().any(|e| matches!(
        e,
        Progress::Rehashing { done, total } if *done == 3 * MIB as u64 && *total == 3 * MIB as u64
    )));
}

#[test]
fn concurrent_download_of_the_same_file_is_refused() {
    let data = pattern(MIB);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    let dest = dest_of(tmp.path());
    fs::create_dir_all(dest.parent().unwrap()).unwrap();
    let lock_path = format!("{}.lock", dest.display());
    let held = fs::File::create(&lock_path).unwrap();
    held.try_lock().unwrap();
    let err = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap_err();
    assert!(matches!(err, FetchError::Busy(_)), "{err:?}");
    assert!(err.to_string().contains("another torsion pull"), "{err}");
    assert_eq!(server.requests().len(), 0);
    drop(held);
    // Once the other holder is gone the download goes through and cleans up.
    dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap();
    assert!(!Path::new(&lock_path).exists());
}

#[test]
fn check_space_needs_no_spare_when_nothing_remains() {
    let data = pattern(MIB);
    let tmp = tempfile::tempdir().unwrap();
    let f = hf_file(&data);
    fs::create_dir_all(dest_of(tmp.path()).parent().unwrap()).unwrap();
    fs::write(dest_of(tmp.path()), &data).unwrap();
    let d = dl("http://127.0.0.1:1").with_space_fn(|_| Ok(0));
    d.check_space(std::slice::from_ref(&f), tmp.path()).unwrap();
}

#[test]
fn remaining_bytes_ignores_an_oversized_part() {
    let data = pattern(MIB);
    let tmp = tempfile::tempdir().unwrap();
    seed_part(tmp.path(), &pattern(MIB + 10));
    assert_eq!(
        torsion_fetch::remaining_bytes(&hf_file(&data), tmp.path()),
        data.len() as u64
    );
}

#[test]
fn oversized_part_is_discarded() {
    let data = pattern(MIB);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    seed_part(tmp.path(), &pattern(MIB + 500));
    let out = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(fs::read(out).unwrap(), data);
    assert!(server.requests()[0].range.is_none());
}

#[test]
fn complete_part_is_verified_without_a_request() {
    let data = pattern(MIB);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    seed_part(tmp.path(), &data);
    let out = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(fs::read(out).unwrap(), data);
    assert_eq!(server.requests().len(), 0);
}

#[test]
fn complete_part_with_bad_hash_is_deleted() {
    let data = pattern(MIB);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    seed_part(tmp.path(), &data);
    let mut file = hf_file(&data);
    file.sha256 = "0".repeat(64);
    let err = dl(&server.url())
        .download(&file, tmp.path(), &mut |_| {})
        .unwrap_err();
    assert!(matches!(err, FetchError::HashMismatch { .. }), "{err:?}");
    assert!(!part_of(tmp.path()).exists());
    assert_eq!(server.requests().len(), 0);
}

#[test]
fn range_not_satisfiable_is_reported() {
    let server = Server::start(|req, _| {
        let _ = req.respond(tiny_http::Response::from_string("").with_status_code(416));
    });
    let data = pattern(MIB);
    let tmp = tempfile::tempdir().unwrap();
    seed_part(tmp.path(), &data[..1000]);
    let err = dl(&server.url())
        .download(&hf_file(&data), tmp.path(), &mut |_| {})
        .unwrap_err();
    assert!(
        matches!(err, FetchError::Http { status: 416, .. }),
        "{err:?}"
    );
    assert_eq!(fs::metadata(part_of(tmp.path())).unwrap().len(), 1000);
}

fn auth_probe(token_endpoint: &str, url: &str) {
    let d = Downloader::new()
        .unwrap()
        .with_endpoint(token_endpoint)
        .with_token(Some("tok".into()));
    let _ = read_remote_header(&d, url);
}

#[test]
fn token_needs_the_same_scheme_and_port() {
    let a = Server::start(|req, _| respond_json(req, "[]"));
    let b = Server::start(|req, _| respond_json(req, "[]"));
    auth_probe(&a.url(), &format!("{}/x", b.url()));
    auth_probe(&a.url(), &format!("{}/x", a.url()));
    assert_eq!(b.requests()[0].auth, None, "other port");
    assert_eq!(a.requests()[0].auth.as_deref(), Some("Bearer tok"));
}
#[test]
fn paths_are_percent_encoded() {
    let data = pattern(512);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    let mut f = hf_file(&data);
    f.path = "dir/a b#c.gguf".into();
    f.revision = "refs/pr/1".into();
    dl(&server.url())
        .download(&f, tmp.path(), &mut |_| {})
        .unwrap();
    assert_eq!(
        server.requests()[0].path,
        "/acme/model-GGUF/resolve/refs%2Fpr%2F1/dir/a%20b%23c.gguf"
    );
}
#[test]
fn hf_tree_follows_next_links() {
    let entry = |n: &str| format!(r#"{{"path":"{n}","lfs":{{"oid":"aa","size":1}}}}"#);
    let (p1, p2) = (
        format!("[{}]", entry("a.gguf")),
        format!("[{}]", entry("b.gguf")),
    );
    let base = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let b2 = base.clone();
    let server = Server::start(move |req, logged| {
        let origin = b2.lock().unwrap().clone();
        let (body, link) = if logged.path.contains("cursor=2") {
            (p2.clone(), None)
        } else {
            (
                p1.clone(),
                Some(format!(
                    "<{origin}/api/models/acme/m/tree/r/?cursor=2>; rel=\"next\""
                )),
            )
        };
        let mut resp = tiny_http::Response::from_string(body)
            .with_header(ranged_hdr("Content-Type", "application/json"));
        if let Some(l) = link {
            resp = resp.with_header(ranged_hdr("Link", &l));
        }
        let _ = req.respond(resp);
    });
    *base.lock().unwrap() = server.url();
    let files = dl(&server.url()).hf_tree("acme/m", "r", "").unwrap();
    let names: Vec<_> = files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(names, ["a.gguf", "b.gguf"]);

    // A next link to another origin is not followed.
    let other = Server::start(|req, _| respond_json(req, "[]"));
    let o = other.url();
    let first = Server::start(move |req, _| {
        let _ = req.respond(
            tiny_http::Response::from_string(format!(
                "[{}]",
                r#"{"path":"a.gguf","lfs":{"oid":"aa","size":1}}"#
            ))
            .with_header(ranged_hdr("Content-Type", "application/json"))
            .with_header(ranged_hdr(
                "Link",
                &format!("<{o}/next?cursor=9>; rel=\"next\""),
            )),
        );
    });
    let files = dl(&first.url()).hf_tree("acme/m", "r", "").unwrap();
    assert_eq!(files.len(), 1);
    assert!(other.requests().is_empty());
}
#[test]
fn windows_device_names_and_trailing_dots_are_rejected() {
    let data = pattern(256);
    let server = file_server(data.clone(), FileOpts::default());
    let tmp = tempfile::tempdir().unwrap();
    for p in [
        "CON",
        "nul.gguf",
        "com1.txt",
        "lpt9",
        "a./b",
        "x ",
        "dir/Aux.bin",
    ] {
        let mut f = hf_file(&data);
        f.path = p.into();
        let err = dl(&server.url())
            .download(&f, tmp.path(), &mut |_| {})
            .unwrap_err();
        assert!(matches!(err, FetchError::UnsafePath(_)), "{p:?}: {err:?}");
    }
    for p in ["console.gguf", "a.b/c"] {
        let mut f = hf_file(&data);
        f.path = p.into();
        let r = dl(&server.url()).download(&f, tmp.path(), &mut |_| {});
        assert!(!matches!(r, Err(FetchError::UnsafePath(_))), "{p:?}");
    }
}
