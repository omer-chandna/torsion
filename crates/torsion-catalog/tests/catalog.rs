use std::io::Cursor;
use torsion_catalog::*;
use torsion_fetch::Downloader;
use torsion_gguf::testutil::GgufBuilder;
use torsion_gguf::{GgmlType, Value};

#[test]
fn classify_tensor_examples() {
    for n in ["blk.3.ffn_down_exps.weight", "blk.40.ffn_gate_exps.weight"] {
        assert_eq!(classify_tensor(n), WeightClass::Expert, "{n}");
    }
    for n in ["per_layer_token_embd.weight", "token_embd.weight"] {
        assert_eq!(classify_tensor(n), WeightClass::Table, "{n}");
    }
    for n in [
        "blk.0.ffn_down_shexp.weight",
        "output.weight",
        "blk.0.ffn_gate_inp.weight",
    ] {
        assert_eq!(classify_tensor(n), WeightClass::Dense, "{n}");
    }
}

#[test]
fn quant_rank_orders_by_bits() {
    let r = |s| quant_rank(s).unwrap();
    let expected = [
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "Q2_K", "Q3_K_S", "IQ3_XXS",
        "IQ3_S", "Q3_K_M", "Q3_K_L", "IQ4_XS", "IQ4_NL", "Q4_0", "Q4_K_S", "Q4_K_M", "Q5_K_S",
        "Q5_K_M", "Q6_K", "Q8_0", "BF16", "F16", "F32",
    ];
    assert_eq!(known_quants(), expected);
    for (i, q) in known_quants().iter().enumerate() {
        assert_eq!(r(q), i as u32, "{q}");
    }
    assert_eq!(quant_rank("ud-q6_k"), quant_rank("Q6_K"));
    assert_eq!(quant_rank("nope"), None);
    assert_eq!(normalize_quant("UD-Q6_K"), "Q6_K");
}

#[test]
fn find_accepts_case_and_label() {
    let c = Catalog::builtin();
    let a = c.find("Qwen4-35B-A3B:UD-Q6_K").unwrap();
    let b = c.find("qwen4-35b-a3b:q6_k").unwrap();
    assert_eq!(a, b);
    assert!(c.find("qwen4-35b-a3b:q9").is_none());
    assert!(c.find("nothing:q6_k").is_none());
}

#[test]
fn find_trims_the_id() {
    let c = Catalog::builtin();
    let a = c.find(" qwen4-35b-a3b :q6_k").unwrap();
    assert_eq!(a, c.find("qwen4-35b-a3b:q6_k").unwrap());
}

#[test]
fn qwen4_q6k_matches_the_published_files() {
    let c = Catalog::builtin();
    let (m, q) = c.find("qwen4-35b-a3b:q6_k").unwrap();
    assert_eq!(m.experts, 256);
    assert_eq!(q.label, "UD-Q6_K");
    let sizes: Vec<u64> = q.files.iter().map(|f| f.size).collect();
    assert_eq!(sizes, [29_186_981_984, 21_760_487_616]);
    assert_eq!(q.repo, "unsloth/Qwen4-35B-A3B-GGUF");
    assert_eq!(q.revision, "3260a77d6f04ad2a5b227b1915b6a1d148140fad");
    let hashes: Vec<&str> = q.files.iter().map(|f| f.sha256.as_str()).collect();
    assert_eq!(
        hashes,
        [
            "7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a",
            "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
        ]
    );
}

#[test]
fn builtin_catalog_is_consistent() {
    for m in &Catalog::builtin().models {
        assert!(!m.quants.is_empty());
        for q in &m.quants {
            for f in &q.files {
                assert_eq!(f.sha256.len(), 64, "{}", f.path);
                assert!(f.sha256.chars().all(|c| c.is_ascii_hexdigit()));
            }
            let w = q.weights;
            let sum = w.dense_bytes + w.expert_bytes + w.table_bytes;
            let total = q.total_bytes();
            assert!(sum <= total, "{} weights exceed file size", q.name);
            assert!(sum * 100 >= total * 99, "{} weights below 99%", q.name);
        }
    }
}

fn shard(no: u16, tensors: &[(&str, &[u64], GgmlType)]) -> Vec<u8> {
    let mut b = GgufBuilder::new()
        .kv("general.architecture", Value::String("qwen4exp".into()))
        .split(no, 2, 4);
    for (n, d, t) in tensors {
        b = b.tensor(n, d, *t);
    }
    b.build()
}

#[test]
fn scan_reads_breakdown_from_remote_headers() {
    let s1 = shard(
        0,
        &[
            ("token_embd.weight", &[256, 4], GgmlType::F16),
            ("blk.0.attn_q.weight", &[32, 2], GgmlType::F32),
        ],
    );
    let s2 = shard(
        1,
        &[
            ("blk.0.ffn_up_exps.weight", &[256, 2, 3], GgmlType::Q8_0),
            ("output.weight", &[64], GgmlType::F32),
        ],
    );
    let (l1, l2) = (s1.len(), s2.len());
    let (d1, d2) = (s1.clone(), s2.clone());
    let tree = format!(
        r#"[{{"path":"Q/m-00001-of-00002.gguf","lfs":{{"oid":"{}","size":{l1}}}}},
            {{"path":"Q/m-00002-of-00002.gguf","lfs":{{"oid":"{}","size":{l2}}}}}]"#,
        "aa".repeat(32),
        "bb".repeat(32)
    );
    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let port = server.server_addr().to_ip().unwrap().port();
    let server = std::sync::Arc::new(server);
    let srv = server.clone();
    let handle = std::thread::spawn(move || {
        for req in srv.incoming_requests().take(20) {
            let url = req.url().to_string();
            if url.starts_with("/api/models/o/r/tree/rev/Q") {
                let _ = req.respond(tiny_http::Response::from_string(tree.clone()));
                continue;
            }
            let data = if url.ends_with("00001-of-00002.gguf") {
                &d1
            } else {
                &d2
            };
            let hdr = |k: &str, v: String| tiny_http::Header::from_bytes(k, v).unwrap();
            let len = data.len();
            let resp = tiny_http::Response::new(
                tiny_http::StatusCode(206),
                vec![hdr("Content-Range", format!("bytes 0-{}/{len}", len - 1))],
                Cursor::new(data.clone()),
                Some(len),
                None,
            );
            let _ = req.respond(resp);
        }
    });
    let dl = Downloader::new()
        .unwrap()
        .with_endpoint(&format!("http://127.0.0.1:{port}"))
        .with_token(None);
    let files = vec![
        "Q/m-00001-of-00002.gguf".to_string(),
        "Q/m-00002-of-00002.gguf".to_string(),
    ];
    let q = scan_hf(&dl, "o/r", "rev", &files).unwrap();
    assert_eq!(q.files[0].size, l1 as u64);
    assert_eq!(q.files[1].sha256, "bb".repeat(32));
    assert_eq!(q.weights.table_bytes, 256 * 4 * 2);
    assert_eq!(q.weights.dense_bytes, 32 * 2 * 4 + 64 * 4);
    assert_eq!(q.weights.expert_bytes, 256 * 2 * 3 / 32 * 34);
    let missing = scan_hf(&dl, "o/r", "rev", &["Q/zzz.gguf".to_string()]);
    assert!(matches!(missing, Err(CatalogError::MissingFile(_))));
    server.unblock();
    handle.join().unwrap();
}

#[test]
fn scan_rejects_an_entry_without_a_hash() {
    let tree = r#"[{"path":"Q/m.gguf","lfs":{"oid":"","size":10}}]"#;
    let server = std::sync::Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
    let port = server.server_addr().to_ip().unwrap().port();
    let srv = server.clone();
    let handle = std::thread::spawn(move || {
        for req in srv.incoming_requests().take(20) {
            let _ = req.respond(tiny_http::Response::from_string(tree));
        }
    });
    let dl = Downloader::new()
        .unwrap()
        .with_endpoint(&format!("http://127.0.0.1:{port}"))
        .with_token(None);
    let r = scan_hf(&dl, "o/r", "rev", &["Q/m.gguf".to_string()]);
    assert!(
        matches!(&r, Err(CatalogError::MissingHash(p)) if p == "Q/m.gguf"),
        "{r:?}"
    );
    server.unblock();
    handle.join().unwrap();
}
