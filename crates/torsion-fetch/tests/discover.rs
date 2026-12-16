use std::fs;
use std::path::{Path, PathBuf};
use torsion_fetch::{DiscoveryRoots, LocalSource, discover, ftype_name};
use torsion_gguf::testutil::GgufBuilder;
use torsion_gguf::{GgmlType, Value};

fn roots(torsion: &Path) -> DiscoveryRoots {
    DiscoveryRoots {
        torsion_models: torsion.to_path_buf(),
        ollama: None,
        lmstudio: vec![],
        hf_hub: None,
        llama_cpp: None,
    }
}

fn model_bytes(arch: &str, name: &str, file_type: Option<u32>) -> Vec<u8> {
    let mut b = GgufBuilder::new()
        .kv("general.architecture", Value::String(arch.into()))
        .kv("general.name", Value::String(name.into()));
    if let Some(ft) = file_type {
        b = b.kv("general.file_type", Value::U32(ft));
    }
    b.tensor("t", &[32], GgmlType::F32).build()
}

fn write(path: &Path, data: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, data).unwrap();
}

fn run(r: &DiscoveryRoots) -> (Vec<torsion_fetch::LocalModel>, Vec<String>) {
    let mut warnings = Vec::new();
    let models = discover(r, &mut |w| warnings.push(w));
    (models, warnings)
}

#[test]
fn finds_ollama_model_through_manifest() {
    let tmp = tempfile::tempdir().unwrap();
    let ollama = tmp.path().join("ollama");
    let data = model_bytes("qwen35", "Qwen3.5 9B", Some(15));
    let hex = "ab".repeat(32);
    write(&ollama.join(format!("blobs/sha256-{hex}")), &data);
    // License and projector blobs must never be parsed (they are not even present).
    let manifest = format!(
        r#"{{"schemaVersion":2,"layers":[
        {{"mediaType":"application/vnd.ollama.image.license","digest":"sha256:{l}","size":3}},
        {{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{hex}","size":{n}}},
        {{"mediaType":"application/vnd.ollama.image.projector","digest":"sha256:{l}","size":3}}]}}"#,
        l = "cd".repeat(32),
        n = data.len()
    );
    write(
        &ollama.join("manifests/registry.ollama.ai/library/qwen3.5/9b"),
        manifest.as_bytes(),
    );
    write(
        &ollama.join("manifests/registry.ollama.ai/someone/thing/latest"),
        manifest.replace(&hex, &"ef".repeat(32)).as_bytes(),
    );
    let mut r = roots(&tmp.path().join("none"));
    r.ollama = Some(ollama);
    let (models, warnings) = run(&r);
    // The second manifest points at a missing blob: one warning, not listed.
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("someone"), "{warnings:?}");
    assert_eq!(models.len(), 1);
    let m = &models[0];
    assert_eq!(
        m.source,
        LocalSource::Ollama {
            name: "qwen3.5:9b".into()
        }
    );
    assert_eq!(m.architecture, "qwen35");
    assert_eq!(m.quant, "Q4_K_M");
    assert_eq!(m.name.as_deref(), Some("Qwen3.5 9B"));
    assert_eq!(m.total_bytes, data.len() as u64);
    assert_eq!(m.shard_count, 1);
    assert!(m.complete);
}

#[test]
fn ollama_names_non_library_namespace_and_bad_manifest_warns() {
    let tmp = tempfile::tempdir().unwrap();
    let ollama = tmp.path().join("ollama");
    let data = model_bytes("llama", "X", None);
    let hex = "12".repeat(32);
    write(&ollama.join(format!("blobs/sha256-{hex}")), &data);
    write(
        &ollama.join("manifests/registry.ollama.ai/someone/thing/latest"),
        format!(r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{hex}","size":1}}]}}"#).as_bytes(),
    );
    write(
        &ollama.join("manifests/registry.ollama.ai/library/bad/1"),
        b"{not json",
    );
    let mut r = roots(&tmp.path().join("none"));
    r.ollama = Some(ollama);
    let (models, warnings) = run(&r);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(models.len(), 1);
    assert_eq!(
        models[0].source,
        LocalSource::Ollama {
            name: "someone/thing:latest".into()
        }
    );
    assert_eq!(models[0].quant, "unknown");
}

#[test]
fn finds_split_model_once_and_marks_incomplete_when_shard_missing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("big");
    let shard = |no: u16| {
        GgufBuilder::new()
            .kv("general.architecture", Value::String("llama".into()))
            .split(no - 1, 3, 3)
            .tensor(&format!("t{no}"), &[32], GgmlType::F32)
            .build()
    };
    let s1 = shard(1);
    let s3 = shard(3);
    write(&dir.join("m-00001-of-00003.gguf"), &s1);
    write(&dir.join("m-00003-of-00003.gguf"), &s3);
    // A complete split model too.
    for no in 1..=2u16 {
        let b = GgufBuilder::new()
            .kv("general.architecture", Value::String("llama".into()))
            .split(no - 1, 2, 2)
            .tensor(&format!("t{no}"), &[32], GgmlType::F32)
            .build();
        write(&dir.join(format!("ok-{no:05}-of-00002.gguf")), &b);
    }
    let (models, warnings) = run(&roots(tmp.path()));
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(models.len(), 2, "{models:?}");
    let inc = models
        .iter()
        .find(|m| m.path.ends_with("m-00001-of-00003.gguf"))
        .unwrap();
    assert!(!inc.complete);
    assert_eq!(inc.shard_count, 3);
    assert_eq!(inc.total_bytes, (s1.len() + s3.len()) as u64);
    let ok = models
        .iter()
        .find(|m| m.path.ends_with("ok-00001-of-00002.gguf"))
        .unwrap();
    assert!(ok.complete);
    assert_eq!(ok.shard_count, 2);
}

#[test]
fn split_model_without_first_shard_warns_and_is_skipped() {
    let tmp = tempfile::tempdir().unwrap();
    let b = GgufBuilder::new()
        .kv("general.architecture", Value::String("llama".into()))
        .split(1, 2, 2)
        .tensor("t", &[32], GgmlType::F32)
        .build();
    write(&tmp.path().join("m-00002-of-00002.gguf"), &b);
    let (models, warnings) = run(&roots(tmp.path()));
    assert!(models.is_empty());
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("m-00001-of-00002.gguf"),
        "{warnings:?}"
    );
}

#[test]
fn skips_junk_and_partial_files_with_warnings() {
    let tmp = tempfile::tempdir().unwrap();
    let junk: Vec<u8> = (0..4096u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
        .collect();
    write(&tmp.path().join("junk.gguf"), &junk);
    let good = model_bytes("llama", "G", Some(2));
    write(&tmp.path().join("trunc.gguf"), &good[..20]);
    write(&tmp.path().join("half.gguf.part"), &good);
    let (models, warnings) = run(&roots(tmp.path()));
    assert!(models.is_empty(), "{models:?}");
    // junk.gguf and trunc.gguf warn; the `.part` file is not a `.gguf` and is ignored.
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(warnings.iter().any(|w| w.contains("junk.gguf")));
    assert!(warnings.iter().any(|w| w.contains("trunc.gguf")));
}

#[test]
fn skips_projector_files() {
    let tmp = tempfile::tempdir().unwrap();
    let b = GgufBuilder::new()
        .kv("general.architecture", Value::String("clip".into()))
        .kv("general.type", Value::String("mmproj".into()))
        .tensor("t", &[32], GgmlType::F32)
        .build();
    write(&tmp.path().join("mmproj-x.gguf"), &b);
    let m = GgufBuilder::new()
        .kv("general.architecture", Value::String("llama".into()))
        .kv("general.type", Value::String("model".into()))
        .tensor("t", &[32], GgmlType::F32)
        .build();
    write(&tmp.path().join("UPPER.GGUF"), &m);
    let (models, warnings) = run(&roots(tmp.path()));
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(models.len(), 1);
    assert!(models[0].path.ends_with("UPPER.GGUF"));
    assert_eq!(models[0].architecture, "llama");
}

#[test]
fn hf_cache_repo_name_and_symlinks_and_duplicates() {
    let tmp = tempfile::tempdir().unwrap();
    let hub = tmp.path().join("hub");
    let data = model_bytes("llama", "H", Some(18));
    let repo = hub.join("models--org--repo");
    write(&repo.join("blobs/abc123"), &data);
    let snap = repo.join("snapshots/rev");
    fs::create_dir_all(&snap).unwrap();
    let link = snap.join("m.gguf");
    #[cfg(unix)]
    std::os::unix::fs::symlink(repo.join("blobs/abc123"), &link).unwrap();
    #[cfg(windows)]
    if std::os::windows::fs::symlink_file(repo.join("blobs/abc123"), &link).is_err() {
        fs::copy(repo.join("blobs/abc123"), &link).unwrap();
    }
    let mut r = roots(&tmp.path().join("none"));
    r.hf_hub = Some(hub.clone());
    // The same folder given twice as LM Studio roots must not duplicate.
    r.lmstudio = vec![hub.clone()];
    let (models, warnings) = run(&r);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(models.len(), 1, "{models:?}");
    assert_eq!(
        models[0].source,
        LocalSource::HuggingFaceCache {
            repo: "org/repo".into()
        }
    );
    assert_eq!(models[0].quant, "Q6_K");
}

#[test]
fn sources_are_tagged_and_ordered() {
    let tmp = tempfile::tempdir().unwrap();
    let d = |n: &str| -> PathBuf { tmp.path().join(n) };
    let b = model_bytes("llama", "x", Some(15));
    write(&d("t/b.gguf"), &b);
    write(&d("t/a.gguf"), &b);
    write(&d("lm/c.gguf"), &b);
    write(&d("lc/d.gguf"), &b);
    let mut r = roots(&d("t"));
    r.lmstudio = vec![d("lm"), d("missing")];
    r.llama_cpp = Some(d("lc"));
    let (models, warnings) = run(&r);
    assert!(warnings.is_empty());
    let srcs: Vec<_> = models.iter().map(|m| m.source.clone()).collect();
    assert_eq!(
        srcs,
        vec![
            LocalSource::Torsion,
            LocalSource::Torsion,
            LocalSource::LmStudio,
            LocalSource::LlamaCpp
        ]
    );
    assert!(models[0].path.ends_with("a.gguf"));
}

#[test]
fn ftype_names_match_llama_cpp() {
    assert_eq!(ftype_name(15), "Q4_K_M");
    assert_eq!(ftype_name(18), "Q6_K");
    assert_eq!(ftype_name(32), "BF16");
    assert_eq!(ftype_name(0), "F32");
    assert_eq!(ftype_name(30), "IQ4_XS");
    assert_eq!(ftype_name(4), "unknown");
    assert_eq!(ftype_name(999), "unknown");
}

/// Manual check against this machine: `cargo test -p torsion-fetch --test discover -- --ignored --nocapture`.
#[test]
#[ignore]
fn lists_real_machine_models() {
    let tmp = tempfile::tempdir().unwrap();
    let r = DiscoveryRoots::default_for_user(tmp.path());
    let (models, warnings) = run(&r);
    for m in &models {
        println!(
            "{:?} | {} | {} | {:?} | {} | {} bytes | shards {} complete {}",
            m.source,
            m.architecture,
            m.quant,
            m.name,
            m.path.display(),
            m.total_bytes,
            m.shard_count,
            m.complete
        );
    }
    for w in &warnings {
        println!("WARN {w}");
    }
}

fn ollama_manifest(hex: &str) -> String {
    format!(
        r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{hex}","size":1}}]}}"#
    )
}

#[test]
fn ollama_tags_sharing_a_blob_pick_the_first_sorted_tag() {
    let tmp = tempfile::tempdir().unwrap();
    let ollama = tmp.path().join("ollama");
    let hex = "34".repeat(32);
    write(
        &ollama.join(format!("blobs/sha256-{hex}")),
        &model_bytes("llama", "X", Some(15)),
    );
    for tag in ["latest", "9b"] {
        write(
            &ollama.join(format!("manifests/registry.ollama.ai/library/m/{tag}")),
            ollama_manifest(&hex).as_bytes(),
        );
    }
    let mut r = roots(&tmp.path().join("none"));
    r.ollama = Some(ollama);
    for _ in 0..3 {
        let (models, warnings) = run(&r);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(models.len(), 1, "{models:?}");
        assert_eq!(
            models[0].source,
            LocalSource::Ollama {
                name: "m:9b".into()
            }
        );
    }
}

#[test]
fn junk_file_reached_through_two_roots_warns_once() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("shared");
    write(&dir.join("junk.gguf"), &[7u8; 2048]);
    let mut r = roots(&dir);
    r.lmstudio = vec![dir.clone()];
    r.llama_cpp = Some(dir);
    let (models, warnings) = run(&r);
    assert!(models.is_empty());
    assert_eq!(warnings.len(), 1, "{warnings:?}");
}

#[test]
fn oversized_manifest_is_skipped_with_one_warning() {
    let tmp = tempfile::tempdir().unwrap();
    let ollama = tmp.path().join("ollama");
    let big = vec![b' '; 1024 * 1024 + 1];
    write(
        &ollama.join("manifests/registry.ollama.ai/library/big/latest"),
        &big,
    );
    let mut r = roots(&tmp.path().join("none"));
    r.ollama = Some(ollama);
    let (models, warnings) = run(&r);
    assert!(models.is_empty());
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("big"), "{warnings:?}");
    assert!(warnings[0].contains("too large"), "{warnings:?}");
}

fn split_shard(no: u16, count: u16, header_no: u16, header_count: u16) -> (String, Vec<u8>) {
    let b = GgufBuilder::new()
        .kv("general.architecture", Value::String("llama".into()))
        .split(header_no, header_count, i32::from(count))
        .tensor(&format!("t{no}"), &[32], GgmlType::F32)
        .build();
    (format!("bad-{no:05}-of-{count:05}.gguf"), b)
}

#[test]
fn split_model_with_mismatched_shard_is_incomplete_with_one_warning() {
    for (wrong_no, wrong_count, what) in [(0, 2, "split.no"), (1, 3, "split.count")] {
        let tmp = tempfile::tempdir().unwrap();
        let (n1, b1) = split_shard(1, 2, 0, 2);
        // Shard 2 exists but declares the wrong (0-based) position or count.
        let (n2, b2) = split_shard(2, 2, wrong_no, wrong_count);
        write(&tmp.path().join(n1), &b1);
        write(&tmp.path().join(n2), &b2);
        let (models, warnings) = run(&roots(tmp.path()));
        assert_eq!(models.len(), 1, "{what}: {models:?}");
        assert!(!models[0].complete, "{what}");
        assert_eq!(models[0].shard_count, 2);
        assert_eq!(warnings.len(), 1, "{what}: {warnings:?}");
        assert!(
            warnings[0].contains("bad-00001-of-00002.gguf"),
            "{warnings:?}"
        );
        assert!(warnings[0].contains(what), "{warnings:?}");
    }
}

#[test]
fn env_precedence() {
    let home = PathBuf::from("/h");
    let mk = |pairs: &[(&str, &str)]| {
        let m: std::collections::HashMap<String, PathBuf> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), PathBuf::from(v)))
            .collect();
        move |k: &str| m.get(k).cloned()
    };
    let t = Path::new("/t");

    let r = DiscoveryRoots::from_env(
        t,
        Some(&home),
        &mk(&[
            ("HF_HUB_CACHE", "/hub"),
            ("HF_HOME", "/hfhome"),
            ("OLLAMA_MODELS", "/oll"),
            ("LLAMA_CACHE", "/lc"),
        ]),
    );
    assert_eq!(r.hf_hub, Some(PathBuf::from("/hub")));
    assert_eq!(r.ollama, Some(PathBuf::from("/oll")));
    assert_eq!(r.llama_cpp, Some(PathBuf::from("/lc")));

    let r = DiscoveryRoots::from_env(t, Some(&home), &mk(&[("HF_HOME", "/hfhome")]));
    assert_eq!(r.hf_hub, Some(PathBuf::from("/hfhome").join("hub")));

    let r = DiscoveryRoots::from_env(t, Some(&home), &mk(&[]));
    assert_eq!(r.hf_hub, Some(home.join(".cache/huggingface/hub")));
    assert_eq!(r.ollama, Some(home.join(".ollama/models")));
    assert!(r.llama_cpp.unwrap().ends_with("llama.cpp"));
    assert_eq!(r.torsion_models, PathBuf::from("/t"));

    let r = DiscoveryRoots::from_env(t, None, &mk(&[]));
    assert!(r.hf_hub.is_none() && r.ollama.is_none() && r.lmstudio.is_empty());
}

#[test]
fn ollama_hostile_digest_is_skipped() {
    let tmp = tempfile::tempdir().unwrap();
    let ollama = tmp.path().join("ollama");
    // A real model outside blobs/ that the traversal digest would reach.
    write(&ollama.join("x"), &model_bytes("llama", "X", Some(15)));
    write(
        &ollama.join("manifests/registry.ollama.ai/library/evil/latest"),
        ollama_manifest("../../x").as_bytes(),
    );
    let mut r = roots(&tmp.path().join("none"));
    r.ollama = Some(ollama);
    let (models, warnings) = run(&r);
    assert!(models.is_empty(), "{models:?}");
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("bad digest"), "{warnings:?}");
}

#[test]
fn ollama_manifest_without_model_layer_is_skipped_silently() {
    let tmp = tempfile::tempdir().unwrap();
    let ollama = tmp.path().join("ollama");
    write(
        &ollama.join("manifests/registry.ollama.ai/library/nolayer/latest"),
        br#"{"layers":[{"mediaType":"application/vnd.ollama.image.license","digest":"sha256:ab","size":1}]}"#,
    );
    let mut r = roots(&tmp.path().join("none"));
    r.ollama = Some(ollama);
    let (models, warnings) = run(&r);
    assert!(models.is_empty());
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[test]
fn ollama_wrong_depth_manifest_is_skipped_silently() {
    let tmp = tempfile::tempdir().unwrap();
    let ollama = tmp.path().join("ollama");
    let hex = "56".repeat(32);
    write(
        &ollama.join(format!("blobs/sha256-{hex}")),
        &model_bytes("llama", "X", Some(15)),
    );
    for rel in ["a/b/c", "x/y/z/w/v"] {
        write(
            &ollama.join("manifests").join(rel),
            ollama_manifest(&hex).as_bytes(),
        );
    }
    let mut r = roots(&tmp.path().join("none"));
    r.ollama = Some(ollama);
    let (models, warnings) = run(&r);
    assert!(models.is_empty(), "{models:?}");
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[cfg(unix)]
#[test]
fn symlink_loop_does_not_hang() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("d");
    fs::create_dir_all(&dir).unwrap();
    std::os::unix::fs::symlink(tmp.path(), dir.join("up")).unwrap();
    write(
        &tmp.path().join("m.gguf"),
        &model_bytes("llama", "L", Some(15)),
    );
    let (models, _warnings) = run(&roots(tmp.path()));
    assert_eq!(models.len(), 1, "{models:?}");
}

#[test]
fn single_shard_split_name_is_complete() {
    let tmp = tempfile::tempdir().unwrap();
    write(
        &tmp.path().join("m-00001-of-00001.gguf"),
        &model_bytes("llama", "S", Some(15)),
    );
    let (models, warnings) = run(&roots(tmp.path()));
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(models.len(), 1, "{models:?}");
    assert!(models[0].complete);
    assert_eq!(models[0].shard_count, 1);
}

#[test]
fn plain_name_with_split_count_is_incomplete() {
    let tmp = tempfile::tempdir().unwrap();
    let b = GgufBuilder::new()
        .kv("general.architecture", Value::String("llama".into()))
        .split(0, 2, 2)
        .tensor("t", &[32], GgmlType::F32)
        .build();
    write(&tmp.path().join("m.gguf"), &b);
    let (models, warnings) = run(&roots(tmp.path()));
    assert_eq!(models.len(), 1, "{models:?}");
    assert!(!models[0].complete);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("m.gguf"), "{warnings:?}");
}
