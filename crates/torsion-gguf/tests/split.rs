use std::fs;
use std::path::{Path, PathBuf};

use torsion_gguf::testutil::GgufBuilder;
use torsion_gguf::{GgmlType, GgufError, GgufFile, GgufModel, Value};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("torsion-split-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn shard(no: u16, count: u16, total: i32, tensors: &[&str]) -> Vec<u8> {
    let mut b = GgufBuilder::new()
        .kv("general.architecture", Value::String("qwen".into()))
        .split(no, count, total);
    for t in tensors {
        b = b.tensor(t, &[64], GgmlType::F32);
    }
    b.build()
}

fn write_pair(dir: &Path) -> (PathBuf, PathBuf) {
    let p1 = dir.join("m-00001-of-00002.gguf");
    let p2 = dir.join("m-00002-of-00002.gguf");
    fs::write(&p1, shard(0, 2, 3, &["a", "b"])).unwrap();
    fs::write(&p2, shard(1, 2, 3, &["c"])).unwrap();
    (p1, p2)
}

#[test]
fn opens_two_shard_model_from_either_shard() {
    let d = TempDir::new("either");
    let (p1, p2) = write_pair(d.path());
    let a = GgufModel::open(&p1).unwrap();
    let b = GgufModel::open(&p2).unwrap();
    assert_eq!(a.shards.len(), 2);
    assert_eq!(b.shards.len(), 2);
    assert_eq!(a.tensors.len(), 3);
    assert_eq!(a.tensors.len(), b.tensors.len());
    assert_eq!(a.architecture(), Some("qwen"));
    assert_eq!(a.total_bytes(), a.shard_sizes.iter().sum::<u64>());
    assert_eq!(a.tensor("c").unwrap().shard, 1);
    assert!(a.tensor("zzz").is_none());
}

#[test]
fn missing_shard_is_reported_by_name() {
    let d = TempDir::new("missing");
    let (p1, p2) = write_pair(d.path());
    fs::remove_file(&p2).unwrap();
    match GgufModel::open(&p1) {
        Err(GgufError::BadSplit(msg)) => assert!(msg.contains("00002-of-00002"), "{msg}"),
        other => panic!("expected BadSplit, got {other:?}"),
    }
}

#[test]
fn shard_with_wrong_split_no_is_rejected() {
    let d = TempDir::new("wrongno");
    let (p1, p2) = write_pair(d.path());
    fs::write(&p2, shard(0, 2, 3, &["c"])).unwrap();
    assert!(matches!(GgufModel::open(&p1), Err(GgufError::BadSplit(_))));
}

#[test]
fn shard_with_wrong_split_count_or_tensor_total_is_rejected() {
    let d = TempDir::new("wrongcount");
    let (p1, p2) = write_pair(d.path());
    fs::write(&p2, shard(1, 3, 3, &["c"])).unwrap();
    assert!(matches!(GgufModel::open(&p1), Err(GgufError::BadSplit(_))));
    fs::write(&p2, shard(1, 2, 3, &["c", "d"])).unwrap();
    assert!(matches!(GgufModel::open(&p1), Err(GgufError::BadSplit(_))));
}

#[test]
fn tensor_offsets_are_absolute_per_shard() {
    let d = TempDir::new("offsets");
    let (p1, p2) = write_pair(d.path());
    let m = GgufModel::open(&p1).unwrap();
    let h1 = GgufFile::open(&p1).unwrap();
    let h2 = GgufFile::open(&p2).unwrap();
    for t in &m.tensors {
        let h = if t.shard == 0 { &h1 } else { &h2 };
        assert_eq!(t.file_offset, h.data_offset + t.info.offset);
    }
    let b = m.tensor("b").unwrap();
    assert_eq!(b.shard, 0);
    assert!(b.info.offset > 0);
    let c = m.tensor("c").unwrap();
    assert_eq!(c.file_offset, h2.data_offset);
}

#[test]
fn single_file_is_a_one_shard_model() {
    let d = TempDir::new("single");
    let p = d.path().join("plain.gguf");
    fs::write(&p, shard(0, 1, 1, &["a"])).unwrap();
    let m = GgufModel::open(&p).unwrap();
    assert_eq!(m.shards, vec![p.clone()]);
    assert_eq!(m.tensors.len(), 1);
    assert_eq!(GgufModel::split_paths(&p), None);

    let p2 = d.path().join("nometa.gguf");
    fs::write(
        &p2,
        GgufBuilder::new().tensor("a", &[8], GgmlType::F32).build(),
    )
    .unwrap();
    assert_eq!(GgufModel::open(&p2).unwrap().shards.len(), 1);
}

#[test]
fn split_paths_parses_the_name_pattern() {
    let p = Path::new("dir/Q-UD-Q6_K-00002-of-00003.GGUF");
    let v = GgufModel::split_paths(p).unwrap();
    assert_eq!(v.len(), 3);
    assert_eq!(v[0], Path::new("dir/Q-UD-Q6_K-00001-of-00003.GGUF"));
    assert_eq!(v[2], Path::new("dir/Q-UD-Q6_K-00003-of-00003.GGUF"));
    assert_eq!(
        GgufModel::split_paths(Path::new("a-0001-of-0002.gguf")),
        None
    );
    assert_eq!(
        GgufModel::split_paths(Path::new("a-00004-of-00003.gguf")),
        None
    );
    assert_eq!(
        GgufModel::split_paths(Path::new("a-00000-of-00003.gguf")),
        None
    );
    assert_eq!(GgufModel::split_paths(Path::new("plain.gguf")), None);
}

#[test]
fn duplicate_tensor_across_shards_is_rejected() {
    let d = TempDir::new("dupacross");
    let p1 = d.path().join("m-00001-of-00002.gguf");
    let p2 = d.path().join("m-00002-of-00002.gguf");
    fs::write(&p1, shard(0, 2, 2, &["a"])).unwrap();
    fs::write(&p2, shard(1, 2, 2, &["a"])).unwrap();
    match GgufModel::open(&p1) {
        Err(GgufError::BadSplit(m)) => assert!(m.contains("tensor a appears"), "{m}"),
        other => panic!("expected BadSplit, got {other:?}"),
    }
}

#[test]
fn missing_middle_shard_is_named() {
    let d = TempDir::new("middle");
    let p1 = d.path().join("m-00001-of-00003.gguf");
    let p3 = d.path().join("m-00003-of-00003.gguf");
    fs::write(&p1, shard(0, 3, 2, &["a"])).unwrap();
    fs::write(&p3, shard(2, 3, 2, &["b"])).unwrap();
    match GgufModel::open(&p1) {
        Err(GgufError::BadSplit(m)) => {
            assert!(m.contains("missing shard 2 of 3"), "{m}");
            assert!(m.contains("m-00002-of-00003.gguf"), "{m}");
        }
        other => panic!("expected BadSplit, got {other:?}"),
    }
}

#[test]
fn split_count_on_a_plain_name_is_rejected() {
    let d = TempDir::new("plainsplit");
    let p = d.path().join("model.gguf");
    fs::write(&p, shard(0, 2, 1, &["a"])).unwrap();
    match GgufModel::open(&p) {
        Err(GgufError::BadSplit(m)) => assert!(m.contains("split.count"), "{m}"),
        other => panic!("expected BadSplit, got {other:?}"),
    }
}

#[test]
fn single_shard_name_without_split_keys_opens_as_one_file() {
    let d = TempDir::new("one-of-one");
    let p = d.path().join("m-00001-of-00001.gguf");
    fs::write(
        &p,
        GgufBuilder::new().tensor("a", &[8], GgmlType::F32).build(),
    )
    .unwrap();
    let m = GgufModel::open(&p).unwrap();
    assert_eq!(m.shards.len(), 1);
    assert_eq!(m.tensors.len(), 1);

    // With split keys present they are still validated.
    fs::write(&p, shard(1, 1, 1, &["a"])).unwrap();
    assert!(matches!(GgufModel::open(&p), Err(GgufError::BadSplit(_))));
}

#[test]
fn model_header_does_not_duplicate_tensors() {
    let d = TempDir::new("hdrtensors");
    let (p1, _p2) = write_pair(d.path());
    let m = GgufModel::open(&p1).unwrap();
    assert!(m.header.tensors.is_empty());
    assert_eq!(m.tensors.len(), 3);
}
