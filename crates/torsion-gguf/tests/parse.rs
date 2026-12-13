use std::io::Cursor;

use torsion_gguf::testutil::GgufBuilder;
use torsion_gguf::{GgmlType, GgufError, GgufFile, TensorInfo, Value};

fn parse(bytes: &[u8]) -> Result<GgufFile, GgufError> {
    GgufFile::read(&mut Cursor::new(bytes), bytes.len() as u64)
}

fn t(ty: GgmlType, dims: &[u64]) -> TensorInfo {
    TensorInfo {
        name: "x".into(),
        dims: dims.to_vec(),
        ggml_type: ty,
        offset: 0,
    }
}

#[test]
fn parses_metadata_of_every_value_type() {
    let kinds = vec![
        ("u8", Value::U8(200)),
        ("i8", Value::I8(-5)),
        ("u16", Value::U16(60_000)),
        ("i16", Value::I16(-30_000)),
        ("u32", Value::U32(4_000_000_000)),
        ("i32", Value::I32(-2_000_000_000)),
        ("f32", Value::F32(1.5)),
        ("bool", Value::Bool(true)),
        ("string", Value::String("héllo".into())),
        ("u64", Value::U64(u64::MAX)),
        ("i64", Value::I64(i64::MIN)),
        ("f64", Value::F64(-2.25)),
        (
            "array",
            Value::Array(vec![Value::String("a".into()), Value::String("bc".into())]),
        ),
    ];
    let mut b = GgufBuilder::new();
    for (k, v) in &kinds {
        b = b.kv(k, v.clone());
    }
    let f = parse(&b.build()).unwrap();
    assert_eq!(f.version, 3);
    for (k, v) in &kinds {
        assert_eq!(f.get(k), Some(v), "{k}");
    }
    assert_eq!(Value::U8(7).as_u64(), Some(7));
    assert_eq!(Value::I32(-1).as_u64(), None);
    assert_eq!(Value::U64(u64::MAX).as_i64(), None);
    assert_eq!(Value::F32(1.5).as_f64(), Some(1.5));
}

#[test]
fn computes_data_offset_with_default_alignment() {
    let bytes = GgufBuilder::new()
        .kv("general.architecture", Value::String("llama".into()))
        .tensor("w", &[64], GgmlType::F32)
        .build();
    let f = parse(&bytes).unwrap();
    assert_eq!(f.alignment, 32);
    assert_eq!(f.data_offset % 32, 0);
    assert_eq!(f.data_offset, bytes.len() as u64 - 256);
    assert_eq!(f.architecture(), Some("llama"));
}

#[test]
fn honors_general_alignment() {
    let bytes = GgufBuilder::new()
        .kv("general.alignment", Value::U32(64))
        .tensor("w", &[10], GgmlType::F32)
        .build();
    let f = parse(&bytes).unwrap();
    assert_eq!(f.alignment, 64);
    assert_eq!(f.data_offset % 64, 0);
}

#[test]
fn rejects_bad_alignment() {
    let bytes = GgufBuilder::new()
        .kv("general.alignment", Value::U32(48))
        .build();
    assert!(matches!(parse(&bytes), Err(GgufError::BadAlignment(48))));
}

#[test]
fn arch_u64_reads_prefixed_key() {
    let bytes = GgufBuilder::new()
        .kv("general.architecture", Value::String("qwen".into()))
        .kv("qwen.block_count", Value::U32(40))
        .build();
    assert_eq!(parse(&bytes).unwrap().arch_u64("block_count"), Some(40));
}

#[test]
fn tensor_byte_sizes_match_ggml() {
    assert_eq!(t(GgmlType::Q6_K, &[2048, 512]).n_bytes(), Some(860_160));
    assert_eq!(
        t(GgmlType::Q8_0, &[128, 160_003_584]).n_bytes(),
        Some(21_760_487_424)
    );
    assert_eq!(t(GgmlType::Q4_K, &[2048, 256]).n_bytes(), Some(294_912));
    assert_eq!(t(GgmlType::Q5_K, &[2048, 512]).n_bytes(), Some(720_896));
    assert_eq!(t(GgmlType::BF16, &[10]).n_bytes(), Some(20));
    assert_eq!(t(GgmlType::Unknown(99), &[256]).n_bytes(), None);
}

#[test]
fn type_ids_round_trip() {
    for id in 0..64 {
        assert_eq!(GgmlType::from_id(id).id(), id);
    }
    assert_eq!(GgmlType::from_id(30), GgmlType::BF16);
    assert_eq!(GgmlType::from_id(39), GgmlType::MXFP4);
    assert_eq!(GgmlType::Q6_K.name(), "Q6_K");
}

#[test]
fn rejects_bad_magic() {
    let mut bytes = GgufBuilder::new().build();
    bytes[..4].copy_from_slice(b"GGML");
    assert!(matches!(parse(&bytes), Err(GgufError::BadMagic(m)) if &m == b"GGML"));
}

#[test]
fn rejects_version_1() {
    let mut bytes = GgufBuilder::new().build();
    bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        parse(&bytes),
        Err(GgufError::UnsupportedVersion(1))
    ));
}

#[test]
fn accepts_version_2() {
    let mut bytes = GgufBuilder::new().build();
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(parse(&bytes).unwrap().version, 2);
}

#[test]
fn every_truncation_is_an_error_not_a_panic() {
    let full = GgufBuilder::new()
        .kv("general.architecture", Value::String("llama".into()))
        .kv(
            "tokens",
            Value::Array(vec![Value::String("a".into()), Value::String("b".into())]),
        )
        .tensor("w", &[64], GgmlType::F32)
        .tensor("v", &[256], GgmlType::Q4_K)
        .build();
    assert!(parse(&full).is_ok());
    for n in 0..full.len() {
        assert!(parse(&full[..n]).is_err(), "prefix of {n} bytes parsed");
    }
}

#[test]
fn huge_declared_array_length_is_rejected() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.push(b'k');
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
    assert!(matches!(parse(&bytes), Err(GgufError::TooLarge { .. })));
}

#[test]
fn huge_declared_string_length_is_rejected() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
    assert!(matches!(parse(&bytes), Err(GgufError::TooLarge { .. })));
}

#[test]
#[ignore]
fn reads_real_model_header() {
    let path = std::env::var("TORSION_TEST_GGUF").expect("set TORSION_TEST_GGUF");
    let f = GgufFile::open(std::path::Path::new(&path)).unwrap();
    println!(
        "arch={:?} version={} tensors={} metadata={} data_offset={}",
        f.architecture(),
        f.version,
        f.tensors.len(),
        f.metadata.len(),
        f.data_offset
    );
    assert!(f.architecture().is_some());
    assert!(!f.tensors.is_empty());
}

const BIG: u64 = 64 << 30;

fn header(kv_count: u64) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&kv_count.to_le_bytes());
    b
}

fn parse_big(bytes: &[u8]) -> Result<GgufFile, GgufError> {
    GgufFile::read(&mut Cursor::new(bytes), BIG)
}

#[test]
fn one_gib_string_is_rejected_without_allocating() {
    let mut b = header(1);
    b.extend_from_slice(&(1u64 << 30).to_le_bytes());
    assert!(matches!(parse_big(&b), Err(GgufError::TooLarge { .. })));
}

#[test]
fn huge_n_dims_is_rejected() {
    let mut b = GgufBuilder::new().build();
    b[8..16].copy_from_slice(&1u64.to_le_bytes());
    b[16..24].copy_from_slice(&0u64.to_le_bytes());
    b.truncate(24);
    b.extend_from_slice(&1u64.to_le_bytes());
    b.push(b'w');
    b.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(parse_big(&b), Err(GgufError::TooLarge { .. })));
}

#[test]
fn huge_array_count_with_large_file_is_rejected() {
    let mut b = header(1);
    b.extend_from_slice(&1u64.to_le_bytes());
    b.push(b'k');
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&(1u64 << 32).to_le_bytes());
    assert!(matches!(parse_big(&b), Err(GgufError::TooLarge { .. })));
}

#[test]
fn huge_kv_and_tensor_counts_are_rejected() {
    assert!(matches!(
        parse_big(&header(1 << 40)),
        Err(GgufError::TooLarge { .. })
    ));
    let mut b = header(0);
    b[8..16].copy_from_slice(&(1u64 << 40).to_le_bytes());
    assert!(matches!(parse_big(&b), Err(GgufError::TooLarge { .. })));
}

#[test]
fn non_model_files_are_errors() {
    let dir = std::env::temp_dir().join(format!("torsion-gguf-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cases: [(&str, Vec<u8>); 3] = [
        ("empty", Vec::new()),
        (
            "random",
            (0..4096u32)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect(),
        ),
        ("text", b"MIT License\n\nCopyright".to_vec()),
    ];
    for (name, bytes) in cases {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        assert!(GgufFile::open(&p).is_err(), "{name}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn partial_download_with_full_length_parses_header() {
    let full = GgufBuilder::new()
        .kv("general.architecture", Value::String("llama".into()))
        .tensor("w", &[64], GgmlType::F32)
        .build();
    let data_offset = parse(&full).unwrap().data_offset as usize;
    let f = GgufFile::read(&mut Cursor::new(&full[..data_offset]), full.len() as u64).unwrap();
    assert_eq!(f.tensors.len(), 1);
    assert_eq!(f.architecture(), Some("llama"));
}

/// Raw file with one tensor: `ty_id`, `dims`, `offset`, then `data_len` bytes
/// of tensor data after the 32-aligned header.
fn one_tensor_file(ty_id: u32, dims: &[u64], offset: u64, data_len: usize) -> Vec<u8> {
    let mut b = header(0);
    b[8..16].copy_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.push(b'w');
    b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&ty_id.to_le_bytes());
    b.extend_from_slice(&offset.to_le_bytes());
    let data_offset = b.len().div_ceil(32) * 32;
    b.resize(data_offset + data_len, 0);
    b
}

#[test]
fn unknown_type_with_huge_offset_is_an_error_not_a_panic() {
    let bytes = one_tensor_file(200, &[16], u64::MAX - 10, 64);
    assert!(matches!(parse(&bytes), Err(GgufError::BadTensor(_))));
}

#[test]
fn unknown_type_with_in_range_offset_is_accepted() {
    let bytes = one_tensor_file(200, &[16], 0, 64);
    assert!(parse(&bytes).is_ok());
}

#[test]
fn offset_past_end_of_file_is_rejected() {
    let bytes = one_tensor_file(0, &[4], 4096, 16);
    assert!(matches!(parse(&bytes), Err(GgufError::BadTensor(_))));
}

#[test]
fn ragged_tensor_is_rejected() {
    // Q4_0 has 32-element blocks; 33 elements is ragged.
    let bytes = one_tensor_file(2, &[33], 0, 128);
    assert!(matches!(parse(&bytes), Err(GgufError::BadTensor(_))));
}

#[test]
fn misaligned_offset_is_rejected() {
    let bytes = one_tensor_file(0, &[4], 16, 64);
    assert!(matches!(parse(&bytes), Err(GgufError::BadTensor(_))));
}

#[test]
fn model_open_with_crafted_offset_does_not_panic() {
    let dir = std::env::temp_dir().join(format!("torsion-gguf-crafted-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("evil.gguf");
    std::fs::write(&p, one_tensor_file(200, &[16], u64::MAX - 10, 64)).unwrap();
    assert!(torsion_gguf::GgufModel::open(&p).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn duplicate_metadata_key_is_rejected() {
    let bytes = GgufBuilder::new()
        .kv("general.name", Value::String("a".into()))
        .kv("general.name", Value::String("b".into()))
        .build();
    match parse(&bytes) {
        Err(GgufError::DuplicateKey(k)) => assert_eq!(k, "general.name"),
        other => panic!("expected DuplicateKey, got {other:?}"),
    }
}

#[test]
fn duplicate_tensor_name_is_rejected() {
    let bytes = GgufBuilder::new()
        .tensor("w", &[8], GgmlType::F32)
        .tensor("w", &[8], GgmlType::F32)
        .build();
    match parse(&bytes) {
        Err(GgufError::BadTensor(m)) => assert!(m.contains("duplicate tensor name"), "{m}"),
        other => panic!("expected BadTensor, got {other:?}"),
    }
}

#[test]
fn aligned_huge_offset_is_outside_the_file() {
    let bytes = one_tensor_file(0, &[4], u64::MAX - u64::MAX % 32, 16);
    match parse(&bytes) {
        Err(GgufError::BadTensor(m)) => assert!(m.contains("outside the file"), "{m}"),
        other => panic!("expected BadTensor, got {other:?}"),
    }
}

#[test]
fn builder_handles_zero_alignment() {
    let bytes = GgufBuilder::new()
        .kv("general.alignment", Value::U32(0))
        .tensor("w", &[8], GgmlType::F32)
        .build();
    assert!(matches!(parse(&bytes), Err(GgufError::BadAlignment(0))));
}

#[test]
#[should_panic(expected = "one element type")]
fn builder_rejects_mixed_type_arrays() {
    let _ = GgufBuilder::new()
        .kv(
            "mixed",
            Value::Array(vec![Value::U32(1), Value::String("a".into())]),
        )
        .build();
}
