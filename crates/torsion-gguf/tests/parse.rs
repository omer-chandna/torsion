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
