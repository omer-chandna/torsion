//! Test helper that builds in-memory GGUF v3 files.

use crate::types::{GgmlType, TensorInfo};
use crate::value::Value;

#[derive(Default)]
pub struct GgufBuilder {
    kvs: Vec<(String, Value)>,
    tensors: Vec<(String, Vec<u64>, GgmlType)>,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn type_id(v: &Value) -> u32 {
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn put_value(out: &mut Vec<u8>, v: &Value) {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Bool(x) => out.push(u8::from(*x)),
        Value::String(s) => put_str(out, s),
        Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Array(a) => {
            let elem = a.first().map_or(4, type_id);
            assert!(
                a.iter().all(|e| type_id(e) == elem),
                "GGUF arrays hold one element type"
            );
            out.extend_from_slice(&elem.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for e in a {
                put_value(out, e);
            }
        }
    }
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn kv(mut self, key: &str, value: Value) -> Self {
        self.kvs.push((key.to_string(), value));
        self
    }

    /// Add the `split.*` metadata a shard of a split model carries.
    pub fn split(self, no: u16, count: u16, total_tensors: i32) -> Self {
        self.kv("split.no", Value::U16(no))
            .kv("split.count", Value::U16(count))
            .kv("split.tensors.count", Value::I32(total_tensors))
    }

    pub fn tensor(mut self, name: &str, dims: &[u64], ty: GgmlType) -> Self {
        self.tensors.push((name.to_string(), dims.to_vec(), ty));
        self
    }

    /// Serialize as GGUF v3 with zero-filled tensor data, laid out
    /// contiguously with each tensor aligned to `general.alignment`.
    pub fn build(&self) -> Vec<u8> {
        let alignment = self
            .kvs
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(32);
        // The declared value is still written; only the layout needs a usable one.
        let alignment = if alignment.is_power_of_two() {
            alignment
        } else {
            32
        };
        let align_up = |v: u64| v.div_ceil(alignment) * alignment;

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            put_str(&mut out, k);
            out.extend_from_slice(&type_id(v).to_le_bytes());
            put_value(&mut out, v);
        }
        let mut cursor = 0u64;
        let mut end = 0u64;
        for (name, dims, ty) in &self.tensors {
            let info = TensorInfo {
                name: name.clone(),
                dims: dims.clone(),
                ggml_type: *ty,
                offset: cursor,
            };
            put_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.id().to_le_bytes());
            out.extend_from_slice(&cursor.to_le_bytes());
            end = cursor + info.n_bytes().expect("known tensor type");
            cursor = align_up(end);
        }
        let data_offset = align_up(out.len() as u64);
        out.resize((data_offset + end) as usize, 0);
        out
    }
}
