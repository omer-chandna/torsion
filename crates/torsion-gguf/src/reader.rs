use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::GgufError;
use crate::types::{GgmlType, TensorInfo};
use crate::value::Value;

const MAGIC: [u8; 4] = *b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_ARRAY_DEPTH: u32 = 8;
const MAX_PREALLOC: usize = 1 << 16;

/// Hard caps on header contents; exceeding any yields `GgufError::TooLarge`.
pub const MAX_STRING_LEN: u64 = 16 << 20;
pub const MAX_TENSOR_DIMS: u64 = 4;
pub const MAX_KV_COUNT: u64 = 65_536;
pub const MAX_TENSOR_COUNT: u64 = 1_048_576;
pub const MAX_ARRAY_ELEMENTS_TOTAL: u64 = 8_388_608;

/// A parsed GGUF header (metadata and tensor infos, no tensor data).
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub data_offset: u64,
}

struct Cursor<R: Read> {
    r: BufReader<R>,
    pos: u64,
    len: u64,
    array_elems: u64,
}

impl<R: Read> Cursor<R> {
    fn remaining(&self) -> u64 {
        self.len.saturating_sub(self.pos)
    }

    fn fill(&mut self, buf: &mut [u8]) -> Result<(), GgufError> {
        match self.r.read_exact(buf) {
            Ok(()) => {
                self.pos += buf.len() as u64;
                Ok(())
            }
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                Err(GgufError::Truncated { at: self.pos })
            }
            Err(e) => Err(e.into()),
        }
    }

    fn arr<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut b = [0u8; N];
        self.fill(&mut b)?;
        Ok(b)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.arr::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.arr()?))
    }

    fn string(&mut self, what: &'static str) -> Result<String, GgufError> {
        let len = self.u64()?;
        if len > self.remaining() || len > MAX_STRING_LEN {
            return Err(GgufError::TooLarge { what, len });
        }
        let at = self.pos;
        let mut buf = Vec::new();
        let n = (&mut self.r).take(len).read_to_end(&mut buf)?;
        self.pos += n as u64;
        if (n as u64) < len {
            return Err(GgufError::Truncated { at: self.pos });
        }
        String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8 { at })
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value, GgufError> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(self.arr()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::String(self.string("string length")?),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::TooLarge {
                        what: "array nesting",
                        len: u64::from(depth),
                    });
                }
                let elem = self.u32()?;
                if elem > 12 {
                    return Err(GgufError::UnknownValueType(elem));
                }
                let count = self.u64()?;
                // Every element occupies at least one byte.
                if count > self.remaining() || count > MAX_ARRAY_ELEMENTS_TOTAL - self.array_elems {
                    return Err(GgufError::TooLarge {
                        what: "array length",
                        len: count,
                    });
                }
                self.array_elems += count;
                let mut v = Vec::with_capacity((count as usize).min(MAX_PREALLOC));
                for _ in 0..count {
                    v.push(self.value(elem, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.arr()?)),
            other => return Err(GgufError::UnknownValueType(other)),
        })
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a).saturating_mul(a)
}

impl GgufFile {
    /// Parse the header from `r`; `file_len` is the total file size, used to
    /// bound every declared length before allocating. Callers parsing a
    /// partial download pass the real total length with a reader over only
    /// the bytes received so far; parsing succeeds if the header is complete.
    pub fn read<R: Read + Seek>(r: &mut R, file_len: u64) -> Result<Self, GgufError> {
        r.seek(SeekFrom::Start(0))?;
        let mut c = Cursor {
            r: BufReader::with_capacity(1 << 20, r),
            pos: 0,
            len: file_len,
            array_elems: 0,
        };

        let magic = c.arr::<4>()?;
        if magic != MAGIC {
            return Err(GgufError::BadMagic(magic));
        }
        let version = c.u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = c.u64()?;
        let kv_count = c.u64()?;
        // A KV entry takes at least 13 bytes, a tensor info at least 24.
        if kv_count > c.remaining() || kv_count > MAX_KV_COUNT {
            return Err(GgufError::TooLarge {
                what: "metadata count",
                len: kv_count,
            });
        }
        if tensor_count > c.remaining() || tensor_count > MAX_TENSOR_COUNT {
            return Err(GgufError::TooLarge {
                what: "tensor count",
                len: tensor_count,
            });
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = c.string("key length")?;
            let ty = c.u32()?;
            let val = c.value(ty, 0)?;
            if metadata.contains_key(&key) {
                return Err(GgufError::DuplicateKey(key));
            }
            metadata.insert(key, val);
        }

        let mut tensors: Vec<TensorInfo> =
            Vec::with_capacity((tensor_count as usize).min(MAX_PREALLOC));
        let mut seen = HashSet::new();
        for _ in 0..tensor_count {
            let name = c.string("tensor name length")?;
            if !seen.insert(name.clone()) {
                return Err(GgufError::BadTensor(format!(
                    "{name}: duplicate tensor name"
                )));
            }
            let n_dims = u64::from(c.u32()?);
            if n_dims > MAX_TENSOR_DIMS || n_dims.saturating_mul(8) > c.remaining() {
                return Err(GgufError::TooLarge {
                    what: "tensor dimensions",
                    len: n_dims,
                });
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(c.u64()?);
            }
            let ggml_type = GgmlType::from_id(c.u32()?);
            let offset = c.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(v) => match v.as_u64() {
                Some(a) if a.is_power_of_two() => a,
                Some(a) => return Err(GgufError::BadAlignment(a)),
                None => return Err(GgufError::BadAlignment(0)),
            },
        };
        let data_offset = align_up(c.pos, alignment);
        if data_offset > file_len {
            return Err(GgufError::Truncated { at: file_len });
        }
        for t in &tensors {
            let bad = |why: &str| GgufError::BadTensor(format!("{}: {why}", t.name));
            if t.offset % alignment != 0 {
                return Err(bad(&format!(
                    "offset {} is not a multiple of the alignment {alignment}",
                    t.offset
                )));
            }
            let start = data_offset
                .checked_add(t.offset)
                .filter(|&s| s <= file_len)
                .ok_or_else(|| bad(&format!("offset {} is outside the file", t.offset)))?;
            if t.ggml_type.block_size().is_some() {
                let n = t
                    .n_bytes()
                    .ok_or_else(|| bad("element count is not a whole number of blocks"))?;
                if start.checked_add(n).is_none_or(|e| e > file_len) {
                    return Err(bad("data extends past the end of the file"));
                }
            }
        }

        Ok(GgufFile {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
        })
    }

    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let mut f = File::open(path)?;
        let len = f.metadata()?.len();
        Self::read(&mut f, len)
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture")?.as_str()
    }

    /// Reads `"{architecture}.{suffix}"` as an unsigned integer.
    pub fn arch_u64(&self, suffix: &str) -> Option<u64> {
        let key = format!("{}.{}", self.architecture()?, suffix);
        self.get(&key)?.as_u64()
    }
}
