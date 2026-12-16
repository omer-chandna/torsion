//! One model view over a GGUF file or all shards of a split GGUF model.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::GgufError;
use crate::reader::GgufFile;
use crate::types::TensorInfo;

/// A tensor located in one shard of a model.
#[derive(Debug, Clone, PartialEq)]
pub struct ShardTensor {
    pub info: TensorInfo,
    /// Index into [`GgufModel::shards`].
    pub shard: usize,
    /// Absolute byte offset of the tensor data within its shard file.
    pub file_offset: u64,
}

/// A model made of one or more GGUF shards.
#[derive(Debug)]
pub struct GgufModel {
    pub shards: Vec<PathBuf>,
    pub shard_sizes: Vec<u64>,
    /// Shard 0's parsed file; it carries the model metadata. Its `tensors`
    /// list is empty: the tensor infos of every shard, shard 0's included,
    /// live in [`GgufModel::tensors`].
    pub header: GgufFile,
    pub tensors: Vec<ShardTensor>,
    index: HashMap<String, usize>,
}

const SUFFIX_LEN: usize = "-00001-of-00001".len();

fn digits(s: &str) -> Option<u32> {
    if s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()) {
        s.parse().ok()
    } else {
        None
    }
}

fn bad(msg: String) -> GgufError {
    GgufError::BadSplit(msg)
}

fn int(file: &GgufFile, key: &str) -> Option<i64> {
    let v = file.get(key)?;
    v.as_i64()
        .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
}

impl GgufModel {
    /// If `path` is named `<prefix>-NNNNN-of-MMMMM.gguf`, the paths of all
    /// `MMMMM` shards in order; otherwise `None`.
    pub fn split_paths(path: &Path) -> Option<Vec<PathBuf>> {
        let name = path.file_name()?.to_str()?;
        let ext_at = name.len().checked_sub(".gguf".len())?;
        let ext = name.get(ext_at..)?;
        if !ext.eq_ignore_ascii_case(".gguf") {
            return None;
        }
        let stem = &name[..ext_at];
        let tail = stem.get(stem.len().checked_sub(SUFFIX_LEN)?..)?;
        let prefix = &stem[..stem.len() - SUFFIX_LEN];
        let rest = tail.strip_prefix('-')?;
        let (n, rest) = rest.split_at_checked(5)?;
        let m = rest.strip_prefix("-of-")?;
        let (n, m) = (digits(n)?, digits(m)?);
        if n == 0 || m == 0 || n > m {
            return None;
        }
        Some(
            (1..=m)
                .map(|i| path.with_file_name(format!("{prefix}-{i:05}-of-{m:05}{ext}")))
                .collect(),
        )
    }

    /// Open a model from any of its shards (or a plain single-file model).
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let split = Self::split_paths(path);
        let named_split = split.is_some();
        let shards = split.unwrap_or_else(|| vec![path.to_path_buf()]);
        let count = shards.len();

        let mut files = Vec::with_capacity(count);
        let mut shard_sizes = Vec::with_capacity(count);
        for (i, p) in shards.iter().enumerate() {
            let size = match std::fs::metadata(p) {
                Ok(m) => m.len(),
                Err(e) if named_split && e.kind() == std::io::ErrorKind::NotFound => {
                    let name = p.file_name().map_or_else(
                        || p.display().to_string(),
                        |n| n.to_string_lossy().into_owned(),
                    );
                    return Err(bad(format!("missing shard {} of {count}: {name}", i + 1)));
                }
                Err(e) => return Err(e.into()),
            };
            let file = GgufFile::open(p)?;
            // A lone `-00001-of-00001` shard without split keys is a plain file.
            let is_split = if count == 1 {
                named_split && file.get("split.count").is_some()
            } else {
                true
            };
            if !named_split
                && let Some(n) = int(&file, "split.count")
                && n > 1
            {
                let name = p.file_name().map_or_else(
                    || p.display().to_string(),
                    |n| n.to_string_lossy().into_owned(),
                );
                return Err(bad(format!(
                    "{name} declares split.count {n} but is not named <prefix>-NNNNN-of-MMMMM.gguf"
                )));
            }
            if is_split {
                let no = int(&file, "split.no");
                let cnt = int(&file, "split.count");
                if no != Some(i as i64) {
                    return Err(bad(format!(
                        "{} has split.no {no:?}, expected {i}",
                        p.display()
                    )));
                }
                if cnt != Some(count as i64) {
                    return Err(bad(format!(
                        "{} has split.count {cnt:?}, expected {count}",
                        p.display()
                    )));
                }
            }
            shard_sizes.push(size);
            files.push(file);
        }

        let mut tensors = Vec::new();
        let mut index = HashMap::new();
        for (shard, f) in files.iter_mut().enumerate() {
            for info in std::mem::take(&mut f.tensors) {
                let file_offset = f
                    .data_offset
                    .checked_add(info.offset)
                    .ok_or_else(|| bad(format!("tensor {} offset overflows", info.name)))?;
                if index.insert(info.name.clone(), tensors.len()).is_some() {
                    return Err(bad(format!(
                        "tensor {} appears in more than one shard",
                        info.name
                    )));
                }
                tensors.push(ShardTensor {
                    file_offset,
                    info,
                    shard,
                });
            }
        }
        if (count > 1 || named_split && files[0].get("split.count").is_some())
            && let Some(expected) = int(&files[0], "split.tensors.count")
            && expected != tensors.len() as i64
        {
            return Err(bad(format!(
                "shards hold {} tensors, split.tensors.count says {expected}",
                tensors.len()
            )));
        }

        let header = files.swap_remove(0);
        Ok(GgufModel {
            shards,
            shard_sizes,
            header,
            tensors,
            index,
        })
    }

    pub fn total_bytes(&self) -> u64 {
        self.shard_sizes.iter().sum()
    }

    pub fn tensor(&self, name: &str) -> Option<&ShardTensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn architecture(&self) -> Option<&str> {
        self.header.architecture()
    }
}
