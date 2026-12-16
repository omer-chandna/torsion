use std::io;

/// Errors produced while parsing a GGUF file.
#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("bad magic {0:?}, not a GGUF file")]
    BadMagic([u8; 4]),
    #[error("unsupported GGUF version {0}")]
    UnsupportedVersion(u32),
    #[error("file truncated at byte {at}")]
    Truncated { at: u64 },
    #[error("{what} declares {len}, more than the file can hold")]
    TooLarge { what: &'static str, len: u64 },
    #[error("invalid UTF-8 string at byte {at}")]
    InvalidUtf8 { at: u64 },
    #[error("unknown metadata value type {0}")]
    UnknownValueType(u32),
    #[error("invalid alignment {0}, must be a non-zero power of two")]
    BadAlignment(u64),
    #[error("duplicate metadata key {0}")]
    DuplicateKey(String),
    #[error("bad tensor: {0}")]
    BadTensor(String),
    #[error("bad split model: {0}")]
    BadSplit(String),
}
