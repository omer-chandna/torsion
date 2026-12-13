//! GGUF model file parser.

mod error;
mod reader;
mod types;
mod value;

#[cfg(feature = "testutil")]
pub mod testutil;

pub use error::GgufError;
pub use reader::GgufFile;
pub use types::{GgmlType, TensorInfo};
pub use value::Value;
