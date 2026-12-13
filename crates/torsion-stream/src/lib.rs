//! Direct-I/O file reading that bypasses the OS page cache.

mod aligned;
mod direct;

pub use aligned::{AlignedBuf, DIRECT_ALIGN};
pub use direct::DirectFile;
