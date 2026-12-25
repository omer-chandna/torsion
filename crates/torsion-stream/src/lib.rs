//! Direct-I/O file reading that bypasses the OS page cache: one read at a time ([`DirectFile`]) or
//! many at once ([`ReadQueue`]).

mod aligned;
mod direct;
mod queue;

pub use aligned::{AlignedBuf, DIRECT_ALIGN};
pub use direct::DirectFile;
pub use queue::{Completion, ReadQueue, Request};
