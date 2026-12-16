//! Heap buffer aligned for direct I/O.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::io;

/// Alignment (and size granule) required for direct I/O buffers, offsets and lengths.
pub const DIRECT_ALIGN: usize = 4096;

/// A zeroed buffer whose address and length are multiples of [`DIRECT_ALIGN`].
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the buffer is uniquely owned heap memory with no thread affinity.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocates `len` bytes rounded up to a multiple of 4096 (at least 4096).
    ///
    /// Panics if the allocation is impossible; use [`AlignedBuf::try_new`] to handle that.
    pub fn new(len: usize) -> Self {
        match Self::try_new(len) {
            Ok(b) => b,
            Err(e) => panic!("cannot allocate {len} bytes: {e}"),
        }
    }

    /// Like [`AlignedBuf::new`], but reports `ErrorKind::OutOfMemory` when the
    /// size overflows or the allocation fails.
    pub fn try_new(len: usize) -> io::Result<Self> {
        let oom = |msg: &'static str| io::Error::new(io::ErrorKind::OutOfMemory, msg);
        let len = len
            .max(1)
            .checked_next_multiple_of(DIRECT_ALIGN)
            .ok_or_else(|| oom("buffer length overflows usize"))?;
        let layout =
            Layout::from_size_align(len, DIRECT_ALIGN).map_err(|_| oom("invalid buffer layout"))?;
        // SAFETY: `layout` has a non-zero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(oom("allocation failed"));
        }
        Ok(AlignedBuf { ptr, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` initialised (zeroed) bytes for our lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout =
            Layout::from_size_align(self.len, DIRECT_ALIGN).expect("invalid buffer layout");
        // SAFETY: allocated in `new` with this exact layout.
        unsafe { dealloc(self.ptr, layout) };
    }
}
