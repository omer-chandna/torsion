//! Read-only file access that bypasses the OS page cache where supported.

use crate::aligned::{AlignedBuf, DIRECT_ALIGN};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

const ALIGN64: u64 = DIRECT_ALIGN as u64;

/// A read-only file opened for direct I/O (falls back to buffered I/O when the
/// OS or file system rejects it; see [`DirectFile::is_direct`]).
///
/// Reads are positional, so a `DirectFile` can be shared between threads, but
/// on Windows concurrent reads through one handle are serialized by the OS
/// (the handle is not opened for overlapped I/O). For parallel throughput open
/// one `DirectFile` per thread.
pub struct DirectFile {
    file: File,
    len: u64,
    direct: bool,
}

#[cfg(windows)]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(path)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}

#[cfg(target_os = "macos")]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    let file = OpenOptions::new().read(true).open(path)?;
    // SAFETY: valid open descriptor; F_NOCACHE takes an int argument.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(file)
}

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "macos"
)))]
fn open_direct(_path: &Path) -> io::Result<File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "direct I/O is not supported on this platform",
    ))
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

impl DirectFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let (file, direct) = match open_direct(path) {
            Ok(f) => (f, true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(e),
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => return Err(e),
            // The OS or file system rejected direct I/O (EINVAL on tmpfs, ...).
            Err(_) => (OpenOptions::new().read(true).open(path)?, false),
        };
        let len = file.metadata()?.len();
        Ok(DirectFile { file, len, direct })
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the page cache is really bypassed (false after a buffered fallback).
    pub fn is_direct(&self) -> bool {
        self.direct
    }

    /// Fills `buf` from `offset` (a multiple of 4096). Returns the bytes read;
    /// fewer than `buf.len()` only at end of file.
    pub fn read_aligned(&self, offset: u64, buf: &mut AlignedBuf) -> io::Result<usize> {
        self.read_into(offset, buf.as_mut_slice())
    }

    fn read_into(&self, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        if !offset.is_multiple_of(ALIGN64) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "direct read offset must be a multiple of 4096",
            ));
        }
        let mut done = 0;
        while done < dst.len() {
            match read_at(&self.file, &mut dst[done..], offset + done as u64) {
                Ok(0) => break,
                Ok(n) => {
                    done += n;
                    // A read that is not a whole number of sectors ended at EOF;
                    // retrying would use an unaligned offset.
                    if n % DIRECT_ALIGN != 0 {
                        break;
                    }
                }
                #[cfg(windows)]
                Err(e) if e.raw_os_error() == Some(38) => break, // ERROR_HANDLE_EOF
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(done)
    }

    /// Reads exactly `len` bytes at any `offset` (fewer at end of file) by
    /// reading the enclosing aligned range into `scratch`, growing it if needed.
    pub fn read_range<'a>(
        &self,
        offset: u64,
        len: usize,
        scratch: &'a mut AlignedBuf,
    ) -> io::Result<&'a [u8]> {
        let start = offset - offset % ALIGN64;
        let head = (offset - start) as usize;
        let need = head
            .checked_add(len)
            .and_then(|n| n.checked_next_multiple_of(DIRECT_ALIGN))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "read range too large"))?;
        if scratch.len() < need {
            *scratch = AlignedBuf::new(need);
        }
        let got = self.read_into(start, &mut scratch.as_mut_slice()[..need])?;
        let end = got.min(head + len);
        Ok(&scratch.as_slice()[head.min(end)..end])
    }
}
