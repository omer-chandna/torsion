//! The Windows backend: one thread that starts overlapped reads and takes their ends from a completion
//! port. It alone touches the [`OVERLAPPED`]s and bounce buffers, so a request needs no lock while it
//! runs. It also does the starting, because Windows may finish a read inside `ReadFile` (compressed
//! files, some buffered reads), and `submit` must not wait for that.

use super::{
    AbortOnPanic, Backend, Completion, PIECE, Request, Shared, Started, cancelled, past_the_end,
};
use crate::{AlignedBuf, DIRECT_ALIGN};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use windows_sys::Win32::Foundation::{
    ERROR_HANDLE_EOF, ERROR_INVALID_PARAMETER, ERROR_IO_PENDING, ERROR_OPERATION_ABORTED, HANDLE,
    INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, ReadFile,
};
use windows_sys::Win32::System::IO::{
    CancelIoEx, CreateIoCompletionPort, GetOverlappedResult, GetQueuedCompletionStatusEx,
    OVERLAPPED, OVERLAPPED_0_0, OVERLAPPED_ENTRY, PostQueuedCompletionStatus,
};

/// Ends taken from the port at once.
const BATCH: usize = 32;

/// A wait without a limit.
const INFINITE: u32 = u32::MAX;

struct Port {
    handle: OwnedHandle,
    /// A wake-up is in the port. Changed only with the shared state locked.
    signalled: AtomicBool,
}

impl Port {
    fn new() -> io::Result<Self> {
        // SAFETY: creates a new port, tied to no file yet.
        let h = unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, ptr::null_mut(), 0, 1) };
        if h.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            // SAFETY: a handle just created, owned by nobody else.
            handle: unsafe { OwnedHandle::from_raw_handle(h) },
            signalled: AtomicBool::new(false),
        })
    }

    /// Sends the ends of reads through `file` to the port.
    fn attach(&self, file: &File) -> io::Result<()> {
        // SAFETY: both handles are open.
        let h = unsafe {
            CreateIoCompletionPort(file.as_raw_handle(), self.handle.as_raw_handle(), 0, 0)
        };
        if h.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

struct Reader {
    port: Arc<Port>,
    thread: Option<JoinHandle<()>>,
}

impl Backend for Reader {
    fn wake(&self, _all: bool) -> io::Result<()> {
        if self.port.signalled.load(Ordering::Relaxed) {
            return Ok(());
        }
        // SAFETY: the port is open. A packet without an OVERLAPPED is the wake-up.
        let ok = unsafe {
            PostQueuedCompletionStatus(self.port.handle.as_raw_handle(), 0, 0, ptr::null())
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        self.port.signalled.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn join(&mut self) {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub(super) fn start(paths: &[PathBuf], depth: usize, shared: &Arc<Shared>) -> io::Result<Started> {
    let port = Arc::new(Port::new()?);
    let mut files = Vec::with_capacity(paths.len());
    let mut lens = Vec::with_capacity(paths.len());
    for path in paths {
        let (file, len) = Source::open(path, &port)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        files.push(file);
        lens.push(len);
    }
    let (their_port, their_shared) = (port.clone(), shared.clone());
    let thread = std::thread::Builder::new()
        .name("torsion-read".into())
        .spawn(move || {
            let _guard = AbortOnPanic;
            Loop {
                port: their_port,
                shared: their_shared,
                files,
                slots: Vec::with_capacity(depth),
                free: Vec::with_capacity(depth),
                depth,
                ended: Vec::new(),
            }
            .run();
        })?;
    let reader = Reader {
        port,
        thread: Some(thread),
    };
    Ok((Box::new(reader), lens))
}

/// A file, opened for direct reads if the file system allows them.
struct Source {
    path: PathBuf,
    file: File,
    direct: bool,
    /// Opened when a direct read is refused. Reads under way keep the handle they started with.
    buffered: Option<File>,
}

impl Source {
    fn open(path: &Path, port: &Port) -> io::Result<(Self, u64)> {
        let (file, direct) = match open_overlapped(path, FILE_FLAG_NO_BUFFERING) {
            Ok(f) => (f, true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(e),
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => return Err(e),
            Err(_) => (open_overlapped(path, 0)?, false),
        };
        port.attach(&file)?;
        let len = file.metadata()?.len();
        let source = Self {
            path: path.to_path_buf(),
            file,
            direct,
            buffered: None,
        };
        Ok((source, len))
    }

    /// The handle for a new read, and whether it is a direct one.
    fn handle(&self) -> (HANDLE, bool) {
        match &self.buffered {
            Some(f) => (f.as_raw_handle(), false),
            None => (self.file.as_raw_handle(), self.direct),
        }
    }

    fn fall_back_to_buffered(&mut self, port: &Port) -> io::Result<()> {
        if self.buffered.is_none() {
            let reopen = || {
                let f = open_overlapped(&self.path, 0)?;
                port.attach(&f)?;
                Ok(f)
            };
            self.buffered = Some(reopen().map_err(|e: io::Error| {
                io::Error::new(
                    e.kind(),
                    format!("reopening {} without direct I/O: {e}", self.path.display()),
                )
            })?);
        }
        Ok(())
    }
}

fn open_overlapped(path: &Path, flags: u32) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OVERLAPPED | flags)
        .open(path)
}

/// What the kernel gets a pointer to for each read. The slot's number follows the OVERLAPPED, so that
/// the pointer a completion carries leads back to the slot.
#[repr(C)]
struct Op {
    overlapped: OVERLAPPED,
    slot: usize,
}

/// One read in flight: a piece of a request, from the sector its first byte is in to the end of the
/// sector its last byte is in.
struct Slot {
    /// Owned, from `Box::into_raw`. While `busy`, the kernel may write to it and to `buf`.
    op: *mut Op,
    buf: Option<AlignedBuf>,
    /// The handle of the read under way, and whether it is a direct one.
    handle: HANDLE,
    direct: bool,
    busy: bool,
    cancelled: bool,
    request: Request,
    /// Bytes of the request that are in `dst`.
    done: usize,
    /// Bytes of the piece that are in `buf`. More than 0 only after a short read.
    got: usize,
}

impl Drop for Slot {
    fn drop(&mut self) {
        if self.busy {
            // Only a panic gets here, and it is about to end the process.
            std::process::abort();
        }
        // SAFETY: from `Box::into_raw` in `begin`, and the kernel is done with it.
        drop(unsafe { Box::from_raw(self.op) });
    }
}

/// The piece of a request that starts `done` bytes into it.
struct Piece {
    /// Where the read starts: a sector's first byte.
    start: u64,
    /// Bytes before the wanted ones.
    head: usize,
    /// Bytes wanted.
    want: usize,
    /// Bytes to read: whole sectors.
    need: usize,
}

fn piece(r: &Request, done: usize) -> Piece {
    let at = r.offset + done as u64;
    let head = (at % DIRECT_ALIGN as u64) as usize;
    let want = (r.len - done).min(PIECE);
    Piece {
        start: at - head as u64,
        head,
        want,
        need: (head + want).next_multiple_of(DIRECT_ALIGN),
    }
}

/// The thread's state.
struct Loop {
    port: Arc<Port>,
    shared: Arc<Shared>,
    files: Vec<Source>,
    /// Up to `depth`, made as they are needed. Those not in `free` have a read under way whenever the
    /// thread waits.
    slots: Vec<Slot>,
    /// The last one used is taken first: it has its buffer already.
    free: Vec<usize>,
    depth: usize,
    /// Requests that have ended and are not reported yet.
    ended: Vec<Completion>,
}

impl Loop {
    fn run(mut self) {
        let mut taken = Vec::with_capacity(self.depth);
        let mut entries = [OVERLAPPED_ENTRY::default(); BATCH];
        loop {
            if !self.ended.is_empty() {
                self.shared.finish(self.ended.drain(..));
            }
            let (cancelling, closing) = {
                let mut st = self.shared.lock();
                // Whoever changes the state after this look at it wakes us again.
                self.port.signalled.store(false, Ordering::Relaxed);
                let room = self.depth - (self.slots.len() - self.free.len());
                taken.extend(std::iter::from_fn(|| st.take()).take(room));
                (st.cancelling > 0, st.closing)
            };
            if cancelling {
                self.cancel_all();
            }
            for r in taken.drain(..) {
                self.begin(r);
            }
            if !self.ended.is_empty() {
                continue; // never sleep on something to report
            }
            if closing {
                return;
            }
            let n = self.wait(&mut entries);
            for e in &entries[..n] {
                if e.lpOverlapped.is_null() {
                    continue; // a wake-up
                }
                // SAFETY: the pointer `start_read` gave the kernel, which is done with it. It points
                // at a whole `Op`, and ops live as long as their slots: until this thread ends.
                let i = unsafe { (*e.lpOverlapped.cast::<Op>()).slot };
                let outcome = self.outcome(i);
                self.advance(i, outcome);
            }
        }
    }

    /// Blocks until something is in the port, and takes it.
    fn wait(&self, entries: &mut [OVERLAPPED_ENTRY; BATCH]) -> usize {
        let mut n = 0;
        // SAFETY: the port is open and `entries` has room for `BATCH`.
        let ok = unsafe {
            GetQueuedCompletionStatusEx(
                self.port.handle.as_raw_handle(),
                entries.as_mut_ptr(),
                BATCH as u32,
                &mut n,
                INFINITE,
                0,
            )
        };
        // There is no way on without the port: see `AbortOnPanic`.
        assert!(ok != 0, "completion port: {}", io::Error::last_os_error());
        n as usize
    }

    /// Gives a request a slot and starts reading.
    fn begin(&mut self, r: Request) {
        let i = self.free.pop().unwrap_or_else(|| {
            let slot = self.slots.len();
            self.slots.push(Slot {
                op: Box::into_raw(Box::new(Op {
                    overlapped: OVERLAPPED::default(),
                    slot,
                })),
                buf: None,
                handle: ptr::null_mut(),
                direct: false,
                busy: false,
                cancelled: false,
                request: r,
                done: 0,
                got: 0,
            });
            slot
        });
        let s = &mut self.slots[i];
        s.request = r;
        s.cancelled = false;
        s.done = 0;
        s.got = 0;
        if let Err(e) = self.start_read(i) {
            self.advance(i, Err(e));
        }
    }

    /// Asks for what is missing of the slot's piece. `Ok`: the port will get the read's end, even if
    /// it has ended already.
    fn start_read(&mut self, i: usize) -> io::Result<()> {
        let s = &mut self.slots[i];
        let p = piece(&s.request, s.done);
        // Never in the middle of a piece: its first read made the buffer large enough.
        if s.buf.as_ref().is_none_or(|b| b.len() < p.need) {
            s.buf = Some(AlignedBuf::try_new(p.need)?);
        }
        let buf = s.buf.as_mut().expect("allocated above").as_mut_slice();
        let rest = &mut buf[s.got..p.need];
        let at = p.start + s.got as u64;
        (s.handle, s.direct) = self.files[s.request.file].handle();
        #[cfg(test)]
        {
            let mut st = self.shared.lock();
            if s.direct && st.refuse_direct > 0 {
                st.refuse_direct -= 1;
                return Err(io::Error::from_raw_os_error(ERROR_INVALID_PARAMETER as i32));
            }
        }
        let mut overlapped = OVERLAPPED::default();
        overlapped.Anonymous.Anonymous = OVERLAPPED_0_0 {
            Offset: at as u32,
            OffsetHigh: (at >> 32) as u32,
        };
        // SAFETY: the slot has no read under way, so the op and the buffer are ours to change. Both
        // stay where they are until the read has ended: `op` is freed with the slot and `buf` is
        // replaced here only, neither while the slot is busy. The handle was opened for overlapped
        // reads and is never closed before.
        let ok = unsafe {
            (*s.op).overlapped = overlapped;
            ReadFile(
                s.handle,
                rest.as_mut_ptr(),
                rest.len() as u32,
                ptr::null_mut(),
                s.op.cast(),
            )
        };
        if ok == 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() != Some(ERROR_IO_PENDING as i32) {
                return Err(e); // it never started, and the port will not hear of it
            }
        }
        s.busy = true;
        Ok(())
    }

    /// The bytes read, or the error, of a read whose end the port has reported.
    fn outcome(&mut self, i: usize) -> io::Result<usize> {
        let s = &mut self.slots[i];
        debug_assert!(s.busy);
        s.busy = false;
        let mut n = 0;
        // SAFETY: the read has ended, so this only looks at the OVERLAPPED.
        let ok = unsafe { GetOverlappedResult(s.handle, s.op.cast(), &mut n, 0) };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(n as usize)
    }

    /// Goes on with a slot whose read has ended: starts the next one or ends the request.
    fn advance(&mut self, i: usize, mut outcome: io::Result<usize>) {
        loop {
            if let Some(result) = self.request_result(i, outcome) {
                let tag = self.slots[i].request.tag;
                self.ended.push(Completion { tag, result });
                self.free.push(i);
                return;
            }
            match self.start_read(i) {
                Ok(()) => return,
                Err(e) => outcome = Err(e),
            }
        }
    }

    /// Takes in how a read ended. `None`: the request needs another one.
    fn request_result(&mut self, i: usize, outcome: io::Result<usize>) -> Option<io::Result<()>> {
        let s = &mut self.slots[i];
        let p = piece(&s.request, s.done);
        match outcome {
            Ok(n) => {
                s.got += n;
                if s.got >= p.head + p.want {
                    let buf = s.buf.as_ref().expect("just read into").as_slice();
                    let wanted = &buf[p.head..p.head + p.want];
                    // SAFETY: `dst` is valid for `len` bytes until the request has ended (`submit`'s
                    // contract), and `done + want <= len`.
                    unsafe {
                        let dst = s.request.dst.add(s.done);
                        ptr::copy_nonoverlapping(wanted.as_ptr(), dst, p.want);
                    }
                    s.done += p.want;
                    s.got = 0;
                    if s.done == s.request.len {
                        return Some(Ok(()));
                    }
                } else if n == 0 || (s.direct && !n.is_multiple_of(DIRECT_ALIGN)) {
                    // A direct read ends within a sector only at the end of the file. A buffered one
                    // may be short anywhere.
                    return Some(Err(past_the_end()));
                }
            }
            Err(e) => match e.raw_os_error().map(|c| c as u32) {
                Some(ERROR_HANDLE_EOF) => return Some(Err(past_the_end())),
                Some(ERROR_INVALID_PARAMETER) if s.direct => {
                    let file = &mut self.files[s.request.file];
                    if let Err(e) = file.fall_back_to_buffered(&self.port) {
                        return Some(Err(e));
                    }
                }
                Some(ERROR_OPERATION_ABORTED) if s.cancelled => {}
                _ => return Some(Err(e)),
            },
        }
        s.cancelled.then(|| Err(cancelled()))
    }

    /// Ends the reads under way as soon as the system lets go of them. The port reports each: as
    /// aborted, or as it ended if it was quicker.
    fn cancel_all(&mut self) {
        for s in self.slots.iter_mut().filter(|s| s.busy) {
            s.cancelled = true;
            // SAFETY: the op is that of a read the port has not reported yet. Failure means that the
            // read has already ended.
            unsafe { CancelIoEx(s.handle, s.op.cast()) };
        }
    }
}
