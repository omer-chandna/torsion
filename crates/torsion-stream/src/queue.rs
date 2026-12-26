//! Asynchronous reads: requests go in with [`ReadQueue::submit`], completions come out of
//! [`ReadQueue::poll`].
//!
//! This file holds what callers see and the state behind one lock. The reading itself is a
//! [`Backend`]: on Windows one thread that keeps up to `depth` overlapped reads in flight
//! (`overlapped.rs`), elsewhere `depth` threads that read synchronously (`pool.rs`).

#[cfg(windows)]
mod overlapped;
#[cfg(any(not(windows), test))]
mod pool;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// Largest piece of a request read at once. It bounds the bounce buffers: one per read in flight.
const PIECE: usize = 1 << 20;

/// A read of exactly `len` bytes at `offset` of a queue's file number `file` into `dst`. Nothing has
/// to be aligned.
#[derive(Debug, Clone, Copy)]
pub struct Request {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
    pub dst: *mut u8,
    /// Handed back with the completion. The queue does not look at it.
    pub tag: u64,
}

// SAFETY: a request is plain data; who may use `dst`, and until when, is `submit`'s contract.
unsafe impl Send for Request {}

/// How a request ended.
#[derive(Debug)]
pub struct Completion {
    pub tag: u64,
    /// `Ok`: all `len` bytes are in `dst`. Otherwise the contents of `dst` are unspecified; the kind
    /// is [`io::ErrorKind::UnexpectedEof`] for a range that reaches past the end of the file and
    /// [`io::ErrorKind::Interrupted`] for a request that was cancelled.
    pub result: io::Result<()>,
}

/// Reads of a fixed set of files, up to `depth` at once, past the OS page cache where the file
/// system allows it. Any thread may call any method at any time.
///
/// Every request `submit` accepts yields exactly one [`Completion`], in no particular order.
/// Requests make progress whether or not anyone polls.
pub struct ReadQueue {
    shared: Arc<Shared>,
    /// Length of every file when it was opened.
    lens: Vec<u64>,
    backend: Box<dyn Backend>,
}

/// What reads the files of a queue.
trait Backend: Send + Sync {
    /// Called with the state locked, after a change to it: a request more is waiting, or (`all`) any
    /// number of them may be started, or the queue is cancelling or closing.
    fn wake(&self, all: bool) -> io::Result<()>;
    /// Returns once the threads have ended. The queue is closing and has no requests.
    fn join(&mut self);
}

/// A backend that has opened its files, and their lengths.
type Started = (Box<dyn Backend>, Vec<u64>);

/// The state callers and backend share.
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    /// Signalled whenever requests have ended.
    ended: Condvar,
}

#[derive(Default)]
struct State {
    /// Accepted and not started.
    waiting: VecDeque<Request>,
    /// Requests the backend has taken and not reported. It may write to their `dst`.
    running: usize,
    /// Ended and not polled.
    done: VecDeque<Completion>,
    /// Calls of `cancel` under way. The backend takes no request meanwhile and gives up those it has.
    cancelling: usize,
    /// The queue is being dropped: the backend's threads end.
    closing: bool,
    /// The next so many direct reads are refused, as some file systems do.
    #[cfg(test)]
    refuse_direct: usize,
    /// The backend gets so many requests more, the others wait. `None`: no limit.
    #[cfg(test)]
    start_at_most: Option<usize>,
}

impl State {
    /// The next request to read, if one may be started now.
    fn take(&mut self) -> Option<Request> {
        if self.cancelling > 0 {
            return None;
        }
        #[cfg(test)]
        if self.start_at_most == Some(0) {
            return None;
        }
        let r = self.waiting.pop_front()?;
        #[cfg(test)]
        if let Some(n) = &mut self.start_at_most {
            *n -= 1;
        }
        self.running += 1;
        Some(r)
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // No code panics while it holds the lock halfway through a change.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, st: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.ended.wait(st).unwrap_or_else(|e| e.into_inner())
    }

    /// Reports requests the backend had taken. It no longer touches their buffers.
    fn finish(&self, ended: impl IntoIterator<Item = Completion>) {
        let mut st = self.lock();
        let before = st.done.len();
        st.done.extend(ended);
        st.running -= st.done.len() - before;
        drop(st);
        self.ended.notify_all();
    }
}

fn past_the_end() -> io::Error {
    io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "the range reaches past the end of the file",
    )
}

fn cancelled() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, "the read was cancelled")
}

/// Ends the process if its thread panics. A backend thread that is gone would leave callers waiting
/// for ever, or (Windows) the kernel writing to buffers that unwinding has freed.
struct AbortOnPanic;

impl Drop for AbortOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            std::process::abort();
        }
    }
}

impl ReadQueue {
    /// Opens `files` and starts the threads that read them. `depth` (at least 1) is the number of
    /// reads in flight at most; each may take a buffer of about 1 MiB.
    pub fn new(files: &[PathBuf], depth: usize) -> io::Result<Self> {
        #[cfg(windows)]
        return Self::start(files, depth, overlapped::start);
        #[cfg(not(windows))]
        return Self::with_pool(files, depth);
    }

    #[cfg(any(not(windows), test))]
    fn with_pool(files: &[PathBuf], depth: usize) -> io::Result<Self> {
        Self::start(files, depth, pool::start)
    }

    fn start(
        files: &[PathBuf],
        depth: usize,
        start: fn(&[PathBuf], usize, &Arc<Shared>) -> io::Result<Started>,
    ) -> io::Result<Self> {
        if depth == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a read queue needs a depth of at least 1",
            ));
        }
        let shared = Arc::new(Shared::default());
        let (backend, lens) = start(files, depth, &shared)?;
        Ok(Self {
            shared,
            lens,
            backend,
        })
    }

    /// Accepts a request; it is read as soon as fewer than `depth` others are. Does no I/O itself.
    /// An error means that the request was not accepted (no such file, or the system is out of
    /// resources) and no completion will come. A range past the end of the file is accepted and
    /// completes with an error.
    ///
    /// # Safety
    ///
    /// `r.dst` must be valid for writes of `r.len` bytes, and nothing else may access those bytes,
    /// until [`poll`](Self::poll) has returned the request's completion, or a
    /// [`cancel`](Self::cancel) called after this has returned, or the queue has been dropped. A
    /// queue that is leaked keeps its claim for ever.
    pub unsafe fn submit(&self, r: Request) -> io::Result<()> {
        let Some(&file_len) = self.lens.get(r.file) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("file {} of {}", r.file, self.lens.len()),
            ));
        };
        let inside = r
            .offset
            .checked_add(r.len as u64)
            .is_some_and(|end| end <= file_len);
        let mut st = self.shared.lock();
        if r.len > 0 && inside {
            st.waiting.push_back(r);
            if let Err(e) = self.backend.wake(false) {
                st.waiting.pop_back();
                return Err(e);
            }
            return Ok(());
        }
        st.done.push_back(Completion {
            tag: r.tag,
            result: if r.len == 0 {
                Ok(())
            } else {
                Err(past_the_end())
            },
        });
        drop(st);
        self.shared.ended.notify_all();
        Ok(())
    }

    /// Appends up to `max` completions to `out` and returns how many. If there are none yet, waits up
    /// to `wait` for the first, but not if no request is outstanding.
    pub fn poll(&self, out: &mut Vec<Completion>, max: usize, wait: Duration) -> usize {
        let mut st = self.shared.lock();
        if max > 0 && !wait.is_zero() {
            st = self
                .shared
                .ended
                .wait_timeout_while(st, wait, |st| {
                    st.done.is_empty() && (st.running > 0 || !st.waiting.is_empty())
                })
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        let n = st.done.len().min(max);
        out.extend(st.done.drain(..n));
        n
    }

    /// Ends every request submitted before the call. When it returns, their completions are ready to
    /// be polled (those that were not read in time have failed with
    /// [`io::ErrorKind::Interrupted`]) and nothing writes to their buffers any more. It waits for
    /// reads the system has already started, a piece of a request each.
    pub fn cancel(&self) {
        let mut st = self.shared.lock();
        st.cancelling += 1;
        let never_started = std::mem::take(&mut st.waiting);
        st.done
            .extend(never_started.into_iter().map(|r| Completion {
                tag: r.tag,
                result: Err(cancelled()),
            }));
        if st.running > 0 {
            // Without it the reads under way end by themselves.
            let _ = self.backend.wake(true);
        }
        while st.running > 0 {
            st = self.shared.wait(st);
        }
        st.cancelling -= 1;
        if st.cancelling == 0 && !st.waiting.is_empty() {
            // Submitted by other threads meanwhile, and left alone.
            self.wake_surely();
        }
        drop(st);
        self.shared.ended.notify_all();
    }

    /// Wakes the backend's threads where a wake-up that fails would never be made up for.
    fn wake_surely(&self) {
        while self.backend.wake(true).is_err() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Cancels what is outstanding and waits as [`ReadQueue::cancel`] does. The completions are lost.
impl Drop for ReadQueue {
    fn drop(&mut self) {
        self.cancel();
        {
            let mut st = self.shared.lock();
            st.closing = true;
            self.wake_surely();
            drop(st);
        }
        self.backend.join();
    }
}
