//! The portable backend: `depth` threads, each reading one request at a time with [`DirectFile`].

use super::{
    AbortOnPanic, Backend, Completion, PIECE, Request, Shared, Started, cancelled, past_the_end,
};
use crate::{AlignedBuf, DirectFile};
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Condvar};
use std::thread::JoinHandle;

struct Pool {
    /// Signalled when requests wait or the queue closes; goes with the lock of the shared state.
    work: Arc<Condvar>,
    threads: Vec<JoinHandle<()>>,
}

impl Backend for Pool {
    fn wake(&self, all: bool) -> io::Result<()> {
        if all {
            self.work.notify_all();
        } else {
            self.work.notify_one();
        }
        Ok(())
    }

    fn join(&mut self) {
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

pub(super) fn start(paths: &[PathBuf], depth: usize, shared: &Arc<Shared>) -> io::Result<Started> {
    let files = paths
        .iter()
        .map(|p| {
            DirectFile::open(p)
                .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", p.display())))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let lens = files.iter().map(DirectFile::len).collect();
    let files = Arc::new(files);
    let mut pool = Pool {
        work: Arc::default(),
        threads: Vec::with_capacity(depth),
    };
    for _ in 0..depth {
        let worker = Worker {
            files: files.clone(),
            shared: shared.clone(),
            work: pool.work.clone(),
            scratch: None,
        };
        let thread = std::thread::Builder::new()
            .name("torsion-read".into())
            .spawn(move || worker.run());
        match thread {
            Ok(t) => pool.threads.push(t),
            Err(e) => {
                shared.lock().closing = true;
                pool.work.notify_all();
                pool.join();
                return Err(e);
            }
        }
    }
    Ok((Box::new(pool), lens))
}

struct Worker {
    files: Arc<Vec<DirectFile>>,
    shared: Arc<Shared>,
    work: Arc<Condvar>,
    scratch: Option<AlignedBuf>,
}

impl Worker {
    fn run(mut self) {
        let _guard = AbortOnPanic;
        while let Some(r) = self.next() {
            let result = self.read(&r);
            self.shared.finish([Completion { tag: r.tag, result }]);
        }
    }

    /// Waits for a request; `None` when the queue closes.
    fn next(&self) -> Option<Request> {
        let mut st = self.shared.lock();
        loop {
            if st.closing {
                return None;
            }
            if let Some(r) = st.take() {
                return Some(r);
            }
            st = self.work.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn read(&mut self, r: &Request) -> io::Result<()> {
        let file = &self.files[r.file];
        let scratch = match &mut self.scratch {
            Some(s) => s,
            None => self.scratch.insert(AlignedBuf::try_new(4096)?),
        };
        let mut done = 0;
        while done < r.len {
            {
                let st = self.shared.lock();
                if st.cancelling > 0 {
                    return Err(cancelled());
                }
                #[cfg(test)]
                if st.refuse_direct > 0 {
                    let mut st = st;
                    st.refuse_direct -= 1;
                    file.fail_next_direct_reads(1);
                }
            }
            let want = (r.len - done).min(PIECE);
            let got = file.read_range(r.offset + done as u64, want, scratch)?;
            if got.len() != want {
                return Err(past_the_end());
            }
            // SAFETY: `dst` is valid for `len` bytes until the request has ended (`submit`'s
            // contract), and `done + want <= len`.
            unsafe { std::ptr::copy_nonoverlapping(got.as_ptr(), r.dst.add(done), want) };
            done += want;
        }
        Ok(())
    }
}
