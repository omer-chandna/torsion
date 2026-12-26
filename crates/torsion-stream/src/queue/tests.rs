use super::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Long enough for any read here; a test that needs it hangs, and fails.
const LONG: Duration = Duration::from_secs(20);

type Start = fn(&[PathBuf], usize) -> io::Result<ReadQueue>;

/// Every way this platform can read: its own, and the thread pool.
const STARTS: &[(&str, Start)] = &[("default", ReadQueue::new), ("pool", ReadQueue::with_pool)];

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 31 + i / 4096 * 7) % 251) as u8)
        .collect()
}

fn file(dir: &Path, name: &str, len: usize) -> (PathBuf, Vec<u8>) {
    let data = pattern(len);
    let path = dir.join(name);
    std::fs::write(&path, &data).unwrap();
    (path, data)
}

/// Pseudo-random numbers below `n` (splitmix64).
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// A destination with guard bytes on both sides, read through raw pointers only: the queue may be
/// writing to it.
struct Dst {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: owned heap memory.
unsafe impl Send for Dst {}

const GUARD: usize = 16;
const UNTOUCHED: u8 = 0xee;

impl Dst {
    fn new(len: usize) -> Self {
        let b = vec![UNTOUCHED; len + 2 * GUARD].into_boxed_slice();
        Self {
            ptr: Box::into_raw(b).cast(),
            len,
        }
    }

    fn request(&self, file: usize, offset: usize, tag: u64) -> Request {
        Request {
            file,
            offset: offset as u64,
            len: self.len,
            // SAFETY: inside the allocation.
            dst: unsafe { self.ptr.add(GUARD) },
            tag,
        }
    }

    /// The bytes with the guards, once the queue is done with them.
    fn all(&self) -> Vec<u8> {
        // SAFETY: the allocation has this length, and no request for it is under way.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len + 2 * GUARD) }.to_vec()
    }

    fn check(&self, want: &[u8], what: &str) {
        let all = self.all();
        assert!(all[GUARD..GUARD + self.len] == *want, "{what}: wrong bytes");
        assert!(
            all[..GUARD].iter().all(|b| *b == UNTOUCHED),
            "{what}: before"
        );
        assert!(
            all[GUARD + self.len..].iter().all(|b| *b == UNTOUCHED),
            "{what}: after"
        );
    }
}

impl Drop for Dst {
    fn drop(&mut self) {
        let all = std::ptr::slice_from_raw_parts_mut(self.ptr, self.len + 2 * GUARD);
        // SAFETY: from `Box::into_raw` in `new`.
        drop(unsafe { Box::from_raw(all) });
    }
}

fn submit(q: &ReadQueue, r: Request) {
    // SAFETY: every test keeps its `Dst`s until the queue is done with them.
    unsafe { q.submit(r) }.expect("submit");
}

/// Polls until `n` completions have come, each tag at most once.
fn collect(q: &ReadQueue, n: usize) -> HashMap<u64, io::Result<()>> {
    let mut got = HashMap::new();
    let mut batch = Vec::new();
    while got.len() < n {
        assert!(
            q.poll(&mut batch, 7, LONG) > 0,
            "{} of {n} completions, then none",
            got.len()
        );
        assert!(batch.len() <= 7);
        for c in batch.drain(..) {
            assert!(
                got.insert(c.tag, c.result).is_none(),
                "tag {} came twice",
                c.tag
            );
        }
    }
    assert_eq!(
        q.poll(&mut batch, 7, LONG),
        0,
        "more completions than requests"
    );
    got
}

#[test]
fn random_unaligned_reads_equal_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let (a, da) = file(dir.path(), "a.bin", (9 << 20) + 123);
    let (b, db) = file(dir.path(), "b.bin", 70_001);
    for (name, start) in STARTS {
        let q = start(&[a.clone(), b.clone()], 32).unwrap();
        let mut rng = Rng(8);
        let mut want = Vec::new();
        for tag in 0..1000 {
            let f = usize::from(tag % 5 == 0);
            let data = [&da, &db][f];
            // Now and then more than a piece.
            let most = if tag % 100 == 1 { 3 * PIECE } else { 9000 };
            let len = 1 + rng.below(most);
            let offset = rng.below(data.len() - len.min(data.len() - 1));
            let len = len.min(data.len() - offset);
            let dst = Dst::new(len);
            submit(&q, dst.request(f, offset, tag));
            want.push((dst, &data[offset..offset + len]));
        }
        let got = collect(&q, want.len());
        for (tag, (dst, want)) in want.iter().enumerate() {
            let r = &got[&(tag as u64)];
            assert!(r.is_ok(), "{name}: read {tag}: {r:?}");
            dst.check(want, &format!("{name}: read {tag}"));
        }
    }
}

#[test]
fn a_range_past_the_end_fails_alone() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 50_000);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        // One byte too many, wholly outside, and an end that overflows.
        let bad = [49_901, 50_000, 1 << 40, usize::MAX - 5];
        let dsts: Vec<_> = (0..40).map(|_| Dst::new(100)).collect();
        for (i, dst) in dsts.iter().enumerate() {
            let offset = if i % 2 == 0 {
                i * 1001
            } else {
                bad[i / 2 % bad.len()]
            };
            submit(&q, dst.request(0, offset, i as u64));
        }
        let got = collect(&q, dsts.len());
        for (i, dst) in dsts.iter().enumerate() {
            let r = &got[&(i as u64)];
            if i % 2 == 0 {
                assert!(r.is_ok(), "{name}: read {i}: {r:?}");
                dst.check(&data[i * 1001..i * 1001 + 100], name);
            } else {
                let e = r.as_ref().unwrap_err();
                assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{name}: {e}");
            }
        }
        // The last 100 bytes are inside.
        submit(&q, dsts[0].request(0, 49_900, 1));
        assert!(collect(&q, 1)[&1].is_ok(), "{name}");
        dsts[0].check(&data[49_900..], name);
    }
}

/// The file has become shorter than it was when the queue opened it.
#[test]
fn an_end_met_while_reading_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    for (name, start) in STARTS {
        let (path, data) = file(dir.path(), "f.bin", 3 * PIECE);
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let cut = PIECE + 5000;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(cut as u64)
            .unwrap();
        // Inside, across the new end within a piece, across it in the second piece, beyond it.
        let cases = [
            (cut - 300, 300, true),
            (cut - 300, 400, false),
            (0, 2 * PIECE, false),
            (2 * PIECE, 100, false),
        ];
        let dsts: Vec<_> = cases.iter().map(|c| Dst::new(c.1)).collect();
        for (i, (dst, c)) in dsts.iter().zip(cases).enumerate() {
            submit(&q, dst.request(0, c.0, i as u64));
        }
        let got = collect(&q, cases.len());
        for (i, (dst, (offset, len, ok))) in dsts.iter().zip(cases).enumerate() {
            match &got[&(i as u64)] {
                Ok(()) => {
                    assert!(ok, "{name}: case {i}");
                    dst.check(&data[offset..offset + len], name);
                }
                Err(e) => {
                    assert!(!ok, "{name}: case {i}: {e}");
                    assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{name}: {e}");
                }
            }
        }
    }
}

#[test]
fn what_cannot_be_read_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 5000);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let dst = Dst::new(10);
        // SAFETY: `dst` outlives the queue.
        let e = unsafe { q.submit(dst.request(1, 0, 3)) }.unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{name}");
        // Refused is not accepted: no completion comes, and nothing is waited for.
        assert_eq!(q.poll(&mut Vec::new(), 1, LONG), 0, "{name}");

        let e = start(std::slice::from_ref(&path), 0).err().unwrap();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{name}");
        let e = start(&[dir.path().join("none.bin")], 4).err().unwrap();
        assert_eq!(e.kind(), io::ErrorKind::NotFound, "{name}");
        assert!(e.to_string().contains("none.bin"), "{name}: {e}");
    }
}

#[test]
fn an_empty_range_completes() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 5000);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let r = Request {
            file: 0,
            offset: 5000,
            len: 0,
            dst: std::ptr::null_mut(),
            tag: 9,
        };
        submit(&q, r);
        assert!(collect(&q, 1)[&9].is_ok(), "{name}");
    }
}

#[test]
fn no_more_than_depth_run_and_the_rest_need_no_poll() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 4 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 3).unwrap();
        let dsts: Vec<_> = (0..200).map(|_| Dst::new(100_000)).collect();
        for (i, dst) in dsts.iter().enumerate() {
            submit(&q, dst.request(0, i * 1777, i as u64));
        }
        // Nobody polls, and they all finish.
        let t0 = Instant::now();
        loop {
            let st = q.shared.lock();
            assert!(st.running <= 3, "{name}: {} at once", st.running);
            if st.done.len() == dsts.len() {
                break;
            }
            drop(st);
            assert!(t0.elapsed() < LONG, "{name}: stopped");
            std::thread::yield_now();
        }
        let got = collect(&q, dsts.len());
        for (i, dst) in dsts.iter().enumerate() {
            assert!(got[&(i as u64)].is_ok(), "{name}");
            dst.check(&data[i * 1777..i * 1777 + 100_000], name);
        }
    }
}

#[test]
fn poll_waits_only_for_what_can_come() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 5000);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let mut out = Vec::new();
        let t0 = Instant::now();
        assert_eq!(q.poll(&mut out, 10, LONG), 0, "{name}");
        assert!(t0.elapsed() < LONG / 2, "{name}: waited for nothing");
        // Completions stay until they are taken, `max` at a time.
        let dst = Dst::new(1);
        for tag in 0..5 {
            submit(&q, dst.request(0, 1 << 20, tag));
        }
        assert_eq!(q.poll(&mut out, 3, LONG), 3, "{name}");
        assert_eq!(q.poll(&mut out, 0, LONG), 0, "{name}");
        assert_eq!(q.poll(&mut out, 3, Duration::ZERO), 2, "{name}");
        assert_eq!(q.poll(&mut out, 3, Duration::ZERO), 0, "{name}");
        assert_eq!(out.len(), 5, "{name}");
    }
}

/// One request at a time, each submitted while the reader is on its way back to sleep after the last:
/// if a wake-up is lost, nothing ever comes. In practice this does not catch such a bug, because the
/// moment in which a wake-up could get lost is too short to hit. It shows only that the sequence works.
#[test]
fn no_wake_up_is_lost() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 1 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 2).unwrap();
        let dst = Dst::new(72);
        let mut rng = Rng(5);
        let mut out = Vec::new();
        for i in 0..10_000usize {
            submit(&q, dst.request(0, i * 100, i as u64));
            // Without sleeping: the reader would be asleep first.
            let t0 = Instant::now();
            while q.poll(&mut out, 1, Duration::ZERO) == 0 {
                assert!(t0.elapsed() < LONG, "{name}: read {i} never came");
                std::hint::spin_loop();
            }
            let c = out.pop().unwrap();
            assert!(c.tag == i as u64 && c.result.is_ok(), "{name}: {c:?}");
            dst.check(&data[i * 100..i * 100 + 72], name);
            for _ in 0..rng.below(100) {
                std::hint::spin_loop();
            }
        }
    }
}

#[test]
fn threads_share_a_queue() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 1 << 20);
    const EACH: usize = 500;
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 8).unwrap();
        std::thread::scope(|s| {
            for t in 0..4usize {
                let (q, data) = (&q, &data);
                s.spawn(move || {
                    let mut rng = Rng(t as u64);
                    let reads: Vec<_> = (0..EACH)
                        .map(|_| (Dst::new(500), rng.below(1_000_000)))
                        .collect();
                    for (i, (dst, offset)) in reads.iter().enumerate() {
                        submit(q, dst.request(0, *offset, (t * EACH + i) as u64));
                    }
                    // A thread may take another's completions: a buffer is checked, and freed,
                    // once none are left.
                    let mut out = Vec::new();
                    while q.poll(&mut out, 16, LONG) > 0 {}
                    assert!(out.iter().all(|c| c.result.is_ok()), "{name}");
                    for (dst, offset) in &reads {
                        dst.check(&data[*offset..offset + 500], name);
                    }
                });
            }
        });
    }
}

/// Copies of the buffers now and a little later: whether anything still writes to them.
fn assert_quiet(dsts: &[Dst], what: &str) {
    let before: Vec<_> = dsts.iter().map(Dst::all).collect();
    std::thread::sleep(Duration::from_millis(30));
    for (dst, before) in dsts.iter().zip(before) {
        assert!(dst.all() == before, "{what}: written to afterwards");
    }
}

#[test]
fn drop_waits_for_the_reads_in_flight() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 8 << 20);
    for (name, start) in STARTS {
        for polled in [0, 1, 20] {
            let q = start(std::slice::from_ref(&path), 8).unwrap();
            let dsts: Vec<_> = (0..60).map(|_| Dst::new(2 * PIECE + 77)).collect();
            for (i, dst) in dsts.iter().enumerate() {
                submit(&q, dst.request(0, i * 4567, i as u64));
            }
            if polled > 0 {
                assert!(q.poll(&mut Vec::new(), polled, LONG) > 0);
            }
            drop(q);
            assert_quiet(&dsts, name);
        }
    }
}

/// The backend is given `STARTED` of the requests and no more, so the rest are still waiting when `cancel`
/// comes, however fast the drive is. Those given to it may end either way.
#[test]
fn cancel_ends_every_request_once() {
    const STARTED: usize = 20;
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 8 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 8).unwrap();
        q.shared.lock().start_at_most = Some(STARTED);
        let dsts: Vec<_> = (0..100).map(|_| Dst::new(PIECE + 4321)).collect();
        for (i, dst) in dsts.iter().enumerate() {
            submit(&q, dst.request(0, i * 4567, i as u64));
        }
        let mut out = Vec::new();
        assert_eq!(q.poll(&mut out, 1, LONG), 1, "{name}");
        q.cancel();
        assert_quiet(&dsts, name);
        // All of them have ended: none is waited for.
        q.poll(&mut out, usize::MAX, Duration::ZERO);
        assert_eq!(q.poll(&mut Vec::new(), 1, LONG), 0, "{name}");
        let mut seen = vec![false; dsts.len()];
        for c in out {
            let i = c.tag as usize;
            assert!(!std::mem::replace(&mut seen[i], true), "{name}: {i} twice");
            match c.result {
                Ok(()) => {
                    assert!(i < STARTED, "{name}: {i} was never started");
                    dsts[i].check(&data[i * 4567..][..PIECE + 4321], name);
                }
                Err(e) => assert_eq!(e.kind(), io::ErrorKind::Interrupted, "{name}: {e}"),
            }
        }
        assert!(seen.iter().all(|s| *s), "{name}: one never ended");

        // The queue goes on.
        q.shared.lock().start_at_most = None;
        submit(&q, dsts[0].request(0, 99, 7));
        assert!(collect(&q, 1)[&7].is_ok(), "{name}");
        dsts[0].check(&data[99..][..PIECE + 4321], name);
    }
}

/// Cancels at every stage of a few reads, over and over, while another thread submits its own.
#[test]
fn cancel_races_with_completion_and_submit() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 1 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let stop = AtomicBool::new(false);
        let out = std::thread::scope(|s| {
            let other = s.spawn(|| {
                let dsts: Vec<_> = (0..3000).map(|_| Dst::new(300)).collect();
                for (i, dst) in dsts.iter().enumerate() {
                    submit(&q, dst.request(0, i * 17, 1_000_000 + i as u64));
                }
                stop.store(true, Ordering::SeqCst);
                dsts
            });
            let mut rng = Rng(3);
            let mut out = Vec::new();
            let mut tag = 0;
            while tag < 6 * 400 || !stop.load(Ordering::SeqCst) {
                let dsts: Vec<_> = (0..6).map(|_| Dst::new(20_000)).collect();
                for dst in &dsts {
                    submit(&q, dst.request(0, rng.below(1 << 19), tag));
                    tag += 1;
                }
                for _ in 0..rng.below(3000) {
                    std::hint::spin_loop();
                }
                q.cancel();
                // `dsts` is freed here: a late write would hit freed memory.
            }
            let theirs = other.join().unwrap();
            while q.poll(&mut out, 1000, LONG) > 0 {}
            drop(theirs);
            assert_eq!(out.len() as u64, tag + 3000, "{name}");
            out
        });
        let mut tags: Vec<_> = out.iter().map(|c| c.tag).collect();
        tags.sort_unstable();
        tags.dedup();
        assert_eq!(tags.len(), out.len(), "{name}: a request ended twice");
        for c in out {
            if let Err(e) = c.result {
                assert_eq!(e.kind(), io::ErrorKind::Interrupted, "{name}: {e}");
            }
        }
    }
}

/// A file system may refuse direct I/O only when it is asked to read.
#[test]
fn a_refused_direct_read_is_read_buffered() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 1 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 8).unwrap();
        q.shared.lock().refuse_direct = 5;
        let dsts: Vec<_> = (0..50).map(|_| Dst::new(9000)).collect();
        for (i, dst) in dsts.iter().enumerate() {
            submit(&q, dst.request(0, i * 4567, i as u64));
        }
        let got = collect(&q, dsts.len());
        for (i, dst) in dsts.iter().enumerate() {
            let r = &got[&(i as u64)];
            assert!(r.is_ok(), "{name}: read {i}: {r:?}");
            dst.check(&data[i * 4567..][..9000], name);
        }
        // At least the first refusal was met; after it the buffered handle takes over.
        assert!(q.shared.lock().refuse_direct < 5, "{name}: not injected");
    }
}
