//! Disk, RAM and GPU bandwidth benchmarks.

use crate::profile::HwError;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use torsion_stream::{AlignedBuf, DirectFile};

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Measurements {
    pub measured_at_unix: u64,
    pub disk: Option<DiskMeasurement>,
    /// Why `disk` is `None`, when the disk benchmark was attempted and failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_error: Option<String>,
    pub ram_copy_bytes_per_s: f64,
    pub gpus: Vec<GpuMeasurement>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct DiskMeasurement {
    /// The file the reads were measured on.
    pub path: PathBuf,
    pub seq_read_bytes_per_s: f64,
    pub rand_read_bytes_per_s: f64,
    /// True when every read bypassed the page cache. False after a buffered
    /// fallback (and for caches written before this field existed), when the
    /// page cache may inflate the figures.
    #[serde(default)]
    pub direct: bool,
}

/// What the benchmarks run on and for how long.
#[derive(Clone, Debug)]
pub struct MeasureOptions {
    /// Time spent on each of the disk and RAM benchmarks (the disk budget is
    /// split between the sequential and random tests).
    pub budget: Duration,
    /// Size of the benchmark file written when no large `*.gguf` exists.
    pub disk_bench_bytes: u64,
    /// Size of each of the two RAM copy buffers.
    pub ram_bench_bytes: usize,
}

impl Default for MeasureOptions {
    fn default() -> Self {
        MeasureOptions {
            budget: Duration::from_secs(2),
            disk_bench_bytes: GIB,
            ram_bench_bytes: 512 * MIB,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct GpuMeasurement {
    pub index: u32,
    pub h2d_pinned_bytes_per_s: f64,
    pub d2d_bytes_per_s: f64,
}

pub(crate) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

const GIB: u64 = 1 << 30;
const MIB: usize = 1 << 20;
const BENCH_THREADS: usize = 4;
const SEQ_CHUNK: usize = 4 * MIB;
const RAND_CHUNK: usize = 2 * MIB;
const BENCH_FILE: &str = ".torsion-bench.tmp";

/// Deletes the file when dropped, on every path.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Largest `*.gguf` of at least 1 GiB under `dir`.
fn largest_gguf(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(md) = entry.metadata() else { continue };
            if md.is_dir() {
                stack.push(path);
            } else if md.is_file()
                && md.len() >= GIB
                && path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && best.as_ref().is_none_or(|(l, _)| md.len() > *l)
            {
                best = Some((md.len(), path));
            }
        }
    }
    best.map(|(_, p)| p)
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn write_bench_file(path: &Path, bytes: u64) -> io::Result<()> {
    let mut block = vec![0u8; MIB];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for chunk in block.chunks_mut(8) {
        let v = xorshift(&mut state).to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    let mut f = File::create(path)?;
    for _ in 0..bytes.div_ceil(MIB as u64) {
        f.write_all(&block)?;
    }
    f.sync_all()
}

/// Runs `work(thread_index)` on `BENCH_THREADS` threads until `deadline`;
/// each call returns the bytes it read. Returns bytes per second.
fn timed_threads(
    budget: Duration,
    work: impl Fn(usize, Instant) -> io::Result<u64> + Sync,
) -> io::Result<f64> {
    let start = Instant::now();
    let deadline = start + budget;
    let total: io::Result<u64> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..BENCH_THREADS)
            .map(|t| {
                let work = &work;
                s.spawn(move || work(t, deadline))
            })
            .collect();
        // Join every thread before reporting, so none is left running.
        let results: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
        let mut sum = 0;
        let mut first_err = None;
        for r in results {
            match r {
                Ok(Ok(n)) => sum += n,
                Ok(Err(e)) => {
                    first_err.get_or_insert(e);
                }
                Err(_) => {
                    first_err.get_or_insert(io::Error::other("benchmark thread panicked"));
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(sum),
        }
    });
    let secs = start.elapsed().as_secs_f64().max(1e-9);
    Ok(total? as f64 / secs)
}

/// Measures sequential and random read bandwidth of the disk holding `dir`.
///
/// Uses the largest `*.gguf` of at least 1 GiB under `dir`; otherwise writes
/// `dir/.torsion-bench.tmp` (`opts.disk_bench_bytes`, a leftover one is
/// replaced). The file is deleted as soon as every reader handle is open: on
/// Unix it is unlinked, on Windows it becomes delete-pending (the handles
/// share delete access) and vanishes when they close, even if the process is
/// killed. The write is not counted against the budget, which is split evenly
/// between the two tests.
pub fn measure_disk(dir: &Path, opts: &MeasureOptions) -> io::Result<DiskMeasurement> {
    let (path, _guard, is_bench) = match largest_gguf(dir) {
        Some(p) => (p, None, false),
        None => {
            let p = dir.join(BENCH_FILE);
            let guard = TempFile(p.clone());
            let _ = std::fs::remove_file(&p); // a leftover from a killed run
            write_bench_file(&p, opts.disk_bench_bytes)?;
            (p, Some(guard), true)
        }
    };
    // One handle per benchmark thread: on Windows concurrent reads through a
    // single non-overlapped handle are serialized by the OS.
    let files = (0..BENCH_THREADS)
        .map(|_| DirectFile::open(&path))
        .collect::<io::Result<Vec<_>>>()?;
    if is_bench {
        // Probe-read every handle first: a read-time direct-I/O rejection makes
        // DirectFile reopen the file by path, which must still exist.
        let mut probe = AlignedBuf::new(4096);
        for f in &files {
            f.read_aligned(0, &mut probe)?;
        }
        // Best effort: the guard retries the delete on drop.
        let _ = std::fs::remove_file(&path);
    }
    let len = files[0].len();
    if len < (RAND_CHUNK.max(SEQ_CHUNK) as u64) * 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "benchmark file too small",
        ));
    }
    let half = opts.budget / 2;

    let seq_chunks = len / SEQ_CHUNK as u64; // whole chunks only
    let seq = timed_threads(half, |t, deadline| {
        let mut buf = AlignedBuf::new(SEQ_CHUNK);
        let mut bytes = 0u64;
        let mut i = t as u64;
        loop {
            let off = (i % seq_chunks) * SEQ_CHUNK as u64;
            bytes += files[t].read_aligned(off, &mut buf)? as u64;
            i += BENCH_THREADS as u64;
            if Instant::now() >= deadline {
                return Ok(bytes);
            }
        }
    })?;

    let slots = (len - RAND_CHUNK as u64) / 4096;
    let rand = timed_threads(half, |t, deadline| {
        let mut buf = AlignedBuf::new(RAND_CHUNK);
        let mut state = 0xD1B5_4A32_D192_ED03u64 ^ ((t as u64 + 1) * 0x9E37_79B9);
        let mut bytes = 0u64;
        loop {
            let off = (xorshift(&mut state) % slots) * 4096;
            bytes += files[t].read_aligned(off, &mut buf)? as u64;
            if Instant::now() >= deadline {
                return Ok(bytes);
            }
        }
    })?;

    Ok(DiskMeasurement {
        path,
        seq_read_bytes_per_s: seq,
        rand_read_bytes_per_s: rand,
        direct: files.iter().all(DirectFile::is_direct),
    })
}

/// Measures aggregate memory copy bandwidth (bytes copied per second).
///
/// One source and one destination buffer of `opts.ram_bench_bytes` each are
/// shared by `threads` threads, each copying its own stripe repeatedly until
/// `opts.budget` is spent. A panicking copy thread panics the caller.
pub fn measure_ram(threads: usize, opts: &MeasureOptions) -> f64 {
    let total = opts.ram_bench_bytes.max(1);
    let budget = opts.budget;
    let threads = threads.max(1);
    let src = vec![0xA5u8; total];
    let mut dst = vec![0x5Au8; total];
    let stripe = total.div_ceil(threads);
    let start = Instant::now();
    let deadline = start + budget;
    let copied: u64 = std::thread::scope(|s| {
        let handles: Vec<_> = dst
            .chunks_mut(stripe)
            .zip(src.chunks(stripe))
            .map(|(d, s_)| {
                s.spawn(move || {
                    let mut bytes = 0u64;
                    loop {
                        d.copy_from_slice(s_);
                        std::hint::black_box(&d);
                        bytes += d.len() as u64;
                        if Instant::now() >= deadline {
                            return bytes;
                        }
                    }
                })
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
        let mut sum = 0;
        for r in results {
            match r {
                Ok(n) => sum += n,
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        sum
    });
    copied as f64 / start.elapsed().as_secs_f64().max(1e-9)
}

/// Measures pinned host-to-device and device-to-device copy bandwidth through
/// the NVIDIA driver API.
pub fn measure_gpu(index: u32) -> Result<GpuMeasurement, HwError> {
    let (h2d, d2d) = crate::nvidia::measure_copies(index)?;
    Ok(GpuMeasurement {
        index,
        h2d_pinned_bytes_per_s: h2d,
        d2d_bytes_per_s: d2d,
    })
}
