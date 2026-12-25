//! Host reads for engines (`torsion_host_io` in `engine.h`) and the placement an engine receives
//! (`torsion_placement`).

use std::cell::RefCell;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use torsion_stream::{AlignedBuf, DirectFile, ReadQueue};
pub use torsion_stream::{Completion, Request};

/// The tiers an expert can start in (`TORSION_TIER_*`).
pub const TIER_VRAM: u8 = 0;
pub const TIER_RAM: u8 = 1;
pub const TIER_FILE: u8 = 2;

/// Reads of the model's shard files, for engines that leave data in the files: one at a time
/// (`read_at`) or through a queue (the rest). Implementations are called from any engine thread,
/// possibly several at once.
///
/// The queue of an instance serves one engine at a time: whoever polls gets the completions of all
/// requests, and `cancel` ends them all.
pub trait HostIo: Send + Sync {
    /// Fills `dst` with the bytes at `offset` of shard `file` (0 = the first shard). Any offset and
    /// length; a range that reaches past the end of the file is an error
    /// ([`io::ErrorKind::UnexpectedEof`]), never a partial fill.
    fn read_at(&self, file: i32, offset: u64, dst: &mut [u8]) -> io::Result<()>;

    /// Accepts a read as [`ReadQueue::submit`] does: without waiting for I/O, and for exactly one
    /// completion.
    ///
    /// # Safety
    ///
    /// As for [`ReadQueue::submit`]: `r.dst` is valid for writes of `r.len` bytes and used by nobody
    /// else until `poll` has returned the completion or a later `cancel` has returned.
    unsafe fn submit(&self, r: Request) -> io::Result<()>;

    /// Appends up to `max` completions to `out` and returns how many, as [`ReadQueue::poll`] does.
    fn poll(&self, out: &mut Vec<Completion>, max: usize, wait: Duration) -> usize;

    /// Ends every request, as [`ReadQueue::cancel`] does: once it returns, nothing writes to a `dst`
    /// any more. If it panics the process is aborted, because the engine is about to free them.
    fn cancel(&self);
}

/// Reads [`ShardIo`]'s queue keeps in flight. An NVMe drive answers random 4 KiB reads hardly faster
/// with more.
const QUEUE_DEPTH: usize = 32;

/// Largest piece read through one bounce buffer; longer reads go piece by piece.
const PIECE: usize = 4 << 20;

thread_local! {
    /// Per-thread bounce buffer, so concurrent reads share no lock.
    static SCRATCH: RefCell<Option<AlignedBuf>> = const { RefCell::new(None) };
}

/// [`HostIo`] over one [`DirectFile`] per shard (direct I/O through an aligned bounce buffer) and a
/// [`ReadQueue`] over the same shards.
pub struct ShardIo {
    files: Vec<DirectFile>,
    queue: ReadQueue,
}

impl ShardIo {
    /// Opens every shard for reading; shard `i` is `paths[i]`.
    pub fn open(paths: &[PathBuf]) -> io::Result<Self> {
        let files = paths
            .iter()
            .map(|p| {
                DirectFile::open(p)
                    .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", p.display())))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let queue = ReadQueue::new(paths, QUEUE_DEPTH)?;
        Ok(Self { files, queue })
    }

    pub fn n_files(&self) -> usize {
        self.files.len()
    }
}

impl HostIo for ShardIo {
    fn read_at(&self, file: i32, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let f = usize::try_from(file)
            .ok()
            .and_then(|i| self.files.get(i))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("file {file} of {}", self.files.len()),
                )
            })?;
        SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            let scratch = match slot.as_mut() {
                Some(s) => s,
                None => slot.insert(AlignedBuf::try_new(PIECE.min(dst.len()).max(4096) + 4096)?),
            };
            let mut done = 0usize;
            while done < dst.len() {
                let want = (dst.len() - done).min(PIECE);
                let at = offset
                    .checked_add(done as u64)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
                let got = f.read_range(at, want, scratch)?;
                if got.len() != want {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "read of {want} bytes at {at} of file {file} came back with {} (file ends at {})",
                            got.len(),
                            f.len()
                        ),
                    ));
                }
                dst[done..done + want].copy_from_slice(got);
                done += want;
            }
            Ok(())
        })
    }

    unsafe fn submit(&self, r: Request) -> io::Result<()> {
        // SAFETY: the caller keeps the same contract.
        unsafe { self.queue.submit(r) }
    }

    fn poll(&self, out: &mut Vec<Completion>, max: usize, wait: Duration) -> usize {
        self.queue.poll(out, max, wait)
    }

    fn cancel(&self) {
        self.queue.cancel();
    }
}

/// Where an engine's experts live (`torsion_placement`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Placement {
    /// VRAM for the expert slot cache; 0 for an engine without experts.
    pub vram_expert_bytes: u64,
    /// Pinned RAM the engine may allocate for the RAM tier. Not the whole tier: see
    /// [`ram_pageable_bytes`](Self::ram_pageable_bytes).
    pub ram_expert_bytes: u64,
    /// Ordinary RAM the engine may allocate for the RAM tier in addition.
    pub ram_pageable_bytes: u64,
    /// `[n_moe_layers * n_experts]` starting tiers (`TIER_*`); empty = none given.
    pub expert_tier: Vec<u8>,
    pub n_moe_layers: usize,
    pub n_experts: usize,
    /// Every shard, `files[0]` = the gguf passed to create.
    pub files: Vec<PathBuf>,
}

impl Placement {
    pub fn new(files: Vec<PathBuf>) -> Self {
        Self {
            files,
            ..Self::default()
        }
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if !self.expert_tier.is_empty()
            && self.expert_tier.len() != self.n_moe_layers * self.n_experts
        {
            return Err(format!(
                "expert_tier holds {} entries, expected {} layers x {} experts",
                self.expert_tier.len(),
                self.n_moe_layers,
                self.n_experts
            ));
        }
        if let Some(t) = self.expert_tier.iter().find(|t| **t > TIER_FILE) {
            return Err(format!("expert_tier holds tier {t}, expected 0..=2"));
        }
        Ok(())
    }

    pub fn first_file(&self) -> Option<&Path> {
        self.files.first().map(PathBuf::as_path)
    }
}
