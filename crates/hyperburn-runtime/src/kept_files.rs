//! Conversations kept on the SSD, opt-in and off by default.
//!
//! Each conversation lives in its own subdirectory under a private user-only root folder: part files
//! (`part-<from>-<to>.bin`), recurrent state files (`state-<pos>.bin`), and an `index.json` written last via atomic
//! temp-file rename. Only new or grown parts are written. Every part and state is verified by length and SHA-256 on
//! load, alongside model file identity (size, mtime, header hash), `state_format`, and exact token comparison.

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hyperburn_sys::engine::{Engine, EngineError, KvPart, Status};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kept::{Kept, Loaded, PART, common, zeroed};

/// Minimum free space kept on the drive: 10 GB or 10% of the drive, whichever is less.
pub const MIN_FREE_CAP: u64 = 10_000_000_000;

/// Format version of `index.json` on disk.
const INDEX_VERSION: u32 = 1;

/// Bytes read from the start of each model shard to hash its GGUF header (1 MiB covers the header and tensor table).
const HEADER_HASH_BYTES: u64 = 1 << 20;

/// Free and total bytes on the drive holding the conversations directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskSpace {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// Minimum free bytes that must remain on a drive of `total_bytes`.
fn min_free_bytes(total_bytes: u64) -> u64 {
    (total_bytes / 10).min(MIN_FREE_CAP)
}

/// Fingerprint of one model file shard: size, modification time, and header SHA-256.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileStamp {
    pub size: u64,
    pub mtime_secs: u64,
    pub mtime_nanos: u32,
    pub header_sha256: String,
}

/// Identity of a model's files on disk (without storing raw paths).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStamp {
    /// Hash of the model's path/identity so replacing one model file clears only its stale entries.
    pub model_id: String,
    pub files: Vec<FileStamp>,
}

impl ModelStamp {
    /// Reads size, mtime, and header SHA-256 for every shard file in `paths`.
    pub fn from_files(paths: &[PathBuf]) -> io::Result<Self> {
        let mut id_hash = Sha256::new();
        let mut files = Vec::with_capacity(paths.len());
        for path in paths {
            let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            id_hash.update(canonical.to_string_lossy().as_bytes());
            id_hash.update([0u8]);

            let meta = fs::metadata(path)?;
            let size = meta.len();
            let (mtime_secs, mtime_nanos) = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or((0, 0), |d| (d.as_secs(), d.subsec_nanos()));

            let mut f = File::open(path)?;
            let mut hasher = Sha256::new();
            let mut buf = [0u8; 65536];
            let mut remaining = HEADER_HASH_BYTES;
            while remaining > 0 {
                let want = (remaining as usize).min(buf.len());
                let n = f.read(&mut buf[..want])?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                remaining -= n as u64;
            }
            files.push(FileStamp {
                size,
                mtime_secs,
                mtime_nanos,
                header_sha256: hex(&hasher.finalize()),
            });
        }
        Ok(Self {
            model_id: hex(&id_hash.finalize()),
            files,
        })
    }
}

/// Identifier of a conversation stored on disk at a specific snapshot position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskKeptId {
    pub(crate) dir_name: String,
    pub(crate) pos: usize,
}

/// Summary of one stored conversation folder on disk, for `hyperburn conversations`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredConversation {
    pub id: String,
    pub tokens: usize,
    pub bytes: u64,
    pub used_unix: u64,
}

/// Summary of all kept conversations under a root directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StoredSummary {
    pub conversations: Vec<StoredConversation>,
    pub total_bytes: u64,
}

/// Result of clearing a conversations directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClearReport {
    pub removed_count: usize,
    pub removed_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiskIndex {
    version: u32,
    model: ModelStamp,
    state_format: String,
    used_unix: u64,
    used_seq: u64,
    tokens: Vec<i32>,
    parts: Vec<DiskPart>,
    states: Vec<DiskState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiskPart {
    file: String,
    from: usize,
    to: usize,
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiskState {
    file: String,
    pos: usize,
    bytes: u64,
    sha256: String,
}

#[derive(Clone)]
struct Entry {
    dir_name: String,
    disk_bytes: u64,
    used_unix: u64,
    used_seq: u64,
    /// Present when this folder belongs to the active model and `state_format`.
    mine: Option<DiskIndex>,
}

type DiskProbe = Arc<dyn Fn(&Path) -> Option<DiskSpace> + Send + Sync>;

/// Conversations persisted on the SSD under a private directory.
#[derive(Clone)]
pub struct KeptFiles {
    dir: PathBuf,
    budget: u64,
    model: ModelStamp,
    state_format: String,
    entries: Vec<Entry>,
    seq: u64,
    disk_probe: DiskProbe,
}

impl fmt::Debug for KeptFiles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "KeptFiles(dir={}, {} matching in {} B of {} B)",
            self.dir.display(),
            self.count(),
            self.bytes(),
            self.budget
        )
    }
}

impl KeptFiles {
    /// Opens (without creating) a disk store under `dir` with `budget` bytes limit.
    /// A `budget` of 0 disables disk storage completely: no folder or file is ever created.
    pub fn open(dir: PathBuf, budget: u64, model: ModelStamp, state_format: String) -> Self {
        let mut store = Self {
            dir,
            budget,
            model,
            state_format,
            entries: Vec::new(),
            seq: 0,
            disk_probe: Arc::new(os_disk_space),
        };
        if store.budget > 0 && store.dir.is_dir() {
            store.scan();
        }
        store
    }

    /// Overrides the drive free-space probe (for tests).
    pub fn with_disk_probe(
        mut self,
        probe: impl Fn(&Path) -> Option<DiskSpace> + Send + Sync + 'static,
    ) -> Self {
        self.disk_probe = Arc::new(probe);
        self
    }

    /// Whether disk storage is enabled (`budget > 0`).
    pub fn is_active(&self) -> bool {
        self.budget > 0
    }

    /// Root directory of this store.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Number of valid matching conversations currently indexed for this model.
    pub fn count(&self) -> usize {
        self.entries.iter().filter(|e| e.mine.is_some()).count()
    }

    /// Total bytes on disk across all conversations in `dir`.
    pub fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.disk_bytes).sum()
    }

    fn next_stamp(&mut self) -> (u64, u64) {
        self.seq = self.seq.saturating_add(1);
        (now_unix(), self.seq)
    }

    /// Scans `self.dir`, removing damaged, cut-off, or stale entries for the current model.
    fn scan(&mut self) {
        let Ok(rd) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut max_seq = 0u64;
        for entry in rd.flatten() {
            let path = entry.path();
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !path.is_dir() {
                if name.ends_with(".tmp") {
                    let _ = fs::remove_file(&path);
                }
                continue;
            }
            clean_tmp_files(&path);
            let Some(idx) = read_valid_index(&path) else {
                let _ = fs::remove_dir_all(&path);
                continue;
            };
            if !files_exist_with_sizes(&path, &idx) {
                let _ = fs::remove_dir_all(&path);
                continue;
            }
            // Same model path replaced or engine/KV format changed: delete stale conversation.
            if idx.model.model_id == self.model.model_id
                && (idx.model != self.model || idx.state_format != self.state_format)
            {
                let _ = fs::remove_dir_all(&path);
                continue;
            }
            let disk_bytes = dir_size(&path);
            let (used_unix, used_seq) = (idx.used_unix, idx.used_seq);
            max_seq = max_seq.max(used_seq);
            let mine = (idx.model.model_id == self.model.model_id
                && idx.model == self.model
                && idx.state_format == self.state_format)
                .then_some(idx);
            self.entries.push(Entry {
                dir_name: name,
                disk_bytes,
                used_unix,
                used_seq,
                mine,
            });
        }
        self.seq = max_seq;
        // Enforce budget if it was lowered since the last run.
        while self.bytes() > self.budget {
            if !self.evict_oldest(None, None) {
                break;
            }
        }
    }

    /// Longest kept prefix of `ids` (strictly shorter than `ids`) stored on disk for this model that fits in
    /// `max_seq` tokens.
    pub fn best(&self, ids: &[i32], max_seq: usize) -> Option<(DiskKeptId, usize)> {
        let mut best: Option<(usize, u64, u64, String)> = None;
        for entry in &self.entries {
            let Some(idx) = &entry.mine else { continue };
            let end = common(&idx.tokens, ids).min(ids.len().saturating_sub(1));
            for st in &idx.states {
                if st.pos == 0 || st.pos > end {
                    continue;
                }
                let part_end = idx.tokens.len().min(st.pos.div_ceil(PART) * PART);
                if part_end > max_seq {
                    continue;
                }
                let cand = (
                    st.pos,
                    entry.used_unix,
                    entry.used_seq,
                    entry.dir_name.clone(),
                );
                if best
                    .as_ref()
                    .is_none_or(|b| (cand.0, cand.1, cand.2) > (b.0, b.1, b.2))
                {
                    best = Some(cand);
                }
            }
        }
        let (pos, _, _, dir_name) = best?;
        Some((DiskKeptId { dir_name, pos }, pos))
    }

    /// Saves `tokens` and `slots` from the engine to disk, writing only new or grown parts.
    ///
    /// If `ram` already holds a part or state for these tokens, its bytes are written without asking the engine again.
    /// Only a device error fails the call; full drive or I/O errors are logged and skipped without failing any request.
    pub fn save<E: Engine + ?Sized>(
        &mut self,
        e: &mut E,
        ram: Option<&Kept>,
        tokens: &[i32],
        slots: &[(usize, usize)],
        protect_dir: Option<&str>,
    ) -> Result<(), EngineError> {
        let mut unique = Vec::with_capacity(slots.len());
        for &(slot, pos) in slots {
            if pos == 0 || pos > tokens.len() {
                return Err(EngineError {
                    status: Status::Invalid,
                    message: format!("snapshot position {pos} is outside 1..={}", tokens.len()),
                });
            }
            if !unique.iter().any(|&(_, p)| p == pos) {
                unique.push((slot, pos));
            }
        }
        if self.budget == 0 || tokens.is_empty() || unique.is_empty() {
            return Ok(());
        }

        // Find the longest older version of this same conversation to update in place.
        let older_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, ent)| {
                Some(ent.dir_name.as_str()) != protect_dir
                    && ent
                        .mine
                        .as_ref()
                        .is_some_and(|i| tokens.starts_with(&i.tokens))
            })
            .max_by_key(|(_, ent)| ent.mine.as_ref().map_or(0, |i| i.tokens.len()))
            .map(|(i, _)| i);

        // Plan parts and states, checking which are already on disk in `older`.
        struct PartPlan {
            from: usize,
            to: usize,
            bytes: u64,
            existing: Option<DiskPart>,
        }
        struct StatePlan {
            slot: usize,
            pos: usize,
            bytes: u64,
            existing: Option<DiskState>,
        }

        let older_dir = older_idx.map(|i| self.dir.join(&self.entries[i].dir_name));
        let older_meta = older_idx.and_then(|i| self.entries[i].mine.as_ref());

        let mut part_plans = Vec::new();
        let mut new_bytes = 0u64;
        let mut reused_bytes = 0u64;
        for from in (0..tokens.len()).step_by(PART) {
            let to = tokens.len().min(from + PART);
            let bytes = e.kv_bytes(from, to)? as u64;
            let existing = older_meta.and_then(|idx| {
                let p = idx.parts.get(from / PART)?;
                if p.from == from && p.to == to && p.bytes == bytes {
                    let path = older_dir.as_ref()?.join(&p.file);
                    let ok = fs::metadata(&path).is_ok_and(|m| m.len() == p.bytes);
                    ok.then(|| p.clone())
                } else {
                    None
                }
            });
            match &existing {
                Some(p) => reused_bytes = reused_bytes.saturating_add(p.bytes),
                None => new_bytes = new_bytes.saturating_add(bytes),
            }
            part_plans.push(PartPlan {
                from,
                to,
                bytes,
                existing,
            });
        }

        let slot_bytes = e.info().slot_bytes as u64;
        let mut state_plans = Vec::new();
        for &(slot, pos) in &unique {
            let existing = older_meta.and_then(|idx| {
                let st = idx
                    .states
                    .iter()
                    .find(|s| s.pos == pos && s.bytes == slot_bytes)?;
                let path = older_dir.as_ref()?.join(&st.file);
                let ok = fs::metadata(&path).is_ok_and(|m| m.len() == st.bytes);
                ok.then(|| st.clone())
            });
            match &existing {
                Some(st) => reused_bytes = reused_bytes.saturating_add(st.bytes),
                None => new_bytes = new_bytes.saturating_add(slot_bytes),
            }
            state_plans.push(StatePlan {
                slot,
                pos,
                bytes: slot_bytes,
                existing,
            });
        }

        // Exact match already stored with all needed states: only bump LRU timestamp.
        if let Some(oi) = older_idx
            && new_bytes == 0
            && older_meta.is_some_and(|i| i.tokens.len() == tokens.len())
        {
            let (used_unix, used_seq) = self.next_stamp();
            let entry = &mut self.entries[oi];
            entry.used_unix = used_unix;
            entry.used_seq = used_seq;
            if let Some(idx) = &mut entry.mine {
                idx.used_unix = used_unix;
                idx.used_seq = used_seq;
                let conv_dir = self.dir.join(&entry.dir_name);
                let _ = write_index_atomic(&conv_dir, idx);
            }
            return Ok(());
        }

        // Estimate index.json size accurately from the actual token digit lengths + fixed JSON overhead.
        let tok_json_bytes: u64 = tokens
            .iter()
            .map(|&t| {
                let digits: u64 = match t.unsigned_abs() {
                    0..=9 => 1,
                    10..=99 => 2,
                    100..=999 => 3,
                    1_000..=9_999 => 4,
                    10_000..=99_999 => 5,
                    100_000..=999_999 => 6,
                    _ => 10,
                };
                digits + u64::from(t < 0) + 1
            })
            .sum();
        let est_index = tok_json_bytes
            .saturating_add((part_plans.len() as u64).saturating_mul(160))
            .saturating_add((state_plans.len() as u64).saturating_mul(160))
            .saturating_add((self.model.files.len() as u64).saturating_mul(200))
            .saturating_add(768);
        let final_conv_bytes = reused_bytes
            .saturating_add(new_bytes)
            .saturating_add(est_index);
        let peak_write_bytes = new_bytes.saturating_add(est_index);

        // Protected conversation (about to be loaded) must never be evicted.
        let protected_bytes: u64 = self
            .entries
            .iter()
            .filter(|ent| Some(ent.dir_name.as_str()) == protect_dir)
            .map(|ent| ent.disk_bytes)
            .sum();
        if protected_bytes.saturating_add(final_conv_bytes) > self.budget {
            return Ok(());
        }

        // Check drive free space before evicting anything: never wipe valid entries if the save still cannot fit.
        let space = (self.disk_probe)(&self.dir);
        let older_name = older_idx.map(|i| self.entries[i].dir_name.clone());
        let evictable_bytes: u64 = self
            .entries
            .iter()
            .filter(|ent| {
                Some(ent.dir_name.as_str()) != protect_dir
                    && older_name.as_deref() != Some(ent.dir_name.as_str())
            })
            .map(|ent| ent.disk_bytes)
            .sum();
        if let Some(s) = space
            && s.free_bytes.saturating_add(evictable_bytes)
                < min_free_bytes(s.total_bytes).saturating_add(peak_write_bytes)
        {
            return Ok(());
        }
        let mut freed_bytes = 0u64;

        let needs_eviction = |store: &KeptFiles, freed: u64, space: Option<DiskSpace>| -> bool {
            let other_bytes: u64 = store
                .entries
                .iter()
                .filter(|ent| older_name.as_deref() != Some(ent.dir_name.as_str()))
                .map(|ent| ent.disk_bytes)
                .sum();
            let over_budget = other_bytes.saturating_add(final_conv_bytes) > store.budget;
            let low_disk = space.is_some_and(|s| {
                s.free_bytes.saturating_add(freed)
                    < min_free_bytes(s.total_bytes).saturating_add(peak_write_bytes)
            });
            over_budget || low_disk
        };

        // First drop other older prefixes of `tokens` (not `older_name` and not `protect_dir`).
        let mut i = 0;
        while i < self.entries.len() {
            let drop_it = {
                let ent = &self.entries[i];
                Some(ent.dir_name.as_str()) != protect_dir
                    && older_name.as_deref() != Some(ent.dir_name.as_str())
                    && ent
                        .mine
                        .as_ref()
                        .is_some_and(|idx| tokens.starts_with(&idx.tokens))
            };
            if drop_it {
                let ent = self.entries.remove(i);
                freed_bytes = freed_bytes.saturating_add(ent.disk_bytes);
                let _ = fs::remove_dir_all(self.dir.join(&ent.dir_name));
            } else {
                i += 1;
            }
        }

        while needs_eviction(self, freed_bytes, space) {
            let before = self.bytes();
            if !self.evict_oldest(protect_dir, older_name.as_deref()) {
                break;
            }
            freed_bytes = freed_bytes.saturating_add(before.saturating_sub(self.bytes()));
        }

        // Re-check disk space and budget after eviction.
        if let Some(s) = space
            && s.free_bytes.saturating_add(freed_bytes)
                < min_free_bytes(s.total_bytes).saturating_add(peak_write_bytes)
        {
            return Ok(());
        }
        let other_bytes: u64 = self
            .entries
            .iter()
            .filter(|ent| older_name.as_deref() != Some(ent.dir_name.as_str()))
            .map(|ent| ent.disk_bytes)
            .sum();
        if other_bytes.saturating_add(final_conv_bytes) > self.budget {
            return Ok(());
        }

        // Ensure private root and conversation folders exist (even if cleared externally while serving).
        if let Err(err) = ensure_private_dir(&self.dir) {
            eprintln!("cannot create kept-conversations folder: {err}");
            return Ok(());
        }
        let (used_unix, used_seq) = self.next_stamp();
        let (dir_name, mut is_new_dir) = match older_name {
            Some(name) => (name, false),
            None => (format!("{used_unix:010}-{used_seq:06}"), true),
        };
        let conv_dir = self.dir.join(&dir_name);
        is_new_dir = is_new_dir || !conv_dir.is_dir();
        if is_new_dir && let Err(err) = ensure_private_dir(&conv_dir) {
            eprintln!("cannot create conversation folder: {err}");
            return Ok(());
        }

        let mut written_files: Vec<PathBuf> = Vec::new();
        let mut new_parts = Vec::with_capacity(part_plans.len());
        let mut new_states = Vec::with_capacity(state_plans.len());

        let cleanup = |conv_dir: &Path, is_new_dir: bool, written: &[PathBuf]| {
            if is_new_dir {
                let _ = fs::remove_dir_all(conv_dir);
            } else {
                for p in written {
                    let _ = fs::remove_file(p);
                }
            }
        };

        for plan in part_plans {
            if let Some(existing) = plan.existing {
                new_parts.push(existing);
                continue;
            }
            let file_name = format!("part-{}-{}.bin", plan.from, plan.to);
            let target = conv_dir.join(&file_name);
            let cached = ram.and_then(|r| r.cached_part(tokens, plan.from, plan.to));
            let sha = match cached {
                Some(bytes) => match write_bytes_atomic(&target, &bytes) {
                    Ok(sha) => sha,
                    Err(err) => {
                        eprintln!("cannot write conversation part to SSD: {err}");
                        cleanup(&conv_dir, is_new_dir, &written_files);
                        return Ok(());
                    }
                },
                None => {
                    let Some(mut buf) = zeroed(plan.bytes as usize) else {
                        cleanup(&conv_dir, is_new_dir, &written_files);
                        return Ok(());
                    };
                    if let Err(err) = e.kv_save(plan.from, plan.to, &mut buf) {
                        cleanup(&conv_dir, is_new_dir, &written_files);
                        return Err(err);
                    }
                    match write_bytes_atomic(&target, &buf) {
                        Ok(sha) => sha,
                        Err(err) => {
                            eprintln!("cannot write conversation part to SSD: {err}");
                            cleanup(&conv_dir, is_new_dir, &written_files);
                            return Ok(());
                        }
                    }
                }
            };
            written_files.push(target);
            new_parts.push(DiskPart {
                file: file_name,
                from: plan.from,
                to: plan.to,
                bytes: plan.bytes,
                sha256: sha,
            });
        }

        for plan in state_plans {
            if let Some(existing) = plan.existing {
                new_states.push(existing);
                continue;
            }
            let file_name = format!("state-{}.bin", plan.pos);
            let target = conv_dir.join(&file_name);
            let cached = ram.and_then(|r| r.cached_state(tokens, plan.pos));
            let sha = match cached {
                Some(bytes) => match write_bytes_atomic(&target, &bytes) {
                    Ok(sha) => sha,
                    Err(err) => {
                        eprintln!("cannot write conversation state to SSD: {err}");
                        cleanup(&conv_dir, is_new_dir, &written_files);
                        return Ok(());
                    }
                },
                None => {
                    let Some(mut buf) = zeroed(plan.bytes as usize) else {
                        cleanup(&conv_dir, is_new_dir, &written_files);
                        return Ok(());
                    };
                    if let Err(err) = e.slot_save(plan.slot, &mut buf) {
                        cleanup(&conv_dir, is_new_dir, &written_files);
                        return Err(err);
                    }
                    match write_bytes_atomic(&target, &buf) {
                        Ok(sha) => sha,
                        Err(err) => {
                            eprintln!("cannot write conversation state to SSD: {err}");
                            cleanup(&conv_dir, is_new_dir, &written_files);
                            return Ok(());
                        }
                    }
                }
            };
            written_files.push(target);
            new_states.push(DiskState {
                file: file_name,
                pos: plan.pos,
                bytes: plan.bytes,
                sha256: sha,
            });
        }

        // Write index.json LAST via atomic rename.
        let index = DiskIndex {
            version: INDEX_VERSION,
            model: self.model.clone(),
            state_format: self.state_format.clone(),
            used_unix,
            used_seq,
            tokens: tokens.to_vec(),
            parts: new_parts,
            states: new_states,
        };
        if let Err(err) = write_index_atomic(&conv_dir, &index) {
            eprintln!("cannot write conversation index to SSD: {err}");
            cleanup(&conv_dir, is_new_dir, &written_files);
            return Ok(());
        }

        // Remove superseded files (old short last part, old end state) inside `conv_dir`.
        prune_unreferenced(&conv_dir, &index);
        let disk_bytes = dir_size(&conv_dir);
        let keep_new = dir_name.clone();

        if let Some(pos) = self.entries.iter().position(|e| e.dir_name == dir_name) {
            self.entries[pos] = Entry {
                dir_name,
                disk_bytes,
                used_unix,
                used_seq,
                mine: Some(index),
            };
        } else {
            self.entries.push(Entry {
                dir_name,
                disk_bytes,
                used_unix,
                used_seq,
                mine: Some(index),
            });
        }

        // Final safety trim in case exact index.json size nudged total slightly above budget.
        while self.bytes() > self.budget {
            if !self.evict_oldest(protect_dir, Some(keep_new.as_str())) {
                break;
            }
        }
        Ok(())
    }

    /// Loads conversation `id` from disk into `e`, verifying sizes, tokens, and SHA-256 checksums.
    /// Any damaged or mismatched conversation is deleted from disk and returns a non-device error.
    pub fn load<E: Engine + ?Sized>(
        &mut self,
        e: &mut E,
        id: &DiskKeptId,
    ) -> Result<Loaded, EngineError> {
        self.load_with(e, id, || {})
    }

    /// Like [`Self::load`], invoking `before_engine_mut` only after all on-disk files have been read and verified,
    /// immediately before mutating the engine with `kv_load`.
    pub(crate) fn load_with<E: Engine + ?Sized>(
        &mut self,
        e: &mut E,
        id: &DiskKeptId,
        before_engine_mut: impl FnOnce(),
    ) -> Result<Loaded, EngineError> {
        let Some(at) = self
            .entries
            .iter()
            .position(|ent| ent.dir_name == id.dir_name)
        else {
            return Err(EngineError {
                status: Status::Invalid,
                message: "the conversation is no longer on disk".into(),
            });
        };
        let conv_dir = self.dir.join(&id.dir_name);
        let drop_corrupt = |store: &mut Self, at: usize, conv_dir: &Path, msg: String| {
            store.entries.remove(at);
            let _ = fs::remove_dir_all(conv_dir);
            Err(EngineError {
                status: Status::Invalid,
                message: msg,
            })
        };

        let Some(idx) = self.entries[at].mine.clone() else {
            return Err(EngineError {
                status: Status::Invalid,
                message: "conversation does not match this model".into(),
            });
        };
        if id.pos == 0 || id.pos > idx.tokens.len() {
            return drop_corrupt(
                self,
                at,
                &conv_dir,
                format!("invalid snapshot position {}", id.pos),
            );
        }
        let n_parts = id.pos.div_ceil(PART);
        if n_parts > idx.parts.len() {
            return drop_corrupt(
                self,
                at,
                &conv_dir,
                format!("missing KV part {n_parts} of {}", idx.parts.len()),
            );
        }
        let end = idx.tokens.len().min(n_parts * PART);
        // Saved under a larger --ctx than the engine currently holds: skip without deleting valid files.
        if end > e.info().max_seq {
            return Err(EngineError {
                status: Status::Invalid,
                message: format!(
                    "conversation part end {end} exceeds engine context {}",
                    e.info().max_seq
                ),
            });
        }

        // Read and verify expected length and SHA-256 checksum of every needed part BEFORE touching the engine.
        let mut part_bufs: Vec<Vec<u8>> = Vec::with_capacity(n_parts);
        for (i, p) in idx.parts[..n_parts].iter().enumerate() {
            let expected_from = i * PART;
            let expected_to = end.min((i + 1) * PART);
            let expected_bytes = e.kv_bytes(expected_from, expected_to)? as u64;
            if p.from != expected_from
                || p.to != expected_to
                || p.bytes != expected_bytes
                || !is_safe_filename(&p.file)
            {
                return drop_corrupt(self, at, &conv_dir, "corrupt part metadata".into());
            }
            let data = match read_verified(&conv_dir.join(&p.file), p.bytes, &p.sha256) {
                Ok(d) => d,
                Err(msg) => return drop_corrupt(self, at, &conv_dir, msg),
            };
            part_bufs.push(data);
        }

        // Select unique states up to `id.pos`, descending, up to `n_snapshot_slots`, and verify each checksum.
        let mut states: Vec<&DiskState> = idx.states.iter().filter(|s| s.pos <= id.pos).collect();
        states.sort_by_key(|s| std::cmp::Reverse(s.pos));
        states.dedup_by_key(|s| s.pos);
        states.truncate(e.info().n_snapshot_slots);
        if states.first().map(|s| s.pos) != Some(id.pos) {
            return drop_corrupt(self, at, &conv_dir, "requested state missing".into());
        }
        let slot_bytes = e.info().slot_bytes as u64;
        let mut state_bufs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(states.len());
        for st in states {
            if st.bytes != slot_bytes || !is_safe_filename(&st.file) {
                return drop_corrupt(self, at, &conv_dir, "state size mismatch".into());
            }
            let data = match read_verified(&conv_dir.join(&st.file), st.bytes, &st.sha256) {
                Ok(d) => d,
                Err(msg) => return drop_corrupt(self, at, &conv_dir, msg),
            };
            state_bufs.push((st.pos, data));
        }

        // Load verified bytes into the engine.
        let kv_parts: Vec<KvPart<'_>> = part_bufs
            .iter()
            .enumerate()
            .map(|(i, data)| KvPart {
                from: i * PART,
                to: end.min((i + 1) * PART),
                data,
            })
            .collect();
        before_engine_mut();
        let tokens = &idx.tokens[..end];
        if let Err(err) = e.kv_load(tokens, &kv_parts) {
            if err.status != Status::Device {
                self.entries.remove(at);
                let _ = fs::remove_dir_all(&conv_dir);
            }
            return Err(err);
        }
        let mut slots = Vec::with_capacity(state_bufs.len());
        for (slot, (pos, data)) in state_bufs.iter().enumerate() {
            if let Err(err) = e.slot_load(slot, *pos, data) {
                if err.status != Status::Device {
                    self.entries.remove(at);
                    let _ = fs::remove_dir_all(&conv_dir);
                }
                return Err(err);
            }
            slots.push((slot, *pos));
        }

        // Bump LRU timestamp on disk (best effort).
        let (used_unix, used_seq) = self.next_stamp();
        self.entries[at].used_unix = used_unix;
        self.entries[at].used_seq = used_seq;
        if let Some(m) = &mut self.entries[at].mine {
            m.used_unix = used_unix;
            m.used_seq = used_seq;
            let _ = write_index_atomic(&conv_dir, m);
        }

        Ok(Loaded {
            tokens: tokens.to_vec(),
            slots,
        })
    }

    fn evict_oldest(&mut self, protect_a: Option<&str>, protect_b: Option<&str>) -> bool {
        let victim = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                Some(e.dir_name.as_str()) != protect_a && Some(e.dir_name.as_str()) != protect_b
            })
            .min_by_key(|(_, e)| (e.used_unix, e.used_seq))
            .map(|(i, _)| i);
        let Some(i) = victim else {
            return false;
        };
        let ent = self.entries.remove(i);
        let _ = fs::remove_dir_all(self.dir.join(&ent.dir_name));
        true
    }
}

/// Lists all kept conversations in `dir` without creating `dir`.
pub fn list_dir(dir: &Path) -> io::Result<StoredSummary> {
    if !dir.exists() {
        return Ok(StoredSummary::default());
    }
    let mut conversations = Vec::new();
    let mut total_bytes = 0u64;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(id) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let bytes = dir_size(&path);
        total_bytes = total_bytes.saturating_add(bytes);
        if let Some(idx) = read_valid_index(&path) {
            conversations.push(StoredConversation {
                id,
                tokens: idx.tokens.len(),
                bytes,
                used_unix: idx.used_unix,
            });
        }
    }
    conversations.sort_by(|a, b| b.used_unix.cmp(&a.used_unix).then_with(|| b.id.cmp(&a.id)));
    Ok(StoredSummary {
        conversations,
        total_bytes,
    })
}

/// Deletes all kept conversations in `dir` without failing if `dir` does not exist.
pub fn clear_dir(dir: &Path) -> io::Result<ClearReport> {
    if !dir.exists() {
        return Ok(ClearReport::default());
    }
    let summary = list_dir(dir)?;
    let removed_count = summary.conversations.len();
    let removed_bytes = dir_size(dir);
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            fs::remove_dir_all(&path)?;
        } else {
            fs::remove_file(&path)?;
        }
    }
    let _ = fs::remove_dir(dir);
    Ok(ClearReport {
        removed_count,
        removed_bytes,
    })
}

// ----------------------------------------------------------------------------- helpers

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn is_safe_filename(name: &str) -> bool {
    if name.is_empty() || name.contains('/') || name.contains('\\') {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn read_valid_index(conv_dir: &Path) -> Option<DiskIndex> {
    let bytes = fs::read(conv_dir.join("index.json")).ok()?;
    let idx: DiskIndex = serde_json::from_slice(&bytes).ok()?;
    if idx.version != INDEX_VERSION || idx.tokens.is_empty() || idx.states.is_empty() {
        return None;
    }
    let expected_parts = idx.tokens.len().div_ceil(PART);
    if idx.parts.len() != expected_parts {
        return None;
    }
    for (i, p) in idx.parts.iter().enumerate() {
        let from = i * PART;
        let to = idx.tokens.len().min((i + 1) * PART);
        if p.from != from || p.to != to || !is_safe_filename(&p.file) {
            return None;
        }
    }
    for st in &idx.states {
        if st.pos == 0 || st.pos > idx.tokens.len() || !is_safe_filename(&st.file) {
            return None;
        }
    }
    Some(idx)
}

fn files_exist_with_sizes(conv_dir: &Path, idx: &DiskIndex) -> bool {
    idx.parts.iter().all(|p| {
        fs::metadata(conv_dir.join(&p.file)).is_ok_and(|m| m.is_file() && m.len() == p.bytes)
    }) && idx.states.iter().all(|s| {
        fs::metadata(conv_dir.join(&s.file)).is_ok_and(|m| m.is_file() && m.len() == s.bytes)
    })
}

fn read_verified(
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> Result<Vec<u8>, String> {
    let data = fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    if data.len() as u64 != expected_bytes {
        return Err(format!(
            "{} length {} != expected {}",
            path.display(),
            data.len(),
            expected_bytes
        ));
    }
    let actual = hex(&Sha256::digest(&data));
    if actual != expected_sha256 {
        return Err(format!("checksum mismatch in {}", path.display()));
    }
    Ok(data)
}

fn write_bytes_atomic(target: &Path, bytes: &[u8]) -> io::Result<String> {
    let parent = target.parent().unwrap_or(Path::new("."));
    let name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = parent.join(format!(".{name}.{}.tmp", std::process::id()));
    let _ = fs::remove_file(&tmp);
    let sha = hex(&Sha256::digest(bytes));
    let res = (|| -> io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, target)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res.map(|()| sha)
}

fn write_index_atomic(conv_dir: &Path, idx: &DiskIndex) -> io::Result<()> {
    let json = serde_json::to_vec(idx).map_err(io::Error::other)?;
    write_bytes_atomic(&conv_dir.join("index.json"), &json)?;
    Ok(())
}

fn clean_tmp_files(dir: &Path) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().ends_with(".tmp") {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn prune_unreferenced(conv_dir: &Path, idx: &DiskIndex) {
    let mut keep: HashSet<&str> = HashSet::new();
    keep.insert("index.json");
    for p in &idx.parts {
        keep.insert(p.file.as_str());
    }
    for s in &idx.states {
        keep.insert(s.file.as_str());
    }
    let Ok(rd) = fs::read_dir(conv_dir) else {
        return;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !keep.contains(name_str.as_ref()) {
            let path = entry.path();
            if path.is_dir() {
                let _ = fs::remove_dir_all(path);
            } else {
                let _ = fs::remove_file(path);
            }
        }
    }
}

fn dir_size(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else { return 0 };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            total = total.saturating_add(dir_size(&path));
        } else if let Ok(m) = entry.metadata() {
            total = total.saturating_add(m.len());
        }
    }
    total
}

// ----------------------------------------------------------------------------- OS disk space & private permissions

fn existing_ancestor(path: &Path) -> PathBuf {
    let mut cur = path.to_path_buf();
    while !cur.exists() {
        if !cur.pop() {
            return PathBuf::from(".");
        }
    }
    cur
}

#[cfg(unix)]
fn os_disk_space(path: &Path) -> Option<DiskSpace> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let target = existing_ancestor(path);
    let c_path = CString::new(target.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c_path` is a valid NUL-terminated path and `stat` is writable.
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    #[allow(clippy::unnecessary_cast)]
    let block = if stat.f_frsize > 0 {
        stat.f_frsize as u64
    } else {
        stat.f_bsize as u64
    };
    #[allow(clippy::unnecessary_cast)]
    Some(DiskSpace {
        free_bytes: (stat.f_bavail as u64).saturating_mul(block),
        total_bytes: (stat.f_blocks as u64).saturating_mul(block),
    })
}

#[cfg(windows)]
fn os_disk_space(path: &Path) -> Option<DiskSpace> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            dir: *const u16,
            free_avail: *mut u64,
            total: *mut u64,
            total_free: *mut u64,
        ) -> i32;
    }

    let target = existing_ancestor(path);
    let wide: Vec<u16> = target
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let (mut free_bytes, mut total_bytes, mut total_free) = (0u64, 0u64, 0u64);
    // SAFETY: `wide` is NUL-terminated UTF-16 and output pointers are valid.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_bytes,
            &mut total_bytes,
            &mut total_free,
        )
    };
    (ok != 0).then_some(DiskSpace {
        free_bytes,
        total_bytes,
    })
}

#[cfg(not(any(unix, windows)))]
fn os_disk_space(_path: &Path) -> Option<DiskSpace> {
    None
}

#[cfg(unix)]
fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    if !dir.exists() {
        if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::DirBuilder::new().mode(0o700).create(dir)?;
    }
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
}

#[cfg(unix)]
pub fn is_dir_private(dir: &Path) -> io::Result<bool> {
    use std::os::unix::fs::PermissionsExt;
    let mode = fs::metadata(dir)?.permissions().mode() & 0o777;
    Ok(mode == 0o700)
}

#[cfg(windows)]
mod win_acl {
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr::null_mut;

    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_USER_CLASS: u32 = 1;
    const SDDL_REVISION_1: u32 = 1;
    const SE_FILE_OBJECT: u32 = 1;
    const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;
    const PROTECTED_DACL_SECURITY_INFORMATION: u32 = 0x8000_0000;

    #[repr(C)]
    struct SidAndAttributes {
        sid: *mut c_void,
        attributes: u32,
    }

    #[repr(C)]
    struct TokenUser {
        user: SidAndAttributes,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn LocalFree(ptr: *mut c_void) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenProcessToken(proc: *mut c_void, access: u32, token: *mut *mut c_void) -> i32;
        fn GetTokenInformation(
            token: *mut c_void,
            class: u32,
            info: *mut c_void,
            len: u32,
            ret_len: *mut u32,
        ) -> i32;
        fn ConvertSidToStringSidW(sid: *mut c_void, out: *mut *mut u16) -> i32;
        fn ConvertStringSidToSidW(string_sid: *const u16, sid: *mut *mut c_void) -> i32;
        fn EqualSid(sid1: *mut c_void, sid2: *mut c_void) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl: *const u16,
            rev: u32,
            sd: *mut *mut c_void,
            sd_size: *mut u32,
        ) -> i32;
        fn GetSecurityDescriptorDacl(
            sd: *mut c_void,
            present: *mut i32,
            dacl: *mut *mut c_void,
            defaulted: *mut i32,
        ) -> i32;
        fn SetNamedSecurityInfoW(
            name: *mut u16,
            obj_type: u32,
            sec_info: u32,
            owner: *mut c_void,
            group: *mut c_void,
            dacl: *mut c_void,
            sacl: *mut c_void,
        ) -> u32;
        fn GetNamedSecurityInfoW(
            name: *const u16,
            obj_type: u32,
            sec_info: u32,
            owner: *mut *mut c_void,
            group: *mut *mut c_void,
            dacl: *mut *mut c_void,
            sacl: *mut *mut c_void,
            sd: *mut *mut c_void,
        ) -> u32;
        fn ConvertSecurityDescriptorToStringSecurityDescriptorW(
            sd: *mut c_void,
            rev: u32,
            sec_info: u32,
            out: *mut *mut u16,
            out_len: *mut u32,
        ) -> i32;
    }

    fn current_user_sid() -> io::Result<String> {
        // SAFETY: aligned buffer sized from `GetTokenInformation` and verified >= `size_of::<TokenUser>()`.
        unsafe {
            let mut token: *mut c_void = null_mut();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut needed = 0u32;
            let _ = GetTokenInformation(token, TOKEN_USER_CLASS, null_mut(), 0, &mut needed);
            if (needed as usize) < size_of::<TokenUser>() {
                let err = io::Error::last_os_error();
                CloseHandle(token);
                return Err(err);
            }
            let words = (needed as usize).div_ceil(size_of::<usize>());
            let mut buf = vec![0usize; words];
            let byte_len = (words * size_of::<usize>()) as u32;
            let ok = GetTokenInformation(
                token,
                TOKEN_USER_CLASS,
                buf.as_mut_ptr().cast(),
                byte_len,
                &mut needed,
            );
            if ok == 0 || (needed as usize) < size_of::<TokenUser>() {
                let err = io::Error::last_os_error();
                CloseHandle(token);
                return Err(err);
            }
            let user = &*(buf.as_ptr().cast::<TokenUser>());
            let mut sid_ptr: *mut u16 = null_mut();
            let conv = ConvertSidToStringSidW(user.user.sid, &mut sid_ptr);
            CloseHandle(token);
            if conv == 0 || sid_ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            let sid = wide_ptr_to_string(sid_ptr);
            LocalFree(sid_ptr.cast());
            Ok(sid)
        }
    }

    /// Resolves an SDDL trustee string (either `S-1-...` or a 2-letter alias such as `LA`/`SY`) and compares it with
    /// `expected_sid` using Win32 `EqualSid`.
    fn trustee_matches_sid(trustee: &str, expected_sid: &str) -> bool {
        if trustee.eq_ignore_ascii_case(expected_sid) {
            return true;
        }
        let t_w: Vec<u16> = trustee.encode_utf16().chain(std::iter::once(0)).collect();
        let e_w: Vec<u16> = expected_sid
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: valid NUL-terminated UTF-16 strings; allocated SIDs freed with `LocalFree`.
        unsafe {
            let (mut t_sid, mut e_sid): (*mut c_void, *mut c_void) = (null_mut(), null_mut());
            let ok_t = ConvertStringSidToSidW(t_w.as_ptr(), &mut t_sid) != 0 && !t_sid.is_null();
            let ok_e = ConvertStringSidToSidW(e_w.as_ptr(), &mut e_sid) != 0 && !e_sid.is_null();
            let eq = ok_t && ok_e && EqualSid(t_sid, e_sid) != 0;
            if !t_sid.is_null() {
                LocalFree(t_sid);
            }
            if !e_sid.is_null() {
                LocalFree(e_sid);
            }
            eq
        }
    }

    unsafe fn wide_ptr_to_string(ptr: *const u16) -> String {
        let mut len = 0usize;
        // SAFETY: caller passes a valid NUL-terminated UTF-16 pointer from Win32.
        unsafe {
            while *ptr.add(len) != 0 {
                len += 1;
            }
            String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
        }
    }

    pub fn set_private_dacl(path: &Path) -> io::Result<()> {
        let sid = current_user_sid()?;
        // Protected DACL granting Full Control (inherited by subfolders and files) exclusively to the current user.
        let sddl = format!("D:P(A;OICI;FA;;;{sid})");
        let sddl_w: Vec<u16> = sddl.encode_utf16().chain(std::iter::once(0)).collect();
        let mut path_w: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

        // SAFETY: valid NUL-terminated UTF-16 strings; `sd` is freed with `LocalFree`.
        unsafe {
            let mut sd: *mut c_void = null_mut();
            if ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl_w.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                null_mut(),
            ) == 0
                || sd.is_null()
            {
                return Err(io::Error::last_os_error());
            }
            let (mut present, mut defaulted) = (0i32, 0i32);
            let mut dacl: *mut c_void = null_mut();
            let got = GetSecurityDescriptorDacl(sd, &mut present, &mut dacl, &mut defaulted);
            if got == 0 || present == 0 || dacl.is_null() {
                let err = io::Error::last_os_error();
                LocalFree(sd);
                return Err(err);
            }
            let rc = SetNamedSecurityInfoW(
                path_w.as_mut_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                dacl,
                null_mut(),
            );
            LocalFree(sd);
            if rc != 0 {
                return Err(io::Error::from_raw_os_error(rc as i32));
            }
            Ok(())
        }
    }

    pub fn is_private_dacl(path: &Path) -> io::Result<bool> {
        let sid = current_user_sid()?;
        let path_w: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: valid NUL-terminated UTF-16 path; handles freed with `LocalFree`.
        let sddl = unsafe {
            let mut sd: *mut c_void = null_mut();
            let rc = GetNamedSecurityInfoW(
                path_w.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                &mut sd,
            );
            if rc != 0 || sd.is_null() {
                return Err(io::Error::from_raw_os_error(rc as i32));
            }
            let mut sddl_ptr: *mut u16 = null_mut();
            let ok = ConvertSecurityDescriptorToStringSecurityDescriptorW(
                sd,
                SDDL_REVISION_1,
                DACL_SECURITY_INFORMATION,
                &mut sddl_ptr,
                null_mut(),
            );
            LocalFree(sd);
            if ok == 0 || sddl_ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            let text = wide_ptr_to_string(sddl_ptr);
            LocalFree(sddl_ptr.cast());
            text
        };
        let Some(rest) = sddl.strip_prefix("D:") else {
            return Ok(false);
        };
        let Some(open) = rest.find('(') else {
            return Ok(false);
        };
        let flags = &rest[..open];
        if !flags.contains('P') {
            return Ok(false);
        }
        let mut aces = 0usize;
        let mut tail = &rest[open..];
        while let Some(after_open) = tail.strip_prefix('(') {
            let Some(close) = after_open.find(')') else {
                return Ok(false);
            };
            let ace = &after_open[..close];
            let fields: Vec<&str> = ace.split(';').collect();
            if fields.len() != 6 || fields[0] != "A" || !trustee_matches_sid(fields[5], &sid) {
                return Ok(false);
            }
            aces += 1;
            tail = &after_open[close + 1..];
        }
        Ok(aces > 0 && tail.is_empty())
    }
}

#[cfg(windows)]
fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    win_acl::set_private_dacl(dir)
}

#[cfg(windows)]
pub fn is_dir_private(dir: &Path) -> io::Result<bool> {
    win_acl::is_private_dacl(dir)
}

#[cfg(not(any(unix, windows)))]
fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    fs::create_dir_all(dir)
}

#[cfg(not(any(unix, windows)))]
pub fn is_dir_private(_dir: &Path) -> io::Result<bool> {
    Ok(true)
}
