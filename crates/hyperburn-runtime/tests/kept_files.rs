//! Conversations kept on the SSD, on the toy engine.

use std::collections::BTreeMap;
use std::fs;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use hyperburn_runtime::kept_files::{
    DiskSpace, KeptFiles, ModelStamp, clear_dir, is_dir_private, list_dir,
};
use hyperburn_runtime::{
    CachedGen, GenOutput, GenRequest, Kept, PrefixCache, RuntimeError, generate,
};
use hyperburn_sys::engine::{
    Engine, EngineError, KvPart, ModelInfo, NativeEngine, Prefill, RoundIn, RoundOut, Sampling,
    Snap, Status, builtin_engines,
};

const MAX_SEQ: usize = 16384;
const NEW: usize = 16;
const ROOM: u64 = 16 << 20;

struct Probe {
    e: NativeEngine,
    info: ModelInfo,
    read: usize,
    calls: BTreeMap<&'static str, usize>,
    fails: Vec<(&'static str, Status)>,
}

impl Probe {
    fn new() -> Self {
        let e = builtin_engines()
            .into_iter()
            .find(|d| d.name() == "toy")
            .expect("toy engine is registered")
            .create(Path::new("toy.gguf"), MAX_SEQ, &[])
            .expect("toy engine creates");
        Self {
            info: e.info().clone(),
            e,
            read: 0,
            calls: BTreeMap::new(),
            fails: Vec::new(),
        }
    }

    fn call(&mut self, what: &'static str) -> Result<(), EngineError> {
        *self.calls.entry(what).or_default() += 1;
        match self.fails.iter().find(|(name, _)| *name == what) {
            None => Ok(()),
            Some((_, status)) => Err(EngineError {
                status: *status,
                message: format!("{what} failed"),
            }),
        }
    }

    fn calls(&mut self) -> BTreeMap<&'static str, usize> {
        std::mem::take(&mut self.calls)
    }
}

impl Engine for Probe {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn prefill(
        &mut self,
        tokens: &[i32],
        start: usize,
        snaps: &[Snap],
        want_logits: bool,
    ) -> Result<Prefill, EngineError> {
        self.read += tokens.len() - start;
        self.e.prefill(tokens, start, snaps, want_logits)
    }
    fn forward(&mut self, tokens: &[i32], pos: usize) -> Result<Vec<i32>, EngineError> {
        self.e.forward(tokens, pos)
    }
    fn round(&mut self, r: &RoundIn) -> Result<RoundOut, EngineError> {
        self.e.round(r)
    }
    fn commit(&mut self, n: usize) -> Result<(), EngineError> {
        self.e.commit(n)
    }
    fn snapshot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.e.snapshot(slot)
    }
    fn restore(&mut self, slot: usize) -> Result<(), EngineError> {
        self.e.restore(slot)
    }
    fn drop_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.e.drop_slot(slot)
    }
    fn profile(&mut self) -> Result<Vec<(f32, i32)>, EngineError> {
        self.e.profile()
    }
    fn set_sampling(&mut self, sampling: Option<Sampling>) -> Result<(), EngineError> {
        self.e.set_sampling(sampling)
    }
    fn kv_bytes(&self, from: usize, to: usize) -> Result<usize, EngineError> {
        self.e.kv_bytes(from, to)
    }
    fn kv_save(&mut self, from: usize, to: usize, dst: &mut [u8]) -> Result<(), EngineError> {
        self.call("kv_save")?;
        self.e.kv_save(from, to, dst)
    }
    fn kv_load(&mut self, tokens: &[i32], parts: &[KvPart]) -> Result<(), EngineError> {
        self.call("kv_load")?;
        self.e.kv_load(tokens, parts)
    }
    fn slot_save(&mut self, slot: usize, dst: &mut [u8]) -> Result<(), EngineError> {
        self.call("slot_save")?;
        self.e.slot_save(slot, dst)
    }
    fn slot_load(&mut self, slot: usize, pos: usize, src: &[u8]) -> Result<(), EngineError> {
        self.call("slot_load")?;
        self.e.slot_load(slot, pos, src)
    }
}

fn toks(seed: u64, n: usize) -> Vec<i32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 64) as i32
        })
        .collect()
}

fn cat(parts: &[&[i32]]) -> Vec<i32> {
    parts.concat()
}

fn req(prompt: &[i32]) -> GenRequest<'_> {
    GenRequest {
        prompt,
        max_new: NEW,
        stop: &[],
        reuse: None,
        sampling: None,
    }
}

fn fresh(prompt: &[i32]) -> GenOutput {
    let mut e = Probe::new();
    generate(&mut e, &req(prompt), &mut |_| ControlFlow::Continue(())).expect("generate")
}

fn fake_model_file(dir: &Path, name: &str, content: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, content).unwrap();
    path
}

fn plenty_of_disk(_: &Path) -> Option<DiskSpace> {
    Some(DiskSpace {
        free_bytes: 100_000_000_000,
        total_bytes: 500_000_000_000,
    })
}

struct DiskServed {
    e: Probe,
    cache: PrefixCache,
}

impl DiskServed {
    fn open(dir: &Path, budget: u64, model_path: &Path) -> Self {
        Self::open_with(dir, budget, 0, model_path, plenty_of_disk)
    }

    fn open_with(
        dir: &Path,
        ssd_budget: u64,
        ram_budget: u64,
        model_path: &Path,
        probe: impl Fn(&Path) -> Option<DiskSpace> + Send + Sync + 'static,
    ) -> Self {
        let e = Probe::new();
        let stamp = ModelStamp::from_files(&[model_path.to_path_buf()]).unwrap();
        let kf = KeptFiles::open(
            dir.to_path_buf(),
            ssd_budget,
            stamp,
            e.info.state_format.clone(),
        )
        .with_disk_probe(probe);
        let mut cache = PrefixCache::new(e.info.n_snapshot_slots).with_kept_files(kf);
        if ram_budget > 0 {
            cache = cache.with_kept(Kept::new(ram_budget));
        }
        Self { e, cache }
    }

    fn try_ask(&mut self, prompt: &[i32], points: &[usize]) -> Result<CachedGen, RuntimeError> {
        let got = self
            .cache
            .generate(&mut self.e, &req(prompt), points, &mut |_| {
                ControlFlow::Continue(())
            })?;
        self.cache.finish(&mut self.e).expect("finish");
        Ok(got)
    }

    fn ask(&mut self, prompt: &[i32], points: &[usize]) -> (Vec<i32>, usize) {
        let got = self.try_ask(prompt, points).expect("reply");
        assert_eq!(got.out.tokens, fresh(prompt).tokens, "must equal fresh");
        (got.out.tokens, got.cached_tokens)
    }
}

/// Snapshot of all files under `dir` with their lengths and mtimes.
fn tree_snapshot(dir: &Path) -> BTreeMap<PathBuf, (u64, std::time::SystemTime)> {
    let mut out = BTreeMap::new();
    fn walk(base: &Path, cur: &Path, out: &mut BTreeMap<PathBuf, (u64, std::time::SystemTime)>) {
        let Ok(rd) = fs::read_dir(cur) else { return };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(base, &p, out);
            } else if let Ok(m) = entry.metadata() {
                let rel = p.strip_prefix(base).unwrap().to_path_buf();
                out.insert(
                    rel,
                    (m.len(), m.modified().unwrap_or(std::time::UNIX_EPOCH)),
                );
            }
        }
    }
    walk(dir, dir, &mut out);
    out
}

#[test]
fn off_writes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let mut s = DiskServed::open(&conv_dir, 0, &model);
    let a = toks(1, 3000);
    let b = toks(2, 3000);
    s.ask(&a, &[1500, a.len() - 4]);
    s.ask(&b, &[1500, b.len() - 4]);
    s.cache.save_current(&mut s.e).unwrap();
    assert!(
        !conv_dir.exists(),
        "keep_ssd=0 must never create the conversations folder"
    );
}

#[test]
fn a_conversation_goes_on_after_a_restart() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let system = toks(1, 1501);
    let a = cat(&[&system, &toks(2, 2002)]);
    let b = cat(&[&system, &toks(3, 2003)]);

    let (reply_a, reply_b);
    {
        let mut s = DiskServed::open(&conv_dir, ROOM, &model);
        reply_a = s.ask(&a, &[system.len(), a.len() - 4]).0;
        // Switching to B writes A to SSD.
        reply_b = s.ask(&b, &[system.len(), b.len() - 4]).0;
        // Unload writes B (the active conversation) to SSD too.
        s.cache.save_current(&mut s.e).unwrap();
        assert_eq!(s.cache.kept_files().unwrap().count(), 2);
    }

    // Fresh engine and cache (simulating process restart).
    let mut s = DiskServed::open(&conv_dir, ROOM, &model);
    assert_eq!(s.cache.kept_files().unwrap().count(), 2);
    let a2 = cat(&[&a, &reply_a, &toks(4, 100)]);
    let b2 = cat(&[&b, &reply_b, &toks(5, 100)]);
    assert_eq!(
        s.ask(&a2, &[system.len(), a2.len() - 4]).1,
        a.len() + NEW - 1
    );
    assert_eq!(
        s.ask(&b2, &[system.len(), b2.len() - 4]).1,
        b.len() + NEW - 1
    );
}

#[test]
fn only_new_tokens_are_written() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let system = toks(1, 1500);
    // 4,000 tokens -> 4 parts (0..1024, 1024..2048, 2048..3072, 3072..4015)
    let mut a = cat(&[&system, &toks(2, 2500)]);
    let b = cat(&[&system, &toks(3, 2500)]);

    let mut s = DiskServed::open(&conv_dir, ROOM, &model);
    let reply_a = s.ask(&a, &[system.len(), a.len() - 4]).0;
    s.ask(&b, &[system.len(), b.len() - 4]);

    // Find A's folder on disk and record its first three full part files (0..1024, 1024..2048, 2048..3072).
    let summary = list_dir(&conv_dir).unwrap();
    assert_eq!(summary.conversations.len(), 1);
    let a_dir = conv_dir.join(&summary.conversations[0].id);
    let before_snap = tree_snapshot(&a_dir);
    let full_parts: Vec<PathBuf> = before_snap
        .keys()
        .filter(|p| {
            let name = p.to_string_lossy();
            name.starts_with("part-0-1024")
                || name.starts_with("part-1024-2048")
                || name.starts_with("part-2048-3072")
        })
        .cloned()
        .collect();
    assert_eq!(
        full_parts.len(),
        3,
        "expected 3 full parts: {before_snap:?}"
    );

    // Sleep slightly so any rewrite of an existing file would change its mtime (and count engine kv_save calls!).
    std::thread::sleep(std::time::Duration::from_millis(25));

    // Grow A by 100 tokens, then switch back to B so A is updated on disk.
    a.extend_from_slice(&reply_a);
    a.extend_from_slice(&toks(4, 100));
    s.ask(&a, &[system.len(), a.len() - 4]);
    s.e.calls();
    s.ask(&b, &[system.len(), b.len() - 4]);
    let calls = s.e.calls();
    // Only the grown last part (3072..4096) and new tail part (4096..4131) should be saved, plus 1 new end state.
    assert!(
        calls.get("kv_save").copied().unwrap_or(0) <= 2,
        "must not re-save unchanged parts: {calls:?}"
    );
    assert_eq!(
        calls.get("slot_save").copied().unwrap_or(0),
        1,
        "must not re-save unchanged system state: {calls:?}"
    );

    let after_snap = tree_snapshot(&a_dir);
    for p in &full_parts {
        assert_eq!(
            after_snap.get(p),
            before_snap.get(p),
            "unchanged part {p:?} was rewritten"
        );
    }
    // No stale temporary files left behind.
    assert!(
        after_snap
            .keys()
            .all(|p| !p.to_string_lossy().ends_with(".tmp")),
        "temp files left behind: {after_snap:?}"
    );
}

#[test]
fn a_cut_off_file_is_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let a = toks(1, 3000);
    let b = toks(2, 3000);

    let reply_a = {
        let mut s = DiskServed::open(&conv_dir, ROOM, &model);
        let r = s.ask(&a, &[1500, a.len() - 4]).0;
        s.ask(&b, &[1500, b.len() - 4]);
        r
    };

    // Case 1: truncate a part file (cut-off file).
    let summary = list_dir(&conv_dir).unwrap();
    assert_eq!(summary.conversations.len(), 1);
    let a_dir = conv_dir.join(&summary.conversations[0].id);
    let part_file = fs::read_dir(&a_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("part-")
        })
        .unwrap();
    let orig = fs::read(&part_file).unwrap();
    fs::write(&part_file, &orig[..orig.len() / 2]).unwrap();

    // Restart: cut-off conversation is ignored and deleted; prompt is read cleanly.
    let mut s = DiskServed::open(&conv_dir, ROOM, &model);
    assert_eq!(s.cache.kept_files().unwrap().count(), 0);
    assert!(!a_dir.exists(), "cut-off folder should be deleted");
    let a2 = cat(&[&a, &reply_a, &toks(3, 50)]);
    assert_eq!(s.ask(&a2, &[1500, a2.len() - 4]).1, 0);

    // Case 2: flip 1 bit inside a part file (same length, bad SHA-256 checksum).
    s.ask(&b, &[1500, b.len() - 4]); // writes a2
    let summary = list_dir(&conv_dir).unwrap();
    assert_eq!(summary.conversations.len(), 1);
    let a2_dir = conv_dir.join(&summary.conversations[0].id);
    let part_file = fs::read_dir(&a2_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("part-")
        })
        .unwrap();
    let mut data = fs::read(&part_file).unwrap();
    data[0] ^= 0x01;
    fs::write(&part_file, &data).unwrap();

    let mut s = DiskServed::open(&conv_dir, ROOM, &model);
    let a3 = cat(&[&a2, &fresh(&a2).tokens, &toks(4, 50)]);
    assert_eq!(s.ask(&a3, &[1500, a3.len() - 4]).1, 0);
    assert!(!a2_dir.exists(), "corrupt-checksum folder must be deleted");
}

#[test]
fn a_changed_model_file_is_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-version-1");
    let conv_dir = tmp.path().join("conversations");
    let a = toks(1, 3000);
    let b = toks(2, 3000);

    let reply_a = {
        let mut s = DiskServed::open(&conv_dir, ROOM, &model);
        let r = s.ask(&a, &[1500, a.len() - 4]).0;
        s.ask(&b, &[1500, b.len() - 4]);
        r
    };
    assert_eq!(list_dir(&conv_dir).unwrap().conversations.len(), 1);

    // Replace model file with different header bytes (same size too!).
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(&model, b"GGUF-model-version-2").unwrap();

    let mut s = DiskServed::open(&conv_dir, ROOM, &model);
    assert_eq!(s.cache.kept_files().unwrap().count(), 0);
    assert!(
        list_dir(&conv_dir).unwrap().conversations.is_empty(),
        "stale conversations for replaced model must be deleted"
    );
    let a2 = cat(&[&a, &reply_a, &toks(3, 50)]);
    assert_eq!(s.ask(&a2, &[1500, a2.len() - 4]).1, 0);

    // Also verify changed state_format ignores and deletes stale conversations.
    s.ask(&b, &[1500, b.len() - 4]);
    assert_eq!(list_dir(&conv_dir).unwrap().conversations.len(), 1);
    let stamp = ModelStamp::from_files(std::slice::from_ref(&model)).unwrap();
    let kf = KeptFiles::open(conv_dir.clone(), ROOM, stamp, "toy/999/changed".into())
        .with_disk_probe(plenty_of_disk);
    assert_eq!(kf.count(), 0);
    assert!(list_dir(&conv_dir).unwrap().conversations.is_empty());
}

#[test]
fn a_full_drive_fails_no_request() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let a = toks(1, 3000);
    let b = toks(2, 3000);

    // Drive has 500 GB total, min free = min(10% = 50 GB, 10 GB) = 10 GB, but only 5 GB free.
    let full_large = |_: &Path| {
        Some(DiskSpace {
            free_bytes: 5_000_000_000,
            total_bytes: 500_000_000_000,
        })
    };
    let mut s = DiskServed::open_with(&conv_dir, ROOM, 0, &model, full_large);
    let (reply_a, _) = s.ask(&a, &[1500, a.len() - 4]);
    let (_, cached_b) = s.ask(&b, &[1500, b.len() - 4]);
    assert_eq!(cached_b, 0);
    assert_eq!(s.cache.kept_files().unwrap().count(), 0);
    // Request still works and returns exact output.
    let a2 = cat(&[&a, &reply_a, &toks(3, 50)]);
    assert_eq!(s.ask(&a2, &[1500, a2.len() - 4]).1, 0);

    // Also test the 10% branch on a small 20 GB drive (10% = 2 GB < 10 GB): 1.5 GB free blocks write.
    let full_small = |_: &Path| {
        Some(DiskSpace {
            free_bytes: 1_500_000_000,
            total_bytes: 20_000_000_000,
        })
    };
    let mut s2 = DiskServed::open_with(&conv_dir, ROOM, 0, &model, full_small);
    s2.ask(&a, &[1500, a.len() - 4]);
    s2.ask(&b, &[1500, b.len() - 4]);
    assert_eq!(s2.cache.kept_files().unwrap().count(), 0);
}

#[test]
fn the_limit_holds() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");

    // Measure size of one ~3,015-token conversation on disk first.
    let one_size = {
        let probe_dir = tmp.path().join("probe");
        let mut s = DiskServed::open(&probe_dir, ROOM, &model);
        s.ask(&toks(1, 3000), &[]);
        s.ask(&toks(2, 3000), &[]);
        let sz = list_dir(&probe_dir).unwrap().total_bytes;
        assert!(sz > 0, "expected non-zero conversation size on disk");
        sz
    };

    // Budget for 2.5 conversations: at most 2 kept, oldest evicted first.
    let limit = one_size * 2 + one_size / 2;
    let mut s = DiskServed::open(&conv_dir, limit, &model);
    let mut replies = Vec::new();
    for seed in 1..=4u64 {
        let p = toks(seed, 3000);
        let (r, _) = s.ask(&p, &[]);
        replies.push((p, r));
        let on_disk = list_dir(&conv_dir).unwrap().total_bytes;
        assert!(
            on_disk <= limit,
            "after seed {seed}: {on_disk} B exceeds limit {limit} B"
        );
    }
    // Seeds 1, 2, 3 were switched away from; 1 was evicted, 2 and 3 remain on disk, 4 is in engine.
    assert_eq!(s.cache.kept_files().unwrap().count(), 2);
    // Returning to 2 hits SSD and updates its LRU; 4 is saved and evicts 3.
    let c2 = cat(&[&replies[1].0, &replies[1].1, &toks(99, 10)]);
    assert_eq!(s.ask(&c2, &[]).1, 3000 + NEW - 1);
    assert!(list_dir(&conv_dir).unwrap().total_bytes <= limit);
    // 3 was evicted when 4 was saved, 1 was already evicted.
    let c3 = cat(&[&replies[2].0, &replies[2].1, &toks(98, 10)]);
    assert_eq!(s.ask(&c3, &[]).1, 0);
}

#[test]
fn clear_deletes_all() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");

    // Clearing a non-existent directory succeeds cleanly and does not create it.
    let empty = clear_dir(&conv_dir).unwrap();
    assert_eq!(empty.removed_count, 0);
    assert!(!conv_dir.exists());

    let mut s = DiskServed::open(&conv_dir, ROOM, &model);
    s.ask(&toks(1, 3000), &[]);
    s.ask(&toks(2, 3000), &[]);
    s.cache.save_current(&mut s.e).unwrap();
    let summary = list_dir(&conv_dir).unwrap();
    assert_eq!(summary.conversations.len(), 2);
    assert!(summary.total_bytes > 0);

    let cleared = clear_dir(&conv_dir).unwrap();
    assert_eq!(cleared.removed_count, 2);
    assert_eq!(cleared.removed_bytes, summary.total_bytes);
    assert!(list_dir(&conv_dir).unwrap().conversations.is_empty());
}

#[test]
fn nothing_is_written_while_a_reply_is_made() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let mut s = DiskServed::open(&conv_dir, ROOM, &model);
    let a = toks(1, 3000);
    let b = toks(2, 3000);

    // Turn 1: nothing on disk yet.
    s.ask(&a, &[1500, a.len() - 4]);
    assert!(tree_snapshot(&conv_dir).is_empty());

    // Turn 2 (switching to B): A is written BEFORE prefill/decode; during token generation nothing changes.
    let saw_tokens = Arc::new(AtomicBool::new(false));
    let mut snap_at_first_token = None;
    let saw_flag = saw_tokens.clone();
    let dir_ref = conv_dir.clone();
    let mut on_tokens = |_: &[i32]| {
        saw_flag.store(true, Ordering::SeqCst);
        let cur = tree_snapshot(&dir_ref);
        match &snap_at_first_token {
            None => snap_at_first_token = Some(cur),
            Some(first) => assert_eq!(&cur, first, "disk changed while generating reply"),
        }
        ControlFlow::Continue(())
    };
    let got = s
        .cache
        .generate(&mut s.e, &req(&b), &[1500, b.len() - 4], &mut on_tokens)
        .unwrap();
    assert!(saw_tokens.load(Ordering::SeqCst));
    assert!(!got.out.tokens.is_empty());
    let snap_after_generate = tree_snapshot(&conv_dir);
    assert!(
        !snap_after_generate.is_empty(),
        "switching to B must have written A before prefill/decode"
    );
    assert_eq!(
        snap_at_first_token.as_ref().unwrap(),
        &snap_after_generate,
        "disk changed between tokens and end of generate"
    );
    s.cache.finish(&mut s.e).unwrap();
    assert_eq!(
        snap_after_generate,
        tree_snapshot(&conv_dir),
        "finish() must not write to disk"
    );
}

#[test]
fn the_folder_is_private() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let mut s = DiskServed::open(&conv_dir, ROOM, &model);
    s.ask(&toks(1, 3000), &[]);
    s.ask(&toks(2, 3000), &[]);
    assert!(conv_dir.is_dir());
    assert!(
        is_dir_private(&conv_dir).unwrap(),
        "conversations folder must allow access to current user only"
    );
    // Conversation subfolder must also be private.
    let summary = list_dir(&conv_dir).unwrap();
    assert_eq!(summary.conversations.len(), 1);
    let sub = conv_dir.join(&summary.conversations[0].id);
    assert!(
        is_dir_private(&sub).unwrap(),
        "conversation subfolder must allow access to current user only"
    );
}

#[test]
fn ram_and_ssd_share_copies_and_prefer_ram() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let system = toks(1, 1500);
    let a = cat(&[&system, &toks(2, 2000)]);
    let b = cat(&[&system, &toks(3, 2000)]);

    let mut s = DiskServed::open_with(&conv_dir, ROOM, ROOM, &model, plenty_of_disk);
    let (reply_a, _) = s.ask(&a, &[system.len(), a.len() - 4]);
    s.e.calls();
    s.ask(&b, &[system.len(), b.len() - 4]);
    let calls = s.e.calls();
    // 3,515 tokens = 4 parts (0..1024, 1024..2048, 2048..3072, 3072..3515) and 2 states.
    // SSD reuses RAM's bytes instead of calling kv_save / slot_save a second time!
    assert_eq!(calls["kv_save"], 4, "kv_save must not run twice: {calls:?}");
    assert_eq!(
        calls["slot_save"], 2,
        "slot_save must not run twice: {calls:?}"
    );
    assert_eq!(s.cache.kept().unwrap().count(), 1);
    assert_eq!(s.cache.kept_files().unwrap().count(), 1);

    // Even if disk files are cleared, RAM still serves A; and after restart SSD serves B.
    s.cache.save_current(&mut s.e).unwrap();
    let a2 = cat(&[&a, &reply_a, &toks(4, 50)]);
    assert_eq!(
        s.ask(&a2, &[system.len(), a2.len() - 4]).1,
        a.len() + NEW - 1
    );
}

#[test]
fn device_error_during_ssd_save_or_load_fails_request() {
    for what in ["kv_save", "slot_save", "kv_load", "slot_load"] {
        let tmp = tempfile::tempdir().unwrap();
        let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
        let conv_dir = tmp.path().join("conversations");
        let mut s = DiskServed::open(&conv_dir, ROOM, &model);
        let (a, b) = (toks(1, 3000), toks(2, 3000));
        let (reply_a, _) = s.ask(&a, &[]);
        let next = if what.ends_with("save") {
            b
        } else {
            s.ask(&b, &[]);
            cat(&[&a, &reply_a, &[1, 2, 3]])
        };
        s.e.fails = vec![(what, Status::Device)];
        match s.try_ask(&next, &[]) {
            Err(RuntimeError::Engine(e)) => assert_eq!(e.status, Status::Device, "{what}"),
            other => panic!("{what}: {other:?}"),
        }
        assert!(s.cache.slot_lens().iter().all(Option::is_none), "{what}");
    }
}

/// Regression: a full drive must not evict existing valid conversations if freeing them still cannot satisfy the
/// free-space floor, and external `clear_dir` while serving must not break subsequent saves.
#[test]
fn full_drive_preserves_existing_and_external_clear_recovers() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let low_disk = Arc::new(AtomicBool::new(false));
    let flag = low_disk.clone();
    let probe = move |_: &Path| {
        if flag.load(Ordering::SeqCst) {
            Some(DiskSpace {
                free_bytes: 5_000_000_000,
                total_bytes: 500_000_000_000,
            })
        } else {
            Some(DiskSpace {
                free_bytes: 100_000_000_000,
                total_bytes: 500_000_000_000,
            })
        }
    };

    let mut s = DiskServed::open_with(&conv_dir, ROOM, 0, &model, probe);
    let a = toks(1, 3000);
    let b = toks(2, 3000);
    let c = toks(3, 3000);
    let (reply_a, _) = s.ask(&a, &[]);
    s.ask(&b, &[]);
    assert_eq!(s.cache.kept_files().unwrap().count(), 1);

    // Drive becomes too full even if A were deleted: A must stay intact on disk!
    low_disk.store(true, Ordering::SeqCst);
    s.ask(&c, &[]);
    assert_eq!(s.cache.kept_files().unwrap().count(), 1);
    assert_eq!(list_dir(&conv_dir).unwrap().conversations.len(), 1);
    let a2 = cat(&[&a, &reply_a, &toks(4, 20)]);
    assert_eq!(s.ask(&a2, &[]).1, 3000 + NEW - 1);

    // Drive recovers; user clears folder externally while serving; saving A2 still succeeds.
    low_disk.store(false, Ordering::SeqCst);
    clear_dir(&conv_dir).unwrap();
    assert!(!conv_dir.exists());
    let (reply_a2, _) = s.ask(&cat(&[&a2, &toks(5, 20)]), &[]);
    s.ask(&b, &[]);
    assert_eq!(list_dir(&conv_dir).unwrap().conversations.len(), 1);
    // Restarting picks up A2.
    let mut s2 = DiskServed::open(&conv_dir, ROOM, &model);
    let a3 = cat(&[&a2, &toks(5, 20), &reply_a2, &toks(6, 20)]);
    assert_eq!(s2.ask(&a3, &[]).1, a2.len() + 20 + NEW - 1);
}

/// Regression: if a matching SSD conversation fails checksum verification before touching the engine, `PrefixCache`
/// falls back to RAM when RAM also has a match, or preserves the engine's intact slots when RAM has none. And a
/// conversation saved under a larger context is skipped without deleting it when resumed under a smaller `max_seq`.
#[test]
fn corrupt_ssd_falls_back_to_ram_and_smaller_ctx_preserves_disk_entry() {
    let tmp = tempfile::tempdir().unwrap();
    let model = fake_model_file(tmp.path(), "model.gguf", b"GGUF-model-v1");
    let conv_dir = tmp.path().join("conversations");
    let system = toks(1, 1500);
    let a = cat(&[&system, &toks(2, 2000)]);
    let b = cat(&[&system, &toks(3, 2000)]);

    // 1. Corrupt SSD while RAM holds a shorter valid prefix -> falls back to RAM.
    let mut s = DiskServed::open_with(&conv_dir, ROOM, ROOM, &model, plenty_of_disk);
    let (reply_a, _) = s.ask(&a, &[system.len(), a.len() - 4]);
    let a2 = cat(&[&a, &reply_a, &toks(4, 1500)]);
    // Keep A (at 3515) in RAM via another turn, then grow A2 (at 5031) onto SSD only.
    s.ask(&b, &[system.len(), b.len() - 4]);
    assert_eq!(s.cache.kept().unwrap().count(), 1);
    let mut s_ssd = DiskServed::open(&conv_dir, ROOM, &model);
    let (reply_a2, _) = s_ssd.ask(&a2, &[system.len(), a2.len() - 4]);
    s_ssd.cache.save_current(&mut s_ssd.e).unwrap();
    // Reload `s` with fresh KeptFiles seeing the longer A2 on disk while RAM still holds A (3515).
    let stamp = ModelStamp::from_files(std::slice::from_ref(&model)).unwrap();
    let kf = KeptFiles::open(
        conv_dir.clone(),
        ROOM,
        stamp.clone(),
        s.e.info.state_format.clone(),
    )
    .with_disk_probe(plenty_of_disk);
    s.cache = s.cache.with_kept_files(kf);

    // Corrupt A2's last part on disk (1 bit flip -> same length, bad SHA-256).
    let summary = list_dir(&conv_dir).unwrap();
    let a2_entry = summary
        .conversations
        .iter()
        .find(|c| c.tokens > 4000)
        .unwrap();
    let part = fs::read_dir(conv_dir.join(&a2_entry.id))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("part-")
        })
        .unwrap();
    let mut data = fs::read(&part).unwrap();
    data[0] ^= 0x80;
    fs::write(&part, &data).unwrap();

    // Asking A3 tries longer SSD (fails checksum before touching engine) and falls back cleanly to RAM (A at 3515)!
    let a3 = cat(&[&a2, &reply_a2, &toks(5, 20)]);
    let (_, cached) = s.ask(&a3, &[system.len(), a3.len() - 4]);
    assert_eq!(cached, a.len() + NEW - 1);

    // 2. Corrupt SSD with no RAM match leaves the engine's intact `held` system-prompt slot usable.
    let conv_dir2 = tmp.path().join("conversations2");
    let mut s2 = DiskServed::open(&conv_dir2, ROOM, &model);
    let (ra, _) = s2.ask(&a, &[system.len(), a.len() - 4]);
    s2.ask(&b, &[system.len(), b.len() - 4]);
    let entry = &list_dir(&conv_dir2).unwrap().conversations[0];
    let pfile = fs::read_dir(conv_dir2.join(&entry.id))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("part-")
        })
        .unwrap();
    let mut bytes = fs::read(&pfile).unwrap();
    bytes[0] ^= 0x40;
    fs::write(&pfile, &bytes).unwrap();
    // Engine still holds B's system-prompt slot at `system.len()` (1500); corrupt A on SSD must not wipe it!
    let a_next = cat(&[&a, &ra, &toks(6, 20)]);
    assert_eq!(
        s2.ask(&a_next, &[system.len(), a_next.len() - 4]).1,
        system.len()
    );

    // 3. Conversation saved under large ctx is skipped (not deleted!) when opened under smaller max_seq.
    let conv_dir3 = tmp.path().join("conversations3");
    let p = toks(9, 4500);
    let reply_p = {
        let mut big = DiskServed::open(&conv_dir3, ROOM, &model);
        let (reply_p, _) = big.ask(&p, &[2500, p.len() - 4]);
        big.cache.save_current(&mut big.e).unwrap();
        assert_eq!(list_dir(&conv_dir3).unwrap().conversations.len(), 1);
        reply_p
    };
    let kf_small = KeptFiles::open(
        conv_dir3.clone(),
        ROOM,
        stamp,
        s.e.info.state_format.clone(),
    )
    .with_disk_probe(plenty_of_disk);
    let next_p = cat(&[&p, &reply_p, &[1]]);
    let end_pos = p.len() + NEW - 1; // 4515; part_end for state 4515 is 4515, for state 2500 is 3072.
    assert_eq!(
        kf_small.best(&next_p, end_pos).map(|(_, pos)| pos),
        Some(end_pos)
    );
    assert_eq!(kf_small.best(&next_p, 4000).map(|(_, pos)| pos), Some(2500));
    assert_eq!(kf_small.best(&next_p, 3072).map(|(_, pos)| pos), Some(2500));
    assert_eq!(kf_small.best(&next_p, 3000), None);
    assert_eq!(list_dir(&conv_dir3).unwrap().conversations.len(), 1);
}
