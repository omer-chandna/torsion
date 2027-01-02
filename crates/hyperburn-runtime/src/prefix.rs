//! The prefix cache: which snapshot slot a request restores, and which snapshots its prefill takes.
//!
//! The engine keeps recurrent state (linear-attention conv and delta-rule state) as well as a KV
//! cache, and a snapshot saves only the recurrent state of one prefix `[0, pos)`. So a prefix can be
//! reused only by restoring a slot taken exactly at that prefix's end, and only while the engine's
//! KV cache still holds the prefix's tokens (`restore` checks this and fails otherwise). This module
//! is the index over the slots: it records the prefix each slot holds and the tokens the engine's KV
//! cache holds, picks the longest slot that starts a new prompt, and chooses where the new prefill
//! takes snapshots and which slots they overwrite (least recently used first). One more is taken at
//! the end of the reply, for a next prompt that repeats it, unless the engine's decoding leaves other
//! bits than a prefill: what a prompt generates would then depend on what ran before it. The reply
//! does not wait for that one: [`PrefixCache::finish`] takes it.
//!
//! The engine holds one conversation. With [`PrefixCache::with_kept`], one that a request is about to rewrite is copied
//! to RAM first, and one that a prompt goes on with is copied back, so that agents who take turns do not have their
//! whole prompts read each time. Its tokens are then the same as if it had never left the engine.
//!
//! Ported from `Qwen35Model.generate_cached` and `ChatFormat.snap_points` in qwen-coder-kernel
//! (`adakernel/qwen35.py`, `adakernel/serve.py`).
//!
//! The cache assumes every generation on its engine goes through it. A request that bypasses it
//! (a bare [`generate`](crate::generate()) without `reuse`, `greedy_reference`) rewrites the KV cache
//! behind its back: call [`PrefixCache::clear`] afterwards, or the next restore fails in the engine
//! (it refuses, it never restores a wrong prefix).

use std::ops::ControlFlow;
use std::time::Instant;

use hyperburn_sys::engine::{Engine, EngineError, Snap, Status};

use crate::generate::check;
use crate::kept::common;
use crate::kept_files::{DiskKeptId, KeptFiles};
use crate::{Costs, GenOutput, GenRequest, Kept, KeptId, Reuse, RuntimeError, generate_with};

/// A conversation is kept if a request is about to rewrite so many of its tokens: all behind the state it goes on from,
/// whether the new ones are the same or not. Less is read again in no time.
const WORTH_KEEPING: usize = 1024;
/// A kept conversation is loaded if that saves reading so many tokens.
const WORTH_LOADING: usize = 512;

/// Positions in a chat prompt, each an `<|im_start|>`, whose prefix a follow-up request is likely to
/// share:
/// - the end of the system prompt (tools and instructions do not change within a session), which is the
///   first message after all leading system messages: Qwen4's template emits two system messages (tools
///   and instructions);
/// - the first reply after the last real user message: when the next user message arrives, the
///   template re-renders the replies after it without their (empty) think block, so snapshots
///   after that point stop matching;
/// - the start of the generation prompt, for the next step of a tool loop.
///
/// Ported from `ChatFormat.snap_points` in `serve.py`. That one decodes the tokens after an
/// `<|im_start|>` and tests the text; the tokenizer is not available here, so this matches token
/// ids. `system` is the ids of `system`, `user` those of `user`, and `tool_user` those of
/// `user\n<tool_response>`. A message is a real user message when the ids after its `<|im_start|>`
/// (the same 4-id window the source decodes) start with `user` and do not start with `tool_user`.
/// Get these sequences by encoding those strings with the model's tokenizer; they must tokenize the
/// same way inside a rendered prompt (the pre-tokenizer splits at the role word and newline, so
/// they do).
///
/// Qwen4 renders a tool result as its own `<|im_start|>tool` message. It does not start with `user`,
/// so it is never a real user message and needs no `tool_user` entry (pass any sequence).
///
/// The positions are sorted and distinct, and each is the index of an `<|im_start|>`.
pub fn snap_points(
    ids: &[i32],
    im_start: i32,
    system: &[i32],
    user: &[i32],
    tool_user: &[i32],
) -> Vec<usize> {
    let starts: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t == im_start)
        .map(|(i, _)| i)
        .collect();
    let is_system =
        |i: usize| !system.is_empty() && ids[i + 1..ids.len().min(i + 5)].starts_with(system);
    let is_user = |i: usize| {
        let head = &ids[i + 1..ids.len().min(i + 5)];
        head.starts_with(user) && !head.starts_with(tool_user)
    };
    let mut pts = Vec::new();
    if starts.len() >= 2 {
        let after_system = if is_system(starts[0]) {
            starts.iter().copied().find(|&i| !is_system(i))
        } else {
            None
        };
        pts.push(after_system.unwrap_or(starts[1]));
    }
    let before_last = starts.len().saturating_sub(1);
    let last_user = starts[..before_last].iter().rposition(|&i| is_user(i));
    if let Some(j) = last_user {
        pts.push(starts[j + 1]);
    }
    if let Some(&last) = starts.last() {
        pts.push(last);
    }
    pts.sort_unstable();
    pts.dedup();
    pts
}

/// The index over an engine's snapshot slots. See the module docs.
#[derive(Debug, Clone)]
pub struct PrefixCache {
    /// The prefix each slot holds, `None` when it holds nothing (or must not be trusted).
    slots: Vec<Option<Vec<i32>>>,
    /// Whether each slot was filled at the end of a reply, and not at a point inside a prompt.
    at_end: Vec<bool>,
    /// When each slot was last restored or filled (a tick of `clock`); the least is evicted first.
    used: Vec<u64>,
    clock: u64,
    /// Tokens the engine's KV cache is known to hold from position 0 (it may hold more).
    kv: Vec<i32>,
    /// The snapshot at the end of the last reply, until it is taken: its slot and the prefix it will hold.
    pending: Option<(usize, Vec<i32>)>,
    /// The last snapshot point of the last prompt, whether it got a slot or not: where its reply begins.
    asked: Option<usize>,
    /// What the engine's rounds cost, for the next request to start from.
    costs: Costs,
    /// The conversations that are not in the engine (RAM).
    kept: Option<Kept>,
    /// Opt-in conversations persisted on the SSD.
    kept_files: Option<KeptFiles>,
}

/// A generation through the cache.
#[derive(Debug, Clone, PartialEq)]
pub struct CachedGen {
    pub out: GenOutput,
    /// Prompt tokens the restored slot already covered (0 for a fresh prefill).
    pub cached_tokens: usize,
    /// How much of `out.prompt_ms` went into keeping the last conversation and loading this one.
    pub keep_ms: f64,
}

impl PrefixCache {
    /// A cache over `n_slots` engine slots (`ModelInfo::n_snapshot_slots`), all empty.
    pub fn new(n_slots: usize) -> Self {
        Self {
            slots: vec![None; n_slots],
            at_end: vec![false; n_slots],
            used: vec![0; n_slots],
            clock: 0,
            kv: Vec::new(),
            pending: None,
            asked: None,
            costs: Costs::default(),
            kept: None,
            kept_files: None,
        }
    }

    /// Keeps conversations that leave the engine in `kept`. Only for an engine that hands out its state (see
    /// [`ModelInfo::state_format`](hyperburn_sys::engine::ModelInfo::state_format)); nothing is kept of another.
    pub fn with_kept(mut self, kept: Kept) -> Self {
        self.kept = Some(kept);
        self
    }

    /// Persists conversations that leave the engine (or on unload) in `kept_files`. Off when `budget == 0`.
    pub fn with_kept_files(mut self, kept_files: KeptFiles) -> Self {
        self.kept_files = Some(kept_files);
        self
    }

    /// The conversations kept in RAM, for tests and logs.
    pub fn kept(&self) -> Option<&Kept> {
        self.kept.as_ref()
    }

    /// The conversations kept on disk, for tests and logs.
    pub fn kept_files(&self) -> Option<&KeptFiles> {
        self.kept_files.as_ref()
    }

    /// Saves the engine's current conversation to the SSD store before an unload (idle timeout, model swap, or
    /// shutdown). Does nothing when SSD storage is off or the engine holds less than [`WORTH_KEEPING`] tokens.
    pub fn save_current<E: Engine + ?Sized>(&mut self, e: &mut E) -> Result<(), EngineError> {
        if e.info().state_format.is_empty()
            || !self.kept_files.as_ref().is_some_and(KeptFiles::is_active)
        {
            return Ok(());
        }
        if let Err(err) = self.finish(e) {
            if err.status == Status::Device {
                return Err(err);
            }
            eprintln!("cannot keep the state at the end of the last reply: {err}");
        }
        let Some((end, states)) = self.save_states() else {
            return Ok(());
        };
        if end < WORTH_KEEPING {
            return Ok(());
        }
        let mut kept_files = self.kept_files.take().expect("checked active");
        let res = kept_files.save(e, self.kept.as_ref(), &self.kv[..end], &states, None);
        self.kept_files = Some(kept_files);
        match res {
            Err(err) if err.status == Status::Device => Err(err),
            Err(err) => {
                eprintln!("cannot save the conversation on unload: {err}");
                Ok(())
            }
            Ok(()) => Ok(()),
        }
    }

    /// Forgets every prefix in the engine: it was recreated, or something else ran on it. The kept conversations stay,
    /// as any engine with the same model and the same [`state_format`](hyperburn_sys::engine::ModelInfo::state_format)
    /// can go on with them. Another model needs a new cache.
    pub fn clear(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = None);
        self.kv.clear();
        self.pending = None;
        self.asked = None;
    }

    /// Length of the prefix each slot holds (`None` for an empty slot), for tests and logs.
    pub fn slot_lens(&self) -> Vec<Option<usize>> {
        self.slots
            .iter()
            .map(|s| s.as_ref().map(Vec::len))
            .collect()
    }

    /// Slot `i` holds a prefix the engine can still restore: the KV cache still starts with it.
    fn valid(&self, i: usize) -> bool {
        self.slots[i]
            .as_ref()
            .is_some_and(|s| self.kv.starts_with(s))
    }

    /// The valid slot with the longest prefix that starts `ids` and leaves at least one token to read, and its length.
    fn longest(&self, ids: &[i32]) -> Option<(usize, usize)> {
        let mut best = None;
        let mut start = 0;
        for (i, slot) in self.slots.iter().enumerate() {
            let Some(s) = slot else { continue };
            if s.len() >= ids.len() || s.len() <= start || !self.valid(i) || !ids.starts_with(s) {
                continue;
            }
            best = Some((i, s.len()));
            start = s.len();
        }
        best
    }

    /// The valid slots to save for the conversation currently in the engine: its end position and the `(slot, pos)`
    /// list (newest state, plus the first state after the system prompt if `>= WORTH_LOADING`).
    fn save_states(&self) -> Option<(usize, Vec<(usize, usize)>)> {
        let mut slots: Vec<(usize, usize)> = (0..self.slots.len())
            .filter(|&i| self.valid(i))
            .filter_map(|i| Some((i, self.slots[i].as_ref()?.len())))
            .collect();
        slots.sort_by_key(|(_, pos)| *pos);
        let &(last, end) = slots.last()?;
        let first = slots[0];
        let mut states = vec![(last, end)];
        if first.1 < end && first.1 >= WORTH_LOADING {
            states.push(first);
        }
        Some((end, states))
    }

    /// Puts a kept conversation into the engine if `ids` goes on with it, and before that keeps the one in the
    /// engine if this request is about to rewrite it. Only a device error is one for the request: after any other
    /// the prompt is read from what the engine still holds.
    fn switch<E: Engine + ?Sized>(&mut self, e: &mut E, ids: &[i32]) -> Result<(), EngineError> {
        if e.info().state_format.is_empty() {
            return Ok(());
        }
        let mut kept = self.kept.take();
        let mut kept_files = self.kept_files.take();
        let held = self.longest(ids).map_or(0, |(_, len)| len);
        let max_seq = e.info().max_seq;

        enum Next {
            Ram(KeptId),
            Disk(DiskKeptId),
        }

        let ram_best = kept
            .as_ref()
            .filter(|k| k.is_active())
            .and_then(|k| k.best(ids))
            .filter(|(_, pos)| *pos >= held + WORTH_LOADING);
        let disk_best = kept_files
            .as_ref()
            .filter(|k| k.is_active())
            .and_then(|k| k.best(ids, max_seq))
            .filter(|(_, pos)| *pos >= held + WORTH_LOADING);

        // Prefer whichever store has the longer match, breaking ties in favor of RAM.
        let next = match (&ram_best, &disk_best) {
            (Some((rid, rpos)), Some((did, dpos))) => {
                if dpos > rpos {
                    Some(Next::Disk(did.clone()))
                } else {
                    Some(Next::Ram(*rid))
                }
            }
            (Some((rid, _)), None) => Some(Next::Ram(*rid)),
            (None, Some((did, _))) => Some(Next::Disk(did.clone())),
            (None, None) => None,
        };

        // Protect both candidate stores from eviction while saving the outgoing conversation.
        let next_ram = ram_best.map(|(id, _)| id);
        let next_disk = disk_best.as_ref().map(|(id, _)| id.dir_name.as_str());

        let mut done = self.keep(
            kept.as_mut(),
            kept_files.as_mut(),
            e,
            ids,
            held,
            next.is_some(),
            next_ram,
            next_disk,
        );
        if let Err(err) = &done
            && err.status != Status::Device
        {
            eprintln!("cannot keep the last conversation: {err}");
            done = Ok(());
        }
        if let (Ok(()), Some(which)) = (&done, next) {
            match which {
                Next::Ram(id) => {
                    self.clear();
                    match kept.as_mut().expect("ram").load(e, id) {
                        Ok(loaded) => self.apply_loaded(loaded),
                        Err(err) if err.status == Status::Device => done = Err(err),
                        Err(err) => eprintln!("cannot go on with a kept conversation: {err}"),
                    }
                }
                Next::Disk(id) => {
                    let mut touched_engine = false;
                    let res = kept_files.as_mut().expect("disk").load_with(e, &id, || {
                        touched_engine = true;
                        self.clear();
                    });
                    match res {
                        Ok(loaded) => self.apply_loaded(loaded),
                        Err(err) if err.status == Status::Device => done = Err(err),
                        Err(err) => {
                            eprintln!("cannot go on with a kept conversation from SSD: {err}");
                            // Fall back to RAM if it also matched this prompt.
                            if let Some((rid, _)) = ram_best {
                                self.clear();
                                match kept.as_mut().expect("ram").load(e, rid) {
                                    Ok(loaded) => self.apply_loaded(loaded),
                                    Err(err) if err.status == Status::Device => done = Err(err),
                                    Err(err) => {
                                        eprintln!("cannot go on with a kept conversation: {err}")
                                    }
                                }
                            } else if touched_engine {
                                // Engine was cleared when `kv_load`/`slot_load` failed mid-load.
                                self.clear();
                            }
                        }
                    }
                }
            }
        }
        self.kept = kept;
        self.kept_files = kept_files;
        done
    }

    fn apply_loaded(&mut self, loaded: crate::kept::Loaded) {
        self.kv = loaded.tokens;
        for (slot, pos) in loaded.slots {
            self.fill(slot, self.kv[..pos].to_vec(), false);
        }
    }

    /// Keeps the conversation the engine holds, as far as a state can bring it back, if the prompt `ids` is about to
    /// rewrite enough of it: with the state at its end, and the one that other conversations may share, which is the
    /// first one: after the system prompt.
    #[allow(clippy::too_many_arguments)]
    fn keep<E: Engine + ?Sized>(
        &self,
        mut kept: Option<&mut Kept>,
        kept_files: Option<&mut KeptFiles>,
        e: &mut E,
        ids: &[i32],
        held: usize,
        loading_other: bool,
        next_ram: Option<KeptId>,
        next_disk: Option<&str>,
    ) -> Result<(), EngineError> {
        let Some((end, states)) = self.save_states() else {
            return Ok(());
        };
        // What survives in the engine is what `plan` can actually restore (`held`, strictly shorter than `ids`), or
        // nothing if another conversation is about to be loaded.
        let left = if !loading_other { held } else { 0 };
        if end.saturating_sub(left) < WORTH_KEEPING {
            return Ok(());
        }
        // A prompt that repeats the last one goes on with the same conversation. It has dropped or rewritten the
        // reply, which will not come back, and would push out conversations that do.
        let shared = common(&self.kv, ids);
        if !loading_other && self.asked.is_some_and(|pos| shared >= pos) {
            return Ok(());
        }
        let tokens = &self.kv[..end];
        if let Some(ram) = kept.as_deref_mut()
            && ram.is_active()
            && let Err(err) = ram.save(e, tokens, &states, next_ram)
        {
            if err.status == Status::Device {
                return Err(err);
            }
            eprintln!("cannot keep the last conversation in RAM: {err}");
        }
        if let Some(disk) = kept_files
            && disk.is_active()
        {
            disk.save(e, kept.as_deref(), tokens, &states, next_disk)?;
        }
        Ok(())
    }

    /// Plans a prefill of `ids`: the longest valid slot that starts `ids` is restored, and the
    /// `snap_points` (positions inside the prompt, from [`snap_points`]) that no slot holds yet get
    /// a slot each: a free one, else the least recently used. At most one per point; a point at or
    /// before the restored position, or outside `(0, ids.len())`, is skipped.
    ///
    /// The state at the end of the generation gets one of the slots that are left: a free one, else
    /// the restored one if it holds the end of an earlier reply (this one goes on from there), else
    /// the least recently used, else the restored one after all. None if the points need them all.
    /// The slot holds what it held until that state is saved. An end that is still pending from the
    /// last generation is given up: this one's prefill ends the sequence it is the state of.
    ///
    /// Call [`committed`](Self::committed) once the generation succeeded, or [`clear`](Self::clear)
    /// if it failed in the engine. Until then the cache trusts nothing past the restored position:
    /// the prefill rewrites the KV cache from there on, and it overwrites the slots it snapshots
    /// into (the engine drops a target slot itself when the pass starts, so no `drop_slot` is
    /// needed to evict one).
    pub fn plan(&mut self, ids: &[i32], snap_points: &[usize]) -> Reuse {
        let n = ids.len();
        let (best, start) = self
            .longest(ids)
            .map_or((None, 0), |(slot, len)| (Some(slot), len));
        if let Some(i) = best {
            self.clock += 1;
            self.used[i] = self.clock;
        }
        // Whether slot i still holds its prefix after this prefill rewrites positions >= start.
        let survives = |i: usize| {
            self.slots[i].as_ref().is_some_and(|s| {
                self.valid(i) && (s.len() <= start || (s.len() <= n && ids[..s.len()] == s[..]))
            })
        };
        let mut points: Vec<usize> = snap_points
            .iter()
            .copied()
            .filter(|&p| p > 0 && p < n)
            .collect();
        points.sort_unstable();
        points.dedup();
        let holds_at =
            |i: usize, at: usize| survives(i) && self.slots[i].as_ref().map(Vec::len) == Some(at);
        let holds = |at: usize| (0..self.slots.len()).any(|i| holds_at(i, at));
        let mut taken: Vec<usize> = best.into_iter().collect();
        // Slots that already hold a requested point are kept, not saved again.
        for &at in &points {
            taken.extend((0..self.slots.len()).filter(|&i| holds_at(i, at)));
        }
        let free =
            |taken: &[usize]| (0..self.slots.len()).find(|i| !taken.contains(i) && !survives(*i));
        let oldest = |taken: &[usize]| {
            (0..self.slots.len())
                .filter(|i| !taken.contains(i))
                .min_by_key(|&i| self.used[i])
        };
        let mut snaps = Vec::new();
        for &at in &points {
            if at <= start || holds(at) {
                continue;
            }
            let Some(slot) = free(&taken).or_else(|| oldest(&taken)) else {
                break;
            };
            snaps.push(Snap { pos: at, slot });
            taken.push(slot);
        }
        // Once restored, a slot serves later requests only, and those name the points they may share.
        let restored = best.filter(|_| !points.contains(&start));
        let end = free(&taken)
            .or(restored.filter(|&i| self.at_end[i]))
            .or_else(|| oldest(&taken))
            .or(restored);
        // From here on, positions >= start are being rewritten.
        self.pending = None;
        self.kv.truncate(start);
        for s in &snaps {
            self.slots[s.slot] = None;
        }
        Reuse {
            restore: best,
            start,
            snaps,
            end,
        }
    }

    /// The generation planned as `reuse` for `ids` succeeded with `out`: the engine's KV cache holds
    /// `ids` and the reply after it as far as `out.kept` says, and each snapshot's slot holds its
    /// prefix. That at the end is still to be taken: see [`finish`](Self::finish). Do not call it
    /// for a failed generation.
    pub fn committed(&mut self, ids: &[i32], reuse: &Reuse, out: &GenOutput) {
        self.kv.clear();
        self.kv.extend_from_slice(ids);
        for s in &reuse.snaps {
            self.fill(s.slot, ids[..s.pos].to_vec(), false);
        }
        if let (Some(slot), Some(kept)) = (reuse.end, out.kept) {
            self.kv.extend_from_slice(&out.tokens[..kept - ids.len()]);
            self.pending = Some((slot, self.kv.clone()));
        }
    }

    /// Takes the snapshot at the end of the last reply if it is still pending, for a next prompt that
    /// repeats the reply. Call it when the reply is out and before anything else runs on the engine;
    /// otherwise the next [`generate`](Self::generate) does it first.
    ///
    /// The reply stands whether it works or not. After an error the cache is empty, as an engine may
    /// lose its sequence with the snapshot, and a restore would then fail the next request.
    pub fn finish<E: Engine + ?Sized>(&mut self, e: &mut E) -> Result<(), EngineError> {
        let Some((slot, prefix)) = self.pending.take() else {
            return Ok(());
        };
        if let Err(err) = e.snapshot(slot) {
            self.clear();
            return Err(err);
        }
        self.fill(slot, prefix, true);
        Ok(())
    }

    /// Gives up the snapshot at the end of the last reply: no prompt will repeat that reply. Its slot
    /// keeps what it holds.
    pub fn skip_end(&mut self) {
        self.pending = None;
    }

    fn fill(&mut self, slot: usize, prefix: Vec<i32>, at_end: bool) {
        self.clock += 1;
        self.slots[slot] = Some(prefix);
        self.at_end[slot] = at_end;
        self.used[slot] = self.clock;
    }

    /// Runs `req` (whose `reuse` must be `None`) with the cache: plans, generates, and records the
    /// outcome. A request the runtime refuses before touching the engine leaves the cache as it
    /// was; a failure in the engine clears it (the engine forgets its sequence then, and the slots
    /// it was writing may be half written), except for the kept conversations.
    ///
    /// The snapshot at the end of the reply is left to [`finish`](Self::finish). One that is pending from the last
    /// request is taken first, also before a request that is then refused; a device error in it fails this request.
    pub fn generate<E: Engine + ?Sized>(
        &mut self,
        e: &mut E,
        req: &GenRequest,
        snap_points: &[usize],
        on_tokens: &mut dyn FnMut(&[i32]) -> ControlFlow<()>,
    ) -> Result<CachedGen, RuntimeError> {
        if req.reuse.is_some() {
            return Err(RuntimeError::Invalid(
                "a request through the prefix cache plans its own reuse".into(),
            ));
        }
        if self.slots.is_empty() {
            // An engine without snapshot slots (`n_snapshot_slots == 0`): nothing to restore or
            // snapshot, so no snapshot call is ever made.
            let out = generate_with(e, req, &mut self.costs, on_tokens)?;
            return Ok(CachedGen {
                out,
                cached_tokens: 0,
                keep_ms: 0.0,
            });
        }
        match self.finish(e) {
            Err(err) if err.status == Status::Device => return Err(err.into()),
            Err(err) => eprintln!("cannot keep the state at the end of the last reply: {err}"),
            Ok(()) => {}
        }
        check(e.info(), req)?;
        let active = self.kept.as_ref().is_some_and(Kept::is_active)
            || self.kept_files.as_ref().is_some_and(KeptFiles::is_active);
        let keep_ms = if active {
            let changing = Instant::now();
            if let Err(err) = self.switch(e, req.prompt) {
                self.clear();
                return Err(err.into());
            }
            changing.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let mut reuse = self.plan(req.prompt, snap_points);
        if !e.info().decodes_as_prefill {
            reuse.end = None;
        }
        let cached_tokens = reuse.start;
        let planned = GenRequest {
            reuse: Some(reuse.clone()),
            ..*req
        };
        match generate_with(e, &planned, &mut self.costs, on_tokens) {
            Ok(mut out) => {
                self.committed(req.prompt, &reuse, &out);
                // The generation-prompt header (e.g. `<|im_start|>assistant\n<think>`) is a few tokens at the end of
                // the prompt; a point farther back is an earlier boundary (such as the system prompt), not the reply.
                const GEN_HEADER_MAX: usize = 32;
                let header = snap_points
                    .iter()
                    .copied()
                    .filter(|&p| {
                        p > 0 && p < req.prompt.len() && req.prompt.len() - p <= GEN_HEADER_MAX
                    })
                    .max();
                self.asked = Some(header.unwrap_or(req.prompt.len()));
                out.prompt_ms += keep_ms;
                Ok(CachedGen {
                    out,
                    cached_tokens,
                    keep_ms,
                })
            }
            Err(err) => {
                self.clear();
                Err(err)
            }
        }
    }
}
