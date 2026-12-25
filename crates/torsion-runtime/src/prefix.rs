//! The prefix cache: which snapshot slot a request restores, and which snapshots its prefill takes.
//!
//! The engine keeps recurrent state (linear-attention conv and delta-rule state) as well as a KV
//! cache, and a snapshot saves only the recurrent state of one prefix `[0, pos)`. So a prefix can be
//! reused only by restoring a slot taken exactly at that prefix's end, and only while the engine's
//! KV cache still holds the prefix's tokens (`restore` checks this and fails otherwise). This module
//! is the index over the slots: it records the prefix each slot holds and the tokens the engine's KV
//! cache holds, picks the longest slot that starts a new prompt, and chooses where the new prefill
//! takes snapshots and which slots they overwrite (least recently used first).
//!
//! Ported from `Qwen35Model.generate_cached` and `ChatFormat.snap_points` in qwen-coder-kernel
//! (`adakernel/qwen35.py`, `adakernel/serve.py`).
//!
//! The cache assumes every generation on its engine goes through it. A request that bypasses it
//! (a bare [`generate`](crate::generate()) without `reuse`, `greedy_reference`) rewrites the KV cache
//! behind its back: call [`PrefixCache::clear`] afterwards, or the next restore fails in the engine
//! (it refuses, it never restores a wrong prefix).

use std::ops::ControlFlow;

use torsion_sys::engine::{Engine, Snap};

use crate::{GenOutput, GenRequest, Reuse, RuntimeError, generate};

/// Positions in a chat prompt, each an `<|im_start|>`, whose prefix a follow-up request is likely to
/// share:
/// - the end of the system prompt (tools and instructions do not change within a session);
/// - the first reply after the last real user message: when the next user message arrives, the
///   template re-renders the replies after it without their (empty) think block, so snapshots
///   after that point stop matching;
/// - the start of the generation prompt, for the next step of a tool loop.
///
/// Ported from `ChatFormat.snap_points` in `serve.py`. That one decodes the tokens after an
/// `<|im_start|>` and tests the text; the tokenizer is not available here, so this matches token
/// ids. `user` is the ids of the text `user`, and `tool_user` those of `user\n<tool_response>`. A
/// message is a real user message when the ids after its `<|im_start|>` (the same 4-id window the
/// source decodes) start with `user` and do not start with `tool_user`. Get both sequences by
/// encoding those strings with the model's tokenizer; they must tokenize the same way inside a
/// rendered prompt (the pre-tokenizer splits at `user` and at the newline, so they do).
///
/// Qwen4 renders a tool result as its own `<|im_start|>tool` message. It does not start with `user`,
/// so it is never a real user message and needs no `tool_user` entry (pass any sequence).
///
/// The positions are sorted and distinct, and each is the index of an `<|im_start|>`.
pub fn snap_points(ids: &[i32], im_start: i32, user: &[i32], tool_user: &[i32]) -> Vec<usize> {
    let starts: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t == im_start)
        .map(|(i, _)| i)
        .collect();
    let mut pts = Vec::new();
    if starts.len() >= 2 {
        pts.push(starts[1]);
    }
    let mut last_user = None;
    for (j, &i) in starts
        .iter()
        .enumerate()
        .take(starts.len().saturating_sub(1))
    {
        let head = &ids[i + 1..ids.len().min(i + 5)];
        if head.starts_with(user) && !head.starts_with(tool_user) {
            last_user = Some(j);
        }
    }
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
    /// When each slot was last restored or filled (a tick of `clock`); the least is evicted first.
    used: Vec<u64>,
    clock: u64,
    /// Tokens the engine's KV cache is known to hold from position 0 (it may hold more).
    kv: Vec<i32>,
}

/// A generation through the cache.
#[derive(Debug, Clone, PartialEq)]
pub struct CachedGen {
    pub out: GenOutput,
    /// Prompt tokens the restored slot already covered (0 for a fresh prefill).
    pub cached_tokens: usize,
}

impl PrefixCache {
    /// A cache over `n_slots` engine slots (`ModelInfo::n_snapshot_slots`), all empty.
    pub fn new(n_slots: usize) -> Self {
        Self {
            slots: vec![None; n_slots],
            used: vec![0; n_slots],
            clock: 0,
            kv: Vec::new(),
        }
    }

    /// Forgets everything: the engine was recreated, or something else ran on it.
    pub fn clear(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = None);
        self.kv.clear();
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

    /// Plans a prefill of `ids`: the longest valid slot that starts `ids` is restored, and the
    /// `snap_points` (positions inside the prompt, from [`snap_points`]) that no slot holds yet get
    /// a slot each: a free one, else the least recently used. At most one per point; a point at or
    /// before the restored position, or outside `(0, ids.len())`, is skipped.
    ///
    /// Call [`committed`](Self::committed) once the generation succeeded, or [`clear`](Self::clear)
    /// if it failed in the engine. Until then the cache trusts nothing past the restored position:
    /// the prefill rewrites the KV cache from there on, and it overwrites the slots it snapshots
    /// into (the engine drops a target slot itself when the pass starts, so no `drop_slot` is
    /// needed to evict one).
    pub fn plan(&mut self, ids: &[i32], snap_points: &[usize]) -> Reuse {
        let n = ids.len();
        let mut best = None;
        let mut start = 0;
        for (i, slot) in self.slots.iter().enumerate() {
            let Some(s) = slot else { continue };
            if s.len() >= n || s.len() <= start || !self.valid(i) || ids[..s.len()] != s[..] {
                continue;
            }
            best = Some(i);
            start = s.len();
        }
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
        let mut snaps = Vec::new();
        for &at in &points {
            if at <= start || holds(at) {
                continue;
            }
            let free = (0..self.slots.len()).find(|i| !taken.contains(i) && !survives(*i));
            let target = free.or_else(|| {
                (0..self.slots.len())
                    .filter(|i| !taken.contains(i))
                    .min_by_key(|&i| self.used[i])
            });
            let Some(slot) = target else { break };
            snaps.push(Snap { pos: at, slot });
            taken.push(slot);
        }
        // From here on, positions >= start are being rewritten.
        self.kv.truncate(start);
        for s in &snaps {
            self.slots[s.slot] = None;
        }
        Reuse {
            restore: best,
            start,
            snaps,
        }
    }

    /// The generation planned as `reuse` for `ids` succeeded: the engine's KV cache holds `ids`
    /// and each snapshot's slot holds its prefix. Do not call it for a failed generation.
    pub fn committed(&mut self, ids: &[i32], reuse: &Reuse) {
        self.kv.clear();
        self.kv.extend_from_slice(ids);
        for s in &reuse.snaps {
            self.clock += 1;
            self.slots[s.slot] = Some(ids[..s.pos].to_vec());
            self.used[s.slot] = self.clock;
        }
    }

    /// Runs `req` (whose `reuse` must be `None`) with the cache: plans, generates, and records the
    /// outcome. A request the runtime refuses before touching the engine leaves the cache as it
    /// was; a failure in the engine clears it (the engine forgets its sequence then, and the slots
    /// it was writing may be half written).
    pub fn generate<E: Engine>(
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
            let out = generate(e, req, on_tokens)?;
            return Ok(CachedGen {
                out,
                cached_tokens: 0,
            });
        }
        let before = self.clone();
        let reuse = self.plan(req.prompt, snap_points);
        let cached_tokens = reuse.start;
        let planned = GenRequest {
            reuse: Some(reuse.clone()),
            ..*req
        };
        match generate(e, &planned, on_tokens) {
            Ok(out) => {
                self.committed(req.prompt, &reuse);
                Ok(CachedGen { out, cached_tokens })
            }
            Err(err) => {
                match err {
                    RuntimeError::Invalid(_)
                    | RuntimeError::ContextLength { .. }
                    | RuntimeError::NoMtpHead => *self = before,
                    RuntimeError::Engine(_) | RuntimeError::Contract(_) => self.clear(),
                }
                Err(err)
            }
        }
    }
}
