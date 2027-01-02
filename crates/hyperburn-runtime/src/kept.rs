//! The last conversations, kept in ordinary memory: what the engine holds of a conversation is copied out before
//! another one takes its place, and copied back when a prompt goes on with it.
//!
//! A kept conversation is its tokens, what attention keeps of them in parts of [`PART`] positions, and the recurrent
//! state at a few of its positions. Conversations that share a beginning share the parts and states in it. Tokens are
//! compared one by one, never by a hash: the engine does not notice bytes that belong to other tokens.
//!
//! Which conversation to keep, and when one is worth loading, is up to [`PrefixCache`](crate::PrefixCache).

use std::alloc::{Layout, alloc_zeroed};
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use hyperburn_sys::engine::{Engine, EngineError, KvPart, Status};

/// Positions in a part, a multiple of 4 as the engine asks. Only whole parts are shared, and the last one of a
/// conversation is copied again when it has grown: smaller parts share more and copy less, but each waits for the
/// GPU. Saving 10,000 tokens took 38 ms in one part, 40 ms in parts of 1,024 and 48 ms in parts of 256.
pub(crate) const PART: usize = 1024;

/// Bytes that the engine handed out.
pub(crate) type Bytes = Arc<Box<[u8]>>;

/// A kept conversation.
#[derive(Clone)]
struct Conversation {
    id: u64,
    /// When it was last saved or loaded: a tick of [`Kept::clock`].
    used: u64,
    tokens: Arc<[i32]>,
    /// Part `i` is what attention keeps for the positions from `i * PART` on, up to the next part or the end.
    parts: Vec<Bytes>,
    /// The recurrent state after so many of its tokens.
    states: Vec<(usize, Bytes)>,
}

impl Conversation {
    /// The part of these positions, if it has one that ends there too.
    fn part(&self, from: usize, to: usize) -> Option<&Bytes> {
        let i = from / PART;
        let part = self.parts.get(i)?;
        (to == self.tokens.len().min((i + 1) * PART)).then_some(part)
    }

    fn state(&self, pos: usize) -> Option<&Bytes> {
        let (_, state) = self.states.iter().find(|(at, _)| *at == pos)?;
        Some(state)
    }

    fn held(&self) -> impl Iterator<Item = &Bytes> {
        self.parts.iter().chain(self.states.iter().map(|(_, s)| s))
    }
}

/// A position of a kept conversation from which the engine can go on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeptId {
    conversation: u64,
    pos: usize,
}

/// What [`Kept::load`] has put into the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loaded {
    /// The tokens the engine holds now.
    pub tokens: Vec<i32>,
    /// The slots it filled, each with the position its state is after. All others are empty.
    pub slots: Vec<(usize, usize)>,
}

/// The kept conversations. They never take more memory than the budget, and take it only as they come.
#[derive(Clone)]
pub struct Kept {
    budget: u64,
    all: Vec<Conversation>,
    clock: u64,
}

impl fmt::Debug for Kept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (count, bytes) = (self.count(), self.bytes());
        write!(f, "Kept({count} in {bytes} B of {} B)", self.budget)
    }
}

/// How many tokens at the start of `a` and `b` are the same.
pub(crate) fn common(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// The memory of conversations and of `more` that is to go with them, each piece counted once.
fn size<'a>(
    conversations: impl Iterator<Item = &'a Conversation> + Clone,
    more: &'a [Bytes],
) -> u64 {
    let tokens: usize = conversations.clone().map(|k| size_of_val(&*k.tokens)).sum();
    let mut seen = HashSet::new();
    let bytes: usize = conversations
        .flat_map(Conversation::held)
        .chain(more)
        .filter(|b| seen.insert(Arc::as_ptr(b)))
        .map(|b| b.len())
        .sum();
    tokens as u64 + bytes as u64
}

/// Memory of this size or more is touched by [`TOUCHING`] threads before it is used.
const LARGE: usize = 16 << 20;
const TOUCHING: usize = 4;

/// `n` zeroed bytes, or `None` if the system refuses them, where `vec![0; n]` would end the process.
///
/// The system gives out memory at its first use, 4 KiB at a time. For one recurrent state that took 14 ms on Windows,
/// while the copy into it takes 3 ms. Four threads take 3 ms.
pub(crate) fn zeroed(n: usize) -> Option<Box<[u8]>> {
    if n == 0 {
        return Some(Box::default());
    }
    let layout = Layout::array::<u8>(n).ok()?;
    // SAFETY: the layout has a size, and the pointer, if it is one, is to `n` initialized bytes from the global
    // allocator with the layout that a box of them has.
    let mut bytes = unsafe {
        let p = alloc_zeroed(layout);
        (!p.is_null()).then(|| Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)))
    }?;
    if n >= LARGE {
        let touch = |share: &mut [u8]| {
            for page in share.chunks_mut(4096) {
                *std::hint::black_box(&mut page[0]) = 0;
            }
        };
        std::thread::scope(|s| {
            let mut shares = bytes.chunks_mut(n.div_ceil(TOUCHING));
            let first = shares.next();
            for share in shares {
                // Without the thread, the copy into the memory does it.
                let _ = std::thread::Builder::new().spawn_scoped(s, || touch(share));
            }
            if let Some(share) = first {
                touch(share);
            }
        });
    }
    Some(bytes)
}

/// `n` bytes that `fill` writes, or `None` if there is no memory for them.
fn filled(
    n: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<(), EngineError>,
) -> Result<Option<Bytes>, EngineError> {
    let Some(mut bytes) = zeroed(n) else {
        return Ok(None);
    };
    fill(&mut bytes)?;
    Ok(Some(Arc::new(bytes)))
}

impl Kept {
    /// Room for conversations of `budget` bytes together. 0 keeps none.
    pub fn new(budget: u64) -> Self {
        Self {
            budget,
            all: Vec::new(),
            clock: 0,
        }
    }

    /// How many conversations are kept.
    pub fn count(&self) -> usize {
        self.all.len()
    }

    /// The memory they take.
    pub fn bytes(&self) -> u64 {
        size(self.all.iter(), &[])
    }

    /// Whether any conversation can be saved or loaded.
    pub(crate) fn is_active(&self) -> bool {
        self.budget > 0 || !self.all.is_empty()
    }

    /// Cached bytes of part `[from, to)` if any kept conversation matches `tokens[..to]`.
    pub(crate) fn cached_part(&self, tokens: &[i32], from: usize, to: usize) -> Option<Bytes> {
        self.all
            .iter()
            .filter(|k| common(&k.tokens, tokens) >= to)
            .find_map(|k| k.part(from, to).cloned())
    }

    /// Cached bytes of recurrent state at `pos` if any kept conversation matches `tokens[..pos]`.
    pub(crate) fn cached_state(&self, tokens: &[i32], pos: usize) -> Option<Bytes> {
        self.all
            .iter()
            .filter(|k| common(&k.tokens, tokens) >= pos)
            .find_map(|k| k.state(pos).cloned())
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Keeps `tokens`, which the engine holds, with the states in `slots`: each a slot and the position it was taken
    /// at. What is kept of it already, or of another one with the same beginning, is not copied again. It takes the
    /// place of its older self, and then of those used longest ago, but never of `next`.
    ///
    /// Not kept, without an error: one that does not fit the budget, for which no other is given up, and one that the
    /// system has no memory for. After an error it is not kept either.
    pub fn save<E: Engine + ?Sized>(
        &mut self,
        e: &mut E,
        tokens: &[i32],
        slots: &[(usize, usize)],
        next: Option<KeptId>,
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
        // What there is of it, and the size of what there is not.
        let shared: Vec<usize> = self.all.iter().map(|k| common(&k.tokens, tokens)).collect();
        let find = |end: usize, get: &dyn Fn(&Conversation) -> Option<Bytes>| {
            let mut with_it = self.all.iter().zip(&shared).filter(|(_, n)| **n >= end);
            with_it.find_map(|(k, _)| get(k))
        };
        let (mut there, mut new) = (Vec::new(), size_of_val(tokens) as u64);
        let mut parts = Vec::new();
        for from in (0..tokens.len()).step_by(PART) {
            let to = tokens.len().min(from + PART);
            let part = find(to, &|k| k.part(from, to).cloned());
            let bytes = e.kv_bytes(from, to)?;
            match &part {
                Some(part) => there.push(part.clone()),
                None => new = new.saturating_add(bytes as u64),
            }
            parts.push((from, to, bytes, part));
        }
        let state_bytes = e.info().slot_bytes;
        let mut states = Vec::new();
        for &(slot, pos) in &unique {
            let state = find(pos, &|k| k.state(pos).cloned());
            match &state {
                Some(state) => there.push(state.clone()),
                None => new = new.saturating_add(state_bytes as u64),
            }
            states.push((slot, pos, state));
        }

        let stays = |k: &Conversation| next.is_some_and(|n| n.conversation == k.id);
        let least = size(self.all.iter().filter(|k| stays(k)), &there);
        if least.saturating_add(new) > self.budget {
            return Ok(());
        }
        self.all
            .retain(|k| stays(k) || !tokens.starts_with(&k.tokens));
        while size(self.all.iter(), &there).saturating_add(new) > self.budget {
            let others = self.all.iter().enumerate().filter(|(_, k)| !stays(k));
            let Some((oldest, _)) = others.min_by_key(|(_, k)| k.used) else {
                return Ok(());
            };
            self.all.remove(oldest);
        }

        let id = self.tick();
        let mut kept = Conversation {
            id,
            used: id,
            tokens: tokens.into(),
            parts: Vec::with_capacity(parts.len()),
            states: Vec::with_capacity(states.len()),
        };
        for (from, to, bytes, part) in parts {
            let part = match part {
                Some(part) => Some(part),
                None => filled(bytes, |dst| e.kv_save(from, to, dst))?,
            };
            let Some(part) = part else { return Ok(()) };
            kept.parts.push(part);
        }
        for (slot, pos, state) in states {
            let state = match state {
                Some(state) => Some(state),
                None => filled(state_bytes, |dst| e.slot_save(slot, dst))?,
            };
            let Some(state) = state else { return Ok(()) };
            kept.states.push((pos, state));
        }
        self.all.push(kept);
        Ok(())
    }

    /// The longest start of `ids`, at least one token short of all, from whose end the engine could go on, and where
    /// that is.
    pub fn best(&self, ids: &[i32]) -> Option<(KeptId, usize)> {
        let found = self.all.iter().flat_map(|k| {
            let end = common(&k.tokens, ids).min(ids.len().saturating_sub(1));
            let states = k.states.iter().map(|(pos, _)| *pos);
            states
                .filter(move |pos| *pos <= end)
                .map(move |pos| (pos, k.used, k.id))
        });
        let (pos, _, conversation) = found.max()?;
        Some((KeptId { conversation, pos }, pos))
    }

    /// Puts a kept conversation into the engine, in place of what it holds: the state at the position of `id`, those
    /// before it as far as there are slots, and the tokens up to there or a little more. One that cannot be loaded is
    /// not kept any longer, and the engine then may hold nothing.
    pub fn load<E: Engine + ?Sized>(
        &mut self,
        e: &mut E,
        id: KeptId,
    ) -> Result<Loaded, EngineError> {
        let used = self.tick();
        let Some(at) = self.all.iter().position(|k| k.id == id.conversation) else {
            return Err(EngineError {
                status: Status::Invalid,
                message: "the conversation is not kept any longer".into(),
            });
        };
        self.all[at].used = used;
        let loaded = self.all[at].put(e, id.pos);
        if loaded.is_err() {
            self.all.remove(at);
        }
        loaded
    }
}

impl Conversation {
    fn put<E: Engine + ?Sized>(&self, e: &mut E, pos: usize) -> Result<Loaded, EngineError> {
        if pos == 0 || pos > self.tokens.len() {
            return Err(EngineError {
                status: Status::Invalid,
                message: format!(
                    "snapshot position {pos} is outside 1..={}",
                    self.tokens.len()
                ),
            });
        }
        let n_parts = pos.div_ceil(PART);
        if n_parts > self.parts.len() {
            return Err(EngineError {
                status: Status::Invalid,
                message: format!("missing KV part {n_parts} of {}", self.parts.len()),
            });
        }
        let end = self.tokens.len().min(n_parts * PART);
        let parts: Vec<KvPart> = self.parts[..n_parts]
            .iter()
            .enumerate()
            .map(|(i, data)| KvPart {
                from: i * PART,
                to: end.min((i + 1) * PART),
                data,
            })
            .collect();
        let tokens = &self.tokens[..end];
        e.kv_load(tokens, &parts)?;
        let mut states: Vec<_> = self.states.iter().filter(|(at, _)| *at <= pos).collect();
        states.sort_by_key(|(at, _)| std::cmp::Reverse(*at));
        let mut slots = Vec::new();
        for (slot, (at, state)) in (0..e.info().n_snapshot_slots).zip(states) {
            e.slot_load(slot, *at, state)?;
            slots.push((slot, *at));
        }
        Ok(Loaded {
            tokens: tokens.to_vec(),
            slots,
        })
    }
}
