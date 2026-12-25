//! The generation loop: prefill, then speculative rounds until the request is done.
//!
//! Ported from qwen-coder-kernel's `spec_run` (`qwen35_model.cu`, 8461273). The engine runs each
//! round (MTP fill and drafts, the agreement gate, verify); this loop plans it ([`Policy`]),
//! counts the accepted columns, commits them, learns, and reports the new tokens.

use std::ops::ControlFlow;
use std::time::Instant;

use torsion_sys::engine::{Engine, RoundKind, RoundOut, Snap};

use crate::RuntimeError;
use crate::policy::{K_MAX_COLS, Plan, Policy};

/// Earlier work a request reuses, and the snapshots it takes for later requests.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reuse {
    /// Slot to restore before the prefill; it must hold `prompt[0, start)`.
    pub restore: Option<usize>,
    /// First prompt position the prefill computes: the restored slot's position, or 0 without a
    /// restore.
    pub start: usize,
    /// Snapshots the prefill takes, strictly inside `(start, prompt.len())`, increasing.
    pub snaps: Vec<Snap>,
}

/// One generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenRequest<'a> {
    pub prompt: &'a [i32],
    /// Most tokens to generate (at least 1). The prompt plus `max_new` must fit in the engine's
    /// `max_seq`.
    pub max_new: usize,
    /// Tokens that end the generation. The stop token itself is not part of the output.
    pub stop: &'a [i32],
    /// `None`: a fresh prefill of the whole prompt.
    pub reuse: Option<Reuse>,
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// `max_new` tokens were generated.
    Length,
    /// A stop token came.
    Stop,
    /// `on_tokens` asked to stop.
    Cancelled,
}

/// Speculation counters (qwen-coder-kernel's `ak_q35_spec_stats`, plus the agreement gate's).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpecStats {
    /// Speculative rounds (verify passes).
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// `accepted / drafted`.
    pub acceptance: f32,
    /// Tokens the rounds generated (the prefill's not counted), per round.
    pub tokens_per_round: f32,
    /// Rounds whose drafts came from prompt lookup.
    pub lookup_rounds: usize,
    pub lookup_drafted: usize,
    pub lookup_accepted: usize,
    /// Drafts per round.
    pub mean_draft: f32,
    /// Lookup rounds that ran the agreement gate.
    pub gate_rounds: usize,
    /// Gated rounds whose lookup the MTP head disagreed with (they ran MTP drafts instead).
    pub gate_rejects: usize,
}

/// A finished generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GenOutput {
    pub tokens: Vec<i32>,
    pub finish: Finish,
    /// Restore plus prefill, up to the first token.
    pub prompt_ms: f64,
    /// From the first token to the end, `on_tokens` included.
    pub decode_ms: f64,
    pub stats: SpecStats,
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Checks a request against the engine before anything runs.
fn check(info: &torsion_sys::engine::ModelInfo, req: &GenRequest) -> Result<(), RuntimeError> {
    if req.prompt.is_empty() {
        return Err(RuntimeError::Invalid("the prompt is empty".into()));
    }
    if req.max_new == 0 {
        return Err(RuntimeError::Invalid("max_new must be at least 1".into()));
    }
    if req.prompt.len().saturating_add(req.max_new) > info.max_seq {
        return Err(RuntimeError::ContextLength {
            prompt: req.prompt.len(),
            max_new: req.max_new,
            max_seq: info.max_seq,
        });
    }
    if let Some(r) = &req.reuse {
        if r.start >= req.prompt.len() {
            return Err(RuntimeError::Invalid(format!(
                "reuse starts at {} but the prompt has {} tokens",
                r.start,
                req.prompt.len()
            )));
        }
        // engine.h: a prefill from start > 0 continues a slot the caller has just restored.
        if r.start > 0 && r.restore.is_none() {
            return Err(RuntimeError::Invalid(format!(
                "reuse starts at {} without a slot to restore",
                r.start
            )));
        }
    }
    // An engine without an MTP head (greedy-only, e.g. qwen4exp in M3) decodes with `forward`.
    if info.has_mtp && info.max_cols < 2 {
        return Err(RuntimeError::Contract(format!(
            "the engine takes {} columns per round; a draft needs 2",
            info.max_cols
        )));
    }
    Ok(())
}

/// Drafts the engine must have used for `plan`: the plan's, or its MTP plan after a rejection.
fn check_round(plan: &Plan, out: &RoundOut) -> Result<(), RuntimeError> {
    if out.gate_rejected && plan.kind != RoundKind::LookupGated {
        return Err(RuntimeError::Contract(format!(
            "a {:?} round reported a gate rejection",
            plan.kind
        )));
    }
    let want = if out.gate_rejected {
        plan.k_mtp
    } else {
        plan.k
    };
    if out.k != want || out.target.len() != want + 1 || out.draft.len() != want + 1 {
        return Err(RuntimeError::Contract(format!(
            "a {:?} round of {want} drafts came back with k = {} and {} / {} columns",
            plan.kind,
            out.k,
            out.target.len(),
            out.draft.len()
        )));
    }
    Ok(())
}

/// Generates from `req.prompt` with speculative decoding: the output equals plain greedy decoding.
/// An engine without an MTP head (`ModelInfo::has_mtp == false`) decodes plain greedy instead, one
/// `forward` column per token, with the same stop and streaming behaviour and no speculation
/// statistics.
///
/// With `req.reuse`, the slot (if any) is restored first and the prefill computes the prompt from
/// `start`, taking the snapshots; the prefill is the first engine call after the restore.
///
/// `on_tokens` gets the tokens as they are accepted: first the token after the prompt, then each
/// round's. Returning `Break` stops the generation after that call; the round it reported is
/// already committed, so the engine is ready for the next request.
pub fn generate<E: Engine>(
    e: &mut E,
    req: &GenRequest,
    on_tokens: &mut dyn FnMut(&[i32]) -> ControlFlow<()>,
) -> Result<GenOutput, RuntimeError> {
    check(e.info(), req)?;
    if !e.info().has_mtp {
        return generate_greedy(e, req, on_tokens);
    }
    let max_k = K_MAX_COLS.min(e.info().max_cols) - 1;
    let (restore, start, snaps) = match &req.reuse {
        Some(r) => (r.restore, r.start, r.snaps.as_slice()),
        None => (None, 0, &[][..]),
    };

    let t0 = Instant::now();
    if let Some(slot) = restore {
        e.restore(slot)?;
    }
    let g = e.prefill(req.prompt, start, snaps, false)?.first;
    let prompt_ms = ms_since(t0);

    let t1 = Instant::now();
    let mut stats = SpecStats::default();
    let mut tokens = Vec::with_capacity(req.max_new);
    // h[i]: the token at position i; the last one is g, chosen but not yet fed to the engine.
    let mut h = Vec::with_capacity(req.prompt.len() + req.max_new);
    h.extend_from_slice(req.prompt);
    h.push(g);
    let mut generated = 1; // tokens the engine produced: the prefill's and every accepted column
    let finish = 'run: {
        if req.stop.contains(&g) {
            break 'run Finish::Stop;
        }
        tokens.push(g);
        if on_tokens(&tokens).is_break() {
            break 'run if tokens.len() == req.max_new {
                Finish::Length
            } else {
                Finish::Cancelled
            };
        }
        let mut policy = Policy::new();
        while tokens.len() < req.max_new {
            let room = req.max_new - tokens.len() - 1; // drafts that can still be emitted
            let plan = policy.plan(&h, room, max_k);
            let out = e.round(&plan.round_in(&h))?;
            check_round(&plan, &out)?;
            let k = out.k;
            let mut n = 1;
            while n <= k && out.draft[n] == out.target[n - 1] {
                n += 1;
            }
            e.commit(n)?;
            policy.learn(&plan, &out, n);

            let got = n - 1; // accepted drafts
            let from_lookup = plan.kind != RoundKind::Mtp && !out.gate_rejected;
            if from_lookup {
                stats.lookup_rounds += 1;
                stats.lookup_drafted += k;
                stats.lookup_accepted += got;
            }
            if plan.kind == RoundKind::LookupGated {
                stats.gate_rounds += 1;
                stats.gate_rejects += usize::from(out.gate_rejected);
            }
            stats.rounds += 1;
            stats.drafted += k;
            stats.accepted += got;
            generated += n;

            let new = &out.target[..n];
            h.extend_from_slice(new);
            // The rounds never draft past max_new; the bound only guards a broken invariant.
            let take = n.min(req.max_new - tokens.len());
            let stop_at = new[..take].iter().position(|t| req.stop.contains(t));
            let emit = &new[..stop_at.unwrap_or(take)];
            tokens.extend_from_slice(emit);
            let flow = if emit.is_empty() {
                ControlFlow::Continue(())
            } else {
                on_tokens(emit)
            };
            if stop_at.is_some() {
                break 'run Finish::Stop;
            }
            if flow.is_break() && tokens.len() < req.max_new {
                break 'run Finish::Cancelled;
            }
        }
        Finish::Length
    };
    let decode_ms = ms_since(t1);

    if stats.drafted > 0 {
        stats.acceptance = stats.accepted as f32 / stats.drafted as f32;
    }
    if stats.rounds > 0 {
        stats.tokens_per_round = (generated - 1) as f32 / stats.rounds as f32;
        stats.mean_draft = stats.drafted as f32 / stats.rounds as f32;
    }
    Ok(GenOutput {
        tokens,
        finish,
        prompt_ms,
        decode_ms,
        stats,
    })
}

/// [`generate`] for an engine without an MTP head: prefill, then `forward` one column at a time.
fn generate_greedy<E: Engine>(
    e: &mut E,
    req: &GenRequest,
    on_tokens: &mut dyn FnMut(&[i32]) -> ControlFlow<()>,
) -> Result<GenOutput, RuntimeError> {
    let (restore, start, snaps) = match &req.reuse {
        Some(r) => (r.restore, r.start, r.snaps.as_slice()),
        None => (None, 0, &[][..]),
    };
    let t0 = Instant::now();
    if let Some(slot) = restore {
        e.restore(slot)?;
    }
    let mut g = e.prefill(req.prompt, start, snaps, false)?.first;
    let prompt_ms = ms_since(t0);

    let t1 = Instant::now();
    let mut tokens = Vec::with_capacity(req.max_new);
    let mut pos = req.prompt.len(); // g is chosen for this position, not yet fed
    let finish = loop {
        if req.stop.contains(&g) {
            break Finish::Stop;
        }
        tokens.push(g);
        let flow = on_tokens(&tokens[tokens.len() - 1..]);
        if tokens.len() == req.max_new {
            break Finish::Length;
        }
        if flow.is_break() {
            break Finish::Cancelled;
        }
        let next = e.forward(&[g], pos)?;
        let &[t] = next.as_slice() else {
            return Err(RuntimeError::Contract(format!(
                "forward over one column returned {} tokens",
                next.len()
            )));
        };
        g = t;
        pos += 1;
    };
    Ok(GenOutput {
        tokens,
        finish,
        prompt_ms,
        decode_ms: ms_since(t1),
        stats: SpecStats::default(),
    })
}

/// Plain greedy decoding, one `forward` column at a time: the reference speculative output must
/// equal. A test oracle only; user-facing paths always decode speculatively.
pub fn greedy_reference<E: Engine>(
    e: &mut E,
    prompt: &[i32],
    n: usize,
) -> Result<Vec<i32>, RuntimeError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(n);
    out.push(e.prefill(prompt, 0, &[], false)?.first);
    let mut pos = prompt.len();
    while out.len() < n {
        let last = out[out.len() - 1];
        let next = e.forward(&[last], pos)?;
        let &[t] = next.as_slice() else {
            return Err(RuntimeError::Contract(format!(
                "forward over one column returned {} tokens",
                next.len()
            )));
        };
        out.push(t);
        pos += 1;
    }
    Ok(out)
}
