//! The generation loop: prefill, then speculative rounds until the request is done.
//!
//! Ported from qwen-coder-kernel's `spec_run` (`qwen35_model.cu`, 8461273). The engine runs each
//! round (MTP fill and drafts, the agreement gate, verify); this loop plans it ([`Policy`]),
//! counts the accepted columns, commits them, learns, and reports the new tokens.

use std::ops::ControlFlow;
use std::time::Instant;

use hyperburn_sys::engine::{Engine, RoundKind, RoundOut, Sampling, Snap, Status};

use crate::RuntimeError;
use crate::learned::Costs;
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
    /// Slot for the state at the end of the generation. The generation does not wait for that snapshot: whoever asked
    /// for it takes it afterwards, if [`GenOutput::kept`] says that there is something to keep.
    pub end: Option<usize>,
}

/// One generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GenRequest<'a> {
    pub prompt: &'a [i32],
    /// Most tokens to generate (at least 1). The prompt plus `max_new` must fit in the engine's
    /// `max_seq`.
    pub max_new: usize,
    /// Tokens that end the generation. The stop token itself is not part of the output.
    pub stop: &'a [i32],
    /// `None`: a fresh prefill of the whole prompt.
    pub reuse: Option<Reuse>,
    /// `None`: greedy decoding.
    pub sampling: Option<Sampling>,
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
    /// Rounds without drafts. Steps that were no rounds are not counted anywhere here.
    pub plain_rounds: usize,
    /// Time the engine reported for its rounds, by [`RoundOut`]'s parts. What is left of `decode_ms` is the host's.
    pub first_ms: f64,
    pub chain_ms: f64,
    pub verify_ms: f64,
}

/// A finished generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GenOutput {
    pub tokens: Vec<i32>,
    pub finish: Finish,
    /// Restore plus prefill, up to the first token. Through a [`PrefixCache`](crate::PrefixCache) also what it took to
    /// change conversations before that.
    pub prompt_ms: f64,
    /// From the first token to the last, `on_tokens` included.
    pub decode_ms: f64,
    pub stats: SpecStats,
    /// How many tokens of prompt + output a snapshot into [`Reuse::end`] holds if it is taken now: all of them after
    /// [`Finish::Stop`] (the stop token is not among them), one less otherwise, as the engine has not read the last
    /// one. `None` if there is none to take: it was not asked for, or nothing was generated.
    pub kept: Option<usize>,
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Checks a request against the engine before anything runs.
pub(crate) fn check(
    info: &hyperburn_sys::engine::ModelInfo,
    req: &GenRequest,
) -> Result<(), RuntimeError> {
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
    if let Some(s) = req.sampling {
        if s.temperature.is_nan() || s.temperature < 0.0 {
            return Err(RuntimeError::Invalid(
                "sampling temperature must be >= 0 and not NaN".into(),
            ));
        }
        if s.top_p.is_nan() || !(0.0..=1.0).contains(&s.top_p) {
            return Err(RuntimeError::Invalid(
                "sampling top_p must be in [0, 1]".into(),
            ));
        }
        if s.top_k < 0 {
            return Err(RuntimeError::Invalid("sampling top_k must be >= 0".into()));
        }
    }
    // An engine without an MTP head can do with `forward`.
    if info.has_mtp && info.max_cols < 2 {
        return Err(RuntimeError::Contract(format!(
            "the engine takes {} columns per round; a draft needs 2",
            info.max_cols
        )));
    }
    Ok(())
}

/// The engine must have used the drafts of `plan`: the plan's, or its MTP plan's after a rejection. Of the MTP head's
/// own drafts there may be fewer: one that cannot be made does not fail the round.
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
    let from_head = plan.kind == RoundKind::Mtp || out.gate_rejected;
    let columns = out.k + 1;
    if out.k > want
        || (out.k < want && !from_head)
        || out.target.len() != columns
        || out.draft.len() != columns
        || out.draft_p.len() != columns
    {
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
/// An engine without an MTP head (`ModelInfo::has_mtp == false`) verifies drafts from prompt lookup
/// only, and decodes with `forward` where there are none to try, or if it refuses rounds.
///
/// With `req.reuse`, the slot (if any) is restored first and the prefill computes the prompt from
/// `start`, taking the snapshots; the prefill is the first engine call after the restore.
///
/// `on_tokens` gets the tokens as they are accepted: first the token after the prompt, then each
/// round's. Returning `Break` stops the generation after that call; the round it reported is
/// already committed, so the engine is ready for the next request.
///
/// Of the last round only the columns up to the last token of the output are committed, so that the engine's sequence
/// then is the start of a prompt that repeats prompt and output. A snapshot taken before the next engine call saves its
/// state for such a prompt (see [`Reuse::end`]).
pub fn generate<E: Engine + ?Sized>(
    e: &mut E,
    req: &GenRequest,
    on_tokens: &mut dyn FnMut(&[i32]) -> ControlFlow<()>,
) -> Result<GenOutput, RuntimeError> {
    generate_with(e, req, &mut Costs::default(), on_tokens)
}

/// [`generate`] that starts from what earlier requests on this engine have learned about the time of its rounds, and
/// adds what this one learns. It changes the speed only.
pub fn generate_with<E: Engine + ?Sized>(
    e: &mut E,
    req: &GenRequest,
    costs: &mut Costs,
    on_tokens: &mut dyn FnMut(&[i32]) -> ControlFlow<()>,
) -> Result<GenOutput, RuntimeError> {
    let sampled = req.sampling.is_some_and(|s| !s.is_greedy());
    let mut policy = Policy::with_costs(e.info(), std::mem::take(costs), sampled);
    let out = decode(e, req, &mut policy, on_tokens);
    *costs = policy.into_costs();
    out
}

/// A plan without drafts for an engine that has no MTP head: a `forward`, reported as a round.
fn step<E: Engine + ?Sized>(e: &mut E, g: i32, pos: usize) -> Result<RoundOut, RuntimeError> {
    let t = Instant::now();
    let target = e.forward(&[g], pos)?;
    if target.len() != 1 {
        return Err(RuntimeError::Contract(format!(
            "forward over one column returned {} tokens",
            target.len()
        )));
    }
    Ok(RoundOut {
        k: 0,
        gate_rejected: false,
        target,
        draft: vec![g],
        draft_p: vec![0.0],
        first_ms: 0.0,
        chain_ms: 0.0,
        verify_ms: ms_since(t) as f32,
    })
}

fn decode<E: Engine + ?Sized>(
    e: &mut E,
    req: &GenRequest,
    policy: &mut Policy,
    on_tokens: &mut dyn FnMut(&[i32]) -> ControlFlow<()>,
) -> Result<GenOutput, RuntimeError> {
    check(e.info(), req)?;
    e.set_sampling(req.sampling)?;
    let has_mtp = e.info().has_mtp;
    let max_k = K_MAX_COLS.min(e.info().max_cols).max(1) - 1;
    let (restore, start, snaps, end) = match &req.reuse {
        Some(r) => (r.restore, r.start, r.snaps.as_slice(), r.end.is_some()),
        None => (None, 0, &[][..], false),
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
    let mut generated = 0; // tokens the rounds produced: every accepted column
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
        while tokens.len() < req.max_new {
            let room = req.max_new - tokens.len() - 1; // drafts that can still be emitted
            let mut plan = policy.plan(&h, room, max_k);
            let mut refused = false;
            let out = if has_mtp || plan.k > 0 {
                match e.round(&plan.round_in(&h)) {
                    // An engine that only steps. The refusal has changed nothing.
                    Err(err) if !has_mtp && err.status == Status::Unsupported => {
                        refused = true;
                        None
                    }
                    out => Some(out?),
                }
            } else {
                None
            };
            if refused {
                policy.no_rounds();
                plan = policy.plan(&h, room, max_k);
            }
            let is_round = out.is_some();
            let out = match out {
                Some(out) => out,
                None => step(e, h[h.len() - 1], h.len() - 1)?,
            };
            check_round(&plan, &out)?;
            let k = out.k;
            let mut n = 1;
            while n <= k && out.draft[n] == out.target[n - 1] {
                n += 1;
            }
            // The rounds never draft past max_new; the bound only guards a broken invariant.
            let take = n.min(req.max_new - tokens.len());
            let new = &out.target[..n];
            let stop_at = new[..take].iter().position(|t| req.stop.contains(t));
            if is_round {
                // Column t chose the stop token, and column t + 1 would feed it.
                e.commit(stop_at.map_or(take, |t| t + 1))?;
            }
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
            if is_round {
                stats.rounds += 1;
                stats.plain_rounds += usize::from(k == 0 && !from_lookup);
                stats.drafted += k;
                stats.accepted += got;
                stats.first_ms += f64::from(out.first_ms);
                stats.chain_ms += f64::from(out.chain_ms);
                stats.verify_ms += f64::from(out.verify_ms);
                generated += n;
            }

            h.extend_from_slice(new);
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
    // After a stop token the engine has read the whole output, else all but its last token.
    let unread = usize::from(finish != Finish::Stop);
    let kept = (end && !tokens.is_empty()).then(|| req.prompt.len() + tokens.len() - unread);

    if stats.drafted > 0 {
        stats.acceptance = stats.accepted as f32 / stats.drafted as f32;
    }
    if stats.rounds > 0 {
        stats.tokens_per_round = generated as f32 / stats.rounds as f32;
        stats.mean_draft = stats.drafted as f32 / stats.rounds as f32;
    }
    Ok(GenOutput {
        tokens,
        finish,
        prompt_ms,
        decode_ms,
        stats,
        kept,
    })
}

/// Plain greedy decoding, one `forward` column at a time: the reference speculative output must
/// equal. A test oracle only; user-facing paths always decode speculatively.
pub fn greedy_reference<E: Engine + ?Sized>(
    e: &mut E,
    prompt: &[i32],
    n: usize,
) -> Result<Vec<i32>, RuntimeError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    e.set_sampling(None)?;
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
