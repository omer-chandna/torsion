//! The suites that drive one engine through [`PrefixCache`], as an agent session does.

use super::{decode_tps, geomean, round, speculation};
use anyhow::{Context, Result, bail};
use hyperburn_runtime::{CachedGen, GenOutput, GenRequest, Kept, PrefixCache};
use hyperburn_sys::engine::Engine;
use serde_json::{Value, json};
use std::ops::ControlFlow;

/// The first prompt of each conversation of the `session` suite, what each later message adds, and what the two
/// conversations that take turns share at the start.
const FIRST_TOKENS: usize = 6144;
const NEW_TOKENS: usize = 150;
const SHARED_TOKENS: usize = 1024;
/// Tokens that may be skipped to make the two conversations differ.
const SESSION_SLACK: usize = 64;
/// The tokens [`session_prompts`] takes: the first prompt, five later messages, and each of the two conversations'
/// own part.
pub(super) const SESSION_TOKENS: usize =
    FIRST_TOKENS + 5 * NEW_TOKENS + 2 * (FIRST_TOKENS - SHARED_TOKENS) + SESSION_SLACK;

/// Cuts `toks` into what [`run_session_suite`] takes: the first conversation's prompt and, in this order, the new
/// tokens of its turns 2 to 4, what follows the shared tokens in A and in B, and A's and B's second messages.
pub(super) fn session_prompts(toks: &[i32]) -> Result<(Vec<i32>, Vec<Vec<i32>>)> {
    if toks.len() < SESSION_TOKENS {
        bail!(
            "the session suite needs {SESSION_TOKENS} tokens, got {}",
            toks.len()
        );
    }
    let mut rest = toks;
    let mut take = |n: usize| {
        let (head, tail) = rest.split_at(n);
        rest = tail;
        head.to_vec()
    };
    let own = FIRST_TOKENS - SHARED_TOKENS;
    let first = take(FIRST_TOKENS);
    let mut deltas = vec![
        take(NEW_TOKENS),
        take(NEW_TOKENS),
        take(NEW_TOKENS),
        take(own),
    ];
    let second = [take(NEW_TOKENS), take(NEW_TOKENS)];
    let skip = rest
        .iter()
        .take(SESSION_SLACK)
        .position(|&t| t != deltas[3][0])
        .context("the two conversations of the session suite would not differ")?;
    deltas.push(rest[skip..skip + own].to_vec());
    deltas.extend(second);
    Ok((first, deltas))
}

/// A conversation as far as it has got.
struct Chat {
    prompt: Vec<i32>,
    reply: Vec<i32>,
    /// Where the snapshot near the end of `prompt` is.
    snap: usize,
}

/// One measured turn: what was generated, and the prompt's length.
type Turn = (CachedGen, usize);

/// Sends a conversation's next message: the prompt is the last one, its reply and `new`. Snapshot points as in
/// [`run_agent_suite`]: near the end of the last prompt and of this one.
fn ask<E: Engine>(
    engine: &mut E,
    cache: &mut PrefixCache,
    before: Option<&Chat>,
    new: &[i32],
    n_reply: usize,
) -> Result<(Chat, Turn)> {
    let prompt = match before {
        Some(c) => [c.prompt.as_slice(), &c.reply, new].concat(),
        None => new.to_vec(),
    };
    let snap = prompt.len().saturating_sub(4).max(1);
    let snaps: Vec<usize> = before.map(|c| c.snap).into_iter().chain([snap]).collect();
    let req = GenRequest {
        prompt: &prompt,
        max_new: n_reply,
        stop: &[],
        reuse: None,
        sampling: None,
    };
    let got = cache.generate(engine, &req, &snaps, &mut |_| ControlFlow::Continue(()))?;
    // Part of no turn's time, as in the server, which sends the reply first.
    cache.finish(engine)?;
    if got.out.tokens.len() < 2 {
        bail!(
            "a session turn produced {} token(s); a speed needs at least 2",
            got.out.tokens.len()
        );
    }
    let n_prompt = prompt.len();
    let chat = Chat {
        reply: got.out.tokens.clone(),
        prompt,
        snap,
    };
    Ok((chat, (got, n_prompt)))
}

pub(super) struct SessionReport {
    pub(super) turns: Vec<Value>,
    /// Mean prompt time of the one conversation's turns 2 to 4.
    pub(super) followup_ms: f64,
    /// Mean prompt time of the second messages of A and B.
    pub(super) switch_ms: f64,
}

impl SessionReport {
    /// What is printed after the turns. repeats: they were made of the built-in text.
    pub(super) fn summary(&self, repeats: bool) -> String {
        let times = format!(
            "session summary: follow-up {:.1} ms | switch {:.1} ms",
            self.followup_ms, self.switch_ms
        );
        if !repeats {
            return times;
        }
        times
            + "\nThe decode speeds above are higher than in real use: this suite's text repeats itself, so more \
               drafts are right. Compare the prompt times."
    }
}

/// Runs the session suite through [`PrefixCache`]: four turns of one conversation that starts with `first`, then
/// two conversations A and B in turn (A, B, A, B) that share the start of `first`. [`session_prompts`] says what
/// `deltas` holds. Each reply is `n_reply` tokens and is part of its conversation's next prompt.
///
/// A conversation that leaves the engine is kept if `keep_ram` bytes have room for it.
///
/// The text repeats itself, so drafts are right more often than in real use and the decode speeds come out too high.
/// Base decisions on the prompt times.
pub(super) fn run_session_suite<E: Engine>(
    engine: &mut E,
    first: &[i32],
    deltas: &[Vec<i32>],
    n_reply: usize,
    reps: u32,
    keep_ram: u64,
) -> Result<SessionReport> {
    const NAMES: [&str; 8] = [
        "turn_1", "turn_2", "turn_3", "turn_4", "a_1", "b_1", "a_2", "b_2",
    ];
    if reps == 0 {
        bail!("session suite requires reps >= 1");
    }
    let [turn2, turn3, turn4, own_a, own_b, a2, b2] = deltas else {
        bail!("session suite takes 7 deltas, got {}", deltas.len());
    };
    let open = |own: &[i32]| -> Result<Vec<i32>> {
        let shared = first
            .len()
            .checked_sub(own.len())
            .context("session suite: a conversation's own part is longer than the first prompt")?;
        Ok([&first[..shared], own].concat())
    };
    let (open_a, open_b) = (open(own_a)?, open(own_b)?);

    let n_slots = engine.info().n_snapshot_slots;
    let mut per_turn: [Vec<Turn>; 8] = Default::default();
    for _ in 0..reps {
        let mut cache = PrefixCache::new(n_slots).with_kept(Kept::new(keep_ram));
        let mut run =
            |before: Option<&Chat>, new: &[i32]| ask(engine, &mut cache, before, new, n_reply);
        let (one, t1) = run(None, first)?;
        let (one, t2) = run(Some(&one), turn2)?;
        let (one, t3) = run(Some(&one), turn3)?;
        let (_, t4) = run(Some(&one), turn4)?;
        let (a, a_1) = run(None, &open_a)?;
        let (b, b_1) = run(None, &open_b)?;
        let (_, a_2) = run(Some(&a), a2)?;
        let (_, b_2) = run(Some(&b), b2)?;
        for (idx, turn) in [t1, t2, t3, t4, a_1, b_1, a_2, b_2].into_iter().enumerate() {
            if let Some((first_run, _)) = per_turn[idx].first()
                && first_run.out.tokens != turn.0.out.tokens
            {
                bail!(
                    "session turn `{}`: two runs generated different tokens",
                    NAMES[idx]
                );
            }
            per_turn[idx].push(turn);
        }
    }

    let mut turns = Vec::with_capacity(NAMES.len());
    let mut best_ms = [0.0f64; 8];
    for (idx, name) in NAMES.iter().enumerate() {
        let runs = &per_turn[idx];
        let (best, prompt_tokens) = runs
            .iter()
            .min_by(|a, b| a.0.out.prompt_ms.total_cmp(&b.0.out.prompt_ms))
            .context("a turn needs at least one run")?;
        let (cached, keep_ms) = (best.cached_tokens, best.keep_ms);
        let best = &best.out;
        let new_tokens = prompt_tokens - cached;
        let tps = decode_tps(best);
        println!(
            "{:8} {:5} tok ({:5} cached, {:5} new) | prompt {:7.1} ms | decode {:6.1} tok/s",
            name, prompt_tokens, cached, new_tokens, best.prompt_ms, tps,
        );
        turns.push(json!({
            "name": name,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached,
            "new_prompt_tokens": new_tokens,
            "prompt_ms": round(best.prompt_ms, 1),
            "prompt_ms_runs": runs.iter().map(|(r, _)| round(r.out.prompt_ms, 1)).collect::<Vec<_>>(),
            "keep_ms": round(keep_ms, 3),
            "decode_tps": round(tps, 2),
            "tokens": best.tokens,
        }));
        best_ms[idx] = best.prompt_ms;
    }
    let mean = |ms: &[f64]| round(ms.iter().sum::<f64>() / ms.len() as f64, 1);
    Ok(SessionReport {
        turns,
        followup_ms: mean(&best_ms[1..4]),
        switch_ms: mean(&best_ms[6..]),
    })
}

pub(super) struct AgentReport {
    pub(super) turns: Vec<Value>,
    pub(super) first_6k_ms: f64,
    pub(super) followup_150_ms: f64,
    pub(super) followup_750_ms: f64,
    pub(super) decode_tps_geomean: f64,
    pub(super) speculation: Option<Value>,
}

/// Runs the 3-turn agent-session suite (`first_6k`, `followup_150`, `followup_750`) through
/// [`PrefixCache`] so follow-ups reuse the prior turn's snapshot and only prefill their new tail.
pub(super) fn run_agent_suite<E: Engine>(
    engine: &mut E,
    first: &[i32],
    delta_150: &[i32],
    delta_750: &[i32],
    n_gen: usize,
    reps: u32,
) -> Result<AgentReport> {
    if reps == 0 {
        bail!("agent suite requires reps >= 1");
    }
    if first.len() < 4 || delta_150.len() < 2 || delta_750.is_empty() {
        bail!("agent suite prompts are too short");
    }
    let snap1 = first.len().saturating_sub(4).max(1);
    let mut turn2 = Vec::with_capacity(snap1 + delta_150.len());
    turn2.extend_from_slice(&first[..snap1]);
    turn2.extend_from_slice(delta_150);
    let snap2 = turn2
        .len()
        .saturating_sub(4)
        .max(snap1 + 1)
        .min(turn2.len() - 1);
    let mut turn3 = Vec::with_capacity(snap2 + delta_750.len());
    turn3.extend_from_slice(&turn2[..snap2]);
    turn3.extend_from_slice(delta_750);

    let turn_specs: [(&str, &[i32], Vec<usize>); 3] = [
        ("first_6k", first, vec![snap1]),
        ("followup_150", &turn2, vec![snap1, snap2]),
        ("followup_750", &turn3, vec![snap1, snap2]),
    ];
    let mut per_turn: [Vec<(GenOutput, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let n_slots = engine.info().n_snapshot_slots;
    for _ in 0..reps {
        let mut cache = PrefixCache::new(n_slots);
        for (idx, (name, prompt, snaps)) in turn_specs.iter().enumerate() {
            let req = GenRequest {
                prompt,
                max_new: n_gen,
                stop: &[],
                reuse: None,
                sampling: None,
            };
            let got = cache.generate(engine, &req, snaps, &mut |_| ControlFlow::Continue(()))?;
            cache.finish(engine)?;
            if got.out.tokens.len() < 2 {
                bail!(
                    "agent turn `{name}` produced {} token(s); a speed needs at least 2",
                    got.out.tokens.len()
                );
            }
            if let Some((first_out, _)) = per_turn[idx].first()
                && first_out.tokens != got.out.tokens
            {
                bail!("agent turn `{name}`: two runs generated different tokens");
            }
            per_turn[idx].push((got.out, got.cached_tokens));
        }
    }

    let mut turns = Vec::with_capacity(3);
    let mut best_runs = Vec::with_capacity(3);
    let mut best_tps = Vec::with_capacity(3);
    let mut best_ms = [0.0f64; 3];
    for (idx, (name, prompt, _)) in turn_specs.iter().enumerate() {
        let runs = &per_turn[idx];
        let (best, cached) = runs
            .iter()
            .min_by(|a, b| a.0.prompt_ms.total_cmp(&b.0.prompt_ms))
            .expect("at least one rep");
        let new_toks = prompt.len().saturating_sub(*cached);
        let tps = decode_tps(best);
        let prefill_tps = new_toks as f64 * 1000.0 / best.prompt_ms.max(1e-6);
        let wall_s = (best.prompt_ms + best.decode_ms) / 1000.0;
        println!(
            "{:14} {:5} tok ({:5} cached, {:4} new) | prompt {:6.1} ms ({:7.1} tok/s) | decode {:6.1} tok/s | wall {:5.1} s",
            name,
            prompt.len(),
            cached,
            new_toks,
            best.prompt_ms,
            prefill_tps,
            tps,
            wall_s,
        );
        turns.push(json!({
            "name": name,
            "prompt_tokens": prompt.len(),
            "cached_tokens": cached,
            "new_prompt_tokens": new_toks,
            "prompt_ms": round(best.prompt_ms, 1),
            "prompt_ms_runs": runs.iter().map(|(r, _)| round(r.prompt_ms, 1)).collect::<Vec<_>>(),
            "prefill_tps": round(prefill_tps, 1),
            "decode_tps": round(tps, 2),
            "wall_s": round(wall_s, 2),
            "tokens": best.tokens,
            "speculation": speculation(std::slice::from_ref(best)),
        }));
        best_ms[idx] = best.prompt_ms;
        best_tps.push(tps);
        best_runs.push(best.clone());
    }
    Ok(AgentReport {
        turns,
        first_6k_ms: round(best_ms[0], 1),
        followup_150_ms: round(best_ms[1], 1),
        followup_750_ms: round(best_ms[2], 1),
        decode_tps_geomean: round(geomean(&best_tps), 2),
        speculation: speculation(&best_runs),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::bench::tests::toy_engine;

    #[test]
    fn agent_suite_reports_prefix_reuse_on_toy_engine() {
        let mut eng = toy_engine(512);
        let first: Vec<i32> = (1..=64).map(|i| i % 29).collect();
        let d150: Vec<i32> = (0..15).map(|i| (i * 3 + 1) % 29).collect();
        let d750: Vec<i32> = (0..45).map(|i| (i * 5 + 2) % 29).collect();
        let rep = run_agent_suite(&mut eng, &first, &d150, &d750, 8, 2).expect("agent suite");
        assert_eq!(rep.turns.len(), 3);
        assert_eq!(rep.turns[0]["name"], "first_6k");
        assert_eq!(rep.turns[0]["cached_tokens"], 0);
        assert_eq!(rep.turns[0]["new_prompt_tokens"], 64);
        assert_eq!(rep.turns[1]["name"], "followup_150");
        assert_eq!(rep.turns[1]["cached_tokens"], 60);
        assert_eq!(rep.turns[1]["new_prompt_tokens"], 15);
        assert_eq!(rep.turns[2]["name"], "followup_750");
        assert_eq!(rep.turns[2]["cached_tokens"], 71);
        assert_eq!(rep.turns[2]["new_prompt_tokens"], 45);
        assert!(rep.decode_tps_geomean > 0.0);
        assert_eq!(rep.turns[0]["prompt_ms_runs"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn session_suite_counts_only_what_follows_the_reply_as_new() {
        let mut eng = toy_engine(512);
        let toks = |start: i32, n: i32| (0..n).map(|i| (i * 3 + start) % 29).collect::<Vec<_>>();
        let first = toks(1, 64);
        // Turns 2 to 4, what follows the shared 16 tokens in A and in B, and their second messages.
        let deltas = [
            toks(2, 15),
            toks(3, 15),
            toks(4, 15),
            toks(5, 48),
            toks(6, 48),
            toks(7, 15),
            toks(8, 15),
        ];
        let (reply, delta) = (8, 15);
        let rep = run_session_suite(&mut eng, &first, &deltas, reply, 2, 0).expect("session suite");

        let field = |key: &str| rep.turns.iter().map(|t| t[key].clone()).collect::<Vec<_>>();
        assert_eq!(
            field("name"),
            [
                "turn_1", "turn_2", "turn_3", "turn_4", "a_1", "b_1", "a_2", "b_2"
            ]
        );
        // Each follow-up restores the state at the end of the last reply, which lacks the reply's last token. A
        // conversation that another one has overwritten starts from nothing.
        let grown = 64 + reply + delta;
        assert_eq!(field("prompt_tokens"), [64, 87, 110, 133, 64, 64, 87, 87]);
        assert_eq!(field("cached_tokens"), [0, 71, 94, 117, 0, 0, 0, 0]);
        let new = 1 + delta;
        assert_eq!(
            field("new_prompt_tokens"),
            [64, new, new, new, 64, 64, grown, grown]
        );
        let ms: Vec<f64> = field("prompt_ms")
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert!((rep.followup_ms - (ms[1] + ms[2] + ms[3]) / 3.0).abs() <= 0.1);
        assert!((rep.switch_ms - (ms[6] + ms[7]) / 2.0).abs() <= 0.1);
        assert_eq!(rep.turns[7]["prompt_ms_runs"].as_array().unwrap().len(), 2);
        let tokens = field("tokens");
        assert!(tokens.iter().all(|t| t.as_array().unwrap().len() == reply));
    }

    /// With room for conversations, A and B go on where they were.
    #[test]
    fn session_suite_keeps_conversations_if_told_to() {
        let mut eng = toy_engine(8192);
        let toks = |start: i32, n: i32| (0..n).map(|i| (i * 3 + start) % 29).collect::<Vec<_>>();
        let first = toks(1, 2048);
        let deltas = [
            toks(2, 15),
            toks(3, 15),
            toks(4, 15),
            toks(5, 1536),
            toks(6, 1536),
            toks(7, 15),
            toks(8, 15),
        ];
        for (keep, cached) in [(0, 0), (1 << 20, 2048 + 7)] {
            let rep = run_session_suite(&mut eng, &first, &deltas, 8, 2, keep).expect("session");
            for turn in &rep.turns[6..] {
                assert_eq!(turn["cached_tokens"], cached, "{keep}: {turn}");
                let (all, part) = (&turn["prompt_ms"], &turn["keep_ms"]);
                let (all, part) = (all.as_f64().unwrap(), part.as_f64().unwrap());
                // The prompt's time is rounded to 0.1 ms.
                assert!(part <= all + 0.05, "{turn}");
                if keep == 0 {
                    assert_eq!(part, 0.0, "{turn}");
                } else {
                    assert!(part >= 0.0, "{turn}");
                }
            }
        }
    }

    #[test]
    fn the_summary_says_that_the_decode_speeds_are_too_high() {
        let rep = SessionReport {
            turns: Vec::new(),
            followup_ms: 409.6,
            switch_ms: 6884.9,
        };
        let times = "session summary: follow-up 409.6 ms | switch 6884.9 ms";
        assert_eq!(rep.summary(false), times);
        assert_eq!(
            rep.summary(true),
            "session summary: follow-up 409.6 ms | switch 6884.9 ms\n\
             The decode speeds above are higher than in real use: this suite's text repeats itself, so more drafts are \
             right. Compare the prompt times."
        );
    }

    #[test]
    fn the_next_prompt_is_the_last_one_its_reply_and_the_new_tokens() {
        let mut eng = toy_engine(512);
        let mut cache = PrefixCache::new(eng.info().n_snapshot_slots);
        let first: Vec<i32> = (0..64).map(|i| (i * 3 + 1) % 29).collect();
        let new: Vec<i32> = (0..15).map(|i| (i * 5 + 2) % 29).collect();
        let (one, (got, _)) = ask(&mut eng, &mut cache, None, &first, 8).expect("turn 1");
        assert_eq!(one.prompt, first);
        assert_eq!(one.reply, got.out.tokens);
        assert_eq!(one.reply.len(), 8);
        // The state at the end of the reply is saved before the next turn's time begins.
        assert!(cache.slot_lens().contains(&Some(64 + 7)));
        let (two, (_, n_prompt)) = ask(&mut eng, &mut cache, Some(&one), &new, 8).expect("turn 2");
        assert_eq!(two.prompt, [first, got.out.tokens, new].concat());
        assert_eq!(n_prompt, two.prompt.len());
    }

    #[test]
    fn session_prompts_give_the_two_conversations_different_tokens_after_the_shared_part() {
        // A run of equal tokens where B's own part would start.
        let mut toks: Vec<i32> = (0..SESSION_TOKENS as i32).collect();
        let b_at = SESSION_TOKENS - SESSION_SLACK - (FIRST_TOKENS - SHARED_TOKENS);
        let a_first = toks[FIRST_TOKENS + 3 * NEW_TOKENS];
        toks[b_at..b_at + 2].fill(a_first);
        let (first, deltas) = session_prompts(&toks).expect("prompts");
        assert_eq!(first.len(), FIRST_TOKENS);
        assert_eq!(
            deltas.iter().map(Vec::len).collect::<Vec<_>>(),
            [150, 150, 150, 5120, 5120, 150, 150]
        );
        assert_eq!(deltas[4][0], toks[b_at + 2]);
    }
}
