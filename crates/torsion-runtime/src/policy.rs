//! Draft policy v2: which drafts a round uses and how many.
//!
//! Ported from qwen-coder-kernel's `spec_run` and the helpers above it (`qwen35_model.cu`, 8461273):
//! the same constants, the same f32 arithmetic in the same order, the same update rules. Each
//! round, the policy weighs the expected tokens per millisecond of an MTP draft of every length
//! against a prompt-lookup draft of every length, from the pass times the engine measured and the
//! acceptance seen so far.

use torsion_sys::engine::{RoundIn, RoundKind, RoundOut};

use crate::lookup::lookup;

/// Widest verify pass the policy plans: one column for the last token plus 11 drafts.
pub const K_MAX_COLS: usize = 12;
/// Prompt-lookup match-length buckets: n = 2, n = 3, n >= 4.
pub const LA_BUCKETS: usize = 3;
/// Prompt-lookup acceptance per drafted position, by bucket: the starting estimate. Measured
/// offline on coding prompts: 0.36-0.56 at n = 2, 0.43-0.69 at n = 3, ~0.9 at n >= 4.
pub const K_LA_PRIOR: [f32; LA_BUCKETS] = [0.4, 0.6, 0.9];
/// How far a bucket is pulled back toward its prior in a round where its match exists but MTP wins.
pub const K_LA_PULL: f32 = 0.02;
/// Lookup acceptance at or above which the agreement gate is skipped.
pub const K_GATE_SKIP: f32 = 0.9;
/// Rows of the LM head that MTP drafts score (`spec_run`'s `draft_vocab` default). Engines take it
/// as their `draft_vocab` tunable.
pub const DRAFT_VOCAB: i32 = 65536;
/// Shortest suffix prompt lookup matches.
pub const NGRAM_MIN: usize = 2;
/// Longest suffix prompt lookup tries first.
pub const NGRAM_MAX: usize = 6;

/// Match-length bucket of a lookup that matched `n` tokens.
pub fn la_bucket(n: usize) -> usize {
    if n <= 2 {
        0
    } else if n == 3 {
        1
    } else {
        2
    }
}

/// Exponential moving average whose first sample (while `v <= 0`) replaces the value.
pub fn ema(v: &mut f32, x: f32) {
    *v = if *v <= 0.0 { x } else { 0.8 * *v + 0.2 * x };
}

/// Speculation cost model and acceptance estimates, updated every round from the engine's timings.
#[derive(Debug, Clone, PartialEq)]
pub struct Policy {
    /// P(MTP draft i accepted | draft i - 1 accepted), i >= 1.
    pub acc: [f32; K_MAX_COLS],
    /// Prompt-lookup acceptance per position, per match-length bucket. Only lookup rounds update a
    /// bucket, so it starts at a measured prior and is pulled back toward it in rounds where its
    /// kind of match exists but MTP was chosen.
    pub la: [f32; LA_BUCKETS],
    /// Verify pass time by column count (0: not measured yet).
    pub verify_ms: [f32; K_MAX_COLS + 1],
    /// MTP pass over the accepted pairs plus the head, the first draft (-1: not measured yet).
    pub first_ms: f32,
    /// Each chained MTP draft.
    pub step_ms: f32,
    /// MTP pass over the accepted pairs without the head (lookup rounds).
    pub fill_ms: f32,
}

impl Default for Policy {
    fn default() -> Self {
        Self::new()
    }
}

/// Estimated verify time of `t` columns: the measured time, else the nearest measured width scaled
/// by 3% per column (the narrower one first on a tie), else 25 ms.
pub fn est_verify(p: &Policy, t: usize) -> f32 {
    if p.verify_ms[t] > 0.0 {
        return p.verify_ms[t];
    }
    let t = t as i32;
    for dd in 1..K_MAX_COLS as i32 {
        for u in [t - dd, t + dd] {
            if u >= 1 && u <= K_MAX_COLS as i32 && p.verify_ms[u as usize] > 0.0 {
                return p.verify_ms[u as usize] * (1.0 + 0.03 * (t - u) as f32);
            }
        }
    }
    25.0
}

/// Expected tokens from one MTP round of `k` drafts: the target's own token plus the accepted
/// prefix.
pub fn expect_mtp(p: &Policy, k: usize) -> f32 {
    let mut e = 1.0f32;
    let mut run = 1.0f32;
    for a in &p.acc[1..=k] {
        run *= a;
        e += run;
    }
    e
}

/// Expected tokens from one round of `k` drafts each accepted with probability `a`.
pub fn expect_geo(a: f32, k: usize) -> f32 {
    let mut e = 1.0f32;
    let mut run = 1.0f32;
    for _ in 1..=k {
        run *= a;
        e += run;
    }
    e
}

/// One round's plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub kind: RoundKind,
    /// Drafts: MTP drafts for [`RoundKind::Mtp`], lookup drafts otherwise.
    pub k: usize,
    /// The MTP plan, which a gated lookup round runs instead when the gate rejects it.
    pub k_mtp: usize,
    /// Index into the history of the first lookup draft (lookup kinds only).
    pub at: usize,
    /// Match-length bucket of the lookup (lookup kinds only).
    pub bucket: usize,
}

impl Plan {
    /// The engine call for this plan; `h` is the history it was planned on (its last token is `g`).
    pub fn round_in(&self, h: &[i32]) -> RoundIn {
        let g = *h.last().expect("a plan needs a history");
        match self.kind {
            RoundKind::Mtp => RoundIn {
                g,
                kind: RoundKind::Mtp,
                k: 0,
                k_mtp: self.k,
                lookup: Vec::new(),
            },
            RoundKind::Lookup => RoundIn {
                g,
                kind: RoundKind::Lookup,
                k: self.k,
                k_mtp: 0,
                lookup: h[self.at..self.at + self.k].to_vec(),
            },
            RoundKind::LookupGated => RoundIn {
                g,
                kind: RoundKind::LookupGated,
                k: self.k,
                k_mtp: self.k_mtp,
                lookup: h[self.at..self.at + self.k].to_vec(),
            },
        }
    }
}

impl Policy {
    pub fn new() -> Self {
        Self {
            acc: [0.8; K_MAX_COLS],
            la: K_LA_PRIOR,
            verify_ms: [0.0; K_MAX_COLS + 1],
            first_ms: -1.0,
            step_ms: -1.0,
            fill_ms: -1.0,
        }
    }

    /// Plans the next round over history `h` (prompt plus output; the last token is the one not
    /// yet fed). At most `room` more drafts can be emitted; `max_k` (1..=11) is the longest draft.
    ///
    /// The MTP draft length is the one with the most expected tokens per ms. A lookup match then
    /// competes with it: its length is the one with the most expected tokens per ms, if that beats
    /// MTP. A lookup round whose bucket is not yet reliable (below [`K_GATE_SKIP`]) runs gated, with
    /// the MTP plan as its fallback.
    pub fn plan(&mut self, h: &[i32], room: usize, max_k: usize) -> Plan {
        let mut k = max_k;
        let mut from_lookup = false;
        let mut at = 0;
        let mut lb = 0;
        let mut k_mtp = 0;
        let first = if self.first_ms > 0.0 {
            self.first_ms
        } else {
            3.0
        };
        let step = if self.step_ms > 0.0 {
            self.step_ms
        } else {
            2.0
        };
        let mut best = 0.0f32;
        for kk in 1..=max_k {
            let r =
                expect_mtp(self, kk) / (first + (kk - 1) as f32 * step + est_verify(self, kk + 1));
            if r > best {
                best = r;
                k = kk;
            }
        }
        if let Some((pos, n_match)) = lookup(h, NGRAM_MIN, NGRAM_MAX) {
            lb = la_bucket(n_match);
            let l_max = max_k.min(h.len() - pos);
            // Gated lookup rounds run the MTP head in their first pass.
            let fill = if self.la[lb] < K_GATE_SKIP {
                first
            } else if self.fill_ms > 0.0 {
                self.fill_ms
            } else {
                1.0
            };
            let mut best_l = 0;
            let mut best_r = best;
            for l in 1..=l_max {
                let r = expect_geo(self.la[lb], l) / (fill + est_verify(self, l + 1));
                if r > best_r {
                    best_r = r;
                    best_l = l;
                }
            }
            if best_l > 0 {
                from_lookup = true;
                at = pos;
                k_mtp = k;
                k = best_l;
            } else {
                self.la[lb] += K_LA_PULL * (K_LA_PRIOR[lb] - self.la[lb]);
            }
        }
        let k = k.min(room);
        let k_mtp = k_mtp.min(room);
        // The agreement gate: the MTP head's first draft must equal the lookup's first, else the
        // round runs the MTP plan. Skipped once this kind of match has been reliable.
        let gate = from_lookup && k > 0 && k_mtp > 0 && self.la[lb] < K_GATE_SKIP;
        let kind = if !from_lookup {
            RoundKind::Mtp
        } else if gate {
            RoundKind::LookupGated
        } else {
            RoundKind::Lookup
        };
        Plan {
            kind,
            k,
            k_mtp,
            at,
            bucket: lb,
        }
    }

    /// Learns from a round the engine ran for `plan` (`out.k` drafts), of which the target accepted
    /// `n` columns (the accepted drafts plus one).
    pub fn learn(&mut self, plan: &Plan, out: &RoundOut, n: usize) {
        let gate = plan.kind == RoundKind::LookupGated;
        let from_lookup = plan.kind != RoundKind::Mtp && !out.gate_rejected;
        let k = out.k;
        let mtp_draft = !from_lookup && k > 0;
        ema(&mut self.verify_ms[k + 1], out.verify_ms);
        // A gated round's first pass ran the head too.
        if mtp_draft || gate {
            ema(&mut self.first_ms, out.first_ms);
            if mtp_draft && k > 1 {
                ema(&mut self.step_ms, out.chain_ms / (k - 1) as f32);
            }
        } else {
            ema(&mut self.fill_ms, out.first_ms);
        }
        let got = n - 1;
        if from_lookup {
            let lb = plan.bucket;
            for i in 0..(got + 1).min(k) {
                self.la[lb] = 0.9 * self.la[lb] + if i < got { 0.1 } else { 0.0 };
            }
        } else if k > 0 {
            let top = (got + 1).min(k);
            for (i, a) in (1..).zip(&mut self.acc[1..=top]) {
                *a = 0.9 * *a + if i <= got { 0.1 } else { 0.0 };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out(k: usize, rejected: bool, first: f32, chain: f32, verify: f32) -> RoundOut {
        RoundOut {
            k,
            gate_rejected: rejected,
            target: vec![0; k + 1],
            draft: vec![0; k + 1],
            first_ms: first,
            chain_ms: chain,
            verify_ms: verify,
        }
    }

    #[test]
    fn constants_are_the_sources() {
        assert_eq!(K_MAX_COLS, 12);
        assert_eq!(K_LA_PRIOR, [0.4, 0.6, 0.9]);
        assert_eq!(K_LA_PULL, 0.02);
        assert_eq!(K_GATE_SKIP, 0.9);
        assert_eq!(DRAFT_VOCAB, 65536);
        assert_eq!((NGRAM_MIN, NGRAM_MAX), (2, 6));
        assert_eq!([0, 1, 2, 3, 4, 9].map(la_bucket), [0, 0, 0, 1, 2, 2]);
        let p = Policy::new();
        assert_eq!(p.acc, [0.8; 12]);
        assert_eq!(p.la, K_LA_PRIOR);
        assert_eq!(p.verify_ms, [0.0; 13]);
        assert_eq!((p.first_ms, p.step_ms, p.fill_ms), (-1.0, -1.0, -1.0));
    }

    #[test]
    fn ema_takes_the_first_sample_then_smooths() {
        let mut v = -1.0;
        ema(&mut v, 10.0);
        assert_eq!(v, 10.0);
        ema(&mut v, 20.0);
        assert_eq!(v, 0.8f32 * 10.0 + 0.2f32 * 20.0);
    }

    #[test]
    fn est_verify_scales_the_nearest_measured_width() {
        let mut p = Policy::new();
        assert_eq!(est_verify(&p, 4), 25.0);
        p.verify_ms[5] = 10.0;
        assert_eq!(est_verify(&p, 5), 10.0);
        assert_eq!(est_verify(&p, 7), 10.0 * (1.0 + 0.03 * 2.0f32));
        assert_eq!(est_verify(&p, 3), 10.0 * (1.0 + 0.03 * -2.0f32));
        // At equal distance the narrower width wins.
        p.verify_ms[9] = 30.0;
        assert_eq!(est_verify(&p, 7), 10.0 * (1.0 + 0.03 * 2.0f32));
        assert_eq!(est_verify(&p, 12), 30.0 * (1.0 + 0.03 * 3.0f32));
    }

    #[test]
    fn expectations() {
        let mut p = Policy::new();
        assert_eq!(expect_mtp(&p, 0), 1.0);
        assert_eq!(expect_mtp(&p, 2), 1.0 + 0.8 + 0.8 * 0.8);
        p.acc[2] = 0.5;
        assert_eq!(expect_mtp(&p, 2), 1.0 + 0.8 + 0.8 * 0.5);
        assert_eq!(expect_geo(0.9, 0), 1.0);
        assert_eq!(expect_geo(0.5, 3), 1.875);
    }

    /// Fresh estimates (acceptance 0.8, first 3 ms, step 2 ms, verify 25 ms): 4.161/40 at k = 7
    /// beats 3.951/38 at k = 6 and 4.329/42 at k = 8.
    #[test]
    fn a_fresh_policy_plans_seven_mtp_drafts() {
        let mut p = Policy::new();
        let h = [1, 2, 3, 4, 5];
        let plan = p.plan(&h, 100, 11);
        assert_eq!(
            plan,
            Plan {
                kind: RoundKind::Mtp,
                k: 7,
                k_mtp: 0,
                at: 0,
                bucket: 0
            }
        );
        assert_eq!(plan.round_in(&h).k_mtp, 7);
        assert_eq!(
            p,
            Policy::new(),
            "planning without a lookup match learns nothing"
        );
        assert_eq!(p.plan(&h, 3, 11).k, 3, "clamped to the room left");
        assert_eq!(p.plan(&h, 0, 11).k, 0);
    }

    /// A long match (bucket 2, prior 0.9) beats MTP and skips the gate; a short one (bucket 0, prior
    /// 0.4) loses to MTP and its bucket is pulled toward the prior.
    #[test]
    fn long_matches_win_short_matches_lose() {
        let mut p = Policy::new();
        let h = [9, 1, 2, 3, 4, 7, 8, 1, 2, 3, 4];
        let plan = p.plan(&h, 100, 11);
        assert_eq!(plan.kind, RoundKind::Lookup);
        assert_eq!((plan.at, plan.bucket), (5, 2));
        // Lookup drafts may run to the end of the history: h[5..11], 6 tokens.
        assert_eq!(plan.k, 6);
        assert_eq!(plan.k_mtp, 7);
        let r = plan.round_in(&h);
        assert_eq!((r.g, r.k, r.k_mtp), (4, 6, 0));
        assert_eq!(r.lookup, [7, 8, 1, 2, 3, 4]);

        let mut p = Policy::new();
        p.la[0] = 0.3;
        let h = [1, 2, 5, 6, 1, 2];
        let plan = p.plan(&h, 100, 11);
        assert_eq!(plan.kind, RoundKind::Mtp);
        assert_eq!(p.la[0], 0.3 + K_LA_PULL * (0.4 - 0.3));
    }

    /// A bucket below the gate threshold plans a gated round carrying the MTP plan.
    #[test]
    fn an_unreliable_bucket_is_gated() {
        let mut p = Policy::new();
        p.la[2] = 0.89;
        let h = [9, 1, 2, 3, 4, 7, 8, 1, 2, 3, 4];
        let plan = p.plan(&h, 100, 11);
        assert_eq!(plan.kind, RoundKind::LookupGated);
        assert_eq!(plan.k_mtp, 7);
        let r = plan.round_in(&h);
        assert_eq!((r.k, r.k_mtp), (plan.k, 7));
        // Without room for an MTP draft there is no gate.
        let plan = p.plan(&h, 0, 11);
        assert_eq!((plan.kind, plan.k), (RoundKind::Lookup, 0));
    }

    #[test]
    fn learning_from_mtp_rounds() {
        let mut p = Policy::new();
        let plan = Plan {
            kind: RoundKind::Mtp,
            k: 3,
            k_mtp: 0,
            at: 0,
            bucket: 0,
        };
        // Two of three drafts accepted (n = 3).
        p.learn(&plan, &out(3, false, 4.0, 6.0, 30.0), 3);
        assert_eq!(p.verify_ms[4], 30.0);
        assert_eq!(p.first_ms, 4.0);
        assert_eq!(p.step_ms, 3.0);
        assert_eq!(p.fill_ms, -1.0);
        let up = 0.9f32 * 0.8 + 0.1;
        let down = 0.9f32 * 0.8 + 0.0;
        assert_eq!(p.acc[..5], [0.8, up, up, down, 0.8]);
        // A round with no drafts measures the fill, and learns no acceptance.
        let before = p.acc;
        let plan = Plan { k: 0, ..plan };
        p.learn(&plan, &out(0, false, 1.5, 0.0, 20.0), 1);
        assert_eq!(p.fill_ms, 1.5);
        assert_eq!(p.first_ms, 4.0);
        assert_eq!(p.verify_ms[1], 20.0);
        assert_eq!(p.acc, before);
    }

    #[test]
    fn learning_from_lookup_rounds() {
        let mut p = Policy::new();
        let plan = Plan {
            kind: RoundKind::Lookup,
            k: 4,
            k_mtp: 5,
            at: 0,
            bucket: 1,
        };
        // One of four drafts accepted: one up step, one down step.
        p.learn(&plan, &out(4, false, 1.0, 0.0, 26.0), 2);
        let la = 0.9f32 * (0.9f32 * 0.6 + 0.1) + 0.0;
        assert_eq!(p.la, [0.4, la, 0.9]);
        assert_eq!(p.fill_ms, 1.0);
        assert_eq!(p.first_ms, -1.0);
        assert_eq!(p.acc, [0.8; 12]);

        // A gated round that passed measures the head pass as `first`.
        let mut p = Policy::new();
        let plan = Plan {
            kind: RoundKind::LookupGated,
            ..plan
        };
        p.learn(&plan, &out(4, false, 2.5, 0.0, 26.0), 5);
        assert_eq!(p.first_ms, 2.5);
        assert_eq!(p.fill_ms, -1.0);
        assert!(p.la[1] > 0.6);

        // A rejected one ran the MTP plan: MTP acceptance and chain times learn, lookup's do not.
        let mut p = Policy::new();
        p.learn(&plan, &out(5, true, 2.5, 8.0, 27.0), 1);
        assert_eq!(p.la, K_LA_PRIOR);
        assert_eq!(p.first_ms, 2.5);
        assert_eq!(p.step_ms, 2.0);
        assert_eq!(p.verify_ms[6], 27.0);
        assert_eq!(p.acc[1], 0.9f32 * 0.8);
        assert_eq!(p.acc[2], 0.8);
    }
}
