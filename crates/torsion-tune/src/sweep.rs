//! The sweep: which of an engine's settings decode fastest on this machine.
//!
//! Every candidate is the defaults with one setting changed. It is timed on the first calibration prompt
//! against the defaults, and only counts if it computes what they compute. What looked faster is then put
//! together and has to win again, on every prompt, in fresh runs taken in turn with the defaults: a sweep of many
//! candidates always finds one that was lucky. "Faster" is by more than the noise, which is how far runs of
//! the defaults lie apart, and by at least 1 %. Last, a pass without a clock compares the logits of every step.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use torsion_sys::engine::{Engine, EngineError, Status, Tunable};

/// A smaller gain is not worth leaving the defaults for, however quiet the machine is. Six CPU threads instead of
/// four, say, gained between 0 and 0.9 % on the reference machine and take all of its cores.
const LEAST_GAIN: f64 = 0.01;
/// A candidate that takes this many times as long as the defaults is not measured to the end.
const TOO_SLOW: f64 = 1.2;
/// Candidates between two runs of the defaults.
const DEFAULTS_EVERY: usize = 3;

/// The settings that are tuned. None of them changes what is computed, only where and when. Left out:
/// `lookahead_extra` and `lfu_age`, for which no other value than the default was ever measured to be better;
/// `pf_cols` and `gemv_cols`, which are about reading prompts and not decoding; and those that are for tests or
/// limit memory.
const SWEPT: [&str; 4] = ["cpu_threads", "promote_max", "lookahead", "expert_compute"];

pub(crate) fn is_swept(name: &str) -> bool {
    SWEPT.contains(&name)
}

/// Whether an engine with these tunables has anything to tune.
pub fn has_settings(tunables: &[Tunable]) -> bool {
    tunables.iter().any(|t| is_swept(&t.name))
}

/// One setting changed from its default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub name: String,
    pub value: i32,
}

impl std::fmt::Display for Candidate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.name, self.value)
    }
}

/// What to try on an engine with these tunables, the most promising first, because the time may run out.
/// Empty if it has nothing to tune, and with `all_in_vram`: they are about experts that are not in VRAM, so
/// with every one of them there (`Plan::all_in_vram`) all would be the same engine.
pub fn candidates(tunables: &[Tunable], physical_cores: u32, all_in_vram: bool) -> Vec<Candidate> {
    if all_in_vram {
        return Vec::new();
    }
    let cores = i32::try_from(physical_cores).unwrap_or(i32::MAX);
    // The automatic number of threads is one per core and at most 4.
    let mut threads: Vec<i32> = [cores, cores - 1, 8, 3, 2]
        .into_iter()
        .filter(|t| (2..=cores).contains(t) && *t != cores.min(4))
        .collect();
    let mut seen = Vec::new();
    threads.retain(|t| {
        !seen.contains(t) && {
            seen.push(*t);
            true
        }
    });
    let mut order = Vec::new();
    let mut add = |name: &str, values: &[i32]| {
        order.extend(values.iter().map(|v| Candidate {
            name: name.into(),
            value: *v,
        }));
    };
    add("cpu_threads", &threads);
    add("lookahead", &[2, 0]);
    add("promote_max", &[128, 32]);
    add("expert_compute", &[0]);
    order.retain(|c| {
        tunables
            .iter()
            .any(|t| t.name == c.name && (t.min..=t.max).contains(&c.value) && t.default != c.value)
    });
    order
}

/// What came of changing an engine to other values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    Made,
    /// It takes a new engine. The one there is stays as it was.
    NeedsNew,
    /// The change went wrong, or there was no engine: the next one must be created, for any values.
    NoEngine,
}

/// Gives the sweep an engine to measure.
pub trait Rig {
    /// Changes the engine there is to these values, one per tunable.
    fn change(&mut self, values: &[i32]) -> Change;
    /// An engine that runs with these values and whose caches nothing has run on: the one there is if it can
    /// be changed.
    fn engine(&mut self, values: &[i32]) -> Result<&mut dyn Engine, EngineError>;
    /// The engine has failed, or computed something wrong: the next one must be new.
    fn discard(&mut self);
}

/// A [`Rig`] with one engine at a time, which it changes with [`Engine::set_tunables`] if it can and creates
/// again if not.
pub struct LiveRig<E, F, P> {
    create: F,
    report: P,
    engine: Option<E>,
}

impl<E, F, P> LiveRig<E, F, P>
where
    E: Engine,
    F: FnMut(&[i32]) -> Result<E, EngineError>,
    P: FnMut(&str),
{
    /// `report` gets a line when a change goes wrong. That an engine cannot make one is no fault.
    pub fn new(create: F, report: P) -> Self {
        Self {
            create,
            report,
            engine: None,
        }
    }
}

impl<E, F, P> Rig for LiveRig<E, F, P>
where
    E: Engine,
    F: FnMut(&[i32]) -> Result<E, EngineError>,
    P: FnMut(&str),
{
    fn change(&mut self, values: &[i32]) -> Change {
        let Some(e) = &mut self.engine else {
            return Change::NoEngine;
        };
        match e.set_tunables(values) {
            Ok(()) => Change::Made,
            Err(e) if e.status == Status::Unsupported => Change::NeedsNew,
            Err(e) => {
                (self.report)(&format!("changing the settings failed, loading again: {e}"));
                self.engine = None;
                Change::NoEngine
            }
        }
    }

    fn engine(&mut self, values: &[i32]) -> Result<&mut dyn Engine, EngineError> {
        if self.change(values) != Change::Made {
            // Dropped before the next one is created: two would not fit.
            self.engine = None;
            self.engine = Some((self.create)(values)?);
        }
        Ok(self.engine.as_mut().expect("changed or created above"))
    }

    fn discard(&mut self) {
        self.engine = None;
    }
}

/// Time since some fixed moment.
pub trait Clock {
    fn now(&self) -> Duration;
}

/// Time since it was made.
pub struct WallClock(Instant);

impl WallClock {
    pub fn start() -> Self {
        Self(Instant::now())
    }
}

impl Clock for WallClock {
    fn now(&self) -> Duration {
        self.0.elapsed()
    }
}

/// What to sweep.
pub struct Sweep {
    pub tunables: Vec<Tunable>,
    /// The values the engine is created with, one per tunable.
    pub defaults: Vec<i32>,
    pub candidates: Vec<Candidate>,
    /// Token ids. The candidates are timed on the first, the winner on all of them.
    pub prompts: Vec<Vec<i32>>,
    /// Tokens decoded after each prompt.
    pub n_gen: usize,
    /// How often each prompt is run with the winner, and as often with the defaults, to confirm it. Fewer times,
    /// but at least once, if the time is short.
    pub confirm_rounds: usize,
    /// When to stop, by the clock. The defaults are measured in any case.
    pub until: Duration,
}

/// What became of a candidate.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Faster than the defaults by more than the noise and by 1 %.
    Faster,
    /// Not faster, or by too little.
    NotFaster,
    /// Stopped early.
    MuchSlower,
    /// It computed something else, or its engine failed.
    Rejected(String),
    /// The time was up.
    NotTried,
}

/// A line of the table of candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub setting: String,
    /// Decode speed over the defaults' on the same text, less 1.
    pub gain: Option<f64>,
    pub verdict: Verdict,
}

/// What a sweep has found.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// The winner's settings that differ from the defaults: none if nothing was reliably faster.
    pub tunables: BTreeMap<String, i32>,
    /// The winner's speed on the calibration prompts, and the defaults'.
    pub decode_tok_s: f64,
    pub default_tok_s: f64,
    /// How far runs of the defaults lay apart, relative to their time.
    pub noise: f64,
    pub rows: Vec<Row>,
    /// The candidates that were faster, together, against the defaults in fresh runs. `None`: there were none.
    pub confirmation: Option<Row>,
    /// By layer and expert, how many passes used it, over one run of the prompts. Empty if the engine has no
    /// experts.
    pub expert_uses: Vec<Vec<u64>>,
}

type Hash = [u8; 32];

/// What the defaults compute after a prompt.
struct Reference {
    first: Hash,
    tokens: Vec<i32>,
    /// The logits of each step, one more than there are tokens. The last ones depend on every earlier step
    /// through the KV cache and the recurrent state, but not on what the last layer's experts computed there:
    /// that reaches the logits of its own step only.
    steps: Vec<Hash>,
}

enum Run {
    /// Decode time in ms.
    Took(f64),
    TooSlow,
    Differs(String),
}

/// Runs of the defaults, by prompt.
struct Defaults(Vec<Vec<f64>>);

impl Defaults {
    fn mean(&self, prompt: usize) -> f64 {
        let runs = &self.0[prompt];
        runs.iter().sum::<f64>() / runs.len() as f64
    }

    /// The largest distance between two runs of one prompt.
    fn noise(&self) -> f64 {
        let spread = |runs: &Vec<f64>| {
            let max = runs.iter().copied().fold(f64::MIN, f64::max);
            let min = runs.iter().copied().fold(f64::MAX, f64::min);
            max / min - 1.0
        };
        self.0.iter().map(spread).fold(0.0, f64::max)
    }
}

fn failed(message: String) -> EngineError {
    EngineError {
        status: Status::Device,
        message,
    }
}

/// Equal only for logits that are equal bit by bit. All of them would take 100 MB per prompt.
fn hash(logits: Option<Vec<f32>>) -> Result<Hash, EngineError> {
    let logits = logits.ok_or_else(|| failed("the engine returned no logits to compare".into()))?;
    let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
    Ok(Sha256::digest(bytes).into())
}

/// Decodes `n` tokens after `prompt`, and one more step, with the logits of each. That takes longer than
/// decoding does, so it is not timed; the passes are the same, of a single column.
fn record(e: &mut dyn Engine, prompt: &[i32], n: usize) -> Result<Reference, EngineError> {
    let start = e.prefill(prompt, 0, &[], true)?;
    let first = hash(start.logits)?;
    let mut seq = prompt.to_vec();
    seq.push(start.first);
    let mut steps = Vec::with_capacity(n + 1);
    for _ in 0..=n {
        let step = e.prefill(&seq, seq.len() - 1, &[], true)?;
        steps.push(hash(step.logits)?);
        seq.push(step.first);
    }
    let tokens = seq[prompt.len() + 1..][..n].to_vec();
    Ok(Reference {
        first,
        tokens,
        steps,
    })
}

/// Decodes the reference's tokens after `prompt` and takes the time; `limit` ends a run that takes longer.
/// Compares what costs no time: every token, and the logits before the first and after the last.
fn run(
    e: &mut dyn Engine,
    clock: &dyn Clock,
    prompt: &[i32],
    reference: &Reference,
    limit: f64,
) -> Result<Run, EngineError> {
    let start = e.prefill(prompt, 0, &[], true)?;
    if hash(start.logits)? != reference.first {
        return Ok(Run::Differs("other logits after the prompt".into()));
    }
    let mut seq = prompt.to_vec();
    seq.push(start.first);
    let t0 = clock.now();
    let took = || (clock.now() - t0).as_secs_f64() * 1e3;
    for (i, expected) in reference.tokens.iter().enumerate() {
        let pos = seq.len() - 1;
        let next = e.forward(&seq[pos..], pos)?[0];
        if next != *expected {
            return Ok(Run::Differs(format!("another token at step {i}")));
        }
        seq.push(next);
        if took() > limit {
            return Ok(Run::TooSlow);
        }
    }
    let ms = took();
    let last = e.prefill(&seq, seq.len() - 1, &[], true)?.logits;
    if Some(&hash(last)?) != reference.steps.last() {
        return Ok(Run::Differs("other logits at the end".into()));
    }
    Ok(Run::Took(ms))
}

impl Sweep {
    /// Runs the sweep. `progress` gets a line now and then. Fails only if the defaults do.
    pub fn run(
        &self,
        rig: &mut dyn Rig,
        clock: &dyn Clock,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Outcome, EngineError> {
        progress("recording what the default settings compute");
        let t0 = clock.now();
        rig.engine(&self.defaults)?;
        let create = clock.now() - t0;
        let create_if = |when: bool| if when { create } else { Duration::ZERO };
        let t0 = clock.now();
        let mut references = Vec::new();
        let mut uses = Vec::new();
        for p in &self.prompts {
            let e = rig.engine(&self.defaults)?;
            let before = e.expert_stats().unwrap_or_default().expert_uses;
            references.push(record(e, p, self.n_gen)?);
            let after = e.expert_stats().unwrap_or_default();
            uses.resize(after.expert_uses.len(), 0);
            for (u, (a, b)) in uses.iter_mut().zip(after.expert_uses.iter().zip(&before)) {
                *u += a - b;
            }
        }
        let recording = clock.now() - t0;
        let n_experts = rig
            .engine(&self.defaults)?
            .expert_stats()
            .map_or(0, |s| s.n_experts);

        progress("timing the default settings");
        let t0 = clock.now();
        let mut m = Measure {
            sweep: self,
            clock,
            references,
            defaults: Defaults(vec![Vec::new(); self.prompts.len()]),
        };
        // The first prompt twice: the noise needs two runs of something.
        for p in (0..self.prompts.len()).chain([0]) {
            m.time_defaults(rig, p)?;
        }
        let one = (clock.now() - t0) / (self.prompts.len() as u32 + 1);

        // How long runs take. If the settings need a `new` engine, each may have to create one, as it takes
        // turns with the defaults.
        let runs = |n: usize, new: bool| (one + create_if(new)) * n as u32;
        // To confirm a winner, a round of runs and the comparison of every step.
        let round = |new| runs(2 * self.prompts.len(), new);
        let check = |new| recording + create_if(new);
        let mut rows = Vec::new();
        // By setting: the value, its gain, and whether it needs a new engine.
        let mut best: BTreeMap<String, (i32, f64, bool)> = BTreeMap::new();
        // The last candidate was rejected or could not be changed to, and the engine is gone.
        let mut lost = false;
        for (i, c) in self.candidates.iter().enumerate() {
            let row = |gain, verdict| Row {
                setting: c.to_string(),
                gain,
                verdict,
            };
            let defaults_due = i > 0 && i % DEFAULTS_EVERY == 0;
            let best_new = best.values().any(|b| b.2);
            // Leaves time to confirm once: without that, nothing that is found counts. What was found before
            // must be confirmed also if this candidate's engine is `lost`.
            let spare = create_if(!best.is_empty());
            let fits = |new: bool, lost: bool| {
                let this = create_if(lost) + runs(1 + usize::from(defaults_due), new);
                let confirm = round(new || best_new) + check(new || best_new) + spare;
                clock.now() + this + confirm <= self.until
            };
            if !fits(false, lost) {
                rows.push(row(None, Verdict::NotTried));
                continue;
            }
            let values = self.values([(c.name.as_str(), c.value)]);
            if lost {
                rig.engine(&self.defaults)?;
                lost = false;
            }
            let change = rig.change(&values);
            let new = change != Change::Made;
            if new && !fits(true, false) {
                lost = change == Change::NoEngine;
                rows.push(row(None, Verdict::NotTried));
                continue;
            }
            if defaults_due {
                m.time_defaults(rig, 0)?;
            }
            let (gain, verdict) = m.compare(rig, &values);
            let r = row(gain, verdict);
            progress(&r.to_string());
            lost = matches!(r.verdict, Verdict::Rejected(_));
            if r.verdict == Verdict::Faster
                && let Some(g) = r.gain
                && best.get(&c.name).is_none_or(|b| g > b.1)
            {
                best.insert(c.name.clone(), (c.value, g, new));
            }
            rows.push(r);
        }

        let tunables: BTreeMap<String, i32> = best.iter().map(|(k, v)| (k.clone(), v.0)).collect();
        let all: Vec<usize> = (0..self.prompts.len()).collect();
        let speed = |ms: f64| (self.n_gen * self.prompts.len()) as f64 * 1e3 / ms;
        let mut out = Outcome {
            tunables: BTreeMap::new(),
            decode_tok_s: 0.0,
            default_tok_s: 0.0,
            noise: 0.0,
            rows,
            confirmation: None,
            expert_uses: if n_experts > 0 {
                uses.chunks(n_experts).map(<[u64]>::to_vec).collect()
            } else {
                Vec::new()
            },
        };
        if !tunables.is_empty() {
            let setting = tunables
                .iter()
                .map(|(k, v)| format!("{k} {v}"))
                .collect::<Vec<_>>()
                .join(", ");
            progress(&format!("confirming {setting}"));
            let new = best.values().any(|b| b.2);
            let reserved = create_if(lost) + check(new);
            let left = self.until.saturating_sub(clock.now() + reserved);
            let fit = left.as_secs_f64() / round(new).as_secs_f64();
            let rounds = (fit as usize).clamp(1, self.confirm_rounds.max(1));
            let values = self.values(tunables.iter().map(|(k, v)| (k.as_str(), *v)));
            // If they fail together none is tried alone, although one might win: that would take as long
            // again for each, and settings that were faster one by one rarely undo each other.
            let (gain, mut verdict) = m.confirm(rig, &values, &all, rounds)?;
            if verdict == Verdict::Faster
                && let Some(why) = m.differs(rig, &values)
            {
                verdict = Verdict::Rejected(why);
            }
            let row = Row {
                setting,
                gain,
                verdict,
            };
            progress(&row.to_string());
            if row.verdict == Verdict::Faster {
                out.tunables = tunables;
            }
            out.confirmation = Some(row);
        }
        out.noise = m.defaults.noise();
        out.default_tok_s = speed(all.iter().map(|p| m.defaults.mean(*p)).sum());
        out.decode_tok_s = match &out.confirmation {
            Some(r) if r.verdict == Verdict::Faster => {
                out.default_tok_s * (1.0 + r.gain.unwrap_or(0.0))
            }
            _ => out.default_tok_s,
        };
        Ok(out)
    }

    /// The defaults with some settings changed.
    fn values<'a>(&self, set: impl IntoIterator<Item = (&'a str, i32)>) -> Vec<i32> {
        let mut v = self.defaults.clone();
        for (name, value) in set {
            if let Some(i) = self.tunables.iter().position(|t| t.name == name) {
                v[i] = value;
            }
        }
        v
    }
}

impl std::fmt::Display for Row {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:<22}", self.setting)?;
        match self.gain {
            Some(g) => write!(f, " {:>+6.1} %", g * 100.0)?,
            None => write!(f, " {:>8}", "-")?,
        }
        match &self.verdict {
            Verdict::Faster => write!(f, "  faster"),
            Verdict::NotFaster if self.gain.is_some_and(|g| g < -LEAST_GAIN) => {
                write!(f, "  slower")
            }
            Verdict::NotFaster => write!(f, "  no reliable gain"),
            Verdict::MuchSlower => write!(f, "  much slower, stopped early"),
            Verdict::Rejected(why) => write!(f, "  rejected: {why}"),
            Verdict::NotTried => write!(f, "  not tried, the time was up"),
        }
    }
}

/// The measurements of one sweep.
struct Measure<'a> {
    sweep: &'a Sweep,
    clock: &'a dyn Clock,
    references: Vec<Reference>,
    defaults: Defaults,
}

impl Measure<'_> {
    fn time_defaults(&mut self, rig: &mut dyn Rig, p: usize) -> Result<f64, EngineError> {
        let e = rig.engine(&self.sweep.defaults)?;
        match self.run(e, p, f64::INFINITY)? {
            Run::Took(ms) => {
                self.defaults.0[p].push(ms);
                Ok(ms)
            }
            Run::Differs(why) => Err(failed(format!(
                "two runs with the default settings do not compute the same: {why}"
            ))),
            Run::TooSlow => unreachable!("a run without a limit"),
        }
    }

    fn run(&self, e: &mut dyn Engine, p: usize, limit: f64) -> Result<Run, EngineError> {
        let prompt = &self.sweep.prompts[p];
        run(e, self.clock, prompt, &self.references[p], limit)
    }

    /// Compares the logits of every step on every prompt with the defaults'. Says what is different, or why
    /// the engine failed; `None` if nothing is.
    fn differs(&self, rig: &mut dyn Rig, values: &[i32]) -> Option<String> {
        for (prompt, expected) in self.sweep.prompts.iter().zip(&self.references) {
            let n = self.sweep.n_gen;
            let got = match rig.engine(values).and_then(|e| record(e, prompt, n)) {
                Ok(got) => got,
                Err(e) => return Some(e.to_string()),
            };
            if got.first != expected.first {
                return Some("other logits after the prompt".into());
            }
            let mut steps = got.steps.iter().zip(&expected.steps);
            if let Some(i) = steps.position(|(a, b)| a != b) {
                return Some(format!("other logits at step {i}"));
            }
        }
        None
    }

    /// Runs a candidate once on the first prompt, against the mean of the defaults on it.
    fn compare(&self, rig: &mut dyn Rig, values: &[i32]) -> (Option<f64>, Verdict) {
        let mean = self.defaults.mean(0);
        match self.run_candidate(rig, values, 0, mean * TOO_SLOW) {
            Ok(ms) => {
                let gain = mean / ms - 1.0;
                (Some(gain), self.judge(gain))
            }
            Err(v) => (None, v),
        }
    }

    fn run_candidate(
        &self,
        rig: &mut dyn Rig,
        values: &[i32],
        p: usize,
        limit: f64,
    ) -> Result<f64, Verdict> {
        match rig.engine(values).and_then(|e| self.run(e, p, limit)) {
            Ok(Run::Took(ms)) => Ok(ms),
            Ok(Run::TooSlow) => Err(Verdict::MuchSlower),
            Ok(Run::Differs(why)) => {
                // Perhaps from wrong weights in its RAM, which a change of settings does not read again.
                rig.discard();
                Err(Verdict::Rejected(why))
            }
            Err(e) => {
                rig.discard();
                Err(Verdict::Rejected(e.to_string()))
            }
        }
    }

    fn judge(&self, gain: f64) -> Verdict {
        if gain > self.defaults.noise().max(LEAST_GAIN) {
            Verdict::Faster
        } else {
            Verdict::NotFaster
        }
    }

    /// Runs a candidate and the defaults in turn, and compares these runs only. Which goes first changes, so
    /// that a machine that gets slower or faster meanwhile favours neither.
    fn confirm(
        &mut self,
        rig: &mut dyn Rig,
        values: &[i32],
        prompts: &[usize],
        rounds: usize,
    ) -> Result<(Option<f64>, Verdict), EngineError> {
        let (mut default, mut took) = (0.0, 0.0);
        for round in 0..rounds {
            for &p in prompts {
                for turn in 0..2 {
                    if (round + p + turn) % 2 == 0 {
                        default += self.time_defaults(rig, p)?;
                        continue;
                    }
                    let limit = self.defaults.mean(p) * TOO_SLOW;
                    match self.run_candidate(rig, values, p, limit) {
                        Ok(ms) => took += ms,
                        Err(v) => return Ok((None, v)),
                    }
                }
            }
        }
        let gain = default / took - 1.0;
        Ok((Some(gain), self.judge(gain)))
    }
}
