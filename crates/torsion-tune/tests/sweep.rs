//! The sweep with the toy engine and a clock that the engine itself moves.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::time::Duration;

use torsion_sys::engine::{
    Engine, EngineError, ExpertStats, ModelInfo, NativeEngine, Prefill, RoundIn, RoundOut, Snap,
    Status, Tunable, TunableKind, builtin_engines,
};
use torsion_tune::sweep::{Candidate, Clock, LiveRig, Outcome, Sweep, Verdict, candidates};

#[derive(Clone, Default)]
struct FakeClock(Rc<Cell<f64>>);

impl FakeClock {
    fn advance_ms(&self, ms: f64) {
        self.0.set(self.0.get() + ms);
    }
}

impl Clock for FakeClock {
    fn now(&self) -> Duration {
        Duration::from_secs_f64(self.0.get() / 1e3)
    }
}

/// Milliseconds per decoded token, by the values and the number of the run.
type Cost = Rc<dyn Fn(&[i32], usize) -> f64>;

/// What the engine does with a setting.
#[derive(Clone)]
struct Behaviour {
    ms: Cost,
    /// Values with which logits come out different, and at which position only (`None`: at each).
    wrong: Option<(usize, i32)>,
    wrong_at: Option<usize>,
    /// Values with which it cannot be created.
    refuses: Option<(usize, i32)>,
    /// Values with which a decode pass fails.
    breaks: Option<(usize, i32)>,
    /// Values to which a live engine fails to change, with an error of its own.
    sticks: Option<(usize, i32)>,
    live: Live,
    create_ms: f64,
}

/// What `set_tunables` takes.
#[derive(Clone, Copy, PartialEq)]
enum Live {
    Any,
    /// Only the values the engine has: it then only resets.
    Same,
    Nothing,
}

fn error(status: Status, message: &str) -> EngineError {
    EngineError {
        status,
        message: message.into(),
    }
}

struct Toy {
    inner: NativeEngine,
    clock: FakeClock,
    values: Vec<i32>,
    does: Behaviour,
    runs: Rc<Cell<usize>>,
    /// Passes by layer (2) and expert (3); goes on over runs, as the engine's statistics do.
    uses: Vec<u64>,
}

impl Toy {
    /// A pass at `pos`, with its logits or without.
    fn step(&mut self, pos: usize) {
        self.uses[pos % 3] += 1;
        self.uses[3 + 2] += 1;
        self.clock
            .advance_ms((self.does.ms)(&self.values, self.runs.get()));
    }
}

fn has(values: &[i32], which: Option<(usize, i32)>) -> bool {
    which.is_some_and(|(i, v)| values[i] == v)
}

impl Engine for Toy {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }
    fn prefill(
        &mut self,
        tokens: &[i32],
        start: usize,
        snaps: &[Snap],
        want_logits: bool,
    ) -> Result<Prefill, EngineError> {
        if start == 0 {
            self.runs.set(self.runs.get() + 1);
            // Reading a prompt takes longer than any decode: it must not count.
            self.clock.advance_ms(500.0);
        } else {
            self.step(start);
        }
        let mut p = self.inner.prefill(tokens, start, snaps, want_logits)?;
        if start > 0
            && has(&self.values, self.does.wrong)
            && self.does.wrong_at.is_none_or(|at| at == start)
            && let Some(l) = &mut p.logits
        {
            // The smallest change there is, which changes no token.
            l[0] = f32::from_bits(l[0].to_bits() ^ 1);
        }
        Ok(p)
    }
    fn forward(&mut self, tokens: &[i32], pos: usize) -> Result<Vec<i32>, EngineError> {
        if has(&self.values, self.does.breaks) {
            return Err(error(Status::Io, "a pass broke"));
        }
        self.step(pos);
        self.inner.forward(tokens, pos)
    }
    fn round(&mut self, r: &RoundIn) -> Result<RoundOut, EngineError> {
        self.inner.round(r)
    }
    fn commit(&mut self, n: usize) -> Result<(), EngineError> {
        self.inner.commit(n)
    }
    fn snapshot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.inner.snapshot(slot)
    }
    fn restore(&mut self, slot: usize) -> Result<(), EngineError> {
        self.inner.restore(slot)
    }
    fn drop_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.inner.drop_slot(slot)
    }
    fn profile(&mut self) -> Result<Vec<(f32, i32)>, EngineError> {
        self.inner.profile()
    }
    fn expert_stats(&mut self) -> Result<ExpertStats, EngineError> {
        Ok(ExpertStats {
            n_experts: 3,
            expert_uses: self.uses.clone(),
            ..ExpertStats::default()
        })
    }
    fn set_tunables(&mut self, values: &[i32]) -> Result<(), EngineError> {
        if has(values, self.does.sticks) {
            return Err(error(Status::Io, "a read failed"));
        }
        let takes = match self.does.live {
            Live::Any => true,
            Live::Same => values == self.values,
            Live::Nothing => false,
        };
        if !takes || has(values, self.does.refuses) {
            return Err(error(Status::Unsupported, "only at create"));
        }
        self.values = values.to_vec();
        Ok(())
    }
}

/// `cpu_threads` 0..16 and `lookahead` 0..4, default 0 and 1.
fn tunables() -> Vec<Tunable> {
    let t = |name: &str, max, default| Tunable {
        name: name.into(),
        kind: TunableKind::Int,
        min: 0,
        max,
        default,
    };
    vec![t("cpu_threads", 16, 0), t("lookahead", 4, 1)]
}

fn does(ms: impl Fn(&[i32], usize) -> f64 + 'static) -> Behaviour {
    Behaviour {
        ms: Rc::new(ms),
        wrong: None,
        refuses: None,
        wrong_at: None,
        breaks: None,
        sticks: None,
        live: Live::Any,
        create_ms: 0.0,
    }
}

struct Ran {
    out: Outcome,
    created: usize,
    clock: FakeClock,
    lines: Vec<String>,
}

fn sweep(set: &[(&str, i32)]) -> Sweep {
    Sweep {
        tunables: tunables(),
        defaults: vec![0, 1],
        candidates: set
            .iter()
            .map(|(n, v)| Candidate {
                name: (*n).into(),
                value: *v,
            })
            .collect(),
        prompts: vec![vec![1, 2, 3], vec![4, 5, 6, 7]],
        n_gen: 20,
        confirm_rounds: 2,
        until: Duration::from_secs(1000),
    }
}

fn try_run(s: &Sweep, does: Behaviour) -> Result<Ran, EngineError> {
    let clock = FakeClock::default();
    let runs = Rc::new(Cell::new(0));
    let mut created = 0;
    let lines = RefCell::new(Vec::new());
    let say = |l: &str| lines.borrow_mut().push(l.to_string());
    let create = |values: &[i32]| {
        created += 1;
        clock.advance_ms(does.create_ms);
        if has(values, does.refuses) {
            return Err(error(Status::Oom, "no room for the threads"));
        }
        let desc = builtin_engines()
            .into_iter()
            .find(|d| d.name() == "toy")
            .unwrap();
        Ok(Toy {
            inner: desc.create(Path::new("toy.gguf"), 256, &[])?,
            clock: clock.clone(),
            values: values.to_vec(),
            does: does.clone(),
            runs: runs.clone(),
            uses: vec![0; 6],
        })
    };
    let mut rig = LiveRig::new(create, say);
    let out = s.run(&mut rig, &clock, &mut |l| say(l))?;
    drop(rig);
    Ok(Ran {
        out,
        created,
        clock,
        lines: lines.into_inner(),
    })
}

fn run(s: &Sweep, does: Behaviour) -> Ran {
    try_run(s, does).unwrap()
}

fn picked(set: &[(&str, i32)]) -> BTreeMap<String, i32> {
    set.iter().map(|(n, v)| ((*n).into(), *v)).collect()
}

#[test]
fn the_fastest_setting_wins() {
    let s = sweep(&[("cpu_threads", 6), ("cpu_threads", 8), ("cpu_threads", 2)]);
    let r = run(
        &s,
        does(|v, _| match v[0] {
            6 => 9.0,
            8 => 8.0,
            2 => 30.0,
            _ => 10.0,
        }),
    );
    assert_eq!(r.out.tunables, picked(&[("cpu_threads", 8)]));
    let verdicts: Vec<_> = r.out.rows.iter().map(|r| r.verdict.clone()).collect();
    assert_eq!(
        verdicts,
        [Verdict::Faster, Verdict::Faster, Verdict::MuchSlower]
    );
    // Only decoding is timed.
    assert!((r.out.default_tok_s - 100.0).abs() < 1e-6);
    assert!((r.out.decode_tok_s - 125.0).abs() < 1e-6);
    assert_eq!(r.created, 1, "one engine serves every candidate");
    assert!(r.lines.iter().any(|l| l.contains("cpu_threads 8")));
}

#[test]
fn gains_of_different_settings_are_confirmed_together() {
    let s = sweep(&[("cpu_threads", 8), ("lookahead", 2)]);
    let both = |v: &[i32]| v == [8, 2];
    let r = run(
        &s,
        does(move |v, _| {
            if both(v) {
                8.0
            } else if v == [0, 1] {
                10.0
            } else {
                9.0
            }
        }),
    );
    assert_eq!(
        r.out.tunables,
        picked(&[("cpu_threads", 8), ("lookahead", 2)])
    );
    // Each faster alone, slower together.
    let r = run(
        &s,
        does(move |v, _| {
            if both(v) {
                11.0
            } else if v == [0, 1] {
                10.0
            } else {
                9.0
            }
        }),
    );
    assert!(r.out.tunables.is_empty(), "{:?}", r.out);
    assert_eq!(r.out.confirmation.unwrap().verdict, Verdict::NotFaster);
    assert_eq!(r.out.decode_tok_s, r.out.default_tok_s);
}

#[test]
fn a_candidate_with_other_logits_is_rejected() {
    let s = sweep(&[("cpu_threads", 8), ("cpu_threads", 6)]);
    let mut d = does(|v, _| match v[0] {
        8 => 1.0,
        6 => 9.0,
        _ => 10.0,
    });
    d.wrong = Some((0, 8));
    let r = run(&s, d);
    let Verdict::Rejected(why) = &r.out.rows[0].verdict else {
        panic!("{:?}", r.out.rows[0]);
    };
    assert!(why.contains("logits"), "{why}");
    assert_eq!(r.out.tunables, picked(&[("cpu_threads", 6)]));
}

/// What the last layer computes at a step reaches the logits of that step and nothing later: the end of a
/// run does not show it.
#[test]
fn a_winner_with_other_logits_at_one_step_is_rejected() {
    let mut d = does(|v, _| if v[0] == 8 { 8.0 } else { 10.0 });
    d.wrong = Some((0, 8));
    d.wrong_at = Some(10);
    let r = run(&sweep(&[("cpu_threads", 8)]), d);
    assert!(r.out.tunables.is_empty(), "{:?}", r.out);
    let Verdict::Rejected(why) = r.out.confirmation.unwrap().verdict else {
        panic!("{:?}", r.out.rows);
    };
    assert!(why.contains("step"), "{why}");
    assert_eq!(r.out.decode_tok_s, r.out.default_tok_s);
}

/// An engine that computed something else may hold wrong weights: a reset does not read them again.
#[test]
fn an_engine_that_computed_something_else_is_not_used_again() {
    let mut d = does(|v, _| if v[0] == 6 { 9.0 } else { 10.0 });
    d.wrong = Some((0, 8));
    let r = run(&sweep(&[("cpu_threads", 8), ("cpu_threads", 6)]), d);
    assert!(matches!(r.out.rows[0].verdict, Verdict::Rejected(_)));
    assert_eq!(r.created, 2);
    assert_eq!(r.out.tunables, picked(&[("cpu_threads", 6)]));
}

/// Loading the model again takes its time. If it is because a change went wrong, the user hears why; that an
/// engine cannot change a setting is no fault.
#[test]
fn a_change_that_goes_wrong_is_reported() {
    let set = [("cpu_threads", 8)];
    let mut d = does(|v, _| if v[0] == 8 { 8.0 } else { 10.0 });
    d.sticks = Some((0, 8));
    let r = run(&sweep(&set), d.clone());
    assert!(r.lines.iter().any(|l| l.contains("a read failed")));
    assert_eq!(r.out.tunables, picked(&set), "created again, it runs");
    d.sticks = None;
    d.live = Live::Same;
    let r = run(&sweep(&set), d);
    assert!(!r.lines.iter().any(|l| l.contains("only at create")));
}

#[test]
fn a_candidate_whose_engine_fails_is_rejected_and_the_sweep_goes_on() {
    let set = [("cpu_threads", 8), ("cpu_threads", 6)];
    let ms = |v: &[i32], _: usize| if v[0] == 6 { 9.0 } else { 10.0 };
    for at_create in [true, false] {
        let mut d = does(ms);
        if at_create {
            d.refuses = Some((0, 8));
        } else {
            d.breaks = Some((0, 8));
        }
        let r = run(&sweep(&set), d);
        let Verdict::Rejected(why) = &r.out.rows[0].verdict else {
            panic!("{:?}", r.out.rows[0]);
        };
        let want = if at_create { "no room" } else { "a pass broke" };
        assert!(why.contains(want), "{why}");
        assert_eq!(r.out.tunables, picked(&[("cpu_threads", 6)]));
        assert!(r.created > 1, "the failed engine is not used again");
    }
}

#[test]
fn an_engine_that_cannot_change_is_created_again() {
    let mut d = does(|v, _| if v[0] == 8 { 8.0 } else { 10.0 });
    d.live = Live::Nothing;
    let r = run(&sweep(&[("cpu_threads", 8)]), d);
    assert_eq!(r.out.tunables, picked(&[("cpu_threads", 8)]));
    assert!(r.created > 4);
}

/// Every run differs by up to 3 %, whatever the setting: nothing is reliably faster.
#[test]
fn noise_keeps_the_defaults() {
    let set: Vec<(&str, i32)> = (2..=16).map(|n| ("cpu_threads", n)).collect();
    for seed in 0..50 {
        let r = run(
            &sweep(&set),
            does(move |_, run| {
                let x = (run as u64 + 1000 * seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
                10.0 * (1.0 + 0.03 * (x as f64 / (1u64 << 24) as f64))
            }),
        );
        assert!(r.out.tunables.is_empty(), "seed {seed}: {:?}", r.out);
        assert_eq!(r.out.decode_tok_s, r.out.default_tok_s);
    }
}

/// The profile counts one run of each prompt with the defaults, whatever the sweep runs besides, also when
/// every engine is a new one.
#[test]
fn the_profile_counts_each_prompt_once() {
    for live in [Live::Any, Live::Nothing] {
        let mut d = does(|_, _| 10.0);
        d.live = live;
        let r = run(&sweep(&[("cpu_threads", 8), ("lookahead", 2)]), d);
        // 21 steps from position 3 on, and 21 from position 4 on.
        assert_eq!(r.out.expert_uses, [[14, 14, 14], [0, 0, 42]]);
    }
}

/// Reliable, but not worth leaving the defaults for.
#[test]
fn a_tiny_gain_keeps_the_defaults() {
    let r = run(
        &sweep(&[("cpu_threads", 8)]),
        does(|v, _| if v[0] == 8 { 9.92 } else { 10.0 }),
    );
    assert!(r.out.tunables.is_empty(), "{:?}", r.out);
}

/// Faster in the sweep but not when it is run again: luck.
#[test]
fn a_lucky_candidate_is_not_confirmed() {
    let r = run(
        &sweep(&[("cpu_threads", 8)]),
        // Two references, three runs of the defaults, one of the candidate; then the confirmation.
        does(|v, run| if v[0] == 8 && run <= 7 { 8.0 } else { 10.0 }),
    );
    assert_eq!(r.out.rows[0].verdict, Verdict::Faster);
    assert_eq!(r.out.confirmation.unwrap().verdict, Verdict::NotFaster);
    assert!(r.out.tunables.is_empty());
}

/// The machine gets slower during the sweep: the defaults it is compared with are taken in turn.
#[test]
fn a_drift_is_not_a_gain() {
    let set: Vec<(&str, i32)> = (2..=16).map(|n| ("cpu_threads", n)).collect();
    for slope in [-0.004, 0.004] {
        let r = run(
            &sweep(&set),
            does(move |_, run| 10.0 * (1.0 + slope * run as f64)),
        );
        assert!(r.out.tunables.is_empty(), "{:?}", r.out);
    }
}

#[test]
fn the_sweep_ends_in_time_and_keeps_what_it_has_confirmed() {
    let set: Vec<(&str, i32)> = (2..=16).map(|n| ("cpu_threads", n)).collect();
    let mut s = sweep(&set);
    // A run takes 0.7 s: 5 before the candidates, 4 for each round of confirming, of which one must fit.
    s.until = Duration::from_secs(10);
    let r = run(&s, does(|v, _| if v[0] == 2 { 9.0 } else { 10.0 }));
    assert_eq!(r.out.tunables, picked(&[("cpu_threads", 2)]));
    assert_eq!(r.out.rows.len(), set.len());
    assert_eq!(r.out.rows.last().unwrap().verdict, Verdict::NotTried);
    assert!(r.clock.now() <= s.until, "{:?}", r.clock.now());
    assert!(r.clock.now() > Duration::from_secs(8), "it uses the time");
}

/// A candidate that needs a new engine takes the time to create it, and to create one for the defaults
/// again, also when it is confirmed.
#[test]
fn creating_engines_counts_towards_the_time() {
    let set: Vec<(&str, i32)> = (2..=16).map(|n| ("cpu_threads", n)).collect();
    let mut d = does(|v, _| if v[0] == 2 { 9.0 } else { 10.0 });
    d.live = Live::Same;
    d.create_ms = 5000.0;
    let mut s = sweep(&set);
    // The first engine and 5 runs take 8.5 s.
    for (until, found) in [(30, false), (60, true), (90, true)] {
        s.until = Duration::from_secs(until);
        let r = run(&s, d.clone());
        assert!(r.clock.now() <= s.until, "{until}: {:?}", r.clock.now());
        assert_eq!(!r.out.tunables.is_empty(), found, "{until}: {:?}", r.out);
    }
    // One that can change is created once, and 30 s are enough.
    d.live = Live::Any;
    s.until = Duration::from_secs(30);
    let r = run(&s, d);
    assert_eq!(r.created, 1);
    assert_eq!(r.out.tunables, picked(&[("cpu_threads", 2)]));
}

/// A change that goes wrong costs the engine. If there is no time left to try the candidate with a new one,
/// what was found before is still confirmed in time, on an engine that has to be created first.
#[test]
fn an_engine_lost_to_a_failed_change_counts_towards_the_time() {
    let mut d = does(|v, _| if v[0] == 2 { 9.0 } else { 10.0 });
    d.sticks = Some((0, 3));
    d.create_ms = 5000.0;
    let mut s = sweep(&[("cpu_threads", 2), ("cpu_threads", 3)]);
    let mut met = 0;
    // From too little time for the first candidate to enough for both.
    for quarters in 60..240 {
        s.until = Duration::from_millis(250 * quarters);
        let r = run(&s, d.clone());
        assert!(
            r.clock.now() <= s.until,
            "{:?}: {:?}, {:?}",
            s.until,
            r.clock.now(),
            r.out
        );
        let lost = r.lines.iter().any(|l| l.contains("a read failed"));
        if lost && r.out.rows[1].verdict == Verdict::NotTried {
            assert_eq!(r.out.tunables, picked(&[("cpu_threads", 2)]));
            met += 1;
        }
    }
    assert!(met > 0, "the case did not come up");
}

/// With every expert in VRAM all candidates would be the same engine, loaded again for each. The profile and
/// the speed are still measured.
#[test]
fn nothing_is_tried_with_every_expert_in_vram() {
    assert!(!candidates(&tunables(), 8, false).is_empty());
    let mut s = sweep(&[]);
    s.candidates = candidates(&tunables(), 8, true);
    let mut d = does(|_, _| 10.0);
    d.live = Live::Same;
    let r = run(&s, d);
    assert_eq!(r.created, 1);
    assert_eq!((r.out.tunables.len(), r.out.rows.len()), (0, 0));
    assert!((r.out.decode_tok_s - 100.0).abs() < 1e-6);
    assert_eq!(r.out.expert_uses.len(), 2);
}

#[test]
fn the_defaults_must_work() {
    let mut d = does(|_, _| 10.0);
    d.breaks = Some((0, 0));
    let e = try_run(&sweep(&[("cpu_threads", 8)]), d).err().unwrap();
    assert!(e.to_string().contains("a pass broke"), "{e}");
}

#[test]
fn candidates_are_what_the_engine_has_and_the_machine_can() {
    let c = candidates(&tunables(), 8, false);
    assert!(c.iter().all(|c| {
        let t = &tunables()[if c.name == "cpu_threads" { 0 } else { 1 }];
        (t.min..=t.max).contains(&c.value) && c.value != t.default
    }));
    let threads = |cores| -> Vec<i32> {
        candidates(&tunables(), cores, false)
            .iter()
            .filter(|c| c.name == "cpu_threads")
            .map(|c| c.value)
            .collect()
    };
    assert_eq!(threads(6), [6, 5, 3, 2]);
    assert_eq!(threads(8), [8, 7, 3, 2]);
    assert_eq!(threads(4), [3, 2]);
    assert_eq!(threads(1), [0; 0]);
    assert_eq!(candidates(&[], 8, false), []);
    let other = Tunable {
        name: "chunk".into(),
        ..tunables()[0].clone()
    };
    assert_eq!(candidates(&[other], 8, false), []);
}
