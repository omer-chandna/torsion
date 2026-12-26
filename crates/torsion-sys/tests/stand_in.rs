//! The thread that goes on with another's work while that one is stuck (`native/cpu/stand_in.h`). No GPU
//! needed. Nothing here depends on how soon a thread runs, only on that it does within `LONG`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::thread::sleep;
use std::time::{Duration, Instant};
use torsion_sys::cpu::StandIn;

const LONG: Duration = Duration::from_secs(60);
const PATIENCE: Duration = Duration::from_millis(1);

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !done() {
        assert!(t0.elapsed() < LONG, "{what}");
        sleep(Duration::from_millis(1));
    }
}

/// Adds one, in two steps that another thread's would get between.
fn count(n: &AtomicU64) {
    let v = n.load(Relaxed);
    std::hint::spin_loop();
    n.store(v + 1, Relaxed);
}

#[test]
fn work_goes_on_while_the_owner_is_stuck() {
    let n = Arc::new(AtomicU64::new(0));
    let theirs = n.clone();
    let mut s = StandIn::new(PATIENCE, move |_| count(&theirs)).unwrap();
    for _ in 0..3 {
        s.owned(|turn| {
            let before = n.load(Relaxed);
            turn.away(|| wait_until("nobody stood in", || n.load(Relaxed) > before + 3));
            // The owner is back, and has the turn for itself.
            let now = n.load(Relaxed);
            sleep(Duration::from_millis(20));
            assert_eq!(n.load(Relaxed), now);
        });
    }
}

#[test]
fn nobody_stands_in_for_an_owner_who_is_there() {
    let n = Arc::new(AtomicU64::new(0));
    let theirs = n.clone();
    let mut s = StandIn::new(PATIENCE, move |_| count(&theirs)).unwrap();
    sleep(Duration::from_millis(20));
    s.owned(|_| sleep(Duration::from_millis(50)));
    sleep(Duration::from_millis(20));
    assert_eq!(n.load(Relaxed), 0);
}

#[test]
fn coming_back_waits_for_the_work_and_says_so() {
    let (busy, done) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicU64::new(0)),
    );
    let (theirs, their_done) = (busy.clone(), done.clone());
    let mut s = StandIn::new(PATIENCE, move |wanted| {
        theirs.store(true, Relaxed);
        let t0 = Instant::now();
        while !wanted.get() && t0.elapsed() < LONG {
            std::hint::spin_loop();
        }
        sleep(Duration::from_millis(5));
        theirs.store(false, Relaxed);
        count(&their_done);
    })
    .unwrap();
    let t0 = Instant::now();
    s.owned(|turn| {
        turn.away(|| wait_until("nobody stood in", || busy.load(Relaxed)));
        assert!(!busy.load(Relaxed), "back before the work had returned");
    });
    assert!(done.load(Relaxed) > 0);
    assert!(t0.elapsed() < LONG, "the work was not told");
}

/// Both sides change the same data without locks of their own, at every phase of the other's.
#[test]
fn owner_and_stand_in_take_turns() {
    let shared = Arc::new(AtomicU64::new(0));
    let (theirs, their_count) = (Arc::new(AtomicU64::new(0)), shared.clone());
    let stood_in = theirs.clone();
    let mut s = StandIn::new(PATIENCE, move |wanted| {
        for _ in 0..200 {
            count(&their_count);
            stood_in.fetch_add(1, Relaxed);
            if wanted.get() {
                break;
            }
        }
    })
    .unwrap();
    let (mut ours, mut round) = (0, 0u64);
    let t0 = Instant::now();
    // At least so many rounds, and until the stand-in has worked a few times.
    while round < 200 || theirs.load(Relaxed) < 1000 {
        assert!(t0.elapsed() < LONG, "nobody stood in");
        s.owned(|turn| {
            for _ in 0..3 {
                count(&shared);
                ours += 1;
                // Mostly shorter than anyone's patience, now and then longer.
                let ms = if round % 10 == 0 { round % 50 } else { 0 };
                turn.away(|| sleep(Duration::from_millis(ms)));
            }
        });
        round += 1;
    }
    assert_eq!(shared.load(Relaxed), ours + theirs.load(Relaxed));
}

#[test]
fn it_can_be_destroyed_whenever_the_owner_is_there() {
    for round in 0..200u64 {
        let mut s = StandIn::new(PATIENCE, |_| {}).unwrap();
        if round % 4 > 0 {
            s.owned(|turn| {
                if round % 4 > 1 {
                    turn.away(|| sleep(Duration::from_micros(round * 20)));
                }
            });
        }
    }
    assert!(StandIn::new(Duration::ZERO, |_| {}).is_err());
}
