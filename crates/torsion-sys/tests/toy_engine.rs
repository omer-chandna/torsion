//! The CPU toy engine through the safe wrapper: no GPU needed.

use std::path::Path;

use torsion_sys::engine::{
    Engine, EngineDesc, EngineError, NativeEngine, RoundIn, RoundKind, Snap, Status,
    builtin_engines,
};

const VOCAB: i32 = 64;

fn toy_desc() -> EngineDesc {
    builtin_engines()
        .into_iter()
        .find(|d| d.name() == "toy")
        .expect("toy engine is registered")
}

fn toy() -> NativeEngine {
    toy_desc()
        .create(Path::new("toy.gguf"), 256, &[])
        .expect("toy engine creates")
}

fn prompt() -> Vec<i32> {
    (0..10).map(|i| (i * 7 + 3) % VOCAB).collect()
}

fn mtp_round(g: i32, k: usize) -> RoundIn {
    RoundIn {
        g,
        kind: RoundKind::Mtp,
        k: 0,
        k_mtp: k,
        lookup: Vec::new(),
    }
}

#[test]
fn toy_is_registered() {
    let desc = toy_desc();
    assert_eq!(desc.name(), "toy");
    assert_eq!(desc.backend(), "cpu");
    assert_eq!(desc.architectures(), vec!["toy".to_string()]);
    let e = toy();
    let info = e.info();
    assert_eq!(info.vocab, 64);
    assert!(info.has_mtp);
    assert!(info.max_cols >= 16);
}

#[test]
fn toy_forward_is_deterministic() {
    let mut a = toy();
    let mut b = toy();
    let p = prompt();
    let pa = a.prefill(&p, 0, &[], true).unwrap();
    let pb = b.prefill(&p, 0, &[], true).unwrap();
    assert_eq!(pa.first, pb.first);
    assert_eq!(pa.logits, pb.logits);
    let logits = pa.logits.unwrap();
    assert_eq!(logits.len(), VOCAB as usize);
    let best = logits
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.total_cmp(y.1))
        .unwrap()
        .0;
    assert_eq!(best as i32, pa.first);
    let cols = [pa.first, 5, 9, 11];
    assert_eq!(
        a.forward(&cols, p.len()).unwrap(),
        b.forward(&cols, p.len()).unwrap()
    );
    // The rule: next token at position q is (31*t[q-1] + 7*t[q-2] + t[q-3] + q) % 64.
    let t: Vec<i32> = p.iter().copied().chain([pa.first]).collect();
    let q = t.len();
    let want = (31 * t[q - 1] + 7 * t[q - 2] + t[q - 3] + q as i32) % VOCAB;
    assert_eq!(a.forward(&[pa.first], p.len()).unwrap(), vec![want]);
}

#[test]
fn toy_round_target_equals_forward() {
    let mut e = toy();
    let p = prompt();
    let g = e.prefill(&p, 0, &[], false).unwrap().first;
    let out = e.round(&mtp_round(g, 5)).unwrap();
    assert_eq!(out.k, 5);
    assert_eq!(out.draft.len(), 6);
    assert_eq!(out.target.len(), 6);
    assert_eq!(out.draft[0], g);
    assert!(!out.gate_rejected);
    assert_eq!(
        (out.first_ms, out.chain_ms, out.verify_ms),
        (3.0, 8.0, 25.0)
    );
    e.commit(out.k + 1).unwrap();
    // Same columns through forward (rewinding to the prompt end).
    let fwd = e.forward(&out.draft, p.len()).unwrap();
    assert_eq!(fwd, out.target);
}

#[test]
fn toy_snapshot_restore_roundtrip() {
    let mut e = toy();
    let p = prompt();
    let snaps = [Snap { pos: 4, slot: 2 }, Snap { pos: 10, slot: 3 }];
    let first = e.prefill(&p, 0, &snaps, false).unwrap().first;
    let cols = [first, 17, 23];
    let want = e.forward(&cols, p.len()).unwrap();

    // Restore the slot taken inside the pass at pos 4, then finish the prompt.
    e.restore(2).unwrap();
    let again = e.prefill(&p, 4, &[], false).unwrap();
    assert_eq!(again.first, first);
    assert_eq!(e.forward(&cols, p.len()).unwrap(), want);

    // An explicit snapshot at the committed end round-trips too.
    e.snapshot(0).unwrap();
    let out = e.round(&mtp_round(first, 3)).unwrap();
    e.commit(out.k + 1).unwrap();
    e.restore(0).unwrap();
    assert_eq!(e.forward(&cols, p.len()).unwrap(), want);
    e.drop_slot(0).unwrap();
    assert_eq!(e.restore(0).unwrap_err().status, Status::Invalid);
}

#[test]
fn bad_slot_is_invalid_with_message() {
    let mut e = toy();
    e.prefill(&prompt(), 0, &[], false).unwrap();
    let err: EngineError = e.snapshot(99).unwrap_err();
    assert_eq!(err.status, Status::Invalid);
    assert!(err.message.contains("slot 99"), "message: {}", err.message);
    let err = e.restore(99).unwrap_err();
    assert_eq!(err.status, Status::Invalid);
    assert!(err.message.contains("slot 99"), "message: {}", err.message);
    let err = e.prefill(&prompt(), 0, &[Snap { pos: 5, slot: 77 }], false);
    assert!(err.unwrap_err().message.contains("slot 77"));
}

#[test]
fn round_without_commit_is_invalid() {
    let mut e = toy();
    let g = e.prefill(&prompt(), 0, &[], false).unwrap().first;
    let out = e.round(&mtp_round(g, 2)).unwrap();
    let err = e.round(&mtp_round(out.target[0], 2)).unwrap_err();
    assert_eq!(err.status, Status::Invalid);
    assert!(err.message.contains("commit"), "message: {}", err.message);
    assert_eq!(
        e.forward(&[1], 3).unwrap_err().status,
        Status::Invalid,
        "forward also needs the round committed"
    );
    e.commit(1).unwrap();
    e.round(&mtp_round(out.target[0], 2)).unwrap();
}
