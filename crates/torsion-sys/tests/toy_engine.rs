//! The CPU toy engine through the safe wrapper: no GPU needed.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use torsion_sys::engine::{
    Engine, EngineDesc, EngineError, NativeEngine, RoundIn, RoundKind, Snap, Status,
    builtin_engines,
};
use torsion_sys::{HostIo, Placement, ShardIo};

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
    let mut c = toy();
    c.prefill(&p, 0, &[], false).unwrap();
    assert_eq!(c.forward(&[pa.first], p.len()).unwrap(), vec![want]);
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
    // The same columns through forward on a second fresh engine.
    let mut other = toy();
    other.prefill(&p, 0, &[], false).unwrap();
    assert_eq!(other.forward(&out.draft, p.len()).unwrap(), out.target);
}

#[test]
fn toy_snapshot_restore_roundtrip() {
    let mut e = toy();
    let p = prompt();
    let snaps = [Snap { pos: 4, slot: 2 }, Snap { pos: 7, slot: 3 }];
    let first = e.prefill(&p, 0, &snaps, false).unwrap().first;
    let cols = [first, 17, 23];
    let want = e.forward(&cols, p.len()).unwrap();

    // Restore a slot taken inside the pass, then finish the prompt.
    for (slot, start) in [(2, 4), (3, 7)] {
        e.restore(slot).unwrap();
        let again = e.prefill(&p, start, &[], false).unwrap();
        assert_eq!(again.first, first);
        assert_eq!(e.forward(&cols, p.len()).unwrap(), want);
    }

    // An explicit snapshot at the committed end round-trips too.
    e.restore(3).unwrap();
    e.prefill(&p, 7, &[], false).unwrap();
    e.snapshot(0).unwrap();
    let out = e.round(&mtp_round(first, 3)).unwrap();
    e.commit(out.k + 1).unwrap();
    e.restore(0).unwrap();
    assert_eq!(e.forward(&cols, p.len()).unwrap(), want);
    e.drop_slot(0).unwrap();
    assert_eq!(e.restore(0).unwrap_err().status, Status::Invalid);
}

/// A slot holds only the recurrent state, so restore fails once a later pass has rewritten a
/// position of the slot's prefix in the KV cache (engine.h, restore), as qwen35 refuses it.
#[test]
fn restore_refuses_a_prefix_the_kv_cache_no_longer_holds() {
    let mut e = toy();
    let p = prompt();
    e.prefill(&p, 0, &[Snap { pos: 6, slot: 0 }], false)
        .unwrap();
    // Positions from 3 on are rewritten by a prompt that shares only [0, 3).
    let mut other = p.clone();
    other[3] = (other[3] + 1) % VOCAB;
    e.prefill(&other, 0, &[], false).unwrap();
    let err = e.restore(0).unwrap_err();
    assert_eq!(err.status, Status::Invalid);
    assert!(
        err.message.contains("no longer holds"),
        "message: {}",
        err.message
    );

    // A pass that leaves the prefix alone keeps the slot restorable, also after a round whose
    // columns were rejected.
    e.prefill(&p, 0, &[Snap { pos: 6, slot: 0 }], false)
        .unwrap();
    let first = e.forward(&[1], p.len()).unwrap()[0];
    let out = e.round(&mtp_round(first, 3)).unwrap();
    e.commit(1).unwrap();
    assert!(out.k >= 1);
    e.restore(0).unwrap();
    e.prefill(&p, 6, &[], false).unwrap();

    // A forward from a restored position rewrites what follows it.
    e.prefill(
        &p,
        0,
        &[Snap { pos: 4, slot: 1 }, Snap { pos: 8, slot: 2 }],
        false,
    )
    .unwrap();
    e.restore(1).unwrap();
    e.forward(&[(p[4] + 1) % VOCAB], 4).unwrap();
    assert_eq!(e.restore(2).unwrap_err().status, Status::Invalid);
    e.restore(1).unwrap();
}

/// A prefill from start > 0 continues the sequence the engine holds: tokens [0, start) must equal
/// it, and no round may be pending (as qwen35 checks).
#[test]
fn prefill_from_start_checks_the_sequence_it_continues() {
    let mut e = toy();
    let p = prompt();
    e.prefill(&p, 0, &[Snap { pos: 5, slot: 0 }], false)
        .unwrap();
    e.restore(0).unwrap();
    let mut other = p.clone();
    other[2] = (other[2] + 1) % VOCAB;
    let err = e.prefill(&other, 5, &[], false).unwrap_err();
    assert_eq!(err.status, Status::Invalid);
    assert!(
        err.message.contains("differ from the sequence"),
        "message: {}",
        err.message
    );
    e.prefill(&p, 5, &[], false).unwrap();

    // A pending round: refused even where the start matches the engine's length.
    let first = e.forward(&[1], p.len()).unwrap()[0];
    let out = e.round(&mtp_round(first, 2)).unwrap();
    let held: Vec<i32> = p
        .iter()
        .copied()
        .chain([1])
        .chain(out.draft[..=out.k].iter().copied())
        .collect();
    let mut longer = held.clone();
    longer.push(5);
    let err = e.prefill(&longer, held.len(), &[], false).unwrap_err();
    assert_eq!(err.status, Status::Invalid);
    assert!(err.message.contains("commit"), "message: {}", err.message);
}

#[test]
fn forward_only_at_committed_end() {
    let mut e = toy();
    let p = prompt();
    e.prefill(&p, 0, &[], false).unwrap();
    for pos in [p.len() - 1, p.len() + 1, 0] {
        let err = e.forward(&[1], pos).unwrap_err();
        assert_eq!(err.status, Status::Invalid);
        let want = format!("pos {pos} is not the committed end {}", p.len());
        assert!(err.message.contains(&want), "message: {}", err.message);
    }
    e.forward(&[1], p.len()).unwrap();
    // The committed end moved: the old pos is now behind it.
    assert_eq!(
        e.forward(&[1], p.len()).unwrap_err().status,
        Status::Invalid
    );
}

fn gated(g: i32, k: usize, k_mtp: usize, lookup: Vec<i32>) -> RoundIn {
    RoundIn {
        g,
        kind: RoundKind::LookupGated,
        k,
        k_mtp,
        lookup,
    }
}

#[test]
fn gated_round_preconditions_and_gate() {
    let p = prompt();
    let fresh = || {
        let mut e = toy();
        let g = e.prefill(&p, 0, &[], false).unwrap().first;
        (e, g)
    };
    let (mut e, g) = fresh();
    for (k, k_mtp) in [(2, 0), (0, 3)] {
        let err = e.round(&gated(g, k, k_mtp, vec![1, 2])).unwrap_err();
        assert_eq!(err.status, Status::Invalid, "k {k} k_mtp {k_mtp}");
    }
    // What the MTP head proposes for this state.
    let mtp = e.round(&mtp_round(g, 3)).unwrap();
    assert_eq!(mtp.k, 3);

    // Agreeing lookup: the gate opens, k lookup drafts are used.
    let (mut e, g) = fresh();
    let agree = vec![mtp.draft[1], 40];
    let out = e.round(&gated(g, 2, 3, agree.clone())).unwrap();
    assert!(!out.gate_rejected);
    assert_eq!(out.k, 2);
    assert_eq!(&out.draft[1..], &agree[..]);

    // Disagreeing lookup: rejected, k_mtp MTP drafts instead.
    let (mut e, g) = fresh();
    let out = e
        .round(&gated(g, 2, 3, vec![(mtp.draft[1] + 1) % VOCAB, 40]))
        .unwrap();
    assert!(out.gate_rejected);
    assert_eq!(out.k, 3);
    assert_eq!(out.draft, mtp.draft);
}

#[test]
fn lookup_round_reports_first_ms() {
    let mut e = toy();
    let g = e.prefill(&prompt(), 0, &[], false).unwrap().first;
    let out = e
        .round(&RoundIn {
            g,
            kind: RoundKind::Lookup,
            k: 2,
            k_mtp: 0,
            lookup: vec![1, 2],
        })
        .unwrap();
    assert_eq!(out.k, 2);
    assert!(!out.gate_rejected);
    assert_eq!(
        (out.first_ms, out.chain_ms, out.verify_ms),
        (3.0, 0.0, 22.0)
    );
}

#[test]
fn partial_acceptance_then_commit_continues() {
    let p = prompt();
    let mut e = toy();
    let g = e.prefill(&p, 0, &[], false).unwrap().first;
    let out = e.round(&mtp_round(g, 5)).unwrap();
    // The head is wrong where position % 5 == 4 (position 14 here).
    let accepted = (0..out.k)
        .take_while(|&i| out.draft[i + 1] == out.target[i])
        .count();
    assert!(accepted < out.k, "accepted {accepted} of {}", out.k);
    assert_eq!(accepted, 3);
    e.commit(accepted + 1).unwrap();

    let g2 = out.target[accepted];
    let next = e.round(&mtp_round(g2, 2)).unwrap();
    // A fresh engine fed the committed columns agrees on what follows.
    let mut other = toy();
    other.prefill(&p, 0, &[], false).unwrap();
    let mut cols = out.draft[..=accepted].to_vec();
    cols.push(g2);
    let fwd = other.forward(&cols, p.len()).unwrap();
    assert_eq!(fwd[accepted + 1], next.target[0]);
}

#[test]
fn commit_out_of_range_is_invalid() {
    let mut e = toy();
    let g = e.prefill(&prompt(), 0, &[], false).unwrap().first;
    assert_eq!(e.commit(1).unwrap_err().status, Status::Invalid, "no round");
    e.round(&mtp_round(g, 2)).unwrap();
    assert_eq!(e.commit(0).unwrap_err().status, Status::Invalid);
    assert_eq!(e.commit(4).unwrap_err().status, Status::Invalid);
    e.commit(3).unwrap();
    assert_eq!(e.commit(1).unwrap_err().status, Status::Invalid, "twice");
}

#[test]
fn bad_snapshot_positions_are_invalid() {
    let mut e = toy();
    let p = prompt();
    let snap = |pos, slot| Snap { pos, slot };
    let n = p.len();
    for snaps in [
        vec![snap(n, 0)],
        vec![snap(0, 0)],
        vec![snap(7, 0), snap(4, 1)],
        vec![snap(4, 0), snap(4, 1)],
    ] {
        let err = e.prefill(&p, 0, &snaps, false).unwrap_err();
        assert_eq!(err.status, Status::Invalid, "{snaps:?}");
    }
    // With a restored prefix, pos <= start is refused too.
    e.prefill(&p, 0, &[snap(4, 2)], false).unwrap();
    e.restore(2).unwrap();
    let err = e.prefill(&p, 4, &[snap(4, 0)], false).unwrap_err();
    assert_eq!(err.status, Status::Invalid);
    e.prefill(&p, 4, &[snap(5, 0)], false).unwrap();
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
        e.forward(&[1], 13).unwrap_err().status,
        Status::Invalid,
        "forward also needs the round committed"
    );
    e.commit(1).unwrap();
    e.round(&mtp_round(out.target[0], 2)).unwrap();
}

/// After restore, the next pass must be prefill (from the restored position) or forward: a round
/// first is refused, whatever the engine (engine.h, restore).
#[test]
fn round_after_restore_needs_prefill_or_forward() {
    let mut e = toy();
    let p = prompt();
    let first = e
        .prefill(&p, 0, &[Snap { pos: 4, slot: 1 }], false)
        .unwrap()
        .first;
    e.snapshot(0).unwrap();

    e.restore(0).unwrap();
    let err = e.round(&mtp_round(first, 2)).unwrap_err();
    assert_eq!(err.status, Status::Invalid);
    assert!(err.message.contains("restore"), "message: {}", err.message);
    // A failed forward does not lift the rule; a forward that runs does.
    assert!(e.forward(&[first], p.len() + 1).is_err());
    assert_eq!(
        e.round(&mtp_round(first, 2)).unwrap_err().status,
        Status::Invalid
    );
    let next = e.forward(&[first], p.len()).unwrap()[0];
    let out = e.round(&mtp_round(next, 2)).unwrap();
    e.commit(out.k + 1).unwrap();

    // So does a prefill from the restored position.
    e.restore(1).unwrap();
    assert_eq!(
        e.round(&mtp_round(first, 2)).unwrap_err().status,
        Status::Invalid
    );
    let again = e.prefill(&p, 4, &[], false).unwrap().first;
    assert_eq!(again, first);
    e.round(&mtp_round(again, 2)).unwrap();
}

/// A tunables slice must hold one value per tunable (or none, for the defaults): the engine reads
/// as many values as it declares.
#[test]
fn tunables_of_the_wrong_length_are_refused() {
    let desc = toy_desc();
    assert!(desc.tunables().is_empty());
    let Err(err) = desc.create(Path::new("toy.gguf"), 256, &[1]) else {
        panic!("one value for no tunables is refused");
    };
    assert_eq!(err.status, Status::Invalid);
    assert!(err.message.contains("tunable"), "{err}");
    let err = desc
        .vram_bytes(Path::new("toy.gguf"), 256, &[1, 2])
        .unwrap_err();
    assert_eq!(err.status, Status::Invalid);
}

// ---------------------------------------------------------------------------------------------
// ABI v3: placement, host reads, expert stats, greedy-only engines

fn test_file(dir: &Path, name: &str, len: usize) -> (PathBuf, Vec<u8>) {
    let data: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
    let path = dir.join(name);
    std::fs::write(&path, &data).unwrap();
    (path, data)
}

/// 3 layers x 4 experts: layer l starts `l` experts in RAM, the rest in the file tier.
fn placement(path: &Path) -> Placement {
    let mut p = Placement::new(vec![path.to_path_buf()]);
    p.vram_expert_bytes = 1 << 20;
    p.ram_expert_bytes = 2 << 20;
    p.ram_pageable_bytes = 3 << 20;
    p.n_moe_layers = 3;
    p.n_experts = 4;
    p.expert_tier = (0..12).map(|i| if i % 4 < i / 4 { 1 } else { 2 }).collect();
    p
}

/// Created with a placement and a host io, the toy engine reads 100 bytes at offset 1120 (not
/// sector aligned) of file 0 through `read_at`, and reports what it saw through `expert_stats`.
#[test]
fn toy_reads_through_the_host_io_and_reports_the_placement() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = test_file(dir.path(), "m.bin", 20_000);
    let p = placement(&path);
    let io: Arc<dyn HostIo> = Arc::new(ShardIo::open(&p.files).unwrap());
    let mut e = toy_desc()
        .create_with(&path, 256, &[], Some(&p), Some(io))
        .expect("toy engine creates with a placement");
    let stats = e.expert_stats().unwrap();
    let sum: u64 = data[1120..1220].iter().map(|b| *b as u64).sum();
    assert_eq!(stats.hits, [sum, 3, 1]);
    assert_eq!(stats.bytes_in, [0, 0, 100]);
    assert_eq!(
        stats.layer_hits,
        vec![[0, 0, 4], [0, 1, 3], [0, 2, 2]],
        "the tier bytes reach the engine"
    );
    assert_eq!(
        (stats.ram_pinned_bytes, stats.ram_pageable_bytes),
        (2 << 20, 3 << 20),
        "the sizes of the RAM tier reach the engine and come back"
    );
    // The engine still decodes.
    assert!(e.prefill(&prompt(), 0, &[], false).is_ok());
}

#[test]
fn engines_without_experts_report_unsupported_stats() {
    let mut e = toy();
    let err = e.expert_stats().unwrap_err();
    assert_eq!(err.status, Status::Unsupported, "{err}");
    // NULL placement and io: the plain create.
    assert!(e.prefill(&prompt(), 0, &[], false).is_ok());
}

/// A host io that fails (or panics) makes create fail with an error status; the panic does not
/// cross the C boundary.
#[test]
fn host_io_failures_and_panics_are_errors() {
    struct Bad(bool, AtomicUsize);
    impl HostIo for Bad {
        fn read_at(&self, _: i32, _: u64, _: &mut [u8]) -> io::Result<()> {
            self.1.fetch_add(1, Ordering::SeqCst);
            if self.0 {
                panic!("host io panics");
            }
            Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short"))
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = test_file(dir.path(), "m.bin", 100);
    let p = placement(&path);
    for panics in [false, true] {
        let bad = Arc::new(Bad(panics, AtomicUsize::new(0)));
        let Err(err) = toy_desc().create_with(&path, 256, &[], Some(&p), Some(bad.clone())) else {
            panic!("a failing read fails create");
        };
        assert_eq!(err.status, Status::Io, "{err}");
        assert_eq!(bad.1.load(Ordering::SeqCst), 1);
    }
}

/// `ShardIo` reads any range, not only sector-aligned ones, across shards and in pieces longer than
/// its bounce buffer; a range past the end of the file is an error, never a partial fill. Several
/// threads read at once.
#[test]
fn shard_io_reads_any_range_concurrently() {
    let dir = tempfile::tempdir().unwrap();
    let (a, da) = test_file(dir.path(), "a.bin", 9 << 20);
    let (b, db) = test_file(dir.path(), "b.bin", 5000);
    let io = Arc::new(ShardIo::open(&[a, b]).unwrap());
    let mut buf = vec![0u8; 1];
    io.read_at(0, 4097, &mut buf).unwrap();
    assert_eq!(buf, &da[4097..4098]);
    let mut big = vec![0u8; (6 << 20) + 17];
    io.read_at(0, 1120, &mut big).unwrap();
    assert_eq!(big[..], da[1120..1120 + big.len()]);
    let mut tail = vec![0u8; 100];
    io.read_at(1, 4900, &mut tail).unwrap();
    assert_eq!(tail, &db[4900..]);
    let mut over = vec![0u8; 101];
    let err = io.read_at(1, 4900, &mut over).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    assert!(io.read_at(0, 9 << 20, &mut [0u8; 1]).is_err());
    assert!(io.read_at(2, 0, &mut [0u8; 1]).is_err());
    assert!(io.read_at(-1, 0, &mut [0u8; 1]).is_err());
    io.read_at(0, 5, &mut []).unwrap();
    let da = Arc::new(da);
    let handles: Vec<_> = (0..4u64)
        .map(|t| {
            let (io, da) = (io.clone(), da.clone());
            std::thread::spawn(move || {
                for i in 0..50u64 {
                    let off = (t * 7919 + i * 104_729) % (8 << 20) + 1;
                    let len = ((i * 37 + t) % 9000 + 1) as usize;
                    let mut buf = vec![0u8; len];
                    io.read_at(0, off, &mut buf).unwrap();
                    assert_eq!(buf[..], da[off as usize..off as usize + len]);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn placement_with_a_wrong_tier_array_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = test_file(dir.path(), "m.bin", 100);
    let mut p = placement(&path);
    p.expert_tier.pop();
    let Err(err) = toy_desc().create_with(&path, 256, &[], Some(&p), None) else {
        panic!("a tier array of the wrong size is refused");
    };
    assert_eq!(err.status, Status::Invalid);
    assert!(err.message.contains("expert_tier"), "{err}");
}

#[test]
fn greedy_toy_reports_no_mtp_and_refuses_rounds_and_snapshots() {
    let desc = builtin_engines()
        .into_iter()
        .find(|d| d.name() == "toy_greedy")
        .expect("toy_greedy is registered");
    let mut e = desc.create(Path::new("toy.gguf"), 256, &[]).unwrap();
    assert!(!e.info().has_mtp);
    assert_eq!(e.info().n_snapshot_slots, 0);
    e.prefill(&prompt(), 0, &[], false).unwrap();
    assert_eq!(
        e.round(&mtp_round(1, 2)).unwrap_err().status,
        Status::Unsupported
    );
    assert_eq!(e.snapshot(0).unwrap_err().status, Status::Unsupported);
    assert_eq!(e.restore(0).unwrap_err().status, Status::Unsupported);
    assert_eq!(e.commit(1).unwrap_err().status, Status::Unsupported);
    assert_eq!(e.forward(&[1], prompt().len()).unwrap().len(), 1);
}
