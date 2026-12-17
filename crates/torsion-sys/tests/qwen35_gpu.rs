//! GPU tests of the `qwen35` / `cuda` engine (the qwen-coder-kernel port) against the reference frozen
//! from qwen-coder-kernel in `bench/data/qwen38_9b_reference.json`.
//!
//! Ignored by default: they need an NVIDIA GPU (sm_80 or newer), a `cuda` build, and the Qwen3.8 9B GGUF
//! named by `TORSION_QWEN35_GGUF`. Run them with
//! `cargo test -p torsion-sys --features cuda -- --ignored`.
//!
//! Every test holds `GPU` while it runs: cargo runs tests on parallel threads, and two 9B instances do not
//! fit in 8 GB.
#![cfg(feature = "cuda")]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use sha2::{Digest, Sha256};
use torsion_sys::engine::{
    Engine, EngineDesc, NativeEngine, RoundIn, RoundKind, RoundOut, Snap, Status, TunableKind,
};
use torsion_sys::plugin::CudaPlugin;

/// Context the tests ask for: the longest prompt (2368 tokens) plus 256 generated tokens fit.
const MAX_SEQ: usize = 4096;

static GPU: Mutex<()> = Mutex::new(());

fn gpu() -> MutexGuard<'static, ()> {
    // A failed test must not poison the lock for the others.
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn model_path() -> PathBuf {
    std::env::var_os("TORSION_QWEN35_GGUF")
        .map(PathBuf::from)
        .expect("set TORSION_QWEN35_GGUF to the Qwen3.8 9B GGUF (architecture qwen35)")
}

fn qwen35() -> EngineDesc {
    let plugin = CudaPlugin::load().expect("torsion_cuda plugin loads");
    plugin
        .engines()
        .into_iter()
        .find(|d| d.name() == "qwen35")
        .expect("the CUDA plugin lists the qwen35 engine")
}

/// Default tunable values, with `overrides` applied by name.
fn tunables(desc: &EngineDesc, overrides: &[(&str, i32)]) -> Vec<i32> {
    let all = desc.tunables();
    for (name, _) in overrides {
        assert!(all.iter().any(|t| t.name == *name), "no tunable {name}");
    }
    all.iter()
        .map(|t| {
            overrides
                .iter()
                .find(|(n, _)| *n == t.name)
                .map_or(t.default, |(_, v)| *v)
        })
        .collect()
}

/// Every value tunable `name` accepts.
fn tunable_range(desc: &EngineDesc, name: &str) -> std::ops::RangeInclusive<i32> {
    let t = desc
        .tunables()
        .into_iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no tunable {name}"));
    t.min..=t.max
}

fn create(desc: &EngineDesc, overrides: &[(&str, i32)]) -> NativeEngine {
    desc.create(&model_path(), MAX_SEQ, &tunables(desc, overrides))
        .expect("qwen35 engine creates")
}

// ---------------------------------------------------------------------------------------------
// The frozen reference

struct Task {
    name: String,
    prompt: Vec<i32>,
    greedy: Vec<i32>,
    prefill_logits_sha256: String,
}

struct Reference {
    logits_sha256: String,
    tasks: Vec<Task>,
}

impl Reference {
    fn task(&self, name: &str) -> &Task {
        self.tasks
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("no task {name} in the reference"))
    }
}

fn ids(v: &serde_json::Value) -> Vec<i32> {
    v.as_array()
        .expect("token array")
        .iter()
        .map(|t| i32::try_from(t.as_i64().expect("token id")).expect("token id fits i32"))
        .collect()
}

fn reference() -> Reference {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen38_9b_reference.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&text).expect("reference is JSON");
    Reference {
        logits_sha256: v["logits_sha256"]
            .as_str()
            .expect("logits_sha256")
            .to_string(),
        tasks: v["tasks"]
            .as_array()
            .expect("tasks")
            .iter()
            .map(|t| Task {
                name: t["name"].as_str().expect("task name").to_string(),
                prompt: ids(&t["prompt_ids"]),
                greedy: ids(&t["greedy_tokens"]),
                prefill_logits_sha256: t["prefill_logits_sha256"]
                    .as_str()
                    .expect("prefill_logits_sha256")
                    .to_string(),
            })
            .collect(),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// sha256 of the little-endian f32 logits after prefilling all of `ids` from position 0.
fn prefill_sha(e: &mut NativeEngine, ids: &[i32]) -> String {
    let pf = e.prefill(ids, 0, &[], true).expect("prefill");
    let logits = pf.logits.expect("logits were asked for");
    assert_eq!(logits.len(), e.info().vocab);
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    hex(&Sha256::digest(&bytes))
}

/// Columns of a round the target accepted: column 0 always, then every draft its predecessor's target
/// predicted.
fn accepted(out: &RoundOut) -> usize {
    let mut n = 1;
    while n <= out.k && out.draft[n] == out.target[n - 1] {
        n += 1;
    }
    n
}

fn first_mismatch(got: &[i32], want: &[i32]) -> Option<usize> {
    got.iter().zip(want).position(|(a, b)| a != b)
}

// ---------------------------------------------------------------------------------------------
// Synthetic GGUF headers

#[derive(Clone, Copy)]
enum Meta<'a> {
    Str(&'a str),
    U32(u32),
    F32(f32),
}

/// A GGUF v3 file holding only a header: the tensor offsets point past its end, so an engine that reads
/// tensor data before checking the header's demands fails loudly instead of loading garbage.
fn write_header(path: &Path, meta: &[(&str, Meta)], tensors: &[(&str, &[u64], u32)]) {
    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
        put_str(&mut out, key);
        match value {
            Meta::Str(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                put_str(&mut out, s);
            }
            Meta::U32(x) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            Meta::F32(x) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    let mut offset = 0u64;
    for (name, dims, ty) in tensors {
        put_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += 1 << 20;
    }
    File::create(path)
        .and_then(|mut f| f.write_all(&out))
        .unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

const GGML_F32: u32 = 0;
const GGML_Q8_0: u32 = 8;
const GGML_Q4_K: u32 = 12;

type TensorSpec<'a> = (&'a str, &'a [u64], u32);

/// The header of a complete one-layer qwen35 model with d = 256 (one linear-attention layer, no MTP):
/// it passes every check that needs only the header, so `vram_bytes` succeeds and `create` stops at
/// the missing tensor data. `meta` adds keys; `replace` swaps tensors by name.
fn write_tiny_qwen35(path: &Path, meta: &[(&str, Meta)], replace: &[TensorSpec]) {
    let mut keys = vec![
        ("general.architecture", Meta::Str("qwen35")),
        ("qwen35.block_count", Meta::U32(1)),
        ("qwen35.embedding_length", Meta::U32(256)),
        ("qwen35.feed_forward_length", Meta::U32(256)),
        ("qwen35.attention.head_count", Meta::U32(1)),
        ("qwen35.attention.head_count_kv", Meta::U32(1)),
        ("qwen35.attention.key_length", Meta::U32(256)),
        ("qwen35.attention.value_length", Meta::U32(256)),
        ("qwen35.rope.dimension_count", Meta::U32(64)),
        ("qwen35.ssm.group_count", Meta::U32(1)),
        ("qwen35.ssm.time_step_rank", Meta::U32(2)),
        ("qwen35.ssm.state_size", Meta::U32(128)),
        ("qwen35.ssm.inner_size", Meta::U32(256)),
        ("qwen35.ssm.conv_kernel", Meta::U32(4)),
    ];
    keys.extend_from_slice(meta);
    let (q, f) = (GGML_Q4_K, GGML_F32);
    let mut tensors: Vec<TensorSpec> = vec![
        ("token_embd.weight", &[256, 1024], q),
        ("output_norm.weight", &[256], f),
        ("output.weight", &[256, 1024], q),
        ("blk.0.attn_norm.weight", &[256], f),
        ("blk.0.post_attention_norm.weight", &[256], f),
        ("blk.0.ffn_gate.weight", &[256, 256], q),
        ("blk.0.ffn_up.weight", &[256, 256], q),
        ("blk.0.ffn_down.weight", &[256, 256], q),
        ("blk.0.attn_qkv.weight", &[256, 512], q),
        ("blk.0.attn_gate.weight", &[256, 256], q),
        ("blk.0.ssm_alpha.weight", &[256, 2], q),
        ("blk.0.ssm_beta.weight", &[256, 2], q),
        ("blk.0.ssm_out.weight", &[256, 256], q),
        ("blk.0.ssm_conv1d.weight", &[4, 512], f),
        ("blk.0.ssm_dt.bias", &[2], f),
        ("blk.0.ssm_a", &[2], f),
        ("blk.0.ssm_norm.weight", &[128], f),
    ];
    for r in replace {
        let t = tensors
            .iter_mut()
            .find(|t| t.0 == r.0)
            .unwrap_or_else(|| panic!("no tensor {}", r.0));
        *t = *r;
    }
    write_header(path, &keys, &tensors);
}

// ---------------------------------------------------------------------------------------------
// Tests

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn descriptor_lists_qwen35_and_its_tunables() {
    let _gpu = gpu();
    let desc = qwen35();
    assert_eq!(desc.backend(), "cuda");
    assert_eq!(desc.architectures(), vec!["qwen35".to_string()]);
    assert_eq!(desc.min_compute(), 80);
    // The exact list, in order: an autotuner may set any of these, so nothing that changes the output
    // (the source's qdiag diagnostic) may appear here.
    let tunables = desc.tunables();
    let got: Vec<(&str, i32)> = tunables
        .iter()
        .map(|t| (t.name.as_str(), t.default))
        .collect();
    assert_eq!(
        got,
        [
            ("prefill_batched", 1),
            ("attn", 2),
            ("qgemm_max_cols", 768),
            ("int8", 1),
            ("int8_max_cols", 1 << 30),
            ("splitk_max", 4),
            ("glu_fused", 1),
            ("kv8", 0),
            ("pf_cols", 1024),
            ("mmq_short", 5),
            ("mmq_long", 5),
            ("draft_vocab", 65536),
        ]
    );
    let kind = |name: &str| &tunables.iter().find(|x| x.name == name).unwrap().kind;
    for name in ["prefill_batched", "int8", "glu_fused", "kv8"] {
        assert_eq!(*kind(name), TunableKind::Bool, "{name}");
    }
    assert_eq!(
        *kind("attn"),
        TunableKind::Enum(vec!["scalar".into(), "mma".into(), "mma2".into()])
    );
    for name in [
        "qgemm_max_cols",
        "int8_max_cols",
        "splitk_max",
        "pf_cols",
        "mmq_short",
        "mmq_long",
        "draft_vocab",
    ] {
        assert_eq!(*kind(name), TunableKind::Int, "{name}");
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn logits_hash_matches_reference() {
    let _gpu = gpu();
    let r = reference();
    let desc = qwen35();
    let mut e = create(&desc, &[("prefill_batched", 0)]);
    let prompt = &r.task("refactor").prompt[..300];
    let pf = e.prefill(prompt, 0, &[], true).expect("prefill");
    let logits = pf.logits.expect("logits were asked for");
    assert_eq!(logits.len(), e.info().vocab);
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(hex(&Sha256::digest(&bytes)), r.logits_sha256);
}

#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn prefill_logits_match_reference() {
    let _gpu = gpu();
    let r = reference();
    let desc = qwen35();
    let mut e = create(&desc, &[]);
    for t in &r.tasks {
        assert_eq!(
            prefill_sha(&mut e, &t.prompt),
            t.prefill_logits_sha256,
            "{} ({} ids)",
            t.name,
            t.prompt.len()
        );
    }
}

/// Every override set prefills every prompt to the reference bits: chunk size, tile configuration and the
/// fused or unfused gate + up path must not change a single logit.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn prefill_is_bit_identical_across_tunables() {
    let _gpu = gpu();
    let r = reference();
    let desc = qwen35();
    let range = |name: &str| tunable_range(&desc, name);
    let mut sets: Vec<Vec<(&str, i32)>> = Vec::new();
    for v in range("mmq_short") {
        sets.push(vec![("pf_cols", 64), ("mmq_short", v)]);
    }
    for v in range("mmq_long") {
        sets.push(vec![("mmq_long", v)]);
    }
    sets.push(vec![("glu_fused", 0)]);
    for cols in [1000, 512, 4096, 200, 130] {
        sets.push(vec![("pf_cols", cols)]);
    }
    // Configurations 3+ (the unpacked-tile kernels) on the unfused gate / up path and in chunks that are not
    // whole tiles (130 = 128 + 2; 40 < the 64-token tile, so every short chunk is a partial tile).
    for v in range("mmq_long").filter(|&v| v >= 3) {
        sets.push(vec![("glu_fused", 0), ("mmq_long", v)]);
        sets.push(vec![("pf_cols", 130), ("mmq_long", v)]);
    }
    for v in range("mmq_short").filter(|&v| v >= 3) {
        sets.push(vec![("pf_cols", 40), ("glu_fused", 0), ("mmq_short", v)]);
    }
    for set in &sets {
        // One qwen35 engine per process: it is dropped at the end of each iteration.
        let mut e = create(&desc, set);
        for t in &r.tasks {
            assert_eq!(
                prefill_sha(&mut e, &t.prompt),
                t.prefill_logits_sha256,
                "{set:?}: {} ({} ids)",
                t.name,
                t.prompt.len()
            );
        }
    }
}

/// Tokens left to prefill after a restore in the tail tests: every chunk-length band of the tile choice
/// (`mmq_short` / `mmq_long` 5: the skinny kernel up to 8 tokens, then 32-, 64-, 96- and 128-token tiles) and
/// both sides of each band edge.
const TAILS: [usize; 12] = [129, 128, 97, 96, 65, 64, 33, 32, 9, 8, 7, 1];

/// sha256 of the logits of a restored prefill of the last `left` tokens of `prompt`, for each `left` in
/// `TAILS` (snapshots taken four at a time, one per slot).
fn restored_shas(e: &mut NativeEngine, prompt: &[i32]) -> Vec<String> {
    let n = prompt.len();
    let mut out = Vec::new();
    for group in TAILS.chunks(4) {
        let snaps: Vec<Snap> = group
            .iter()
            .enumerate()
            .map(|(slot, &left)| Snap {
                pos: n - left,
                slot,
            })
            .collect();
        e.prefill(prompt, 0, &snaps, false)
            .expect("prefill with snapshots");
        for s in &snaps {
            e.restore(s.slot).expect("restore");
            let pf = e
                .prefill(prompt, s.pos, &[], true)
                .expect("restored prefill");
            let bytes: Vec<u8> = pf
                .logits
                .expect("logits were asked for")
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            out.push(hex(&Sha256::digest(&bytes)));
        }
    }
    out
}

/// A restored prefix's remainder runs in one chunk of 1-129 tokens, so it reaches every chunk-length band of
/// every `mmq_short` / `mmq_long` value: each must give the bits of a fresh prefill of the whole prompt.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn restored_tails_are_bit_identical_across_tunables() {
    let _gpu = gpu();
    let r = reference();
    let task = r.task("refactor");
    let desc = qwen35();
    let range = |name: &str| tunable_range(&desc, name);
    let mut sets: Vec<Vec<(&str, i32)>> = vec![vec![], vec![("glu_fused", 0)]];
    for v in range("mmq_short") {
        sets.push(vec![("mmq_short", v)]);
    }
    for v in range("mmq_long") {
        sets.push(vec![("mmq_long", v)]);
    }
    for set in &sets {
        let mut e = create(&desc, set);
        for (left, sha) in TAILS.iter().zip(restored_shas(&mut e, &task.prompt)) {
            assert_eq!(
                sha, task.prefill_logits_sha256,
                "{set:?}: {left} tokens left"
            );
        }
    }
}

/// Split-K changes a matrix's sum order (so a non-default `splitk_max` may change the bits), but under one
/// `splitk_max` the tile configuration must not: every `mmq_short` / `mmq_long` value, fused or unfused gate +
/// up, fresh or restored, gives the bits of the default configurations. `splitk_max` 16 is the most splits the
/// engine allows. How many matrices split depends on the SM count: on an RTX 4060 (24 SMs) the 16 splits the
/// same Q4_K matrices as the default 4 and no Q6_K matrix (the split budget and the 4-super-block minimum rule
/// them out); GPUs with more SMs split more, which is what this test is for.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn tile_configs_agree_under_split_k() {
    let _gpu = gpu();
    let r = reference();
    let desc = qwen35();
    let range = |name: &str| tunable_range(&desc, name);
    let split = ("splitk_max", 16);
    let mut sets: Vec<Vec<(&str, i32)>> = vec![vec![split], vec![split, ("glu_fused", 0)]];
    for v in range("mmq_short") {
        sets.push(vec![split, ("pf_cols", 64), ("mmq_short", v)]);
    }
    for v in range("mmq_long") {
        sets.push(vec![split, ("mmq_long", v)]);
    }
    let shas = |set: &[(&str, i32)]| {
        let mut e = create(&desc, set);
        let mut out: Vec<String> = r
            .tasks
            .iter()
            .map(|t| prefill_sha(&mut e, &t.prompt))
            .collect();
        out.extend(restored_shas(&mut e, &r.task("refactor").prompt));
        out
    };
    let want = shas(&sets[0]);
    for set in &sets[1..] {
        assert_eq!(shas(set), want, "{set:?}");
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn greedy_matches_reference() {
    let _gpu = gpu();
    let r = reference();
    let desc = qwen35();
    let mut e = create(&desc, &[]);
    for task in &r.tasks {
        let pf = e.prefill(&task.prompt, 0, &[], false).expect("prefill");
        let mut got = vec![pf.first];
        let mut pos = task.prompt.len();
        while got.len() < task.greedy.len() {
            let last = *got.last().unwrap();
            let next = e.forward(&[last], pos).expect("forward")[0];
            got.push(next);
            pos += 1;
        }
        assert_eq!(
            first_mismatch(&got, &task.greedy),
            None,
            "task {}: greedy tokens differ from the reference",
            task.name
        );
    }
}

/// A snapshot taken inside a prefill pass restores to its prefix: prefilling the rest from there gives
/// the reference's greedy tokens. (The slot is recorded only once the whole pass has succeeded.)
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn prefill_snapshot_restores_its_prefix() {
    let _gpu = gpu();
    let r = reference();
    let task = r.task("refactor");
    let desc = qwen35();
    let mut e = create(&desc, &[]);
    let n = task.prompt.len();
    let half = n / 2;
    let greedy_from = |e: &mut NativeEngine, first: i32| {
        let mut got = vec![first];
        for pos in n..n + 7 {
            got.push(e.forward(&[*got.last().unwrap()], pos).expect("forward")[0]);
        }
        got
    };
    let pf = e
        .prefill(&task.prompt, 0, &[Snap { pos: half, slot: 2 }], false)
        .expect("prefill with an in-pass snapshot");
    assert_eq!(greedy_from(&mut e, pf.first), task.greedy[..8]);
    // A prefill refused before it runs leaves the slot it targets as it was.
    let bad = [Snap { pos: half, slot: 2 }, Snap { pos: half, slot: 3 }];
    let err = e.prefill(&task.prompt, 0, &bad, false).unwrap_err();
    assert_eq!(err.status, Status::Invalid, "{err}");
    e.restore(2).expect("restore the in-pass snapshot");
    let again = e
        .prefill(&task.prompt, half, &[], false)
        .expect("prefill the rest from the snapshot");
    assert_eq!(greedy_from(&mut e, again.first), task.greedy[..8]);
}

/// One instance (two 9B instances do not fit in 8 GB): a round's targets must equal a plain forward over
/// the same columns from the same state.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn round_targets_match_forward() {
    let _gpu = gpu();
    let r = reference();
    let task = r.task("refactor");
    let desc = qwen35();
    let mut e = create(&desc, &[]);
    assert!(e.info().has_mtp, "the reference model has an MTP head");
    let n = task.prompt.len();
    let pf = e.prefill(&task.prompt, 0, &[], false).expect("prefill");
    assert_eq!(pf.first, task.greedy[0]);
    e.snapshot(0).expect("snapshot at the end of the prompt");
    let out = e
        .round(&RoundIn {
            g: pf.first,
            kind: RoundKind::Mtp,
            k: 0,
            k_mtp: 3,
            lookup: Vec::new(),
        })
        .expect("round");
    assert_eq!(out.k, 3);
    assert_eq!(out.draft[0], pf.first);
    assert!(!out.gate_rejected);
    let acc = accepted(&out);
    assert_eq!(
        out.target[..acc],
        task.greedy[1..=acc],
        "accepted targets are greedy"
    );
    e.commit(acc).expect("commit");
    e.restore(0).expect("restore");
    let fwd = e
        .forward(&out.draft, n)
        .expect("forward over the round's columns");
    assert_eq!(fwd, out.target);
}

/// Every round kind, partial and full acceptance, a snapshot taken mid-generation (with replayed columns
/// pending) and a restore: the accepted tokens must still be the greedy reference.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn rounds_and_commits_reproduce_greedy() {
    let _gpu = gpu();
    let r = reference();
    let task = r.task("add comments");
    let want = &task.greedy;
    let desc = qwen35();
    let mut e = create(&desc, &[]);
    let vocab = e.info().vocab as i32;
    let n = task.prompt.len();
    let pf = e.prefill(&task.prompt, 0, &[], false).expect("prefill");
    // got[i] is the token at position n + i; the last one is not fed yet.
    let mut got = vec![pf.first];
    let mut saved: Option<(usize, usize)> = None; // (position, tokens in got) at the snapshot
    let mut restored = false;
    let mut round = 0;
    while got.len() + 8 < want.len() {
        let g = *got.last().unwrap();
        let next = &want[got.len()..];
        let kind = round % 5;
        let input = match kind {
            0 => RoundIn {
                g,
                kind: RoundKind::Mtp,
                k: 0,
                k_mtp: 3,
                lookup: Vec::new(),
            },
            // lookup drafts that are right: all accepted
            1 => RoundIn {
                g,
                kind: RoundKind::Lookup,
                k: 5,
                k_mtp: 0,
                lookup: next[..5].to_vec(),
            },
            // lookup drafts that are wrong from the second on: one accepted
            2 => RoundIn {
                g,
                kind: RoundKind::Lookup,
                k: 3,
                k_mtp: 0,
                lookup: vec![next[0], (next[1] + 1) % vocab, (next[2] + 1) % vocab],
            },
            3 => RoundIn {
                g,
                kind: RoundKind::LookupGated,
                k: 4,
                k_mtp: 2,
                lookup: next[..4].to_vec(),
            },
            // a gate the MTP head cannot pass: a wrong first lookup draft
            _ => RoundIn {
                g,
                kind: RoundKind::LookupGated,
                k: 2,
                k_mtp: 2,
                lookup: vec![(next[0] + 1) % vocab, next[1]],
            },
        };
        let out = e.round(&input).expect("round");
        assert_eq!(out.draft[0], g, "round {round}");
        match kind {
            1 => assert_eq!(out.k, 5),
            2 => assert_eq!(out.k, 3),
            4 => assert!(
                out.gate_rejected,
                "round {round}: a wrong lookup draft passed the gate"
            ),
            _ => {}
        }
        if out.gate_rejected {
            assert_eq!(
                out.k, input.k_mtp,
                "round {round}: a rejected gate runs the MTP plan"
            );
        }
        let acc = accepted(&out);
        match kind {
            1 => assert_eq!(acc, 6, "right lookup drafts are all accepted"),
            2 => assert_eq!(acc, 2, "round {round}"),
            _ => {}
        }
        e.commit(acc).expect("commit");
        got.extend_from_slice(&out.target[..acc]);
        if let Some(i) = first_mismatch(&got, want) {
            panic!("round {round} (kind {kind}): token {i} differs from greedy");
        }
        if round == 7 {
            // Columns of this round are still pending replay; the snapshot must include them.
            e.snapshot(1).expect("snapshot mid-generation");
            saved = Some((n + got.len() - 1, got.len()));
        }
        if round == 12 && !restored {
            let (pos, len) = saved.expect("snapshot taken");
            e.restore(1).expect("restore");
            got.truncate(len);
            let g = *got.last().unwrap();
            // engine.h: after restore, prefill or forward must run before a round.
            let early = RoundIn {
                g,
                kind: RoundKind::Lookup,
                k: 0,
                k_mtp: 0,
                lookup: Vec::new(),
            };
            let err = e.round(&early).unwrap_err();
            assert_eq!(err.status, Status::Invalid, "{err}");
            assert!(err.message.contains("restore"), "{err}");
            let after = e.forward(&[g], pos).expect("forward after restore")[0];
            got.push(after);
            restored = true;
        }
        round += 1;
    }
    assert!(restored);
    assert_eq!(first_mismatch(&got, want), None);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn refuses_model_that_does_not_fit() {
    let _gpu = gpu();
    let desc = qwen35();
    let dir = tempfile::tempdir().unwrap();
    let path = match std::env::var_os("TORSION_QWEN35_BIG_GGUF") {
        Some(p) => PathBuf::from(p),
        None => {
            // About 2.2 TiB of Q4_K weights that are not in the file.
            let p = dir.path().join("huge-qwen35.gguf");
            write_header(
                &p,
                &[
                    ("general.architecture", Meta::Str("qwen35")),
                    ("qwen35.block_count", Meta::U32(1)),
                ],
                &[
                    ("token_embd.weight", &[4096, 1024], GGML_Q4_K),
                    ("output_norm.weight", &[4096], GGML_F32),
                    ("blk.0.ffn_up.weight", &[4096, 1 << 30], GGML_Q4_K),
                ],
            );
            p
        }
    };
    let err = desc.create(&path, MAX_SEQ, &[]).unwrap_err();
    assert_eq!(err.status, Status::Oom, "{err}");
    assert!(err.message.contains("VRAM"), "{err}");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn rejects_foreign_architecture() {
    let _gpu = gpu();
    let desc = qwen35();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llama.gguf");
    write_header(
        &path,
        &[
            ("general.architecture", Meta::Str("llama")),
            ("llama.block_count", Meta::U32(2)),
        ],
        &[("token_embd.weight", &[4096, 1024], GGML_Q4_K)],
    );
    let err = desc.create(&path, MAX_SEQ, &[]).unwrap_err();
    assert_eq!(err.status, Status::Unsupported, "{err}");
    assert!(err.message.contains("llama"), "{err}");
    let err = desc.vram_bytes(&path, MAX_SEQ, &[]).unwrap_err();
    assert_eq!(err.status, Status::Unsupported, "{err}");
}

/// The plugin exports its own torsion_last_error, so its messages reach EngineError.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn plugin_error_message_reaches_caller() {
    let _gpu = gpu();
    let desc = qwen35();
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("no-such-model.gguf");
    let err = desc.create(&missing, MAX_SEQ, &[]).unwrap_err();
    assert_eq!(err.status, Status::Io, "{err}");
    assert!(err.message.contains("no-such-model.gguf"), "{err}");

    // Tunables are checked before the file is opened.
    let mut bad = tunables(&desc, &[]);
    let splitk = desc
        .tunables()
        .iter()
        .position(|t| t.name == "splitk_max")
        .unwrap();
    bad[splitk] = 0;
    let err = desc.create(&missing, MAX_SEQ, &bad).unwrap_err();
    assert_eq!(err.status, Status::Invalid, "{err}");
    assert!(err.message.contains("splitk_max"), "{err}");

    let both = tunables(&desc, &[("kv8", 1), ("attn", 1)]);
    let err = desc.create(&missing, MAX_SEQ, &both).unwrap_err();
    assert_eq!(err.status, Status::Invalid, "{err}");
    assert!(err.message.contains("kv8"), "{err}");
}

/// A truncated download is refused before anything is uploaded.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn refuses_truncated_model() {
    let _gpu = gpu();
    let desc = qwen35();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("truncated.gguf");
    let mut head = Vec::new();
    std::io::Read::read_to_end(
        &mut std::io::Read::take(File::open(model_path()).unwrap(), 64 << 20),
        &mut head,
    )
    .unwrap();
    std::fs::write(&path, head).unwrap();
    let err = desc.create(&path, MAX_SEQ, &[]).unwrap_err();
    assert_eq!(err.status, Status::Io, "{err}");
    assert!(err.message.contains("truncated"), "{err}");
}

/// A crafted general.alignment is refused with a message; the source divided by it (0.5 truncated to
/// 0 and crashed the process) and took 0 as "unset".
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn rejects_bad_alignment() {
    let _gpu = gpu();
    let desc = qwen35();
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("align-64.gguf");
    write_tiny_qwen35(&good, &[("general.alignment", Meta::U32(64))], &[]);
    desc.vram_bytes(&good, MAX_SEQ, &[])
        .expect("the fixture with a sane alignment plans");
    for (name, align) in [("half", Meta::F32(0.5)), ("zero", Meta::U32(0))] {
        let path = dir.path().join(format!("align-{name}.gguf"));
        write_tiny_qwen35(&path, &[("general.alignment", align)], &[]);
        let errs = [
            desc.vram_bytes(&path, MAX_SEQ, &[]).unwrap_err(),
            desc.create(&path, MAX_SEQ, &[]).unwrap_err(),
        ];
        for err in errs {
            assert_eq!(err.status, Status::Invalid, "{name}: {err}");
            assert!(err.message.contains("alignment"), "{name}: {err}");
        }
    }
    desc.vram_bytes(&good, MAX_SEQ, &[])
        .expect("the plugin still works afterwards");
}

/// The embedding table's row width must be embedding_length: k_embed addresses rows by it, so a
/// narrower table would read past the host buffer.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn rejects_embedding_shape_mismatch() {
    let _gpu = gpu();
    let desc = qwen35();
    let dir = tempfile::tempdir().unwrap();
    let cases: [(&str, TensorSpec); 2] = [
        ("narrow", ("token_embd.weight", &[128, 1024], GGML_Q8_0)),
        ("wide", ("token_embd.weight", &[512, 1024], GGML_Q4_K)),
    ];
    for (name, table) in cases {
        let path = dir.path().join(format!("embd-{name}.gguf"));
        write_tiny_qwen35(&path, &[], &[table]);
        let errs = [
            desc.vram_bytes(&path, MAX_SEQ, &[]).unwrap_err(),
            desc.create(&path, MAX_SEQ, &[]).unwrap_err(),
        ];
        for err in errs {
            assert_eq!(err.status, Status::Invalid, "{name}: {err}");
            assert!(err.message.contains("token_embd"), "{name}: {err}");
        }
    }
    // The fixture with a matching table plans, and create gets as far as the (absent) tensor data:
    // the plugin still works afterwards.
    let good = dir.path().join("embd-256.gguf");
    write_tiny_qwen35(&good, &[], &[]);
    desc.vram_bytes(&good, MAX_SEQ, &[])
        .expect("the matching fixture plans");
    let err = desc.create(&good, MAX_SEQ, &[]).unwrap_err();
    assert_eq!(err.status, Status::Io, "{err}");
}

/// A matrix whose width differs from the header's by a multiple of 2^32 is refused, not taken for
/// the expected shape.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn rejects_matrix_shape_mismatch() {
    let _gpu = gpu();
    let desc = qwen35();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ffn-up-wrapped.gguf");
    let wide = 256 + (1u64 << 32);
    write_tiny_qwen35(
        &path,
        &[],
        &[("blk.0.ffn_up.weight", &[wide, 256], GGML_Q4_K)],
    );
    let err = desc.vram_bytes(&path, MAX_SEQ, &[]).unwrap_err();
    assert_eq!(err.status, Status::Invalid, "{err}");
    assert!(err.message.contains("ffn_up"), "{err}");
}

/// A model under a path with non-ASCII characters (a Windows user name such as `Ömer`) loads: paths
/// cross the ABI as UTF-8, and the engine must not read them in the ANSI code page. The GGUF is
/// hard-linked into a temp directory with such a name; the temp directory must be on the GGUF's
/// volume.
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn loads_a_model_from_a_non_ascii_path() {
    let _gpu = gpu();
    let src = model_path();
    let dir = tempfile::Builder::new()
        .prefix("torsion-Ömer-é-")
        .tempdir()
        .unwrap();
    let link = dir.path().join("Qwen-ü.gguf");
    if let Err(e) = std::fs::hard_link(&src, &link) {
        panic!(
            "cannot hard-link {} into {} ({e}); put the temp folder on the GGUF's volume",
            src.display(),
            dir.path().display()
        );
    }
    let desc = qwen35();
    let made = desc.create(&link, MAX_SEQ, &tunables(&desc, &[]));
    // Remove the link before asserting, so a failure leaves nothing behind.
    std::fs::remove_file(&link).unwrap();
    let e = made.unwrap_or_else(|e| panic!("{}: {e}", link.display()));
    assert!(e.info().has_mtp);
}
