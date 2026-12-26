//! GPU tests of the `qwen4exp` / `cuda` engine against the llama.cpp `b13259` reference in
//! `bench/data/qwen4_35b_reference.json`, plus the GPU-free PLE n-gram hash check against
//! `bench/ple_hash_ref.py`.
//!
//! GPU tests are ignored by default: they need an NVIDIA GPU (sm_80 or newer), a `cuda` build,
//! and the Qwen4 35B-A3B `UD-Q4_K_M` GGUF shard 1 named by `TORSION_QWEN4_GGUF` (shard 2 sits
//! beside it). Run them with `cargo test --release --features cuda -p torsion-sys --test
//! qwen4exp_gpu -- --ignored --test-threads=1`.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[cfg(all(windows, feature = "cuda"))]
use std::io::Read;
#[cfg(feature = "cuda")]
use std::io::{BufRead, BufReader};
#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(all(windows, feature = "cuda"))]
use std::process::ExitStatus;
#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex, MutexGuard};
#[cfg(all(windows, feature = "cuda"))]
use std::thread::JoinHandle;
#[cfg(feature = "cuda")]
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
use sha2::{Digest, Sha256};
#[cfg(feature = "cuda")]
use torsion_sys::engine::{Engine, EngineDesc, EngineError, NativeEngine, Status};
#[cfg(feature = "cuda")]
use torsion_sys::io::{
    Completion, HostIo, Placement, Request, ShardIo, TIER_FILE, TIER_RAM, TIER_VRAM,
};
#[cfg(feature = "cuda")]
use torsion_sys::plugin::CudaPlugin;

/// Bytes of the model's largest expert.
#[cfg(feature = "cuda")]
const LARGEST_EXPERT: u64 = 2_301_952;

/// Context for unit tests that do not test 32K placement.
#[cfg(feature = "cuda")]
const MAX_SEQ: usize = 4096;

#[cfg(feature = "cuda")]
static GPU: Mutex<()> = Mutex::new(());

#[cfg(feature = "cuda")]
fn gpu() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(feature = "cuda")]
fn shard_paths() -> Vec<PathBuf> {
    let shard1 = std::env::var_os("TORSION_QWEN4_GGUF")
        .map(PathBuf::from)
        .expect(
            "set TORSION_QWEN4_GGUF to shard 1 of the Qwen4 35B-A3B GGUF (architecture qwen4exp)",
        );
    let s = shard1.to_string_lossy();
    let shard2 = PathBuf::from(s.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"));
    assert_ne!(
        shard1,
        shard2,
        "expected TORSION_QWEN4_GGUF to end with -00001-of-00002.gguf, got {}",
        shard1.display()
    );
    assert!(
        shard2.is_file(),
        "shard 2 not found beside shard 1 at {}",
        shard2.display()
    );
    vec![shard1, shard2]
}

#[cfg(feature = "cuda")]
fn qwen4exp() -> EngineDesc {
    let plugin = CudaPlugin::load().expect("torsion_cuda plugin loads");
    plugin
        .engines()
        .into_iter()
        .find(|d| d.name() == "qwen4exp")
        .expect("the CUDA plugin lists the qwen4exp engine")
}

#[cfg(feature = "cuda")]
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

#[cfg(feature = "cuda")]
fn create_with_placement(
    desc: &EngineDesc,
    max_seq: usize,
    overrides: &[(&str, i32)],
    placement: &Placement,
) -> NativeEngine {
    try_create(desc, max_seq, overrides, placement).expect("qwen4exp engine creates")
}

#[cfg(feature = "cuda")]
fn try_create(
    desc: &EngineDesc,
    max_seq: usize,
    overrides: &[(&str, i32)],
    placement: &Placement,
) -> Result<NativeEngine, EngineError> {
    let io = Arc::new(ShardIo::open(&placement.files).expect("open shards"));
    desc.create_with(
        &placement.files[0],
        max_seq,
        &tunables(desc, overrides),
        Some(placement),
        Some(io),
    )
}

#[cfg(feature = "cuda")]
fn create(desc: &EngineDesc, max_seq: usize, overrides: &[(&str, i32)]) -> NativeEngine {
    let files = shard_paths();
    let placement = Placement::new(files);
    create_with_placement(desc, max_seq, overrides, &placement)
}

/// Builds a planner placement for Qwen4 35B-A3B on this machine, with optional RAM-budget override.
#[cfg(feature = "cuda")]
fn planned_placement(
    desc: &EngineDesc,
    max_seq: usize,
    overrides: &[(&str, i32)],
    ram_budget: Option<u64>,
) -> Placement {
    let files = shard_paths();
    let model = torsion_gguf::GgufModel::open(&files[0]).expect("open GGUF model");
    let layout = torsion_plan::ModelLayout::from_gguf(&model)
        .expect("layout")
        .expect("qwen4exp has MoE experts");
    let mut base = Placement::new(files);
    base.n_moe_layers = layout.n_moe_layers as usize;
    base.n_experts = layout.n_experts as usize;
    let engine_vram = desc
        .vram_bytes_with(
            &base.files[0],
            max_seq,
            &tunables(desc, overrides),
            Some(&base),
        )
        .expect("vram_bytes_with");
    let hw = torsion_hw::detect();
    let mut req = torsion_plan::PlanRequest::new(max_seq as u32);
    req.ram_budget = ram_budget;
    let plan = torsion_plan::plan(&hw, &layout, engine_vram, &req).expect("plan");
    base.vram_expert_bytes = plan.vram_expert_bytes;
    base.ram_expert_bytes = plan.ram_expert_bytes;
    base.ram_pageable_bytes = plan.ram_pageable_bytes;
    base.expert_tier = plan.expert_tier;
    base
}

#[cfg(feature = "cuda")]
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(feature = "cuda")]
fn prefill_sha(e: &mut NativeEngine, ids: &[i32]) -> String {
    let pf = e.prefill(ids, 0, &[], true).expect("prefill");
    let logits = pf.logits.expect("logits");
    assert_eq!(logits.len(), e.info().vocab);
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    hex(&Sha256::digest(&bytes))
}

struct RefTask {
    #[cfg(feature = "cuda")]
    name: String,
    prompt_tokens: Vec<i32>,
    #[cfg(feature = "cuda")]
    greedy_tokens: Vec<i32>,
    #[cfg(feature = "cuda")]
    prefill_logits_sha256: Option<String>,
}

#[cfg(feature = "cuda")]
struct RefFile {
    logits_sha256: Option<String>,
    tasks: Vec<RefTask>,
}

fn ids(v: &serde_json::Value) -> Vec<i32> {
    v.as_array()
        .expect("token array")
        .iter()
        .map(|t| i32::try_from(t.as_i64().expect("token id")).expect("token id fits i32"))
        .collect()
}

fn load_reference() -> Vec<RefTask> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen4_35b_reference.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&text).expect("reference is JSON");
    v["tasks"]
        .as_array()
        .expect("tasks")
        .iter()
        .map(|t| RefTask {
            #[cfg(feature = "cuda")]
            name: t["name"].as_str().expect("task name").to_string(),
            prompt_tokens: ids(&t["prompt_tokens"]),
            #[cfg(feature = "cuda")]
            greedy_tokens: ids(&t["greedy_tokens"]),
            #[cfg(feature = "cuda")]
            prefill_logits_sha256: t
                .get("prefill_logits_sha256")
                .and_then(|s| s.as_str())
                .map(str::to_string),
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn load_reference_file() -> RefFile {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen4_35b_reference.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&text).expect("reference is JSON");
    RefFile {
        logits_sha256: v
            .get("logits_sha256")
            .and_then(|s| s.as_str())
            .map(str::to_string),
        tasks: load_reference(),
    }
}

/// Greedy decode: the prefill's argmax, then one token per forward, `n` tokens in all.
#[cfg(feature = "cuda")]
fn greedy(e: &mut NativeEngine, prompt: &[i32], n: usize) -> Vec<i32> {
    let pf = e.prefill(prompt, 0, &[], false).expect("prefill");
    let mut got = vec![pf.first];
    let mut pos = prompt.len();
    while got.len() < n {
        let next = e.forward(&[*got.last().unwrap()], pos).expect("forward");
        got.push(next[0]);
        pos += 1;
    }
    got
}

/// `bench/data/qwen4_35b_logits.json` (`bench/llama_configs.py --logits`): the reference
/// configuration's logits along its own tokens, and how far apart llama.cpp's configurations are.
#[cfg(feature = "cuda")]
struct LogitRef {
    /// Every pair of llama.cpp configurations ("a / b") and the distance between them.
    llama_distances: Vec<(String, f64)>,
    tasks: Vec<LogitTask>,
}

/// Per position: the reference configuration's most likely tokens and their logits.
#[cfg(feature = "cuda")]
struct LogitTask {
    name: String,
    top_ids: Vec<Vec<i32>>,
    top_logits: Vec<Vec<f64>>,
}

#[cfg(feature = "cuda")]
fn load_logit_reference() -> LogitRef {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen4_35b_logits.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&text).expect("logit reference is JSON");
    let rows = |v: &serde_json::Value| v.as_array().expect("one row per position").clone();
    LogitRef {
        llama_distances: v["distances"]
            .as_object()
            .expect("distances")
            .iter()
            .map(|(pair, d)| (pair.clone(), d.as_f64().expect("distance")))
            .collect(),
        tasks: rows(&v["tasks"])
            .iter()
            .map(|t| LogitTask {
                name: t["name"].as_str().expect("task name").to_string(),
                top_ids: rows(&t["top_ids"]).iter().map(ids).collect(),
                top_logits: rows(&t["top_logits"])
                    .iter()
                    .map(|r| rows(r).iter().map(|x| x.as_f64().expect("logit")).collect())
                    .collect(),
            })
            .collect(),
    }
}

/// The distance of one position, as `bench/llama_configs.py` computes it: the root mean square of
/// the logit differences over the reference's top tokens, less their mean (a constant added to
/// every logit changes no probability).
#[cfg(feature = "cuda")]
fn logit_distance(logits: &[f32], top_ids: &[i32], top_logits: &[f64]) -> f64 {
    assert_eq!(top_ids.len(), top_logits.len());
    let d: Vec<f64> = top_ids
        .iter()
        .zip(top_logits)
        .map(|(&id, want)| f64::from(logits[id as usize]) - want)
        .collect();
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / d.len() as f64).sqrt()
}

/// The pinned `prefill_logits_sha256` of a reference task.
#[cfg(feature = "cuda")]
fn pinned_sha(name: &str) -> String {
    load_reference()
        .into_iter()
        .find(|t| t.name == name)
        .and_then(|t| t.prefill_logits_sha256)
        .unwrap_or_else(|| panic!("prefill_logits_sha256 of {name} pinned in the reference"))
}

/// A [`HostIo`] over the shards that fails or delays the Nth expert-sized read (64 KiB or more: an
/// expert matrix read directly) once armed. The queue has faults of its own.
#[cfg(feature = "cuda")]
struct FailingIo {
    inner: ShardIo,
    armed: AtomicBool,
    countdown: AtomicI64,
    /// 0: the read fails. Otherwise it succeeds after this many milliseconds.
    delay_ms: AtomicU64,
    queue: Mutex<QueueFaults>,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct QueueFaults {
    /// The request after so many others reads past the end of its file, and fails.
    fail_after: Option<usize>,
    /// From the next request on, no completion comes for so long, then until `quiet_until`.
    delay: Option<Duration>,
    quiet_until: Option<Instant>,
    /// The requests for parts of an expert, counted from 1 on since `fail_experts`, that fail.
    fail_experts: std::ops::Range<usize>,
    /// Every second request for a part of an expert, counted likewise, is refused.
    refuse_parts: bool,
    /// From the next request for a part of an expert on, no completion comes for so long.
    delay_expert: Option<Duration>,
    /// The poll after so many others fails, once.
    fail_poll_after: Option<usize>,
    experts: usize,
    accepted: usize,
    reported: usize,
}

#[cfg(feature = "cuda")]
impl FailingIo {
    fn open(files: &[PathBuf]) -> Arc<Self> {
        Arc::new(Self {
            inner: ShardIo::open(files).expect("open shards"),
            armed: AtomicBool::new(false),
            countdown: AtomicI64::new(0),
            delay_ms: AtomicU64::new(0),
            queue: Mutex::default(),
        })
    }

    fn arm(&self, nth: i64) {
        self.arm_delay(nth, 0);
    }

    fn arm_delay(&self, nth: i64, ms: u64) {
        self.delay_ms.store(ms, Ordering::SeqCst);
        self.countdown.store(nth, Ordering::SeqCst);
        self.armed.store(true, Ordering::SeqCst);
    }

    fn disarm(&self) {
        self.armed.store(false, Ordering::SeqCst);
    }

    /// The queue's `nth` request from now on fails, and all completions come `delay` late.
    fn arm_queue(&self, nth: Option<usize>, delay: Duration) {
        let mut q = self.queue.lock().unwrap();
        q.fail_after = nth.map(|n| n - 1);
        q.delay = Some(delay);
    }

    /// From now on, these requests for parts of an expert fail: the first is 1.
    fn fail_experts(&self, which: std::ops::Range<usize>) {
        let mut q = self.queue.lock().unwrap();
        q.fail_experts = which;
        q.experts = 0;
    }

    /// From now on, every second request for a part of an expert is refused, or none any more. An engine
    /// that gives an expert up after a refusal gets the first part of each and not the second.
    fn refuse_parts(&self, refuse: bool) {
        let mut q = self.queue.lock().unwrap();
        q.refuse_parts = refuse;
        q.experts = 0;
    }

    /// The next request for a part of an expert, and all completions from then on, come `delay` late.
    fn delay_experts(&self, delay: Duration) {
        self.queue.lock().unwrap().delay_expert = Some(delay);
    }

    /// The queue's `nth` poll from now on fails, and no other.
    fn fail_poll(&self, nth: usize) {
        self.queue.lock().unwrap().fail_poll_after = Some(nth - 1);
    }

    /// Requests for parts of an expert since `fail_experts` or `refuse_parts`.
    fn experts(&self) -> usize {
        self.queue.lock().unwrap().experts
    }

    /// Whether the armed request has come.
    fn queue_fault_met(&self) -> bool {
        let q = self.queue.lock().unwrap();
        q.fail_after.is_none() && q.delay.is_none()
    }

    /// Requests whose completion the engine has not taken.
    fn outstanding(&self) -> usize {
        let q = self.queue.lock().unwrap();
        q.accepted - q.reported
    }
}

#[cfg(feature = "cuda")]
impl HostIo for FailingIo {
    fn read_at(&self, file: i32, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
        if dst.len() >= 64 << 10
            && self.armed.load(Ordering::SeqCst)
            && self.countdown.fetch_sub(1, Ordering::SeqCst) == 1
        {
            match self.delay_ms.load(Ordering::SeqCst) {
                0 => return Err(std::io::Error::other("injected expert read failure")),
                ms => std::thread::sleep(Duration::from_millis(ms)),
            }
        }
        self.inner.read_at(file, offset, dst)
    }

    unsafe fn submit(&self, mut r: Request) -> std::io::Result<()> {
        let mut q = self.queue.lock().unwrap();
        if let Some(delay) = q.delay.take() {
            q.quiet_until = Some(Instant::now() + delay);
        }
        q.fail_after = match q.fail_after {
            Some(0) => {
                r.offset = 1 << 50;
                None
            }
            n => n.map(|n| n - 1),
        };
        if r.len >= 64 << 10 {
            q.experts += 1;
            if let Some(delay) = q.delay_expert.take() {
                q.quiet_until = Some(Instant::now() + delay);
            }
            if q.fail_experts.contains(&q.experts) {
                r.offset = 1 << 50;
            }
            if q.refuse_parts && q.experts.is_multiple_of(2) {
                return Err(std::io::Error::other("injected refusal"));
            }
        }
        // SAFETY: the caller keeps the same contract.
        unsafe { self.inner.submit(r) }?;
        q.accepted += 1;
        Ok(())
    }

    fn poll(&self, out: &mut Vec<Completion>, max: usize, wait: Duration) -> usize {
        let (quiet, fail) = {
            let mut q = self.queue.lock().unwrap();
            let fail = q.fail_poll_after == Some(0);
            q.fail_poll_after = q.fail_poll_after.and_then(|n| n.checked_sub(1));
            (q.quiet_until, fail)
        };
        // The one way for a poll to fail: the engine gets TORSION_ERR_IO.
        assert!(!fail, "injected poll failure");
        if let Some(left) = quiet.and_then(|t| t.checked_duration_since(Instant::now())) {
            std::thread::sleep(wait.min(left));
            return 0;
        }
        let n = self.inner.poll(out, max, wait);
        self.queue.lock().unwrap().reported += n;
        n
    }

    fn cancel(&self) {
        self.queue.lock().unwrap().quiet_until = None;
        self.inner.cancel();
    }
}

fn run_python_ple_ref(sequences: &[Vec<i32>]) -> Vec<Vec<[i32; 16]>> {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/ple_hash_ref.py");
    let input = serde_json::json!({ "sequences": sequences }).to_string();
    let candidates = if cfg!(windows) {
        ["python", "python3"]
    } else {
        ["python3", "python"]
    };
    let mut last_err = String::new();
    for py in candidates {
        match Command::new(py)
            .arg(&script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(mut child) => {
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(input.as_bytes());
                }
                let out = child.wait_with_output().expect("wait for ple_hash_ref.py");
                if !out.status.success() {
                    last_err = format!(
                        "{py} exited {}: {}",
                        out.status,
                        String::from_utf8_lossy(&out.stderr)
                    );
                    continue;
                }
                let v: serde_json::Value =
                    serde_json::from_slice(&out.stdout).expect("parse ple_hash_ref.py JSON");
                return v["rows"]
                    .as_array()
                    .expect("rows")
                    .iter()
                    .map(|seq| {
                        seq.as_array()
                            .expect("seq rows")
                            .iter()
                            .map(|r| {
                                let arr = r.as_array().expect("16 rows");
                                assert_eq!(arr.len(), 16);
                                let mut out = [0i32; 16];
                                for (i, x) in arr.iter().enumerate() {
                                    out[i] = i32::try_from(x.as_i64().unwrap()).unwrap();
                                }
                                out
                            })
                            .collect()
                    })
                    .collect();
            }
            Err(e) => last_err = format!("{py}: {e}"),
        }
    }
    panic!("could not run bench/ple_hash_ref.py: {last_err}");
}

#[test]
fn ple_rows_match_python_port() {
    const PLE_EOS: i32 = 248_044;
    let tasks = load_reference();
    let mut seqs: Vec<Vec<i32>> = tasks
        .iter()
        .map(|t| {
            let n = t.prompt_tokens.len().min(300);
            t.prompt_tokens[..n].to_vec()
        })
        .collect();
    // Synthetic sequences with 248044 (<|endoftext|>) at ranks 0, 1, 2 and mid-sequence, plus
    // consecutive EOS tokens and <|im_end|> (248046, which must NOT cut the window).
    seqs.push(vec![PLE_EOS, 10, 20, 30, 40]);
    seqs.push(vec![10, PLE_EOS, 20, 30, 40]);
    seqs.push(vec![10, 20, PLE_EOS, 30, 40]);
    seqs.push(vec![10, 20, 30, 40, PLE_EOS, 50, 60, 70]);
    seqs.push(vec![10, 248_046, 20, PLE_EOS, PLE_EOS, 30, 248_319, 0]);

    let expected = run_python_ple_ref(&seqs);
    assert_eq!(expected.len(), seqs.len());
    for (si, (seq, want_seq)) in seqs.iter().zip(&expected).enumerate() {
        for (rank, want) in want_seq.iter().enumerate() {
            let got = torsion_sys::qwen4exp_ple_rows(seq, rank);
            assert_eq!(
                &got, want,
                "PLE row mismatch at sequence {si} rank {rank} (tok={})",
                seq[rank]
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_loads_and_reports_info() {
    let _g = gpu();
    let desc = qwen4exp();
    assert_eq!(desc.backend(), "cuda");
    assert_eq!(desc.architectures(), ["qwen4exp"]);
    assert_eq!(desc.min_compute(), 80);

    let files = shard_paths();
    let placement = Placement::new(files.clone());
    let vram = desc
        .vram_bytes_with(&files[0], MAX_SEQ, &tunables(&desc, &[]), Some(&placement))
        .expect("vram_bytes_with");
    assert!(
        vram > 2_500_000_000,
        "unexpectedly small vram_bytes: {vram}"
    );

    let mut eng = create(&desc, MAX_SEQ, &[]);
    let info = eng.info().clone();
    assert_eq!(info.vocab, 248_320);
    assert_eq!(info.n_layers, 40);
    assert_eq!(info.d_model, 2048);
    assert_eq!(info.max_seq, MAX_SEQ);
    assert!(!info.has_mtp);
    assert_eq!(info.n_snapshot_slots, 0);
    assert!(info.vram_bytes >= vram);

    // Greedy-only engine refuses snapshot / restore / commit / round.
    assert_eq!(eng.snapshot(0).unwrap_err().status, Status::Unsupported);
    assert_eq!(eng.restore(0).unwrap_err().status, Status::Unsupported);
    assert_eq!(eng.commit(1).unwrap_err().status, Status::Unsupported);

    // One-token smoke prefill produces finite logits and a valid argmax.
    let pf = eng
        .prefill(&[248045], 0, &[], true)
        .expect("1-token prefill");
    assert!((0..info.vocab as i32).contains(&pf.first));
    let logits = pf.logits.expect("logits");
    assert_eq!(logits.len(), info.vocab);
    assert!(logits.iter().all(|x| x.is_finite()));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_placement_does_not_change_bits() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let prompt = &tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement")
        .prompt_tokens;
    let want = pinned_sha("implement");
    let sha_of = |pl: &Placement, overrides: &[(&str, i32)]| {
        let mut eng = create_with_placement(&desc, MAX_SEQ, overrides, pl);
        prefill_sha(&mut eng, prompt)
    };

    // 1. The planner's default placement on this machine (no RAM budget): the largest RAM tier the
    //    free RAM allows, in pinned memory up to the cap. What no longer fits when the engine
    //    allocates it is demoted to the file tier.
    let plan_pl = planned_placement(&desc, MAX_SEQ, &[], None);
    let n_ram = plan_pl
        .expert_tier
        .iter()
        .filter(|&&t| t == TIER_RAM)
        .count();
    eprintln!(
        "default placement: VRAM cache {} MiB, RAM tier {} MiB pinned, {} MiB ordinary ({n_ram} experts)",
        plan_pl.vram_expert_bytes >> 20,
        plan_pl.ram_expert_bytes >> 20,
        plan_pl.ram_pageable_bytes >> 20
    );
    assert_eq!(sha_of(&plan_pl, &[]), want, "default placement");

    // 2. Every expert starts in RAM: more than this machine pins (on Windows the driver refuses
    //    at about half of physical RAM), so the engine pins what it can and demotes the rest.
    let mut all_ram = plan_pl.clone();
    all_ram.expert_tier = vec![TIER_RAM; 40 * 256];
    all_ram.ram_expert_bytes = 40 * 256 * 2_301_952;
    all_ram.ram_pageable_bytes = 0;
    assert_eq!(sha_of(&all_ram, &[]), want, "every expert in the RAM tier");

    // 3. A VRAM cache of exactly one layer (layers 32-39: 256 * 2,301,952 = 589,299,712 B).
    let one_layer_bytes = 256u64 * 2_301_952;
    let mut one_layer_pl = plan_pl.clone();
    one_layer_pl.vram_expert_bytes = one_layer_bytes;
    assert_eq!(sha_of(&one_layer_pl, &[]), want, "one-layer VRAM cache");

    // 4. A RAM budget forcing about a third of the experts to the file tier (2/3 of 20.15 GB),
    //    with a one-layer cache and lfu_age = 64 (aging never changes bits either).
    let mut split_pl = planned_placement(&desc, MAX_SEQ, &[], Some(13_432_957_610));
    let n_file = split_pl
        .expert_tier
        .iter()
        .filter(|&&t| t == TIER_FILE)
        .count();
    let n_ram = split_pl
        .expert_tier
        .iter()
        .filter(|&&t| t == TIER_RAM)
        .count();
    assert!(
        n_file > 0 && n_ram > 0,
        "expected both RAM ({n_ram}) and FILE ({n_file}) experts"
    );
    split_pl.vram_expert_bytes = one_layer_bytes;
    assert_eq!(
        sha_of(&split_pl, &[("lfu_age", 64)]),
        want,
        "mixed RAM/file tier placement"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_pin_refusal_demotes_to_the_file_tier() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let prompt = &tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement")
        .prompt_tokens;
    let want = pinned_sha("implement");
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let run = |limit_mib: i32| {
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[("pin_limit_mib", limit_mib)], &pl);
        let sha = prefill_sha(&mut eng, prompt);
        (sha, eng.expert_stats().expect("expert_stats"))
    };
    // As planned (no limit): RAM-tier hits in the first and the last layer.
    let (sha, planned) = run(0);
    assert_eq!(sha, want, "planned placement");
    assert!(
        planned.layer_hits[0][1] > 0 && planned.layer_hits[39][1] > 0,
        "{planned:?}"
    );
    assert_eq!(
        (planned.ram_pinned_bytes, planned.ram_pageable_bytes),
        (pl.ram_expert_bytes, 0)
    );
    // A 1 GiB ceiling demotes the highest ids to the file tier, in every layer alike. Create
    // succeeds, no bit changes.
    let (sha, part) = run(1024);
    assert_eq!(sha, want, "1 GiB pinned");
    assert!(
        part.layer_hits[0][1] > 0 && part.layer_hits[39][1] > 0,
        "{part:?}"
    );
    assert!(part.hits[1] < planned.hits[1], "{part:?} vs {planned:?}");
    assert!(part.hits[2] > planned.hits[2], "{part:?} vs {planned:?}");
    assert!(
        part.ram_pinned_bytes <= 1 << 30 && part.ram_pinned_bytes + LARGEST_EXPERT > 1 << 30,
        "{part:?}"
    );
    // A ceiling below one expert demotes the whole RAM tier.
    let (sha, none) = run(1);
    assert_eq!(sha, want, "nothing pinned");
    assert_eq!(none.hits[1], 0, "{none:?}");
    assert!(none.hits[2] > 0, "{none:?}");
    assert_eq!((none.ram_pinned_bytes, none.ram_pageable_bytes), (0, 0));

    // With ordinary memory in the placement the tier goes on there when pinning is refused, up to
    // ram_pageable_bytes and not a byte further.
    let mut mixed = pl.clone();
    mixed.ram_pageable_bytes = 1 << 30;
    let total = pl.ram_expert_bytes;
    mixed.ram_expert_bytes = total - mixed.ram_pageable_bytes;
    for limit_mib in [2048, 1] {
        let mut eng =
            create_with_placement(&desc, MAX_SEQ, &[("pin_limit_mib", limit_mib)], &mixed);
        assert_eq!(prefill_sha(&mut eng, prompt), want, "{limit_mib} MiB");
        let st = eng.expert_stats().expect("expert_stats");
        let limit = (limit_mib as u64) << 20;
        assert!(
            st.ram_pinned_bytes <= limit && st.ram_pinned_bytes + LARGEST_EXPERT > limit,
            "{limit_mib} MiB: {st:?}"
        );
        assert!(
            st.ram_pageable_bytes <= 1 << 30 && st.ram_pageable_bytes + LARGEST_EXPERT > 1 << 30,
            "{limit_mib} MiB: {st:?}"
        );
        assert!(st.hits[1] > 0 && st.hits[2] > 0, "{limit_mib} MiB: {st:?}");
    }
}

/// `pl` with its RAM tier split anew: `pinned` bytes of pinned memory at most, ordinary memory for the
/// rest.
#[cfg(feature = "cuda")]
fn with_pinned(pl: &Placement, pinned: u64) -> Placement {
    let total = pl.ram_expert_bytes + pl.ram_pageable_bytes;
    let mut p = pl.clone();
    p.ram_expert_bytes = pinned.min(total);
    // Pinned memory may end a part of an expert short of its size.
    p.ram_pageable_bytes =
        total - p.ram_expert_bytes + if pinned == 0 { 0 } else { LARGEST_EXPERT };
    p
}

/// The kind of RAM an expert lies in never changes a bit: not of a prompt's logits, which are read from
/// it through the staging ring, nor of decoding with the missing experts on the GPU (`expert_compute`
/// 0) or on the CPU (1), where they are also copied to VRAM in the background.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_ordinary_ram_does_not_change_bits() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pinned_logits = pinned_sha("implement");
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let total = pl.ram_expert_bytes + pl.ram_pageable_bytes;
    let mut want: Option<Trace> = None;
    for (kind, split) in [
        ("pinned", with_pinned(&pl, total)),
        ("ordinary", with_pinned(&pl, 0)),
        ("mixed", with_pinned(&pl, total / 2)),
    ] {
        for mode in [0, 1] {
            let what = format!("{kind} RAM, expert_compute {mode}");
            let mut eng =
                create_with_placement(&desc, MAX_SEQ, &[("expert_compute", mode)], &split);
            assert_eq!(
                prefill_sha(&mut eng, &task.prompt_tokens),
                pinned_logits,
                "{what}"
            );
            let got = decode_trace(&mut eng, task);
            match &want {
                None => want = Some(got),
                Some(want) => {
                    assert!(want.logits == got.logits, "{what}: the logits differ");
                    assert_eq!(want.argmax, got.argmax, "{what}");
                }
            }
            let st = eng.expert_stats().expect("expert_stats");
            assert!(st.hits[1] > 0 && st.bytes_in[1] > 0, "{what}: {st:?}");
            assert_eq!(st.ram_pinned_bytes + st.ram_pageable_bytes, total, "{what}");
            match kind {
                "pinned" => assert_eq!(st.ram_pageable_bytes, 0, "{what}"),
                "ordinary" => assert_eq!(st.ram_pinned_bytes, 0, "{what}"),
                _ => assert!(
                    st.ram_pinned_bytes <= total / 2
                        && st.ram_pinned_bytes + LARGEST_EXPERT > total / 2,
                    "{what}: {st:?}"
                ),
            }
        }
    }
}

/// Less RAM available when the engine allocates its RAM tier than when it was planned: the tier
/// shrinks to what fits beside the margin, the engine works and reports the sizes it has.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_ram_shortage_demotes_to_the_file_tier() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let want = pinned_sha("implement");
    let planned = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let pl = with_pinned(&planned, 2 << 30);
    const MARGIN_MIB: i32 = 1000;
    // MiB that fit beside the margin: some of the ordinary part, some of the pinned part, nothing.
    for fits in [3072, 1024, 0] {
        let set = [
            ("ram_margin_mib", MARGIN_MIB),
            ("ram_available_mib", MARGIN_MIB + fits),
        ];
        let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
        assert_eq!(
            prefill_sha(&mut eng, &task.prompt_tokens),
            want,
            "{fits} MiB"
        );
        let next = eng
            .forward(&task.greedy_tokens[..1], task.prompt_tokens.len())
            .expect("forward");
        assert_eq!(next[0], task.greedy_tokens[1], "{fits} MiB");
        let st = eng.expert_stats().expect("expert_stats");
        let room = (fits as u64) << 20;
        let got = st.ram_pinned_bytes + st.ram_pageable_bytes;
        assert!(got <= room, "{fits} MiB: {st:?}");
        assert!(got + LARGEST_EXPERT > room, "{fits} MiB: {st:?}");
        assert_eq!(st.ram_pageable_bytes > 0, fits > 2048, "{fits} MiB: {st:?}");
        // What is left of the tier is spread over the layers.
        assert_eq!(st.layer_hits[0][1] > 0, fits > 0, "{fits} MiB: {st:?}");
        assert_eq!(st.layer_hits[39][1] > 0, fits > 0, "{fits} MiB: {st:?}");
    }
}

/// Free VRAM of the engine's GPU in bytes, of all processes.
#[cfg(feature = "cuda")]
fn free_vram() -> u64 {
    let gpu = torsion_hw::detect().gpus.into_iter().next().expect("a GPU");
    gpu.vram_free_bytes.expect("the driver tells the free VRAM")
}

/// `free_vram` after an engine was dropped: the driver's figure lags behind a little.
#[cfg(feature = "cuda")]
fn free_vram_after_drop() -> u64 {
    std::thread::sleep(Duration::from_secs(1));
    free_vram()
}

/// VRAM in MiB missing of the `before` bytes that were free, once the driver's figure has settled.
/// Less than 128 MiB may be other programs' and count as 0: an engine's allocations are far larger.
#[cfg(feature = "cuda")]
fn vram_missing(before: u64) -> u64 {
    let end = Instant::now() + Duration::from_secs(3);
    loop {
        let missing = before.saturating_sub(free_vram()) >> 20;
        if missing < 128 {
            return 0;
        }
        if Instant::now() >= end {
            return missing;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// A create that fails for want of host memory right after one of its VRAM allocations frees it: a
/// server tries again in the same process, on the next request.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_failed_create_frees_its_vram() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let task = tasks.iter().find(|t| t.name == "implement").unwrap();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(1 << 30));
    // The first engine also creates the CUDA context, which stays.
    let eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let vram = eng.info().vram_bytes;
    drop(eng);
    let mut kept = Vec::new();
    for nth in 1..=3 {
        let before = free_vram_after_drop();
        let Err(e) = try_create(&desc, MAX_SEQ, &[("refuse_vram", nth)], &pl) else {
            panic!("create succeeds without host memory");
        };
        assert_eq!(e.status, Status::Oom, "{e}");
        assert!(e.message.contains("left for this process"), "{e}");
        kept.push(vram_missing(before));
    }
    assert_eq!(kept, [0, 0, 0], "MiB of VRAM kept by the failed creates");
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    assert_eq!(eng.info().vram_bytes, vram);
    assert_eq!(
        prefill_sha(&mut eng, &task.prompt_tokens),
        pinned_sha("implement")
    );
}

/// Windows' limit on what this process may commit, and what it has committed.
#[cfg(all(windows, feature = "cuda"))]
mod commit {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    struct JobLimits {
        times: [i64; 2],
        flags: u32,
        working_set: [usize; 2],
        active_processes: u32,
        affinity: usize,
        classes: [u32; 2],
        io: [u64; 6],
        process_memory: usize,
        job_memory: usize,
        peaks: [usize; 2],
    }

    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        page_faults: u32,
        /// Peak and current working set, two pairs of pool sizes, the commit charge and its peak.
        sizes: [usize; 8],
    }

    unsafe extern "system" {
        fn CreateJobObjectW(security: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            class: i32,
            info: *const c_void,
            size: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, out: *mut Counters, size: u32) -> i32;
    }

    pub fn used() -> u64 {
        let mut c = Counters::default();
        let size = size_of::<Counters>() as u32;
        // SAFETY: PROCESS_MEMORY_COUNTERS, with its size.
        assert!(unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, size) } != 0);
        c.sizes[6] as u64
    }

    /// The job this process is in from now on.
    pub struct Job(*mut c_void);

    impl Job {
        pub fn enter() -> Self {
            // SAFETY: a new job of this process alone, never closed.
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                assert!(!job.is_null());
                assert!(AssignProcessToJobObject(job, GetCurrentProcess()) != 0);
                Self(job)
            }
        }

        /// What this process may commit in all; `None` = as much as the system gives.
        pub fn limit(&self, bytes: Option<u64>) {
            const PROCESS_MEMORY: u32 = 0x100;
            const EXTENDED_LIMIT_INFORMATION: i32 = 9;
            let limits = JobLimits {
                flags: bytes.map_or(0, |_| PROCESS_MEMORY),
                process_memory: bytes.unwrap_or(0) as usize,
                ..Default::default()
            };
            // SAFETY: JOBOBJECT_EXTENDED_LIMIT_INFORMATION, with its size.
            let ok = unsafe {
                SetInformationJobObject(
                    self.0,
                    EXTENDED_LIMIT_INFORMATION,
                    (&raw const limits).cast(),
                    size_of::<JobLimits>() as u32,
                )
            };
            assert!(ok != 0);
        }
    }
}

#[cfg(all(windows, feature = "cuda"))]
const COMMIT_ROOM: &str = "TORSION_TEST_COMMIT_ROOM_MIB";

/// Runs `cmd` for at most `limit`, then kills it. Its status (`None`: killed) and what it printed.
#[cfg(all(windows, feature = "cuda"))]
fn run_for(cmd: &mut Command, limit: Duration) -> (Option<ExitStatus>, String) {
    fn read(mut from: impl Read + Send + 'static) -> JoinHandle<String> {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            from.read_to_end(&mut bytes).expect("read the child");
            String::from_utf8_lossy(&bytes).into_owned()
        })
    }
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run the child");
    // Read along, or a full pipe would stop the child.
    let out = read(child.stdout.take().unwrap());
    let err = read(child.stderr.take().unwrap());
    let end = Instant::now() + limit;
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait for the child") {
            break Some(status);
        }
        if Instant::now() >= end {
            child.kill().expect("kill the child");
            child.wait().expect("wait for the child");
            break None;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    (status, out.join().unwrap() + &err.join().unwrap())
}

/// The system refuses memory for a part of the RAM tier (a real limit on a child process): the tier
/// leaves enough for what the engine and the CUDA driver need afterwards. The driver writes to a null
/// pointer when it gets no memory for an event.
#[cfg(all(windows, feature = "cuda"))]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_survives_refused_host_memory() {
    let _g = gpu();
    // MiB beyond an engine without a RAM tier, for a tier of 2 GiB pinned and 2 GiB ordinary memory:
    // ordinary memory is refused, pinned memory is, and there is too little for any tier.
    for room in [2900, 1200, 100] {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--ignored",
                "--exact",
                "--nocapture",
                "commit_limited_child",
            ])
            .env(COMMIT_ROOM, room.to_string());
        // It takes well under a minute.
        let (status, text) = run_for(&mut child, Duration::from_secs(300));
        assert!(
            status.is_some_and(|s| s.success()) && text.contains("child done"),
            "{room} MiB: {status:?} (None: killed after 300 s)\n{text}"
        );
    }
}

/// The child of `qwen4exp_survives_refused_host_memory`; does nothing by itself.
#[cfg(all(windows, feature = "cuda"))]
#[test]
#[ignore = "run by qwen4exp_survives_refused_host_memory"]
fn commit_limited_child() {
    let Ok(room) = std::env::var(COMMIT_ROOM) else {
        return;
    };
    let room = room.parse::<u64>().unwrap() << 20;
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let planned = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let pl = with_pinned(&planned, 2 << 30);
    let total = planned.ram_expert_bytes + planned.ram_pageable_bytes;

    let mut no_tier = pl.clone();
    no_tier.expert_tier.fill(TIER_FILE);
    let eng = create_with_placement(&desc, MAX_SEQ, &[], &no_tier);
    let needs = commit::used();
    drop(eng);
    let free = free_vram_after_drop();
    let job = commit::Job::enter();
    job.limit(Some(needs + room));

    let mut eng = match try_create(&desc, MAX_SEQ, &[], &pl) {
        Ok(eng) => eng,
        Err(e) => {
            assert!(room < 256 << 20, "create: {e}");
            assert_eq!(e.status, Status::Oom, "{e}");
            // The shortage passes: the same process can load the model.
            job.limit(None);
            assert_eq!(vram_missing(free), 0, "MiB of VRAM kept after: {e}");
            let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
            assert_eq!(
                prefill_sha(&mut eng, &task.prompt_tokens),
                pinned_sha("implement")
            );
            println!("child done: {e}");
            return;
        }
    };
    assert_eq!(
        prefill_sha(&mut eng, &task.prompt_tokens),
        pinned_sha("implement")
    );
    let steps = task.greedy_tokens.windows(2).take(16);
    for (pos, next) in (task.prompt_tokens.len()..).zip(steps) {
        let got = eng.forward(&next[..1], pos).expect("forward");
        assert_eq!(got[0], next[1], "at {pos}");
    }
    let st = eng.expert_stats().expect("expert_stats");
    let got = st.ram_pinned_bytes + st.ram_pageable_bytes;
    assert!(got < total && got < room, "{st:?}");
    // Most of the room is used: what is left out is the reserve and at most a chunk.
    assert!(got + (1 << 30) > room, "{st:?}");
    assert!(st.hits[1] > 0 && st.hits[2] > 0, "{st:?}");
    println!("child done: {} MiB in RAM", got >> 20);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_failed_read_keeps_the_expert_cache_consistent() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let task = tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement");
    let want = pinned_sha("implement");
    // Every expert in the file tier and a one-layer VRAM cache: every miss is a file read, and the
    // cache cannot hold the prompt's experts, so a decode step has misses too.
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(0));
    assert!(pl.expert_tier.iter().all(|&t| t == TIER_FILE));
    pl.vram_expert_bytes = 256 * 2_301_952;
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(
            &pl.files[0],
            MAX_SEQ,
            &tunables(&desc, &[]),
            Some(&pl),
            Some(io.clone()),
        )
        .expect("create");

    // 1. A read fails in the middle of a prefill (the 100th expert matrix read, a few layers in).
    io.arm(100);
    let err = eng
        .prefill(&task.prompt_tokens, 0, &[], true)
        .expect_err("the injected read failure fails the prefill");
    io.disarm();
    assert_eq!(err.status, Status::Io, "{err:?}");
    assert!(err.message.contains("reading"), "{}", err.message);
    // The slot that read was for holds nothing stale: the same prefill gives the pinned logits.
    assert_eq!(
        prefill_sha(&mut eng, &task.prompt_tokens),
        want,
        "after a failed prefill"
    );

    // 2. A read fails in a decode step, while the GPU already waits for that layer's experts and later
    //    layers are queued behind it: in the first layers, and half way through the token.
    for nth in [1, 100] {
        io.arm(nth);
        let t0 = Instant::now();
        let err = eng
            .forward(&[task.greedy_tokens[0]], task.prompt_tokens.len())
            .expect_err("the injected read failure fails the forward");
        let took = t0.elapsed();
        io.disarm();
        assert_eq!(err.status, Status::Io, "read {nth}: {err:?}");
        assert!(err.message.contains("reading"), "{}", err.message);
        assert!(took < Duration::from_secs(2), "read {nth}: took {took:?}");
        assert_eq!(
            prefill_sha(&mut eng, &task.prompt_tokens),
            want,
            "after a forward whose read {nth} failed"
        );
    }

    // 3. A read takes longer than the GPU waits (1 s). The step fails and says why, the engine lives on.
    io.arm_delay(10, 1500);
    let t0 = Instant::now();
    let err = eng
        .forward(&[task.greedy_tokens[0]], task.prompt_tokens.len())
        .expect_err("the GPU gives up waiting");
    let took = t0.elapsed();
    io.disarm();
    assert_slow_drive(&err);
    assert!(took < Duration::from_secs(4), "took {took:?}");
    assert_eq!(
        prefill_sha(&mut eng, &task.prompt_tokens),
        want,
        "after a forward that waited too long"
    );
    let next = eng
        .forward(&[task.greedy_tokens[0]], task.prompt_tokens.len())
        .expect("forward after recovery");
    assert_eq!(next[0], task.greedy_tokens[1]);
}

/// The error of a call whose expert reads took longer than the GPU waits: not a failure of the device,
/// after which a server would load the model again, from the same slow drive.
#[cfg(feature = "cuda")]
fn assert_slow_drive(err: &EngineError) {
    assert_eq!(err.status, Status::Io, "{err:?}");
    assert!(
        err.message.contains("took longer than 1.0 s"),
        "{}",
        err.message
    );
    assert!(err.message.contains("drive"), "{}", err.message);
}

/// A prompt whose narrow pass, all of it or the end of a long one, needs experts that come later than
/// the GPU waits is read again as a whole, without that limit. Its logits are those of any other, and it
/// is counted once. Nothing else that fails is tried again, nor is a prompt that continues a sequence.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_a_prompt_survives_slow_reads() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let long = &task.prompt_tokens;
    let short = &long[..12];
    let late = Duration::from_millis(1500);
    // A wide pass, then one of 5 columns.
    let set = tunables(&desc, &[("pf_cols", long.len() as i32 - 5)]);
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    // The logits after a prompt read with cold caches, and what it added to the statistics: uses by expert
    // and uses computed on the CPU.
    let read = |eng: &mut NativeEngine, prompt: &[i32], slow: bool| {
        eng.set_tunables(&set).expect("cold caches");
        if slow {
            io.delay_experts(late);
        }
        let a = eng.expert_stats().unwrap();
        let sha = prefill_sha(eng, prompt);
        let b = eng.expert_stats().unwrap();
        let uses: Vec<u64> = b
            .expert_uses
            .iter()
            .zip(&a.expert_uses)
            .map(|(b, a)| b - a)
            .collect();
        let hits: u64 = b.hits.iter().sum::<u64>() - a.hits.iter().sum::<u64>();
        let by_layer: Vec<u64> = b
            .layer_hits
            .iter()
            .zip(&a.layer_hits)
            .map(|(b, a)| b.iter().sum::<u64>() - a.iter().sum::<u64>())
            .collect();
        assert_eq!(hits, (8 * 40 * prompt.len()) as u64);
        assert_eq!(by_layer, vec![8 * prompt.len() as u64; 40]);
        (sha, uses, b.cpu_uses - a.cpu_uses)
    };

    for (what, prompt) in [("short", short), ("long", &long[..])] {
        let (want, uses, on_cpu) = read(&mut eng, prompt, false);
        assert!(on_cpu > 0, "{what}: no narrow pass");
        if what == "long" {
            assert_eq!(want, pinned_sha("implement"));
        }
        let t0 = Instant::now();
        let (got, again, on_cpu) = read(&mut eng, prompt, true);
        eprintln!("{what} prompt with slow reads: {:?}", t0.elapsed());
        assert_eq!(on_cpu, 0, "{what}: no wait was given up");
        assert_eq!(got, want, "{what}");
        assert!(again == uses, "{what}: other experts were counted");
        assert_eq!(io.outstanding(), 0, "{what}");
        // The sequence goes on as if nothing had been.
        if what == "long" {
            let next = eng
                .forward(&task.greedy_tokens[..1], long.len())
                .expect("forward");
            assert_eq!(next[0], task.greedy_tokens[1]);
        }
    }

    // A prompt that continues a sequence cannot start over: the state it began with is gone.
    eng.set_tunables(&set).expect("cold caches");
    eng.prefill(&long[..long.len() - 5], 0, &[], false)
        .expect("prefill");
    io.delay_experts(late);
    let err = eng
        .prefill(long, long.len() - 5, &[], false)
        .expect_err("the GPU gives up waiting");
    assert_slow_drive(&err);
    assert_eq!(prefill_sha(&mut eng, long), pinned_sha("implement"));

    // A read that fails is not hidden by a second try, which would find the file well again.
    eng.set_tunables(&set).expect("cold caches");
    io.fail_experts(1..usize::MAX);
    io.arm(1);
    let err = eng
        .prefill(short, 0, &[], false)
        .expect_err("the failed read fails the prefill");
    io.disarm();
    io.fail_experts(0..0);
    assert_eq!(err.status, Status::Io, "{err:?}");
    assert!(err.message.contains("bytes at"), "{}", err.message);
    assert_eq!(prefill_sha(&mut eng, long), pinned_sha("implement"));
}

/// Experts missing in VRAM and RAM are read through the host's queue, into the RAM tier. One that
/// cannot be read there is read directly, and only if that fails too the call does.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_failed_queued_expert_reads_are_read_directly() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pinned = pinned_sha("implement");
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let set = tunables(&desc, &[]);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    let want = decode_trace(&mut eng, task);

    // The first part of an expert, a later one, many in a row, all.
    for which in [1..2, 50..51, 100..160, 1..usize::MAX] {
        io.fail_experts(which.clone());
        let before = eng.expert_stats().unwrap();
        let got = decode_trace(&mut eng, task);
        let after = eng.expert_stats().unwrap();
        assert!(io.experts() >= which.start, "{which:?}: never asked for");
        // An expert is waited for once, although its read failed and was repeated.
        let needed =
            after.direct_reads + after.predicted_used - before.direct_reads - before.predicted_used;
        let waits = after.file_waits - before.file_waits;
        eprintln!("{which:?}: {needed} experts needed, {waits} waited for");
        assert!(
            waits <= needed,
            "{which:?}: {waits} waits for {needed} experts"
        );
        assert!(want.logits == got.logits, "{which:?}: the logits differ");
        assert_eq!(want.argmax, got.argmax, "{which:?}");
    }

    // The direct read fails as well.
    let end = task.prompt_tokens.len();
    for nth in [1, 40] {
        eng.prefill(&task.prompt_tokens, 0, &[], false)
            .expect("prefill");
        io.fail_experts(1..usize::MAX);
        io.arm(nth);
        let t0 = Instant::now();
        let err = task.greedy_tokens[..32]
            .iter()
            .enumerate()
            .find_map(|(i, &tok)| eng.forward(&[tok], end + i).err())
            .expect("the failed read fails a forward");
        let took = t0.elapsed();
        io.disarm();
        io.fail_experts(0..0);
        assert_eq!(err.status, Status::Io, "read {nth}: {err:?}");
        assert!(err.message.contains("reading"), "{}", err.message);
        assert!(took < Duration::from_secs(2), "read {nth}: took {took:?}");
        assert_eq!(io.outstanding(), 0, "read {nth}");
        let sha = prefill_sha(&mut eng, &task.prompt_tokens);
        assert_eq!(sha, pinned, "after read {nth} failed");
        let got = decode_trace(&mut eng, task);
        assert!(want.logits == got.logits, "after read {nth} failed");
    }

    // Reads later than the 1 s that the GPU waits end the call, and nothing is left under way.
    eng.prefill(&task.prompt_tokens, 0, &[], false)
        .expect("prefill");
    io.delay_experts(Duration::from_secs(20));
    let err = task.greedy_tokens[..32]
        .iter()
        .enumerate()
        .find_map(|(i, &tok)| eng.forward(&[tok], end + i).err())
        .expect("the GPU gives up waiting");
    assert_slow_drive(&err);
    assert_eq!(io.outstanding(), 0);
    let sha = prefill_sha(&mut eng, &task.prompt_tokens);
    assert_eq!(sha, pinned, "after the GPU gave up");
}

/// How far ahead experts are predicted, and how many, never changes a bit, whether the RAM tier has
/// room for them or hardly any.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_lookahead_does_not_change_bits() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pinned = pinned_sha("implement");
    let mut want: Option<Trace> = None;
    for (ram, sets) in [
        (4u64 << 30, &[(0, 0), (1, 0), (1, 4), (2, 0), (2, 16)][..]),
        // Fewer places than two layers' predictions.
        (40 * LARGEST_EXPERT, &[(2, 16)][..]),
    ] {
        let pl = planned_placement(&desc, MAX_SEQ, &[], Some(ram));
        for &(layers, extra) in sets {
            let what = format!(
                "lookahead {layers}, {extra} extra, {} MiB of RAM",
                ram >> 20
            );
            let set = [("lookahead", layers), ("lookahead_extra", extra)];
            let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
            let got = decode_trace(&mut eng, task);
            match &want {
                None => want = Some(got),
                Some(want) => {
                    assert!(want.logits == got.logits, "{what}: the logits differ");
                    assert_eq!(want.argmax, got.argmax, "{what}");
                }
            }
            let st = eng.expert_stats().expect("expert_stats");
            eprintln!(
                "{what}: {} runs, {} read, {} used, {} direct, {} waits, {:.1} ms",
                st.lookahead_runs,
                st.predicted,
                st.predicted_used,
                st.direct_reads,
                st.file_waits,
                st.file_wait_ms
            );
            // 33 passes of one column; the last layer has none to predict.
            let runs = if layers > 0 { 33 * 39 } else { 0 };
            assert_eq!(st.lookahead_runs, runs, "{what}: {st:?}");
            assert_eq!(st.predicted > 0, layers > 0, "{what}: {st:?}");
            assert_eq!(st.predicted_used > 0, layers > 0, "{what}: {st:?}");
            assert!(st.predicted_used <= st.predicted, "{what}: {st:?}");
            // The prompt again, with reads perhaps still under way, and the end right after a step.
            let sha = prefill_sha(&mut eng, &task.prompt_tokens);
            assert_eq!(sha, pinned, "{what}");
            eng.forward(&task.greedy_tokens[..1], task.prompt_tokens.len())
                .expect("forward");
        }
    }
}

/// Without a RAM tier to read into the GPU predicts nothing. The other case, a place in RAM for every
/// expert, needs more memory than most machines have; `tests/ram_cache.rs` checks the condition.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_predicts_nothing_without_a_ram_tier() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(0));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[("lookahead", 2)], &pl);
    decode_trace(&mut eng, task);
    let st = eng.expert_stats().expect("expert_stats");
    assert_eq!((st.lookahead_runs, st.predicted), (0, 0), "{st:?}");
    assert!(st.direct_reads > 0, "{st:?}");
}

/// Predicted reads that fail end no call and change no bit: what a layer needs of them is read again.
/// A call that fails, or an engine that is destroyed, with such reads under way leaves none behind.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_failed_predicted_reads_are_harmless() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let end = task.prompt_tokens.len();
    let pinned = pinned_sha("implement");
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let set = tunables(&desc, &[("lookahead", 2), ("lookahead_extra", 8)]);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    let want = decode_trace(&mut eng, task);
    for which in [1..2, 50..51, 100..160, 1..usize::MAX] {
        io.fail_experts(which.clone());
        let before = eng.expert_stats().unwrap();
        let got = decode_trace(&mut eng, task);
        let after = eng.expert_stats().unwrap();
        assert!(io.experts() >= which.start, "{which:?}: never asked for");
        assert!(after.predicted > before.predicted, "{which:?}");
        assert!(want.logits == got.logits, "{which:?}: the logits differ");
        assert_eq!(want.argmax, got.argmax, "{which:?}");
    }
    io.fail_experts(0..0);

    // Decodes until predicted reads are left under way after a step. Returns the next position.
    let decode_until = |eng: &mut NativeEngine, stop: &dyn Fn() -> bool| {
        eng.prefill(&task.prompt_tokens, 0, &[], false)
            .expect("prefill");
        for (i, &tok) in task.greedy_tokens[..40].iter().enumerate() {
            eng.forward(&[tok], end + i).expect("forward");
            if stop() {
                return end + i + 1;
            }
        }
        panic!("no read was left under way after a step");
    };
    // A prompt is read while predicted reads are under way: a wide pass, which uses the RAM tier too.
    decode_until(&mut eng, &|| io.outstanding() > 0);
    assert_eq!(prefill_sha(&mut eng, &task.prompt_tokens), pinned);

    // An n-gram row fails while predicted reads are under way.
    let pos = decode_until(&mut eng, &|| io.outstanding() > 0);
    eprintln!("{} reads left under way", io.outstanding());
    io.arm_queue(Some(1), Duration::ZERO);
    let err = eng
        .forward(&task.greedy_tokens[40..41], pos)
        .expect_err("the failed row fails the forward");
    assert_eq!(err.status, Status::Io, "{err:?}");
    assert_eq!(io.outstanding(), 0);
    assert_eq!(prefill_sha(&mut eng, &task.prompt_tokens), pinned);
    let got = decode_trace(&mut eng, task);
    assert!(want.logits == got.logits, "after a failed call");

    // The engine is destroyed with reads under way.
    decode_until(&mut eng, &|| io.outstanding() > 0);
    drop(eng);
    assert_eq!(io.outstanding(), 0, "destroy ends the reads under way");
}

/// The n-gram rows of a pass are read through the host's queue. A read that fails ends the call at
/// once and leaves nothing behind; one that is slow only delays it.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_failed_row_read_ends_the_call() {
    let _g = gpu();
    let desc = qwen4exp();
    let task = load_reference()
        .into_iter()
        .find(|t| t.name == "implement")
        .expect("implement");
    let want = pinned_sha("implement");
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(0));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(
            &pl.files[0],
            MAX_SEQ,
            &tunables(&desc, &[]),
            Some(&pl),
            Some(io.clone()),
        )
        .expect("create");
    let end = task.prompt_tokens.len();
    let check = |err: EngineError, took: Duration, what: &str| {
        assert!(io.queue_fault_met(), "{what}: the read was never asked for");
        assert_eq!(err.status, Status::Io, "{what}: {err:?}");
        assert!(err.message.contains("reading"), "{what}: {}", err.message);
        assert!(took < Duration::from_secs(2), "{what}: took {took:?}");
        assert_eq!(io.outstanding(), 0, "{what}");
    };

    let late = Duration::from_millis(500);
    for (nth, delay) in [(1, Duration::ZERO), (1000, Duration::ZERO), (1000, late)] {
        // 1. In a wide pass.
        let what = format!("prefill, row {nth}, {delay:?} late");
        io.arm_queue(Some(nth), delay);
        let t0 = Instant::now();
        let err = eng
            .prefill(&task.prompt_tokens, 0, &[], false)
            .expect_err("the failed row fails the prefill");
        check(err, t0.elapsed(), &what);
        let sha = prefill_sha(&mut eng, &task.prompt_tokens);
        assert_eq!(sha, want, "after {what}");

        // 2. In a decode step.
        let nth = nth.min(9);
        let what = format!("forward, row {nth}, {delay:?} late");
        io.arm_queue(Some(nth), delay);
        let t0 = Instant::now();
        let err = eng
            .forward(&task.greedy_tokens[..1], end)
            .expect_err("the failed row fails the forward");
        check(err, t0.elapsed(), &what);
        let sha = prefill_sha(&mut eng, &task.prompt_tokens);
        assert_eq!(sha, want, "after {what}");
    }

    // 3. Rows later than the 1 s that the GPU waits for the host: the step takes as long.
    let late = Duration::from_millis(1500);
    io.arm_queue(None, late);
    let t0 = Instant::now();
    let next = eng
        .forward(&task.greedy_tokens[..1], end)
        .expect("slow rows");
    assert!(io.queue_fault_met() && t0.elapsed() >= late);
    assert_eq!(next[0], task.greedy_tokens[1]);
    let next = eng
        .forward(&task.greedy_tokens[1..2], end + 1)
        .expect("the step after");
    assert_eq!(next[0], task.greedy_tokens[2]);
    assert_eq!(io.outstanding(), 0);
}

/// The logits after prefilling `seq` up to its last token's column, `start` being the committed end.
#[cfg(feature = "cuda")]
fn logits_from(e: &mut NativeEngine, seq: &[i32], start: usize) -> Vec<u32> {
    let pf = e.prefill(seq, start, &[], true).expect("prefill");
    let logits = pf.logits.expect("logits");
    logits.iter().map(|v| v.to_bits()).collect()
}

/// What an engine computes along a fixed token sequence: 32 decode steps, passes of 3 and of 16
/// columns, and one more step, whose logits depend on the state every earlier column left behind.
#[cfg(feature = "cuda")]
#[derive(PartialEq)]
struct Trace {
    logits: Vec<Vec<u32>>,
    argmax: Vec<i32>,
}

#[cfg(feature = "cuda")]
fn decode_trace(e: &mut NativeEngine, task: &RefTask) -> Trace {
    let mut seq = task.prompt_tokens.clone();
    e.prefill(&seq, 0, &[], false).expect("prefill");
    let mut logits = Vec::new();
    for &tok in &task.greedy_tokens[..32] {
        let start = seq.len();
        seq.push(tok);
        logits.push(logits_from(e, &seq, start));
    }
    let mut argmax = Vec::new();
    for cols in [3, 16] {
        // The same token twice in a pass makes columns share experts.
        let mut toks = task.greedy_tokens[32..32 + cols].to_vec();
        toks[cols - 1] = toks[0];
        argmax.extend(e.forward(&toks, seq.len()).expect("forward"));
        seq.extend(toks);
    }
    let start = seq.len();
    seq.push(task.greedy_tokens[48]);
    logits.push(logits_from(e, &seq, start));
    Trace { logits, argmax }
}

/// Where an expert is computed (`expert_compute`), by how many threads (`cpu_threads`) and what is
/// copied to VRAM meanwhile (`promote_max`) never change a bit. After each run the prompt is read
/// again, and the engine is destroyed right after a decode step. Copies may still be under way both
/// times; no statistic tells.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_expert_compute_does_not_change_bits() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pinned = pinned_sha("implement");
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut want: Option<Trace> = None;
    for (mode, promote, threads) in [(0, 64, 0), (1, 0, 1), (1, 64, 0), (1, 256, 3), (2, 64, 6)] {
        let what = format!("expert_compute {mode}, promote_max {promote}, cpu_threads {threads}");
        let set = [
            ("expert_compute", mode),
            ("promote_max", promote),
            ("cpu_threads", threads),
        ];
        let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
        let got = decode_trace(&mut eng, task);
        match &want {
            None => want = Some(got),
            Some(want) => {
                for (k, (a, b)) in want.logits.iter().zip(&got.logits).enumerate() {
                    assert!(a == b, "{what}: the logits of step {k} differ");
                }
                assert_eq!(want.argmax, got.argmax, "{what}");
            }
        }
        let st = eng.expert_stats().expect("expert_stats");
        eprintln!(
            "{what}: hits {:?}, on the CPU {}, promoted {}",
            st.hits, st.cpu_uses, st.promoted
        );
        let missed = st.hits[1] + st.hits[2];
        match mode {
            0 => assert_eq!((st.cpu_uses, st.promoted), (0, 0), "{what}: {st:?}"),
            // Prompt reading copies its misses, decoding computes them.
            1 => assert!(st.cpu_uses > 0 && st.cpu_uses < missed, "{what}: {st:?}"),
            _ => assert!(st.cpu_uses > 0, "{what}: {st:?}"),
        }
        if mode != 0 {
            assert_eq!(st.promoted > 0, promote > 0, "{what}: {st:?}");
            assert!(st.promoted <= promote as u64 * 35, "{what}: {st:?}");
            assert!(st.cpu_ms > 0.0, "{what}: {st:?}");
        }

        assert_eq!(
            prefill_sha(&mut eng, &task.prompt_tokens),
            pinned,
            "{what}: a prompt read after decoding"
        );
        let n = task.prompt_tokens.len();
        let next = eng.forward(&task.greedy_tokens[..1], n).expect("forward");
        let t0 = Instant::now();
        drop(eng);
        assert!(t0.elapsed() < Duration::from_secs(10), "{what}: destroy");
        assert_eq!(next[0], task.greedy_tokens[1], "{what}");
    }
}

#[cfg(feature = "cuda")]
const TAKE_VRAM: &str = "TORSION_TEST_TAKE_VRAM_MIB";
/// What the other program prints each time it has taken memory.
#[cfg(feature = "cuda")]
const TOOK_VRAM: &str = "took VRAM";

/// Another program that takes and returns video memory again and again. On Windows the driver then locks
/// every launch out until the GPU has done all it was given, and that includes waits for experts from the
/// thread that is launching. If much is taken, the GPU also stops for longer than a wait may last, in the
/// middle of one. Decoding must get over both, and compute the same.
///
/// How long a decode takes depends on the machine, so it is repeated until the other program has had its
/// turn often enough.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_decodes_while_another_program_takes_vram() {
    const STEPS: usize = 400;
    const TIMES: usize = 5;
    const LIMIT: Duration = Duration::from_secs(120);
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    // The tokens of a greedy decode, and how long the longest step took.
    let decode = |eng: &mut NativeEngine| {
        let end = task.prompt_tokens.len();
        eng.prefill(&task.prompt_tokens, 0, &[], false)
            .expect("prefill");
        let mut tokens = vec![task.greedy_tokens[0]];
        let mut longest = Duration::ZERO;
        for step in 0..STEPS {
            let t0 = Instant::now();
            let next = eng
                .forward(&tokens[step..], end + step)
                .unwrap_or_else(|e| panic!("step {step}, after {:?}: {e}", t0.elapsed()));
            longest = longest.max(t0.elapsed());
            tokens.push(next[0]);
        }
        (tokens, longest)
    };
    let (want, alone) = decode(&mut eng);

    for mib in [256, 1500] {
        let mut other = Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "--nocapture", "vram_taking_child"])
            .env(TAKE_VRAM, mib.to_string())
            .stdin(Stdio::piped()) // it ends when this closes, however this test ends
            .stdout(Stdio::piped())
            .spawn()
            .expect("run the child");
        let times = Arc::new(AtomicUsize::new(0));
        let seen = times.clone();
        let out = BufReader::new(other.stdout.take().unwrap());
        let reader = std::thread::spawn(move || {
            for line in out.lines().map_while(Result::ok) {
                seen.fetch_add(usize::from(line.contains(TOOK_VRAM)), Ordering::Relaxed);
            }
        });
        let mut longest = Duration::ZERO;
        let mut rounds = 0;
        let t0 = Instant::now();
        while rounds == 0 || (times.load(Ordering::Relaxed) < TIMES && t0.elapsed() < LIMIT) {
            let (got, l) = decode(&mut eng);
            assert!(want == got, "{mib} MiB, round {rounds}: the tokens differ");
            longest = longest.max(l);
            rounds += 1;
        }
        let times = times.load(Ordering::Relaxed);
        drop(other.stdin.take());
        let status = other.wait().expect("wait for the child");
        reader.join().unwrap();
        assert!(status.success(), "the other program: {status}");
        eprintln!(
            "{mib} MiB taken {times} times in {rounds} rounds; longest step {longest:?}, alone {alone:?}"
        );
        assert!(
            times >= TIMES || !cfg!(windows),
            "the other program took VRAM {times} times in {:?}",
            t0.elapsed()
        );
    }
}

/// The other program of `qwen4exp_decodes_while_another_program_takes_vram`; does nothing by itself.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "run by qwen4exp_decodes_while_another_program_takes_vram"]
fn vram_taking_child() {
    use std::ffi::{c_int, c_uint, c_void};
    let Ok(mib) = std::env::var(TAKE_VRAM) else {
        return;
    };
    let bytes = mib.parse::<usize>().unwrap() << 20;
    let ended = Arc::new(AtomicBool::new(false));
    let seen = ended.clone();
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        seen.store(true, Ordering::Relaxed);
    });
    let ok = |status: c_int| assert_eq!(status, 0, "CUDA error");
    // SAFETY: the signatures are those of the driver API (cuda.h), `cuInit` and a context come first, and
    // only memory that was allocated is set and freed.
    unsafe {
        let name = if cfg!(windows) {
            "nvcuda.dll"
        } else {
            "libcuda.so.1"
        };
        let lib = libloading::Library::new(name).expect("the CUDA driver");
        let init: libloading::Symbol<unsafe extern "system" fn(c_uint) -> c_int> =
            lib.get(b"cuInit").unwrap();
        let context: libloading::Symbol<
            unsafe extern "system" fn(*mut *mut c_void, c_uint, c_int) -> c_int,
        > = lib.get(b"cuCtxCreate_v2").unwrap();
        let alloc: libloading::Symbol<unsafe extern "system" fn(*mut u64, usize) -> c_int> =
            lib.get(b"cuMemAlloc_v2").unwrap();
        let set: libloading::Symbol<unsafe extern "system" fn(u64, u8, usize) -> c_int> =
            lib.get(b"cuMemsetD8_v2").unwrap();
        let sync: libloading::Symbol<unsafe extern "system" fn() -> c_int> =
            lib.get(b"cuCtxSynchronize").unwrap();
        let free: libloading::Symbol<unsafe extern "system" fn(u64) -> c_int> =
            lib.get(b"cuMemFree_v2").unwrap();
        ok(init(0));
        let mut ctx = std::ptr::null_mut();
        ok(context(&mut ctx, 0, 0));
        while !ended.load(Ordering::Relaxed) {
            let mut at = 0;
            // On Linux there may be no room beside the engine.
            if alloc(&mut at, bytes) == 0 {
                ok(set(at, 1, bytes));
                ok(sync());
                println!("{TOOK_VRAM}");
                std::thread::sleep(Duration::from_millis(300));
                ok(free(at));
            }
            std::thread::sleep(Duration::from_millis(1500));
        }
    }
}

/// A live engine computes the same bits with every setting `torsion tune` may choose, and takes each
/// one between two calls.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_tunables_change_between_calls() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let want = decode_trace(&mut eng, task);
    let sets: [&[(&str, i32)]; 9] = [
        &[("expert_compute", 0)],
        &[("expert_compute", 2)],
        &[("cpu_threads", 1)],
        &[("cpu_threads", 6), ("lookahead", 2)],
        &[("lookahead", 0)],
        &[("lookahead", 2), ("lookahead_extra", 16)],
        &[("promote_max", 0), ("lfu_age", 64)],
        &[("promote_max", 256)],
        &[],
    ];
    for set in sets {
        let before = eng.expert_stats().expect("expert_stats");
        eng.set_tunables(&tunables(&desc, set))
            .unwrap_or_else(|e| panic!("{set:?}: {e}"));
        let got = decode_trace(&mut eng, task);
        assert!(want.logits == got.logits, "{set:?}: the logits differ");
        assert_eq!(want.argmax, got.argmax, "{set:?}");
        // The settings are in force.
        let after = eng.expert_stats().expect("expert_stats");
        let is = |name: &str, v: i32| set.contains(&(name, v));
        assert_eq!(
            after.cpu_uses == before.cpu_uses,
            is("expert_compute", 0),
            "{set:?}"
        );
        assert_eq!(
            after.lookahead_runs == before.lookahead_runs,
            is("expert_compute", 0) || is("lookahead", 0),
            "{set:?}"
        );
        if is("promote_max", 0) {
            assert_eq!(after.promoted, before.promoted, "{set:?}");
        }
    }
    // What sizes the engine's buffers cannot change, and then nothing does.
    let e = eng
        .set_tunables(&tunables(&desc, &[("lookahead", 0), ("pf_cols", 64)]))
        .expect_err("pf_cols is for create");
    assert_eq!(e.status, Status::Unsupported, "{e}");
    assert!(e.message.contains("pf_cols"), "{e}");
    let runs = eng.expert_stats().expect("expert_stats").lookahead_runs;
    decode_trace(&mut eng, task);
    assert!(eng.expert_stats().expect("expert_stats").lookahead_runs > runs);
}

/// `set_tunables` puts the expert caches back to where create left them: the same tokens then find their
/// experts where they did the first time, whatever ran in between.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_set_tunables_forgets_what_ran_before() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = |name: &str| rf.tasks.iter().find(|t| t.name == name).unwrap();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    // Without background copies and predictions, nothing depends on timing.
    let set = [("promote_max", 0), ("lookahead", 0)];
    let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
    let traffic = |eng: &mut NativeEngine, name: &str| {
        let a = eng.expert_stats().unwrap();
        decode_trace(eng, task(name));
        let b = eng.expert_stats().unwrap();
        let hits: Vec<u64> = (0..3).map(|t| b.hits[t] - a.hits[t]).collect();
        (hits, b.direct_reads - a.direct_reads)
    };
    let first = traffic(&mut eng, "implement");
    let again = traffic(&mut eng, "implement");
    assert_ne!(first, again, "the RAM tier has learned the prompt");
    traffic(&mut eng, "refactor");
    let read = eng.expert_stats().unwrap().bytes_in;
    eng.set_tunables(&tunables(&desc, &set)).unwrap();
    assert_eq!(eng.expert_stats().unwrap().bytes_in, read);
    let e = eng.forward(&[1], 1).expect_err("no sequence is left");
    assert_eq!(e.status, Status::Invalid, "{e}");
    assert_eq!(traffic(&mut eng, "implement"), first);
}

/// If the experts of the RAM or the VRAM tier cannot be read again, `set_tunables` fails with no read left
/// under way and none counted, and the engine still computes the same.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_failed_set_tunables_leaves_nothing_under_way() {
    let _g = gpu();
    let desc = qwen4exp();
    let task = load_reference()
        .into_iter()
        .find(|t| t.name == "implement")
        .expect("implement");
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    for layer in pl.expert_tier.chunks_mut(256) {
        layer[..5].fill(TIER_VRAM);
    }
    let io = FailingIo::open(&pl.files);
    let set = tunables(&desc, &[("promote_max", 0), ("lookahead", 0)]);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    let want = decode_trace(&mut eng, &task);
    let before = eng.expert_stats().unwrap().bytes_in;
    // By the third poll some reads have ended, and others have not.
    io.fail_poll(3);
    let e = eng.set_tunables(&set).expect_err("a poll fails");
    assert_eq!(e.status, Status::Io, "{e}");
    assert_eq!(io.outstanding(), 0);
    assert_eq!(eng.expert_stats().unwrap().bytes_in, before);
    let e = eng.forward(&[1], 1).expect_err("no sequence is left");
    assert_eq!(e.status, Status::Invalid, "{e}");
    assert!(decode_trace(&mut eng, &task) == want, "after the failure");
    // Some experts are in VRAM again, the next one cannot be read.
    io.arm(150);
    let e = eng.set_tunables(&set).expect_err("a read fails");
    io.disarm();
    assert_eq!(e.status, Status::Io, "{e}");
    assert!(decode_trace(&mut eng, &task) == want, "after a failed read");
    eng.set_tunables(&set).expect("nothing fails this time");
    assert!(decode_trace(&mut eng, &task) == want, "after a reset");
}

/// A pass counts an expert once, whether one column chose it or many did, and wide passes count like
/// narrow ones.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_counts_the_passes_that_use_an_expert() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    assert!(task.prompt_tokens.len() > 16, "the prompt is a wide pass");
    eng.prefill(&task.prompt_tokens, 0, &[], false).unwrap();
    let wide = eng.expert_stats().unwrap();
    assert_eq!((wide.n_experts, wide.expert_uses.len()), (256, 40 * 256));
    assert!(wide.expert_uses.iter().all(|u| *u <= 1), "one pass");
    for layer in wide.expert_uses.chunks(256) {
        assert!(layer.iter().sum::<u64>() > 8, "many columns, many experts");
    }
    for (i, tok) in task.greedy_tokens[..5].iter().enumerate() {
        eng.forward(&[*tok], task.prompt_tokens.len() + i).unwrap();
    }
    let after = eng.expert_stats().unwrap().expert_uses;
    for (l, (a, b)) in after
        .chunks(256)
        .zip(wide.expert_uses.chunks(256))
        .enumerate()
    {
        let new = a.iter().sum::<u64>() - b.iter().sum::<u64>();
        assert_eq!(new, 5 * 8, "layer {l}: 8 experts for each token");
    }
}

/// Columns that share experts, on a cache of 16 slots whose slots are replaced all the time: a pass of
/// 16 columns leaves the state that 16 passes of one column do.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_columns_share_experts_and_slots() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(8 << 30));
    pl.vram_expert_bytes = 16 * 2_301_952;
    let (a, b) = (task.greedy_tokens[0], task.greedy_tokens[1]);
    // Equal tokens choose equal experts in layer 0 and many equal ones after it; the lone last token
    // brings experts of its own.
    let toks: Vec<i32> = [a, a, b, a, b, b, a, a, b, b, a, b, a, a, b]
        .into_iter()
        .chain([task.greedy_tokens[7]])
        .collect();
    let n = task.prompt_tokens.len();
    for mode in [1, 2] {
        let set = [("expert_compute", mode), ("promote_max", 256)];
        let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
        let mut run = |width: usize| {
            let mut seq = task.prompt_tokens.clone();
            eng.prefill(&seq, 0, &[], false).expect("prefill");
            let mut argmax = Vec::new();
            for part in toks.chunks(width) {
                argmax.extend(eng.forward(part, seq.len()).expect("forward"));
                seq.extend(part);
            }
            seq.push(a);
            (argmax, logits_from(&mut eng, &seq, n + toks.len()))
        };
        let want = run(1);
        for width in [16, 5] {
            let got = run(width);
            assert_eq!(got.0, want.0, "expert_compute {mode}, {width} columns");
            assert!(got.1 == want.1, "expert_compute {mode}, {width} columns");
        }
        let st = eng.expert_stats().expect("expert_stats");
        // More copies than slots: slots were replaced.
        assert!(st.promoted > 16, "expert_compute {mode}: {st:?}");
    }
}

/// An expert that a decode step reads from the files stays in RAM, in pinned as in ordinary memory: the
/// same step again finds it there. Nothing is copied to VRAM here, so no other cache can help.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_experts_read_while_decoding_stay_in_ram() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let n = task.prompt_tokens.len();
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    pl.vram_expert_bytes = 16 * LARGEST_EXPERT;
    for pl in [with_pinned(&pl, u64::MAX), with_pinned(&pl, 0)] {
        let set = [("promote_max", 0)];
        let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
        let created = eng.expert_stats().expect("expert_stats");
        let mut step = || {
            eng.prefill(&task.prompt_tokens, 0, &[], false)
                .expect("prefill");
            let before = eng.expert_stats().expect("expert_stats");
            let next = eng.forward(&task.greedy_tokens[..1], n).expect("forward");
            assert_eq!(next[0], task.greedy_tokens[1]);
            let after = eng.expert_stats().expect("expert_stats");
            (after.hits[2] - before.hits[2], after)
        };
        let (first, _) = step();
        let (second, st) = step();
        eprintln!("uses found in the files: {first}, then {second}");
        assert!(first > 80, "{first} uses");
        assert!(second * 4 <= first, "{first}, then {second}");
        assert_eq!(
            (st.ram_pinned_bytes, st.ram_pageable_bytes),
            (created.ram_pinned_bytes, created.ram_pageable_bytes),
            "the tier does not grow"
        );
    }
}

/// The queue takes the first part of an expert and refuses the second. The expert is read directly,
/// into another place, and the end of the first part must not hide it there.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_partly_refused_experts_stay_in_ram() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    pl.vram_expert_bytes = 16 * LARGEST_EXPERT;
    let set = tunables(&desc, &[("promote_max", 0), ("lookahead", 0)]);
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    let mut step = || {
        eng.prefill(&task.prompt_tokens, 0, &[], false)
            .expect("prefill");
        let before = eng.expert_stats().expect("expert_stats").direct_reads;
        let next = eng
            .forward(&task.greedy_tokens[..1], task.prompt_tokens.len())
            .expect("forward");
        assert_eq!(next[0], task.greedy_tokens[1]);
        eng.expert_stats().expect("expert_stats").direct_reads - before
    };
    io.refuse_parts(true);
    let first = step();
    assert_eq!(
        io.experts() as u64,
        2 * first,
        "two parts asked for of each"
    );
    io.refuse_parts(false);
    let second = step();
    eprintln!("experts read: {first}, then {second}");
    assert!(first > 80, "{first} experts");
    assert_eq!(second, 0, "of {first} experts read before");

    io.refuse_parts(true);
    let refused = decode_trace(&mut eng, task);
    io.refuse_parts(false);
    let want = decode_trace(&mut eng, task);
    assert!(want.logits == refused.logits, "the logits differ");
    assert_eq!(want.argmax, refused.argmax);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_expert_stats_add_up() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let prompt = &tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement")
        .prompt_tokens;

    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(2 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let pf = eng.prefill(prompt, 0, &[], false).expect("prefill");
    let next = eng.forward(&[pf.first], prompt.len()).expect("forward 1");
    let _ = eng
        .forward(&[next[0]], prompt.len() + 1)
        .expect("forward 2");

    let cols = (prompt.len() + 2) as u64;
    let want_total = 8 * cols * 40;
    let stats = eng.expert_stats().expect("expert_stats");
    let got_total: u64 = stats.hits.iter().sum();
    assert_eq!(got_total, want_total, "stats={stats:?}");
    assert_eq!(stats.layer_hits.len(), 40);
    for (l, lh) in stats.layer_hits.iter().enumerate() {
        assert_eq!(
            lh.iter().sum::<u64>(),
            8 * cols,
            "layer {l} hits {lh:?} != {}",
            8 * cols
        );
    }
    for t in 0..3 {
        let sum_l: u64 = stats.layer_hits.iter().map(|lh| lh[t]).sum();
        assert_eq!(sum_l, stats.hits[t], "tier {t} layer sum != total");
    }
    // Second forward reuses VRAM cache slots from prefill/forward 1.
    assert!(stats.hits[0] > 0, "expected VRAM cache hits: {stats:?}");
    assert!(stats.hits[1] > 0, "expected RAM tier hits: {stats:?}");
    assert!(stats.hits[2] > 0, "expected FILE tier hits: {stats:?}");
    assert!(stats.bytes_in[1] > 0 && stats.bytes_in[2] > 0);
    assert!(stats.stall_ms > 0.0);
    // The two decode steps computed their misses on the CPU, the prompt's were copied.
    assert!(stats.cpu_uses > 0 && stats.cpu_ms > 0.0, "{stats:?}");
    assert!(stats.cpu_uses <= 2 * 8 * 40, "{stats:?}");
    assert!(stats.promoted <= 2 * 64, "{stats:?}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_tiny_ram_budget_fails_cleanly() {
    let _g = gpu();
    let desc = qwen4exp();
    let files = shard_paths();
    let io = Arc::new(ShardIo::open(&files).expect("open shards"));

    // 1. Placement marks experts for RAM but ram_expert_bytes is tiny (1 MiB): must return OOM naming sizes.
    let mut pl = Placement::new(files.clone());
    pl.n_moe_layers = 40;
    pl.n_experts = 256;
    pl.expert_tier = vec![TIER_RAM; 40 * 256];
    pl.ram_expert_bytes = 1 << 20;
    let err = desc
        .create_with(
            &files[0],
            MAX_SEQ,
            &tunables(&desc, &[]),
            Some(&pl),
            Some(io.clone()),
        )
        .expect_err("tiny RAM budget must fail");
    assert_eq!(err.status, Status::Oom, "got {err:?}");
    assert!(
        err.message.contains("MiB"),
        "OOM message should name sizes: {}",
        err.message
    );

    // 2. Placement asks for a tiny non-zero VRAM expert cache (< 8 experts): must return OOM naming sizes.
    let mut pl2 = Placement::new(files.clone());
    pl2.vram_expert_bytes = 1 << 20;
    let err2 = desc
        .create_with(
            &files[0],
            MAX_SEQ,
            &tunables(&desc, &[]),
            Some(&pl2),
            Some(io),
        )
        .expect_err("tiny VRAM expert cache must fail");
    assert_eq!(err2.status, Status::Oom, "got {err2:?}");
    assert!(
        err2.message.contains("MiB"),
        "OOM message should name sizes: {}",
        err2.message
    );
}

/// A prefill whose `start` is the committed end continues the sequence, bit for bit as if the whole
/// sequence had been read at once; any other `start`, or other tokens before it, is refused.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_prefill_continues_a_sequence() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let ids = &task.prompt_tokens;
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let bits = |l: Option<Vec<f32>>| -> Vec<u32> {
        l.expect("logits").iter().map(|v| v.to_bits()).collect()
    };
    let whole = bits(eng.prefill(ids, 0, &[], true).expect("whole").logits);

    let cut = ids.len() / 2;
    eng.prefill(&ids[..cut], 0, &[], false).expect("first half");
    let mut other = ids.clone();
    other[cut - 1] += 1;
    for (tokens, start) in [(ids, cut - 1), (ids, cut + 1), (&other, cut)] {
        let e = eng
            .prefill(tokens, start, &[], false)
            .expect_err("not a continuation");
        assert_eq!(e.status, Status::Invalid, "{e:?}");
    }
    // A refusal leaves the sequence as it was. One token by forward, the rest by prefill.
    eng.forward(&ids[cut..=cut], cut).expect("forward");
    let rest = eng.prefill(ids, cut + 1, &[], true).expect("second half");
    assert!(
        bits(rest.logits) == whole,
        "the continued prefill's logits differ from the whole prefill's"
    );

    // Generating with forward and with one-token prefills gives the same tokens, so what the logit
    // gate measures through prefill holds for decoding.
    let n = 32;
    let decoded = greedy(&mut eng, ids, n);
    let mut seq = ids.clone();
    let mut start = 0;
    while seq.len() < ids.len() + n {
        let next = eng.prefill(&seq, start, &[], false).expect("prefill").first;
        start = seq.len();
        seq.push(next);
    }
    assert_eq!(decoded, seq[ids.len()..]);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_long_prefill_is_chunk_independent() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let task = tasks
        .iter()
        .find(|t| t.name == "write tests")
        .expect("write tests task in reference");
    assert!(
        task.prompt_tokens.len() > 2051,
        "write tests prompt ({}) must cross QSA sparse rank 2051",
        task.prompt_tokens.len()
    );

    let mut shas = Vec::new();
    for pf_cols in [2048, 1000, 130] {
        let pl = planned_placement(&desc, MAX_SEQ, &[("pf_cols", pf_cols)], Some(4 << 30));
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[("pf_cols", pf_cols)], &pl);
        let sha = prefill_sha(&mut eng, &task.prompt_tokens);
        shas.push((pf_cols, sha));
    }
    for (pf_cols, sha) in &shas[1..] {
        assert_eq!(
            sha, &shas[0].1,
            "write tests prefill logits at pf_cols={pf_cols} differ from pf_cols={}",
            shas[0].0
        );
    }
}

/// Next tokens equal to the reference's along its 64 tokens, per prompt in reference order. A
/// regression floor, not the gate: the counts measured for M3 (59, 63, 60, 62, 63 and 61) less 2.
#[cfg(feature = "cuda")]
const TEACHER_FORCED_FLOOR: [usize; 6] = [57, 61, 58, 60, 61, 59];

/// The M3 gate (docs/specs/2026-12-12-torsion-design.md §2): along the frozen reference's tokens on
/// the six coding prompts, Torsion's logits are no farther from llama.cpp's reference configuration
/// than llama.cpp's two farthest recorded configurations are from each other.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_logits_are_within_llama_cpp_spread() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let lr = load_logit_reference();
    assert_eq!(rf.tasks.len(), TEACHER_FORCED_FLOOR.len());
    assert_eq!(rf.tasks.len(), lr.tasks.len());
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let mut failures = Vec::new();
    let (mut sum, mut positions, mut same) = (0.0, 0, 0);
    for ((task, want), floor) in rf.tasks.iter().zip(&lr.tasks).zip(TEACHER_FORCED_FLOOR) {
        assert_eq!(task.name, want.name);
        let n = task.greedy_tokens.len();
        assert_eq!((want.top_ids.len(), want.top_logits.len()), (n, n));
        let mut seq = task.prompt_tokens.clone();
        let mut start = 0;
        let (mut task_sum, mut hits) = (0.0, 0);
        for k in 0..n {
            let pf = eng.prefill(&seq, start, &[], true).expect("prefill");
            let logits = pf.logits.expect("logits");
            task_sum += logit_distance(&logits, &want.top_ids[k], &want.top_logits[k]);
            hits += usize::from(pf.first == task.greedy_tokens[k]);
            start = seq.len();
            seq.push(task.greedy_tokens[k]);
        }
        eprintln!(
            "{:13} distance {:.4}, next token equal {hits}/{n}",
            task.name,
            task_sum / n as f64
        );
        if hits < floor {
            failures.push(format!(
                "{}: next token equal {hits}/{n} < {floor}",
                task.name
            ));
        }
        sum += task_sum;
        positions += n;
        same += hits;
    }
    let distance = sum / positions as f64;
    let (farthest, bound) = lr
        .llama_distances
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("llama.cpp distances");
    eprintln!(
        "all           distance {distance:.4}, next token equal {same}/{positions}; llama.cpp's farthest pair: {farthest} {bound:.4}"
    );
    if distance > *bound {
        failures.push(format!(
            "distance {distance:.4} from the reference, farther than llama.cpp's {farthest} are apart, {bound:.4}"
        ));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Plan PF1: prefill and token-by-token forward agree on every argmax and on the last logits. They
/// share `pass()`, whose per-column arithmetic does not depend on how many columns a pass carries,
/// so the last logits must be bitwise equal: a prefill at `pf_cols` 1 runs exactly the passes a
/// token-by-token forward runs.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_prefill_matches_forward() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let prompt = &tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement")
        .prompt_tokens;
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let n = prompt.len();

    let full_logits = {
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);

        // 1. Batched prefill over the whole prompt, plus 8 greedy decode steps.
        let pf_full = eng.prefill(prompt, 0, &[], true).expect("prefill full");
        let full_logits = pf_full.logits.expect("full logits");
        assert!(full_logits.iter().all(|x| x.is_finite()));
        let mut batched_tail = vec![pf_full.first];
        for step in 0..8 {
            let last = *batched_tail.last().unwrap();
            let out = eng.forward(&[last], n + step).expect("forward");
            batched_tail.push(out[0]);
        }

        // 2. Token-by-token: prefill token 0, then forward tokens 1..n-1 one at a time (the argmax
        //    after every prompt token), then 8 greedy decode steps.
        let pf0 = eng.prefill(&prompt[..1], 0, &[], false).expect("prefill 0");
        let mut step_argmax = vec![pf0.first];
        for (pos, &tok) in prompt.iter().enumerate().skip(1) {
            let out = eng.forward(&[tok], pos).expect("forward");
            step_argmax.push(out[0]);
        }
        assert_eq!(step_argmax[n - 1], pf_full.first, "final argmax differs");
        let mut step_tail = vec![step_argmax[n - 1]];
        for step in 0..8 {
            let last = *step_tail.last().unwrap();
            let out = eng.forward(&[last], n + step).expect("forward");
            step_tail.push(out[0]);
        }
        assert_eq!(step_tail, batched_tail, "post-prefill decode diverges");

        // 3. Every argmax of a batched pass: the prompt in forwards of up to 16 columns.
        let _ = eng.prefill(&prompt[..1], 0, &[], false).expect("prefill 0");
        let mut batched_argmax = vec![step_argmax[0]];
        let mut pos = 1;
        while pos < n {
            let end = (pos + 16).min(n);
            batched_argmax.extend(
                eng.forward(&prompt[pos..end], pos)
                    .expect("batched forward"),
            );
            pos = end;
        }
        assert_eq!(
            batched_argmax, step_argmax,
            "a batched column's argmax differs"
        );

        // 4. Prefix prefills agree with token-by-token forward.
        for len in [1, 2, 4, 8, 16, 32, 64, n] {
            let pf = eng
                .prefill(&prompt[..len], 0, &[], false)
                .expect("prefix prefill");
            assert_eq!(pf.first, step_argmax[len - 1], "argmax at prefix len {len}");
        }
        full_logits
    };

    // 5. Last logits: the prefill at pf_cols 1 (token-by-token passes) equals the batched one.
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[("pf_cols", 1)], &pl);
    let step_logits = eng
        .prefill(prompt, 0, &[], true)
        .expect("prefill at pf_cols 1")
        .logits
        .expect("logits");
    let max_diff = full_logits
        .iter()
        .zip(&step_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        full_logits
            .iter()
            .zip(&step_logits)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "last logits differ between prefill and token-by-token passes (max |diff| {max_diff})"
    );
}

/// The dense/sparse attention switch (rank 2051) at chunk and decode boundaries: a prefill whose
/// second chunk starts exactly at rank 2051, one that runs every column alone (`pf_cols` 1, the
/// token-by-token passes, crossing ranks 2049-2052), and prefill + decode across the switch.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_sparse_switch_boundaries_are_bitwise() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let wt = &tasks
        .iter()
        .find(|t| t.name == "write tests")
        .expect("write tests")
        .prompt_tokens;
    let toks = &wt[..2053];
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));

    let (chunked, decoded) = {
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[("pf_cols", 2051)], &pl);
        // Chunks [0, 2051) and [2051, 2053): the second starts at the first sparse rank.
        let pf = eng.prefill(toks, 0, &[], true).expect("prefill 2053");
        let chunked = (pf.first, pf.logits.expect("logits"));
        // Prefill 2049 tokens, then decode ranks 2049, 2050, 2051 and 2052 one at a time.
        let _ = eng
            .prefill(&toks[..2049], 0, &[], false)
            .expect("prefill 2049");
        let mut decoded = Vec::new();
        for (pos, &tok) in toks.iter().enumerate().skip(2049) {
            decoded.push(eng.forward(&[tok], pos).expect("forward")[0]);
        }
        // Each decode argmax equals the prefill of the same prefix.
        for (k, len) in (2050..=2052).enumerate() {
            let pf = eng
                .prefill(&toks[..len], 0, &[], false)
                .expect("prefix prefill");
            assert_eq!(pf.first, decoded[k], "argmax after rank {}", len - 1);
        }
        (chunked, decoded)
    };
    assert_eq!(
        *decoded.last().unwrap(),
        chunked.0,
        "decode to rank 2052 vs prefill"
    );

    let mut eng = create_with_placement(&desc, MAX_SEQ, &[("pf_cols", 1)], &pl);
    let single = eng
        .prefill(toks, 0, &[], true)
        .expect("prefill at pf_cols 1")
        .logits
        .expect("logits");
    assert!(
        chunked
            .1
            .iter()
            .zip(&single)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "a chunk starting at rank 2051 and token-by-token passes give different logits"
    );
}

/// Decoding from a dense prompt into sparse attention (rank 2051), with the experts missing in VRAM
/// on the CPU, gives the logits of `expert_compute` 0. The first engine is the hybrid one: run alone,
/// this test launches the sparse kernels for the first time in the middle of a decode step.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_decode_crosses_into_sparse_attention() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let toks = &tasks
        .iter()
        .find(|t| t.name == "write tests")
        .expect("write tests")
        .prompt_tokens[..2056];
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let run = |mode: i32| {
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[("expert_compute", mode)], &pl);
        let first = 2046;
        eng.prefill(&toks[..first], 0, &[], false).expect("prefill");
        let logits: Vec<Vec<u32>> = (first..toks.len())
            .map(|pos| logits_from(&mut eng, &toks[..=pos], pos))
            .collect();
        (logits, eng.expert_stats().expect("expert_stats").cpu_uses)
    };
    let (hybrid, on_cpu) = run(1);
    let (copied, none) = run(0);
    assert!(on_cpu > 0);
    assert_eq!(none, 0);
    for (k, (a, b)) in hybrid.iter().zip(&copied).enumerate() {
        assert!(a == b, "the logits of rank {} differ", 2046 + k);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_prefill_is_bit_identical_across_tunables() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let prompt = &tasks
        .iter()
        .find(|t| t.name == "implement")
        .expect("implement")
        .prompt_tokens;

    // Placement is proven bit-identical in qwen4exp_placement_does_not_change_bits; use the fast
    // file-tier placement here so creating 23 engine instances stays quick. Its 16-slot cache runs
    // the multi-wave path (more experts per layer than slots), which must equal the planned
    // placement's pinned logits too.
    let baseline = {
        let mut eng = create(&desc, MAX_SEQ, &[]);
        prefill_sha(&mut eng, prompt)
    };
    assert_eq!(baseline, pinned_sha("implement"), "multi-wave fallback");

    // Up to 16 columns the experts run in groups; 16 columns choose more experts than the 16 slots
    // hold, so their groups take several waves too.
    for pf_cols in [7, 16, 64, 130, 1000, 2048] {
        let mut eng = create(&desc, MAX_SEQ, &[("pf_cols", pf_cols)]);
        assert_eq!(
            prefill_sha(&mut eng, prompt),
            baseline,
            "pf_cols={pf_cols} changed prefill logits"
        );
    }
    for gemv_cols in 1..=16 {
        let mut eng = create(&desc, MAX_SEQ, &[("gemv_cols", gemv_cols)]);
        assert_eq!(
            prefill_sha(&mut eng, prompt),
            baseline,
            "gemv_cols={gemv_cols} changed prefill logits"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
fn qwen4exp_logits_match_reference() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);

    let refactor = rf.tasks.iter().find(|t| t.name == "refactor").unwrap();
    let got300 = prefill_sha(&mut eng, &refactor.prompt_tokens[..300]);
    assert_eq!(
        got300,
        rf.logits_sha256
            .as_deref()
            .expect("logits_sha256 pinned in bench/data/qwen4_35b_reference.json"),
        "refactor[..300] logits_sha256 mismatch"
    );
    for t in &rf.tasks {
        let got = prefill_sha(&mut eng, &t.prompt_tokens);
        let want = t
            .prefill_logits_sha256
            .as_deref()
            .expect("prefill_logits_sha256 pinned in bench/data/qwen4_35b_reference.json");
        assert_eq!(got, want, "{} prefill_logits_sha256 mismatch", t.name);
    }
}
