//! GPU tests of the `qwen4exp` / `cuda` engine against the llama.cpp `b13259` reference in
//! `bench/data/qwen4_35b_reference.json`, plus the GPU-free PLE n-gram hash check against
//! `bench/ple_hash_ref.py`.
//!
//! GPU tests are ignored by default: they need an NVIDIA GPU (sm_80 or newer), a `cuda` build,
//! and the Qwen4 35B-A3B `UD-Q4_K_M` GGUF shard 1 named by `HYPERBURN_QWEN4_GGUF` (shard 2 sits
//! beside it). Run them with `cargo test --release --features cuda -p hyperburn-sys --test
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
use hyperburn_sys::engine::{
    Engine, EngineDesc, EngineError, ExpertStats, KvPart, NativeEngine, RoundIn, RoundKind,
    RoundOut, Sampling, Snap, Status,
};
#[cfg(feature = "cuda")]
use hyperburn_sys::io::{
    Completion, HostIo, Placement, Request, ShardIo, TIER_FILE, TIER_RAM, TIER_VRAM,
};
#[cfg(feature = "cuda")]
use hyperburn_sys::plugin::CudaPlugin;
#[cfg(feature = "cuda")]
use sha2::{Digest, Sha256};

/// Bytes of the model's largest expert.
#[cfg(feature = "cuda")]
const LARGEST_EXPERT: u64 = 2_301_952;

/// Bytes of the slots for the smaller experts, those of 32 of the trunk's 40 layers. A large VRAM cache has them beside
/// slots for the largest.
#[cfg(feature = "cuda")]
const SMALLER_SLOT: u64 = 1_900_544;

/// Layers of the trunk, which every pass goes through.
#[cfg(feature = "cuda")]
const TRUNK: usize = 40;

/// Layers with experts: the trunk's and, behind them, the draft layer.
#[cfg(feature = "cuda")]
const EXPERT_LAYERS: usize = TRUNK + 1;

/// Bytes of a snapshot slot: the state of 30 linear layers, the history of the n-gram convolution, the residual
/// that the draft layer goes on from, and the 3 raw indexer keys of each of the 11 attention layers.
#[cfg(feature = "cuda")]
const SLOT_BYTES: u64 =
    30 * 4 * (3 * 8192 + 32 * 128 * 128) + 4 * 9 * 8192 + 4 * 8192 + 11 * 3 * 128 * 2;
#[cfg(feature = "cuda")]
const _: () = assert!(SLOT_BYTES <= hyperburn_plan::SNAPSHOT_SLOT_BYTES);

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
    let shard1 = std::env::var_os("HYPERBURN_QWEN4_GGUF")
        .map(PathBuf::from)
        .expect(
            "set HYPERBURN_QWEN4_GGUF to shard 1 of the Qwen4 35B-A3B GGUF (architecture qwen4exp)",
        );
    let s = shard1.to_string_lossy();
    let shard2 = PathBuf::from(s.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"));
    assert_ne!(
        shard1,
        shard2,
        "expected HYPERBURN_QWEN4_GGUF to end with -00001-of-00002.gguf, got {}",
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
    let plugin = CudaPlugin::load().expect("hyperburn_cuda plugin loads");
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

/// The snapshot slots an engine with these settings makes if there is RAM for them.
#[cfg(feature = "cuda")]
fn snapshot_slots(desc: &EngineDesc, overrides: &[(&str, i32)]) -> usize {
    let all = desc.tunables();
    let i = all.iter().position(|t| t.name == "snapshot_slots");
    tunables(desc, overrides)[i.expect("the tunable snapshot_slots")] as usize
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
    let model = hyperburn_gguf::GgufModel::open(&files[0]).expect("open GGUF model");
    let layout = hyperburn_plan::ModelLayout::from_gguf(&model)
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
    let hw = hyperburn_hw::detect();
    let mut req = hyperburn_plan::PlanRequest::new(max_seq as u32);
    req.ram_budget = ram_budget;
    req.snapshot_slots = snapshot_slots(desc, overrides) as u32;
    let plan = hyperburn_plan::plan(&hw, &layout, engine_vram, &req).expect("plan");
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
fn sha_logits(logits: &[f32]) -> String {
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    hex(&Sha256::digest(&bytes))
}

#[cfg(feature = "cuda")]
fn prefill_sha(e: &mut NativeEngine, ids: &[i32]) -> String {
    let pf = e.prefill(ids, 0, &[], true).expect("prefill");
    let logits = pf.logits.expect("logits");
    assert_eq!(logits.len(), e.info().vocab);
    sha_logits(&logits)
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
    /// From the request for a part of an expert after so many others on, no completion comes for so long.
    delay_expert: Option<(usize, Duration)>,
    /// The poll after so many others fails, once.
    fail_poll_after: Option<usize>,
    /// Parts of the first shard: requests that touch one fail, those of read_at too.
    fail_in: Vec<std::ops::Range<u64>>,
    /// From the first request that touches one on, no completion comes for so long.
    delay_in: Option<(Vec<std::ops::Range<u64>>, Duration)>,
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

    /// Runs `f` and counts the expert matrices it reads directly, past the queue.
    fn direct_reads(&self, f: impl FnOnce()) -> i64 {
        self.arm(i64::MAX);
        f();
        self.disarm();
        i64::MAX - self.countdown.load(Ordering::SeqCst)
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
        self.delay_experts_after(0, delay);
    }

    /// The same after `n` more requests.
    fn delay_experts_after(&self, n: usize, delay: Duration) {
        self.queue.lock().unwrap().delay_expert = Some((n, delay));
    }

    /// From now on, every read in these parts of the first shard fails.
    fn fail_in(&self, parts: &[std::ops::Range<u64>]) {
        self.queue.lock().unwrap().fail_in = parts.to_vec();
    }

    /// The next request in these parts of the first shard, and all completions from then on, come `delay` late.
    fn delay_in(&self, parts: &[std::ops::Range<u64>], delay: Duration) {
        self.queue.lock().unwrap().delay_in = Some((parts.to_vec(), delay));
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
fn in_parts(parts: &[std::ops::Range<u64>], offset: u64) -> bool {
    parts.iter().any(|p| p.contains(&offset))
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
        if file == 0 && in_parts(&self.queue.lock().unwrap().fail_in, offset) {
            return Err(std::io::Error::other("injected read failure"));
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
        if r.file == 0 {
            if in_parts(&q.fail_in, r.offset) {
                r.offset = 1 << 50;
            }
            if let Some((_, delay)) = q.delay_in.take_if(|(parts, _)| in_parts(parts, r.offset)) {
                q.quiet_until = Some(Instant::now() + delay);
            }
        }
        if r.len >= 64 << 10 {
            q.experts += 1;
            match q.delay_expert.take() {
                Some((0, delay)) => q.quiet_until = Some(Instant::now() + delay),
                n => q.delay_expert = n.map(|(n, delay)| (n - 1, delay)),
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
        // The one way for a poll to fail: the engine gets HYPERBURN_ERR_IO.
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
            let got = hyperburn_sys::qwen4exp_ple_rows(seq, rank);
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
    assert!(info.has_mtp);
    assert_eq!(info.n_snapshot_slots, snapshot_slots(&desc, &[]));
    assert!(info.vram_bytes >= vram);

    // It has no sequence yet, and nothing in its slots.
    assert_eq!(eng.snapshot(0).unwrap_err().status, Status::Invalid);
    assert_eq!(eng.restore(0).unwrap_err().status, Status::Invalid);
    assert_eq!(round(&mut eng, 1, &[]).unwrap_err().status, Status::Invalid);
    assert_eq!(eng.commit(1).unwrap_err().status, Status::Invalid);

    // One-token smoke prefill produces finite logits and a valid argmax.
    let pf = eng
        .prefill(&[248045], 0, &[], true)
        .expect("1-token prefill");
    assert!((0..info.vocab as i32).contains(&pf.first));
    let logits = pf.logits.expect("logits");
    assert_eq!(logits.len(), info.vocab);
    assert!(logits.iter().all(|x| x.is_finite()));

    // What a round refuses leaves the sequence as it was.
    let invalid = |r: Result<(), EngineError>| assert_eq!(r.unwrap_err().status, Status::Invalid);
    invalid(eng.commit(1));
    invalid(round(&mut eng, -1, &[]).map(drop));
    invalid(round(&mut eng, 1, &[info.vocab as i32]).map(drop));
    invalid(round(&mut eng, 1, &[1; 16]).map(drop));
    for (kind, k, k_mtp) in [
        (RoundKind::Mtp, 0, 16),
        (RoundKind::Lookup, 16, 0),
        (RoundKind::LookupGated, 1, 16),
        (RoundKind::LookupGated, 0, 1),
        (RoundKind::LookupGated, 1, 0),
    ] {
        let lookup = vec![1; k];
        let r = eng.round(&RoundIn {
            g: 1,
            kind,
            k,
            k_mtp,
            lookup,
            keep_above: 0.0,
        });
        assert_eq!(
            r.unwrap_err().status,
            Status::Invalid,
            "{kind:?} {k} {k_mtp}"
        );
    }
    invalid(mtp_round(&mut eng, -1, 1).map(drop));
    // A round is committed, with one to all of its columns, before anything goes on from it.
    round(&mut eng, pf.first, &[1, 2]).expect("round");
    invalid(round(&mut eng, 1, &[]).map(drop));
    invalid(eng.forward(&[1], 1).map(drop));
    invalid(eng.prefill(&[248045, pf.first, 1], 1, &[], false).map(drop));
    invalid(eng.commit(0));
    invalid(eng.commit(4));
    eng.commit(1).expect("commit");
    invalid(eng.commit(1));
    invalid(eng.forward(&[1], 1).map(drop));
    eng.forward(&[1], 2).expect("forward");
    // A new prompt needs no commit.
    round(&mut eng, 1, &[1]).expect("round");
    eng.prefill(&[248045], 0, &[], false).expect("prefill");
    invalid(eng.commit(1));
    // Rounds end where the sequence has to.
    let long: Vec<i32> = (0..MAX_SEQ as i32 - 2).collect();
    eng.prefill(&long, 0, &[], false).expect("prefill");
    invalid(round(&mut eng, 1, &[1, 2]).map(drop));
    invalid(mtp_round(&mut eng, 1, 2).map(drop));
    invalid(gated_round(&mut eng, 1, &[1], 2).map(drop));
    mtp_round(&mut eng, 1, 1).expect("round");
    eng.commit(1).expect("commit");
    invalid(mtp_round(&mut eng, 1, 1).map(drop));
    mtp_round(&mut eng, 1, 0).expect("round");
    eng.commit(1).expect("commit");
    invalid(round(&mut eng, 1, &[]).map(drop));
    invalid(mtp_round(&mut eng, 1, 0).map(drop));

    // The profile counts every round's passes: the first, further drafts, and the one that verifies.
    let profile = eng.profile().expect("profile");
    assert_eq!([profile[0].1, profile[1].1, profile[2].1], [4, 0, 4]);
    assert!(profile[0].0 > 0.0 && profile[1].0 == 0.0 && profile[2].0 > 0.0);
}

/// A round that verifies `drafts` after `g`.
#[cfg(feature = "cuda")]
fn round(e: &mut NativeEngine, g: i32, drafts: &[i32]) -> Result<RoundOut, EngineError> {
    e.round(&RoundIn {
        g,
        kind: RoundKind::Lookup,
        k: drafts.len(),
        k_mtp: 0,
        lookup: drafts.to_vec(),
        keep_above: 0.0,
    })
}

/// A round with `k` drafts of the draft layer after `g`.
#[cfg(feature = "cuda")]
fn mtp_round(e: &mut NativeEngine, g: i32, k: usize) -> Result<RoundOut, EngineError> {
    e.round(&RoundIn {
        g,
        kind: RoundKind::Mtp,
        k: 0,
        k_mtp: k,
        lookup: Vec::new(),
        keep_above: 0.0,
    })
}

/// A round with these drafts if the draft layer's first one equals theirs, and with `k_mtp` of its drafts if not.
#[cfg(feature = "cuda")]
fn gated_round(
    e: &mut NativeEngine,
    g: i32,
    drafts: &[i32],
    k_mtp: usize,
) -> Result<RoundOut, EngineError> {
    e.round(&RoundIn {
        g,
        kind: RoundKind::LookupGated,
        k: drafts.len(),
        k_mtp,
        lookup: drafts.to_vec(),
        keep_above: 0.0,
    })
}

/// The columns of a round that count: the token given and the drafts that the pass before chose too.
#[cfg(feature = "cuda")]
fn right_columns(out: &RoundOut) -> usize {
    1 + (0..out.k)
        .take_while(|&i| out.draft[i + 1] == out.target[i])
        .count()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
        let mut set = vec![("kv_mode", 0)];
        set.extend_from_slice(overrides);
        let mut eng = create_with_placement(&desc, MAX_SEQ, &set, pl);
        prefill_sha(&mut eng, prompt)
    };

    // 1. The planner's default placement on this machine (no RAM budget): the largest RAM tier the
    //    free RAM allows, in pinned memory up to the cap. What no longer fits when the engine
    //    allocates it is demoted to the file tier.
    let plan_pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], None);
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
    all_ram.expert_tier = vec![TIER_RAM; EXPERT_LAYERS * 256];
    all_ram.ram_expert_bytes = EXPERT_LAYERS as u64 * 256 * LARGEST_EXPERT;
    all_ram.ram_pageable_bytes = 0;
    assert_eq!(sha_of(&all_ram, &[]), want, "every expert in the RAM tier");

    // 3. A VRAM cache of exactly one layer (layers 32-39: 256 * 2,301,952 = 589,299,712 B).
    let one_layer_bytes = 256u64 * 2_301_952;
    let mut one_layer_pl = plan_pl.clone();
    one_layer_pl.vram_expert_bytes = one_layer_bytes;
    assert_eq!(sha_of(&one_layer_pl, &[]), want, "one-layer VRAM cache");

    // 4. A RAM budget forcing about a third of the experts to the file tier (2/3 of 20.15 GB),
    //    with a one-layer cache and lfu_age = 64 (aging never changes bits either).
    let mut split_pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(13_432_957_610));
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
    let pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    let run = |limit_mib: i32| {
        let mut eng = create_with_placement(
            &desc,
            MAX_SEQ,
            &[("kv_mode", 0), ("pin_limit_mib", limit_mib)],
            &pl,
        );
        let sha = prefill_sha(&mut eng, prompt);
        (sha, eng.expert_stats().expect("expert_stats"))
    };
    // As planned (no limit): RAM-tier hits in the first layer of each expert size. A prompt takes places from the later
    // ones when it has none of their size behind it.
    let in_every_size = |st: &ExpertStats| [0, 8, 32].iter().all(|&l| st.layer_hits[l][1] > 0);
    let (sha, planned) = run(0);
    assert_eq!(sha, want, "planned placement");
    assert!(in_every_size(&planned), "{planned:?}");
    assert_eq!(
        (planned.ram_pinned_bytes, planned.ram_pageable_bytes),
        (pl.ram_expert_bytes, 0)
    );
    // A 1 GiB ceiling demotes the highest ids to the file tier, in every layer alike. Create
    // succeeds, no bit changes.
    let (sha, part) = run(1024);
    assert_eq!(sha, want, "1 GiB pinned");
    assert!(in_every_size(&part), "{part:?}");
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
        let mut eng = create_with_placement(
            &desc,
            MAX_SEQ,
            &[("kv_mode", 0), ("pin_limit_mib", limit_mib)],
            &mixed,
        );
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_ordinary_ram_does_not_change_bits() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pinned_logits = pinned_sha("implement");
    let pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    let total = pl.ram_expert_bytes + pl.ram_pageable_bytes;
    let mut want: Option<Trace> = None;
    for (kind, split) in [
        ("pinned", with_pinned(&pl, total)),
        ("ordinary", with_pinned(&pl, 0)),
        ("mixed", with_pinned(&pl, total / 2)),
    ] {
        for mode in [0, 1] {
            let what = format!("{kind} RAM, expert_compute {mode}");
            let mut eng = create_with_placement(
                &desc,
                MAX_SEQ,
                &[("kv_mode", 0), ("expert_compute", mode)],
                &split,
            );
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_ram_shortage_demotes_to_the_file_tier() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let want = pinned_sha("implement");
    let planned = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    let pl = with_pinned(&planned, 2 << 30);
    const MARGIN_MIB: i32 = 1000;
    // MiB that fit beside the margin: some of the ordinary part, some of the pinned part, nothing.
    for fits in [3072, 1024, 0] {
        let set = [
            ("kv_mode", 0),
            ("ram_margin_mib", MARGIN_MIB),
            ("ram_available_mib", MARGIN_MIB + fits),
        ];
        let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
        assert_eq!(
            prefill_sha(&mut eng, &task.prompt_tokens),
            want,
            "{fits} MiB"
        );
        // Before a token is decoded: it may find in RAM what the prompt has read.
        let after_prompt = eng.expert_stats().expect("expert_stats").layer_hits;
        let next = eng
            .forward(&task.greedy_tokens[..1], task.prompt_tokens.len())
            .expect("forward");
        assert_eq!(next[0], task.greedy_tokens[1], "{fits} MiB");
        let st = eng.expert_stats().expect("expert_stats");
        // The snapshot slots are made first.
        let slots = eng.info().n_snapshot_slots as u64;
        assert_eq!(slots > 0, fits > 0, "{fits} MiB");
        let room = ((fits as u64) << 20) - slots * SLOT_BYTES;
        let got = st.ram_pinned_bytes + st.ram_pageable_bytes;
        assert!(got <= room, "{fits} MiB: {st:?}");
        assert!(got + LARGEST_EXPERT > room, "{fits} MiB: {st:?}");
        assert_eq!(st.ram_pageable_bytes > 0, fits > 2048, "{fits} MiB: {st:?}");
        // What is left of the tier is spread over the layers. Seen in the first layer of each expert size: a prompt
        // takes places from the later ones when it has none of their size behind it.
        for l in [0, 8, 32] {
            assert_eq!(
                after_prompt[l][1] > 0,
                fits > 0,
                "{fits} MiB, layer {l}: {after_prompt:?}"
            );
        }
    }
}

/// Free VRAM of the engine's GPU in bytes, of all processes.
#[cfg(feature = "cuda")]
fn free_vram() -> u64 {
    let gpu = hyperburn_hw::detect()
        .gpus
        .into_iter()
        .next()
        .expect("a GPU");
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

/// What the CPU computes for a prompt goes to VRAM through a buffer with room for 4,096 outputs of 8 KB, or
/// for all of a pass if those are fewer. It is part of the VRAM the engine asks for, unless the GPU computes
/// all experts.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_counts_the_buffer_of_the_cpus_outputs() {
    let _g = gpu();
    let desc = qwen4exp();
    let files = shard_paths();
    let placement = Placement::new(files.clone());
    let vram = |pf_cols: i32, expert_compute: i32| {
        let set = [("pf_cols", pf_cols), ("expert_compute", expert_compute)];
        desc.vram_bytes_with(&files[0], MAX_SEQ, &tunables(&desc, &set), Some(&placement))
            .expect("vram_bytes_with")
    };
    for (pf_cols, outputs) in [(8192, 4096), (512, 4096), (64, 64 * 8), (16, 0)] {
        assert_eq!(
            vram(pf_cols, 1) - vram(pf_cols, 0),
            outputs * 8192,
            "pf_cols {pf_cols}"
        );
    }
}

/// A create that fails for want of host memory right after one of its VRAM allocations frees it: a
/// server tries again in the same process, on the next request.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_failed_create_frees_its_vram() {
    let _g = gpu();
    let desc = qwen4exp();
    let tasks = load_reference();
    let task = tasks.iter().find(|t| t.name == "implement").unwrap();
    let pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(1 << 30));
    // The first engine also creates the CUDA context, which stays.
    let eng = create_with_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], &pl);
    let vram = eng.info().vram_bytes;
    drop(eng);
    let mut kept = Vec::new();
    for nth in 1..=3 {
        let before = free_vram_after_drop();
        let Err(e) = try_create(&desc, MAX_SEQ, &[("kv_mode", 0), ("refuse_vram", nth)], &pl)
        else {
            panic!("create succeeds without host memory");
        };
        assert_eq!(e.status, Status::Oom, "{e}");
        assert!(e.message.contains("left for this process"), "{e}");
        kept.push(vram_missing(before));
    }
    assert_eq!(kept, [0, 0, 0], "MiB of VRAM kept by the failed creates");
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], &pl);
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
const COMMIT_ROOM: &str = "HYPERBURN_TEST_COMMIT_ROOM_MIB";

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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
    // Without snapshot slots, whose number would differ between the engine measured and the others.
    let set = [("kv_mode", 0), ("snapshot_slots", 0)];
    let planned = planned_placement(&desc, MAX_SEQ, &set, Some(4 << 30));
    let pl = with_pinned(&planned, 2 << 30);
    let total = planned.ram_expert_bytes + planned.ram_pageable_bytes;

    let mut no_tier = pl.clone();
    no_tier.expert_tier.fill(TIER_FILE);
    let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &no_tier);
    let needs = commit::used();
    let want = greedy(&mut eng, &task.prompt_tokens, 16);
    drop(eng);
    let free = free_vram_after_drop();
    let job = commit::Job::enter();
    job.limit(Some(needs + room));

    let mut eng = match try_create(&desc, MAX_SEQ, &set, &pl) {
        Ok(eng) => eng,
        Err(e) => {
            assert!(room < 256 << 20, "create: {e}");
            assert_eq!(e.status, Status::Oom, "{e}");
            // The shortage passes: the same process can load the model.
            job.limit(None);
            assert_eq!(vram_missing(free), 0, "MiB of VRAM kept after: {e}");
            let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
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
    let steps = want.windows(2);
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
    let mut pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(0));
    assert!(pl.expert_tier.iter().all(|&t| t == TIER_FILE));
    pl.vram_expert_bytes = 256 * 2_301_952;
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(
            &pl.files[0],
            MAX_SEQ,
            &tunables(&desc, &[("kv_mode", 0)]),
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

    // 3. A read takes longer than the GPU waits (1 s). The step runs again.
    io.arm_delay(10, 1500);
    let t0 = Instant::now();
    let next = eng
        .forward(&[task.greedy_tokens[0]], task.prompt_tokens.len())
        .expect("a forward with a slow read");
    let took = t0.elapsed();
    io.disarm();
    assert!(took > Duration::from_secs(1), "took {took:?}");
    assert!(took < Duration::from_secs(4), "took {took:?}");
    assert_eq!(next[0], task.greedy_tokens[1]);
    assert_eq!(
        prefill_sha(&mut eng, &task.prompt_tokens),
        want,
        "after a forward that ran again"
    );
}

/// A prompt whose narrow pass, all of it or the end of a long one, needs experts that come later than
/// the GPU waits runs that pass again, without the limit. Its logits are those of any other, and it is
/// counted once. Nothing else that fails is tried again.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_a_prompt_survives_slow_reads() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let long = &task.prompt_tokens;
    let short = &long[..12];
    let late = Duration::from_millis(1500);
    // A wide pass, then one of 5 columns. Wide ones leave the CPU alone: what it computes tells a narrow pass that
    // did not give up.
    let two_passes = ("pf_cols", long.len() as i32 - 5);
    let set = tunables(&desc, &[("kv_mode", 0), two_passes, ("pf_split", 0)]);
    let mut pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    // The logits after a prompt read with cold caches, and what it added to the statistics: uses by expert
    // and uses computed on the CPU.
    let read = |eng: &mut NativeEngine, prompt: &[i32], delay_after: Option<usize>| {
        eng.set_tunables(&set).expect("cold caches");
        io.fail_experts(0..0);
        if let Some(after) = delay_after {
            io.delay_experts_after(after, late);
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
        let (trunk, draft_layer) = by_layer.split_at(TRUNK);
        assert_eq!(trunk, [8 * prompt.len() as u64; TRUNK]);
        assert_eq!(draft_layer, [0]);
        (sha, uses, b.cpu_uses - a.cpu_uses)
    };

    // Count queued expert-part requests made by the wide pass alone so "long" delays the trailing
    // narrow pass rather than being consumed during the wide pass's async RAM prefetch.
    eng.set_tunables(&set).expect("cold caches");
    io.fail_experts(0..0);
    eng.prefill(&long[..long.len() - 5], 0, &[], false)
        .expect("wide pass");
    let wide_parts = io.experts();

    for (what, prompt, after) in [("short", short, 0), ("long", &long[..], wide_parts)] {
        let (want, uses, on_cpu) = read(&mut eng, prompt, None);
        assert!(on_cpu > 0, "{what}: no narrow pass");
        if what == "long" {
            assert_eq!(want, pinned_sha("implement"));
        }
        let t0 = Instant::now();
        let (got, again, on_cpu) = read(&mut eng, prompt, Some(after));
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

    // By default wide passes compute on the CPU as well. They have no limit either.
    eng.set_tunables(&tunables(&desc, &[("kv_mode", 0), two_passes]))
        .expect("pf_split 1");
    io.delay_experts(late);
    let before = eng.expert_stats().unwrap().cpu_uses;
    assert_eq!(prefill_sha(&mut eng, long), pinned_sha("implement"));
    assert!(eng.expert_stats().unwrap().cpu_uses > before);

    // So does a prompt that continues a sequence.
    eng.set_tunables(&set).expect("cold caches");
    eng.prefill(&long[..long.len() - 5], 0, &[], false)
        .expect("prefill");
    io.delay_experts(late);
    let t0 = Instant::now();
    let got = logits_from(&mut eng, long, long.len() - 5);
    assert!(t0.elapsed() > Duration::from_secs(1), "no slow read");
    assert!(got == logits_from(&mut eng, long, 0), "a continued prompt");

    // A snapshot inside a narrow pass that runs again, after a pass whose columns the first try replayed.
    let (first, all, at) = (12, 24, 17);
    let want = logits_from(&mut eng, &long[..all], 0);
    eng.set_tunables(&set).expect("cold caches");
    eng.prefill(&long[..first], 0, &[], false).expect("prefill");
    io.delay_experts(late);
    let before = eng.expert_stats().unwrap().cpu_uses;
    let snaps = [Snap { pos: at, slot: 0 }];
    let pf = eng
        .prefill(&long[..all], first, &snaps, true)
        .expect("prefill");
    let on_cpu = eng.expert_stats().unwrap().cpu_uses - before;
    assert_eq!(on_cpu, 0, "no wait was given up");
    let bits: Vec<u32> = pf.logits.unwrap().iter().map(|v| v.to_bits()).collect();
    assert!(bits == want, "with a snapshot");
    eng.restore(0).expect("restore");
    let got = logits_from(&mut eng, &long[..all], at);
    assert!(got == want, "from the snapshot of a pass that ran again");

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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_failed_queued_expert_reads_are_read_directly() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pinned = pinned_sha("implement");
    let mut pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let set = tunables(&desc, &[("kv_mode", 0)]);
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

    // The step gives up reads that are later than the 1 s that the GPU waits, which here ends the delay too, and runs
    // again. It does not wait for them, and leaves none under way.
    let baseline = greedy(&mut eng, &task.prompt_tokens, 32);
    eng.prefill(&task.prompt_tokens, 0, &[], false)
        .expect("prefill");
    io.delay_experts(Duration::from_secs(20));
    let t0 = Instant::now();
    for (i, next) in baseline.windows(2).enumerate() {
        assert_eq!(
            eng.forward(&next[..1], end + i).expect("forward"),
            next[1..]
        );
    }
    let took = t0.elapsed();
    assert!(took > Duration::from_secs(1), "no slow read: {took:?}");
    assert!(took < Duration::from_secs(15), "took {took:?}");
    assert_eq!(io.outstanding(), 0);
    let sha = prefill_sha(&mut eng, &task.prompt_tokens);
    assert_eq!(sha, pinned, "after a step that ran again");
}

#[cfg(feature = "cuda")]
const SLOW_STEPS: &str = "HYPERBURN_TEST_SLOW_STEPS";

/// The parts of the first shard that hold the draft layer's experts.
#[cfg(feature = "cuda")]
fn draft_experts(files: &[PathBuf]) -> Vec<std::ops::Range<u64>> {
    let model = hyperburn_gguf::GgufModel::open(&files[0]).expect("open GGUF model");
    ["gate", "up", "down"]
        .map(|part| {
            let name = format!("blk.{TRUNK}.ffn_{part}_exps.weight");
            let t = model.tensor(&name).expect("the draft layer's experts");
            assert_eq!(t.shard, 0);
            t.file_offset..t.file_offset + t.info.n_bytes().expect("a known type")
        })
        .to_vec()
}

/// Runs `child`, whose steps meet slow reads, in a process of its own: only so can its stderr be read, where
/// the engine logs. What it logged of each pass that ran again; the child says how many there were.
#[cfg(feature = "cuda")]
fn slow_steps_log(child: &str) -> Vec<String> {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "--nocapture", child])
        .env(SLOW_STEPS, "1")
        .output()
        .expect("run the child");
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{text}");
    let slow: usize = text
        .lines()
        .find_map(|l| l.strip_prefix("child done, slow steps: "))
        .expect("the child ran")
        .parse()
        .unwrap();
    let log: Vec<String> = text
        .lines()
        .filter(|l| l.contains("runs again"))
        .map(str::to_string)
        .collect();
    assert_eq!(log.len(), slow, "{text}");
    for line in &log {
        println!("{line}");
        assert!(line.contains("took longer than 1.0 s"), "{line}");
    }
    log
}

/// The number after `before` in `line`, which must be there.
#[cfg(feature = "cuda")]
fn number_after(line: &str, before: &str) -> i64 {
    let at = line
        .find(before)
        .unwrap_or_else(|| panic!("no {before:?}: {line}"));
    let rest = &line[at + before.len()..];
    let digits = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..digits]
        .parse()
        .unwrap_or_else(|_| panic!("{before:?}: {line}"))
}

/// A decode step or round that needs experts which come later than the GPU waits is taken back and runs
/// again: the same tokens and logits as without the delay. The log says what the host was doing.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_steps_survive_slow_reads() {
    let _g = gpu();
    for line in &slow_steps_log("slow_steps_child") {
        assert_eq!(
            number_after(line, "gave up at layer "),
            number_after(line, "the host was at layer ")
        );
        // It really waited: a look takes a few us.
        assert!(number_after(line, "the GPU looked ") > 10_000, "{line}");
        assert!(
            (900..3000).contains(&number_after(line, "posted ")),
            "{line}"
        );
        assert!(number_after(line, "reads under way: ") > 0, "{line}");
        assert!(
            (900..3000).contains(&number_after(line, "the oldest for ")),
            "{line}"
        );
        assert_eq!(number_after(line, "read directly: "), 0, "{line}");
    }
}

/// The host may notice that the GPU gave up only once it is done with the layer, for example when the
/// layer's last read was the slow one. The log still says where it was held up, and for how long.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_the_log_names_the_layer_that_held_the_host_up() {
    let _g = gpu();
    for line in &slow_steps_log("slow_last_read_child") {
        assert_eq!(
            number_after(line, "gave up at layer "),
            number_after(line, "the host was at layer "),
            "{line}"
        );
        assert!(
            (1400..3000).contains(&number_after(line, "posted ")),
            "{line}"
        );
        // Which was a read of its own, not a thread that stood still.
        assert!(number_after(line, "read directly: ") > 0, "{line}");
        assert!(
            (1400..3000).contains(&number_after(line, "directly: 8 in ")),
            "{line}"
        );
    }
}

/// The child of `qwen4exp_the_log_names_the_layer_that_held_the_host_up`; does nothing by itself.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "run by qwen4exp_the_log_names_the_layer_that_held_the_host_up"]
fn slow_last_read_child() {
    if std::env::var_os(SLOW_STEPS).is_none() {
        return;
    }
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    // Without a RAM tier, a step reads every expert that is not in VRAM directly, in three parts each, layer by
    // layer. So short a prompt is a narrow pass, which copies nothing to VRAM here: the caches stay as they are.
    let prompt = &task.prompt_tokens[..12];
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(0));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let set = tunables(&desc, &[("promote_max", 0), ("lookahead", 0)]);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    // The token that the first step chooses, the experts that each of its layers reads, and how often it counts each
    // expert as used.
    let mut step = |slow: Option<i64>| -> (i32, Vec<i64>, Vec<u64>) {
        eng.set_tunables(&set).expect("cold caches");
        let first = eng.prefill(prompt, 0, &[], false).expect("prefill").first;
        let a = eng.expert_stats().unwrap();
        if let Some(nth) = slow {
            io.arm_delay(nth, 1500);
        }
        let next = eng.forward(&[first], prompt.len());
        io.disarm();
        let b = eng.expert_stats().unwrap();
        let reads = b
            .layer_hits
            .iter()
            .zip(&a.layer_hits)
            .map(|(b, a)| (b[2] - a[2]) as i64);
        let uses = b.expert_uses.iter().zip(&a.expert_uses).map(|(b, a)| b - a);
        (next.expect("forward")[0], reads.collect(), uses.collect())
    };
    let want = step(None);
    let reads = &want.1;
    let layers: Vec<usize> = (0..reads.len()).filter(|&l| reads[l] > 0).collect();
    // The last part that a layer reads is slow: of the first one that reads, one in the middle, and the last.
    let slow = [
        layers[0],
        layers[layers.len() / 2],
        layers[layers.len() - 1],
    ];
    for l in slow {
        let nth = 3 * reads[..=l].iter().sum::<i64>();
        println!("layer {l}: the last of {} experts comes late", reads[l]);
        // The step that ran again counts the same uses, once.
        assert!(step(Some(nth)) == want, "layer {l}");
    }
    println!("child done, slow steps: {}", slow.len());
}

/// The child of `qwen4exp_steps_survive_slow_reads`; does nothing by itself.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "run by qwen4exp_steps_survive_slow_reads"]
fn slow_steps_child() {
    if std::env::var_os(SLOW_STEPS).is_none() {
        return;
    }
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let start = task.prompt_tokens.len();
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let set = tunables(&desc, &[]);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    let mut seq = task.prompt_tokens.clone();
    let clean = greedy(&mut eng, &task.prompt_tokens, 64);
    seq.extend_from_slice(&clean);
    // Steps and rounds by turns, the latter with a wrong draft. Every third one meets a slow drive, after more or fewer
    // layers: a pass that is given up has replayed the last one's columns into the states of some.
    eng.set_tunables(&set).expect("cold caches");
    eng.prefill(&task.prompt_tokens, 0, &[], false)
        .expect("prefill");
    let a = eng.expert_stats().unwrap();
    let (mut p, mut n_slow, mut columns) = (start, 0, 0);
    for step in 0.. {
        if p + 4 >= seq.len() {
            break;
        }
        if step % 3 == 2 {
            io.delay_experts_after(step * 7, Duration::from_millis(1500));
        }
        let t0 = Instant::now();
        if step % 2 == 0 {
            assert_eq!(eng.forward(&seq[p..=p], p).expect("forward"), [seq[p + 1]]);
            p += 1;
            columns += 1;
        } else {
            let drafts = [seq[p + 1], seq[p + 2] ^ 1, seq[p + 3]];
            let out = round(&mut eng, seq[p], &drafts).expect("round");
            assert_eq!(out.target[..2], seq[p + 1..p + 3], "step {step}");
            eng.commit(2).expect("commit");
            p += 2;
            columns += 4;
        }
        n_slow += usize::from(t0.elapsed() > Duration::from_secs(1));
        if n_slow > 6 {
            break;
        }
    }
    let b = eng.expert_stats().unwrap();
    let hits = b.hits.iter().sum::<u64>() - a.hits.iter().sum::<u64>();
    assert_eq!(hits, 8 * 40 * columns, "every step is counted once");
    assert!(n_slow >= 4, "only {n_slow} slow steps");
    assert_eq!(io.outstanding(), 0);
    let got = logits_from(&mut eng, &seq[..=p], p);
    let whole = logits_from(&mut eng, &seq[..=p], 0);
    assert!(got == whole, "other logits after slow steps");
    println!("child done, slow steps: {n_slow}");
}

/// How far ahead experts are predicted, and how many, never changes a bit, whether the RAM tier has
/// room for them or hardly any.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
        let pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(ram));
        for &(layers, extra) in sets {
            let what = format!(
                "lookahead {layers}, {extra} extra, {} MiB of RAM",
                ram >> 20
            );
            let set = [
                ("kv_mode", 0),
                ("lookahead", layers),
                ("lookahead_extra", extra),
            ];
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
            // 33 passes of one column plus the 3-column pass (multi-column lookahead covers T <= 6);
            // the last layer has none to predict.
            let runs = if layers > 0 { 34 * 39 } else { 0 };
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_failed_predicted_reads_are_harmless() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let end = task.prompt_tokens.len();
    let pinned = pinned_sha("implement");
    let mut pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let set = tunables(
        &desc,
        &[("kv_mode", 0), ("lookahead", 2), ("lookahead_extra", 8)],
    );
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_failed_row_read_ends_the_call() {
    let _g = gpu();
    let desc = qwen4exp();
    let task = load_reference()
        .into_iter()
        .find(|t| t.name == "implement")
        .expect("implement");
    let want = pinned_sha("implement");
    let mut pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(0));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(
            &pl.files[0],
            MAX_SEQ,
            &tunables(&desc, &[("kv_mode", 0)]),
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

/// Rounds choose the tokens and leave the state that one forward per token does, whatever part of their
/// drafts is right: at short ranks, where the attention begins to select blocks, and beyond.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_rounds_equal_plain_decoding() {
    const N: usize = 128;
    const MORE: usize = 40;
    let _g = gpu();
    let desc = qwen4exp();
    let pl = planned_placement(&desc, 8192, &[], None);
    let mut eng = create_with_placement(&desc, 8192, &[], &pl);
    let vocab = eng.info().vocab as i32;
    let prompts = all_prompts();
    let mut draw = 1u64;
    let mut random = |n: usize| {
        draw = draw
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (draw >> 33) as usize % n
    };
    for rank in [60, 2040, 4000] {
        let mut seq = prompts[..rank].to_vec();
        seq.push(eng.prefill(&seq, 0, &[], false).expect("prefill").first);
        while seq.len() <= rank + N {
            let next = eng.forward(&seq[seq.len() - 1..], seq.len() - 1);
            seq.push(next.expect("forward")[0]);
        }
        // Then the last token, or a longer piece of text, which prompt passes read.
        let end = rank + N;
        let mut text = seq.clone();
        text.extend_from_slice(&prompts[..MORE]);
        let plain = logits_from(&mut eng, &seq, end);
        assert!(plain == logits_from(&mut eng, &seq, 0), "forward at {rank}");
        let plain_text = logits_from(&mut eng, &text, 0);

        for right in ["all", "none", "some"] {
            for (goes_on, want) in [(&seq, &plain), (&text, &plain_text)] {
                eng.prefill(&seq[..rank], 0, &[], false).expect("prefill");
                let mut p = rank;
                let mut ks = [0, 1, 2, 5, 11, 15].into_iter().cycle();
                while p < end {
                    let k = ks.next().unwrap().min(end - p - 1);
                    let n_right = match right {
                        "all" => k,
                        "none" => 0,
                        _ => random(k + 1),
                    };
                    let mut drafts = seq[p + 1..p + 1 + k].to_vec();
                    if n_right < k {
                        drafts[n_right] = (drafts[n_right] + 1 + random(1000) as i32) % vocab;
                    }
                    let out = round(&mut eng, seq[p], &drafts).expect("round");
                    let n = n_right + 1;
                    let at = format!("rank {rank}, {right} right, {k} drafts at {p}");
                    assert_eq!((out.k, out.gate_rejected), (k, false), "{at}");
                    assert_eq!(
                        (out.draft[0], &out.draft[1..]),
                        (seq[p], &drafts[..]),
                        "{at}"
                    );
                    assert_eq!(out.target[..n], seq[p + 1..p + 1 + n], "{at}");
                    eng.commit(n).expect("commit");
                    p += n;
                    // Plain steps may come in between.
                    if p < end && random(4) == 0 {
                        assert_eq!(
                            eng.forward(&seq[p..p + 1], p).expect("forward"),
                            [seq[p + 1]]
                        );
                        p += 1;
                    }
                }
                assert!(
                    logits_from(&mut eng, goes_on, end) == *want,
                    "rank {rank}, {right} right: other logits after {} more tokens",
                    goes_on.len() - end
                );
            }
        }
    }
}

/// Rounds of the draft layer's drafts, the most there can be, and rounds of all kinds by turns, choose the tokens and
/// leave the state that one forward per token does. A gate lets the caller's drafts pass exactly if the draft layer's
/// first one is the same.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_rounds_with_drafts_equal_plain_decoding() {
    const N: usize = 200;
    let _g = gpu();
    let desc = qwen4exp();
    let pl = planned_placement(&desc, MAX_SEQ, &[], None);
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let prompts = all_prompts();
    let (mut drafted, mut accepted, mut passed, mut rejected) = (0, 0, 0, 0);
    for rank in [70, 1990] {
        let seq = [
            &prompts[..rank],
            &greedy(&mut eng, &prompts[..rank], N + 1)[..],
        ]
        .concat();
        let end = rank + N;
        let want = logits_from(&mut eng, &seq, 0);
        for mixed in [false, true] {
            eng.prefill(&seq[..rank], 0, &[], false).expect("prefill");
            let (mut p, mut turn) = (rank, 0);
            while p < end {
                let room = end - p - 1;
                let (g, k) = (seq[p], 15.min(room));
                let kind = if mixed { turn % 7 } else { 0 };
                turn += 1;
                let at = format!("rank {rank}, mixed {mixed}, kind {kind} at {p}");
                // The caller's drafts: the tokens that follow, or others from the third or the first on.
                let mut theirs = seq[p + 1..=p + room.min(6)].to_vec();
                match kind {
                    4 => theirs.iter_mut().skip(2).for_each(|t| *t ^= 1),
                    5 => theirs.iter_mut().for_each(|t| *t ^= 1),
                    _ => (),
                }
                let out = match kind {
                    1 => mtp_round(&mut eng, g, 0),
                    2 => round(&mut eng, g, &theirs),
                    3..=5 if room > 0 => gated_round(&mut eng, g, &theirs, k.min(4)),
                    6 => {
                        assert_eq!(eng.forward(&[g], p).expect("forward"), [seq[p + 1]]);
                        p += 1;
                        continue;
                    }
                    _ => mtp_round(&mut eng, g, k),
                }
                .expect(&at);
                assert_eq!(out.draft[0], g, "{at}");
                match kind {
                    0 => assert_eq!(out.k, k, "{at}"),
                    1 => assert_eq!(out.k, 0, "{at}"),
                    3..=5 if out.gate_rejected => {
                        assert_eq!(out.k, k.min(4), "{at}");
                        assert_ne!(out.draft[1], theirs[0], "{at}");
                        rejected += 1;
                    }
                    2..=5 if room > 0 => {
                        assert_eq!(out.draft[1..], theirs, "{at}");
                        passed += usize::from(kind > 2);
                    }
                    _ => (),
                }
                assert!(out.first_ms > 0.0 && out.verify_ms > out.first_ms, "{at}");
                let chained = (kind == 0 || out.gate_rejected) && out.k > 1;
                assert_eq!(out.chain_ms > 0.1, chained, "{at}: {}", out.chain_ms);
                let n = right_columns(&out);
                assert_eq!(out.target[..n], seq[p + 1..=p + n], "{at}");
                eng.commit(n).expect("commit");
                p += n;
                if kind == 0 {
                    drafted += out.k;
                    accepted += n - 1;
                }
            }
            assert!(
                logits_from(&mut eng, &seq, end) == want,
                "rank {rank}, mixed {mixed}: other logits after {N} tokens"
            );
        }
    }
    println!("{accepted} of {drafted} drafts right; gates: {passed} passed, {rejected} rejected");
    assert!(accepted > 100 && passed > 10 && rejected > 10);
}

/// The next token after `seq`, of which `start` tokens are committed, and the `k` drafts for what follows it. Leaves a
/// round that is not committed.
#[cfg(feature = "cuda")]
fn drafts_from(e: &mut NativeEngine, seq: &[i32], start: usize, k: usize) -> Vec<i32> {
    let g = e.prefill(seq, start, &[], false).expect("prefill").first;
    let out = mtp_round(e, g, k).expect("round");
    assert_eq!(out.k, k);
    out.draft
}

/// How many drafts the tests compare. Each depends on all before it.
#[cfg(feature = "cuda")]
const DRAFTS: usize = 15;

/// Every pass fills the draft layer's caches: whether a prompt is read in one pass or many, and whether tokens come by
/// steps, by rounds of which not all columns count, or after a chain of drafts that wrote to the same positions, the
/// drafts that follow are the same. Attention selects blocks in the longest prompt, by the filled keys.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_every_pass_fills_the_draft_layer() {
    const AT_LAST: usize = 60; // tokens that come by steps and rounds
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    let lengths = [12, 13, 96, 1100, 2400];
    let mut want: Vec<Vec<i32>> = Vec::new();
    let shapes: [&[(&str, i32)]; 3] = [
        &[],
        &[("pf_cols", 1024), ("pf_block", 64)],
        &[("pf_cols", 16)],
    ];
    for shape in shapes {
        let pl = planned_placement(&desc, MAX_SEQ, shape, None);
        let mut eng = create_with_placement(&desc, MAX_SEQ, shape, &pl);
        for (i, n) in lengths.into_iter().enumerate() {
            let got = drafts_from(&mut eng, &text[..n], 0, DRAFTS);
            match want.get(i) {
                None => want.push(got),
                Some(want) => assert_eq!(got, *want, "{shape:?}: a prompt of {n} tokens"),
            }
        }
        for (n, want) in lengths.into_iter().zip(&want).skip(2) {
            // Drafts are made after the prompt and before some of the tokens, whose entries replace theirs.
            let start = n - AT_LAST;
            eng.prefill(&text[..start], 0, &[], false).expect("prefill");
            let mut p = start;
            for k in [0, 1, 2, 5, 11, 15].into_iter().cycle() {
                // Half of the drafts are not the tokens that follow. What counts is up to the caller.
                let count = k / 2 + 1;
                if p + count >= n {
                    break;
                }
                let mut drafts = text[p + 1..=p + k].to_vec();
                drafts[k / 2..].iter_mut().for_each(|t| *t ^= 1);
                round(&mut eng, text[p], &drafts).expect("round");
                eng.commit(count).expect("commit");
                p += count;
                if p + 2 < n {
                    eng.forward(&text[p..=p], p).expect("forward");
                    mtp_round(&mut eng, text[p + 1], 3).expect("round");
                    eng.commit(1).expect("commit");
                    p += 2;
                }
            }
            assert!(p > start + 20);
            let got = drafts_from(&mut eng, &text[..n], p, DRAFTS);
            assert_eq!(got, *want, "{shape:?}: {n} tokens, the last by rounds");
        }
    }
}

/// Drafts change no bit of the trunk's, whether they count or not. The context is full after the last step.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_steps_after_drafts_equal_steps_without() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let n = task.prompt_tokens.len();
    let steps = 7;
    let seq = [&task.prompt_tokens[..], &task.greedy_tokens[..steps]].concat();
    let pl = planned_placement(&desc, seq.len(), &[], None);
    let mut eng = create_with_placement(&desc, seq.len(), &[], &pl);
    let mut want = None;
    for (drafts, compute) in [(0, 1), (3, 1), (3, 0)] {
        eng.set_tunables(&tunables(&desc, &[("expert_compute", compute)]))
            .unwrap();
        let before = eng.expert_stats().unwrap().layer_hits[TRUNK];
        eng.prefill(&seq[..n], 0, &[], false).expect("prefill");
        let mut made = 0;
        for p in n..seq.len() - 1 {
            let k = drafts.min(seq.len() - p - 1);
            let out = mtp_round(&mut eng, seq[p], k).expect("round");
            assert_eq!((out.k, out.target[0]), (k, seq[p + 1]));
            eng.commit(1).expect("commit");
            made += k;
        }
        let after = eng.expert_stats().unwrap().layer_hits[TRUNK];
        let uses: u64 = after.iter().sum::<u64>() - before.iter().sum::<u64>();
        assert_eq!(uses, made as u64 * 8);
        let got = logits_from(&mut eng, &seq, seq.len() - 1);
        match &want {
            None => want = Some(got),
            Some(want) => assert!(
                got == *want,
                "{drafts} drafts, expert_compute {compute}: other logits"
            ),
        }
    }
}

/// Where the draft layer's experts are computed changes no draft, nor does how many tokens they are taken from, except
/// for a draft that is not among them. Their uses of experts are counted like those of any layer.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_drafts_do_not_depend_on_the_experts_place() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let prompt = &task.prompt_tokens;
    let mut want = None;
    let mut greedy_want: Option<Vec<i32>> = None;
    let mut found = [0; 3];
    for (ram, slots) in [
        (None, None),
        (Some(4 << 30), Some(256)),
        (Some(0), Some(64)),
    ] {
        let mut pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], ram);
        if let Some(slots) = slots {
            pl.vram_expert_bytes = slots * LARGEST_EXPERT;
        }
        let mut eng = create_with_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], &pl);
        for (compute, promote_max) in [(1, 64), (1, 0), (0, 64)] {
            let what =
                format!("{ram:?}, {slots:?}, expert_compute {compute}, promote_max {promote_max}");
            let set = [
                ("kv_mode", 0),
                ("expert_compute", compute),
                ("promote_max", promote_max),
            ];
            eng.set_tunables(&tunables(&desc, &set)).expect(&what);
            let before = eng.expert_stats().unwrap().layer_hits[TRUNK];
            let mut got = vec![drafts_from(&mut eng, prompt, 0, DRAFTS)];
            for (i, &t) in task.greedy_tokens[..4].iter().enumerate() {
                assert_eq!(got[i][0], t, "{what}");
                eng.commit(1).expect("commit");
                let out = mtp_round(&mut eng, task.greedy_tokens[i + 1], DRAFTS);
                got.push(out.expect("round").draft);
            }
            let after = eng.expert_stats().unwrap().layer_hits[TRUNK];
            let by_tier: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
            let uses = (5 * DRAFTS * 8) as u64;
            assert_eq!(by_tier.iter().sum::<u64>(), uses, "{what}");
            found.iter_mut().zip(&by_tier).for_each(|(f, n)| *f += n);
            match &want {
                None => want = Some(got),
                Some(want) => assert_eq!(got, *want, "{what}"),
            }
        }
        // By default they are taken from the first 65,536.
        let want = &want.as_ref().unwrap()[0];
        for vocab in [1024, 100_000, 1 << 20] {
            eng.set_tunables(&tunables(&desc, &[("kv_mode", 0), ("draft_vocab", vocab)]))
                .unwrap();
            let got = drafts_from(&mut eng, prompt, 0, DRAFTS);
            assert!(got[1..].iter().all(|&t| t < vocab), "draft_vocab {vocab}");
            if let Some(i) = (1..=DRAFTS).find(|&i| got[i] != want[i]) {
                let left_out = if vocab < 65536 { want[i] } else { got[i] };
                assert!(
                    left_out >= vocab.min(65536),
                    "draft_vocab {vocab}: {got:?}, {want:?}"
                );
            }
        }
        eng.set_tunables(&tunables(&desc, &[("kv_mode", 0)]))
            .unwrap();
        assert_eq!(prefill_sha(&mut eng, prompt), pinned_sha("implement"));
        let g = greedy(&mut eng, prompt, 16);
        match &greedy_want {
            None => greedy_want = Some(g),
            Some(want) => assert_eq!(&g, want, "greedy decode depends on expert place"),
        }
    }
    assert!(found.iter().all(|&n| n > 0), "by tier: {found:?}");
}

/// The first draft is the token that the trunk chooses next in at least half of the cases, for each prompt. llama.cpp's
/// is in 50 to 66 %.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_drafts_agree_with_the_next_tokens() {
    const N: usize = 64;
    let _g = gpu();
    let desc = qwen4exp();
    let pl = planned_placement(&desc, MAX_SEQ, &[], None);
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let mut shares = Vec::new();
    for task in load_reference() {
        let mut seq = task.prompt_tokens.clone();
        seq.push(eng.prefill(&seq, 0, &[], false).expect("prefill").first);
        let mut drafts = Vec::new();
        for _ in 0..N + 3 {
            let out = mtp_round(&mut eng, *seq.last().unwrap(), 3).expect("round");
            eng.commit(1).expect("commit");
            seq.push(out.target[0]);
            drafts.push([1, 2, 3].map(|d| out.draft[d]));
        }
        // drafts[i] follow the token at position n + i.
        let n = task.prompt_tokens.len();
        let right = [0, 1, 2].map(|d| {
            (0..N)
                .filter(|&i| drafts[i][d] == seq[n + i + 1 + d])
                .count()
        });
        let all = [0, 1, 2].map(|d| {
            (0..N)
                .filter(|&i| drafts[i][..=d] == seq[n + i + 1..=n + i + 1 + d])
                .count()
        });
        println!(
            "{}: drafts 1, 2, 3 right {right:?} of {N}, with all before them {all:?}",
            task.name
        );
        shares.push((task.name, right[0]));
    }
    for (name, right) in shares {
        assert!(
            2 * right >= N,
            "{name}: the first draft is right in {right} of {N}"
        );
    }
}

/// After a restore, no entry that the draft layer's caches had beyond the prefix counts: not those of the prompt it
/// belonged to, of rounds, or of drafts. The residual that the first new entry needs comes from the snapshot.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_drafts_after_a_restore_equal_fresh_ones() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    let pl = planned_placement(&desc, 8192, &[], None);
    let mut eng = create_with_placement(&desc, 8192, &[], &pl);
    // Snapshots inside narrow and wide passes, on and off the ends of the indexer's blocks.
    for (n, at) in [
        (12, [1, 7, 8]),
        (90, [16, 42, 89]),
        (2400, [1203, 2102, 2399]),
    ] {
        let fresh = at.map(|q| {
            [1, 40].map(|t| drafts_from(&mut eng, &branch(&text, q, TAIL_FROM, t), 0, DRAFTS))
        });
        let snaps: Vec<Snap> = at
            .iter()
            .enumerate()
            .map(|(slot, &pos)| Snap { pos, slot })
            .collect();
        eng.prefill(&text[..n], 0, &snaps, false).expect("prefill");
        for (slot, &q) in at.iter().enumerate().rev() {
            for (t, want) in [1, 40].into_iter().zip(&fresh[slot]) {
                write_beyond(&mut eng, slot, q, &text[OTHER_FROM..], t == 1);
                eng.restore(slot).expect("restore");
                let got = drafts_from(&mut eng, &branch(&text, q, TAIL_FROM, t), q, DRAFTS);
                assert_eq!(got, *want, "{t} tokens after a snapshot at {q} of {n}");
            }
        }
        // And from a snapshot taken between calls, after a round of which only the first column counts.
        let q = n + 1;
        eng.prefill(&text[..n], 0, &[], false).expect("prefill");
        round(&mut eng, text[n], &text[OTHER_FROM..OTHER_FROM + 5]).expect("round");
        eng.commit(1).expect("commit");
        eng.snapshot(3).expect("snapshot");
        for commit in [true, false] {
            write_beyond(&mut eng, 3, q, &text[OTHER_FROM..], commit);
        }
        eng.restore(3).expect("restore");
        let got = drafts_from(&mut eng, &branch(&text, q, TAIL_FROM, 1), q, DRAFTS);
        let want = drafts_from(&mut eng, &branch(&text, q, TAIL_FROM, 1), 0, DRAFTS);
        assert_eq!(got, want, "after a round at {n}");
    }
}

/// A round goes on without drafts whose experts cannot be read, and the next ones are as if none had failed. If it was
/// the draft of a gate, the caller's stand.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_a_round_goes_on_without_drafts_that_fail() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let (prompt, next) = (&task.prompt_tokens, &task.greedy_tokens);
    let mut pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(0));
    pl.vram_expert_bytes = 64 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let set = tunables(&desc, &[("kv_mode", 0)]);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    let experts = draft_experts(&pl.files);
    for compute in [1, 0] {
        let set = tunables(&desc, &[("kv_mode", 0), ("expert_compute", compute)]);
        let mut want = None;
        for fails in [None, Some(RoundKind::Mtp), Some(RoundKind::LookupGated)] {
            eng.set_tunables(&set).expect("cold caches");
            assert_eq!(
                eng.prefill(prompt, 0, &[], false).expect("prefill").first,
                next[0]
            );
            if fails.is_some() {
                io.fail_in(&experts);
            }
            let out = match fails {
                Some(RoundKind::LookupGated) => gated_round(&mut eng, next[0], &next[1..3], 3),
                _ => mtp_round(&mut eng, next[0], 3),
            };
            io.fail_in(&[]);
            let what = format!("expert_compute {compute}, {fails:?}");
            let out = out.expect(&what);
            let drafts = match fails {
                None => 3,
                Some(RoundKind::LookupGated) => 2,
                Some(_) => 0,
            };
            assert_eq!((out.k, out.gate_rejected), (drafts, false), "{what}");
            assert_eq!(io.outstanding(), 0);
            assert_eq!(out.target[0], next[1], "{what}");
            eng.commit(1).expect("commit");
            let got = mtp_round(&mut eng, next[1], DRAFTS).expect("round");
            assert_eq!(got.k, DRAFTS);
            match &want {
                None => want = Some(got.draft),
                Some(want) => assert_eq!(got.draft, *want, "after {what}"),
            }
        }
    }
}

/// A draft that needs experts which come later than the GPU waits runs again, and is then the same.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_drafts_survive_slow_reads() {
    let _g = gpu();
    for line in &slow_steps_log("slow_drafts_child") {
        assert!(line.contains("; the draft at "), "{line}");
        for before in ["gave up at layer ", "the host was at layer "] {
            assert_eq!(number_after(line, before), TRUNK as i64, "{line}");
        }
    }
}

/// The child of `qwen4exp_drafts_survive_slow_reads`; does nothing by itself.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "run by qwen4exp_drafts_survive_slow_reads"]
fn slow_drafts_child() {
    if std::env::var_os(SLOW_STEPS).is_none() {
        return;
    }
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let n = task.prompt_tokens.len();
    let seq = [&task.prompt_tokens[..], &task.greedy_tokens[..9]].concat();
    let mut pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let set = tunables(&desc, &[]);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    let experts = draft_experts(&pl.files);
    let mut read = |slow: bool| {
        eng.set_tunables(&set).expect("cold caches");
        let before = eng.expert_stats().unwrap().layer_hits[TRUNK];
        let (mut got, mut n_slow) = (Vec::new(), 0);
        for end in n..seq.len() {
            if slow {
                io.delay_in(&experts, Duration::from_millis(1500));
            }
            let t0 = Instant::now();
            if end == n {
                got.push(drafts_from(&mut eng, &seq[..n], 0, 3));
            } else {
                eng.commit(1).expect("commit");
                got.push(mtp_round(&mut eng, seq[end], 3).expect("round").draft);
            }
            n_slow += usize::from(t0.elapsed() > Duration::from_secs(1));
        }
        let after = eng.expert_stats().unwrap().layer_hits[TRUNK];
        let uses = after.iter().sum::<u64>() - before.iter().sum::<u64>();
        assert_eq!(uses, 9 * 3 * 8, "every draft is counted once");
        (got, n_slow)
    };
    let (want, _) = read(false);
    let (got, n_slow) = read(true);
    assert!(got == want, "other drafts after slow reads");
    assert!(n_slow >= 3, "only {n_slow} slow drafts");
    assert_eq!(io.outstanding(), 0);
    println!("child done, slow steps: {n_slow}");
}

/// A file without the draft layer loads, needs less VRAM, gives the same logits and refuses drafts. There is none, so
/// the header of the first shard is copied and changed, and the copy filled up with nothing: the engine reads the
/// weights through the host, which has the real one.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_loads_a_file_without_the_draft_layer() {
    use std::io::{Seek, SeekFrom};
    let _g = gpu();
    let desc = qwen4exp();
    let files = shard_paths();
    let model = hyperburn_gguf::GgufModel::open(&files[0]).expect("open GGUF model");
    let mut header = vec![0; model.header.data_offset as usize];
    let mut real = std::fs::File::open(&files[0]).expect("open shard 1");
    std::io::Read::read_exact(&mut real, &mut header).expect("read the header");
    for (key, from, to) in [
        ("block_count", 41u32, 40u32),
        ("nextn_predict_layers", 1, 0),
    ] {
        let key = format!("qwen4exp.{key}");
        let at = header
            .windows(key.len())
            .position(|w| w == key.as_bytes())
            .expect("the key")
            + key.len()
            + 4; // the value's type
        assert_eq!(header[at..at + 4], from.to_le_bytes(), "{key}");
        header[at..at + 4].copy_from_slice(&to.to_le_bytes());
    }
    let dir = tempfile::tempdir().unwrap();
    let copy = dir.path().join("trunk-00001-of-00002.gguf");
    let mut f = std::fs::File::create(&copy).expect("create the copy");
    #[cfg(windows)]
    {
        let done = Command::new("fsutil")
            .args(["sparse", "setflag"])
            .arg(&copy)
            .output();
        assert!(done.expect("fsutil").status.success(), "a sparse file");
    }
    f.write_all(&header).expect("write the header");
    f.seek(SeekFrom::Start(model.shard_sizes[0] - 1)).unwrap();
    f.write_all(&[0]).expect("the size of the original");
    drop(f);

    let create = |set: &[(&str, i32)], first: &PathBuf| {
        let model = hyperburn_gguf::GgufModel::open(&files[0]).expect("open GGUF model");
        let layout = hyperburn_plan::ModelLayout::from_gguf(&model)
            .unwrap()
            .unwrap();
        assert_eq!(layout.n_moe_layers as usize, EXPERT_LAYERS);
        let mut pl = Placement::new(vec![first.clone(), files[1].clone()]);
        pl.vram_expert_bytes = 1024 * LARGEST_EXPERT;
        let io = Arc::new(ShardIo::open(&files).expect("open shards"));
        let vram = desc
            .vram_bytes_with(first, MAX_SEQ, &tunables(&desc, set), Some(&pl))
            .expect("vram_bytes_with");
        let eng = desc.create_with(first, MAX_SEQ, &tunables(&desc, set), Some(&pl), Some(io));
        (vram, eng.expect("create"))
    };
    let (with, mut eng) = create(&[("kv_mode", 0)], &files[0]);
    assert_eq!(eng.expert_stats().unwrap().layer_hits.len(), EXPERT_LAYERS);
    drop(eng);
    let (without, mut eng) = create(&[("kv_mode", 0)], &copy);
    println!("VRAM besides the experts: {with} B with the draft layer, {without} B without");
    assert!(without + (30 << 20) < with);
    assert_eq!(eng.info().n_layers, TRUNK);
    assert_eq!(eng.expert_stats().unwrap().layer_hits.len(), TRUNK);
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let (prompt, n) = (&task.prompt_tokens, task.prompt_tokens.len());
    let next = &task.greedy_tokens;
    assert_eq!(prefill_sha(&mut eng, prompt), pinned_sha("implement"));
    assert_eq!(greedy(&mut eng, prompt, 8), next[..8]);
    eng.prefill(prompt, 0, &[], false).expect("prefill");
    eng.snapshot(0).expect("snapshot");
    // Rounds take the caller's drafts and no others.
    assert!(!eng.info().has_mtp);
    for r in [
        mtp_round(&mut eng, next[0], 0),
        mtp_round(&mut eng, next[0], 1),
        gated_round(&mut eng, next[0], &next[1..2], 1),
    ] {
        assert_eq!(r.unwrap_err().status, Status::Unsupported);
    }
    let out = round(&mut eng, next[0], &next[1..4]).expect("round");
    assert_eq!((out.k, &out.target[..]), (3, &next[1..5]));
    assert_eq!((out.first_ms, out.chain_ms), (0.0, 0.0));
    eng.commit(4).expect("commit");
    assert_eq!(eng.forward(&next[4..5], n + 4).expect("forward"), [next[5]]);
    eng.restore(0).expect("restore");
    assert_eq!(eng.forward(&next[..1], n).expect("forward"), next[1..2]);
}

/// The first q tokens of `text`, then `n` of its tokens from `from` on.
#[cfg(feature = "cuda")]
fn branch(text: &[i32], q: usize, from: usize, n: usize) -> Vec<i32> {
    [&text[..q], &text[from..from + n]].concat()
}

/// Goes back to `slot`, which holds text[..q], and on from there with other tokens, by a step and rounds of which
/// some columns count and most do not. The last round is only committed if `commit`, which leaves columns due to the
/// recurrent state; without, it is as when a client disconnects.
#[cfg(feature = "cuda")]
fn write_beyond(e: &mut NativeEngine, slot: usize, q: usize, other: &[i32], commit: bool) {
    e.restore(slot).expect("restore");
    e.forward(&other[..1], q).expect("forward");
    round(e, other[1], &other[2..13]).expect("round");
    e.commit(3).expect("commit");
    round(e, other[4], &other[20..22]).expect("round");
    e.commit(1).expect("commit");
    round(e, other[5], &other[30..38]).expect("round");
    if commit {
        e.commit(2).expect("commit");
    }
}

/// Lengths of what is read after a restore: a token, a few, too many for a narrow pass, and enough for two blocks.
#[cfg(feature = "cuda")]
const TAILS: [usize; 4] = [1, 7, 40, 300];

/// Where the tokens come from that the snapshot tests put after a restored prefix, and those they write there
/// first.
#[cfg(feature = "cuda")]
const TAIL_FROM: usize = 700;
#[cfg(feature = "cuda")]
const OTHER_FROM: usize = 1500;

/// Tokens read after a narrow continuation: enough for attention to leave blocks out, and so to depend on the keys that
/// the continuation pooled.
#[cfg(feature = "cuda")]
const READ_ON: usize = 300;

/// The logits after text[..q] and `t` tokens from TAIL_FROM on, of which the first `start` are committed; if a narrow
/// pass reads the `t` tokens and attention selects blocks there, also those after READ_ON more.
#[cfg(feature = "cuda")]
fn tail_logits(
    e: &mut NativeEngine,
    text: &[i32],
    q: usize,
    t: usize,
    start: usize,
) -> Vec<Vec<u32>> {
    let mut got = vec![logits_from(e, &branch(text, q, TAIL_FROM, t), start)];
    if t <= 16 && q > 2050 {
        let from = if start == 0 { 0 } else { q + t };
        got.push(logits_from(
            e,
            &branch(text, q, TAIL_FROM, t + READ_ON),
            from,
        ));
    }
    got
}

/// Which of `tail_logits` are not those wanted: 0 right after the `t` tokens, 1 after READ_ON more.
#[cfg(feature = "cuda")]
fn first_wrong(got: &[Vec<u32>], want: &[Vec<u32>]) -> Option<usize> {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).position(|(g, w)| g != w)
}

/// A snapshot that a prompt takes at any position (of an indexer block, a block of columns or a pass) changes no bit
/// of the prompt's logits. Once restored, its prefix goes on as if it had just been read, whatever was written after it
/// in between: that is, the indexer's keys of the open block below it still stand.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_snapshots_inside_a_prompt_equal_fresh_prefills() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    // Blocks of columns end at multiples of 64 or, in the default shape, 16; attention selects blocks from 2,051 on.
    type Prompts<'a> = &'a [(usize, &'a [usize])];
    let shapes: [(&[(&str, i32)], Prompts); 3] = [
        (
            &[],
            &[
                (90, &[1, 40, 41, 42, 43, 89]),
                (2400, &[1203, 2100, 2101, 2102, 2103, 2399]),
            ],
        ),
        (
            &[("pf_cols", 1024), ("pf_block", 64)],
            &[(2120, &[1, 63, 64, 65, 1023, 1024, 1025, 2049])],
        ),
        // Narrow passes alone.
        (
            &[("pf_cols", 16)],
            &[(12, &[1, 4, 11]), (60, &[15, 16, 17, 31, 32, 34, 35, 59])],
        ),
    ];
    for (shape, prompts) in shapes {
        let mut set = shape.to_vec();
        set.push(("snapshot_slots", 8));
        let pl = planned_placement(&desc, 8192, &set, None);
        let mut eng = create_with_placement(&desc, 8192, &set, &pl);
        assert_eq!(eng.info().n_snapshot_slots, 8);
        for (n, at) in prompts {
            let prompt = &text[..*n];
            let plain = logits_from(&mut eng, prompt, 0);
            // All of them now: reading a prefix again would write what a restore has to find.
            let tails = |k: usize| [TAILS[0], TAILS[1 + k % 3]];
            let mut fresh = Vec::new();
            for (k, &q) in at.iter().enumerate() {
                fresh.push(tails(k).map(|t| tail_logits(&mut eng, &text, q, t, 0)));
            }
            let snaps: Vec<Snap> = at
                .iter()
                .enumerate()
                .map(|(slot, &pos)| Snap { pos, slot })
                .collect();
            let pf = eng.prefill(prompt, 0, &snaps, true).expect("prefill");
            let bits: Vec<u32> = pf.logits.unwrap().iter().map(|v| v.to_bits()).collect();
            assert!(bits == plain, "{shape:?}: {n} tokens with snapshots {at:?}");
            // From the last on: going on from a prefix ends those that are longer.
            for (k, &q) in at.iter().enumerate().rev() {
                for (i, (t, want)) in tails(k).into_iter().zip(&fresh[k]).enumerate() {
                    write_beyond(&mut eng, k, q, &text[OTHER_FROM..], (k + i) % 2 == 0);
                    eng.restore(k).expect("restore");
                    let got = tail_logits(&mut eng, &text, q, t, q);
                    assert_eq!(
                        first_wrong(&got, want),
                        None,
                        "{shape:?}: {t} tokens after a snapshot at {q} of {n}"
                    );
                }
            }
        }
    }
}

/// The same for snapshots taken between calls: after a prompt, a step, and rounds with columns that do not count.
/// The sequence goes on from a snapshot as without it.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_snapshots_between_calls_equal_fresh_prefills() {
    let _g = gpu();
    let desc = qwen4exp();
    let set = [("snapshot_slots", 8)];
    let pl = planned_placement(&desc, 8192, &set, None);
    let mut eng = create_with_placement(&desc, 8192, &set, &pl);
    let text = all_prompts();
    for start in [57, 2101] {
        // The columns that count of a call after `start`; the first one is a step, the others are rounds of 6.
        let steps = [1, 1, 2, 3, 6, 4];
        let ends: Vec<usize> = steps
            .iter()
            .scan(start, |p, n| {
                *p += n;
                Some(*p)
            })
            .collect();
        let end = ends[steps.len() - 1];
        let at: Vec<usize> = std::iter::once(start).chain(ends).collect();
        let tails = |k: usize| [TAILS[0], TAILS[1 + k % 3]];
        let mut fresh = Vec::new();
        for (k, &q) in at.iter().enumerate() {
            fresh.push(tails(k).map(|t| tail_logits(&mut eng, &text, q, t, 0)));
        }
        let plain = logits_from(&mut eng, &text[..end + 1], 0);

        eng.prefill(&text[..start], 0, &[], false).expect("prefill");
        eng.snapshot(0).expect("snapshot");
        for (k, n) in steps.into_iter().enumerate() {
            let p = at[k];
            if k == 0 {
                eng.forward(&text[p..p + 1], p).expect("forward");
            } else {
                let mut drafts = text[p + 1..p + 6].to_vec();
                if n < 6 {
                    drafts[n - 1] += 1;
                }
                round(&mut eng, text[p], &drafts).expect("round");
                assert_eq!(
                    eng.snapshot(7).unwrap_err().status,
                    Status::Invalid,
                    "a pending round"
                );
                eng.commit(n).expect("commit");
            }
            eng.snapshot(k + 1).expect("snapshot");
        }
        assert!(
            logits_from(&mut eng, &text[..end + 1], end) == plain,
            "after snapshots from {start} on"
        );
        for (k, &q) in at.iter().enumerate().rev() {
            for (i, (t, want)) in tails(k).into_iter().zip(&fresh[k]).enumerate() {
                write_beyond(&mut eng, k, q, &text[OTHER_FROM..], (k + i) % 2 == 0);
                eng.restore(k).expect("restore");
                let got = tail_logits(&mut eng, &text, q, t, q);
                assert_eq!(
                    first_wrong(&got, want),
                    None,
                    "{t} tokens after a snapshot at {q}"
                );
            }
        }
    }
}

/// `restore` gives back a prefix only as long as the KV cache holds it (engine.h). What snapshot, restore and
/// prefill refuse leaves the sequence and the slots as they were.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_restore_needs_the_prefix_in_the_kv_cache() {
    let _g = gpu();
    let desc = qwen4exp();
    let set = [("snapshot_slots", 3)];
    let pl = planned_placement(&desc, MAX_SEQ, &set, Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
    assert_eq!(eng.info().n_snapshot_slots, 3);
    let text = all_prompts();
    let invalid = |r: Result<(), EngineError>| assert_eq!(r.unwrap_err().status, Status::Invalid);
    let snap = |pos, slot| Snap { pos, slot };
    let prompt = &text[..100];
    let set_up = |eng: &mut NativeEngine| {
        let snaps = [snap(30, 0), snap(60, 1)];
        eng.prefill(prompt, 0, &snaps, false).expect("prefill");
        eng.snapshot(2).expect("snapshot");
    };
    let other = branch(&text, 45, TAIL_FROM, 40);

    set_up(&mut eng);
    // Nothing of this touches the sequence or a slot.
    for snaps in [
        &[snap(100, 0)][..],
        &[snap(120, 0)],
        &[snap(110, 3)],
        &[snap(110, 0), snap(110, 1)],
        &[snap(111, 0), snap(110, 1)],
    ] {
        invalid(eng.prefill(&text[..120], 100, snaps, false).map(drop));
    }
    invalid(eng.snapshot(3));
    invalid(eng.restore(3));
    invalid(eng.drop_slot(3));
    eng.forward(&text[100..101], 100).expect("forward");
    // Going back and forth between prefixes of what the KV cache holds.
    for slot in [0, 2, 1, 2, 0] {
        eng.restore(slot).expect("restore");
    }
    // After a restore only its own end goes on, and not with a round.
    invalid(round(&mut eng, text[30], &[]).map(drop));
    invalid(eng.commit(1));
    invalid(eng.forward(&text[60..61], 60).map(drop));
    eng.forward(&text[30..31], 30).expect("forward");
    round(&mut eng, text[31], &[]).expect("round");
    // That pass began before the end of the longer prefixes, and stopped short of it.
    invalid(eng.restore(1));
    invalid(eng.restore(2));
    eng.restore(0).expect("restore");

    // A pass that begins at 0, with the same tokens as far as a prefix goes. It goes on after a refused restore.
    let longer = [&other[..], &text[..1]].concat();
    let want = eng.prefill(&longer, 0, &[], false).expect("prefill").first;
    set_up(&mut eng);
    eng.prefill(&other, 0, &[], false).expect("prefill");
    invalid(eng.restore(1));
    invalid(eng.restore(2));
    assert_eq!(
        eng.forward(&text[..1], other.len()).expect("forward"),
        [want]
    );
    eng.restore(0).expect("restore");
    // Another text altogether, and then the first one again.
    eng.prefill(&text[TAIL_FROM..TAIL_FROM + 80], 0, &[], false)
        .expect("prefill");
    invalid(eng.restore(0));
    eng.prefill(&text[..61], 0, &[], false).expect("prefill");
    invalid(eng.restore(2));
    eng.restore(1).expect("restore");

    // Drafts that were rejected never count as held, nor does a round that waits for its commit once it was taken back.
    set_up(&mut eng);
    eng.restore(0).expect("restore");
    eng.forward(&text[30..31], 30).expect("forward");
    round(&mut eng, text[31], &text[32..40]).expect("round");
    eng.commit(2).expect("commit");
    invalid(eng.restore(1));

    eng.restore(0).expect("restore");
    eng.drop_slot(0).expect("drop");
    invalid(eng.restore(0));
    // The sequence itself is still there.
    assert!(
        logits_from(&mut eng, &text[..50], 30) == logits_from(&mut eng, &text[..50], 0),
        "after the slot was dropped"
    );

    // A prompt that fails to start a pass drops nothing; new settings drop all, as for a new engine.
    set_up(&mut eng);
    eng.set_tunables(&tunables(&desc, &set))
        .expect("set_tunables");
    for slot in 0..3 {
        invalid(eng.restore(slot));
    }
    let e = eng.set_tunables(&tunables(&desc, &[("snapshot_slots", 4)]));
    assert_eq!(e.unwrap_err().status, Status::Unsupported);
}

/// A prompt whose read fails, or that is given up, leaves the prefixes before it: they go on as before.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_a_failed_prompt_leaves_the_prefix_it_went_on_from() {
    let _g = gpu();
    let desc = qwen4exp();
    let set = [("snapshot_slots", 2)];
    // Every pass reads experts from the files.
    let mut pl = planned_placement(&desc, MAX_SEQ, &set, Some(0));
    pl.vram_expert_bytes = 256 * LARGEST_EXPERT;
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(
            &pl.files[0],
            MAX_SEQ,
            &tunables(&desc, &set),
            Some(&pl),
            Some(io.clone()),
        )
        .expect("qwen4exp engine creates");
    let text = all_prompts();
    let q = 42;
    for t in [12, 60] {
        let go_on = branch(&text, q, TAIL_FROM, t);
        let want = logits_from(&mut eng, &go_on, 0);
        // Slot 1 holds a prefix that the KV cache keeps, until the prompt that fails asks for the slot.
        let snaps = [(q - 10, 1), (q, 0)].map(|(pos, slot)| Snap { pos, slot });
        eng.prefill(&text[..90], 0, &snaps, false).expect("prefill");
        eng.restore(1).expect("restore");
        eng.restore(0).expect("restore");
        io.arm(20);
        let snaps = [Snap {
            pos: q + 3,
            slot: 1,
        }];
        let e = eng.prefill(&go_on, q, &snaps, false).unwrap_err();
        io.disarm();
        assert_eq!(e.status, Status::Io, "{e}");
        assert_eq!(eng.snapshot(1).unwrap_err().status, Status::Invalid);
        assert_eq!(eng.restore(1).unwrap_err().status, Status::Invalid);
        eng.restore(0).expect("restore");
        assert!(
            logits_from(&mut eng, &go_on, q) == want,
            "{t} tokens after a failure"
        );
    }
}

/// With too little RAM an engine makes fewer slots than it was asked for, and says how many. Without any, it has no
/// snapshots.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_makes_as_many_slots_as_fit() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    const MARGIN_MIB: i32 = 1000;
    // What the planner counts for a slot must hold one.
    let slot_mib = (hyperburn_plan::SNAPSHOT_SLOT_BYTES >> 20) as i32;
    // MiB beside the margin (0 = as many as there are), slots asked for, slots.
    for (fits, asked, slots) in [
        (3 * slot_mib, 8, 3),
        (slot_mib / 2, 8, 0),
        (0, 0, 0),
        (0, 16, 16),
    ] {
        let mut set = vec![("snapshot_slots", asked), ("ram_margin_mib", MARGIN_MIB)];
        if fits > 0 {
            set.push(("ram_available_mib", MARGIN_MIB + fits));
        }
        let pl = planned_placement(&desc, MAX_SEQ, &set, Some(2 << 30));
        let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
        let what = format!("{asked} slots in {fits} MiB");
        assert_eq!(eng.info().n_snapshot_slots, slots, "{what}");
        eng.prefill(&text[..40], 0, &[], false).expect("prefill");
        if slots == 0 {
            for r in [eng.snapshot(0), eng.restore(0), eng.drop_slot(0)] {
                assert_eq!(r.unwrap_err().status, Status::Unsupported, "{what}");
            }
            let snaps = [Snap { pos: 20, slot: 0 }];
            let e = eng.prefill(&text[..40], 0, &snaps, false).unwrap_err();
            assert_eq!(e.status, Status::Invalid, "{what}");
            continue;
        }
        let want = logits_from(&mut eng, &text[..50], 40);
        eng.prefill(&text[..40], 0, &[], false).expect("prefill");
        eng.snapshot(slots - 1).expect("snapshot");
        assert_eq!(
            eng.snapshot(slots).unwrap_err().status,
            Status::Invalid,
            "{what}"
        );
        eng.forward(&text[..1], 40).expect("forward");
        eng.restore(slots - 1).expect("restore");
        assert!(logits_from(&mut eng, &text[..50], 40) == want, "{what}");
    }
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_expert_compute_does_not_change_bits() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let pinned = pinned_sha("implement");
    let pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    let mut want: Option<Trace> = None;
    for (mode, promote, threads) in [(0, 64, 0), (1, 0, 1), (1, 64, 0), (1, 256, 3), (2, 64, 6)] {
        let what = format!("expert_compute {mode}, promote_max {promote}, cpu_threads {threads}");
        let set = [
            ("kv_mode", 0),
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
const TAKE_VRAM: &str = "HYPERBURN_TEST_TAKE_VRAM_MIB";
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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

/// A live engine computes the same bits with every setting `hyperburn tune` may choose, and takes each
/// one between two calls.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_set_tunables_forgets_what_ran_before() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = |name: &str| rf.tasks.iter().find(|t| t.name == name).unwrap();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    // Without background copies and predictions, nothing in narrow passes depends on timing. Wide ones split the
    // experts by measured times: fresh engines differ by 0.2% of all uses, and reading the prompt again by 35%. So
    // the wide case only tells that the caches were reset; `.._forgets_what_prompts_taught` is about the rest.
    let narrow = ("pf_cols", 16);
    for (what, setting, exact) in [
        ("narrow, copied", [narrow, ("expert_compute", 0)], true),
        ("narrow", [narrow, ("expert_compute", 1)], true),
        ("wide", [("pf_split", 1), ("expert_compute", 1)], false),
    ] {
        let set = [&[("promote_max", 0), ("lookahead", 0)], &setting[..]].concat();
        let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
        let traffic = |eng: &mut NativeEngine, name: &str| {
            let a = eng.expert_stats().unwrap();
            decode_trace(eng, task(name));
            let b = eng.expert_stats().unwrap();
            let hits: Vec<u64> = (0..3).map(|t| b.hits[t] - a.hits[t]).collect();
            (hits, b.direct_reads - a.direct_reads)
        };
        let same = |a: &(Vec<u64>, u64), b: &(Vec<u64>, u64)| {
            let uses: u64 = a.0.iter().sum();
            let near =
                a.0.iter()
                    .zip(&b.0)
                    .all(|(a, b)| a.abs_diff(*b) <= uses / 100)
                    && a.1.abs_diff(b.1) <= uses / 100;
            if exact { a == b } else { near }
        };
        let first = traffic(&mut eng, "implement");
        let again = traffic(&mut eng, "implement");
        assert!(
            !same(&first, &again),
            "{what}: the caches have learned the prompt"
        );
        traffic(&mut eng, "refactor");
        let read = eng.expert_stats().unwrap().bytes_in;
        eng.set_tunables(&tunables(&desc, &set)).unwrap();
        assert_eq!(eng.expert_stats().unwrap().bytes_in, read);
        let e = eng.forward(&[1], 1).expect_err("no sequence is left");
        assert_eq!(e.status, Status::Invalid, "{e}");
        let reset = traffic(&mut eng, "implement");
        eprintln!("{what}: {first:?} first, {again:?} again, {reset:?} after set_tunables");
        assert!(
            same(&first, &reset),
            "{what}: {first:?} first, {reset:?} after"
        );
    }
}

/// If the experts of the RAM or the VRAM tier cannot be read again, `set_tunables` fails with no read left
/// under way and none counted, and the engine still computes the same.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
    assert_eq!(
        (wide.n_experts, wide.expert_uses.len()),
        (256, EXPERT_LAYERS * 256)
    );
    assert!(wide.expert_uses.iter().all(|u| *u <= 1), "one pass");
    for layer in wide.expert_uses.chunks(256).take(TRUNK) {
        assert!(layer.iter().sum::<u64>() > 8, "many columns, many experts");
    }
    for (i, tok) in task.greedy_tokens[..5].iter().enumerate() {
        eng.forward(&[*tok], task.prompt_tokens.len() + i).unwrap();
    }
    let after = eng.expert_stats().unwrap().expert_uses;
    for (l, (a, b)) in after
        .chunks(256)
        .zip(wide.expert_uses.chunks(256))
        .take(TRUNK)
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_experts_read_while_decoding_stay_in_ram() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let n = task.prompt_tokens.len();
    let mut pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    pl.vram_expert_bytes = 16 * LARGEST_EXPERT;
    for pl in [with_pinned(&pl, u64::MAX), with_pinned(&pl, 0)] {
        let set = [("kv_mode", 0), ("promote_max", 0)];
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_partly_refused_experts_stay_in_ram() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let task = rf.tasks.iter().find(|t| t.name == "implement").unwrap();
    let mut pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    pl.vram_expert_bytes = 16 * LARGEST_EXPERT;
    let set = tunables(
        &desc,
        &[("kv_mode", 0), ("promote_max", 0), ("lookahead", 0)],
    );
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(&pl.files[0], MAX_SEQ, &set, Some(&pl), Some(io.clone()))
        .expect("create");
    let mut step = |refuse: bool| {
        eng.prefill(&task.prompt_tokens, 0, &[], false)
            .expect("prefill");
        io.refuse_parts(refuse);
        let before = eng.expert_stats().expect("expert_stats").direct_reads;
        let next = eng
            .forward(&task.greedy_tokens[..1], task.prompt_tokens.len())
            .expect("forward");
        assert_eq!(next[0], task.greedy_tokens[1]);
        eng.expert_stats().expect("expert_stats").direct_reads - before
    };
    let first = step(true);
    assert_eq!(
        io.experts() as u64,
        2 * first,
        "two parts asked for of each"
    );
    io.refuse_parts(false);
    let second = step(false);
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
    let after_prompt = eng.expert_stats().expect("expert_stats");
    let next = eng.forward(&[pf.first], prompt.len()).expect("forward 1");
    let _ = eng
        .forward(&[next[0]], prompt.len() + 1)
        .expect("forward 2");

    let cols = (prompt.len() + 2) as u64;
    let want_total = 8 * cols * 40;
    let stats = eng.expert_stats().expect("expert_stats");
    let got_total: u64 = stats.hits.iter().sum();
    assert_eq!(got_total, want_total, "stats={stats:?}");
    assert_eq!(stats.layer_hits.len(), EXPERT_LAYERS);
    assert_eq!(stats.layer_hits[TRUNK], [0; 3], "no drafts were made");
    for (l, lh) in stats.layer_hits.iter().take(TRUNK).enumerate() {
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
    // The prompt copied some of its misses and computed others on the CPU, the two decode steps computed theirs.
    let on_cpu = after_prompt.cpu_uses;
    assert!(on_cpu > 0 && on_cpu < 8 * 40 * prompt.len() as u64);
    assert!(after_prompt.bytes_in[1] > 0, "{after_prompt:?}");
    let decoding = stats.cpu_uses - on_cpu;
    assert!(
        decoding > 0 && stats.cpu_ms > after_prompt.cpu_ms,
        "{stats:?}"
    );
    assert!(decoding <= 2 * 8 * 40, "{stats:?}");
    let promote_max = desc
        .tunables()
        .iter()
        .find(|t| t.name == "promote_max")
        .expect("promote_max tunable")
        .default as u64;
    assert!(stats.promoted <= 2 * promote_max, "{stats:?}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_tiny_ram_budget_fails_cleanly() {
    let _g = gpu();
    let desc = qwen4exp();
    let files = shard_paths();
    let io = Arc::new(ShardIo::open(&files).expect("open shards"));

    // 1. Placement marks experts for RAM but ram_expert_bytes is tiny (1 MiB): must return OOM naming sizes.
    let mut pl = Placement::new(files.clone());
    pl.n_moe_layers = EXPERT_LAYERS;
    pl.n_experts = 256;
    pl.expert_tier = vec![TIER_RAM; EXPERT_LAYERS * 256];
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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

/// SHA-256 of the prefill logits of the first n tokens of all reference prompts, one after the other, as
/// the engine gave them when a prompt was read in passes that copied every missing expert.
#[cfg(feature = "cuda")]
const PROMPT_SHAS: [(usize, &str); 4] = [
    (
        17,
        "dacf4b094038d8f63dd2f57bba0b3f5b5783b0d41761cce745d2fcb443d63100",
    ),
    (
        96,
        "a45bc536beaaa3e16403b6b242a855f48bde52394b50b89224f9d08c421664a0",
    ),
    (
        1000,
        "27d845e2ae0d6385680451c690f47de2f5a4db579395b386ef8c8dcd4a44ba6a",
    ),
    (
        5000,
        "f04d069e71331db414bdda5d336135e5c90c50e9e66687023e560eac67c86f58",
    ),
];

#[cfg(feature = "cuda")]
fn all_prompts() -> Vec<i32> {
    load_reference()
        .into_iter()
        .flat_map(|t| t.prompt_tokens)
        .collect()
}

/// How a prompt is cut into passes and blocks, and where its experts are computed, changes no bit.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_prompt_passes_do_not_depend_on_their_shape() {
    let _g = gpu();
    let desc = qwen4exp();
    let tokens = all_prompts();
    for (pf_cols, pf_block) in [(64, 64), (1024, 64), (1024, 1024), (4096, 64), (4096, 1024)] {
        let shape = [("kv_mode", 0), ("pf_cols", pf_cols), ("pf_block", pf_block)];
        let pl = planned_placement(&desc, 8192, &shape, None);
        let mut eng = create_with_placement(&desc, 8192, &shape, &pl);
        for pf_split in [1, 0, 2] {
            let mut set = shape.to_vec();
            set.push(("pf_split", pf_split));
            eng.set_tunables(&tunables(&desc, &set)).expect("pf_split");
            for (n, want) in PROMPT_SHAS {
                // 79 passes of 64 columns that copy, or compute on the CPU, every expert take minutes.
                if pf_cols == 64 && pf_split != 1 && n > 96 {
                    continue;
                }
                let before = eng.expert_stats().expect("stats").cpu_uses;
                assert_eq!(
                    prefill_sha(&mut eng, &tokens[..n]),
                    want,
                    "{n} tokens at pf_cols {pf_cols}, pf_block {pf_block}, pf_split {pf_split}"
                );
                let on_cpu = eng.expert_stats().expect("stats").cpu_uses - before;
                match pf_split {
                    // The last pass of 1000 and 5000 tokens in passes of 64 or 1024 may be a narrow one.
                    0 if n <= 96 => assert_eq!(on_cpu, 0, "{n} tokens"),
                    2 => assert!(on_cpu > 0, "{n} tokens"),
                    _ => {}
                }
            }
        }
    }
}

/// One pass over a long prompt leaves the logits and the state that short passes do. In it the CPU computes experts
/// while routers have yet to run, up to its share of the output buffer, and more of them after the last router: its
/// layers have more uses on the CPU than that share holds, on average. In the short ones a layer never comes near it.
///
/// How many uses the CPU gets depends on the machine. The size of the VRAM cache is therefore fixed, but the speed of
/// the link and of the CPU is not: where the link is much faster, the count may be lower although nothing is wrong.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_a_pass_of_6144_tokens_equals_short_ones() {
    const N: usize = 6144;
    const EARLY_SHARE: u64 = 2048; // kCpuEarly of the engine
    let _g = gpu();
    let desc = qwen4exp();
    let tokens: Vec<i32> = all_prompts().into_iter().cycle().take(N).collect();
    let mut pl = planned_placement(&desc, 8192, &[], None);
    pl.vram_expert_bytes = pl.vram_expert_bytes.min(3 << 30);
    let read = |pf_cols: i32, more_than: u64| {
        let set = [("pf_cols", pf_cols)];
        let mut eng = create_with_placement(&desc, 8192, &set, &pl);
        let sha = prefill_sha(&mut eng, &tokens);
        // Once more, now that the engine has measured how fast the link, the CPU and the GPU are.
        let before = eng.expert_stats().expect("stats").cpu_uses;
        assert_eq!(prefill_sha(&mut eng, &tokens), sha, "pf_cols {pf_cols}");
        let on_cpu = eng.expert_stats().expect("stats").cpu_uses - before;
        eng.snapshot(0).expect("snapshot");
        let state = (part_of(&mut eng, 0, N), slot_of(&mut eng, 0));
        println!("pf_cols {pf_cols}: {on_cpu} uses on the CPU");
        assert!(
            on_cpu > more_than,
            "pf_cols {pf_cols}: {on_cpu} uses on the CPU, not more than {more_than}. With a fast link that may be right"
        );
        (sha, state)
    };
    let (sha, state) = read(256, 0);
    let (long_sha, long_state) = read(8192, 40 * EARLY_SHARE);
    assert_eq!(long_sha, sha, "the logits");
    assert!(long_state == state, "the state");
}

/// A VRAM cache with room for a fraction of a layer: blocks take slots from each other, and the CPU computes
/// more than one buffer of outputs holds.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_prompt_passes_make_do_with_few_slots() {
    let _g = gpu();
    let desc = qwen4exp();
    let tokens = all_prompts();
    // No slots besides these.
    let set = [("kv_mode", 0), ("lend_kv", 0)];
    let mut pl = planned_placement(&desc, 8192, &set, None);
    pl.vram_expert_bytes = 48 * LARGEST_EXPERT;
    let mut eng = create_with_placement(&desc, 8192, &set, &pl);
    for pf_split in [1, 0] {
        let split = [&set[..], &[("pf_split", pf_split)]].concat();
        eng.set_tunables(&tunables(&desc, &split))
            .expect("pf_split");
        for (n, want) in PROMPT_SHAS {
            assert_eq!(
                prefill_sha(&mut eng, &tokens[..n]),
                want,
                "{n} tokens at pf_split {pf_split}"
            );
        }
    }
}

/// With almost 40 % of the experts on the SSD, a prompt reads them through the queue, into the RAM tier: for the first
/// layer of each size too, which finds no place of its size among the layers before it. Read directly, they would
/// come one by one while the GPU waits.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_prompts_read_no_expert_directly() {
    let _g = gpu();
    let desc = qwen4exp();
    let tokens = all_prompts();
    let set = [("kv_mode", 0)];
    let pl = planned_placement(&desc, 8192, &set, Some(12 << 30));
    let on_ssd = pl.expert_tier.iter().filter(|&&t| t == TIER_FILE).count();
    assert!(
        on_ssd > 2500,
        "{on_ssd} experts on the SSD: this test needs a GPU that cannot hold them all"
    );
    let io = FailingIo::open(&pl.files);
    let mut eng = desc
        .create_with(
            &pl.files[0],
            8192,
            &tunables(&desc, &set),
            Some(&pl),
            Some(io.clone()),
        )
        .expect("create");
    // Each prompt leaves other experts in RAM than it found, and so does decoding, whose experts keep their places.
    for (n, want) in [PROMPT_SHAS[3], PROMPT_SHAS[2], PROMPT_SHAS[3]] {
        let before = eng.expert_stats().expect("stats").hits[2];
        let direct = io.direct_reads(|| {
            assert_eq!(prefill_sha(&mut eng, &tokens[..n]), want, "{n} tokens");
        });
        let from_files = eng.expert_stats().expect("stats").hits[2] - before;
        println!("{n} tokens: {from_files} uses from the files, {direct} matrices read directly");
        assert!(from_files > 0, "{n} tokens");
        assert_eq!(direct, 0, "{n} tokens");
        greedy(&mut eng, &tokens[..n], 128);
    }
}

/// `pl` with a VRAM cache of just the first `each` experts of the first `layers` layers.
#[cfg(feature = "cuda")]
fn with_vram_experts(pl: &Placement, layers: usize, each: usize) -> Placement {
    let mut p = pl.clone();
    p.vram_expert_bytes = (layers * each) as u64 * LARGEST_EXPERT;
    for of_layer in p.expert_tier.chunks_mut(256).take(layers) {
        of_layer[..each].fill(TIER_VRAM);
    }
    p
}

/// A copy made before the last block of a layer has chosen its experts may push out one that this block then
/// chooses. It counts like any other: which experts a pass uses depends on the tokens alone.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_prompt_passes_count_experts_pushed_out_early() {
    let _g = gpu();
    let desc = qwen4exp();
    let tokens = all_prompts();
    let pl = with_vram_experts(&planned_placement(&desc, 8192, &[], None), 4, 75);
    let mut eng = create_with_placement(&desc, 8192, &[], &pl);
    let mut read = |pf_split: i32, prompt: &[i32]| {
        eng.set_tunables(&tunables(&desc, &[("pf_split", pf_split)]))
            .expect("pf_split");
        let a = eng.expert_stats().expect("stats");
        let sha = prefill_sha(&mut eng, prompt);
        let b = eng.expert_stats().expect("stats");
        let hits: u64 = b.hits.iter().sum::<u64>() - a.hits.iter().sum::<u64>();
        assert_eq!(hits, (8 * 40 * prompt.len()) as u64);
        let uses: Vec<u64> = b
            .expert_uses
            .iter()
            .zip(&a.expert_uses)
            .map(|(b, a)| b - a)
            .collect();
        (sha, uses)
    };
    for prompt in [&tokens[..600], &tokens[1000..1800], &tokens[2000..3000]] {
        // Nothing is copied early if the CPU computes all that is missing.
        let (sha, want) = read(2, prompt);
        assert!(want.iter().all(|&n| n <= 1), "one pass");
        for pf_split in [0, 1] {
            let (got_sha, got) = read(pf_split, prompt);
            assert_eq!(got_sha, sha);
            let uncounted = want.iter().zip(&got).filter(|(w, g)| w != g).count();
            assert_eq!(
                uncounted,
                0,
                "{} tokens at pf_split {pf_split}",
                prompt.len()
            );
        }
    }
}

/// What wide passes have learned about the experts is forgotten by `set_tunables`. Here nothing depends on timing: a
/// prompt of one block, no CPU, and no RAM tier, whose reads end in any order. What is learned decides which of the
/// experts that the VRAM cache begins with are given up first. The measured speeds are forgotten as well, but no
/// test tells: they only move the split between the CPU and the GPU, as timing does by itself.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_set_tunables_forgets_what_prompts_taught() {
    let _g = gpu();
    let desc = qwen4exp();
    let tokens = all_prompts();
    let set = [("pf_split", 0), ("promote_max", 0), ("lookahead", 0)];
    let pl = with_vram_experts(&planned_placement(&desc, MAX_SEQ, &set, Some(0)), 40, 15);
    let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
    let mut layer_hits = |prompt: &[i32]| {
        let a = eng.expert_stats().expect("stats").layer_hits;
        eng.prefill(prompt, 0, &[], false).expect("prefill");
        let b = eng.expert_stats().expect("stats").layer_hits;
        eng.set_tunables(&tunables(&desc, &set)).expect("reset");
        let of = |b: &[u64; 3], a: &[u64; 3]| [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        b.iter().zip(&a).map(|(b, a)| of(b, a)).collect::<Vec<_>>()
    };
    let first = layer_hits(&tokens[..200]);
    assert!(
        first.iter().any(|h| h[0] > 0),
        "no expert was found in VRAM"
    );
    layer_hits(&tokens[3000..3200]);
    assert_eq!(layer_hits(&tokens[..200]), first);
}

/// Reading a prompt leaves the VRAM cache as useful to decoding as it was: 16 tokens find as many experts in
/// VRAM right after the whole prompt was read once more as they do without that.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_prompt_passes_keep_the_vram_cache() {
    let _g = gpu();
    let desc = qwen4exp();
    let tokens = all_prompts();
    let pl = planned_placement(&desc, 8192, &[], None);
    let mut eng = create_with_placement(&desc, 8192, &[], &pl);
    for n in [96, 1000, 5000] {
        let decoded = greedy(&mut eng, &tokens[..n], 48);
        // From here on 32 tokens of decoding have shaped the cache.
        let (shaping, next) = decoded.split_at(32);
        let seq = [&tokens[..n], shaping].concat();
        let hits = |eng: &mut NativeEngine| {
            let before = eng.expert_stats().expect("stats").hits[0];
            for (i, &t) in next.iter().enumerate() {
                eng.forward(&[t], seq.len() + i).expect("forward");
            }
            eng.expert_stats().expect("stats").hits[0] - before
        };
        greedy(&mut eng, &tokens[..n], 33);
        let without = hits(&mut eng);
        greedy(&mut eng, &tokens[..n], 33);
        eng.prefill(&seq, 0, &[], false).expect("prefill");
        let with = hits(&mut eng);
        assert!(
            with >= without && without > 0,
            "{n} tokens: {with} experts found in VRAM after the prompt was read again, {without} without"
        );
        println!(
            "{n} tokens: {with} experts found in VRAM after the prompt was read again, {without} without"
        );
    }
}

/// Next tokens equal to the reference's along its 64 tokens, per prompt in reference order. A
/// regression floor, not the gate: the counts measured for M3 (59, 63, 60, 62, 63 and 61) less 2.
#[cfg(feature = "cuda")]
const TEACHER_FORCED_FLOOR: [usize; 6] = [57, 61, 58, 60, 61, 59];

/// The M3 gate (docs/specs/2026-12-12-hyperburn-design.md §2): along the frozen reference's tokens on
/// the six coding prompts, Hyperburn's logits are no farther from llama.cpp's reference configuration
/// than llama.cpp's two farthest recorded configurations are from each other.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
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
        let mut eng = create(&desc, MAX_SEQ, &[("kv_mode", 0)]);
        prefill_sha(&mut eng, prompt)
    };
    assert_eq!(baseline, pinned_sha("implement"), "multi-wave fallback");

    // Up to 16 columns the experts run in groups; 16 columns choose more experts than the 16 slots
    // hold, so their groups take several waves too.
    for pf_cols in [7, 16, 64, 130, 1000, 2048] {
        let mut eng = create(&desc, MAX_SEQ, &[("kv_mode", 0), ("pf_cols", pf_cols)]);
        assert_eq!(
            prefill_sha(&mut eng, prompt),
            baseline,
            "pf_cols={pf_cols} changed prefill logits"
        );
    }
    for gemv_cols in 1..=16 {
        let mut eng = create(&desc, MAX_SEQ, &[("kv_mode", 0), ("gemv_cols", gemv_cols)]);
        assert_eq!(
            prefill_sha(&mut eng, prompt),
            baseline,
            "gemv_cols={gemv_cols} changed prefill logits"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_logits_match_reference() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let pl = planned_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[("kv_mode", 0)], &pl);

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

/// The sampling defaults of the model file, with this seed.
#[cfg(feature = "cuda")]
fn file_sampling(seed: u64) -> Sampling {
    let model = hyperburn_gguf::GgufModel::open(&shard_paths()[0]).expect("open GGUF model");
    let defaults = model.header.sampling_defaults();
    Sampling {
        temperature: defaults.temperature.expect("general.sampling.temp"),
        top_p: defaults.top_p.expect("general.sampling.top_p"),
        top_k: defaults.top_k.expect("general.sampling.top_k"),
        seed,
    }
}

/// As `greedy`, but with this sampling, which stays set.
#[cfg(feature = "cuda")]
fn sampled(e: &mut NativeEngine, prompt: &[i32], n: usize, s: Sampling) -> Vec<i32> {
    e.set_sampling(Some(s)).expect("set_sampling");
    greedy(e, prompt, n)
}

/// Decodes `seq` from position `from` to `end` by rounds of one kind with `k` drafts each, and checks that they choose
/// its tokens. right: whether a lookup's drafts are the tokens that follow.
#[cfg(feature = "cuda")]
fn check_rounds(
    e: &mut NativeEngine,
    seq: &[i32],
    (from, end): (usize, usize),
    (kind, right): (RoundKind, bool),
    k: usize,
) {
    let mut p = from;
    while p < end {
        let mut theirs = seq[p + 1..=p + k].to_vec();
        if !right {
            theirs[0] ^= 1;
        }
        let out = match kind {
            RoundKind::Mtp => mtp_round(e, seq[p], k),
            RoundKind::Lookup => round(e, seq[p], &theirs),
            RoundKind::LookupGated => gated_round(e, seq[p], &theirs, k),
        }
        .expect("round");
        let at = format!("{kind:?} with {k} drafts at {p}");
        assert_eq!(out.k, k, "{at}");
        let n = right_columns(&out);
        assert_eq!(out.target[..n], seq[p + 1..=p + n], "{at}");
        e.commit(n).expect("commit");
        p += n;
    }
}

/// With sampling, rounds of all kinds choose the tokens that one forward per token does for the same seed, also after a
/// restore. Settings that leave one token to choose from are greedy.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_sampling_with_drafts_equals_plain_for_a_seed() {
    const N: usize = 48;
    const MOST: usize = 7; // drafts of a round
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let prompt = &rf.tasks[0].prompt_tokens[..64];
    let pl = planned_placement(&desc, 2048, &[], None);
    let mut eng = create_with_placement(&desc, 2048, &[], &pl);

    let greedy_first = eng.prefill(prompt, 0, &[], false).unwrap().first;
    let greedy_round = mtp_round(&mut eng, greedy_first, MOST).unwrap();
    let s = Sampling {
        temperature: 0.9,
        top_p: 0.9,
        top_k: 40,
        seed: 20261227,
    };
    let kinds = [
        (RoundKind::Mtp, true),
        (RoundKind::Lookup, true),
        (RoundKind::Lookup, false),
        (RoundKind::LookupGated, true),
        (RoundKind::LookupGated, false),
    ];
    let (rank, end) = (prompt.len(), prompt.len() + N);
    for s in [
        s,
        file_sampling(1),
        Sampling { top_k: 0, ..s },
        Sampling { top_p: 1.0, ..s },
    ] {
        // A round's last drafts lie behind the last token compared.
        let next = sampled(&mut eng, prompt, N + 2 * MOST, s);
        let seq = [prompt, &next].concat();
        for kind in kinds {
            for k in [1, 3, MOST] {
                eng.prefill(prompt, 0, &[], false).unwrap();
                check_rounds(&mut eng, &seq, (rank, end), kind, k);
            }
        }
        // A gate goes by what the draft layer draws.
        eng.prefill(prompt, 0, &[], false).unwrap();
        let drawn: Vec<i32> = (rank..end)
            .map(|p| {
                let out = mtp_round(&mut eng, seq[p], 1).unwrap();
                eng.commit(1).unwrap();
                out.draft[1]
            })
            .collect();
        eng.prefill(prompt, 0, &[], false).unwrap();
        for (i, &draft) in drawn.iter().enumerate() {
            let other = i % 2 == 1;
            let out = gated_round(&mut eng, seq[rank + i], &[draft ^ i32::from(other)], 1).unwrap();
            eng.commit(1).unwrap();
            assert_eq!(
                (out.gate_rejected, out.draft[1]),
                (other, draft),
                "gate {i}"
            );
        }
        // A reply may end inside a round: only one of its columns counts then. What follows goes on from there, now and
        // after a restore.
        eng.prefill(prompt, 0, &[], false).unwrap();
        mtp_round(&mut eng, seq[rank], 3).unwrap();
        eng.commit(1).unwrap();
        eng.snapshot(0).unwrap();
        check_rounds(&mut eng, &seq, (rank + 1, end), kinds[0], 3);
        eng.restore(0).unwrap();
        let first = eng
            .prefill(&seq[..rank + 2], rank + 1, &[], false)
            .unwrap()
            .first;
        assert_eq!(first, seq[rank + 2], "after a restore");
        check_rounds(&mut eng, &seq, (rank + 2, end), kinds[0], 3);
    }

    // Edge cases: temperature 0, top_p 0, top_k 1 match greedy; huge temp produces valid token.
    for edge in [
        Sampling {
            temperature: 0.0,
            ..s
        },
        Sampling { top_p: 0.0, ..s },
        Sampling { top_k: 1, ..s },
    ] {
        eng.set_sampling(Some(edge)).unwrap();
        assert_eq!(
            eng.prefill(prompt, 0, &[], false).unwrap().first,
            greedy_first,
            "edge={edge:?}"
        );
        let out = mtp_round(&mut eng, greedy_first, MOST).unwrap();
        assert_eq!(
            (&out.draft, &out.target),
            (&greedy_round.draft, &greedy_round.target),
            "edge={edge:?}"
        );
    }
    eng.set_sampling(Some(Sampling {
        temperature: 1e30,
        top_p: 1.0,
        top_k: 0,
        seed: 7,
    }))
    .unwrap();
    let huge_tok = eng.prefill(prompt, 0, &[], false).unwrap().first;
    assert!(huge_tok >= 0 && (huge_tok as usize) < eng.info().vocab);
    eng.set_sampling(None).unwrap();
}

/// A chain of drafts ends where the product of their probabilities falls below `keep_above`, which leaves the drafts
/// before that and every token as they are, greedy and sampled. Rounds without any draft left are plain steps.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_unsure_drafts_are_dropped() {
    const N: usize = 64;
    const K: usize = 5;
    let _g = gpu();
    let desc = qwen4exp();
    let pl = planned_placement(&desc, MAX_SEQ, &[], None);
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let prompt = &load_reference()[0].prompt_tokens;
    let (rank, end) = (prompt.len(), prompt.len() + N);
    for sampling in [None, Some(file_sampling(1))] {
        eng.set_sampling(sampling).expect("set_sampling");
        let next = greedy(&mut eng, prompt, N + K + 1);
        let seq = [&prompt[..], &next].concat();
        let ask = |g: i32, keep_above: f32| RoundIn {
            g,
            kind: RoundKind::Mtp,
            k: 0,
            k_mtp: K,
            lookup: Vec::new(),
            keep_above,
        };
        // The whole chain at every position.
        eng.prefill(prompt, 0, &[], false).expect("prefill");
        let chains: Vec<RoundOut> = (rank..end)
            .map(|p| {
                let out = eng.round(&ask(seq[p], 0.0)).expect("round");
                eng.commit(1).expect("commit");
                assert_eq!((out.k, out.draft_p.len()), (K, K + 1));
                assert!(out.draft_p[1..].iter().all(|p| *p > 0.0 && *p <= 1.0));
                out
            })
            .collect();
        for keep_above in [0.0, 0.3, 0.9, 1.0, 1.5] {
            let kept = |p: usize| {
                let mut all = 1.0;
                chains[p - rank].draft_p[1..]
                    .iter()
                    .take_while(|p| {
                        all *= **p;
                        all >= keep_above
                    })
                    .count()
            };
            eng.prefill(prompt, 0, &[], false).expect("prefill");
            let (mut p, mut widths) = (rank, [0; K + 1]);
            while p < end {
                let out = eng.round(&ask(seq[p], keep_above)).expect("round");
                let at = format!("{sampling:?}, {keep_above} at {p}");
                assert_eq!(out.k, kept(p), "{at}");
                let whole = &chains[p - rank];
                assert_eq!(out.draft, whole.draft[..=out.k], "{at}");
                assert_eq!(out.draft_p, whole.draft_p[..=out.k], "{at}");
                let n = right_columns(&out);
                assert_eq!(out.target[..n], seq[p + 1..=p + n], "{at}");
                eng.commit(n).expect("commit");
                widths[out.k] += 1;
                p += n;
            }
            println!("{sampling:?}, {keep_above}: rounds by drafts {widths:?}");
            let rounds: usize = widths.iter().sum();
            assert!(keep_above > 0.0 || widths[K] == rounds);
            // Of a draft that is certain, 1 is not above its probability.
            assert!(keep_above < 1.0 || widths[0] > 0);
            assert!(keep_above <= 1.0 || widths[0] == rounds);
        }
        // The gate asks however unsure the draft layer is. The lookup's drafts have no probability.
        let theirs = chains[0].draft[1];
        for (token, rejected) in [(theirs, false), (theirs ^ 1, true)] {
            eng.prefill(prompt, 0, &[], false).expect("prefill");
            let out = eng
                .round(&RoundIn {
                    kind: RoundKind::LookupGated,
                    k: 1,
                    lookup: vec![token],
                    ..ask(seq[rank], 1.5)
                })
                .expect("round");
            assert_eq!(
                (out.gate_rejected, out.k),
                (rejected, 1 - usize::from(rejected))
            );
            assert!(out.draft_p.iter().all(|p| *p == 0.0));
            assert_eq!(out.target[0], seq[rank + 1]);
            eng.commit(1).expect("commit");
        }
    }
}

/// With sampling, the draft layer draws with the noise of the token that its draft stands for. So its first draft is
/// the token that the trunk draws more often than its most likely token is, on the same text. With the noise of any
/// other position it would be so less often.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_sampled_drafts_are_right_more_often_than_greedy_ones() {
    const N: usize = 256;
    const K: usize = 3;
    let _g = gpu();
    let desc = qwen4exp();
    let pl = planned_placement(&desc, MAX_SEQ, &[], None);
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let mut shares = Vec::new();
    for (seed, task) in (1..=3).zip(load_reference()) {
        let s = file_sampling(seed);
        let prompt = &task.prompt_tokens;
        let next = sampled(&mut eng, prompt, N + K, s);
        let seq = [&prompt[..], &next].concat();
        // How many first drafts are right, how many first two, and how many first three.
        let [greedy, drawn] = [None, Some(s)].map(|sampling| {
            eng.set_sampling(sampling).expect("set_sampling");
            eng.prefill(prompt, 0, &[], false).expect("prefill");
            let mut right = [0; K];
            for p in prompt.len()..prompt.len() + N {
                let out = mtp_round(&mut eng, seq[p], K).expect("round");
                eng.commit(1).expect("commit");
                if sampling.is_some() {
                    assert_eq!(out.target[0], seq[p + 1], "{}: at {p}", task.name);
                }
                for (d, right) in right.iter_mut().enumerate() {
                    *right += usize::from(out.draft[1..=d + 1] == seq[p + 1..=p + d + 1]);
                }
            }
            right
        });
        println!(
            "{}, seed {seed}: of {N} drafts right greedy {greedy:?}, drawn {drawn:?}",
            task.name
        );
        shares.push((seed, greedy[0], drawn[0]));
    }
    for (seed, greedy, drawn) in shares {
        assert!(
            drawn > greedy,
            "seed {seed}: {drawn} first drafts right, {greedy} greedy ones"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_kv_modes_are_chunk_round_and_restore_invariant() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let prompt = &rf.tasks[0].prompt_tokens[..64];

    // Engine VRAM (with 0 expert cache) must strictly shrink from fp16 (0) -> kv8 (1) -> k8v4 (2).
    let files = shard_paths();
    let mut base = Placement::new(files.clone());
    base.n_moe_layers = EXPERT_LAYERS;
    base.n_experts = 256;
    let vram_of = |mode: i32| {
        let t = tunables(&desc, &[("kv_mode", mode)]);
        desc.vram_bytes_with(&files[0], 32768, &t, Some(&base))
            .expect("vram_bytes")
    };
    let (v0, v1, v2) = (vram_of(0), vram_of(1), vram_of(2));
    println!(
        "kv_mode VRAM at ctx=32768 (MiB): fp16={} kv8={} k8v4={}",
        v0 >> 20,
        v1 >> 20,
        v2 >> 20
    );
    assert!(
        v0 > v1 && v1 > v2,
        "expected fp16 ({v0}) > kv8 ({v1}) > k8v4 ({v2})"
    );

    for (mode, name) in [(0, "fp16"), (1, "kv8"), (2, "k8v4")] {
        // 1. Chunk independence: pf_cols=8192 vs pf_cols=17 must produce bit-identical logits.
        let (wide_sha, wide_first, wide_toks) = {
            let pl = planned_placement(&desc, 2048, &[("kv_mode", mode)], Some(4 << 30));
            let mut eng = create_with_placement(&desc, 2048, &[("kv_mode", mode)], &pl);
            let p = eng.prefill(prompt, 0, &[], true).unwrap();
            let sha = sha_logits(p.logits.as_ref().unwrap());
            // Plain 1-column forward over 16 tokens.
            let mut plain = vec![p.first];
            let mut pos = prompt.len();
            while plain.len() < 16 {
                let last = *plain.last().unwrap();
                plain.push(eng.forward(&[last], pos).unwrap()[0]);
                pos += 1;
            }
            // Changing kv_mode at runtime must be refused as unsupported (create-only).
            let other = tunables(&desc, &[("kv_mode", (mode + 1) % 3)]);
            let err = eng
                .set_tunables(&other)
                .expect_err("kv_mode must be create-only");
            assert_eq!(err.status, Status::Unsupported, "kv_mode={name}: {err}");

            // Speculative rounds (MTP) must equal plain decoding token for token.
            let mut spec = Vec::with_capacity(16);
            let mut g = eng.prefill(prompt, 0, &[], false).unwrap().first;
            spec.push(g);
            while spec.len() < 16 {
                let rem = 16 - spec.len();
                let out = eng
                    .round(&RoundIn {
                        g,
                        kind: RoundKind::Mtp,
                        k: 0,
                        k_mtp: rem.min(3),
                        lookup: Vec::new(),
                        keep_above: 0.0,
                    })
                    .unwrap();
                let mut n = 1;
                while n <= out.k && out.draft[n] == out.target[n - 1] {
                    n += 1;
                }
                eng.commit(n).unwrap();
                let take = n.min(16 - spec.len());
                spec.extend_from_slice(&out.target[..take]);
                g = out.target[n - 1];
            }
            assert_eq!(spec, plain, "kv_mode={name}: speculative != plain");

            // Restored == fresh bitwise across every snap % 4 offset (17, 18, 19, 20), even after
            // continuing 40+ tokens past the snapshot (wrapping the 32-entry raw indexer key ring!).
            let snaps = [
                Snap { pos: 17, slot: 0 },
                Snap { pos: 18, slot: 1 },
                Snap { pos: 19, slot: 2 },
                Snap { pos: 20, slot: 3 },
            ];
            let fresh_p = eng.prefill(prompt, 0, &snaps, true).unwrap();
            assert_eq!(sha_logits(fresh_p.logits.as_ref().unwrap()), sha);
            for sn in snaps {
                eng.restore(sn.slot).unwrap();
                let restored = eng.prefill(prompt, sn.pos, &[], true).unwrap();
                assert_eq!(
                    restored.first, fresh_p.first,
                    "kv_mode={name} restore pos={}",
                    sn.pos
                );
                assert_eq!(
                    sha_logits(restored.logits.as_ref().unwrap()),
                    sha,
                    "kv_mode={name} restore logits pos={}",
                    sn.pos
                );
            }
            (sha, p.first, plain)
        };

        // Chunked prefill (pf_cols = 17) equals wide prefill bitwise.
        {
            let pl = planned_placement(
                &desc,
                2048,
                &[("kv_mode", mode), ("pf_cols", 17)],
                Some(4 << 30),
            );
            let mut eng =
                create_with_placement(&desc, 2048, &[("kv_mode", mode), ("pf_cols", 17)], &pl);
            let p = eng.prefill(prompt, 0, &[], true).unwrap();
            assert_eq!(p.first, wide_first, "kv_mode={name}: pf_cols=17 first");
            assert_eq!(
                sha_logits(p.logits.as_ref().unwrap()),
                wide_sha,
                "kv_mode={name}: pf_cols=17 logits"
            );
            let mut plain = vec![p.first];
            let mut pos = prompt.len();
            while plain.len() < 16 {
                let last = *plain.last().unwrap();
                plain.push(eng.forward(&[last], pos).unwrap()[0]);
                pos += 1;
            }
            assert_eq!(plain, wide_toks, "kv_mode={name}: pf_cols=17 decode");
        }
        println!("kv_mode={name} OK (sha={wide_sha})");
    }

    // 2. Sparse attention (> kSparseFirstRank = 2051): kv8 and k8v4 must be chunk- and round-invariant
    //    across the dense -> sparse transition.
    let long_prompt: Vec<i32> = rf.tasks[0]
        .prompt_tokens
        .iter()
        .copied()
        .cycle()
        .take(2100)
        .collect();
    for (mode, name) in [(1, "kv8"), (2, "k8v4")] {
        let pl = planned_placement(&desc, 2560, &[("kv_mode", mode)], Some(4 << 30));
        let mut eng = create_with_placement(&desc, 2560, &[("kv_mode", mode)], &pl);
        let p = eng.prefill(&long_prompt, 0, &[], true).unwrap();
        let wide_sha = sha_logits(p.logits.as_ref().unwrap());
        let mut plain = vec![p.first];
        let mut pos = long_prompt.len();
        while plain.len() < 8 {
            let last = *plain.last().unwrap();
            plain.push(eng.forward(&[last], pos).unwrap()[0]);
            pos += 1;
        }
        // Speculative MTP rounds past position 2100 must equal plain 1-col decoding token for token.
        let mut spec = Vec::with_capacity(8);
        let mut g = eng.prefill(&long_prompt, 0, &[], false).unwrap().first;
        spec.push(g);
        while spec.len() < 8 {
            let rem = 8 - spec.len();
            let out = eng
                .round(&RoundIn {
                    g,
                    kind: RoundKind::Mtp,
                    k: 0,
                    k_mtp: rem.min(3),
                    lookup: Vec::new(),
                    keep_above: 0.0,
                })
                .unwrap();
            let mut n = 1;
            while n <= out.k && out.draft[n] == out.target[n - 1] {
                n += 1;
            }
            eng.commit(n).unwrap();
            let take = n.min(8 - spec.len());
            spec.extend_from_slice(&out.target[..take]);
            g = out.target[n - 1];
        }
        assert_eq!(spec, plain, "kv_mode={name} sparse: speculative != plain");
        drop(eng);

        // Chunked prefill crossing 2051 (pf_cols = 513) equals wide prefill bitwise.
        let pl_c = planned_placement(
            &desc,
            2560,
            &[("kv_mode", mode), ("pf_cols", 513)],
            Some(4 << 30),
        );
        let mut eng_c =
            create_with_placement(&desc, 2560, &[("kv_mode", mode), ("pf_cols", 513)], &pl_c);
        let pc = eng_c.prefill(&long_prompt, 0, &[], true).unwrap();
        assert_eq!(
            pc.first, p.first,
            "kv_mode={name} sparse: pf_cols=513 first"
        );
        assert_eq!(
            sha_logits(pc.logits.as_ref().unwrap()),
            wide_sha,
            "kv_mode={name} sparse: pf_cols=513 logits"
        );
        println!("kv_mode={name} sparse (2100 tok) OK (sha={wide_sha})");
    }
}

/// Positions of a KV array of 512 bytes each (the keys of `kv8`) that one expert slot covers in the tests below, whose
/// VRAM cache is so small that all slots have the size of the largest expert. An array of `fp16` has two slots there.
#[cfg(feature = "cuda")]
const LENT_POSITIONS: usize = LARGEST_EXPERT as usize / 512;

/// An engine with `slots` slots of its own for experts, and those that `lend_kv` 1 adds in the KV cache.
#[cfg(feature = "cuda")]
fn create_lending(
    desc: &EngineDesc,
    max_seq: usize,
    slots: u64,
    overrides: &[(&str, i32)],
) -> NativeEngine {
    let pl = few_slots(desc, max_seq, slots, overrides);
    create_with_placement(desc, max_seq, overrides, &pl)
}

/// The placement for it.
#[cfg(feature = "cuda")]
fn few_slots(
    desc: &EngineDesc,
    max_seq: usize,
    slots: u64,
    overrides: &[(&str, i32)],
) -> Placement {
    let mut pl = planned_placement(desc, max_seq, overrides, None);
    pl.vram_expert_bytes = slots * LARGEST_EXPERT;
    pl
}

/// Goes on until `end` tokens are committed, by steps, rounds of the draft layer and rounds whose drafts are mostly
/// wrong, in turn. The last token of `seq` is the one chosen last, not yet fed.
#[cfg(feature = "cuda")]
fn decode_by_turns(e: &mut NativeEngine, seq: &mut Vec<i32>, end: usize) {
    let other = all_prompts();
    for turn in 0.. {
        let p = seq.len() - 1;
        if p == end {
            return;
        }
        let k = |most: usize| most.min(end - p - 1);
        let out = match turn % 3 {
            0 => {
                seq.push(e.forward(&seq[p..], p).expect("forward")[0]);
                continue;
            }
            1 => mtp_round(e, seq[p], k(4)),
            _ => round(e, seq[p], &other[turn..turn + k(15)]),
        }
        .expect("round");
        let n = right_columns(&out);
        e.commit(n).expect("commit");
        seq.extend_from_slice(&out.target[..n]);
    }
}

/// Experts in KV memory that no sequence needs yet change no bit, neither of a prompt that takes most of that memory
/// back nor of the tokens after it, which take back more. With few slots of the engine's own, and as the planner has it:
/// slots of two sizes, and the buffers of prompts over some of them.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn kv_memory_lent_to_experts_changes_no_bit() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    const PROMPT: usize = 6000;
    const N: usize = 512;
    // The last slots given back begin here, amid the tokens decoded.
    const CROSSED: usize = 6288;
    const _: () = assert!(PROMPT.next_multiple_of(256) < CROSSED && CROSSED < PROMPT + N);
    for (mode, planned) in [(0, false), (1, false), (2, false), (1, true)] {
        let max_seq = CROSSED
            + if planned {
                SMALLER_SLOT as usize / 512
            } else {
                LENT_POSITIONS
            };
        let run = |lend: i32| {
            let set = [("kv_mode", mode), ("lend_kv", lend)];
            let pl = if planned {
                planned_placement(&desc, max_seq, &set, None)
            } else {
                few_slots(&desc, max_seq, 64, &set)
            };
            let mut eng = create_with_placement(&desc, max_seq, &set, &pl);
            // Nearly all of the KV cache is free here.
            let short = greedy(&mut eng, &text[TAIL_FROM..TAIL_FROM + 200], 48);
            let in_vram = eng.expert_stats().expect("stats").hits[0];
            let pf = eng.prefill(&text[..PROMPT], 0, &[], true).expect("prefill");
            let prompt_sha = sha_logits(&pf.logits.expect("logits"));
            // Copies go to empty slots first. So many leave none empty, however many a prompt's buffers have emptied.
            let copied = eng.expert_stats().expect("stats").bytes_in[1];
            assert!(copied > pl.vram_expert_bytes + (2 << 30), "{copied} bytes");
            let mut seq = [&text[..PROMPT], &[pf.first]].concat();
            decode_by_turns(&mut eng, &mut seq, PROMPT + N);
            let after = logits_from(&mut eng, &seq, PROMPT + N);
            let vram = eng.info().vram_bytes;
            ((short, prompt_sha, seq, after), in_vram, vram)
        };
        let (want, few, vram) = run(0);
        let (got, more, vram_lending) = run(1);
        println!("kv_mode {mode}: {few} uses found in VRAM, {more} with the KV cache's memory");
        // As planned, the slots added are 2 % and the copies depend on timing.
        assert!(
            planned || more > few + few / 20,
            "kv_mode {mode}: no more slots"
        );
        assert_eq!(vram, vram_lending, "kv_mode {mode}: no new memory");
        assert_eq!(got.0, want.0, "kv_mode {mode}: a short text");
        assert_eq!(got.1, want.1, "kv_mode {mode}: the prompt's logits");
        assert_eq!(got.2, want.2, "kv_mode {mode}: the tokens");
        assert!(got.3 == want.3, "kv_mode {mode}: the last logits");
    }
}

/// A snapshot is restored as long as the KV cache holds its prefix, and refused once a shorter text has let experts
/// into that memory. What is read again there then equals a fresh prefill.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn a_restore_after_lending_equals_a_fresh_prefill() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    let max_seq = 6288 + LENT_POSITIONS;
    let long = &text[..6200];
    for mode in 0..3 {
        let mut eng = create_lending(&desc, max_seq, 64, &[("kv_mode", mode)]);
        let snaps = [Snap { pos: 401, slot: 0 }, Snap { pos: 5502, slot: 1 }];
        let pf = eng.prefill(long, 0, &snaps, true).expect("prefill");
        let want: Vec<u32> = pf.logits.unwrap().iter().map(|v| v.to_bits()).collect();
        // The end of a reply, which goes on past slots that held experts until then.
        let mut seq = [long, &[pf.first]].concat();
        decode_by_turns(&mut eng, &mut seq, 6400);
        eng.snapshot(2).expect("snapshot");
        for slot in [0, 1, 2] {
            eng.restore(slot).expect("nothing was given up");
        }
        let next = [&seq[..6400], &text[TAIL_FROM..TAIL_FROM + 40]].concat();
        let after_reply = logits_from(&mut eng, &next, 6400);
        eng.restore(1).expect("restore");
        assert!(logits_from(&mut eng, long, 5502) == want, "mode {mode}");

        // A short text after the first snapshot. The memory behind it fills with experts.
        eng.restore(0).expect("restore");
        let short = branch(&text, 401, TAIL_FROM, 60);
        let mut seq = short.clone();
        seq.push(eng.prefill(&short, 401, &[], false).expect("prefill").first);
        decode_by_turns(&mut eng, &mut seq, 500);
        for slot in [1, 2] {
            let e = eng.restore(slot).expect_err("experts lie there");
            assert_eq!(e.status, Status::Invalid, "mode {mode}: {e}");
        }
        let kept = eng.forward(&seq[500..], 500).expect("the sequence stays");
        assert_eq!(eng.prefill(&seq, 0, &[], false).unwrap().first, kept[0]);
        // That prompt began at 0 with the snapshot's tokens, so it can still be restored.
        eng.restore(0).expect("restore");
        assert!(
            logits_from(&mut eng, long, 401) == want,
            "mode {mode}: from the first snapshot"
        );
        assert!(
            logits_from(&mut eng, &next, 0) == after_reply,
            "mode {mode}: a reply read afresh"
        );
    }
}

/// Decoding reaches a slot in the KV cache while the background copy that fills it is still under way: the copy must
/// not end up over the keys and values written there.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn a_copy_under_way_never_lands_in_the_kv_cache() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    // The first slots begin at position 256, the first that a prompt of 250 tokens leaves free.
    let max_seq = 256 + LENT_POSITIONS;
    for mode in 0..3 {
        // The CPU computes the prompt's experts, so all slots are empty after it. The step then has them all filled,
        // those in the KV cache last: 118 copies take 80 ms, and a step less than half of that.
        let run = |lend: i32| {
            let set = [
                ("kv_mode", mode),
                ("lend_kv", lend),
                ("promote_max", 256),
                ("pf_split", 2),
            ];
            let mut eng = create_lending(&desc, max_seq, 96, &set);
            let mut all = Vec::new();
            for from in [0, 1000, 2000] {
                eng.set_tunables(&tunables(&desc, &set))
                    .expect("empty slots");
                let seq = &text[from..from + 300];
                eng.prefill(&seq[..250], 0, &[], false).expect("prefill");
                let before = eng.expert_stats().expect("stats").promoted;
                eng.forward(&seq[250..251], 250).expect("a step");
                let promoted = eng.expert_stats().expect("stats").promoted - before;
                assert!(promoted > 118, "{promoted} copies");
                // Writes position 256 and no other one that the experts had.
                eng.forward(&seq[251..257], 251).expect("6 columns");
                eng.forward(&seq[257..267], 257).expect("10 columns");
                all.push(logits_from(&mut eng, seq, 267));
            }
            all
        };
        assert!(run(1) == run(0), "kv_mode {mode}");
    }
}

/// A step fails while copies to slots in the KV cache are under way, right before the first position they cover. The
/// slots go back all the same when the sequence goes on from a snapshot.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn a_failed_step_gives_lent_slots_back() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    let seq = &text[..300];
    let max_seq = 256 + LENT_POSITIONS; // as in the test before
    let run = |lend: i32| {
        let set = [("lend_kv", lend), ("promote_max", 256), ("pf_split", 2)];
        // Part of the experts are only in the files, so that a step reads some.
        let mut pl = planned_placement(&desc, max_seq, &set, Some(12 << 30));
        pl.vram_expert_bytes = 96 * LARGEST_EXPERT;
        let io = FailingIo::open(&pl.files);
        let mut eng = desc
            .create_with(
                &pl.files[0],
                max_seq,
                &tunables(&desc, &set),
                Some(&pl),
                Some(io.clone()),
            )
            .expect("create");
        eng.prefill(&seq[..250], 0, &[], false).expect("prefill");
        eng.forward(&seq[250..251], 250).expect("a step");
        let promoted = eng.expert_stats().expect("stats").promoted;
        assert!(promoted > 118, "{promoted} copies");
        eng.snapshot(0).expect("snapshot");
        // Neither the queue nor a direct read gives an expert.
        io.fail_experts(1..usize::MAX);
        io.arm(1);
        let e = eng.forward(&seq[251..256], 251).expect_err("no expert");
        io.disarm();
        io.fail_experts(0..0);
        assert_eq!(e.status, Status::Io, "{e}");
        eng.restore(0).expect("restore");
        eng.forward(&seq[251..257], 251).expect("6 columns");
        eng.forward(&seq[257..267], 257).expect("10 columns");
        logits_from(&mut eng, seq, 267)
    };
    assert!(run(1) == run(0));
}

/// A sequence that fills the context to the last position takes back all that was lent.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn kv_memory_lent_to_experts_is_there_for_the_last_token() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    let max_seq = 260 + LENT_POSITIONS;
    assert_ne!(max_seq % 256, 0);
    for mode in 0..3 {
        let run = |lend: i32| {
            let set = [("kv_mode", mode), ("lend_kv", lend)];
            let mut eng = create_lending(&desc, max_seq, 64, &set);
            greedy(&mut eng, &text[..100], 48);
            let n = max_seq - 100;
            let first = eng
                .prefill(&text[..n], 0, &[], false)
                .expect("prefill")
                .first;
            let mut seq = [&text[..n], &[first]].concat();
            decode_by_turns(&mut eng, &mut seq, max_seq);
            let e = eng.forward(&seq[max_seq..], max_seq).expect_err("full");
            assert_eq!(e.status, Status::Invalid, "{e}");
            // And a short one after it lends it again.
            let again = greedy(&mut eng, &text[..100], 48);
            (seq, again)
        };
        assert_eq!(run(1), run(0), "kv_mode {mode}");
    }
}

/// Task 12: RAM-tiered KV cache must match untiered KV bit for bit at 8K and 30K over 512 tokens
/// (including speculative rounds and snapshot restores across mod-4 boundaries), even with the
/// smallest legal VRAM KV cache (1026 slots/layer = 89 MiB for fp16, 45 MiB for kv8, 36 MiB for k8v4).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_kv_tiered_equals_untiered_bitwise_at_8k_and_30k() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let base_prompt: Vec<i32> = rf.tasks[0].prompt_tokens.clone();

    // 1. Validation: kv_vram_mib below the exact binary MiB minimum (89 MiB for fp16, 45 MiB for
    //    default kv8) fails with Status::Invalid, and kv_vram_mib is create-only (set_tunables
    //    returns Status::Unsupported).
    {
        let pl_fp16 = planned_placement(&desc, 8192, &[("kv_mode", 0)], Some(2 << 30));
        let err = try_create(
            &desc,
            8192,
            &[("kv_mode", 0), ("kv_vram_mib", 88)],
            &pl_fp16,
        )
        .map(drop)
        .expect_err("fp16 kv_vram_mib=88 must fail");
        assert_eq!(err.status, Status::Invalid, "{err}");

        let pl = planned_placement(&desc, 8192, &[], Some(2 << 30));
        let err = try_create(&desc, 8192, &[("kv_vram_mib", 44)], &pl)
            .map(drop)
            .expect_err("default kv8 kv_vram_mib=44 must fail");
        assert_eq!(err.status, Status::Invalid, "{err}");

        let mut eng = create_with_placement(&desc, 8192, &[("kv_vram_mib", 45)], &pl);
        let t_other = tunables(&desc, &[("kv_vram_mib", 128)]);
        let err = eng
            .set_tunables(&t_other)
            .expect_err("kv_vram_mib must be create-only");
        assert_eq!(err.status, Status::Unsupported, "{err}");
    }

    // Helper: run a prompt prefill (with a mod-4 non-aligned snapshot), 512 tokens of continuation
    // (prefill tail + speculative MTP rounds + plain forwards + snapshot restore + verify), and
    // return (final_prefill_sha, generated_tokens, restored_sha).
    let run_seq = |max_seq: usize,
                   prompt: &[i32],
                   cont_toks: &[i32],
                   snap_pos: usize,
                   overrides: &[(&str, i32)]| {
        let pl = planned_placement(&desc, max_seq, overrides, Some(4 << 30));
        let mut eng = create_with_placement(&desc, max_seq, overrides, &pl);
        let snap = [Snap {
            pos: snap_pos,
            slot: 0,
        }];
        let p = eng.prefill(prompt, 0, &snap, true).expect("prefill");
        let pf_sha = sha_logits(p.logits.as_ref().unwrap());
        // Feed 480 continuation tokens in chunks (crossing block boundaries) + 32 speculative decode
        // tokens = 512 tokens past the prompt.
        let p2 = eng
            .prefill(&[prompt, cont_toks].concat(), prompt.len(), &[], true)
            .expect("cont prefill");
        let cont_sha = sha_logits(p2.logits.as_ref().unwrap());
        let mut toks = Vec::with_capacity(32);
        let mut g = p2.first;
        toks.push(g);
        while toks.len() < 32 {
            let rem = 32 - toks.len();
            let out = eng
                .round(&RoundIn {
                    g,
                    kind: RoundKind::Mtp,
                    k: 0,
                    k_mtp: rem.min(3),
                    lookup: Vec::new(),
                    keep_above: 0.0,
                })
                .expect("round");
            let mut n = 1;
            while n <= out.k && out.draft[n] == out.target[n - 1] {
                n += 1;
            }
            eng.commit(n).expect("commit");
            let take = n.min(32 - toks.len());
            toks.extend_from_slice(&out.target[..take]);
            g = out.target[n - 1];
        }
        // Restore to snap_pos (non-mod-4!) and re-prefill the tail to verify partial-block reload.
        eng.restore(0).expect("restore");
        let pr = eng
            .prefill(prompt, snap_pos, &[], true)
            .expect("restore prefill");
        let rest_sha = sha_logits(pr.logits.as_ref().unwrap());
        assert_eq!(
            rest_sha, pf_sha,
            "restore != fresh (overrides={overrides:?})"
        );
        assert_eq!(pr.first, p.first);
        (pf_sha, cont_sha, toks)
    };

    // 2. fp16 at 8K and 30K: untiered (kv_vram_mib=0) vs smallest legal tiered cache (kv_vram_mib=89).
    for (ctx, prompt_len, snap_pos) in [
        (10240usize, 8192usize, 6001usize),
        (32768usize, 30720usize, 28003usize),
    ] {
        let prompt: Vec<i32> = base_prompt
            .iter()
            .copied()
            .cycle()
            .take(prompt_len)
            .collect();
        let cont: Vec<i32> = base_prompt
            .iter()
            .copied()
            .cycle()
            .skip(17)
            .take(480)
            .collect();
        let untiered = run_seq(
            ctx,
            &prompt,
            &cont,
            snap_pos,
            &[("kv_mode", 0), ("kv_vram_mib", 0)],
        );
        let tiered = run_seq(
            ctx,
            &prompt,
            &cont,
            snap_pos,
            &[("kv_mode", 0), ("kv_vram_mib", 89)],
        );
        assert_eq!(
            tiered.0, untiered.0,
            "fp16 tiered prefill logits differ at prompt_len={prompt_len}"
        );
        assert_eq!(
            tiered.1, untiered.1,
            "fp16 tiered 480-tok continuation logits differ at prompt_len={prompt_len}"
        );
        assert_eq!(
            tiered.2, untiered.2,
            "fp16 tiered 32-tok speculative decode differs at prompt_len={prompt_len}"
        );
        println!(
            "fp16 tiered == untiered bitwise at {prompt_len} + 512 tok OK (pf={} cont={})",
            tiered.0, tiered.1
        );
    }

    // 3. kv8 (min 45 MiB) and k8v4 (min 36 MiB) tiered == untiered bitwise at 5K + 128 tok.
    let prompt_5k: Vec<i32> = base_prompt.iter().copied().cycle().take(5120).collect();
    let cont_96: Vec<i32> = base_prompt
        .iter()
        .copied()
        .cycle()
        .skip(31)
        .take(96)
        .collect();
    for (mode, min_mib, name) in [(1, 45, "kv8"), (2, 36, "k8v4")] {
        let untiered = run_seq(
            6144,
            &prompt_5k,
            &cont_96,
            4002,
            &[("kv_mode", mode), ("kv_vram_mib", 0)],
        );
        let tiered = run_seq(
            6144,
            &prompt_5k,
            &cont_96,
            4002,
            &[("kv_mode", mode), ("kv_vram_mib", min_mib)],
        );
        assert_eq!(tiered, untiered, "{name} tiered != untiered");
        println!("{name} tiered (min {min_mib} MiB) == untiered bitwise OK");
    }
}

/// The snapshot at the end of a reply, taken after a round of which only some columns count, holds the recurrent states
/// alone. Its KV entries stay in the tiered cache, the last ones in a block that is not full. Once other tokens have
/// pushed that block out of VRAM, the prefix goes on from the copy in RAM as if it had just been read, and as without
/// tiers.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn an_end_snapshot_survives_the_eviction_of_its_block() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    // Of each layer's blocks of 4 tokens, the first ones always stay in VRAM. The others share the slots left.
    const FIXED: usize = 513;
    const MAX_SEQ: usize = 4608;
    // The prompt, a round that counts whole, and one of which 3 of 8 columns count. The snapshot's last block then has
    // two tokens of the prefix and two rejected ones, and the next token's attention always reads it.
    const PROMPT: usize = 2095;
    const Q: usize = PROMPT + 4 + 3;
    const _: () = assert!(Q % 4 == 2 && Q / 4 > FIXED);
    // Where the other tokens come from, and how far they go. A prompt writes the draft layer's blocks and reads none,
    // so there the oldest go first, and these are enough to take every slot (checked below). The trunk's layers also
    // keep what their attention selects, which depends on the text. With this one all of them have let go of the
    // snapshot's block by then (seen by printing KvTierCache::blk_slot in q_restore), and with many others not.
    const OTHER: usize = 3000;
    const END: usize = 4600;

    // kv_mode, the least kv_vram_mib that the engine takes, the bytes of a block, and how many tokens are read after
    // the restore: a step's worth, or more than a narrow pass takes.
    for (mode, mib, block, t) in [(0, 89, 8192, 40), (1, 45, 4128, 1), (2, 36, 3344, 40)] {
        let slots = (mib << 20) / (11 * block) - FIXED;
        assert!(END / 4 - (Q / 4 + 1) >= slots, "{slots} slots");

        let seq = branch(&text, Q, TAIL_FROM, t);
        // The logits after `seq`, the token chosen, and what a round then drafts and chooses.
        let read = |eng: &mut NativeEngine, start: usize| {
            let pf = eng.prefill(&seq, start, &[], true).expect("prefill");
            let out = mtp_round(eng, pf.first, 3).expect("round");
            let p: Vec<u32> = out.draft_p.iter().map(|p| p.to_bits()).collect();
            let sha = sha_logits(&pf.logits.expect("logits"));
            (sha, pf.first, out.draft, p, out.target)
        };
        let engine = |kv_vram_mib: i32| {
            let set = [("kv_mode", mode), ("kv_vram_mib", kv_vram_mib)];
            let pl = planned_placement(&desc, MAX_SEQ, &set, Some(4 << 30));
            create_with_placement(&desc, MAX_SEQ, &set, &pl)
        };
        let after_a_restore = |eng: &mut NativeEngine| {
            eng.prefill(&text[..PROMPT], 0, &[], false)
                .expect("prefill");
            round(eng, text[PROMPT], &text[PROMPT + 1..PROMPT + 4]).expect("round");
            eng.commit(4).expect("commit");
            let drafts = [&text[Q - 2..Q], &text[OTHER_FROM..OTHER_FROM + 5]].concat();
            round(eng, text[Q - 3], &drafts).expect("round");
            eng.commit(3).expect("commit");
            eng.snapshot(0).expect("snapshot");
            let other = branch(&text, Q, OTHER, END - Q);
            eng.prefill(&other, Q, &[], false).expect("prefill");
            eng.restore(0).expect("restore");
            read(eng, Q)
        };
        let tiered = after_a_restore(&mut engine(mib as i32));
        let mut eng = engine(0);
        let untiered = after_a_restore(&mut eng);
        let fresh = read(&mut eng, 0);
        assert_eq!(
            untiered, fresh,
            "kv_mode {mode}, no tiers: not as freshly read"
        );
        assert_eq!(tiered, untiered, "kv_mode {mode}: not as without tiers");
    }
}

/// The state of `e` for positions `[from, to)`, as bytes.
#[cfg(feature = "cuda")]
fn part_of(e: &mut NativeEngine, from: usize, to: usize) -> Vec<u8> {
    let mut part = vec![0; e.kv_bytes(from, to).expect("kv_bytes")];
    e.kv_save(from, to, &mut part).expect("kv_save");
    part
}

/// A snapshot slot of `e`, as bytes.
#[cfg(feature = "cuda")]
fn slot_of(e: &mut NativeEngine, slot: usize) -> Vec<u8> {
    let mut state = vec![0; e.info().slot_bytes];
    e.slot_save(slot, &mut state).expect("slot_save");
    state
}

/// A conversation as it was saved: a prompt read and 300 tokens decoded after it.
#[cfg(feature = "cuda")]
struct Saved {
    /// Its tokens, and the one chosen last, which was not fed.
    seq: Vec<i32>,
    /// What attention keeps, saved at once at the end, and in parts as the conversation grew.
    whole: Vec<u8>,
    parts: Vec<(usize, usize, Vec<u8>)>,
    /// The state at its end, and a snapshot amid the prompt.
    end: Vec<u8>,
    amid: Vec<u8>,
}

#[cfg(feature = "cuda")]
impl Saved {
    const PROMPT: usize = 6003;
    const END: usize = Self::PROMPT + 300;
    const AMID: usize = 2102;

    fn of(e: &mut NativeEngine, text: &[i32]) -> Self {
        // Parts end inside a block of 4 positions, after the prompt and between two rounds, and so does the whole.
        const LATER: usize = Saved::PROMPT + 147;
        const _: () = assert!(Saved::PROMPT % 4 == 3 && LATER % 4 == 2 && Saved::END % 4 == 3);
        const _: () = assert!(Saved::AMID % 4 == 2);
        let snap = Snap {
            pos: Self::AMID,
            slot: 1,
        };
        let prompt = &text[..Self::PROMPT];
        let first = e.prefill(prompt, 0, &[snap], false).expect("prefill").first;
        let mut seq = [prompt, &[first]].concat();
        let mut parts = vec![(0, Self::PROMPT, part_of(e, 0, Self::PROMPT))];
        for end in [LATER, Self::END] {
            decode_by_turns(e, &mut seq, end);
            let from = parts[parts.len() - 1].1 / 4 * 4;
            parts.push((from, end, part_of(e, from, end)));
        }
        e.snapshot(0).expect("snapshot");
        Self {
            seq,
            whole: part_of(e, 0, Self::END),
            parts,
            end: slot_of(e, 0),
            amid: slot_of(e, 1),
        }
    }

    fn whole(&self) -> Vec<KvPart<'_>> {
        vec![KvPart {
            from: 0,
            to: Self::END,
            data: &self.whole,
        }]
    }

    fn parts(&self) -> Vec<KvPart<'_>> {
        self.parts
            .iter()
            .map(|(from, to, data)| KvPart {
                from: *from,
                to: *to,
                data,
            })
            .collect()
    }

    /// Gives `e` the conversation back.
    fn take_back(&self, e: &mut NativeEngine, parts: &[KvPart]) {
        e.kv_load(&self.seq[..Self::END], parts).expect("kv_load");
        // Not the slot it came from.
        e.slot_load(2, Self::END, &self.end).expect("slot_load");
        e.restore(2).expect("restore");
    }
}

/// What an engine that holds `seq` but for its last token does for 64 more: the logits after that token, a long chain
/// of drafts and how sure the draft layer is of them, the tokens, and the logits at the end. The first pass completes
/// the block of 4 positions that is open.
#[cfg(feature = "cuda")]
fn goes_on(
    e: &mut NativeEngine,
    seq: &[i32],
    start: usize,
) -> (String, Vec<i32>, Vec<u32>, Vec<i32>, String) {
    let pf = e.prefill(seq, start, &[], true).expect("prefill");
    let out = mtp_round(e, pf.first, DRAFTS).expect("round");
    let n = right_columns(&out);
    e.commit(n).expect("commit");
    let mut seq = [seq, &[pf.first], &out.target[..n]].concat();
    let end = seq.len() + 64;
    decode_by_turns(e, &mut seq, end);
    let last = e.prefill(&seq, end, &[], true).expect("prefill");
    (
        sha_logits(&pf.logits.expect("logits")),
        out.draft,
        out.draft_p.iter().map(|p| p.to_bits()).collect(),
        seq,
        sha_logits(&last.logits.expect("logits")),
    )
}

/// A conversation that was saved, pushed out by others and taken back goes on with the bits of one that stayed: its
/// logits, its drafts and its tokens, whether it comes in one part or in those saved while it grew. That goes for every
/// format of the KV cache, with the cache in RAM as without, and from one engine to the next.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn a_conversation_taken_back_equals_one_that_stayed() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    const MAX_SEQ: usize = 6800;
    let other: Vec<i32> = text[OTHER_FROM..]
        .iter()
        .cycle()
        .take(6600)
        .copied()
        .collect();
    // kv_mode, and the least kv_vram_mib that the engine takes.
    for (mode, mib) in [(0, 89), (1, 45), (2, 36)] {
        let mut before: Option<(Saved, _, String)> = None;
        for kv_vram_mib in [0, mib] {
            let at = format!("kv_mode {mode}, kv_vram_mib {kv_vram_mib}");
            let set = [("kv_mode", mode), ("kv_vram_mib", kv_vram_mib)];
            let pl = planned_placement(&desc, MAX_SEQ, &set, Some(8 << 30));
            let mut eng = create_with_placement(&desc, MAX_SEQ, &set, &pl);
            let format = eng.info().state_format.clone();
            let s = Saved::of(&mut eng, &text);
            let want = goes_on(&mut eng, &s.seq, Saved::END);

            eng.prefill(&other, 0, &[], false).expect("another one");
            s.take_back(&mut eng, &s.whole());
            assert!(
                part_of(&mut eng, 0, Saved::END) == s.whole,
                "{at}: as loaded"
            );
            assert_eq!(goes_on(&mut eng, &s.seq, Saved::END), want, "{at}: whole");

            // After a short one, experts lie where the KV entries go.
            greedy(&mut eng, &text[TAIL_FROM..TAIL_FROM + 200], 48);
            s.take_back(&mut eng, &s.parts());
            assert!(
                part_of(&mut eng, 0, Saved::END) == s.whole,
                "{at}: in parts"
            );
            assert_eq!(
                goes_on(&mut eng, &s.seq, Saved::END),
                want,
                "{at}: in parts"
            );

            // The state amid the prompt goes with the same KV entries.
            let next = branch(&text, Saved::AMID, TAIL_FROM, READ_ON);
            let fresh = logits_from(&mut eng, &next, 0);
            eng.prefill(&other, 0, &[], false).expect("another one");
            eng.kv_load(&s.seq[..Saved::END], &s.whole())
                .expect("kv_load");
            eng.slot_load(3, Saved::AMID, &s.amid).expect("slot_load");
            eng.restore(3).expect("restore");
            // All of the conversation is still held, and can be saved, until something is written there.
            assert!(
                part_of(&mut eng, 0, Saved::END) == s.whole,
                "{at}: from amid"
            );
            assert!(
                logits_from(&mut eng, &next, Saved::AMID) == fresh,
                "{at}: amid"
            );

            // What the engine before has saved, which had no KV in RAM.
            if let Some((s, want, its_format)) = &before {
                assert_eq!(&format, its_format);
                s.take_back(&mut eng, &s.parts());
                assert_eq!(
                    &goes_on(&mut eng, &s.seq, Saved::END),
                    want,
                    "{at}: not its own"
                );
            }
            println!("{at}: {} MiB as {format}", s.whole.len() >> 20);
            before = Some((s, want, format));
        }
    }
}

/// After `kv_load` the engine holds the tokens and no slot, and goes on from nothing but a slot that is loaded, or from
/// the beginning.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn kv_load_drops_all_slots() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let invalid = |r: Result<(), EngineError>| assert_eq!(r.unwrap_err().status, Status::Invalid);
    const N: usize = 101;
    let snaps = [Snap { pos: 30, slot: 0 }, Snap { pos: 60, slot: 1 }];
    eng.prefill(&text[..N], 0, &snaps, false).expect("prefill");
    eng.snapshot(2).expect("snapshot");
    let (kv, state) = (part_of(&mut eng, 0, N), slot_of(&mut eng, 2));
    let want = logits_from(&mut eng, &text[..N + 1], N);
    eng.restore(2).expect("restore");
    eng.forward(&text[N..N + 1], N).expect("forward");
    round(&mut eng, text[N + 1], &text[N + 2..N + 5]).expect("round"); // kv_load ends it
    let whole = KvPart {
        from: 0,
        to: N,
        data: &kv,
    };
    eng.kv_load(&text[..N], &[whole]).expect("kv_load");
    for slot in 0..3 {
        invalid(eng.restore(slot));
        invalid(eng.slot_save(slot, &mut vec![0; state.len()]));
    }
    invalid(eng.forward(&text[N..N + 1], N).map(drop));
    invalid(round(&mut eng, text[N], &[]).map(drop));
    invalid(eng.commit(1));
    invalid(eng.snapshot(0));
    invalid(eng.prefill(&text[..N + 1], N, &[], false).map(drop));
    assert!(part_of(&mut eng, 0, N) == kv, "what it holds can be saved");
    eng.slot_load(0, N, &state).expect("slot_load");
    eng.restore(0).expect("restore");
    invalid(round(&mut eng, text[N], &[]).map(drop)); // as after any restore
    assert!(logits_from(&mut eng, &text[..N + 1], N) == want);
    eng.kv_load(&text[..N], &[whole]).expect("kv_load");
    assert!(logits_from(&mut eng, &text[..N + 1], 0) == want, "from 0");
}

/// A conversation comes back into memory that holds experts, or that background copies are still bringing them to. No
/// copy ends up over its keys and values, and nobody computes with what is left of the experts there.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn kv_load_takes_lent_memory_back() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    // As in a_copy_under_way_never_lands_in_the_kv_cache: a step after a short prompt fills all slots.
    let max_seq = 256 + LENT_POSITIONS;
    let set = [("promote_max", 256), ("pf_split", 2)];
    let mut eng = create_lending(&desc, max_seq, 96, &set);
    let n = max_seq - 51;
    eng.prefill(&text[..n], 0, &[], false).expect("prefill");
    eng.snapshot(0).expect("snapshot");
    let (kv, state) = (part_of(&mut eng, 0, n), slot_of(&mut eng, 0));
    let want = logits_from(&mut eng, &text[..n + 30], n);

    eng.set_tunables(&tunables(&desc, &set))
        .expect("empty slots");
    let short = &text[TAIL_FROM..TAIL_FROM + 251];
    let step = |eng: &mut NativeEngine| {
        eng.prefill(&short[..250], 0, &[], false).expect("prefill");
        let before = eng.expert_stats().expect("stats").promoted;
        let logits = logits_from(eng, short, 250);
        (logits, eng.expert_stats().expect("stats").promoted - before)
    };
    let (want_short, promoted) = step(&mut eng);
    assert!(promoted > 118, "{promoted} copies");
    let whole = [KvPart {
        from: 0,
        to: n,
        data: &kv,
    }];
    eng.kv_load(&text[..n], &whole).expect("kv_load");
    // The same step again leaves the memory behind it to its experts.
    assert!(step(&mut eng).0 == want_short, "a short text");
    eng.kv_load(&text[..n], &whole).expect("kv_load");
    eng.slot_load(0, n, &state).expect("slot_load");
    eng.restore(0).expect("restore");
    assert!(logits_from(&mut eng, &text[..n + 30], n) == want);
    eng.restore(0).expect("restore");
    assert!(part_of(&mut eng, 0, n) == kv);
}

/// State that does not fit is refused, and the engine goes on as if nobody had asked.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn state_that_does_not_fit_is_refused() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    let pl = planned_placement(&desc, MAX_SEQ, &[], Some(4 << 30));
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[], &pl);
    let invalid = |r: Result<(), EngineError>| assert_eq!(r.unwrap_err().status, Status::Invalid);
    const N: usize = 101;
    let tokens = &text[..N];
    let snap = [Snap { pos: 30, slot: 1 }];
    eng.prefill(tokens, 0, &snap, false).expect("prefill");
    eng.snapshot(0).expect("snapshot");
    let (a, b) = (part_of(&mut eng, 0, 50), part_of(&mut eng, 48, N));
    let state = slot_of(&mut eng, 0);

    for (from, to) in [(1, 9), (2, N), (8, 8), (12, 8), (0, MAX_SEQ + 1)] {
        invalid(eng.kv_bytes(from, to).map(drop));
        invalid(eng.kv_save(from, to, &mut [0; 64]));
    }
    let more = eng.kv_bytes(0, N + 1).expect("kv_bytes");
    invalid(eng.kv_save(0, N + 1, &mut vec![0; more])); // it holds N
    invalid(eng.kv_save(0, N, &mut vec![0; more]));
    invalid(eng.slot_save(0, &mut vec![0; state.len() - 1]));
    invalid(eng.slot_save(2, &mut vec![0; state.len()])); // empty
    invalid(eng.slot_save(99, &mut vec![0; state.len()]));
    invalid(eng.slot_load(2, N, &state[1..]));
    invalid(eng.slot_load(99, N, &state));
    for pos in [0, 30, N - 1, N + 1] {
        invalid(eng.slot_load(2, pos, &state)); // it is the state after N
    }

    let part = |from, to, data| KvPart { from, to, data };
    let (a, b) = (part(0, 50, &a[..]), part(48, N, &b[..]));
    let outside = [&tokens[..N - 1], &[eng.info().vocab as i32]].concat();
    for (tokens, parts) in [
        (tokens, &[][..]),
        (tokens, &[a]),
        (tokens, &[b]),
        (tokens, &[b, a]),
        (tokens, &[a, b, b]),
        (tokens, &[a, part(48, N, &b.data[1..])]),
        (tokens, &[a, part(52, N, b.data)]),
        (tokens, &[a, part(50, N, b.data)]),
        (&tokens[..N - 1], &[a, b]),
        (&text[..N + 1], &[a, b]),
        (&outside, &[a, b]),
        (&[], &[]),
    ] {
        invalid(eng.kv_load(tokens, parts));
    }

    // Nothing of this touched the sequence or a slot, nor does a round that waits for its commit allow any of it.
    let g = eng.forward(&text[N..N + 1], N).expect("forward")[0];
    round(&mut eng, g, &text[OTHER_FROM..OTHER_FROM + 5]).expect("round");
    invalid(eng.kv_save(48, N, &mut vec![0; b.data.len()]));
    invalid(eng.slot_load(2, N, &state));
    eng.commit(1).expect("commit");
    invalid(eng.kv_save(0, N + 3, &mut vec![0; eng.kv_bytes(0, N + 3).unwrap()])); // rejected
    eng.snapshot(2).expect("snapshot");

    // The drafts of a round that was never committed are not held once it is taken back. What was committed is.
    let past = eng.kv_bytes(0, N + 3).expect("kv_bytes");
    let held = part_of(&mut eng, 0, N + 2);
    round(&mut eng, text[7], &text[..5]).expect("round");
    eng.restore(0).expect("restore");
    invalid(eng.kv_save(0, N + 3, &mut vec![0; past]));
    assert!(part_of(&mut eng, 0, N + 2) == held);
    eng.restore(2).expect("restore");
    // Nor do they give a longer snapshot its prefix back. The round can still be committed after that.
    eng.restore(0).expect("restore");
    eng.forward(&text[N..N + 1], N).expect("forward");
    round(&mut eng, g, &text[..3]).expect("round");
    invalid(eng.restore(2));
    eng.commit(1).expect("commit");
    let seq = [&text[..N + 1], &[g], &text[TAIL_FROM..TAIL_FROM + 40]].concat();
    let got = logits_from(&mut eng, &seq, N + 2);
    assert!(got == logits_from(&mut eng, &seq, 0));

    eng.prefill(tokens, 0, &snap, false).expect("prefill");
    eng.snapshot(0).expect("snapshot");
    eng.restore(1).expect("restore");
    eng.restore(0).expect("restore");
    let next = branch(&text, N, TAIL_FROM, 40);
    let got = logits_from(&mut eng, &next, N);
    assert!(got == logits_from(&mut eng, &next, 0));

    // Without a slot nothing could go on from a loaded KV cache.
    drop(eng);
    let mut eng = create_with_placement(&desc, MAX_SEQ, &[("snapshot_slots", 0)], &pl);
    assert_eq!(
        (eng.info().slot_bytes, eng.info().state_format.as_str()),
        (0, "")
    );
    eng.prefill(tokens, 0, &[], false).expect("prefill");
    let e = eng.kv_bytes(0, N).expect_err("no slots");
    assert_eq!(e.status, Status::Unsupported, "{e}");
}

/// Ties `kStateVersion` (`qwen4exp_state.cuh`) to the exact bytes that `kv_save` and `slot_save` emit across all KV
/// modes. A layout or arithmetic change without bumping `kStateVersion` would silently load stale conversations from
/// disk; this test fails with a reminder to raise `kStateVersion` and update the pinned hashes here.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_state_bytes_match_state_version() {
    let _g = gpu();
    let desc = qwen4exp();
    let text = all_prompts();
    const N: usize = 101; // non-multiple of 4: exercises pooled blocks and open-block raw keys
    const CTX: usize = 512;
    let tokens = &text[..N];
    let sha = |bytes: &[u8]| -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };

    // (kv_mode, mode_name, expected_part_sha256, expected_slot_sha256)
    let cases: [(i32, &str, &str, &str); 3] = [
        (
            0,
            "fp16",
            "b964203e33d29de743980b511259c7885ed48560f3defdc7ecc21b11a798fc34",
            "5aad51e7ddb79d8655ef117a8bd6aa7b1da4f255db60772effd9d7ba35230f73",
        ),
        (
            1,
            "kv8",
            "def1cc4eb0b6814c71dab1b95f60494091075cf84f8eaac25e296c0372871021",
            "6ee0d1c1348db9d48fe087e9002e524a8532fef7c866cdd5153889ab49cd2818",
        ),
        (
            2,
            "k8v4",
            "c9208174c36f50c9276584c441cf0e00e521aa2679c53f361648e3c795fc9cb3",
            "6705efab69ce84d0b2c15bc926bbd9487f566abf9284d5b307ba811903a6481e",
        ),
    ];
    for (mode, name, want_part, want_slot) in cases {
        let set = [("kv_mode", mode)];
        let pl = planned_placement(&desc, CTX, &set, Some(4 << 30));
        let mut eng = create_with_placement(&desc, CTX, &set, &pl);
        let fmt = eng.info().state_format.clone();
        assert!(
            fmt.starts_with(&format!("qwen4exp/1/{name}/")),
            "unexpected state_format `{fmt}` for mode {name}"
        );
        eng.prefill(tokens, 0, &[], false).expect("prefill");
        eng.snapshot(0).expect("snapshot");
        let part_sha = sha(&part_of(&mut eng, 0, N));
        let slot_sha = sha(&slot_of(&mut eng, 0));
        assert_eq!(
            part_sha, want_part,
            "{name} kv_save bytes changed without raising kStateVersion in qwen4exp_state.cuh; \
             if intentional, bump kStateVersion and update this pinned hash"
        );
        assert_eq!(
            slot_sha, want_slot,
            "{name} slot_save bytes changed without raising kStateVersion in qwen4exp_state.cuh; \
             if intentional, bump kStateVersion and update this pinned hash"
        );
    }
}

/// Task 12: measure decode speed at 32K vs 256K with RAM-tiered fp16 KV cache.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_kv_tiered_32k_vs_256k_speed() {
    let _g = gpu();
    let desc = qwen4exp();
    let rf = load_reference_file();
    let base_prompt: Vec<i32> = rf.tasks[0].prompt_tokens.clone();

    for (ctx, prompt_len) in [(32768usize, 32000usize), (262144usize, 260000usize)] {
        let prompt: Vec<i32> = base_prompt
            .iter()
            .copied()
            .cycle()
            .take(prompt_len)
            .collect();
        let files = shard_paths();
        let model = hyperburn_gguf::GgufModel::open(&files[0]).expect("open GGUF model");
        let layout = hyperburn_plan::ModelLayout::from_gguf(&model)
            .expect("layout")
            .expect("qwen4exp has MoE experts");
        let mut pl = Placement::new(files);
        pl.n_moe_layers = layout.n_moe_layers as usize;
        pl.n_experts = layout.n_experts as usize;
        let engine_vram = desc
            .vram_bytes_with(&pl.files[0], ctx, &tunables(&desc, &[]), Some(&pl))
            .expect("vram_bytes_with");
        let hw = hyperburn_hw::detect();
        let mut req = hyperburn_plan::PlanRequest::new(ctx as u32);
        req.snapshot_slots = snapshot_slots(&desc, &[]) as u32;
        let plan = hyperburn_plan::plan(&hw, &layout, engine_vram, &req).expect("plan");
        assert_eq!(plan.ctx as usize, ctx, "expected full ctx {ctx}: {plan:?}");
        pl.vram_expert_bytes = plan.vram_expert_bytes;
        pl.ram_expert_bytes = plan.ram_expert_bytes;
        pl.ram_pageable_bytes = plan.ram_pageable_bytes;
        pl.expert_tier = plan.expert_tier;
        let kv_vram_mib = plan.kv_vram_mib as i32;
        println!(
            "plan ctx={ctx}: kv_vram={}MiB kv_ram={}MiB exp_vram={}MiB exp_ram={}MiB",
            plan.kv_vram_bytes >> 20,
            plan.kv_ram_bytes >> 20,
            plan.vram_expert_bytes >> 20,
            (plan.ram_expert_bytes + plan.ram_pageable_bytes) >> 20,
        );
        let mut eng = create_with_placement(&desc, ctx, &[("kv_vram_mib", kv_vram_mib)], &pl);
        let t_pf0 = Instant::now();
        let p = eng.prefill(&prompt, 0, &[], false).expect("prefill");
        let pf_s = t_pf0.elapsed().as_secs_f64();
        let mut g = p.first;
        // Warmup 4 tokens, then time 64 plain decode tokens + 64 MTP speculative tokens.
        let mut pos = prompt.len();
        for _ in 0..4 {
            g = eng.forward(&[g], pos).expect("warm")[0];
            pos += 1;
        }
        let t0 = Instant::now();
        for _ in 0..64 {
            g = eng.forward(&[g], pos).expect("decode")[0];
            pos += 1;
        }
        let plain_tps = 64.0 / t0.elapsed().as_secs_f64();

        // Speculative decode (MTP k=3) for 64 tokens.
        let t1 = Instant::now();
        let mut got = 0usize;
        while got < 64 {
            let out = eng
                .round(&RoundIn {
                    g,
                    kind: RoundKind::Mtp,
                    k: 0,
                    k_mtp: (64 - got).min(3),
                    lookup: Vec::new(),
                    keep_above: 0.0,
                })
                .expect("round");
            let mut n = 1;
            while n <= out.k && out.draft[n] == out.target[n - 1] {
                n += 1;
            }
            eng.commit(n).expect("commit");
            g = out.target[n - 1];
            got += n;
        }
        let spec_tps = got as f64 / t1.elapsed().as_secs_f64();
        let st = eng.expert_stats().expect("expert_stats");
        println!(
            "ctx={ctx} prompt={prompt_len} kv_vram_mib={kv_vram_mib} vram={}MiB pf={:.1}s ({:.1} tok/s) plain={:.2} tok/s spec={:.2} tok/s hits=[vram:{},ram:{},file:{}]",
            eng.info().vram_bytes >> 20,
            pf_s,
            prompt_len as f64 / pf_s,
            plain_tps,
            spec_tps,
            st.hits[0],
            st.hits[1],
            st.hits[2],
        );
    }
}
