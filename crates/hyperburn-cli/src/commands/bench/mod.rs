mod session;

use crate::config::KeepRam;
use crate::model_source::CliModelSource;
use crate::{commands, paths};
use anyhow::{Context, Result, bail};
use clap::Parser;
use hyperburn_gguf::{GgufFile, SamplingDefaults};
use hyperburn_runtime::{Costs, GenOutput, GenRequest, SpecStats, generate_with};
use hyperburn_server::placement::{PlaceRequest, place};
use hyperburn_server::settings::{ram_margin, settings};
use hyperburn_sys::engine::{Engine, Sampling, Tunable};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::cell::OnceCell;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Instant;

use session::{run_agent_suite, run_session_suite, session_prompts};

/// The six coding prompts, as `bench/llama_baseline.py` and qwen-coder-kernel's
/// `decode_bench.py` use them.
const CODING_PROMPTS: &str = include_str!("../../../../../bench/data/coding_prompts.json");
/// Embedded technical haystack blocks used to build deterministic long / agent-session prompts.
const KV_QUALITY_DATA: &str = include_str!("../../../../../bench/data/kv_quality.json");

/// The context the speed baseline ran at (`decode_bench.py --ctx 32768`).
const CTX: usize = 32768;
/// Prompt tokens of the warm-up run before each task, and the tokens it generates.
const WARMUP_PROMPT: usize = 64;
const WARMUP_NEW: usize = 8;
/// Default generation lengths for the `agent` and `long` suites.
const AGENT_FIRST_TOKENS: usize = 6144;
const AGENT_FOLLOWUP_150: usize = 150;
const AGENT_FOLLOWUP_750: usize = 750;
const AGENT_TOKENS: usize = AGENT_FIRST_TOKENS + AGENT_FOLLOWUP_150 + AGENT_FOLLOWUP_750;
const AGENT_N_GEN: usize = 128;
const LONG_N_GEN: usize = 128;
/// The `edit` suite: the coding prompts whose reply repeats much of the prompt, and how long it may get.
const EDIT_TASKS: [&str; 2] = ["refactor", "add comments"];
const EDIT_N_GEN: usize = 512;
/// The length of each reply of the `session` suite.
const SESSION_N_GEN: usize = 400;

/// Measure decode and prompt speed on a model with the `coding`, `edit`, `agent`, `session`, or `long` suite.
#[derive(Parser)]
pub struct Args {
    /// A name from `hyperburn models`, a catalog id of a downloaded model, or the absolute path of a
    /// `.gguf` file.
    model: String,
    /// The benchmark suite: `coding` (six prompts), `edit` (two of them without thinking, long replies), `agent`
    /// (three turns of one session), `session` (four turns of one conversation, then two conversations in turn),
    /// or `long` (one long prompt). `session` is for prompt times: its text repeats itself, so more drafts are right
    /// and its decode speeds are higher than in real use.
    #[arg(long, default_value = "coding", value_parser = ["coding", "edit", "agent", "session", "long"])]
    suite: String,
    /// Take the prompts of `agent`, `session` and `long` from this UTF-8 text file. The built-in text repeats itself,
    /// and a model that reads parts of its file for each new n-gram looks faster on it than on real text. The results
    /// name the file and hold none of its text: in place of each reply's tokens they have a hash.
    #[arg(long, value_name = "FILE")]
    text: Option<PathBuf>,
    /// Sample with the model file's `general.sampling.*` defaults, with seeds 1 to `--reps` (`coding` and `edit`).
    /// A task's decode speed is then that of all its runs together; its prompt speed and wall time are seed 1's.
    #[arg(long)]
    sampling: bool,
    /// Runs per prompt; best decode speed (`coding`/`edit`/`long`) or lowest prompt latency (`agent`/`session`)
    /// counts.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..))]
    reps: u32,
    /// Write the results (per task speed and generated tokens) to this JSON file.
    #[arg(long)]
    output: Option<PathBuf>,
    /// RAM for the experts' RAM tier, in GB (models with routed experts), pinned and ordinary memory
    /// together, and for what `--keep-ram` takes of it. Default: the RAM available at load minus
    /// `memory.ram_safety_gb` and what the engine takes for itself. The tier gets less if it would leave less than that
    /// margin free.
    #[arg(long, value_name = "GB", value_parser = commands::parse_ram_budget)]
    ram_budget: Option<u64>,
    /// RAM for conversations that are not in the engine, as `hyperburn serve --keep-ram` takes it. Only `session` uses
    /// it; in the other suites it shows what the experts lose.
    #[arg(long, value_name = "SIZE", default_value = "auto")]
    keep_ram: KeepRam,
    /// Context length in tokens (default: 32768).
    #[arg(long, default_value_t = CTX)]
    ctx: usize,
    /// Run with the engine's default settings, whatever `hyperburn tune` has found.
    #[arg(long)]
    untuned: bool,
    /// Set one of the engine's settings, over what `hyperburn tune` has found (repeatable), e.g.
    /// `--set cpu_threads=4`.
    #[arg(long, value_name = "NAME=VALUE", value_parser = parse_setting)]
    set: Vec<(String, i32)>,
}

fn parse_setting(s: &str) -> Result<(String, i32), String> {
    s.split_once('=')
        .and_then(|(name, value)| Some((name.trim().to_string(), value.trim().parse().ok()?)))
        .ok_or_else(|| format!("invalid setting '{s}' (expected NAME=NUMBER)"))
}

/// The settings that differ from the engine's defaults, by name.
fn changed(tunables: &[Tunable], values: &[i32]) -> Map<String, Value> {
    tunables
        .iter()
        .zip(values)
        .filter(|(t, v)| t.default != **v)
        .map(|(t, v)| (t.name.clone(), json!(v)))
        .collect()
}

#[derive(Deserialize)]
struct Suite {
    n_gen: usize,
    tasks: Vec<Task>,
}

#[derive(Deserialize)]
struct Task {
    name: String,
    messages: Vec<Value>,
}

/// The tasks of a suite that asks one prompt at a time (`coding` or `edit`), and the variables its chat template
/// gets.
fn prompt_suite(name: &str) -> Result<(Suite, Value)> {
    let mut suite: Suite =
        serde_json::from_str(CODING_PROMPTS).context("the embedded prompt suite")?;
    if name != "edit" {
        return Ok((suite, json!({})));
    }
    suite
        .tasks
        .retain(|t| EDIT_TASKS.contains(&t.name.as_str()));
    suite.n_gen = EDIT_N_GEN;
    Ok((suite, json!({"enable_thinking": false})))
}

/// The sampling `--sampling` asks for: the model file's defaults, read as the server reads a request that names
/// none. Each run sets its own seed.
fn bench_sampling(suite: &str, defaults: SamplingDefaults) -> Result<Sampling> {
    if !matches!(suite, "coding" | "edit") {
        bail!("--sampling works with the `coding` and `edit` suites only, not `{suite}`");
    }
    if defaults == SamplingDefaults::default() {
        bail!("--sampling needs `general.sampling.*` defaults, and the model file has none");
    }
    let sampling = Sampling {
        temperature: defaults.temperature.unwrap_or(1.0),
        top_p: defaults.top_p.unwrap_or(1.0),
        top_k: defaults.top_k.unwrap_or(0),
        seed: 0,
    };
    if sampling.temperature == 0.0 || sampling.top_p == 0.0 || sampling.top_k == 1 {
        bail!("--sampling: the model file's sampling defaults select greedy decoding");
    }
    Ok(sampling)
}

/// The runs of one prompt.
struct TaskRuns {
    runs: Vec<GenOutput>,
    /// The run whose tokens, prompt speed and wall time are reported: the fastest greedy one, or seed 1's, which is
    /// the same generation in every build.
    shown: usize,
    /// The task's decode speed: that of the fastest greedy run, or of all sampled runs together.
    tps: f64,
    sampled: bool,
}

impl TaskRuns {
    fn new(runs: Vec<GenOutput>, sampled: bool) -> Result<Self> {
        let best = (0..runs.len())
            .max_by(|&a, &b| decode_tps(&runs[a]).total_cmp(&decode_tps(&runs[b])))
            .context("a task needs at least one run")?;
        let (shown, tps) = if sampled {
            let after_first: usize = runs.iter().map(|r| r.tokens.len() - 1).sum();
            let ms: f64 = runs.iter().map(|r| r.decode_ms).sum();
            (0, after_first as f64 * 1000.0 / ms)
        } else {
            (best, decode_tps(&runs[best]))
        };
        Ok(Self {
            runs,
            shown,
            tps,
            sampled,
        })
    }

    /// The runs the task's speed comes from.
    fn counted(&self) -> &[GenOutput] {
        if self.sampled {
            &self.runs
        } else {
            std::slice::from_ref(&self.runs[self.shown])
        }
    }

    /// Prompt tok/s and wall time in seconds.
    fn prompt_and_wall(&self, prompt_tokens: usize) -> (f64, f64) {
        let run = &self.runs[self.shown];
        (
            prompt_tokens as f64 * 1000.0 / run.prompt_ms,
            (run.prompt_ms + run.decode_ms) / 1000.0,
        )
    }

    /// The task in the JSON file.
    fn row(&self, name: &str, prompt_tokens: usize) -> Value {
        let (prefill_tps, wall_s) = self.prompt_and_wall(prompt_tokens);
        let mut row = json!({
            "name": name,
            "prompt_tokens": prompt_tokens,
            "decode_tps": round(self.tps, 2),
            "decode_tps_runs": self.runs.iter().map(|r| round(decode_tps(r), 2)).collect::<Vec<_>>(),
            "prefill_tps": round(prefill_tps, 1),
            "wall_s": round(wall_s, 1),
            "tokens": self.runs[self.shown].tokens,
            "speculation": speculation(self.counted()),
        });
        if self.sampled {
            let tokens: Vec<_> = self.runs.iter().map(|r| &r.tokens).collect();
            row["tokens_runs"] = json!(tokens);
        }
        row
    }
}

/// Runs one prompt `reps` times. Greedy runs must generate the same tokens. Sampled runs take seeds 1 to `reps`,
/// so they differ from each other but not from the runs of another build.
fn run_task<E: Engine>(
    engine: &mut E,
    costs: &mut Costs,
    name: &str,
    prompt: &[i32],
    n_gen: usize,
    reps: u32,
    sampling: Option<Sampling>,
) -> Result<TaskRuns> {
    let mut runs: Vec<GenOutput> = Vec::new();
    for seed in 1..=u64::from(reps) {
        let req = GenRequest {
            prompt,
            max_new: n_gen,
            stop: &[],
            reuse: None,
            sampling: sampling.map(|s| Sampling { seed, ..s }),
        };
        let out = generate_with(engine, &req, costs, &mut |_| ControlFlow::Continue(()))?;
        if out.tokens.len() < 2 {
            bail!(
                "task `{name}` produced {} token(s); a speed needs at least 2",
                out.tokens.len()
            );
        }
        if sampling.is_none()
            && let Some(first) = runs.first()
            && first.tokens != out.tokens
        {
            bail!("task `{name}`: two runs of the same prompt generated different tokens");
        }
        runs.push(out);
    }
    TaskRuns::new(runs, sampling.is_some())
}

/// Decode tok/s as qwen-coder-kernel reports it: the tokens after the first, over the decode time.
fn decode_tps(out: &GenOutput) -> f64 {
    (out.tokens.len() - 1) as f64 * 1000.0 / out.decode_ms
}

fn geomean(xs: &[f64]) -> f64 {
    (xs.iter().map(|x| x.ln()).sum::<f64>() / xs.len() as f64).exp()
}

/// What speculation did in these runs: drafts, how many were right, the kinds of rounds, and where a round's time went.
/// `None` if there were no rounds.
fn speculation(runs: &[GenOutput]) -> Option<Value> {
    let sum = |f: fn(&SpecStats) -> f64| runs.iter().map(|r| f(&r.stats)).sum::<f64>();
    let rounds = sum(|s| s.rounds as f64);
    if rounds == 0.0 {
        return None;
    }
    let drafted = sum(|s| s.drafted as f64);
    let share = |n: f64, of: f64| round(if of > 0.0 { n / of } else { 0.0 }, 3);
    let lookup = sum(|s| s.lookup_rounds as f64);
    let plain = sum(|s| s.plain_rounds as f64);
    let [first, chain, verify] = [
        sum(|s| s.first_ms),
        sum(|s| s.chain_ms),
        sum(|s| s.verify_ms),
    ];
    let total: f64 = runs.iter().map(|r| r.decode_ms).sum();
    Some(json!({
        "mean_draft": share(drafted, rounds),
        "acceptance": share(sum(|s| s.accepted as f64), drafted),
        "lookup_acceptance": share(sum(|s| s.lookup_accepted as f64), sum(|s| s.lookup_drafted as f64)),
        "plain_rounds": share(plain, rounds),
        "mtp_rounds": share((rounds - plain - lookup).max(0.0), rounds),
        "lookup_rounds": share(lookup, rounds),
        "gate_rounds": share(sum(|s| s.gate_rounds as f64), rounds),
        "gate_rejects": share(sum(|s| s.gate_rejects as f64), rounds),
        "first_ms": share(first, rounds),
        "chain_ms": share(chain, rounds),
        "verify_ms": share(verify, rounds),
        "host_ms": share(total - first - chain - verify, rounds),
    }))
}

fn round(x: f64, places: i32) -> f64 {
    let k = 10f64.powi(places);
    (x * k).round() / k
}

#[derive(Deserialize)]
struct KvQualityData {
    haystack_blocks: Vec<String>,
}

/// The text `--text` names. Errors before a model is loaded.
fn bench_text(suite: &str, path: &Path) -> Result<String> {
    if !matches!(suite, "agent" | "session" | "long") {
        bail!("--text works with the `agent`, `session` and `long` suites only, not `{suite}`");
    }
    std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))
}

/// Puts the name of the `--text` file into the results, and a hash in place of each reply's tokens: a reply may quote
/// the text, and two builds can be compared by the hash as well.
fn hide_text(doc: &mut Value, path: &Path) {
    doc["text"] = json!(path.file_name().unwrap_or_default().to_string_lossy());
    for rows in ["turns", "tasks"] {
        for row in doc
            .get_mut(rows)
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            row["tokens"] = json!(format!(
                "{:x}",
                Sha256::digest(row["tokens"].to_string().as_bytes())
            ));
        }
    }
}

/// How many tokens at the end of a prompt are the chat template's, so that one cut short still ends where the reply
/// starts: those that `full` shares with the prompt of an `empty` message, fewer than `target`.
fn template_end(empty: &[i32], full: &[i32], target: usize) -> usize {
    empty
        .iter()
        .rev()
        .zip(full.iter().rev())
        .take_while(|(a, b)| a == b)
        .count()
        .min(target.saturating_sub(1))
}

/// `full` cut to `target` tokens in front of its last `suffix`.
fn cut_prompt(full: &[i32], suffix: usize, target: usize) -> Result<Vec<i32>> {
    if full.len() < target {
        bail!(
            "the text has {} tokens, and the suite needs {target}",
            full.len()
        );
    }
    Ok([&full[..target - suffix], &full[full.len() - suffix..]].concat())
}

/// The `--text` file as the one message of a prompt, and the prompt of an empty message.
struct TextTokens {
    full: Vec<i32>,
    empty: Vec<i32>,
}

impl TextTokens {
    fn encode(gguf: &Path, text: &str) -> Result<Self> {
        let [full, empty] = [text, ""].map(|t| [json!({"role": "user", "content": t})]);
        let messages = [("text", full.as_slice()), ("empty", empty.as_slice())];
        let encoded = commands::encode(gguf, messages.into_iter(), &json!({}))?;
        let [full, empty] = <[_; 2]>::try_from(encoded)
            .map_err(|e| anyhow::anyhow!("two prompts gave {} encodings", e.len()))?;
        Ok(Self { full, empty })
    }

    fn cut(&self, target: usize) -> Result<Vec<i32>> {
        let suffix = template_end(&self.empty, &self.full, target);
        cut_prompt(&self.full, suffix, target)
    }
}

/// The length of the `long` suite's prompt in a context of `max_seq` tokens.
fn long_target(max_seq: usize) -> usize {
    if max_seq >= 262_144 {
        260_000
    } else if max_seq >= 32_768 {
        32_000
    } else {
        max_seq.saturating_sub(LONG_N_GEN + 64).max(64)
    }
}

/// The prompt tokens that `suite`, one of those `--text` works with, takes in a context of `max_seq` tokens.
fn tokens_needed(suite: &str, max_seq: usize) -> usize {
    match suite {
        "agent" => AGENT_TOKENS,
        "session" => session::SESSION_TOKENS,
        _ => long_target(max_seq),
    }
}

/// The prompt tokens a suite is cut from: `target` of the text given, or of the built-in one.
fn prompt_tokens(gguf: &Path, text: Option<&TextTokens>, target: usize) -> Result<Vec<i32>> {
    match text {
        Some(text) => text.cut(target),
        None => encode_haystack_tokens(gguf, target),
    }
}

/// Encodes deterministic technical prose from `bench/data/kv_quality.json` as a single user
/// message with uniquely numbered sections into `target` token ids for the `agent` and `long`
/// suites, preserving the chat template's opening and closing tokens without repeating them.
fn encode_haystack_tokens(gguf: &Path, target: usize) -> Result<Vec<i32>> {
    if target == 0 {
        bail!("haystack target length must be non-zero");
    }
    let data: KvQualityData =
        serde_json::from_str(KV_QUALITY_DATA).context("the embedded kv_quality haystack")?;
    if data.haystack_blocks.is_empty() {
        bail!("embedded kv_quality haystack has no blocks");
    }
    let build_text = |n_sections: usize| {
        let mut text = String::new();
        for s in 0..n_sections {
            let blk = &data.haystack_blocks[s % data.haystack_blocks.len()];
            text.push_str(&format!("=== Section {:04} ===\n{blk}\n\n", s + 1));
        }
        text
    };
    let probe_sections = data.haystack_blocks.len();
    let probe_msgs = [json!({"role": "user", "content": build_text(probe_sections)})];
    let empty_msgs = [json!({"role": "user", "content": ""})];
    let mut encoded = commands::encode(
        gguf,
        [
            ("empty", empty_msgs.as_slice()),
            ("probe", probe_msgs.as_slice()),
        ]
        .into_iter(),
        &json!({}),
    )?;
    let probe = encoded.pop().context("encoding haystack probe")?;
    let empty = encoded.pop().context("encoding empty user template")?;
    if probe.is_empty() {
        bail!("haystack prompt encoded to 0 tokens");
    }
    let suffix_len = template_end(&empty, &probe, target);
    let mut full = probe;
    if full.len() < target {
        let body_toks = full.len().saturating_sub(empty.len()).max(1);
        let need_body = target.saturating_sub(empty.len());
        let mut n_sections = (need_body * probe_sections).div_ceil(body_toks) + probe_sections;
        loop {
            let msgs = [json!({"role": "user", "content": build_text(n_sections)})];
            let haystack = std::iter::once(("haystack", msgs.as_slice()));
            full = commands::encode(gguf, haystack, &json!({}))?
                .into_iter()
                .next()
                .context("encoding haystack prompt")?;
            if full.len() >= target {
                break;
            }
            n_sections = n_sections
                .saturating_mul(2)
                .max(n_sections + probe_sections);
        }
    }
    cut_prompt(&full, suffix_len, target)
}

struct LongReport {
    task: Value,
    decode_tps: f64,
    prefill_tps: f64,
    prompt_ms: f64,
    speculation: Option<Value>,
}

/// Runs the long-context decode benchmark on a single prompt near the configured context limit.
fn run_long_suite<E: Engine>(
    engine: &mut E,
    prompt: &[i32],
    n_gen: usize,
    reps: u32,
) -> Result<LongReport> {
    if reps == 0 {
        bail!("long suite requires reps >= 1");
    }
    if prompt.is_empty() {
        bail!("long suite prompt is empty");
    }
    let mut costs = Costs::default();
    let mut runs = Vec::with_capacity(reps as usize);
    for _ in 0..reps {
        let req = GenRequest {
            prompt,
            max_new: n_gen,
            stop: &[],
            reuse: None,
            sampling: None,
        };
        let out = generate_with(engine, &req, &mut costs, &mut |_| ControlFlow::Continue(()))?;
        if out.tokens.len() < 2 {
            bail!(
                "long task produced {} token(s); a speed needs at least 2",
                out.tokens.len()
            );
        }
        if let Some(first) = runs.first().map(|r: &GenOutput| &r.tokens)
            && *first != out.tokens
        {
            bail!("long task: two runs of the same prompt generated different tokens");
        }
        runs.push(out);
    }
    let best = runs
        .iter()
        .max_by(|a, b| decode_tps(a).total_cmp(&decode_tps(b)))
        .expect("at least one rep");
    let tps = decode_tps(best);
    let prefill_tps = prompt.len() as f64 * 1000.0 / best.prompt_ms.max(1e-6);
    let wall_s = (best.prompt_ms + best.decode_ms) / 1000.0;
    println!(
        "{:12} {:6} tok | decode {:6.1} tok/s | prompt {:7.1} tok/s ({:.1} s) | wall {:5.1} s",
        "long",
        prompt.len(),
        tps,
        prefill_tps,
        best.prompt_ms / 1000.0,
        wall_s
    );
    let spec = speculation(std::slice::from_ref(best));
    let task = json!({
        "name": "long",
        "prompt_tokens": prompt.len(),
        "prompt_ms": round(best.prompt_ms, 1),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(tps, 2),
        "decode_tps_runs": runs.iter().map(|r| round(decode_tps(r), 2)).collect::<Vec<_>>(),
        "wall_s": round(wall_s, 1),
        "tokens": best.tokens,
        "speculation": spec,
    });
    Ok(LongReport {
        task,
        decode_tps: round(tps, 2),
        prefill_tps: round(prefill_tps, 1),
        prompt_ms: round(best.prompt_ms, 1),
        speculation: spec,
    })
}

pub fn run(args: Args) -> Result<()> {
    let text = match &args.text {
        Some(path) => Some(bench_text(&args.suite, path)?),
        None => None,
    };
    let cfg = commands::load_config()?;
    let ram_safety = cfg.ram_safety_bytes();
    let catalog = commands::load_catalog()?;
    let source = CliModelSource::from_config(cfg, catalog);
    let spec = commands::resolve(&source, &args.model)?;

    let sampling = if args.sampling {
        let gguf = GgufFile::open(&spec.gguf).with_context(|| spec.gguf.display().to_string())?;
        Some(bench_sampling(&args.suite, gguf.sampling_defaults())?)
    } else {
        None
    };

    let detected = OnceCell::new();
    let hw = || detected.get_or_init(hyperburn_hw::detect).clone();
    let tune_dir = paths::tune_dir();
    let set = settings(
        &spec.engine,
        &spec.name,
        &spec.gguf,
        &hw,
        (!args.untuned).then_some(tune_dir.as_path()),
        &args.set,
    )
    .map_err(anyhow::Error::msg)?;
    for n in &set.notes {
        eprintln!("{n}");
    }

    // A model with routed experts gets a placement (VRAM cache, RAM tier, file tier); the others
    // are created as before.
    let placed = place(
        &spec.engine,
        &spec.gguf,
        &hw,
        &PlaceRequest {
            ctx: args.ctx,
            tunables: &set.values,
            ram_budget: args.ram_budget,
            ram_safety: ram_margin(&args.set).unwrap_or(ram_safety),
            keep_ram: args.keep_ram.0,
            expert_uses: set.expert_uses.as_deref(),
            ..PlaceRequest::default()
        },
    )
    .map_err(|e| anyhow::anyhow!("cannot load `{}`: {e}", spec.name))?;
    let text = match text {
        Some(text) => {
            let text = TextTokens::encode(&spec.gguf, &text)?;
            // To say so now if it is too short: loading the model takes its time.
            let ctx = placed.as_ref().map_or(args.ctx, |p| p.plan.ctx as usize);
            text.cut(tokens_needed(&args.suite, ctx))?;
            Some(text)
        }
        None => None,
    };
    // What the machine has free for this model, and how long loading takes.
    let before = hyperburn_hw::detect();
    let free_ram_mib = before.ram.available_bytes >> 20;
    let free_vram_mib = before
        .gpus
        .first()
        .and_then(|g| g.vram_free_bytes)
        .map(|b| b >> 20);
    let loading = Instant::now();
    let mut engine = match &placed {
        None => spec.engine.create(&spec.gguf, args.ctx, &set.values),
        Some(p) => {
            eprintln!("placement: {}", p.plan);
            for n in &p.plan.notes {
                eprintln!("note: {n}");
            }
            spec.engine.create_with(
                &spec.gguf,
                p.plan.ctx as usize,
                &p.tunables,
                Some(&p.placement),
                Some(p.io.clone()),
            )
        }
    }
    .with_context(|| format!("cannot load `{}`", spec.name))?;
    let load_s = loading.elapsed().as_secs_f64();
    let vram = free_vram_mib.map_or(String::new(), |m| format!(", VRAM {m} MiB"));
    println!("loaded in {load_s:.1} s; free before: RAM {free_ram_mib} MiB{vram}");
    if let Ok(st) = engine.expert_stats() {
        eprintln!("{}", st.ram_tier());
    }
    let settings = changed(
        &spec.engine.tunables(),
        placed.as_ref().map_or(&set.values, |p| &p.tunables),
    );
    println!(
        "settings: {}; experts placed by {}",
        if settings.is_empty() {
            "the defaults".to_string()
        } else {
            Value::from(settings.clone()).to_string()
        },
        if set.expert_uses.is_some() {
            "measured use"
        } else {
            "number"
        }
    );

    let (mut doc, drafts) = match args.suite.as_str() {
        "coding" | "edit" => {
            let (suite, kwargs) = prompt_suite(&args.suite)?;
            let prompts = commands::encode(
                &spec.gguf,
                suite
                    .tasks
                    .iter()
                    .map(|t| (t.name.as_str(), t.messages.as_slice())),
                &kwargs,
            )?;
            if let Some(s) = sampling {
                println!(
                    "sampling: temperature {}, top_p {}, top_k {}, seeds 1 to {}",
                    s.temperature, s.top_p, s.top_k, args.reps
                );
            }
            let mut costs = Costs::default();
            let mut rows = Vec::new();
            let mut task_tps = Vec::new();
            let mut counted = Vec::new();
            for (task, prompt) in suite.tasks.iter().zip(&prompts) {
                let warm_up = GenRequest {
                    prompt: &prompt[..prompt.len().min(WARMUP_PROMPT)],
                    max_new: WARMUP_NEW,
                    stop: &[],
                    reuse: None,
                    // As the runs that follow; its seed 0 is none of theirs.
                    sampling,
                };
                generate_with(&mut engine, &warm_up, &mut costs, &mut |_| {
                    ControlFlow::Continue(())
                })?;
                let got = run_task(
                    &mut engine,
                    &mut costs,
                    &task.name,
                    prompt,
                    suite.n_gen,
                    args.reps,
                    sampling,
                )?;
                let (prefill_tps, wall_s) = got.prompt_and_wall(prompt.len());
                println!(
                    "{:12} {:5} tok | decode {:6.1} tok/s | prompt {:7.1} tok/s | wall {:5.1} s",
                    task.name,
                    prompt.len(),
                    got.tps,
                    prefill_tps,
                    wall_s
                );
                rows.push(got.row(&task.name, prompt.len()));
                task_tps.push(got.tps);
                counted.extend_from_slice(got.counted());
            }
            let mean = geomean(&task_tps);
            println!("geometric mean decode: {mean:.1} tok/s");
            let drafts = speculation(&counted);
            let mut doc = json!({
                "model": spec.name,
                "engine": spec.engine.name(),
                "suite": args.suite,
                "ctx": engine.info().max_seq,
                "settings": settings,
                "placed_by_use": set.expert_uses.is_some(),
                "n_gen": suite.n_gen,
                "reps": args.reps,
                "tasks": rows,
                "decode_tps_geomean": round(mean, 2),
                "speculation": drafts,
            });
            if let Some(s) = sampling {
                doc["sampling"] = json!({
                    "temperature": s.temperature,
                    "top_p": s.top_p,
                    "top_k": s.top_k,
                });
            }
            (doc, drafts)
        }
        "agent" => {
            let max_seq = engine.info().max_seq;
            let need_min = AGENT_TOKENS + AGENT_N_GEN;
            if max_seq < need_min {
                bail!("agent suite needs ctx >= {need_min}, engine loaded with {max_seq}");
            }
            let toks = prompt_tokens(&spec.gguf, text.as_ref(), AGENT_TOKENS)?;
            let first = &toks[..AGENT_FIRST_TOKENS];
            let d150 = &toks[AGENT_FIRST_TOKENS..AGENT_FIRST_TOKENS + AGENT_FOLLOWUP_150];
            let d750 = &toks[AGENT_FIRST_TOKENS + AGENT_FOLLOWUP_150..];
            // Warm up caches on a short prefix before measuring reps.
            let warm_req = GenRequest {
                prompt: &first[..WARMUP_PROMPT],
                max_new: WARMUP_NEW,
                stop: &[],
                reuse: None,
                sampling: None,
            };
            let mut warm_costs = Costs::default();
            generate_with(&mut engine, &warm_req, &mut warm_costs, &mut |_| {
                ControlFlow::Continue(())
            })?;
            let rep = run_agent_suite(&mut engine, first, d150, d750, AGENT_N_GEN, args.reps)?;
            println!(
                "agent summary: first_6k {:.1} ms | followup_150 {:.1} ms | followup_750 {:.1} ms | decode geomean {:.1} tok/s",
                rep.first_6k_ms, rep.followup_150_ms, rep.followup_750_ms, rep.decode_tps_geomean
            );
            let doc = json!({
                "model": spec.name,
                "engine": spec.engine.name(),
                "suite": args.suite,
                "ctx": max_seq,
                "settings": settings,
                "placed_by_use": set.expert_uses.is_some(),
                "n_gen": AGENT_N_GEN,
                "reps": args.reps,
                "turns": rep.turns,
                "first_6k_ms": rep.first_6k_ms,
                "followup_150_ms": rep.followup_150_ms,
                "followup_750_ms": rep.followup_750_ms,
                "decode_tps_geomean": rep.decode_tps_geomean,
                "speculation": rep.speculation,
            });
            (doc, rep.speculation)
        }
        "session" => {
            let max_seq = engine.info().max_seq;
            let toks = prompt_tokens(&spec.gguf, text.as_ref(), session::SESSION_TOKENS)?;
            let (first, deltas) = session_prompts(&toks)?;
            // The longest prompt is the one conversation's fourth, and its reply follows it.
            let need_min = first.len()
                + deltas[..3]
                    .iter()
                    .map(|d| d.len() + SESSION_N_GEN)
                    .sum::<usize>()
                + SESSION_N_GEN;
            if max_seq < need_min {
                bail!("session suite needs ctx >= {need_min}, engine loaded with {max_seq}");
            }
            let warm_req = GenRequest {
                prompt: &first[..WARMUP_PROMPT],
                max_new: WARMUP_NEW,
                stop: &[],
                reuse: None,
                sampling: None,
            };
            generate_with(&mut engine, &warm_req, &mut Costs::default(), &mut |_| {
                ControlFlow::Continue(())
            })?;
            let keep_ram = match &placed {
                Some(p) => p.plan.keep_ram_bytes,
                None => args.keep_ram.0.unwrap_or(0),
            };
            let rep = run_session_suite(
                &mut engine,
                &first,
                &deltas,
                SESSION_N_GEN,
                args.reps,
                keep_ram,
            )?;
            println!("{}", rep.summary(text.is_none()));
            let doc = json!({
                "model": spec.name,
                "engine": spec.engine.name(),
                "suite": args.suite,
                "ctx": max_seq,
                "settings": settings,
                "placed_by_use": set.expert_uses.is_some(),
                "n_gen": SESSION_N_GEN,
                "reps": args.reps,
                "turns": rep.turns,
                "keep_ram_mib": keep_ram >> 20,
                "followup_ms": rep.followup_ms,
                "switch_ms": rep.switch_ms,
            });
            (doc, None)
        }
        "long" => {
            let max_seq = engine.info().max_seq;
            let target = long_target(max_seq);
            if target + LONG_N_GEN > max_seq {
                bail!(
                    "long suite needs ctx >= {}, engine loaded with {max_seq}",
                    target + LONG_N_GEN
                );
            }
            let prompt = prompt_tokens(&spec.gguf, text.as_ref(), target)?;
            let rep = run_long_suite(&mut engine, &prompt, LONG_N_GEN, args.reps)?;
            let doc = json!({
                "model": spec.name,
                "engine": spec.engine.name(),
                "suite": args.suite,
                "ctx": max_seq,
                "settings": settings,
                "placed_by_use": set.expert_uses.is_some(),
                "n_gen": LONG_N_GEN,
                "reps": args.reps,
                "tasks": [rep.task],
                "prompt_ms": rep.prompt_ms,
                "prefill_tps": rep.prefill_tps,
                "decode_tps": rep.decode_tps,
                "speculation": rep.speculation,
            });
            (doc, rep.speculation)
        }
        other => bail!("unknown suite `{other}`"),
    };
    if let Some(s) = &drafts {
        let pct = |k: &str| 100.0 * s[k].as_f64().unwrap_or(0.0);
        println!(
            "drafts: {} a round, {:.0}% right; rounds: {:.0}% plain, {:.0}% MTP, {:.0}% lookup ({:.0}% gated, {:.0}% rejected); ms a round: first {}, chain {}, verify {}, host {}",
            s["mean_draft"],
            pct("acceptance"),
            pct("plain_rounds"),
            pct("mtp_rounds"),
            pct("lookup_rounds"),
            pct("gate_rounds"),
            pct("gate_rejects"),
            s["first_ms"],
            s["chain_ms"],
            s["verify_ms"],
            s["host_ms"],
        );
    }
    let stats = engine.expert_stats().ok();
    if let Some(st) = &stats {
        let total_hits: u64 = st.hits.iter().sum();
        let pct = |h: u64| {
            if total_hits > 0 {
                100.0 * h as f64 / total_hits as f64
            } else {
                0.0
            }
        };
        println!(
            "experts: VRAM {:.1}% ({}), RAM {:.1}% ({}, {:.2} GB in), FILE {:.1}% ({}, {:.2} GB in), stall {:.1} ms, CPU {} uses in {:.1} ms, {} promoted",
            pct(st.hits[0]),
            st.hits[0],
            pct(st.hits[1]),
            st.hits[1],
            st.bytes_in[1] as f64 / 1e9,
            pct(st.hits[2]),
            st.hits[2],
            st.bytes_in[2] as f64 / 1e9,
            st.stall_ms,
            st.cpu_uses,
            st.cpu_ms,
            st.promoted,
        );
        if st.predicted + st.direct_reads > 0 {
            println!("{}", st.file_reads());
        }
    }
    if let Some(path) = &args.text {
        hide_text(&mut doc, path);
    }
    doc["load_s"] = json!(round(load_s, 2));
    doc["free_ram_mib"] = json!(free_ram_mib);
    if let Some(mib) = free_vram_mib {
        doc["free_vram_mib"] = json!(mib);
    }
    if let Some(path) = &args.output {
        if let Some(st) = &stats {
            doc["expert_stats"] = json!({
                "hits": st.hits,
                "bytes_in": st.bytes_in,
                "stall_ms": round(st.stall_ms, 2),
                "cpu_ms": round(st.cpu_ms, 2),
                "cpu_uses": st.cpu_uses,
                "promoted": st.promoted,
                "lookahead_runs": st.lookahead_runs,
                "predicted": st.predicted,
                "predicted_used": st.predicted_used,
                "direct_reads": st.direct_reads,
                "file_waits": st.file_waits,
                "file_wait_ms": round(st.file_wait_ms, 2),
                "ram_pinned_bytes": st.ram_pinned_bytes,
                "ram_pageable_bytes": st.ram_pageable_bytes,
                "layer_hits": st.layer_hits,
            });
        }
        let text = serde_json::to_string_pretty(&doc)? + "\n";
        std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use hyperburn_sys::engine::builtin_engines;

    pub(super) fn toy_engine(max_seq: usize) -> hyperburn_sys::engine::NativeEngine {
        let desc = builtin_engines()
            .into_iter()
            .find(|e| e.name() == "toy")
            .expect("toy");
        desc.create(Path::new("unused.gguf"), max_seq, &[])
            .expect("create toy")
    }

    #[test]
    fn sampling_runs_use_seeds_from_one() {
        let mut eng = toy_engine(256);
        let prompt: Vec<i32> = (0..32).map(|i| (i * 7 + 3) % 29).collect();
        let defaults = SamplingDefaults {
            temperature: Some(1.5),
            top_p: None,
            top_k: None,
        };
        let sampling = bench_sampling("coding", defaults).expect("sampling");
        assert_eq!(
            (sampling.temperature, sampling.top_p, sampling.top_k),
            (1.5, 1.0, 0)
        );
        let mut costs = Costs::default();
        let got =
            run_task(&mut eng, &mut costs, "t", &prompt, 16, 3, Some(sampling)).expect("runs");
        for (run, seed) in got.runs.iter().zip(1..) {
            let req = GenRequest {
                prompt: &prompt,
                max_new: 16,
                stop: &[],
                reuse: None,
                sampling: Some(Sampling { seed, ..sampling }),
            };
            let want = generate_with(&mut eng, &req, &mut costs, &mut |_| {
                ControlFlow::Continue(())
            });
            assert_eq!(run.tokens, want.expect("generate").tokens, "seed {seed}");
        }
        assert_eq!(got.runs.len(), 3);
        assert_ne!(got.runs[0].tokens, got.runs[1].tokens);
        let ms: f64 = got.runs.iter().map(|r| r.decode_ms).sum();
        assert!((got.tps - 45.0 * 1000.0 / ms).abs() <= 1e-9 * got.tps);
        assert_eq!(got.counted().len(), 3);
    }

    /// Which run is fastest differs from build to build, so the tokens that are saved must not depend on it.
    #[test]
    fn sampled_tasks_report_the_run_of_seed_one_and_all_tokens() {
        let mut eng = toy_engine(256);
        let prompt: Vec<i32> = (0..32).map(|i| (i * 7 + 3) % 29).collect();
        let sampling = Sampling {
            temperature: 1.5,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
        };
        let mut costs = Costs::default();
        let mut runs = run_task(&mut eng, &mut costs, "t", &prompt, 16, 3, Some(sampling))
            .expect("runs")
            .runs;
        for (run, ms) in runs.iter_mut().zip([30.0, 20.0, 10.0]) {
            (run.prompt_ms, run.decode_ms) = (ms * 100.0, ms * 100.0);
        }
        let all: Vec<Vec<i32>> = runs.iter().map(|r| r.tokens.clone()).collect();

        let row = TaskRuns::new(runs.clone(), true).unwrap().row("t", 32);
        assert_eq!(row["tokens"], json!(all[0]));
        assert_eq!(row["tokens_runs"], json!(all));
        assert_eq!(row["wall_s"], 6.0);
        assert_eq!(row["prefill_tps"], 10.7);
        assert_eq!(row["decode_tps"], 7.5);

        // Greedy runs all have the same tokens, and the fastest one counts.
        let row = TaskRuns::new(runs, false).unwrap().row("t", 32);
        assert_eq!(row["wall_s"], 2.0);
        assert_eq!(row["decode_tps"], 15.0);
        assert!(row.get("tokens_runs").is_none());
    }

    #[test]
    fn sampling_is_refused_for_the_agent_suite() {
        let defaults = SamplingDefaults {
            temperature: Some(0.6),
            top_p: Some(0.95),
            top_k: Some(20),
        };
        for suite in ["agent", "session", "long"] {
            let err = bench_sampling(suite, defaults).expect_err(suite);
            assert!(err.to_string().contains("`coding` and `edit`"), "{err}");
        }
        for suite in ["coding", "edit"] {
            bench_sampling(suite, defaults).expect(suite);
        }
        let err = bench_sampling("coding", SamplingDefaults::default()).expect_err("no defaults");
        assert!(err.to_string().contains("general.sampling"), "{err}");
        let greedy = SamplingDefaults {
            top_k: Some(1),
            ..defaults
        };
        let err = bench_sampling("coding", greedy).expect_err("greedy");
        assert!(err.to_string().contains("greedy"), "{err}");
    }

    #[test]
    fn edit_suite_has_two_tasks_without_thinking() {
        let (edit, kwargs) = prompt_suite("edit").expect("edit");
        let names: Vec<&str> = edit.tasks.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["refactor", "add comments"]);
        assert_eq!(edit.n_gen, 512);
        assert_eq!(kwargs, json!({"enable_thinking": false}));
        let (coding, kwargs) = prompt_suite("coding").expect("coding");
        assert_eq!((coding.tasks.len(), coding.n_gen), (6, 256));
        assert_eq!(kwargs, json!({}));
    }

    #[test]
    fn a_prompt_cut_to_length_keeps_the_end_of_the_template() {
        // 1 2 opens the user's message and 8 9 closes it.
        let empty = [1, 2, 8, 9];
        let full = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let suffix = template_end(&empty, &full, 6);
        assert_eq!(suffix, 2);
        assert_eq!(cut_prompt(&full, suffix, 6).unwrap(), [1, 2, 3, 4, 8, 9]);
        assert_eq!(cut_prompt(&full, suffix, 9).unwrap(), full);
        let err = cut_prompt(&full, suffix, 10).expect_err("too short");
        assert!(err.to_string().contains("9 tokens"), "{err}");
        assert!(err.to_string().contains("needs 10"), "{err}");
    }

    /// A reply may quote the text it was asked about.
    #[test]
    fn results_of_a_text_of_ones_own_name_the_file_and_hold_none_of_it() {
        let doc = |tokens: [i32; 3]| {
            let mut doc = json!({
                "turns": [{"name": "first_6k", "tokens": tokens, "new_prompt_tokens": 3}],
                "tasks": [{"name": "long", "tokens": [1]}],
            });
            hide_text(&mut doc, Path::new("somewhere/private/notes.txt"));
            doc
        };
        let (a, b) = (doc([4, 5, 6]), doc([4, 5, 7]));
        assert_eq!(a["text"], "notes.txt");
        assert!(!a.to_string().contains("private"), "{a}");
        // Two builds can still be compared.
        assert!(
            a["turns"][0]["tokens"]
                .as_str()
                .is_some_and(|h| h.len() == 64)
        );
        assert!(a["tasks"][0]["tokens"].is_string());
        assert_eq!(
            a["turns"][0]["tokens"],
            doc([4, 5, 6])["turns"][0]["tokens"]
        );
        assert_ne!(a["turns"][0]["tokens"], b["turns"][0]["tokens"]);
        assert_eq!(a["turns"][0]["new_prompt_tokens"], 3);
    }

    #[test]
    fn long_suite_reports_prefill_and_decode_on_toy_engine() {
        let mut eng = toy_engine(256);
        let prompt: Vec<i32> = (0..128).map(|i| (i * 7 + 3) % 29).collect();
        let rep = run_long_suite(&mut eng, &prompt, 8, 2).expect("long suite");
        assert_eq!(rep.task["prompt_tokens"], 128);
        assert_eq!(rep.task["decode_tps_runs"].as_array().unwrap().len(), 2);
        assert!(rep.decode_tps > 0.0);
    }
}
