use crate::model_source::CliModelSource;
use crate::{commands, paths};
use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::cell::OnceCell;
use std::ops::ControlFlow;
use std::path::PathBuf;
use torsion_runtime::{GenOutput, GenRequest, generate};
use torsion_server::placement::{PlaceRequest, place};
use torsion_server::settings::{ram_margin, settings};
use torsion_sys::engine::{Engine, Tunable};

/// The six coding prompts, as `bench/llama_baseline.py` and qwen-coder-kernel's
/// `decode_bench.py` use them.
const CODING_PROMPTS: &str = include_str!("../../../../bench/data/coding_prompts.json");

/// The context the speed baseline ran at (`decode_bench.py --ctx 32768`).
const CTX: usize = 32768;
/// Prompt tokens of the warm-up run before each task, and the tokens it generates.
const WARMUP_PROMPT: usize = 64;
const WARMUP_NEW: usize = 8;

/// Measure decode speed on a model with the coding prompt suite.
#[derive(Parser)]
pub struct Args {
    /// A name from `torsion models`, a catalog id of a downloaded model, or the absolute path of a
    /// `.gguf` file.
    model: String,
    /// The prompt suite.
    #[arg(long, default_value = "coding", value_parser = ["coding"])]
    suite: String,
    /// Runs per prompt; the best decode speed counts.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..))]
    reps: u32,
    /// Write the results (per task speed and generated tokens) to this JSON file.
    #[arg(long)]
    output: Option<PathBuf>,
    /// RAM for the experts' RAM tier, in GB (models with routed experts), pinned and ordinary memory
    /// together. Default: the RAM available at load minus `memory.ram_safety_gb` and what the engine
    /// takes for itself. The tier gets less if it would leave less than that margin free.
    #[arg(long, value_name = "GB", value_parser = commands::parse_ram_budget)]
    ram_budget: Option<u64>,
    /// Context length in tokens (default: 32768).
    #[arg(long, default_value_t = CTX)]
    ctx: usize,
    /// Run with the engine's default settings, whatever `torsion tune` has found.
    #[arg(long)]
    untuned: bool,
    /// Set one of the engine's settings, over what `torsion tune` has found (repeatable), e.g.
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

/// Decode tok/s as qwen-coder-kernel reports it: the tokens after the first, over the decode time.
fn decode_tps(out: &GenOutput) -> f64 {
    (out.tokens.len() - 1) as f64 * 1000.0 / out.decode_ms
}

fn geomean(xs: &[f64]) -> f64 {
    (xs.iter().map(|x| x.ln()).sum::<f64>() / xs.len() as f64).exp()
}

fn round(x: f64, places: i32) -> f64 {
    let k = 10f64.powi(places);
    (x * k).round() / k
}

pub fn run(args: Args) -> Result<()> {
    let cfg = commands::load_config()?;
    let ram_safety = cfg.ram_safety_bytes();
    let catalog = commands::load_catalog()?;
    let source = CliModelSource::from_config(cfg, catalog);
    let spec = commands::resolve(&source, &args.model)?;
    // Only the `coding` suite exists; clap has already refused anything else.
    let suite: Suite = serde_json::from_str(CODING_PROMPTS).context("the embedded prompt suite")?;

    let prompts = commands::encode(
        &spec.gguf,
        suite
            .tasks
            .iter()
            .map(|t| (t.name.as_str(), t.messages.as_slice())),
    )?;

    let detected = OnceCell::new();
    let hw = || detected.get_or_init(torsion_hw::detect).clone();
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
            expert_uses: set.expert_uses.as_deref(),
        },
    )
    .map_err(|e| anyhow::anyhow!("cannot load `{}`: {e}", spec.name))?;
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
    let go = |e: &mut _, prompt: &[i32], max_new: usize| -> Result<GenOutput> {
        let req = GenRequest {
            prompt,
            max_new,
            stop: &[],
            reuse: None,
        };
        Ok(generate(e, &req, &mut |_| ControlFlow::Continue(()))?)
    };

    let mut rows = Vec::new();
    let mut best_tps = Vec::new();
    for (task, prompt) in suite.tasks.iter().zip(&prompts) {
        go(
            &mut engine,
            &prompt[..prompt.len().min(WARMUP_PROMPT)],
            WARMUP_NEW,
        )?;
        let mut runs = Vec::new();
        for _ in 0..args.reps {
            let out = go(&mut engine, prompt, suite.n_gen)?;
            if out.tokens.len() < 2 {
                bail!(
                    "task `{}` produced {} token(s); a speed needs at least 2",
                    task.name,
                    out.tokens.len()
                );
            }
            if let Some(first) = runs.first().map(|r: &GenOutput| &r.tokens)
                && *first != out.tokens
            {
                bail!(
                    "task `{}`: two runs of the same prompt generated different tokens",
                    task.name
                );
            }
            runs.push(out);
        }
        let best = runs
            .iter()
            .max_by(|a, b| decode_tps(a).total_cmp(&decode_tps(b)))
            .expect("at least one rep");
        let tps = decode_tps(best);
        let prefill_tps = prompt.len() as f64 * 1000.0 / best.prompt_ms;
        let wall_s = (best.prompt_ms + best.decode_ms) / 1000.0;
        println!(
            "{:12} {:5} tok | decode {:6.1} tok/s | prompt {:7.1} tok/s | wall {:5.1} s",
            task.name,
            prompt.len(),
            tps,
            prefill_tps,
            wall_s
        );
        rows.push(json!({
            "name": task.name,
            "prompt_tokens": prompt.len(),
            "decode_tps": round(tps, 2),
            "decode_tps_runs": runs.iter().map(|r| round(decode_tps(r), 2)).collect::<Vec<_>>(),
            "prefill_tps": round(prefill_tps, 1),
            "wall_s": round(wall_s, 1),
            "tokens": best.tokens,
        }));
        best_tps.push(tps);
    }
    let mean = geomean(&best_tps);
    println!("geometric mean decode: {mean:.1} tok/s");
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
    if let Some(path) = &args.output {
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
        });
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
