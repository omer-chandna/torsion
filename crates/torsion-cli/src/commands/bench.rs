use crate::commands;
use crate::model_source::CliModelSource;
use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use std::ops::ControlFlow;
use std::path::PathBuf;
use torsion_gguf::GgufFile;
use torsion_runtime::{GenOutput, GenRequest, generate};
use torsion_server::placement::place;
use torsion_server::{ModelSource, ServeError};
use torsion_sys::engine::Engine;
use torsion_tokenizer::{ChatTemplate, Tokenizer};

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
    let spec = source.resolve(&args.model).map_err(|e| match e {
        ServeError::Load(m) | ServeError::Unusable(_, m) => anyhow::anyhow!(m),
        other => anyhow::anyhow!(other),
    })?;
    // Only the `coding` suite exists; clap has already refused anything else.
    let suite: Suite = serde_json::from_str(CODING_PROMPTS).context("the embedded prompt suite")?;

    let gguf = GgufFile::open(&spec.gguf).with_context(|| spec.gguf.display().to_string())?;
    let tok = Tokenizer::from_gguf(&gguf).context("tokenizer")?;
    let template = ChatTemplate::from_gguf(&gguf).context("chat template")?;
    drop(gguf);
    let prompts: Vec<Vec<i32>> = suite
        .tasks
        .iter()
        .map(|t| {
            let text = template
                .render(&t.messages, None, &serde_json::json!({}))
                .with_context(|| format!("rendering task `{}`", t.name))?;
            Ok(tok.encode(&text))
        })
        .collect::<Result<_>>()?;

    // A model with routed experts gets a placement (VRAM cache, RAM tier, file tier); the others
    // are created as before.
    let placed = place(
        &spec.engine,
        &spec.gguf,
        &torsion_hw::detect,
        args.ctx,
        &[],
        args.ram_budget,
        ram_safety,
    )
    .map_err(|e| anyhow::anyhow!("cannot load `{}`: {e}", spec.name))?;
    let mut engine = match &placed {
        None => spec.engine.create(&spec.gguf, args.ctx, &[]),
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
