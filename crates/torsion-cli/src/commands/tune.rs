use crate::model_source::CliModelSource;
use crate::{commands, paths};
use anyhow::{Context, Result, bail};
use clap::Parser;
use std::time::Duration;
use torsion_server::placement::{PlaceRequest, place};
use torsion_tune::cache::{self, Key, ModelId, Tuned};
use torsion_tune::sweep::{Clock, LiveRig, Sweep, WallClock, candidates, has_settings};

/// Find the fastest settings for a model on this machine.
///
/// Decodes a few prompts with the engine's default settings and with others, and keeps what is reliably
/// faster for `torsion serve` and `torsion bench`, with how often each expert was used. The settings only
/// change the speed, never the output. Nothing is stored before the end: Ctrl+C leaves an earlier result.
#[derive(Parser)]
pub struct Args {
    /// A name from `torsion models`, a catalog id of a downloaded model, or the absolute path of a
    /// `.gguf` file.
    model: String,
    /// Take about 30 seconds and not up to 3 minutes: one prompt, and only the most promising settings.
    #[arg(long)]
    quick: bool,
    /// Measure again although there is a result for this model, machine and version.
    #[arg(long)]
    force: bool,
}

/// How much to measure.
struct Effort {
    until: Duration,
    prompts: usize,
    n_gen: usize,
    confirm_rounds: usize,
}

pub fn run(args: Args) -> Result<()> {
    let clock = WallClock::start();
    let cfg = commands::load_config()?;
    let (ctx, ram_safety) = (cfg.serve_ctx() as usize, cfg.ram_safety_bytes());
    let source = CliModelSource::from_config(cfg, commands::load_catalog()?);
    let spec = commands::resolve(&source, &args.model)?;
    let tunables = spec.engine.tunables();
    if !has_settings(&tunables) {
        println!(
            "Nothing to tune: engine `{}`, which runs `{}`, has no settings that depend on the machine.",
            spec.engine.name(),
            spec.name
        );
        return Ok(());
    }

    let hw = torsion_hw::detect();
    let id = ModelId::read(&spec.gguf).map_err(anyhow::Error::msg)?;
    let key = Key::new(&id, &spec.engine, &hw);
    let dir = paths::tune_dir();
    if !args.force {
        match cache::load(&dir, &key, &tunables, id.experts) {
            Ok(Some(t)) => {
                println!(
                    "Already tuned: {} ({:.1} tok/s measured). Measure again with --force.",
                    t.settings(),
                    t.decode_tok_s
                );
                return Ok(());
            }
            Ok(None) => {}
            Err(why) => eprintln!("warning: {why}"),
        }
    }

    let calibration = torsion_tune::calibration();
    let effort = if args.quick {
        Effort {
            // Only a setting that was faster takes it that far: to be confirmed. Otherwise 30 s.
            until: Duration::from_secs(45),
            prompts: 1,
            n_gen: calibration.n_gen / 2,
            confirm_rounds: 1,
        }
    } else {
        Effort {
            until: Duration::from_secs(175),
            prompts: calibration.prompts.len(),
            n_gen: calibration.n_gen,
            confirm_rounds: 2,
        }
    };
    let prompts = commands::encode(
        &spec.gguf,
        calibration
            .prompts
            .iter()
            .take(effort.prompts)
            .map(|p| (p.name.as_str(), p.messages.as_slice())),
    )?;
    let placed = place(
        &spec.engine,
        &spec.gguf,
        &|| hw.clone(),
        &PlaceRequest {
            ctx,
            ram_safety,
            ..PlaceRequest::default()
        },
    )
    .map_err(|e| anyhow::anyhow!("cannot load `{}`: {e}", spec.name))?;
    let Some(placed) = placed else {
        bail!("`{}` has no experts to place", spec.name);
    };
    eprintln!("placement: {}", placed.plan);
    for n in &placed.plan.notes {
        eprintln!("note: {n}");
    }
    let say = |line: &str| eprintln!("[{:3.0} s] {line}", clock.now().as_secs_f64());
    let all_in_vram = placed.plan.all_in_vram();
    if all_in_vram {
        say(
            "every expert fits in VRAM, where no setting makes a difference: measuring the defaults only",
        );
    }
    let create = |values: &[i32]| {
        spec.engine.create_with(
            &spec.gguf,
            placed.plan.ctx as usize,
            values,
            Some(&placed.placement),
            Some(placed.io.clone()),
        )
    };
    let mut rig = LiveRig::new(create, say);
    let sweep = Sweep {
        candidates: candidates(&tunables, hw.cpu.physical_cores, all_in_vram),
        defaults: placed.tunables.clone(),
        tunables,
        prompts,
        n_gen: effort.n_gen,
        confirm_rounds: effort.confirm_rounds,
        until: effort.until,
    };
    let found = sweep
        .run(&mut rig, &clock, &mut |line| say(line))
        .with_context(|| format!("cannot tune `{}`", spec.name))?;
    drop(rig);

    let tuned = Tuned {
        key,
        tunables: found.tunables.clone(),
        expert_uses: found.expert_uses.clone(),
        decode_tok_s: found.decode_tok_s,
        created: cache::now_unix(),
    };
    let path = cache::save(&dir, &tuned)
        .with_context(|| format!("cannot store the result in {}", dir.display()))?;

    println!("{:<22} {:>8}", "SETTING", "DECODE");
    println!(
        "{:<22} {:>8}  {:.1} tok/s",
        "the defaults", "-", found.default_tok_s
    );
    for row in &found.rows {
        println!("{row}");
    }
    if let Some(row) = &found.confirmation {
        println!("confirmed: {row}");
    }
    let noise = found.noise * 100.0;
    if all_in_vram {
        println!("Stored the defaults: with every expert in VRAM there is nothing to try.");
    } else if found.tunables.is_empty() {
        println!(
            "Nothing was reliably faster than the defaults (by 1 % and more than the noise, {noise:.1} %): they stay."
        );
    } else {
        println!(
            "Fastest: {}, {:.1} tok/s against {:.1} (noise {noise:.1} %).",
            tuned.settings(),
            found.decode_tok_s,
            found.default_tok_s
        );
    }
    println!(
        "Took {:.0} s. Stored for `torsion serve` and `torsion bench`: {}\n\
         A `torsion serve` that is running uses it when it next loads the model.",
        clock.now().as_secs_f64(),
        path.display()
    );
    Ok(())
}
