use crate::commands::models;
use crate::config::{check_quant, parse_ctx, parse_fit, parse_speed};
use crate::model_source::Engines;
use crate::{commands, config::Config, paths, table};
use anyhow::Result;
use clap::Parser;
use std::collections::HashMap;
use torsion_catalog::{Budget, Catalog, Filters, Recommendation, recommend};
use torsion_hw::HardwareProfile;
use torsion_tune::cache;

#[derive(Parser)]
pub struct Args {
    /// Quant to show (`q6_k`, `any`, ...).
    #[arg(long)]
    quant: Option<String>,
    /// Lowest quant to include.
    #[arg(long)]
    min_quant: Option<String>,
    /// Highest quant to include.
    #[arg(long)]
    max_quant: Option<String>,
    /// Fit classes to show: gpu, gpu+ram, gpu+ram+ssd or any.
    #[arg(long)]
    fit: Option<String>,
    /// Minimum estimated tokens per second.
    #[arg(long, value_parser = parse_speed, allow_negative_numbers = true)]
    min_speed: Option<f64>,
    /// Only this model family.
    #[arg(long)]
    family: Option<String>,
    /// Only this license.
    #[arg(long)]
    license: Option<String>,
    /// Minimum context: a number, `128K` or `1M`; rows that don't fit have no context and are
    /// hidden by this filter.
    #[arg(long)]
    min_ctx: Option<String>,
    /// Print JSON instead of a table.
    #[arg(long)]
    json: bool,
}

fn filters(args: &Args, cfg: &Config) -> Result<Filters> {
    let quant = args.quant.as_deref().unwrap_or(&cfg.recommend.quant);
    let min_quant = args.min_quant.as_ref().or(cfg.recommend.min_quant.as_ref());
    let max_quant = args.max_quant.as_ref().or(cfg.recommend.max_quant.as_ref());
    for q in [
        Some(quant),
        min_quant.map(String::as_str),
        max_quant.map(String::as_str),
    ]
    .into_iter()
    .flatten()
    {
        check_quant(q)?;
    }
    let fit = args.fit.as_ref().or(cfg.recommend.fit.as_ref());
    let min_ctx = args.min_ctx.as_ref().or(cfg.recommend.min_ctx.as_ref());
    // `any` as a bound would be an unknown rank, so it means no bound.
    let bound = |q: Option<&String>| q.filter(|q| !q.trim().eq_ignore_ascii_case("any")).cloned();
    Ok(Filters {
        quant: (!quant.trim().eq_ignore_ascii_case("any")).then(|| quant.to_string()),
        min_quant: bound(min_quant),
        max_quant: bound(max_quant),
        fit: fit.map(|f| parse_fit(f)).transpose()?.unwrap_or_default(),
        min_speed: args.min_speed.or(cfg.recommend.min_speed),
        family: args.family.clone().or_else(|| cfg.recommend.family.clone()),
        license: args
            .license
            .clone()
            .or_else(|| cfg.recommend.license.clone()),
        min_ctx: min_ctx.map(|c| parse_ctx(c)).transpose()?,
    })
}

/// Decode speeds `torsion tune` has measured on this machine, by catalog model and quant.
fn measured(
    cfg: &Config,
    catalog: &Catalog,
    profile: &HardwareProfile,
) -> HashMap<(String, String), f64> {
    let dir = paths::tune_dir();
    // Looking for models takes about a second, so only if anything has been tuned.
    if !std::fs::read_dir(&dir).is_ok_and(|mut d| d.next().is_some()) {
        return HashMap::new();
    }
    let engines = Engines::load();
    let mut speeds = HashMap::new();
    for m in models::discover_local(cfg) {
        let Some((model, quant)) = models::catalog_match(&m, catalog) else {
            continue;
        };
        let Ok(engine) = engines.for_architecture(&m.architecture) else {
            continue;
        };
        match cache::find(&dir, &m.path, &engine, &|| profile.clone()) {
            Ok(Some(t)) => {
                speeds.insert((model.id.clone(), quant.name.clone()), t.decode_tok_s);
            }
            Ok(None) => {}
            Err(why) => eprintln!("warning: {why}"),
        }
    }
    speeds
}

/// A measured speed as it is, an estimate marked as one.
fn speed(measured: Option<f64>, estimated: Option<f64>) -> String {
    match (measured, estimated) {
        (Some(s), _) => format!("{s:.1} tok/s"),
        (None, Some(s)) => format!("~{s:.0} tok/s*"),
        (None, None) => "-".to_string(),
    }
}

pub fn run(args: Args) -> Result<()> {
    let cfg = commands::load_config()?;
    let filters = filters(&args, &cfg)?;
    let (profile, _) = commands::load_profile(&commands::models_dir(&cfg))?;
    let catalog = commands::load_catalog()?;
    let budget = Budget::from_profile(&profile, cfg.ram_safety_bytes());
    let rows = recommend(&catalog, &budget, &filters);

    const NO_GPU: &str =
        "No NVIDIA GPU detected (see `torsion hw`); v1 engines need an NVIDIA GPU.";
    if profile.gpus.is_empty() {
        if args.json {
            eprintln!("{NO_GPU}");
        } else {
            println!("{NO_GPU}");
        }
    }
    let speeds = measured(&cfg, &catalog, &profile);
    let measured = |r: &Recommendation| {
        let key = (r.model_id.clone(), r.quant_name.clone());
        speeds.get(&key).copied()
    };
    if args.json {
        let rows = rows
            .iter()
            .map(|r| {
                let mut v = serde_json::to_value(r)?;
                v["measured_tok_s"] = measured(r).into();
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?;
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    if rows.is_empty() {
        println!("No models match these filters. Try --fit any or --quant any.");
        return Ok(());
    }
    let cells: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            vec![
                r.model_id.clone(),
                r.quant_name.clone(),
                table::size_g(r.size_bytes),
                r.fit.to_string(),
                speed(measured(r), r.est_tok_s),
                table::context(r.context),
                match profile.gpus.first() {
                    Some(g) => format!("{}/{}", r.engine, g.backend.as_str()),
                    None => r.engine.clone(),
                },
            ]
        })
        .collect();
    print!(
        "{}",
        table::render(
            &[
                "MODEL",
                "QUANT",
                "SIZE",
                "FIT",
                "EST. SPEED",
                "CONTEXT",
                "ENGINE"
            ],
            &cells
        )
    );
    println!("* estimate; replaced by measured numbers after `torsion tune`");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::speed;

    #[test]
    fn a_measured_speed_replaces_the_estimate() {
        assert_eq!(speed(Some(43.42), Some(31.0)), "43.4 tok/s");
        assert_eq!(speed(None, Some(31.4)), "~31 tok/s*");
        assert_eq!(speed(None, None), "-");
    }
}
