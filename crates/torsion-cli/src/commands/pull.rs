use crate::commands;
use anyhow::{Result, bail};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use torsion_fetch::{Downloader, HfFile, Progress};

#[derive(Parser)]
pub struct Args {
    /// `<model>:<quant>`, e.g. `qwen4-35b-a3b:q6_k`.
    spec: String,
}

pub fn run(args: Args) -> Result<()> {
    let cfg = commands::load_config()?;
    let catalog = commands::load_catalog()?;
    let Some((_, quant)) = catalog.find(&args.spec) else {
        if let Some((id, quant)) = args.spec.split_once(':')
            && let Some(m) = catalog
                .models
                .iter()
                .find(|m| m.id.eq_ignore_ascii_case(id.trim()))
        {
            let labels: Vec<&str> = m.quants.iter().map(|q| q.label.as_str()).collect();
            bail!(
                "model '{}' has no quant '{}'; available: {}",
                m.id,
                quant.trim(),
                labels.join(", ")
            );
        }
        let known: Vec<String> = catalog
            .models
            .iter()
            .map(|m| {
                let quants: Vec<&str> = m.quants.iter().map(|q| q.name.as_str()).collect();
                format!("{}:<{}>", m.id, quants.join("|"))
            })
            .collect();
        bail!(
            "unknown model '{}'; use <model>:<quant>. Available: {}",
            args.spec,
            known.join(", ")
        );
    };

    let dest = commands::models_dir(&cfg);
    let downloader = Downloader::new()?;
    let style = ProgressStyle::with_template(
        "{msg:40!} [{bar:30}] {bytes}/{total_bytes} {bytes_per_sec} eta {eta}",
    )?
    .progress_chars("=> ");
    let files: Vec<HfFile> = quant
        .files
        .iter()
        .map(|f| HfFile {
            repo: quant.repo.clone(),
            revision: quant.revision.clone(),
            path: f.path.clone(),
            size: f.size,
            sha256: f.sha256.clone(),
        })
        .collect();
    // One check for the whole quant, so a late shard cannot fail after hours.
    downloader.check_space(&files, &dest)?;
    let mut done = Vec::new();
    for f in &files {
        let bar = ProgressBar::new(f.size).with_style(style.clone());
        let name = f.path.rsplit('/').next().unwrap_or(&f.path).to_string();
        bar.set_message(name.clone());
        let result = downloader.download(f, &dest, &mut |p| match p {
            Progress::Started {
                total,
                resumed_from,
            } => {
                bar.set_message(name.clone());
                bar.set_length(total);
                bar.set_position(resumed_from);
            }
            Progress::Advanced { bytes } => bar.inc(bytes),
            Progress::Rehashing { done, total } => {
                bar.set_message("checking partial download");
                bar.set_length(total);
                bar.set_position(done);
            }
            Progress::Verifying => bar.set_message("verifying"),
            Progress::Done => {}
        });
        match result {
            Ok(path) => {
                bar.finish_and_clear();
                done.push(path);
            }
            Err(e) => {
                bar.abandon();
                return Err(e.into());
            }
        }
    }
    for p in done {
        println!("{}", p.display());
    }
    Ok(())
}
