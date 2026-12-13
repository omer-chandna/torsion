use crate::{commands, paths};
use anyhow::{Result, bail};
use clap::Parser;
use std::time::Duration;
use torsion_hw::{GpuInfo, HardwareProfile, Measurements};

#[derive(Parser)]
pub struct Args {
    /// Run the disk, RAM and GPU benchmarks and cache the result.
    #[arg(long)]
    measure: bool,
    /// Print the profile as JSON.
    #[arg(long)]
    json: bool,
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

fn gb_s(bytes_per_s: f64) -> String {
    format!("{:.1} GB/s", bytes_per_s / 1e9)
}

fn pcie(g: &GpuInfo) -> Option<String> {
    let gen_ = g.pcie_gen?;
    Some(match g.pcie_width {
        Some(w) => format!("PCIe {gen_}.0 x{w}"),
        None => format!("PCIe {gen_}.0"),
    })
}

fn print_gpu(g: &GpuInfo) {
    let mut line = format!(
        "GPU {}: {}, compute {}.{}, {} VRAM",
        g.index,
        g.name,
        g.compute_capability.0,
        g.compute_capability.1,
        gb(g.vram_total_bytes)
    );
    if let Some(free) = g.vram_free_bytes {
        line.push_str(&format!(" ({} free)", gb(free)));
    }
    line.push_str(&format!(", {}", gb_s(g.theoretical_bandwidth())));
    if let Some(p) = pcie(g) {
        line.push_str(&format!(", {p}"));
    }
    line.push_str(&format!(", driver {}", g.driver_version));
    println!("{line}");
}

fn print_measurements(m: &Measurements) {
    println!("Measured:");
    println!("  RAM copy: {}", gb_s(m.ram_copy_bytes_per_s));
    match &m.disk {
        Some(d) => println!(
            "  Disk: {} sequential, {} random ({})",
            gb_s(d.seq_read_bytes_per_s),
            gb_s(d.rand_read_bytes_per_s),
            d.path.display()
        ),
        None => match &m.disk_error {
            Some(why) => println!("  Disk: not measured ({why})"),
            None => println!("  Disk: not measured"),
        },
    }
    for g in &m.gpus {
        println!(
            "  GPU {}: H2D pinned {}, D2D {}",
            g.index,
            gb_s(g.h2d_pinned_bytes_per_s),
            gb_s(g.d2d_bytes_per_s)
        );
    }
}

fn print_profile(p: &HardwareProfile) {
    println!("OS:  {} {}", p.os, p.arch);
    println!(
        "CPU: {} ({} cores, {} threads)",
        p.cpu.brand, p.cpu.physical_cores, p.cpu.logical_cores
    );
    if !p.cpu.features.is_empty() {
        println!("     features: {}", p.cpu.features.join(" "));
    }
    println!(
        "RAM: {} total, {} available",
        gb(p.ram.total_bytes),
        gb(p.ram.available_bytes)
    );
    if p.gpus.is_empty() {
        println!("GPU: none (No NVIDIA GPU or driver; GPU-bound models are not recommended)");
    }
    for g in &p.gpus {
        print_gpu(g);
    }
    for n in &p.notes {
        println!("Note: {n}");
    }
    match &p.measured {
        Some(m) => print_measurements(m),
        None => println!("Not measured yet; run `torsion hw --measure`."),
    }
}

pub fn run(args: Args) -> Result<()> {
    let (mut profile, fixture) = commands::load_profile()?;
    if args.measure {
        if fixture {
            bail!("--measure cannot be combined with TORSION_HW_PROFILE");
        }
        let cfg = commands::load_config()?;
        let m = torsion_hw::load_or_measure(
            &paths::hw_cache_path(),
            &profile,
            &commands::models_dir(&cfg),
            true,
            Duration::from_secs(2),
        )?;
        profile.measured = Some(m);
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&profile)?);
    } else {
        print_profile(&profile);
    }
    Ok(())
}
