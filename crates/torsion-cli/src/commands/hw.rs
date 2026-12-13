use crate::{commands, paths};
use anyhow::{Result, bail};
use clap::Parser;
use torsion_hw::{GpuInfo, HardwareProfile, MeasureOptions, Measurements};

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

/// Measured pinned host-to-GPU copy speed for `g`, if it was benchmarked.
fn measured_h2d(p: &HardwareProfile, g: &GpuInfo) -> Option<f64> {
    p.measured
        .as_ref()?
        .gpus
        .iter()
        .find(|m| m.index == g.index)
        .map(|m| m.h2d_pinned_bytes_per_s)
}

/// Warning when the measured copy speed is under half of the link's peak.
fn link_warning(g: &GpuInfo, h2d: f64) -> Option<String> {
    let peak = g.pcie_bandwidth()?;
    (h2d < 0.5 * peak).then(|| {
        format!(
            "GPU {}: measured host\u{2192}GPU copy {} is well below this PCIe link's {} \u{2014} the card may be in a chipset-connected slot, sharing lanes with an M.2 drive, or limited by a BIOS PCIe setting.",
            g.index,
            gb_s(h2d),
            gb_s(peak)
        )
    })
}

fn print_gpu(g: &GpuInfo, h2d: Option<f64>) {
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
        if let Some(h) = h2d {
            line.push_str(&format!(" (measured host\u{2192}GPU {})", gb_s(h)));
        }
    }
    line.push_str(&format!(", driver {}", g.driver_version));
    println!("{line}");
}

fn print_measurements(m: &Measurements) {
    println!("Measured:");
    println!("  RAM copy: {}", gb_s(m.ram_copy_bytes_per_s));
    match &m.disk {
        Some(d) => {
            println!(
                "  Disk: {} sequential, {} random ({})",
                gb_s(d.seq_read_bytes_per_s),
                gb_s(d.rand_read_bytes_per_s),
                d.path.display()
            );
            if !d.direct {
                println!("        (buffered read, page cache may inflate this)");
            }
        }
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
        print_gpu(g, measured_h2d(p, g));
    }
    for n in &p.notes {
        println!("Note: {n}");
    }
    for g in &p.gpus {
        if let Some(w) = measured_h2d(p, g).and_then(|h| link_warning(g, h)) {
            println!("Note: {w}");
        }
    }
    match &p.measured {
        Some(m) => print_measurements(m),
        None => println!("Not measured yet; run `torsion hw --measure`."),
    }
}

pub fn run(args: Args) -> Result<()> {
    // Hardware needs only the models folder from the config, so a broken
    // config file is a warning here, not an error.
    let cfg = commands::load_config().unwrap_or_else(|e| {
        eprintln!("warning: {e:#}; using the default models folder");
        Default::default()
    });
    let models_dir = commands::models_dir(&cfg);
    let (mut profile, fixture) = commands::load_profile(&models_dir)?;
    if args.measure {
        if fixture {
            bail!("--measure cannot be combined with TORSION_HW_PROFILE");
        }
        let m = torsion_hw::load_or_measure(
            &paths::hw_cache_path(),
            &profile,
            &models_dir,
            true,
            &MeasureOptions::default(),
        )?;
        if let Some(w) = &m.cache_warning {
            eprintln!("warning: {w}");
        }
        profile.measured = Some(m.measurements);
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&profile)?);
    } else {
        print_profile(&profile);
    }
    Ok(())
}
