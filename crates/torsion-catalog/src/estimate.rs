//! Simplified placement and speed preview (replaced by the M3 planner and
//! measured numbers).
//!
//! Pinned rules:
//! - Budget: VRAM is the first GPU's free VRAM, else total minus 600 MiB, and
//!   0 with no GPU. RAM is available minus the safety margin, saturating at 0.
//!   `gpu_bw` is 0.8 x theoretical bandwidth, `ram_bw` is 0.7 x measured RAM
//!   copy (else 40e9), `ssd_bw` is measured sequential read (else 3e9).
//! - Scratch reserve is 768 MiB; `kv(c) = c * kv_bytes_per_token_fp16`.
//!   Placement and estimate use a 32768-token context. Dense weights must fit:
//!   `dense + 768 MiB + kv(32768) <= vram`, else `DoesntFit`.
//! - Context is the largest power of two `c` in `[32768, max_context]` with
//!   `dense + 768 MiB + kv(c) + min(1 GiB, expert_bytes) <= vram`.
//! - Experts fill VRAM first, then RAM, the rest goes to SSD (exclusive
//!   tiers). Table bytes do not affect fit.
//! - Free disk space does not affect fit: spec section 6.4 defines
//!   `doesn't fit` by placement alone, and SSD streaming reads the GGUF in
//!   place. `Budget::disk_free_bytes` is carried for callers (`pull` refuses
//!   a download that lacks space) but is not read by `plan_preview`.
//! - Decode estimate: `epb = expert_bytes * experts_per_token / experts`;
//!   `t = dense/gpu_bw + epb * (vram_share/gpu_bw + ram_share/ram_bw +
//!   ssd_share/ssd_bw)`; `tok/s = 1/t`. This is an estimate, not a benchmark.
//!
//! All byte arithmetic saturates.

use crate::{CatalogModel, CatalogQuant};
use serde::{Deserialize, Serialize};
use std::fmt;
use torsion_hw::HardwareProfile;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const SCRATCH: u64 = 768 * MIB;
const BASE_CTX: u64 = 32_768;

/// Where a model can live, ordered from best to worst.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FitClass {
    #[serde(rename = "gpu")]
    Gpu,
    #[serde(rename = "gpu+ram")]
    GpuRam,
    #[serde(rename = "gpu+ram+ssd")]
    GpuRamSsd,
    #[serde(rename = "doesn't fit")]
    DoesntFit,
}

impl fmt::Display for FitClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            FitClass::Gpu => "gpu",
            FitClass::GpuRam => "gpu+ram",
            FitClass::GpuRamSsd => "gpu+ram+ssd",
            FitClass::DoesntFit => "doesn't fit",
        })
    }
}

/// Resources available on this machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Budget {
    /// Free VRAM of the first GPU, in bytes (0 with no GPU).
    pub vram_bytes: u64,
    /// Available RAM minus the safety margin, in bytes.
    pub ram_bytes: u64,
    /// Effective GPU memory bandwidth in bytes per second (0 with no GPU).
    pub gpu_bw: f64,
    /// Effective RAM copy bandwidth in bytes per second.
    pub ram_bw: f64,
    /// Sequential SSD read bandwidth in bytes per second.
    pub ssd_bw: f64,
}

impl Budget {
    pub fn from_profile(p: &HardwareProfile, ram_safety_bytes: u64) -> Self {
        let gpu = p.gpus.first();
        let vram_bytes = gpu.map_or(0, |g| {
            g.vram_free_bytes
                .unwrap_or_else(|| g.vram_total_bytes.saturating_sub(600 * MIB))
        });
        let gpu_bw = gpu.map_or(0.0, |g| 0.8 * g.theoretical_bandwidth());
        let m = p.measured.as_ref();
        let ram_bw = m
            .map(|m| m.ram_copy_bytes_per_s)
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(40e9, |v| 0.7 * v);
        let ssd_bw = m
            .and_then(|m| m.disk.as_ref())
            .map(|d| d.seq_read_bytes_per_s)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(3e9);
        Budget {
            vram_bytes,
            ram_bytes: p.ram.available_bytes.saturating_sub(ram_safety_bytes),
            gpu_bw,
            ram_bw,
            ssd_bw,
        }
    }
}

/// Expert bytes per tier.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Placement {
    /// Expert bytes held in VRAM.
    pub expert_vram: u64,
    /// Expert bytes held in RAM.
    pub expert_ram: u64,
    /// Expert bytes streamed from the SSD.
    pub expert_ssd: u64,
}

fn kv(m: &CatalogModel, ctx: u64) -> u64 {
    ctx.saturating_mul(m.kv_bytes_per_token_fp16)
}

/// Fit class, expert placement at 32K context, and the largest context
/// (power of two, at least 32K) that fits. Context is 0 for `DoesntFit`.
pub fn plan_preview(m: &CatalogModel, q: &CatalogQuant, b: &Budget) -> (FitClass, Placement, u64) {
    let w = &q.weights;
    let fixed = w.dense_bytes.saturating_add(SCRATCH);
    let need = fixed.saturating_add(kv(m, BASE_CTX));
    if need > b.vram_bytes {
        return (FitClass::DoesntFit, Placement::default(), 0);
    }
    let expert_vram = w.expert_bytes.min(b.vram_bytes - need);
    let rest = w.expert_bytes - expert_vram;
    let expert_ram = rest.min(b.ram_bytes);
    let expert_ssd = rest - expert_ram;
    let placement = Placement {
        expert_vram,
        expert_ram,
        expert_ssd,
    };
    let fit = if expert_ram == 0 && expert_ssd == 0 {
        FitClass::Gpu
    } else if expert_ssd == 0 {
        FitClass::GpuRam
    } else {
        FitClass::GpuRamSsd
    };
    let headroom = w.expert_bytes.min(GIB);
    let fits = |c: u64| fixed.saturating_add(kv(m, c)).saturating_add(headroom) <= b.vram_bytes;
    let mut ctx = BASE_CTX;
    while ctx.saturating_mul(2) <= m.max_context && fits(ctx * 2) {
        ctx *= 2;
    }
    (fit, placement, ctx)
}

/// Estimated plain-decode tokens per second for a placement.
pub fn estimate_tok_s(m: &CatalogModel, q: &CatalogQuant, p: &Placement, b: &Budget) -> f64 {
    let w = &q.weights;
    let div = |bytes: f64, bw: f64| if bytes <= 0.0 { 0.0 } else { bytes / bw };
    let mut t = div(w.dense_bytes as f64, b.gpu_bw);
    if w.expert_bytes > 0 && m.experts > 0 {
        let eb = w.expert_bytes as f64;
        let epb = eb * m.experts_per_token as f64 / m.experts as f64;
        t += div(epb * p.expert_vram as f64 / eb, b.gpu_bw)
            + div(epb * p.expert_ram as f64 / eb, b.ram_bw)
            + div(epb * p.expert_ssd as f64 / eb, b.ssd_bw);
    }
    if t.is_finite() && t > 0.0 {
        1.0 / t
    } else {
        0.0
    }
}
