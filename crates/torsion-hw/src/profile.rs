//! Serializable hardware profile types.

use serde::{Deserialize, Serialize};
use std::io;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu: CpuInfo,
    pub ram: RamInfo,
    pub gpus: Vec<GpuInfo>,
    #[serde(default)]
    pub notes: Vec<String>,
    /// Bandwidths measured on this machine; `None` until a benchmark has run.
    #[serde(default)]
    pub measured: Option<crate::measure::Measurements>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct CpuInfo {
    pub vendor: String,
    pub brand: String,
    pub physical_cores: u32,
    pub logical_cores: u32,
    pub features: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct RamInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBackend {
    Cuda,
}

impl GpuBackend {
    /// The lowercase name used in engine labels (`qwen4exp/cuda`).
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuBackend::Cuda => "cuda",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct GpuInfo {
    pub index: u32,
    pub backend: GpuBackend,
    pub name: String,
    pub compute_capability: (u32, u32),
    pub vram_total_bytes: u64,
    pub vram_free_bytes: Option<u64>,
    pub sm_count: u32,
    pub mem_bus_width_bits: u32,
    pub mem_clock_khz: u32,
    pub pcie_gen: Option<u32>,
    pub pcie_width: Option<u32>,
    pub driver_version: String,
}

impl GpuInfo {
    /// Peak memory bandwidth in bytes/s (double data rate).
    pub fn theoretical_bandwidth(&self) -> f64 {
        2.0 * self.mem_clock_khz as f64 * 1000.0 * self.mem_bus_width_bits as f64 / 8.0
    }

    /// Peak PCIe bandwidth in bytes/s, if generation and width are known.
    pub fn pcie_bandwidth(&self) -> Option<f64> {
        let per_lane_gb = match self.pcie_gen? {
            1 => 0.25,
            2 => 0.5,
            3 => 0.985,
            4 => 1.969,
            5 => 3.938,
            6 => 7.563,
            _ => return None,
        };
        Some(per_lane_gb * self.pcie_width? as f64 * 1e9)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum HwError {
    #[error("NVIDIA driver not found")]
    DriverNotFound,
    #[error("NVIDIA driver error: {0}")]
    Driver(String),
    #[error(transparent)]
    Io(#[from] io::Error),
}

pub trait NvidiaApi {
    /// Lists the NVIDIA devices. The outer error means the driver is unusable;
    /// an inner error is a single device that failed (its message names the
    /// device index) while the others are still listed.
    fn devices(&self) -> Result<Vec<Result<GpuInfo, HwError>>, HwError>;
}
