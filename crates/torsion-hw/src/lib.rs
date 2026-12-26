//! Hardware detection: CPU, RAM and NVIDIA GPUs (driver only, no CUDA toolkit).

mod cache;
mod cpu;
mod measure;
mod memory;
mod nvidia;
mod profile;

pub use cache::{Measured, fingerprint, load_cached, load_or_measure, write_atomic};
pub use measure::{
    DiskMeasurement, GpuMeasurement, MeasureOptions, Measurements, measure_disk, measure_gpu,
    measure_ram,
};
pub use nvidia::DriverNvidia;
pub use profile::{CpuInfo, GpuBackend, GpuInfo, HardwareProfile, HwError, NvidiaApi, RamInfo};

/// Detects this machine using the installed NVIDIA driver, if any.
pub fn detect() -> HardwareProfile {
    detect_with(&DriverNvidia)
}

/// Detects this machine using the given NVIDIA backend.
pub fn detect_with(nv: &dyn NvidiaApi) -> HardwareProfile {
    let mut notes = Vec::new();
    let mut gpus = Vec::new();
    match nv.devices() {
        Ok(devices) => {
            for device in devices {
                match device {
                    Ok(g) => gpus.push(g),
                    Err(e) => notes.push(format!("NVIDIA GPU skipped: {e}")),
                }
            }
            if gpus.is_empty() && notes.is_empty() {
                notes.push("no NVIDIA GPU found".to_string());
            }
        }
        Err(HwError::DriverNotFound) => notes.push("NVIDIA driver not found".to_string()),
        Err(e) => notes.push(format!("NVIDIA GPU detection failed: {e}")),
    }
    HardwareProfile {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu: cpu::detect_cpu(),
        ram: memory::detect_ram(),
        gpus,
        notes,
        measured: None,
    }
}
