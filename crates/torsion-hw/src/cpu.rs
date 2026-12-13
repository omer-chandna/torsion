//! CPU detection.

use crate::profile::CpuInfo;
use sysinfo::System;

pub fn detect_cpu() -> CpuInfo {
    let mut sys = System::new();
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());
    let logical = sys
        .cpus()
        .len()
        .max(std::thread::available_parallelism().map_or(1, |n| n.get()))
        .max(1) as u32;
    let physical = (sys.physical_core_count().unwrap_or(logical as usize) as u32).clamp(1, logical);
    let brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|b| !b.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    let (vendor, features) = arch_info();
    CpuInfo {
        vendor,
        brand,
        physical_cores: physical,
        logical_cores: logical,
        features,
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn arch_info() -> (String, Vec<String>) {
    let cpuid = raw_cpuid::CpuId::new();
    let vendor = cpuid
        .get_vendor_info()
        .map(|v| v.as_str().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let mut f: Vec<&str> = Vec::new();
    let base = cpuid.get_feature_info();
    let ext = cpuid.get_extended_feature_info();
    let checks = [
        ("avx2", ext.as_ref().is_some_and(|e| e.has_avx2())),
        ("fma", base.as_ref().is_some_and(|i| i.has_fma())),
        ("f16c", base.as_ref().is_some_and(|i| i.has_f16c())),
        ("avx512f", ext.as_ref().is_some_and(|e| e.has_avx512f())),
        ("avx512bw", ext.as_ref().is_some_and(|e| e.has_avx512bw())),
        ("avx512vl", ext.as_ref().is_some_and(|e| e.has_avx512vl())),
        (
            "avx512_vnni",
            ext.as_ref().is_some_and(|e| e.has_avx512vnni()),
        ),
        (
            "avx512_bf16",
            ext.as_ref().is_some_and(|e| e.has_avx512_bf16()),
        ),
        ("amx_int8", ext.as_ref().is_some_and(|e| e.has_amx_int8())),
    ];
    for (name, present) in checks {
        if present {
            f.push(name);
        }
    }
    (vendor, f.into_iter().map(String::from).collect())
}

#[cfg(target_arch = "aarch64")]
fn arch_info() -> (String, Vec<String>) {
    let mut f = Vec::new();
    if std::arch::is_aarch64_feature_detected!("neon") {
        f.push("neon".to_string());
    }
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        f.push("dotprod".to_string());
    }
    ("arm".to_string(), f)
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
fn arch_info() -> (String, Vec<String>) {
    ("unknown".to_string(), Vec::new())
}
