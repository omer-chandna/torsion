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
    // `is_x86_feature_detected!` combines cpuid with the OS state-saving check
    // (XCR0), so a feature the OS does not enable is not reported.
    let mut f: Vec<&str> = Vec::new();
    let checks = [
        ("avx2", std::arch::is_x86_feature_detected!("avx2")),
        ("fma", std::arch::is_x86_feature_detected!("fma")),
        ("f16c", std::arch::is_x86_feature_detected!("f16c")),
        ("avx512f", std::arch::is_x86_feature_detected!("avx512f")),
        ("avx512bw", std::arch::is_x86_feature_detected!("avx512bw")),
        ("avx512vl", std::arch::is_x86_feature_detected!("avx512vl")),
        (
            "avx512_vnni",
            std::arch::is_x86_feature_detected!("avx512vnni"),
        ),
        (
            "avx512_bf16",
            std::arch::is_x86_feature_detected!("avx512bf16"),
        ),
        ("amx_int8", amx_int8_usable(&cpuid)),
    ];
    for (name, present) in checks {
        if present {
            f.push(name);
        }
    }
    (vendor, f.into_iter().map(String::from).collect())
}

/// AMX-INT8 is not accepted by the stable `is_x86_feature_detected!`, so check
/// the cpuid bit, OSXSAVE, and that the OS enables the tile config and tile
/// data state (XCR0 bits 17 and 18).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn amx_int8_usable<R: raw_cpuid::CpuIdReader>(cpuid: &raw_cpuid::CpuId<R>) -> bool {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::_xgetbv;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::_xgetbv;
    const XCR0_TILE_STATE: u64 = (1 << 17) | (1 << 18);
    let has_cpuid = cpuid
        .get_extended_feature_info()
        .is_some_and(|e| e.has_amx_int8());
    let osxsave = cpuid.get_feature_info().is_some_and(|i| i.has_oxsave());
    if !(has_cpuid && osxsave) {
        return false;
    }
    // SAFETY: OSXSAVE is set, so XGETBV is available and XCR0 is readable.
    let xcr0 = unsafe { _xgetbv(0) };
    xcr0 & XCR0_TILE_STATE == XCR0_TILE_STATE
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

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod tests {
    #[test]
    fn features_respect_os_support() {
        let (_, features) = super::arch_info();
        for name in &features {
            let ok = match name.as_str() {
                "avx2" => std::arch::is_x86_feature_detected!("avx2"),
                "fma" => std::arch::is_x86_feature_detected!("fma"),
                "f16c" => std::arch::is_x86_feature_detected!("f16c"),
                "avx512f" => std::arch::is_x86_feature_detected!("avx512f"),
                "avx512bw" => std::arch::is_x86_feature_detected!("avx512bw"),
                "avx512vl" => std::arch::is_x86_feature_detected!("avx512vl"),
                "avx512_vnni" => std::arch::is_x86_feature_detected!("avx512vnni"),
                "avx512_bf16" => std::arch::is_x86_feature_detected!("avx512bf16"),
                "amx_int8" => continue,
                other => panic!("unexpected feature {other}"),
            };
            assert!(ok, "{name} reported without OS support");
        }
    }
}
