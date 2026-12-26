//! Raw bindings to the Torsion native library (C ABI).

pub mod cpu;
pub mod engine;
pub mod io;
pub mod plugin;
pub mod ram_cache;

pub use io::{Completion, HostIo, Placement, Request, ShardIo};

use std::ffi::{CStr, c_char};

unsafe extern "C" {
    fn torsion_abi_version() -> u32;
    fn torsion_native_version() -> *const c_char;
    fn torsion_available_ram() -> u64;
    fn torsion_qwen4exp_ple_rows(
        tokens: *const i32,
        rank: i32,
        eos_token_id: i32,
        multipliers: *const u64,
        head_offsets: *const u64,
        head_vocab_sizes: *const u64,
        out: *mut i32,
    );
}

/// Computes the 16 PLE n-gram table row indices for `tokens[rank]` using Qwen4 35B-A3B's
/// default hash parameters (facts §3.6), via the native `ple_hash.h` shared with `qwen4exp/cuda`.
pub fn qwen4exp_ple_rows(tokens: &[i32], rank: usize) -> [i32; 16] {
    assert!(
        rank < tokens.len(),
        "rank {rank} >= tokens.len() {}",
        tokens.len()
    );
    let mut out = [0i32; 16];
    // SAFETY: `tokens` has at least `rank + 1` elements; NULL tables select the Qwen4 defaults.
    unsafe {
        torsion_qwen4exp_ple_rows(
            tokens.as_ptr(),
            i32::try_from(rank).expect("rank fits i32"),
            248_044,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            out.as_mut_ptr(),
        );
    }
    out
}

/// Physical RAM in bytes that engines take as available when they allocate their RAM tier (0 if the
/// system does not say). The CUDA plugin has its own copy of this function.
pub fn available_ram() -> u64 {
    // SAFETY: no arguments; reads a counter of the system.
    unsafe { torsion_available_ram() }
}

/// The native ABI version this host was built against; must equal
/// `TORSION_ABI_VERSION` in `native/include/torsion/engine.h`.
pub const EXPECTED_ABI_VERSION: u32 = 4;

/// Ok when `found` is the ABI version this host expects.
pub fn check_abi(found: u32) -> Result<(), String> {
    if found == EXPECTED_ABI_VERSION {
        Ok(())
    } else {
        Err(format!(
            "native library ABI {found}, expected {EXPECTED_ABI_VERSION}"
        ))
    }
}

/// ABI version reported by the native library.
pub fn abi_version() -> u32 {
    // SAFETY: pure function with no arguments or side effects.
    unsafe { torsion_abi_version() }
}

/// Version of the native library.
pub fn native_version() -> &'static str {
    // SAFETY: returns a pointer to a static NUL-terminated ASCII string.
    unsafe { CStr::from_ptr(torsion_native_version()) }
        .to_str()
        .expect("native version is ASCII")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_matches_header() {
        assert_eq!(abi_version(), EXPECTED_ABI_VERSION);
    }

    #[test]
    fn mismatched_abi_is_refused_with_both_numbers() {
        assert_eq!(check_abi(EXPECTED_ABI_VERSION), Ok(()));
        assert_eq!(
            check_abi(7).unwrap_err(),
            "native library ABI 7, expected 4"
        );
        // A v2 library (no placement, no host io) must be refused, not run with a mismatched create.
        assert_eq!(
            check_abi(2).unwrap_err(),
            "native library ABI 2, expected 4"
        );
    }

    /// The planner uses `torsion-hw`'s figure (from sysinfo) and the engine checks with this one: they
    /// must be the same quantity, by the same formula on every OS. Other processes take and free
    /// memory between the two readings, hence the tolerance.
    #[test]
    fn available_ram_is_the_hosts_figure() {
        let ram = torsion_hw::detect().ram;
        let native = available_ram();
        assert!(native > 0 && native <= ram.total_bytes, "{native}");
        let off = native.abs_diff(ram.available_bytes);
        assert!(
            off <= ram.total_bytes / 8,
            "native {native}, host {}",
            ram.available_bytes
        );
    }

    #[test]
    fn native_version_is_package_version() {
        assert_eq!(native_version(), env!("CARGO_PKG_VERSION"));
    }
}
