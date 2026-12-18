//! Raw bindings to the Torsion native library (C ABI).

pub mod engine;
pub mod io;
pub mod plugin;

pub use io::{HostIo, Placement, ShardIo};

use std::ffi::{CStr, c_char};

unsafe extern "C" {
    fn torsion_abi_version() -> u32;
    fn torsion_native_version() -> *const c_char;
}

/// The native ABI version this host was built against; must equal
/// `TORSION_ABI_VERSION` in `native/include/torsion/engine.h`.
pub const EXPECTED_ABI_VERSION: u32 = 3;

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
            "native library ABI 7, expected 3"
        );
        // A v2 library (no placement, no host io) must be refused, not run with a mismatched create.
        assert_eq!(
            check_abi(2).unwrap_err(),
            "native library ABI 2, expected 3"
        );
    }

    #[test]
    fn native_version_is_package_version() {
        assert_eq!(native_version(), env!("CARGO_PKG_VERSION"));
    }
}
