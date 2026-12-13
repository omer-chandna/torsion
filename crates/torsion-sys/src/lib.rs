//! Raw bindings to the Torsion native library (C ABI).

use std::ffi::{CStr, c_char};

unsafe extern "C" {
    fn torsion_abi_version() -> u32;
    fn torsion_native_version() -> *const c_char;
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
        assert_eq!(abi_version(), 1);
    }

    #[test]
    fn native_version_is_package_version() {
        assert_eq!(native_version(), env!("CARGO_PKG_VERSION"));
    }
}
