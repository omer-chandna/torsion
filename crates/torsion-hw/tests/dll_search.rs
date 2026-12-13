//! The CUDA driver must come from System32, never from the application
//! directory, the current directory or PATH.
#![cfg(windows)]

use torsion_hw::{DriverNvidia, HwError, NvidiaApi};

/// Deletes the planted file even when the test panics.
struct RemoveOnDrop(std::path::PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn planted_nvcuda_next_to_the_executable_is_ignored() {
    let exe_dir = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let planted = exe_dir.join("nvcuda.dll");
    // A leftover from an earlier aborted run would be removed here, not trusted.
    let _ = std::fs::remove_file(&planted);
    std::fs::write(&planted, b"not a real dll").unwrap();
    let _cleanup = RemoveOnDrop(planted);
    let result = DriverNvidia.devices();

    let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
    let installed = std::path::Path::new(&root)
        .join("System32")
        .join("nvcuda.dll")
        .exists();
    // With a planted file in the search path, a default search would fail to
    // load it and report no driver even though System32 has the real one.
    assert_eq!(
        matches!(result, Err(HwError::DriverNotFound)),
        !installed,
        "{result:?}"
    );
}
