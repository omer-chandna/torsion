//! RAM detection.

use crate::profile::RamInfo;
use sysinfo::System;

pub fn detect_ram() -> RamInfo {
    let mut sys = System::new();
    sys.refresh_memory();
    let total = sys.total_memory();
    RamInfo {
        total_bytes: total,
        available_bytes: sys.available_memory().min(total),
    }
}
