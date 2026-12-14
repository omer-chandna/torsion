//! The generation runtime: draft policy v2 and prompt lookup.
//!
//! Ported from qwen-coder-kernel's C++ `spec_run` (`native/cuda/qwen35_model.cu` at 8461273).

pub mod lookup;
pub mod policy;
