//! The generation runtime: the speculative decoding loop over an [`Engine`] and draft policy v2.
//!
//! The engine runs one speculative round per call (`round`); everything else lives here: which
//! drafts a round uses and how many ([`policy`]), the prompt-lookup search ([`lookup`]), acceptance
//! counting, learning and stats ([`generate`]). The loop and the policy are ported from
//! qwen-coder-kernel's C++ `spec_run` (`native/cuda/qwen35_model.cu` at 8461273), so the same
//! engine decodes the same way.
//!
//! [`Engine`]: hyperburn_sys::engine::Engine

use std::fmt;

use hyperburn_sys::engine::EngineError;

pub mod generate;
pub mod kept;
pub mod kept_files;
pub mod learned;
pub mod lookup;
pub mod policy;
pub mod prefix;
mod trust;

pub use generate::{
    Finish, GenOutput, GenRequest, Reuse, SpecStats, generate, generate_with, greedy_reference,
};
pub use hyperburn_sys::engine::Sampling;
pub use kept::{Kept, KeptId, Loaded};
pub use kept_files::{DiskSpace, KeptFiles, ModelStamp, StoredConversation, StoredSummary};
pub use learned::Costs;
pub use prefix::{CachedGen, PrefixCache, snap_points};

/// Why a generation could not run or did not finish.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeError {
    /// The request is malformed (empty prompt, `max_new` of 0, a reuse `start` past the prompt).
    Invalid(String),
    /// The prompt plus `max_new` tokens does not fit in the engine's context. Nothing was run.
    ContextLength {
        prompt: usize,
        max_new: usize,
        max_seq: usize,
    },
    /// The model has no MTP head. [`generate`] no longer returns this (it drafts from the text alone);
    /// hosts that require speculative decoding use it to refuse such a model.
    NoMtpHead,
    /// An engine call failed.
    Engine(EngineError),
    /// The engine returned something its contract rules out (for example a round of another size
    /// than asked for).
    Contract(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "invalid request: {msg}"),
            Self::ContextLength {
                prompt,
                max_new,
                max_seq,
            } => write!(
                f,
                "a prompt of {prompt} tokens plus {max_new} new tokens exceeds the context of \
                 {max_seq} tokens"
            ),
            Self::NoMtpHead => write!(
                f,
                "the model has no MTP head, which speculative decoding needs"
            ),
            Self::Engine(e) => write!(f, "{e}"),
            Self::Contract(msg) => write!(f, "engine broke its contract: {msg}"),
        }
    }
}

impl std::error::Error for RuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Engine(e) => Some(e),
            _ => None,
        }
    }
}

impl From<EngineError> for RuntimeError {
    fn from(e: EngineError) -> Self {
        Self::Engine(e)
    }
}
