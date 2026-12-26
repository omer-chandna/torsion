//! Picks an engine's settings by measuring them on this machine, and keeps the result for later starts.
//!
//! [`sweep`] tries settings against the defaults on the prompts of [`calibration`]; [`cache`] stores what
//! it found, together with how often each expert was used, under a key that says what it belongs to.

pub mod cache;
pub mod sweep;

use serde::Deserialize;

/// The prompts settings are measured on. None of them is a prompt of `torsion bench`, so that its results
/// also say how the settings do on text they were not chosen on.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Calibration {
    /// Tokens decoded after each prompt.
    pub n_gen: usize,
    pub prompts: Vec<Prompt>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Prompt {
    pub name: String,
    pub messages: Vec<serde_json::Value>,
}

pub fn calibration() -> Calibration {
    serde_json::from_str(include_str!("../data/prompts.json")).expect("the shipped prompts parse")
}
