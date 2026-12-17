//! The `torsion-coder` texts every agent target renders: the description the frontier model reads when it
//! decides to delegate, the coder's own system prompt, and the delegation block for the instructions file.

pub const DESCRIPTION: &str = include_str!("../../assets/coder/description.md");
pub const SYSTEM: &str = include_str!("../../assets/coder/system.md");
pub const DELEGATION: &str = include_str!("../../assets/coder/delegation.md");
