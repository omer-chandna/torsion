//! `torsion connect`: point a coding agent at `torsion serve` and install the `torsion-coder` subagent.
//!
//! An agent target turns settings into [`Edit`]s; the store applies them, keeps a backup of every file it
//! touches, and undoes them.

pub mod block;
pub mod jsonc;
