//! Built-in model catalog, quant ordering and weight classification.

mod classify;
mod estimate;
mod quant;
mod recommend;
mod scan;
mod schema;

pub use classify::{WeightBreakdown, WeightClass, breakdown, classify_tensor};
pub use estimate::{Budget, FitClass, Placement, estimate_tok_s, plan_preview};
pub use quant::{known_quants, normalize_quant, quant_rank};
pub use recommend::{Filters, FitFilter, Recommendation, recommend};
pub use scan::scan_hf;
pub use schema::{Catalog, CatalogFile, CatalogModel, CatalogQuant};

/// Errors from loading or scanning a catalog.
#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("catalog parse error: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("fetch error: {0}")]
    Fetch(#[from] torsion_fetch::FetchError),
    #[error("GGUF error: {0}")]
    Gguf(#[from] torsion_gguf::GgufError),
    #[error("file not found in the repository tree: {0}")]
    MissingFile(String),
    #[error("no sha256 in the repository tree for: {0}")]
    MissingHash(String),
}
