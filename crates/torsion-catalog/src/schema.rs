use crate::CatalogError;
use crate::classify::WeightBreakdown;
use crate::quant::normalize_quant;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct CatalogFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct CatalogQuant {
    pub name: String,
    pub label: String,
    pub repo: String,
    pub revision: String,
    pub files: Vec<CatalogFile>,
    pub weights: WeightBreakdown,
}

impl CatalogQuant {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct CatalogModel {
    pub id: String,
    pub family: String,
    pub architecture: String,
    pub engine: String,
    pub license: String,
    pub max_context: u64,
    pub kv_bytes_per_token_fp16: u64,
    pub experts: u32,
    pub experts_per_token: u32,
    pub quants: Vec<CatalogQuant>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Catalog {
    pub models: Vec<CatalogModel>,
}

impl Catalog {
    /// The catalog embedded in the binary.
    pub fn builtin() -> Self {
        Self::parse(include_str!("../catalog.toml")).expect("built-in catalog.toml is valid")
    }

    pub fn parse(s: &str) -> Result<Self, CatalogError> {
        Ok(toml::from_str(s)?)
    }

    pub fn load(path: &Path) -> Result<Self, CatalogError> {
        Self::parse(&std::fs::read_to_string(path)?)
    }

    /// Find `<id>:<quant>`; the id is trimmed and case-insensitive, the quant matches by
    /// normalized name or by label (case-insensitive).
    pub fn find(&self, spec: &str) -> Option<(&CatalogModel, &CatalogQuant)> {
        let (id, quant) = spec.split_once(':')?;
        let want = normalize_quant(quant);
        let model = self
            .models
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(id.trim()))?;
        let q = model.quants.iter().find(|q| {
            normalize_quant(&q.name) == want || q.label.eq_ignore_ascii_case(quant.trim())
        })?;
        Some((model, q))
    }
}
