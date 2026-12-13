use serde::{Deserialize, Serialize};
use torsion_gguf::TensorInfo;

/// How a tensor is placed across memory tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightClass {
    Dense,
    Expert,
    Table,
}

/// Classify a tensor by its GGUF name.
pub fn classify_tensor(name: &str) -> WeightClass {
    if name.contains("_exps.") {
        WeightClass::Expert
    } else if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
        WeightClass::Table
    } else {
        WeightClass::Dense
    }
}

/// Bytes of weights per class.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Default)]
pub struct WeightBreakdown {
    pub dense_bytes: u64,
    pub expert_bytes: u64,
    pub table_bytes: u64,
}

/// Sum tensor sizes per class. A tensor of unknown size counts as 0 bytes.
pub fn breakdown<'a>(tensors: impl IntoIterator<Item = &'a TensorInfo>) -> WeightBreakdown {
    let mut b = WeightBreakdown::default();
    for t in tensors {
        let n = t.n_bytes().unwrap_or(0);
        let slot = match classify_tensor(&t.name) {
            WeightClass::Dense => &mut b.dense_bytes,
            WeightClass::Expert => &mut b.expert_bytes,
            WeightClass::Table => &mut b.table_bytes,
        };
        *slot = slot.saturating_add(n);
    }
    b
}
