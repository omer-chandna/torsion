//! Filtering and ranking of catalog models for a machine.

use crate::estimate::{Budget, FitClass, Placement, estimate_tok_s, plan_preview};
use crate::{Catalog, CatalogQuant, normalize_quant, quant_rank};
use serde::Serialize;
use std::cmp::Ordering;
use std::str::FromStr;

/// Which fit classes to show.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FitFilter {
    Gpu,
    GpuRam,
    /// Everything except `doesn't fit`.
    #[default]
    GpuRamSsd,
    Any,
}

impl FitFilter {
    fn allows(self, f: FitClass) -> bool {
        match self {
            FitFilter::Gpu => f == FitClass::Gpu,
            FitFilter::GpuRam => f <= FitClass::GpuRam,
            FitFilter::GpuRamSsd => f <= FitClass::GpuRamSsd,
            FitFilter::Any => true,
        }
    }
}

impl FromStr for FitFilter {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gpu" => Ok(Self::Gpu),
            "gpu+ram" => Ok(Self::GpuRam),
            "gpu+ram+ssd" => Ok(Self::GpuRamSsd),
            "any" => Ok(Self::Any),
            _ => Err(format!(
                "unknown fit filter '{s}' (expected gpu, gpu+ram, gpu+ram+ssd or any)"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Filters {
    /// Exact quant (name or label); `None` means any quant.
    pub quant: Option<String>,
    /// Lowest quant to include, by bits ordering. Quants Torsion cannot order never match a bound.
    pub min_quant: Option<String>,
    /// Highest quant to include, by bits ordering.
    pub max_quant: Option<String>,
    /// Which fit classes to show.
    pub fit: FitFilter,
    /// Minimum estimated tokens per second; rows without an estimate are dropped.
    pub min_speed: Option<f64>,
    /// Model family, case-insensitive.
    pub family: Option<String>,
    /// License identifier, case-insensitive.
    pub license: Option<String>,
    /// Minimum context in tokens; `doesn't fit` rows have context 0.
    pub min_ctx: Option<u64>,
}

impl Default for Filters {
    fn default() -> Self {
        Filters {
            quant: Some("Q6_K".into()),
            min_quant: None,
            max_quant: None,
            fit: FitFilter::GpuRamSsd,
            min_speed: None,
            family: None,
            license: None,
            min_ctx: None,
        }
    }
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Recommendation {
    pub model_id: String,
    pub quant_name: String,
    pub quant_label: String,
    pub size_bytes: u64,
    pub fit: FitClass,
    pub est_tok_s: Option<f64>,
    /// Decode speed measured on this machine, if it was.
    pub measured_tok_s: Option<f64>,
    pub context: u64,
    pub engine: String,
    pub placement: Placement,
}

impl Recommendation {
    /// The measured speed, or else the estimate.
    pub fn tok_s(&self) -> Option<f64> {
        self.measured_tok_s.or(self.est_tok_s)
    }
}

fn quant_matches(want: &str, q: &CatalogQuant) -> bool {
    normalize_quant(want) == normalize_quant(&q.name) || want.trim().eq_ignore_ascii_case(&q.label)
}

fn rank_ok(q: &CatalogQuant, f: &Filters) -> bool {
    if f.min_quant.is_none() && f.max_quant.is_none() {
        return true;
    }
    let Some(r) = quant_rank(&q.name) else {
        return false;
    };
    // A bound with an unknown quant name cannot be satisfied.
    let min_ok = f
        .min_quant
        .as_deref()
        .is_none_or(|m| quant_rank(m).is_some_and(|b| r >= b));
    let max_ok = f
        .max_quant
        .as_deref()
        .is_none_or(|m| quant_rank(m).is_some_and(|b| r <= b));
    min_ok && max_ok
}

/// Matching models and quants for this machine, best fit first, then fastest. `measured` gives the speed that a
/// quant of a model was measured at, if it was; it counts in place of the estimate.
pub fn recommend(
    c: &Catalog,
    b: &Budget,
    f: &Filters,
    measured: &dyn Fn(&str, &str) -> Option<f64>,
) -> Vec<Recommendation> {
    let mut rows: Vec<(Recommendation, Option<u32>)> = Vec::new();
    for m in &c.models {
        if f.family
            .as_deref()
            .is_some_and(|x| !m.family.eq_ignore_ascii_case(x.trim()))
            || f.license
                .as_deref()
                .is_some_and(|x| !m.license.eq_ignore_ascii_case(x.trim()))
        {
            continue;
        }
        for q in &m.quants {
            if f.quant.as_deref().is_some_and(|w| !quant_matches(w, q)) || !rank_ok(q, f) {
                continue;
            }
            let (fit, placement, context) = plan_preview(m, q, b);
            if !f.fit.allows(fit) {
                continue;
            }
            let est = (fit != FitClass::DoesntFit)
                .then(|| estimate_tok_s(m, q, &placement, b))
                .filter(|e| e.is_finite() && *e > 0.0);
            let row = Recommendation {
                model_id: m.id.clone(),
                quant_name: q.name.clone(),
                quant_label: q.label.clone(),
                size_bytes: q.total_bytes(),
                fit,
                est_tok_s: est,
                measured_tok_s: measured(&m.id, &q.name),
                context,
                engine: m.engine.clone(),
                placement,
            };
            if f.min_speed
                .is_some_and(|s| row.tok_s().is_none_or(|e| e < s))
                || f.min_ctx.is_some_and(|c| context < c)
            {
                continue;
            }
            rows.push((row, quant_rank(&q.name)));
        }
    }
    rows.sort_by(|(a, ra), (b, rb)| {
        a.fit
            .cmp(&b.fit)
            .then_with(|| {
                b.tok_s()
                    .unwrap_or(0.0)
                    .partial_cmp(&a.tok_s().unwrap_or(0.0))
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.model_id.cmp(&b.model_id))
            .then_with(|| rb.cmp(ra))
    });
    rows.into_iter().map(|(r, _)| r).collect()
}
