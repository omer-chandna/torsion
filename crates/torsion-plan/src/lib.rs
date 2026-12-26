//! Placement planner (design spec 6.4): from the hardware profile and a model's layout, how much
//! VRAM the expert cache gets, how much RAM the RAM tier gets and how much of it is pinned, and the
//! tier each routed expert starts in. The engine receives the result as `torsion_placement`.
//!
//! Rules applied (spec 6.4 rules 1-4 and 6, ruling M3-R5):
//! 1. VRAM first goes to the engine's own need (dense weights, KV, state, scratch, as the engine
//!    reports it) plus a reserve; what is left is the expert cache. The cache must hold at least
//!    one layer's experts, else the model does not fit.
//! 2. The RAM tier gets the RAM available at load minus a safety margin (`ram_safety`, 2 GB by
//!    default, from `memory.ram_safety_gb`) and what the engine takes besides the tier
//!    ([`ModelLayout::host_pinned_bytes`] and [`HOST_RUNTIME_BYTES`]), or the `ram_budget`
//!    override, which is for the tier alone. It is pinned memory, from which the GPU can copy, up
//!    to [`pinned_ram_cap`] less what the engine pins besides the tier, and ordinary memory for
//!    the rest. Pinned memory goes first to the experts that get RAM first (rule 3). The engine reads the available RAM again when it
//!    allocates the tier, after its own buffers: what then no longer fits beside the margin, or is
//!    refused, starts in the file tier.
//! 3. Starting tiers (the reading of M3-R5 taken): in each layer the most used experts go to RAM if
//!    it is known how often each was used ([`PlanRequest::expert_uses`]), else those with the lowest
//!    ids, and the rest to the file tier. The RAM budget is shared by the layers in proportion to their
//!    expert bytes, not spent layer 0 first, because every token touches every layer: filling
//!    the first layers would leave the last ones entirely on the file tier.
//!    VRAM slots fill on demand at run time, so no expert starts in VRAM, unless the cache can
//!    hold every expert, in which case all of them start there and no RAM is used (tiers are
//!    exclusive).
//! 4. Context: the request if it fits, else the largest power of two below it that does, never
//!    below 32768, with a note.

use std::fmt;

use torsion_gguf::{GgufModel, ShardTensor};
use torsion_hw::HardwareProfile;

/// Starting tiers, as `TORSION_TIER_*` in `engine.h`.
pub const TIER_VRAM: u8 = 0;
pub const TIER_RAM: u8 = 1;
pub const TIER_FILE: u8 = 2;

/// Default RAM kept free of model data when no `ram_budget` is given (decimal GB, spec 6.4 rule 1).
pub const RAM_SAFETY_BYTES: u64 = 2_000_000_000;
/// The context is never reduced below this.
pub const MIN_CTX: u32 = 32768;
/// VRAM kept back from the cache by default (driver and desktop slack on top of the engine).
pub const DEFAULT_VRAM_RESERVE: u64 = 256 << 20;
/// Pinned host memory an engine with experts allocates besides `token_embd`, the file-tier staging
/// and the RAM tier: its small host buffers (embedding and n-gram rows, router ids, the expert
/// pointer table). A round figure above qwen4exp's (about 20 MiB at `pf_cols` 2048).
pub const HOST_BUFFER_BYTES: u64 = 64 << 20;
/// Host memory a loaded engine takes besides what it pins and the RAM tier: the CUDA runtime's own, and
/// the driver's per pinned chunk. No layout tells it; 70 to 190 MiB were measured with qwen4exp on
/// Windows.
pub const HOST_RUNTIME_BYTES: u64 = 256 << 20;
/// File-tier staging buffers an engine pins, one expert each (qwen4exp's `kFileStage`).
pub const FILE_STAGE_SLOTS: u64 = 16;

/// The most pinned host memory the planner gives an engine by default, from the OS and its
/// physical RAM. Pinned memory cannot be paged out, so it is never all of RAM:
/// - Windows: 45% of physical RAM. The WDDM driver refuses CUDA pinned allocations past about half
///   of physical RAM (on a 32 GB machine it refused at 15.0 GiB, 48%); 45% stays below that.
/// - Other systems: 70% of physical RAM, so the rest of the system keeps room and never swaps.
pub fn pinned_ram_cap(hw: &HardwareProfile) -> u64 {
    (u128::from(hw.ram.total_bytes) * u128::from(pinned_ram_percent(hw)) / 100) as u64
}

/// The share of physical RAM in [`pinned_ram_cap`], in percent.
pub fn pinned_ram_percent(hw: &HardwareProfile) -> u64 {
    if hw.os == "windows" { 45 } else { 70 }
}

/// What the planner needs to know about a model with routed experts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelLayout {
    /// Weights that stay in VRAM: everything but the routed experts, the tables and any MTP layer.
    pub dense_vram_bytes: u64,
    /// Layers with routed experts that the engine loads (the trunk; an MTP layer is excluded).
    pub n_moe_layers: u32,
    pub n_experts: u32,
    /// Per layer: bytes of all `n_experts` experts (gate + up + down). Every expert of a layer has
    /// the same size.
    pub expert_bytes: Vec<u64>,
    /// `token_embd` and the n-gram table, which stay in the files.
    pub table_bytes: u64,
    /// KV cache bytes (fp16) per token, indexer rows included.
    pub kv_bytes_per_token: u64,
    /// Pinned host memory the engine needs besides the RAM tier: `token_embd` (kept in pinned RAM),
    /// [`FILE_STAGE_SLOTS`] staging buffers of the largest expert, and [`HOST_BUFFER_BYTES`].
    pub host_pinned_bytes: u64,
}

impl ModelLayout {
    /// Reads the layout from the tensor table. `None` for a model without routed experts.
    ///
    /// Routed experts are `blk.N.ffn_{gate,up,down}_exps.weight` with the expert count as the third
    /// dimension. Layers `>= block_count - nextn_predict_layers` are the MTP layers and are not
    /// loaded (M3). The KV bytes per token are K and V of every trunk layer with an `attn_k`
    /// tensor (`head_count_kv x (key_length + value_length) x 2 B`) plus, for each trunk layer
    /// with an indexer, its row of `2 x indexer.key_length` halves (facts 4).
    pub fn from_gguf(model: &GgufModel) -> Result<Option<Self>, PlanError> {
        let arch = model.architecture().unwrap_or("").to_string();
        let key = |s: &str| format!("{arch}.{s}");
        let meta = |s: &str| model.header.get(&key(s)).and_then(|v| v.as_u64());

        let is_expert = |name: &str| -> Option<u32> {
            let rest = name.strip_prefix("blk.")?;
            let (n, tail) = rest.split_once('.')?;
            matches!(
                tail,
                "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
            )
            .then(|| n.parse().ok())
            .flatten()
        };
        if !model
            .tensors
            .iter()
            .any(|t| is_expert(&t.info.name).is_some())
        {
            return Ok(None);
        }
        let bad = |m: String| PlanError::BadLayout(m);

        let block_count = meta("block_count")
            .or_else(|| {
                model
                    .tensors
                    .iter()
                    .filter_map(|t| layer_of(&t.info.name))
                    .max()
                    .map(|m| u64::from(m) + 1)
            })
            .ok_or_else(|| bad("no block_count".into()))?;
        let mtp = meta("nextn_predict_layers").unwrap_or(0);
        let trunk = u32::try_from(block_count.saturating_sub(mtp))
            .map_err(|_| bad(format!("block_count {block_count}")))?;

        let nbytes = |t: &ShardTensor| {
            t.info.n_bytes().ok_or_else(|| {
                bad(format!(
                    "tensor `{}` has an unsupported type or shape",
                    t.info.name
                ))
            })
        };

        let mut expert_bytes = vec![0u64; trunk as usize];
        let mut n_experts: Option<u64> = None;
        let (mut dense, mut table) = (0u64, 0u64);
        let mut attn_layers = 0u64;
        let mut indexer_layers = 0u64;
        let mut token_embd = 0u64;
        for t in &model.tensors {
            let name = t.info.name.as_str();
            let bytes = nbytes(t)?;
            if matches!(name, "token_embd.weight" | "per_layer_token_embd.weight") {
                table += bytes;
                if name == "token_embd.weight" {
                    token_embd = bytes;
                }
                continue;
            }
            match layer_of(name) {
                Some(l) if l >= trunk => continue, // MTP layer: not loaded
                Some(l) => {
                    if is_expert(name).is_some() {
                        let n = *t
                            .info
                            .dims
                            .get(2)
                            .ok_or_else(|| bad(format!("`{name}` has no expert dimension")))?;
                        if *n_experts.get_or_insert(n) != n {
                            return Err(bad(format!("`{name}` holds {n} experts, others differ")));
                        }
                        expert_bytes[l as usize] += bytes;
                        continue;
                    }
                    if name.ends_with(".attn_k.weight") {
                        attn_layers += 1;
                    }
                    if name.ends_with(".indexer.k_proj.weight") {
                        indexer_layers += 1;
                    }
                    dense += bytes;
                }
                None => dense += bytes,
            }
        }
        let n_experts = n_experts
            .filter(|n| *n > 0)
            .ok_or_else(|| bad("no experts".into()))?;
        if let Some(l) = expert_bytes
            .iter()
            .position(|b| *b == 0 || b % n_experts != 0)
        {
            return Err(bad(format!(
                "layer {l} has {} B of experts, not a whole number of bytes for each of {n_experts}",
                expert_bytes[l]
            )));
        }

        let mut kv = 0u64;
        if attn_layers > 0 {
            let need = |s: &str| {
                meta(s).ok_or_else(|| bad(format!("{arch}.{s} is missing, needed for the KV size")))
            };
            let per_layer = need("attention.head_count_kv")?
                * (need("attention.key_length")? + need("attention.value_length")?)
                * 2;
            kv += attn_layers * per_layer;
        }
        if indexer_layers > 0 {
            let len = meta("attention.indexer.key_length")
                .ok_or_else(|| bad(format!("{arch}.attention.indexer.key_length is missing")))?;
            kv += indexer_layers * 2 * len * 2;
        }
        let largest_expert = expert_bytes.iter().max().copied().unwrap_or(0) / n_experts;
        Ok(Some(Self {
            dense_vram_bytes: dense,
            n_moe_layers: trunk,
            n_experts: n_experts as u32,
            expert_bytes,
            table_bytes: table,
            kv_bytes_per_token: kv,
            host_pinned_bytes: token_embd + FILE_STAGE_SLOTS * largest_expert + HOST_BUFFER_BYTES,
        }))
    }

    /// Bytes of one expert of `layer`.
    pub fn expert_size(&self, layer: usize) -> u64 {
        self.expert_bytes[layer] / u64::from(self.n_experts)
    }

    pub fn total_expert_bytes(&self) -> u64 {
        self.expert_bytes.iter().sum()
    }
}

/// `N` of `blk.N.<anything>`.
fn layer_of(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanRequest {
    /// The context the user asked for.
    pub ctx: u32,
    /// RAM for the RAM tier, pinned and ordinary memory together; `None` = available RAM minus
    /// `ram_safety` and what the engine takes besides the tier.
    pub ram_budget: Option<u64>,
    /// RAM kept free of model data when `ram_budget` is `None` (`memory.ram_safety_gb`).
    pub ram_safety: u64,
    /// VRAM left unused on top of the engine's need.
    pub vram_reserve: u64,
    /// `[n_moe_layers * n_experts]` how often each expert was used, from a tuning run: the most used ones of
    /// each layer start in RAM. `None` = nothing is known, and the first ones do.
    pub expert_uses: Option<Vec<u64>>,
}

impl PlanRequest {
    pub fn new(ctx: u32) -> Self {
        Self {
            ctx,
            ram_budget: None,
            ram_safety: RAM_SAFETY_BYTES,
            vram_reserve: DEFAULT_VRAM_RESERVE,
            expert_uses: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// VRAM for the expert slot cache.
    pub vram_expert_bytes: u64,
    /// Pinned RAM for the experts that start in RAM.
    pub ram_expert_bytes: u64,
    /// Ordinary (pageable) RAM for the rest of them.
    pub ram_pageable_bytes: u64,
    /// `[n_moe_layers * n_experts]` starting tiers (`TIER_*`).
    pub expert_tier: Vec<u8>,
    /// The context to create the engine with (may be below the request).
    pub ctx: u32,
    pub notes: Vec<String>,
}

impl Plan {
    /// The whole RAM tier: the bytes of the experts that start in RAM.
    pub fn ram_bytes(&self) -> u64 {
        self.ram_expert_bytes + self.ram_pageable_bytes
    }

    /// Whether every expert is in VRAM, from the start and for good.
    pub fn all_in_vram(&self) -> bool {
        self.expert_tier.iter().all(|t| *t == TIER_VRAM)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    #[error("no GPU in the hardware profile: the experts' cache lives in VRAM")]
    NoGpu,
    #[error(
        "the model does not fit this GPU at context {ctx} (the smallest tried): it needs {needed_vram} bytes of VRAM \
         ({engine_vram} for the engine, {reserve} reserved, {min_cache} for one layer's experts) \
         and {available_vram} are available; free VRAM, or use a smaller model or quantization"
    )]
    DoesNotFit {
        needed_vram: u64,
        available_vram: u64,
        ctx: u32,
        engine_vram: u64,
        reserve: u64,
        min_cache: u64,
    },
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("cannot read the model layout: {0}")]
    BadLayout(String),
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = |t| self.expert_tier.iter().filter(|x| **x == t).count();
        write!(
            f,
            "context {}, VRAM expert cache {} MiB, RAM tier {} MiB ({} MiB pinned, {} MiB ordinary memory), \
             {} experts in VRAM, {} in RAM, {} in files",
            self.ctx,
            self.vram_expert_bytes >> 20,
            self.ram_bytes() >> 20,
            self.ram_expert_bytes >> 20,
            self.ram_pageable_bytes >> 20,
            n(TIER_VRAM),
            n(TIER_RAM),
            n(TIER_FILE)
        )
    }
}

/// Plans the placement.
///
/// `engine_vram` is what the engine needs in VRAM at `req.ctx`, expert cache excluded (the engine's
/// `vram_bytes` with a zero cache). Its need at a smaller context is derived from it: the only
/// part that grows with the context is the KV cache, `layout.kv_bytes_per_token` per token. That is
/// the fp16 size, so under `kv8` the fallback is conservative (it may lower the context more than
/// needed).
/// VRAM available is the first GPU's free VRAM if known, else its total.
pub fn plan(
    hw: &HardwareProfile,
    layout: &ModelLayout,
    engine_vram: u64,
    req: &PlanRequest,
) -> Result<Plan, PlanError> {
    if req.ctx == 0 {
        return Err(PlanError::BadRequest(
            "the context must be at least 1 token".into(),
        ));
    }
    let gpu = hw.gpus.first().ok_or(PlanError::NoGpu)?;
    let avail_vram = gpu.vram_free_bytes.unwrap_or(gpu.vram_total_bytes);
    if layout.n_moe_layers == 0
        || layout.n_experts == 0
        || layout.expert_bytes.len() != layout.n_moe_layers as usize
    {
        return Err(PlanError::BadLayout(format!(
            "{} layers, {} experts, {} layer sizes",
            layout.n_moe_layers,
            layout.n_experts,
            layout.expert_bytes.len()
        )));
    }
    if let Some(u) = &req.expert_uses
        && u.len() != layout.expert_bytes.len() * layout.n_experts as usize
    {
        return Err(PlanError::BadRequest(format!(
            "use counts of {} experts for {} layers of {}",
            u.len(),
            layout.n_moe_layers,
            layout.n_experts
        )));
    }
    let min_cache = layout.expert_bytes.iter().copied().max().unwrap_or(0);
    let engine_at =
        |ctx: u32| engine_vram.saturating_sub(u64::from(req.ctx - ctx) * layout.kv_bytes_per_token);
    let needed_at = |ctx: u32| {
        engine_at(ctx)
            .saturating_add(req.vram_reserve)
            .saturating_add(min_cache)
    };

    // Candidates: the request, then the powers of two below it down to MIN_CTX.
    let mut candidates = vec![req.ctx];
    let mut c = if req.ctx.is_power_of_two() {
        req.ctx / 2
    } else {
        1u32 << req.ctx.ilog2()
    };
    while c >= MIN_CTX && c < req.ctx {
        candidates.push(c);
        c /= 2;
    }
    let ctx = candidates
        .iter()
        .copied()
        .find(|c| needed_at(*c) <= avail_vram)
        .ok_or_else(|| {
            // Report the smallest context tried: the floor, if the ladder went down to it.
            let last = *candidates.last().expect("the request is a candidate");
            PlanError::DoesNotFit {
                needed_vram: needed_at(last),
                available_vram: avail_vram,
                ctx: last,
                engine_vram: engine_at(last),
                reserve: req.vram_reserve,
                min_cache,
            }
        })?;
    let mut notes = Vec::new();
    if ctx != req.ctx {
        notes.push(format!(
            "context reduced from {} to {} tokens to fit {} MiB of VRAM",
            req.ctx,
            ctx,
            avail_vram >> 20
        ));
    }

    let total = layout.total_expert_bytes();
    let cache = (avail_vram - engine_at(ctx).saturating_add(req.vram_reserve)).min(total);
    let n_layers = layout.n_moe_layers as usize;
    let n_experts = layout.n_experts as usize;

    if cache >= total {
        notes.push("every expert fits in the VRAM cache".into());
        return Ok(Plan {
            vram_expert_bytes: total,
            ram_expert_bytes: 0,
            ram_pageable_bytes: 0,
            expert_tier: vec![TIER_VRAM; n_layers * n_experts],
            ctx,
            notes,
        });
    }

    let available_ram = hw.ram.available_bytes;
    let budget = match req.ram_budget {
        Some(b) => {
            if b > available_ram {
                notes.push(format!(
                    "RAM budget {b} B is more than the {available_ram} B available now"
                ));
            }
            b
        }
        // The engine's own memory comes out of the available RAM too.
        None => available_ram
            .saturating_sub(req.ram_safety)
            .saturating_sub(layout.host_pinned_bytes + HOST_RUNTIME_BYTES),
    };
    let budget = budget.min(total);

    // Each layer gets the same share of the budget (a token touches every layer): the whole
    // experts of `budget * layer / total`, then leftover bytes go to the first layers that can
    // take one more expert.
    let mut k: Vec<usize> = (0..n_layers)
        .map(|l| {
            let share = (u128::from(budget) * u128::from(layout.expert_bytes[l])
                / u128::from(total)) as u64;
            ((share / layout.expert_size(l)) as usize).min(n_experts)
        })
        .collect();
    let mut used: u64 = (0..n_layers)
        .map(|l| k[l] as u64 * layout.expert_size(l))
        .sum();
    for (l, kl) in k.iter_mut().enumerate() {
        if *kl < n_experts && used + layout.expert_size(l) <= budget {
            *kl += 1;
            used += layout.expert_size(l);
        }
    }
    let mut expert_tier = vec![TIER_FILE; n_layers * n_experts];
    for (l, kl) in k.iter().enumerate() {
        let mut order: Vec<usize> = (l * n_experts..(l + 1) * n_experts).collect();
        if let Some(uses) = &req.expert_uses {
            order.sort_by_key(|i| std::cmp::Reverse(uses[*i])); // stable: equals stay in their order
        }
        for i in &order[..*kl] {
            expert_tier[*i] = TIER_RAM;
        }
    }
    // Pinned memory first, in the engine's order: expert 0 of every layer, then expert 1, ... It ends
    // before the first expert that does not fit, so that the two sizes hold the tier exactly.
    let cap = pinned_ram_cap(hw);
    let pin_cap = cap.saturating_sub(layout.host_pinned_bytes);
    let mut pinned = 0u64;
    for (x, l) in (0..n_experts).flat_map(|x| (0..n_layers).map(move |l| (x, l))) {
        if expert_tier[l * n_experts + x] == TIER_RAM {
            if pinned + layout.expert_size(l) > pin_cap {
                break;
            }
            pinned += layout.expert_size(l);
        }
    }
    if pinned < used {
        notes.push(format!(
            "{} MiB of the RAM tier are ordinary memory: pinned memory is kept to {} MiB ({}% of physical \
             RAM on this OS), less {} MiB the engine pins for token_embd and staging",
            (used - pinned) >> 20,
            cap >> 20,
            pinned_ram_percent(hw),
            layout.host_pinned_bytes >> 20
        ));
    }
    let n_file = expert_tier.iter().filter(|t| **t == TIER_FILE).count();
    if n_file > 0 {
        notes.push(format!(
            "{} of {} experts stay in the model files and are read on demand",
            n_file,
            n_layers * n_experts
        ));
    }
    Ok(Plan {
        vram_expert_bytes: cache,
        ram_expert_bytes: pinned,
        ram_pageable_bytes: used - pinned,
        expert_tier,
        ctx,
        notes,
    })
}
