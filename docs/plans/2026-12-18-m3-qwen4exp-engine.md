# M3: `qwen4exp` engine with VRAM + RAM expert tiers — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Gate changed on 2026-12-25 (author's decision).** The 64-token match below was not met and is replaced by the
> logit distance in the spec's §2, tested by `qwen4exp_logits_are_within_llama_cpp_spread`. The text below is the plan
> as it was carried out. Measurements: `docs/perf/2026-12-18-qwen4exp.md`.

**Goal:** Torsion runs Qwen4 35B-A3B (GGUF architecture `qwen4exp`, Unsloth `UD-Q4_K_M`) on CUDA through the engine
ABI. Routed experts live in a VRAM slot cache and a pinned RAM tier and are computed on the GPU. Greedy output
matches llama.cpp for the first 64 tokens on 6 of 6 coding prompts.

**Architecture:** A new engine `qwen4exp/cuda` in the `torsion_cuda` plugin reuses qwen35's GDN, attention, dp4a
GEMV and activation-quantization code, and adds:
- the new model pieces: hyper-connections, the n-gram embedding (PLE), the QSA indexer and MoE;
- the new weight formats: Q5_K, IQ4_XS, IQ4_NL, BF16 and F32.

A new crate `torsion-plan` turns the hardware profile and the model layout into a placement. The placement gives
the VRAM expert-cache size, the pinned RAM budget and each expert's starting tier. The engine receives it through
ABI v3, together with a host read callback (backed by `torsion-stream`) for everything left in the files: the
n-gram table and any expert the RAM budget cannot hold.

**Tech Stack:** Rust 2024 workspace; C++17 / CUDA 12.8 plugin built by CMake from `crates/torsion-sys/build.rs`;
Python bench scripts; llama.cpp `b13259` as the reference.

**Spec:** `docs/specs/2026-12-12-torsion-design.md` (§2, §6.2, §6.4, §6.5, §6.7, §6.8, §6.11, §7, M3 row).
**Model facts:** `docs/specs/2026-12-18-qwen4exp-facts.md`. It supersedes the spec's qwen4exp facts and is the
binding source for every tensor, type, shape and formula below; cite its section numbers in code comments.

## Global Constraints

- **Gate:** greedy output equals llama.cpp `b13259` for the first 64 generated tokens on all 6 prompts of
  `bench/data/coding_prompts.json`, against `bench/data/qwen4_35b_reference.json` (Task 1). The model file is
  `qwen4-35b-a3b:q4_k_m`, the template's default mode is used, and the context is 32768.
- **One arithmetic for every column (ruling M3-R1).** In M3 every matrix product runs through the dp4a /
  f32 GEMV kernel family, in prefill as well as decode, column-batched with each column's arithmetic independent
  of the batch width. The consequences, each tested:
  - prefill logits do not depend on `pf_cols` or on chunk boundaries;
  - prefill and a token-by-token `forward` over the same tokens agree on every argmax, and their last logits
    agree within 1e-3 absolute (bitwise is not required: prefill and decode may use different attention and
    delta-rule kernels, ruling PF1);
  - expert placement never changes a bit.
  Int8 tensor-core GEMMs for the new formats are M6 performance work.
- **Tier placement is arithmetic-preserving:** logits are bitwise identical for every placement the tests
  exercise (VRAM cache size, RAM budget, file-tier share).
- **Activations as llama.cpp computes them:** quantized weights take q8_1 activations through dp4a; IQ4_XS
  looks up `kvalues_iq4nl`; F32 and BF16 weights take f32 activations (facts §6). All in f32 otherwise.
- **The QSA indexer is exact (facts §3.8):** fp16 raw keys, pooling `((k0+k1)+k2)+k3` then ×0.25, RMSNorm, RoPE at
  the block's first position, and fp16 pooled keys. Scoring is the ReLU head sum ×1/√128, then the top 512 blocks,
  with ties going to the lower block index. The attended set is the selected blocks plus the open block. While a
  token sees ≤ 512 blocks, attention is dense.
- **MoE routing (facts §3.9):** F32 router, softmax over 256, top-8 with ties to the lower expert index,
  weights ×1/max(Σ, 6.103515625e-5), expert outputs summed in selection order, shared expert ×σ(gate).
- **Memory:**
  - The RAM budget is RAM available at load minus 2 GB (`--ram-budget` overrides it).
  - Tiers are exclusive.
  - Nothing is ever written to disk during inference: file-tier reads are read-only direct I/O.
  - A pinned allocation that fails falls back to smaller pinned chunks, then reports `TORSION_ERR_OOM` with the
    sizes. It never crashes or swaps the system to a halt.
- **Unchanged:** the qwen35 engine's bits. Its `logits_sha256`, `prefill_logits_sha256` and greedy references in
  `bench/data/qwen38_9b_reference.json` still match after the ABI change.
- **Engine limits:** one `qwen4exp` instance per process, like qwen35. Requires sm_80 or newer
  (`min_compute` 80).
- **Checks before every commit:**
  - `cargo fmt --all --check`;
  - `cargo clippy --workspace --all-targets -- -D warnings`, and the same with `--features cuda`;
  - `cargo test --workspace`;
  - for native changes, the GPU suites per CONTRIBUTING.md (`--ignored --test-threads=1`) and the kernel harnesses
    in `native/tools/`.
- **Environment:** `source .superpowers/sdd/2026-12-14-m2-qwen35-engine/env.sh`. llama.cpp `b13259` is at
  `$LLAMA_CPP_BIN` (its `build\bin`), with the CUDA runtime it was built against (`$LLAMA_CPP_DLL_DIR`) on
  PATH. The models are under
  `%LOCALAPPDATA%\torsion\models\unsloth__Qwen4-35B-A3B-GGUF\`.
- **Commits:** conventional (`feat(qwen4exp): …`, `feat(plan): …`, `test(…)`, `bench(…)`, `docs(…)`), one concern
  each, author the repo's git user, no co-author or AI attribution lines. Never commit `crates/*/tests/zz_*.rs` or
  `.superpowers/`.
- **Branch:** `feat/m3-qwen4exp-engine`, cut from `feat/m2-qwen35-engine` (ruling M3-R6).

## Rulings taken while planning (author to confirm in review)

- **M3-R1 — GEMV everywhere in M3.** Exactness first; prefill is slower until M6 adds int8 GEMMs for Q8_0, Q5_K
  and IQ4_XS.
  - Prefill streams each layer's needed experts once per chunk.
  - The chunk size `pf_cols` defaults to 2048.
- **M3-R2 — A synchronous file tier for experts in M3.** The author's machine has about 18 GB of RAM budget for
  20.7 GB of Q4 experts. Experts beyond the budget are read on demand through the host read callback, with no
  lookahead. M4 replaces this with prefetch. Without it M3 could not pass its gate on the author's machine.
- **M3-R3 — The n-gram table stays in the file**, read 16 rows per token through the same callback. That is 1.2 KB
  per token, and the table never takes RAM from experts.
- **M3-R4 — Greedy only.** The engine reports `has_mtp = 0` and `n_snapshot_slots = 0`; `round`, `snapshot` and
  `restore` return `TORSION_ERR_UNSUPPORTED`. The runtime falls back to plain greedy for such engines.
  - MTP, speculative rounds and the prefix cache on qwen4exp are M6, per the milestone table.
  - The commit/rollback hooks for PLE and indexer state are left in place for M6.
- **M3-R5 — Starting tiers without a usage profile.** In each layer, the lowest expert ids go to RAM until the
  budget is used; the rest go to the file tier. VRAM slots fill on demand, with LFU and aging. The usage profile
  and the autotuner are M5.
- **M3-R6 — M3 stacks on the unmerged M2 branch.** It needs M2's ABI, plugin and runtime. Rebase onto `main` once
  M2 merges.
- **M3-R7 — The llama.cpp reference configuration is chosen by measurement** (Task 1). It is the configuration
  whose arithmetic is closest to Torsion's: experts on the GPU with q8_1 activations, forced with
  `GGML_OP_OFFLOAD_MIN_BATCH=1` if that variable works on this build. The configurations llama.cpp disagrees with
  itself on are recorded.

## Review Focus

1. **A prompt crossing sequence rank 2050:** tokens at ranks 2050 and 2051 (the switch from dense to sparse), a
   block completing exactly at the 513th block, and prefill chunk boundaries that fall inside a block. Expected:
   identical bits for any chunking, and the "write tests" prompt matches llama.cpp. Pinned in Task 9.
2. **The first two tokens of a sequence, and a `<|endoftext|>` (248044) inside the window:** the PLE n-gram cut
   rules (facts §3.6). Expected: the hashes equal llama.cpp's rows. Pinned in Task 7 against rows computed by an
   independent Python port of the hash.
3. **Placement extremes:**
   - a VRAM cache of exactly one layer's experts;
   - every expert in RAM;
   - a third of the experts in the file tier.
   Expected: bitwise-identical logits, and stats that add up. Pinned in Task 8.
4. **RAM too small, or pinning refused (Windows WDDM):** chunked pinning, then a clear `TORSION_ERR_OOM` that names
   the sizes; never a crash or a system-wide stall. Pinned in Task 5 (planner) and Task 8 (an engine test with a
   forced tiny budget).
5. **Prefill at any `pf_cols` (64, 130, 1000, 2048) and prefill-then-forward:** bitwise-identical prefill logits
   for every chunking, and a token-by-token forward that agrees on every argmax. Pinned in Task 10.

---

### Task 1: The llama.cpp reference for qwen4exp

**Files:**
- Create: `bench/data/qwen4_35b_reference.json`
- Modify: `bench/llama_match.py` (a `--reference` mode that reads the frozen file instead of running llama.cpp, a
  `--gguf-model` note for split files), `docs/perf/2026-12-18-qwen4exp.md` (new; "Reference" section)

**Interfaces:**
- Produces: `qwen4_35b_reference.json`, an object with these keys:
  - `llama_build` (`"b13259 8d406b03c"`) and `config` (the command line and environment used);
  - `model` (`{"id": "qwen4-35b-a3b:q4_k_m", "sha256": …}`);
  - `tasks`: one entry per prompt of `coding_prompts.json`, in its order, each with `name`, `prompt_text` (the
    rendered template string), `prompt_tokens` (llama.cpp's token ids) and `greedy_tokens` (64 ids);
  - `self_consistency`: for each other configuration tried, the first index where it differs from `config`, or
    null.

- [ ] **Step 1: Render the prompts.** Use `bench/llama_baseline.py`'s renderer with the GGUF's template in default
  mode, and tokenize with llama.cpp (`llama-tokenize` or the server's `/tokenize`). Expected token counts (facts
  §3.8): 2378, 1148, 1690, 1083, 96, 994.
- [ ] **Step 2: Run llama.cpp greedy, 64 tokens, `--ignore-eos`,** in up to three configurations:
  - `--n-cpu-moe 35`;
  - `--n-cpu-moe 40`;
  - `--n-cpu-moe 40` with `GGML_OP_OFFLOAD_MIN_BATCH=1` (experts copied to the GPU every token, so q8_1 GPU
    arithmetic; slow, run once).
  Record where they diverge.
- [ ] **Step 3: Freeze the reference** from the configuration chosen by M3-R7, and write the perf log's
  "Reference" section with the commands and the self-consistency table.
- [ ] **Step 4: Commit** `bench(qwen4exp): freeze llama.cpp's greedy reference for the coding prompts`.

### Task 2: Tokenizer `qwen4` and the Qwen4 chat template

**Files:**
- Modify: `crates/torsion-tokenizer/src/pretok.rs`, the BPE module, `crates/torsion-tokenizer/src/template.rs`,
  `crates/torsion-runtime/src/prefix.rs` (`snap_points`: a `<|im_start|>tool` boundary)
- Test: `crates/torsion-tokenizer/tests/` (a new GPU-free test reading the Q4_K_M header when
  `TORSION_QWEN4_GGUF` is set, skipped otherwise)

**Interfaces:**
- Produces:
  - `PreKind::Qwen4` (the qwen35 regex with `ignore_merges = true`, facts §5): a pre-token that is itself a
    vocabulary token maps to it without merges.
  - The template engine renders `{% generation %}…{% endgeneration %}` as its body, supports dict
    `.get(key[, default])`, and takes template kwargs: `render(messages, tools, kwargs: &serde_json::Value)`, with
    an empty object meaning the defaults.

- [ ] **Step 1: Write the failing tests.**
  - `qwen4_prompts_tokenize_like_llama_cpp`: the six `prompt_text`s from Task 1 encode to exactly `prompt_tokens`.
  - `qwen4_template_renders_default_mode`: rendering each of the six chats gives exactly `prompt_text`.
  - `qwen4_template_thinking_off`: with `{"enable_thinking": false}`, the prompt ends `<think></think>`.
  - `ignore_merges_maps_whole_vocab_words`: on a synthetic vocabulary.
- [ ] **Step 2: Run them; they fail** (unknown pre-tokenizer `qwen4`, unknown statement `generation`).
- [ ] **Step 3: Implement.** Keep the qwen35 path byte-identical; its existing tests must still pass.
- [ ] **Step 4: Run the tests; they pass.** Then run the tokenizer and runtime suites.
- [ ] **Step 5: Commit** `feat(tokenizer): qwen4 pre-tokenizer and the Qwen4 chat template`.

### Task 3: Weight formats Q5_K, IQ4_XS, IQ4_NL, BF16, F32 on CUDA

**Files:**
- Modify: `native/cuda/dequant.cuh`, `native/cuda/qgemv.cuh`
- Create:
  - `native/core/ref/quant_ref.{h,cpp}`: a scalar CPU reference for dequantization and for dp4a dots with q8_1
    activations;
  - `native/tools/qgemv_bitcheck/check_qgemv.cu`: a standalone harness in the style of `native/tools/qgemm_bitcheck/`;
  - frozen test blocks under `native/tools/qgemv_bitcheck/data/`.
- Modify: `CONTRIBUTING.md` (harness command)

**Interfaces:**
- Produces, in `qgemv.cuh`:
  - column-batched GEMVs for `Q5_K` and `IQ4_XS`, with q8_1 activations and dp4a, the same launch shape and
    per-column summation order as today's Q4_K / Q6_K / Q8_0 GEMVs;
  - `BF16` and `F32` GEMVs with f32 activations and a fixed per-column summation order;
  - row dequantization (`dequant_row<type>`) for Q5_K, IQ4_XS, IQ4_NL and BF16, plus F16 widening.
  The type codes extend `qcode` / `tensor_bytes` (`qwen35_cuda.cu:244-266`). Shared helpers may move into
  `native/cuda/`.
- Consumes: `kvalues_iq4nl` and the block layouts from facts §6 and ggml's `ggml-common.h`.

- [ ] **Step 1: Generate frozen test data.** Run ggml's own `dequantize_row_*` (a scratch program linked against
  the b13259 build, not committed) on random blocks of each type, then freeze the blocks and their dequantized
  values.
- [ ] **Step 2: Write the failing harness checks.**
  - The CPU reference dequant equals the frozen values bitwise.
  - Each GPU GEMV, at 1, 2, 7, 16 and 64 columns, equals the CPU reference's dp4a-order dot bitwise per column.
  - Each column's result is identical at every batch width.
- [ ] **Step 3: Implement the kernels; the harness prints `OK: 0 mismatches`.**
- [ ] **Step 4: Run the qwen35 GPU suites:** qwen35's bits are unchanged.
- [ ] **Step 5: Commit** `feat(cuda): Q5_K, IQ4_XS, IQ4_NL, BF16 and F32 GEMV and dequant`.

### Task 4: Engine ABI v3: placement, host I/O, expert stats, greedy-only engines

**Files:**
- Modify: `native/include/torsion/engine.h`, `native/core/toy_engine.cpp`, `native/engines/qwen35/qwen35_cuda.cu`
  (signature only), `crates/torsion-sys/src/{engine.rs,plugin.rs,lib.rs}`, `crates/torsion-runtime/src/generate.rs`
- Test: `crates/torsion-sys/tests/` (toy engine), `crates/torsion-runtime/tests/`

**Interfaces:**
- Produces, in `engine.h` (`TORSION_ABI_VERSION 3u`):

```c
typedef struct {
    void *ctx;
    /* Synchronous read of len bytes at offset of file `file` (0 = the first shard, 1 = the second, ...) into
     * dst. Thread-safe; the engine may call it from any thread. */
    torsion_status (*read_at)(void *ctx, int32_t file, uint64_t offset, uint64_t len, void *dst);
} torsion_host_io;

enum { TORSION_TIER_VRAM = 0, TORSION_TIER_RAM = 1, TORSION_TIER_FILE = 2 };

typedef struct {
    uint64_t vram_expert_bytes;   /* VRAM for the expert slot cache; 0 = engine without experts */
    uint64_t ram_expert_bytes;    /* pinned RAM the engine may allocate for the RAM tier */
    const uint8_t *expert_tier;   /* [n_moe_layers * n_experts] starting tier (VRAM = preload), or NULL */
    int32_t n_moe_layers, n_experts;
    const char *const *files;     /* UTF-8 paths of every shard, files[0] = the gguf passed to create */
    int32_t n_files;
} torsion_placement;

typedef struct {
    uint64_t hits[3], bytes_in[3]; /* by tier the expert was found in */
    double stall_ms;               /* time waiting for RAM->VRAM copies and file reads */
    int32_t n_layers;              /* per-layer arrays below are filled when non-NULL */
    uint64_t *layer_hits;          /* [n_layers * 3] */
} torsion_expert_stats;
```

  - `vram_bytes(gguf, max_seq, tunables, placement, out)`: the VRAM the engine needs besides
    `vram_expert_bytes`.
  - `create(gguf, max_seq, tunables, placement, io, out, info)`. NULL `placement` / `io` keeps qwen35's behaviour.
  - A new `expert_stats(engine, torsion_expert_stats *)`, which returns `TORSION_ERR_UNSUPPORTED` for engines
    without experts.
- Produces, in Rust:
  - `torsion_sys::Placement`, `torsion_sys::HostIo` (a trait object wrapping `torsion_stream::DirectFile` per
    shard), and `Engine::expert_stats()`;
  - `generate.rs` runs plain greedy (forward per token) when `info.has_mtp == 0`;
  - prefix caching is skipped when `n_snapshot_slots == 0`.

- [ ] **Step 1: Write the failing tests.**
  - The toy engine created with a placement and a `HostIo` reads a test file through `read_at`.
  - The runtime generates greedily with a toy engine reporting `has_mtp = 0`.
  - The ABI version mismatch is refused.
- [ ] **Step 2: Implement; then run the qwen35 GPU suites** (bits unchanged) and the server GPU test.
- [ ] **Step 3: Commit** `feat(abi): engine ABI v3 with placement, host reads and expert stats`.

### Task 5: `torsion-plan`: the placement planner

**Files:**
- Create: `crates/torsion-plan/` (`src/lib.rs`, `tests/plan.rs`); add it to the workspace
- Modify: `crates/torsion-cli` (`serve`, `bench`: build a placement for MoE models; `--ram-budget`)

**Interfaces:**
- Produces:
  - `pub struct ModelLayout { dense_vram_bytes: u64, n_moe_layers: u32, n_experts: u32, expert_bytes: Vec<u64> /*
    per layer */, table_bytes: u64, kv_bytes_per_token: u64 }`, built by
    `ModelLayout::from_gguf(&torsion_gguf::GgufModel)`. For qwen4exp the trunk's 40 MoE layers are planned; layer
    40 (MTP) is not loaded in M3.
  - `pub struct PlanRequest { ctx: u32, ram_budget: Option<u64>, vram_reserve: u64 }`.
  - `pub fn plan(hw: &torsion_hw::HwProfile, layout: &ModelLayout, engine_vram: u64, req: &PlanRequest) ->
    Result<Plan, PlanError>`.
  - `Plan { vram_expert_bytes, ram_expert_bytes, expert_tier: Vec<u8>, ctx: u32, notes: Vec<String> }`.
- Rules (spec §6.4 1-4 and 6, ruling M3-R5):
  - VRAM: the engine's need plus the reserve first, then the expert cache, which must hold at least one layer's
    256 experts (else `PlanError::DoesNotFit`).
  - RAM: available minus 2 GB (or `ram_budget`), filled with the lowest expert ids per layer; the rest go to the
    file tier.
  - Context: the largest power of two not above the request that fits, never below 32768, with a note.

- [ ] **Step 1: Write the failing tests** on synthetic profiles:
  - `author_machine_q4` (8.6 GB VRAM, 20.3 GB available RAM): about 18.3 GB of RAM tier, the rest file tier, cache
    ≥ one layer;
  - `big_gpu_everything_in_vram`;
  - `ram_budget_override`;
  - `too_small_vram_does_not_fit`;
  - `context_falls_back_to_power_of_two`;
  - `tiers_are_exclusive_and_cover_every_expert`.
- [ ] **Step 2: Implement until they pass; wire the CLI.**
- [ ] **Step 3: Commit** `feat(plan): placement planner for VRAM, RAM and file expert tiers`.

### Task 6: `qwen4exp/cuda` part 1: loader, hyper-connections, GDN, attention, output (dense trunk)

**Files:**
- Create:
  - `native/engines/qwen4exp/qwen4exp_cuda.cu` (register it in the plugin's engine list and CMake);
  - `native/core/ref/qwen4exp_ref.{h,cpp}`: a scalar reference of each op, facts §3, in f32;
  - `native/tools/qwen4exp_check/check_ops.cu`: GPU vs reference on random data.
- Test: `crates/torsion-sys/tests/qwen4exp_gpu.rs` (env `TORSION_QWEN4_GGUF` = shard 1)

**Interfaces:**
- Produces:
  - the engine descriptor `qwen4exp` (backend `cuda`, architecture `qwen4exp`, `min_compute` 80) with tunables
    `pf_cols` (default 2048, range 16..4096) and `gemv_cols` (column tile, range 1..16);
  - a two-shard loader from `placement.files`; dense trunk weights in VRAM; `token_embd` in pinned RAM with one
    row per token;
  - kernels:
    - `hc_mix` (facts §3.2), `hc_combine` (§3.3) and the output mixer (§3.5);
    - GDN with the merged `[qkv|z]` and `[beta|alpha]` weights and the sigmoid output gate (§3.7, reusing
      qwen35's `k_conv` / `k_gdn`);
    - gated attention with GQA ratio 8 and an fp16 KV cache (§3.8 "Attention proper"; the indexer comes in Task 9:
      attention is dense here).
  - Until Task 8 the MoE block is computed by a temporary path: the shared expert, plus the routed experts read
    through the host I/O with no cache. The engine already produces real logits.
- Reuses: qwen35's `k_attn_prep`, `k_silu_quant`, q8_1 quantization, argmax and graph capture, extended for GQA 8.

- [ ] **Step 1: Write the failing harness checks:** each op against `qwen4exp_ref` on random data, within a
  relative tolerance of 1e-5 for float reductions, bitwise for integer dots and pure elementwise ops.
- [ ] **Step 2: Implement the ops until the harness passes.**
- [ ] **Step 3: Write `qwen4exp_loads_and_reports_info`** (vocab 248320, `n_layers` 40, `has_mtp` 0). Then
  `qwen4exp_short_prompt_matches_llama` on the 96-token "implement" prompt: 64 greedy tokens equal the reference.
  This needs Tasks 7-8 as well, so it is `#[ignore]`d with a note until Task 8 lands.
- [ ] **Step 4: Commit** `feat(qwen4exp): engine skeleton with hyper-connections, GDN and gated attention`.

### Task 7: The n-gram embedding (PLE) at layer 1

**Files:**
- Modify: `native/engines/qwen4exp/qwen4exp_cuda.cu`, `native/core/ref/qwen4exp_ref.{h,cpp}`,
  `native/tools/qwen4exp_check/check_ops.cu`
- Create: `bench/ple_hash_ref.py`, an independent Python port of facts §3.6's row hash
- Test: `crates/torsion-sys/tests/qwen4exp_gpu.rs`

**Interfaces:**
- Produces:
  - a host-side `ple_rows(tokens, rank, rows[16])` following facts §3.6 exactly: the cut on 248044, NULL before the
    sequence start, wrapping u64 multiply-xor, then `% V[h] + O[h]`;
  - row reads through `io.read_at(1, 192 + row × row_bytes, row_bytes)`, then IQ4_NL / Q8_0 row dequant;
  - BF16 `ple_key` / `ple_value` GEMVs, the gate, grouped norms, and a depthwise conv with dilation 3 over a 9-token
    `nv` history kept per sequence. The history is reset at sequence start; snapshot and rollback hooks are left
    in place for M6.

- [ ] **Step 1: Write the failing tests.**
  - `ple_rows_match_python_port`: the first 300 tokens of each Task 1 prompt, plus synthetic sequences with 248044
    at ranks 0, 1, 2 and mid-sequence, give the same 16 rows as `bench/ple_hash_ref.py`.
  - A harness check of the PLE block against the reference.
- [ ] **Step 2: Implement until they pass.**
- [ ] **Step 3: Commit** `feat(qwen4exp): n-gram embedding injection at layer 1`.

### Task 8: MoE and the expert tiers

**Files:**
- Modify: `native/engines/qwen4exp/qwen4exp_cuda.cu` (MoE, slot cache, RAM tier, copy stream, stats),
  `native/core/ref/qwen4exp_ref.*`, `native/tools/qwen4exp_check/check_ops.cu`
- Test: `crates/torsion-sys/tests/qwen4exp_gpu.rs`

**Interfaces:**
- Produces:
  - a fused router step: F32 GEMV, softmax, top-8 (lower index wins ties) and normalized weights, all on the GPU;
  - the routed ids for the current columns copied to pinned host memory once per MoE layer;
  - a per-layer expert manager:
    - VRAM slots of one expert each (gate, up, down; sized from the layer's types) behind a GPU indirection table;
    - LFU with aging (aging is a tunable);
    - a pinned RAM tier allocated in chunks, falling back on failure (Global Constraints);
    - file-tier misses read with `read_at` into a pinned staging buffer, then copied;
    - all H2D copies on a separate stream, with an event before the expert GEMVs;
  - grouped expert GEMVs over the columns routed to each expert (the per-column order is unchanged), a weighted
    sum in selection order, and the shared expert with its sigmoid gate;
  - `expert_stats` filled (hits and bytes by tier, stall ms, per-layer hits).

- [ ] **Step 1: Write the failing tests.**
  - A harness check of the router (including forced ties) and of one MoE layer against the reference.
  - `qwen4exp_placement_does_not_change_bits` (GPU): one prompt's prefill logits sha256 are identical under:
    - the planner's placement on this machine;
    - a VRAM cache of exactly one layer;
    - a RAM budget forcing a third of the experts to the file tier.
  - `qwen4exp_expert_stats_add_up`: hits across tiers equal 8 × columns × 40 layers.
  - `qwen4exp_tiny_ram_budget_fails_cleanly`.
- [ ] **Step 2: Implement until they pass. Un-ignore `qwen4exp_short_prompt_matches_llama`; it passes.**
- [ ] **Step 3: Commit** `feat(qwen4exp): MoE with VRAM slot cache, pinned RAM tier and file-tier reads`.

### Task 9: The QSA indexer

**Files:**
- Modify: `native/engines/qwen4exp/qwen4exp_cuda.cu`, `native/core/ref/qwen4exp_ref.*`,
  `native/tools/qwen4exp_check/check_ops.cu`
- Test: `crates/torsion-sys/tests/qwen4exp_gpu.rs`

**Interfaces:**
- Produces, per attention layer (facts §3.8):
  - raw indexer keys (BF16 `k_proj`, fp16 storage) from token 0;
  - pooled keys when a block completes (fp16; layout is the builder's call, e.g. compact: one pooled key per block
    plus the open block's raw keys);
  - while blocks > 512: indexer queries, ReLU-sum scores, top-512 blocks (ties to the lower index), and sparse
    attention over the picked blocks' cells plus the open block, shared by the layer's 16 heads;
  - dense attention otherwise.
  The KV size per token (facts §4) feeds `vram_bytes`.

- [ ] **Step 1: Write the failing tests.**
  - A harness check of scoring, top-k with forced ties, and sparse attention against the reference at sequence
    lengths 2050, 2051, 2052, 2053 and 3000.
  - `qwen4exp_long_prefill_is_chunk_independent` (GPU): the "write tests" prompt's prefill logits are identical at
    `pf_cols` 2048, 1000 and 130 (boundaries inside blocks).
- [ ] **Step 2: Implement until they pass.**
- [ ] **Step 3: Commit** `feat(qwen4exp): QSA sparse attention indexer`.

### Task 10: Integration, the gate, and the perf log

**Files:**
- Modify:
  - `crates/torsion-cli` (`serve` / `bench` run qwen4exp with a placement);
  - `crates/torsion-catalog/catalog.toml` (`kv_bytes_per_token_fp16` corrected per facts §4; engine `qwen4exp`
    validated for Q4_K_M);
  - `bench/llama_match.py` (split GGUF, `--reference`), `bench/data/qwen4_35b_reference.json` (Torsion's own
    `logits_sha256` / `prefill_logits_sha256` per task), `docs/perf/2026-12-18-qwen4exp.md`, CONTRIBUTING.md,
    README.md (qwen4exp status).
- Test: `crates/torsion-sys/tests/qwen4exp_gpu.rs`

- [ ] **Step 1: Write the failing tests.**
  - `qwen4exp_matches_llama_on_all_prompts`: 64 greedy tokens on each of the six prompts equal the reference.
  - `qwen4exp_prefill_matches_forward`: on "implement", prefill and a token-by-token forward agree on every
    argmax and within 1e-3 on the last logits (ruling PF1).
  - `qwen4exp_prefill_is_bit_identical_across_tunables`: `pf_cols` 64 / 130 / 1000 / 2048 and every `gemv_cols`.
  - `qwen4exp_logits_match_reference`: the frozen shas.
- [ ] **Step 2: Run `bench/llama_match.py` against `torsion serve`: 6/6.**
- [ ] **Step 3: Measure and log** (`docs/perf/2026-12-18-qwen4exp.md`), for Q4_K_M at `--ctx 32768`:
  - decode tok/s per prompt (greedy);
  - prompt tok/s;
  - VRAM, pinned RAM and file-tier bytes;
  - per-layer hit rates by tier;
  - stall time.
  Compare with llama.cpp's 31.5 tok/s, recorded as is (M3 has no speed gate). Also say whether Q6_K loads and runs
  through the file tier, not gated.
- [ ] **Step 4: Commit** `feat(cli): serve and bench qwen4exp`, `test(qwen4exp): pin logits and the llama.cpp gate`,
  `docs(perf): qwen4exp M3 results`.
