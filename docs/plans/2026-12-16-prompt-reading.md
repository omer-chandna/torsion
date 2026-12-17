# Prompt Reading Speedup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the `qwen35` engine read prompts at least as fast as llama.cpp on the six coding prompts, and short
chunks (restored prefixes) at least as fast as before the chunking-exact fix, with every output bit-identical to the
engine at `62cde6a`.

**Architecture:** Three exact changes to the prefill path in `native/engines/qwen35/qwen35_cuda.cu` and
`native/cuda/qgemm.cuh`: chunk lengths in whole token tiles, a tile shape per chunk length that fills the GPU, and
new Q4_K / Q6_K int8 GEMM kernels that unpack weights once per block into shared memory and feed `ldmatrix`, with
the current kernels' per-output accumulation order and float expressions. A frozen per-prompt sha256 of the prefill
logits pins bit-identity; a timing example and an interleaved script measure against `llama-bench`.

**Tech Stack:** CUDA C++17 (sm_80+, built via CMake from `crates/torsion-sys/build.rs`), Rust 2024 GPU tests,
Python 3 bench scripts, Nsight Compute 2025.1.1 for per-kernel timing.

**Spec:** `docs/specs/2026-12-16-prompt-reading-design.md` (parent: `docs/specs/2026-12-12-torsion-design.md`).

## Global Constraints

- Bit-identical output: prefill logits of every prompt, at every tunable combination the tests exercise, equal the
  frozen sha256s in `bench/data/qwen38_9b_reference.json` (added in Task 1 from the engine at `62cde6a`); the greedy
  references and `logits_sha256` stay unchanged; `bench/ab_qwen35.py` passes (ratio >= 0.97, tokens equal).
- No change to decode, verify or MTP kernels; the GEMV path is untouched.
- A matrix's K-split count stays `prefill_splits` (fixed per matrix, independent of T): only tile shape and chunk
  boundaries may vary with T.
- Every chunk length `T` satisfies `1 <= T <= pf_cols` (prefill buffers are sized `pf_cols`); every kernel guards
  rows `>= rows` and columns `>= T`.
- Tunables keep their names and order (`descriptor_lists_qwen35_and_its_tunables`); new kernel configurations
  extend the `mmq_short` / `mmq_long` ranges, they do not add tunables. Every value in a tunable's range must be
  bit-identical (an autotuner may pick any).
- Environment: `source .superpowers/sdd/2026-12-14-m2-qwen35-engine/env.sh` (CMake, Ninja, `TORSION_CUDA_PATH`,
  `TORSION_QWEN35_GGUF`); llama.cpp at `C:\Users\OmerC\kernel-sanders\third_party\llama.cpp\build\bin` with
  `C:\Users\OmerC\kernel-sanders\.conda-cuda\Library\bin` on PATH; `ncu.exe` at
  `C:\Users\OmerC\kernel-sanders\.conda-ncu\Library\nsight-compute\2025.1.1\target\windows-desktop-win7-x64\ncu.exe`.
- Checks before every commit: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  the same with `--features cuda`, `cargo test --workspace`. GPU suites per CONTRIBUTING.md
  (`--ignored --test-threads=1`) for any task touching native code.
- Commits: conventional (`perf(qwen35): ...`, `test(...)`, `bench(...)`, `docs(perf): ...`), author is the repo's git
  user, no co-author or AI attribution lines anywhere. Never commit scratch files (`crates/*/tests/zz_*.rs`).
- Only one `qwen35` engine may exist per process: drop one before creating the next.

## Review Focus

1. Prompt lengths that are not tile multiples, tails of 1-127 tokens and T < BN: no out-of-bounds access (the
   tile-aligned spike first produced an illegal memory access by letting T exceed the remainder) and identical bits.
2. A restored prefix with 1, 7 or 70 tokens left: bitwise equal to a fresh prefill (existing
   `restore_*_equals_fresh` tests) and no slower than before this plan.
3. `pf_cols` values that are not multiples of 128 (the autotuner's range is 10..4096, e.g. 1000): chunks never exceed
   `pf_cols`, output identical.
4. Snapshots requested inside a chunk whose boundaries moved: the saved state still equals a prefill of exactly that
   prefix (`prefill_snapshot_restores_its_prefix`, `prefix_restore_equals_fresh`).
5. Every `mmq_short` / `mmq_long` value, including the new kernels, on the fused gate + up path (`glu_fused` 1) and
   unfused (`glu_fused` 0): identical bits.

Tests pinning these: Task 1 (`prefill_logits_match_reference`, `prefill_is_bit_identical_across_tunables`), Task 2
(tail and `pf_cols` cases in the same test, restore TTFT in `prompt_timing`), Tasks 3-4 (new config values join the
tunables test).

---

### Task 1: Bit-identity pins and prompt-speed measurement

**Files:**
- Modify: `bench/data/qwen38_9b_reference.json` (add `prefill_logits_sha256` per task)
- Modify: `crates/torsion-sys/tests/qwen35_gpu.rs` (two tests)
- Create: `crates/torsion-sys/examples/prompt_timing.rs`; Modify: `crates/torsion-sys/Cargo.toml` (`[[example]]`
  with `required-features = ["cuda"]`)
- Create: `bench/prompt_speed.py`
- Modify: `CONTRIBUTING.md` (the example and the script, one line each)

**Interfaces:**
- Produces: reference field `tasks[i].prefill_logits_sha256` (hex sha256 of the little-endian f32 logits returned by
  `prefill(prompt_ids, 0, &[], true)` with default tunables); test helper
  `prefill_sha(e: &mut NativeEngine, ids: &[i32]) -> String`; example output JSON
  `{"fresh": [{"name", "tokens", "ms"}], "restored": [{"left", "ms"}]}` on stdout, `ms` the minimum of `--reps`
  runs after one warm-up; `bench/prompt_speed.py --model <gguf> --llama-bin <dir> [--path-add <dir>] [--rounds 3]
  [--reps 5] [--output out.json]`.

- [ ] **Step 1: Freeze the sha256s.** From a build of `62cde6a` (the current tree's engine), compute the six
  prompt-end logit sha256s with default tunables and add them to each task of the reference JSON (keep the file's
  one-line `json.dumps(..., ensure_ascii=False)` format) and a `revisions` entry saying they pin prefill
  bit-identity.

- [ ] **Step 2: Write the tests.**

```rust
#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn prefill_logits_match_reference() {
    // default tunables: for every task, prefill_sha(prompt) == task.prefill_logits_sha256
}

#[test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN35_GGUF"]
fn prefill_is_bit_identical_across_tunables() {
    // For each override set, a fresh engine; every task's prefill_sha equals the reference.
    // Sets: [("pf_cols", 64), ("mmq_short", v)] for v in the mmq_short range;
    //       [("mmq_long", v)] for v in the mmq_long range;
    //       [("glu_fused", 0)]; [("pf_cols", 1000)]; [("pf_cols", 512)]; [("pf_cols", 4096)].
    // Ranges come from desc.tunables() (min..=max), so configs added later are covered automatically.
}
```

- [ ] **Step 3: Run them:** `cargo test --release --features cuda -p torsion-sys --test qwen35_gpu prefill_ --
  --ignored --test-threads=1`. Expected: both PASS (the engine already is chunk- and config-exact; if a set fails,
  stop and report: that is a pre-existing exactness bug, not something to freeze).

- [ ] **Step 4: Write `prompt_timing`.** Loads `TORSION_QWEN35_GGUF`; fresh prefill of each reference prompt;
  restored remainders 1, 7, 70 of the "refactor" prompt (prefill with a snapshot at `len - left`, then
  `restore(0)` + `prefill(ids, len - left, &[], false)` timed); flags `--reps N` (default 7) and `--set name=value`
  (repeatable, tunable overrides) so a kernel config can be timed against another.

- [ ] **Step 5: Write `bench/prompt_speed.py`.** Per round, alternating order: `cargo`-built
  `target/release/examples/prompt_timing` and `llama-bench -m <gguf> -p <the six prompt lengths> -n 0 -fa 1 -ngl 99
  -r <reps> -o json`; report per prompt length the median over rounds of tok/s for both and their ratio, the
  geometric means, and Torsion's restored TTFTs. Exit 0 always (it measures; the perf log records the result).

- [ ] **Step 6: Run** `python bench/prompt_speed.py ... --rounds 3` and keep its output for the perf log
  (`docs/perf/2026-12-16-prompt-reading.md`, created here with a "Before" section: the table, the commands, and
  the Nsight Compute breakdown from the design).

- [ ] **Step 7: Commit** (`test(qwen35): pin prefill logits bitwise across tunables`, then
  `bench(qwen35): prompt-reading timing against llama-bench`).

### Task 2: Tile-aligned chunks

**Files:**
- Modify: `native/engines/qwen35/qwen35_cuda.cu` (`prefill`, the chunk-length line; its comment)
- Test: `crates/torsion-sys/tests/qwen35_gpu.rs` (extend Task 1's override sets)

**Interfaces:**
- Consumes: Task 1's tests and `prompt_timing`.
- Produces: `int pf_chunk_len(const ak_q35_model* m, int rem)`: the next GEMM chunk length,
  `min(rem, pf_cols, roundup(ceil(rem / parts), tile))` with `parts = ceil(rem / pf_cols)` and `tile` the token tile
  of the configuration that chunk length will use (128 for `mmq_long` configurations 2+, 64 otherwise).

- [ ] **Step 1: Extend the test** with override sets `[("pf_cols", 200)]` and `[("pf_cols", 130)]` (chunks that
  round past the remainder and tails shorter than a tile). Run: PASS today (exactness does not depend on chunking).
- [ ] **Step 2: Implement `pf_chunk_len`** and use it in `prefill`. Update the "GEMM chunks are balanced" comment to
  say chunks are whole tiles except the last.
- [ ] **Step 3: Run** the full torsion-sys and torsion-runtime GPU suites: all PASS, including
  `prefill_is_bit_identical_across_tunables` and the restore tests.
- [ ] **Step 4: Measure** with `prompt_timing` against the Task 1 numbers (same session, back to back). Expected:
  the 2,368-token prompt ~1,318 -> ~1,215 ms; no prompt slower by more than noise (2%).
- [ ] **Step 5: Commit** `perf(qwen35): prefill chunks in whole token tiles`.

### Task 3: Q4_K int8 GEMM with unpacked shared-memory tiles

**Files:**
- Modify: `native/cuda/qgemm.cuh` (new kernel `k_mmq4u<BM, BN, S, GLU>` and its smem-size helper)
- Modify: `native/engines/qwen35/qwen35_cuda.cu` (`mmq_dispatch`, `glu_launch`, config table comment, the
  `mmq_short` / `mmq_long` tunable ranges)
- Modify: `crates/torsion-sys/tests/qwen35_gpu.rs` (nothing new: Task 1's test reads the ranges)

**Interfaces:**
- Consumes: `prefill_splits` (unchanged), `k_quant_x8` outputs (`xq8`, `xd8`, `xsd8`), the existing kernel argument
  list `(W, xq, xd, xsd, Y, rows, K, T, ldy, nsplit[, Wu])`.
- Produces: configurations 3+ of `mmq_dispatch` / `glu_launch` selecting `k_mmq4u` (and, after Task 4, `k_mmq6u`)
  at given BM / BN / stages; the config numbering is documented in the comment above `mmq_dispatch` with measured ms.

- [ ] **Step 1: Write the kernel.** Per stage the block copies the raw Q4_K bytes as today (`cp.async`), then unpacks
  them once into an int8 weight tile and a per-32 table of `ra = dm.x * (float)sc` and `rb = dm.y * (float)mn`
  (today's expressions, so the floats are equal), then warps load A and B fragments with `ldmatrix` and run
  `mma_s8_k32` and the epilogue `o = fmaf(ra * xd, i2f_small(c), fmaf(-rb, xs, o))`, sub-blocks in K order, exactly
  as `k_mmq4` lines ~890-905. The GLU variant keeps `k_mmq4<..., GLU>`'s row interleave and its
  `g * sigmoid(g) * u` expression. Split-K (`blockIdx.z`, `nsplit`) behaves as in `k_mmq4`.
- [ ] **Step 2: Wire it** as new `mmq_short` / `mmq_long` values (raise the tunables' max) and in `glu_launch`.
- [ ] **Step 3: Run** `prefill_is_bit_identical_across_tunables` (it now covers the new values): PASS. If it fails,
  the kernel's arithmetic differs: fix the kernel, never the reference.
- [ ] **Step 4: Measure** each configuration with `ncu` (`--metrics gpu__time_duration.sum --cache-control none
  --clock-control none`) on `prompt_timing` for the shapes of the model at T = 64, 128, 256, 512, 1024, against the
  current configurations. Record a table (matrix, T, old ms, new ms) in the task report.
- [ ] **Step 5: Commit** `perf(qwen35): Q4_K int8 GEMM on unpacked shared-memory tiles`. Defaults do not change
  yet (Task 5 picks them).

### Task 4: Q6_K int8 GEMM with unpacked shared-memory tiles

**Files:** as Task 3, kernel `k_mmq6u<BM, BN, S>`.

**Interfaces:** as Task 3; the Q6_K epilogue to keep is `k_mmq6`'s
`o = fmaf(rs * xd, i2f_small(c), o)` per 16-group, groups in `k_mmq6`'s order (`qgemm.cuh` ~1109-1112): per
128-wide stage the 16-groups k / 16 = 0, 2, 4, 6, 1, 3, 5, 7 (its loop runs `l / 16` outside the quarter `q`), not K
order; `rs` computed by today's expression.

- [ ] **Step 1-5:** as Task 3 for Q6_K (the config value selects both kernels by weight type, like today's
  `mmq_launch`). Commit `perf(qwen35): Q6_K int8 GEMM on unpacked shared-memory tiles`.

### Task 5: Pick configurations by chunk length; measure and log

**Files:**
- Modify: `native/engines/qwen35/qwen35_cuda.cu` (config choice per T; defaults of `mmq_short` / `mmq_long` and
  the T threshold between them if measurements call for it; `pf_chunk_len`'s tile)
- Modify: `crates/torsion-sys/tests/qwen35_gpu.rs` (defaults in `descriptor_lists_qwen35_and_its_tunables`)
- Modify: `docs/perf/2026-12-16-prompt-reading.md`, `README.md` if it quotes prompt speed

**Interfaces:** consumes Tasks 2-4.

- [ ] **Step 1: Choose** per chunk-length band (T <= 16, <= 64, <= 128, > 128) the fastest bit-identical
  configuration from the Task 3-4 tables, including small-tile configurations for 1-70-token chunks (restored
  prefixes). Encode it in the defaults; keep every older configuration selectable.
- [ ] **Step 2: Run** all GPU suites and `bench/ab_qwen35.py --rounds 3` (decode unchanged, tokens equal): PASS.
- [ ] **Step 3: Measure** `bench/prompt_speed.py --rounds 3` and the restored TTFTs. Targets: geometric-mean prompt
  tok/s >= llama-bench's at the same lengths; restored TTFT with 1 / 7 / 70 tokens left <= 21.3 / 24.2 / 61.6 ms
  (pre-P40). Record the results as they are, met or not, in the perf log's "After" section with the commands.
- [ ] **Step 4: Commit** `perf(qwen35): pick the int8 GEMM tile per chunk length` and
  `docs(perf): prompt reading against llama.cpp after the GEMM rework`.
