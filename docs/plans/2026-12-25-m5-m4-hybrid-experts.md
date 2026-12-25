# M5 + M4: hybrid CPU experts, SSD lookahead and tuner — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan
> task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Qwen4 35B-A3B `UD-Q4_K_M` decodes faster than llama.cpp's best setup on the author's PC (31.5 tok/s geomean),
and `UD-Q6_K` runs with its file reads predicted ahead.

**Architecture:** Experts missing from VRAM are computed on the CPU with kernels bit-identical to the GPU's. A decode
token's GPU work is queued ahead for all layers and synchronizes with the host through flags in mapped memory. File-tier
experts are read ahead by a router-based predictor. A tuner picks the settings per machine.

**Tech Stack:** Rust 2024 workspace; C++17 with AVX2 / AVX-512 intrinsics; CUDA 12.8 plugin; CMake from
`crates/torsion-sys/build.rs`.

**Spec:** `docs/specs/2026-12-25-hybrid-experts-design.md`, extending `docs/specs/2026-12-12-torsion-design.md`
(§6.4-§6.6, §6.10). Model facts: `docs/specs/2026-12-18-qwen4exp-facts.md`.

## Global Constraints

- Where an expert is computed or stored never changes a bit of any logit.
- The logit gate stays met: `qwen4exp_logits_are_within_llama_cpp_spread` (bound 0.3886, from
  `bench/data/qwen4_35b_logits.json`). Never edit the bound or the reference data.
- `qwen35` is untouched: no change to its translation unit or to functions it uses in `native/cuda/`.
- Nothing is written to disk during inference. File reads are read-only direct I/O.
- The compute stream never waits on the copy stream in a decode pass. A GPU wait gives up after 1 s.
- Portable: the static library builds and its tests pass on x86-64 Windows and Linux and on arm64 macOS (scalar path).
  AVX code is compiled per file and called only after a CPUID check (OS support for the registers included).
- Files are LF. Conventional commits, one concern each. No AI attribution anywhere. No personal paths in committed files.
- Never commit `crates/*/tests/zz_*.rs` or `.superpowers/`. Never delete `crates/torsion-sys/tests/zz_pf_profile.rs`.
- GPU jobs run one at a time.
- Every task ends with `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`, and for GPU code the `qwen4exp_gpu` suite, then a push and green CI.

## Review Focus

- A file read fails while the GPU is already waiting on later layers: the call returns `Status::Io` within 2 s and the
  next prefill gives the pinned logits (Task 5).
- Two columns of one pass choose the same expert, one of them the only user of a slot being replaced: results equal the
  one-column passes (Tasks 4, 5).
- A CPU without AVX-512, or without AVX2: the same bits, slower (Task 1).
- Less RAM free than planned at load: experts are demoted to the file tier, never a crash or heavy paging (Task 6).
- The engine is destroyed while the pool is parked or a background copy is in flight: no hang (Tasks 3, 5).

---

### Task 1: CPU matrix kernels

**Files:** Create `native/cpu/expert_kernels.h`, `expert_scalar.cpp`, `expert_avx2.cpp`, `expert_avx512.cpp`,
`dispatch.cpp`, `native/include/torsion/cpu.h`, `crates/torsion-sys/src/cpu.rs`. Modify `native/CMakeLists.txt`,
`crates/torsion-sys/src/lib.rs`. Test: `crates/torsion-sys/tests/cpu_kernels.rs`.

**Interfaces — produces** (`namespace torsion::cpu`):
- `enum class Isa { Scalar = 0, Avx2 = 1, Avx512 = 2 }; Isa best_isa();`
- `struct ActBlock` (one 256-value super-block of activations, permuted, with sums and scales);
  `void prepare_acts(const int8_t* xq, const float* xd, int K, ActBlock* out);`
- `void gemv(Isa, int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y,
  int row0, int row1, int K);` writes `y[row0..row1)`; codes `kQtQ8_0, kQtQ4_K, kQtQ5_K, kQtQ6_K, kQtIQ4_XS`.
- C test entry in `torsion/cpu.h`: `torsion_status torsion_cpu_gemv(int32_t isa, int32_t code, const uint8_t* w,
  const int8_t* xq, const float* xd, float* y, int32_t row0, int32_t row1, int32_t k)`, `isa = -1` for the reference
  (`akd::ref::qgemv_ll_dot`), `TORSION_ERR_UNSUPPORTED` for an ISA this CPU lacks; `int32_t torsion_cpu_best_isa(void)`.

- [ ] Write failing tests: for every code, K in {512, 2048} (also 256 and 768 for odd super-block counts), 64 rows of
  random blocks with finite fp16 scales, every supported ISA: `y.to_bits()` equals the reference on every row; and
  extremes (activations all -127 / 127, all-zero scales).
- [ ] Implement. `native/core/ref/quant_ref.cpp` joins the static library. FTZ/DAZ are not touched here.
- [ ] Tests pass; commit `feat(cpu): add bit-exact AVX2 and AVX-512 expert matrix kernels`.

### Task 2: One expert activation for CPU and GPU

**Files:** Create `native/core/expert_act.h` (host + device inline functions). Modify
`native/engines/qwen4exp/qwen4exp_ops.cuh` (`k_swiglu_expert`), `qwen4exp_cuda.cu` (routed experts use it; the shared
expert keeps `k_swiglu`), `native/core/ref/qwen4exp_ref.*`, `native/tools/qwen4exp_check/check_ops.cu`,
`bench/data/qwen4_35b_reference.json` (`logits_sha256`, `prefill_logits_sha256` only). Create `native/cpu/expert_act.cpp`.

**Interfaces — produces:** `float expert_silu(float)`; `void expert_quant_block(const float v[32], int8_t q[32], float*
d)`; `void torsion::cpu::expert_swiglu_quant(Isa, const float* gate, const float* up, int8_t* q, float* d, int n)`.
Rules: exp(-x) by range reduction with two-part ln2 and an FMA Horner polynomial, `x` clamped to [-87, 87]; IEEE
division; results below the smallest normal are flushed to signed zero explicitly; `d` rounded to fp16 as now.

- [ ] Failing test in `cpu_kernels.rs`: every ISA equals scalar on 2^20 random and all special inputs (0, -0, ±87, ±1e30,
  subnormals); relative error of `expert_silu` against f64 at most 4 ulp on [-80, 80].
- [ ] `check_ops` compares `k_swiglu_expert` with the CPU function bitwise.
- [ ] Run the logit gate. **If the distance exceeds 0.3886, stop and report.** Replace the pinned hashes in one commit
  that says why they changed; the teacher-forced floor test must still pass unchanged.

### Task 3: Worker pool and expert batches

**Files:** Create `native/cpu/expert_pool.{h,cpp}`. Test entry in `torsion/cpu.h`; tests in `cpu_kernels.rs`.

**Interfaces — produces:**
- `struct ExpertJob { const uint8_t* w[3]; int code[3]; const int8_t* xq; const float* xd; float* out; };` (gate, up, down;
  one expert on one column; `out[2048]`)
- `class ExpertPool { explicit ExpertPool(int threads); void begin(); void run(const ExpertJob*, int n); void end();
  int threads() const; };` `run` takes part in the work and returns when all outputs are written. Workers spin between
  `begin` and `end` and sleep otherwise. Pinned to distinct physical cores where the OS allows it.

- [ ] Failing tests: `run` equals the scalar path bitwise for n in {1, 2, 3, 8, 40} and threads in {1, 2, 4, all};
  1,000 begin/run/end cycles; destruction while parked and right after `end` finishes within 1 s.
- [ ] Report us per expert against thread count on the author's PC (target: at most 45 us at 4 threads, activation
  included).

### Task 4: Grouped expert launches on the GPU

**Files:** Modify `qwen4exp_ops.cuh`, `qwen4exp_cuda.cu`, `native/tools/qwen4exp_check/check_ops.cu`.

**Interfaces — produces:** `k_expert_gemv_group<code, 2>` (gate + up) and `<code, 1>` (down): grid over (rows, pair), pair
p = (column, k) reads `ptrs[p]`, null = skip; `k_swiglu_expert_group`; output straight to `ybuf[column * 8 + k]`.

- [ ] Failing GPU check: grouped output equals the per-expert kernels bitwise for T in {1, 2, 7, 16}, every expert format,
  with random null entries (their `ybuf` rows untouched).
- [ ] The decode path (T <= `kMaxCols`) uses them; prompt chunks keep the per-expert path. Suite passes with unchanged
  hashes. Report decode ms per token before and after.

### Task 5: Hybrid decode pass

**Files:** Create `native/engines/qwen4exp/qwen4exp_hybrid.cuh` (handoff buffers, flags, post/wait/fetch kernels). Modify
`qwen4exp_cuda.cu`, `engine.h` + `engine.rs` (ABI v4: `torsion_expert_stats` gains `cpu_uses`, `cpu_ms`,
`promoted`), `crates/torsion-sys/tests/qwen4exp_gpu.rs`.

**Interfaces — produces:** tunables `expert_compute` (0 = GPU by copy, 1 = CPU, 2 = pseudo-random per use, a test hook;
default 1), `cpu_threads` (0 = min(4, physical cores)), `promote_max` (background copies per token, default 16).

- [ ] Failing GPU tests: decode logits over 32 tokens are bitwise equal for `expert_compute` 0, 1, 2 and `promote_max` 0,
  16, 256; `forward` of T = 1, 3, 16 columns likewise; a failed read during decode returns `Status::Io` within 2 s and
  the next prefill gives the pinned logits; destroy right after a decode step returns.
- [ ] Implement as the spec's "Decode pass", "VRAM cache in decode" and "Failures". Flush the queue
  (`cudaStreamQuery`) every few layers so Windows submits it.
- [ ] Report the per-token breakdown and `torsion bench`.

### Task 6: RAM tier beyond the pinning limit

**Files:** Modify `crates/torsion-plan/src/lib.rs`, `engine.h` (`torsion_placement.ram_pageable_bytes`), `io.rs`,
`qwen4exp_cuda.cu`, the serve and bench commands' placement output.

- [ ] Failing planner tests: on the author's profile with 20 GB free the plan pins at most the cap and puts the rest of
  the budget in ordinary memory; `--ram-budget` bounds the sum; with 8 GB free the total stays within free RAM less the
  margin; `Plan` prints both sizes.
- [ ] Failing GPU test: prefill hashes unchanged with every RAM-tier expert in ordinary memory.
- [ ] Available RAM is read again just before the tier is allocated; a shortfall demotes experts to the file tier.

### Task 7: The dense part

**Files:** Modify `qwen4exp_ops.cuh`, `qwen4exp_cuda.cu`.

- [ ] Measure each kernel of a decode pass, then fuse or overlap the largest gaps in this order, keeping a change only if
  it saves at least 0.3 ms per token: shared expert launched together with the routed group; gate + up of the shared
  expert; hyper-connection norm + down product; GDN input products; the n-gram read overlapped with layer 0.
- [ ] Hashes unchanged after each. One commit per kept change, with its measured saving in the message.

### Task 8: Asynchronous file reads

**Files:** Modify `crates/torsion-stream` (new `queue.rs`), `engine.h` (`torsion_host_io` gains `submit`, `poll`, `cancel`),
`io.rs`.

**Interfaces — produces:** `ReadQueue::new(files, depth)`, `submit(Request { file, offset, len, dst, tag })`,
`poll(&mut Vec<Completion>, wait)`. Overlapped I/O with a completion port on Windows; a `pread` thread pool elsewhere.

- [ ] Failing tests: 1,000 random unaligned reads at depth 32 equal the file; past-the-end reads complete with an error and
  the others still succeed; drop with reads in flight waits for them.

### Task 9: Lookahead

**Files:** Create `native/engines/qwen4exp/qwen4exp_lookahead.cuh`. Modify `qwen4exp_cuda.cu`, `engine.h` (stats:
`predicted`, `predicted_used`, `file_waits`), tests.

**Interfaces — produces:** tunables `lookahead` (0..2 layers, default 2), `lookahead_extra` (0..16 experts beyond 8).

- [ ] First measure, on the six prompts, the share of layer L+1's and L+2's experts found by: their routers on layer L's
  MoE input; the previous token's experts; both; with 0, 4 and 8 extra. Then the same with a fitted low-rank correction.
  Record the table. Keep the correction only if it adds at least 3 points at equal reads.
- [ ] Failing GPU tests: logits bitwise equal for `lookahead` 0, 1, 2; a failed prefetch is retried as a direct read; an
  engine without file-tier experts launches no predictor kernels.
- [ ] Implement with a RAM cache for read experts. Report Q6_K decode and per-layer hit rates before and after.

### Task 10: Usage profile and tuner

**Files:** Create `crates/torsion-tune/`, `crates/torsion-cli/src/commands/tune.rs`. Modify serve, bench, recommend and
`torsion-plan` (accepts per-expert use counts).

**Interfaces — produces:** `torsion tune <model> [--quick] [--force]`; cache file
`tune/<sha256 of key>.json` under the Torsion data directory with `{ key, tunables, expert_uses, decode_tok_s, created }`.

- [ ] Failing tests with the toy engine and a fake clock: the sweep picks the fastest setting; a candidate whose logits
  differ is rejected; a changed driver, model or version misses the cache; a damaged cache file is ignored with a warning.
- [ ] Planner test: with use counts, the most used experts of each layer get RAM first.
- [ ] serve and bench load the stored result; without one they use the defaults and print how to tune.
- [ ] Run it on the author's PC; it finishes within 3 minutes.

### Task 11: Results

- [ ] `torsion bench` for Q4_K_M (two runs) and Q6_K; llama.cpp's best setup measured again on the same day.
- [ ] `docs/perf/2026-12-25-hybrid-experts.md`, `AGENT_MEMORY.md`, `CONTRIBUTING.md`, spec milestone rows. State plainly
  any acceptance item that is missed.
- [ ] Whole-branch review, fixes, PR into `main`. The author merges.
