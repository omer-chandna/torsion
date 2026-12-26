# Torsion: design

Status: approved by the author · 2026-12-13

## 1. Intent

Torsion is an open source inference engine for running large language models on the hardware people already own.
You download one binary, it measures your machine, recommends models that will run well on it (Q6 by default,
with adjustable filters), downloads them, tunes its engines to your exact hardware when asked to, and serves an
OpenAI-compatible API that coding agents (OpenCode, Continue, Aider, ...) can use.

It exists to take what was done by hand in `qwen-coder-kernel` (one model, one GPU, 46 → 100-350 tok/s,
bit-identical to greedy) and make that level of optimization available to anyone, on hardware the author does not
own, for models that do not fit in VRAM. Like Magnitude (magnitudedev/magnitude), it spreads a model's weights
across VRAM, system RAM and NVMe, keeping hot weights close and streaming cold ones; unlike the published
techniques for streaming weights from flash, its lookahead prefetch must work without predictors co-trained with
the model or datacenter GPUs.

## 2. Goals, non-goals, anti-goals

### Goals (v1)

1. **One-binary install** on Windows x64 and Linux x64 with an NVIDIA GPU (RTX 20-series / sm_75 and newer). Users
   need the NVIDIA driver only, not the CUDA toolkit.
2. **Hardware-aware recommendations**: detect GPU, VRAM, PCIe link, CPU features, RAM and disk read speed; list
   models and quants with fit class, estimated speed and usable context; default filter Q6_K; all filters adjustable
   and persisted.
3. **Engines as plugins, tuned per machine**: an engine implements one model family on one backend; `torsion tune`
   sweeps those of its declared tunables that do not change the arithmetic, and keeps the fastest configuration whose
   output is bit-identical to the reference. Never on load (6.10).
4. **Tiered weight placement** across VRAM, RAM and SSD, with expert caching for mixture-of-experts (MoE) models.
5. **2-layer predictive lookahead** that prefetches experts from SSD → RAM → VRAM without co-trained predictors.
6. **GPU + CPU hybrid expert compute**: experts resident in VRAM run on the GPU, experts resident in RAM can run on
   the CPU in parallel; the autotuner picks per machine.
7. **Every qwen-coder-kernel technique carries over**: speculative decoding (MTP drafts, prompt-lookup drafts,
   draft policy v2, wide verify, replay-commit rollback), compressed KV cache (8-bit, and now 8-bit K + 4-bit V), prefix cache with recurrent-state
   snapshots, batched int8 tensor-core prefill, split attention.
8. **Two engines in v1**: `qwen35` (dense hybrid, ported from qwen-coder-kernel; the regression baseline) and
   `qwen4exp` (Qwen4 35B-A3B; the flagship target).

### Success criteria

Measured on the author's machine (RTX 4060 8 GB on PCIe 4.0 x8, Ryzen 5 7600X, 32 GB DDR5, Samsung 980 PRO NVMe):

- **Qwen4 35B-A3B at Q4_K_M: ≥ 75 tok/s** decode on the coding decode benchmark (the six prompts of
  qwen-coder-kernel's `benchmarks/decode_bench.py`, 256 tokens each) with speculative decoding, output
  token-identical to Torsion's own greedy decode. Measured as the geometric mean over the six prompts (the
  aggregate qwen-coder-kernel's draft-policy work used), per-prompt numbers reported, at `--ctx 32768` with the fp16
  KV cache, using the chat template's default mode (thinking on or off as the template defaults; if the template
  has a toggle, both are reported and the default-mode number is the gate). Model file: Unsloth `UD-Q4_K_M` (6.11).
- **Faster than everything else on the same machine and model file** (author's goal: "blow everything else out of
  the water"): decode tok/s on the coding benchmark and agent-turn latency both beat llama.cpp's best configuration
  (sweeps of `--n-cpu-moe N` / `-ot` expert offload, with its own MTP / speculative decoding enabled where
  supported) and Magnitude (if it runs this model on Windows or Linux with NVIDIA).
- **Agent turns, Qwen4 35B-A3B at Q4_K_M** (agent-session replay, 32K context): first turn with a 6K-token prompt
  ≤ 6 s; follow-up turns ≤ 0.5 s for ≤ 150 new tokens and ≤ 1 s for ≤ 750. Floor: follow-ups touch nearly every
  expert. The 20.7 GB of Q4 experts fit in VRAM + RAM once ~18 GB of RAM is free for them; any SSD-resident share
  is read each turn (~0.15 s per GB at 6.5 GB/s), overlapped with CPU compute of RAM-resident experts.
- **v1.0 ships only when every criterion here is met.** If measurements show a gap, more optimization work is
  pulled in (see M6) rather than lowering the bar.
- **`qwen35` engine within 3% of qwen-coder-kernel** on its own benchmarks, same logits hash for the same build
  flags.
- **Output agrees with llama.cpp** on the 6 benchmark prompts:
  - `qwen35`: greedy output matches for the first 64 tokens on 6 of 6 (same check as `benchmarks/llama_match.py`).
  - `qwen4exp`: the logits are no farther from llama.cpp's reference configuration than llama.cpp's two farthest
    recorded configurations are from each other (0.389). The distance is measured along the reference's 64 tokens of
    each prompt: the RMS over its top 20 tokens of the logit difference less its mean, averaged over the 384
    positions. Changed from the 64-token match on 2026-12-25 (author's decision), after measuring: llama.cpp's own
    configurations do not match each other for 64 tokens on this model (`docs/perf/2026-12-18-qwen4exp.md`).
- **Context, Qwen4 35B-A3B at Q4_K_M** (my proposal): ≥ 256K usable context on the author's machine, with decode at
  256K no more than 15% slower than at 32K, and the KV quality suite (§7) passing in the default KV mode.
- OpenCode completes a multi-step agent task against `torsion serve` with tool calls.

Q4_K_M is the target every criterion is judged on (author's decision, 2026-12-14: it was Q6_K, and was moved to
the quantization level of the 9B the M2 port is measured on). The same benchmark suites also run on Unsloth
`UD-Q6_K` and `UD-Q5_K_M` and are reported next to Q4_K_M (not gated), so `recommend` and the docs show the
measured speed / latency / fit trade-off between quants on the author's machine.

Back-of-envelope behind the 75 tok/s target (to be replaced by measurement): per token Qwen4 reads ~2.3 GB of
non-expert weights (mostly Q8_0 in the Unsloth file; VRAM, ~10 ms) plus 8 routed experts × 40 layers × ~2 MB ≈
0.65 GB of expert weights (20.7 GB of experts in total at `UD-Q4_K_M`, which keeps some experts above 4 bits), of
which only ~3 GB (~15% of all experts) can be cached in VRAM. llama.cpp's best on this file is 31.5 tok/s
(`docs/perf/2026-12-14-baselines.md`; 27.9 at Q6_K). Plain greedy is therefore expected to top out at
~35-50 tok/s; reaching 75 requires speculative decoding amortizing the non-expert read across verified columns and
code-heavy prompts reusing experts across columns.

### Non-goals (v1)

- Splitting one model across several GPUs, or across machines.
- Vision / video input (Qwen4's vision encoder is skipped; text only).
- Training or fine-tuning.
- Serving many concurrent users with batched scheduling: one generation at a time; other requests queue.
- Vulkan, ROCm, Intel GPU backends.
- A desktop GUI.

### Anti-goals (failure even if it "works")

- Speculative output that differs from greedy. Speed claims always come with token identity.
- Recommending a model/quant that then fails to load, runs out of memory, or runs far below its estimate.
- Writing to the SSD during inference (no swap files, no write-back caches, no KV cache on disk): streaming is
  read-only.
- Phoning home: no telemetry; network access only for model downloads the user asked for.
- Requiring a compiler or CUDA toolkit on the user's machine.

## 3. Constraints

- Model format: GGUF (download from Hugging Face, or run in place from Ollama / LM Studio / llama.cpp / HF cache).
- Author can verify: NVIDIA (RTX 4060), AMD CPU (Zen 4, AVX-512), Apple Silicon. Intel CPUs are covered by CI
  correctness tests only.
- The author's GPU sits on PCIe 4.0 x8 (~13 GB/s effective host→device): streaming design must not assume x16.
- Correctness discipline from qwen-coder-kernel is a hard constraint: measure before optimizing, kernel-only
  harnesses with bit-equality checks, interleaved A/B benchmark runs, frozen benchmark inputs, and every test
  shown to fail on a deliberately broken build.
- SDLC: work on feature branches, one concern per commit, pull requests into `main`, CI green before merge.
  Commits carry no AI co-author trailers.

## 4. Approaches considered

### 4.1 Language and packaging — **chosen: A**

| | Approach | Trade-off |
|---|---|---|
| **A** | **Rust host + C++/CUDA (later Objective-C++/Metal) engines behind a C ABI** | One static binary per platform; Rust is a good fit for the CLI, downloads, planner, async SSD streaming and HTTP server. Kernels port from qwen-coder-kernel almost unchanged. Cost: two build systems (cargo drives CMake). |
| B | C++ everything (llama.cpp style) | One language and build, but CLI, HF downloads, HTTP server and JSON/TOML handling all hand-written in C++. |
| C | Python host (as in qwen-coder-kernel) | Fastest start, but "download and run" becomes "install Python + pip", against the goal. |

Chosen by the author. Grounding: in qwen-coder-kernel all performance-critical logic (speculative decoding, prefix
cache, kernels) is already in C++/CUDA; the Python host is ~1.1k lines of bindings, tokenizer and server.

### 4.2 Where routed experts outside VRAM are computed — **chosen: both A and B in v1**

| | Approach | Trade-off |
|---|---|---|
| A | GPU only: missing experts stream SSD → RAM → VRAM, lookahead hides the copies | One compute device; misses cost PCIe x8 bandwidth. |
| B | GPU + CPU hybrid: GPU computes cached experts, CPU computes RAM-resident experts in parallel (AVX-512 / AVX2) | Misses read RAM at ~60 GB/s instead of PCIe at ~13 GB/s, but needs CPU MoE kernels and a GPU↔CPU handoff per layer. |

The author requires both: hybrid CPU compute is a core capability, not a later option. The planner treats "compute
location" as a per-tier placement decision and the autotuner picks per machine (and may differ between decode,
verify and prefill).

### 4.3 Engines — **chosen: plugins with autotuning inside**

Alternatives were "autotune a fixed set of kernels" (A) and "generate a specialized engine per GPU via runtime
compilation" (B). Chosen: engines are hand-written plugins per (model family, backend), each declaring tunables
that Torsion autotunes per machine. Runtime-generated engines may later become one kind of engine.

## 5. What the user sees

```
torsion hw                         # what Torsion detected
torsion recommend                  # default: --quant q6_k
torsion recommend --min-quant q4_k_m --fit gpu+ram --min-speed 40 --family qwen4
torsion pull qwen4-35b-a3b:q6_k    # download (resumable) + verify hash
torsion models                     # downloaded + discovered local GGUFs
torsion tune qwen4-35b-a3b:q6_k    # measure the fastest settings, --quick or --force to redo
torsion serve [--port 8090] [--ctx 262144] [--kv k8v4|kv8|fp16]
torsion bench <model> [--suite coding]
```

`torsion recommend` output, one row per (model, quant):

```
MODEL              QUANT   SIZE    FIT            EST. SPEED   CONTEXT   ENGINE
qwen4-35b-a3b      Q6_K    51.0G   gpu+ram+ssd    ~45 tok/s*   128K      qwen4exp/cuda
qwen4-35b-a3b      Q4_K_M  35.2G   gpu+ram+ssd    ~55 tok/s*   128K      qwen4exp/cuda
qwen3.8-9b         Q4_K_M   5.8G   gpu            ...
* estimate; replaced by measured numbers after `torsion tune`
```

(Qwen4 sizes include the 21.8 GB / 11.5 GB n-gram table, which is read a few rows per token and lives on SSD; see
6.11. Illustrative rows; the estimator produces the real ones.)

Fit classes: `gpu` (all weights in VRAM, except embedding-style tables that are read a few rows per token: token
embedding, n-gram / per-layer embedding tables), `gpu+ram`, `gpu+ram+ssd`, `doesn't fit` (hidden unless
`--fit any`).
Filters: `--quant`, `--min-quant`, `--max-quant`, `--fit`, `--min-speed`, `--family`, `--license`, `--min-ctx`.
Defaults live in `~/.torsion/config.toml` (`%APPDATA%\torsion\config.toml` on Windows) and are editable with
`torsion config set recommend.quant q5_k_m`.

The catalog (models Torsion has an engine for, with HF repo, file names, sizes and hashes) is a TOML file in the
repo, embedded in the binary and refreshable from the repo's `main` branch. Any local GGUF whose architecture has an
engine is also listed.

## 6. Architecture

```
┌──────────────────────────── torsion (Rust binary) ─────────────────────────────┐
│ cli ─ hw ─ catalog/recommend ─ fetch ─ gguf ─ tokenizer/template ─ server     │
│                 │                                     │                         │
│              planner ──── tune ──── runtime (generation loop, spec decoding,    │
│                 │                    draft policy, prefix-cache index)          │
│              stream (SSD→RAM, lookahead)                                        │
└─────────────────┬──────────────────────────────────────────────────────────────┘
                  │ C ABI (include/torsion/engine.h)
┌─────────────────┴──────────────────────────────────────────────────────────────┐
│ native (C++): engine registry · cpu_ref backend · cuda backend · (metal later) │
│ engines: qwen35/cuda, qwen4exp/cuda, qwen4exp/cpu (hybrid expert kernels)       │
└────────────────────────────────────────────────────────────────────────────────┘
```

### 6.1 Repository layout

```
Cargo.toml                 # workspace
crates/
  torsion-cli/             # binary: argument parsing, commands
  torsion-hw/              # hardware detection + micro-benchmarks
  torsion-gguf/            # GGUF parsing (metadata, tensor table), mmap
  torsion-catalog/         # catalog.toml, recommendation + speed estimator
  torsion-fetch/           # HF downloads, local GGUF discovery (Ollama, LM Studio, llama.cpp, HF cache)
  torsion-tokenizer/       # BPE from GGUF metadata, chat templates (minijinja), tool-call parsing
  torsion-plan/            # placement planner
  torsion-stream/          # direct-I/O SSD reader, RAM tier, prefetch queue
  torsion-runtime/         # generation loop, speculative decoding, prefix cache index, sampling
  torsion-tune/            # autotuner + tuning cache
  torsion-server/          # OpenAI-compatible HTTP server (axum), streaming, tool calls
  torsion-sys/             # FFI bindings to the native library, build.rs drives CMake
native/
  include/torsion/engine.h # the engine C ABI
  core/                    # registry, CPU reference ops (scalar, used for parity)
  cuda/                    # shared CUDA kernels (dp4a GEMV, int8 MMQ, attention, delta rule, ...)
  cpu/                     # AVX2 / AVX-512 kernels (expert FFN first)
  engines/qwen35/          # ported from qwen-coder-kernel
  engines/qwen4exp/
bench/                     # benchmark suites + frozen inputs
docs/
```

### 6.2 Engine ABI

An engine is registered in the native library with a descriptor:

- `name`, `backend` (`cuda` | `cpu` | `metal`), accepted GGUF `general.architecture` values, supported tensor
  quant types.
- `tunables`: list of `{name, kind (int | enum | bool), allowed values, default}`. Examples: GEMM tile config,
  split-K limit, GEMV↔GEMM column threshold, attention slice tiers, prefill chunk size, expert cache policy,
  CPU expert thread count, compute location per tier.
- `memory_requirements(model_meta, ctx, tunables)` → bytes of device scratch, KV cache bytes per token, recurrent
  state bytes, so the planner can budget.

Instance operations (all synchronous from the host's point of view, stream-ordered inside):

- `create(model, placement_map, tunables)` / `destroy`.
- `forward(tokens[], positions[], n, out_logits_mode)`: runs n columns (1 = decode, k = verify, large = prefill
  chunk). Returns logits for requested columns.
- `mtp_draft(n_draft)` → draft tokens (engines with an MTP head).
- `commit(n_accepted)`: replay-commit rollback of recurrent state and KV after verification.
- `snapshot(slot)` / `restore(slot)` / `drop(slot)`: prefix-cache snapshots (recurrent state + KV length),
  including snapshots at arbitrary columns inside a prefill chunk.
- `expert_hooks`: the engine calls back into Torsion's expert manager at each MoE layer with the routed expert ids
  for the current columns, and exposes the per-layer router weights + hidden state so the lookahead predictor can
  run (see 6.5). The hybrid CPU path is implemented through these hooks.
- `profile()`: per-kernel-group timings, as in qwen-coder-kernel.

**My call:** the generation loop, draft policy (v2: acceptance by n-gram match length, optimized lookup length,
agreement gate), prompt lookup and prefix-cache index move from C++ into Rust (`torsion-runtime`) so they are shared
by every engine and testable on CPU. A speculative round is ~20-40 ms, so per-round FFI cost is negligible. The
kernels behind verify (wide verify, split attention) stay in the engine. Logits hashes before and after the move
must match.

### 6.3 Hardware detection (`torsion-hw`)

- NVIDIA: driver API (`cuDeviceGetAttribute`) + NVML (via dynamic loading, so no toolkit needed): name, compute
  capability, VRAM total/free, SM count, memory bus width/clock, PCIe gen/width.
- CPU: vendor, model, cores/threads, AVX2 / AVX-512 / AVX-512-VNNI / AMX flags (`cpuid`).
- RAM: total and currently available.
- Disk: for the model directory's drive, a 2-second direct-I/O read benchmark (sequential 4 MiB and random 2.5 MiB
  reads) — cached per drive.
- Micro-benchmarks (cached, `torsion hw --measure` to refresh): GPU memory bandwidth, host→device copy bandwidth
  (pinned), CPU memory bandwidth.

### 6.4 Placement planner (`torsion-plan`)

Inputs: hardware profile, model tensor table, engine memory requirements, requested context and KV mode, expert
usage profile (if one exists), tunables. Output: a placement map — for every tensor (and every expert slice) a tier
(`vram`, `ram`, `ssd`) and, for RAM-resident experts, a compute location (`gpu` via copy, `cpu`).

Rules:

1. Reserve VRAM for scratch, recurrent state and the VRAM part of the KV cache (6.8). **Maximize RAM residency of
   experts (author's direction):** the RAM budget is the RAM available at load time minus a 2 GB safety margin
   (`--ram-budget` / `config.toml` override). Every byte of expert kept in RAM instead of on SSD shortens agent
   follow-up turns, which touch nearly every expert.
2. Non-expert weights (attention / DeltaNet, shared expert, routers, norms, lm_head) go to VRAM. The token embedding
   stays in pinned RAM (one row per token is copied), as in qwen-coder-kernel.
3. Remaining VRAM becomes the **expert cache**: fixed-size slots, empty at first and filled on demand with the experts
   that are used (LFU with aging). If every expert fits, all are loaded at the start and stay.
4. Remaining RAM holds experts from the start: the most used ones of each layer by the usage profile (5.), without one
   those with the lowest numbers (pinned up to the OS's limit, so copies are DMA; ordinary memory beyond it). The rest
   stay on SSD.
   **Tiers are exclusive** (my call): an expert cached in VRAM does not also occupy RAM. Promoting an expert to VRAM
   swaps the evicted one back into the freed RAM slot (a device→host copy, never an SSD write). On the author's
   machine this keeps all 20.7 GB of Q4 experts in VRAM + RAM once ~18 GB of RAM is free for them (about 15 GB was
   on 2026-12-14); Q6's 26.1 GB always leaves several GB on SSD.
   Risk for the builder to measure early: very large pinned allocations on Windows (WDDM); fall back to a pinned
   staging ring + pageable RAM tier if pinning 20 GB fails or slows the system.
5. Usage profile: recorded by `torsion tune` on its calibration prompts (code and prose, none of them from the
   benchmark's suite), as the number of passes that used each expert. It orders the RAM tier and nothing else.
6. If nothing fits even with SSD streaming (e.g. VRAM cannot hold non-expert weights + minimum context), the fit
   class is `doesn't fit` and `recommend` hides it.
7. Dense models (no experts) in v1 must fit their layers in VRAM; only their embedding tables go to RAM. Offloading
   dense layers to the CPU (reusing the M5 CPU kernels) is after v1 (my call).
8. Embedding-style tables read a few rows per token (n-gram / per-layer embeddings) are placed on SSD by default
   (RAM if it is spare) and prefetched exactly (6.5).

The catalog lists only (model, size, quant) combinations an engine has been validated on. Other local GGUFs of a
supported architecture (e.g. Qwen3.8 27B, also `qwen35`) are listed as `untested` and never recommended; they load
only with `--allow-untested` (my call).

Context: like Magnitude, if the requested context does not fit, use the largest power-of-two context that does,
never below 32K, and say so.

### 6.5 SSD streaming and 2-layer lookahead (`torsion-stream`)

**Reading.** Read-only direct I/O on the GGUF in place: `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`
(Windows; IoRing where available), `O_DIRECT` + io_uring (Linux), `pread` thread pool fallback. GGUF stores each
layer's experts as 3-D tensors (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`), so one expert is three
contiguous slices; reads are expanded to 4 KiB alignment. No repacking in v1 (my call; a repacked expert-contiguous
cache file is a later tunable if measurements show three reads per expert cost too much).

**As built and measured** (`docs/specs/2026-12-25-hybrid-experts-design.md`, "File tier" and "Lookahead"): what helps most
is keeping read experts in a RAM cache and reading all experts a layer lacks at once; prediction adds 1 to 2 % on the
reference machine. By default it looks one layer ahead and reads the top 8; the previous token's experts are left out,
because the cache still has them, and the fitted correction is not built. The paragraphs below are the original plan.

**Lookahead predictor (training-free).** At MoE layer L, once the layer's input hidden state h_L is known, the
predictor applies the routers of layers L+1 and L+2 (with their pre-norms) to h_L and takes their top-k. Rationale:
the residual stream changes slowly between adjacent layers, so a later layer's router applied to an earlier hidden
state is a strong guess, with no extra trained weights. Improvements, each measured by hit rate before adoption:

1. **Widened top-k**: prefetch the top-(8 + w) for layer L+2 and top-(8 + w') for L+1 (w, w' tunables).
2. **Temporal reuse**: experts chosen for the previous token at the same layer are cheap candidates (count only
   those not already resident).
3. **On-device fitted correction** (the workaround for co-trained predictors): during autotune, record (h_L,
   h_{L+2}) pairs on the calibration set and fit a per-layer low-rank linear map h_L → h_{L+2} by ridge regression
   on the CPU (closed form, seconds, no GPU training, no datacenter). The router of L+2 is then applied to the
   corrected estimate. Stored with the tuning cache. Used only if it improves measured hit rate.

**Pipeline per decode token:** prediction for L+2 issues SSD → RAM reads (≈ 2 layers of compute ahead ≈ 0.6-1 ms,
enough for a few MiB from NVMe); prediction for L+1 issues RAM → VRAM copies on a separate CUDA stream (or marks
experts for CPU compute). When layer L+1 actually routes, hits run immediately; misses either wait for the copy,
run on the CPU from RAM, or (if on SSD and not prefetched) stall on a synchronous read. All three are counted.

**Exact prefetch of n-gram tables.** Qwen4's n-gram / per-layer embedding table rows are chosen by hashing the
last 3 token ids, so they are known before the forward pass starts (for drafted tokens, before verify). The streamer
issues those reads (16 rows × 136 B, i.e. 16 random 4 KiB reads per token) as soon as a token or draft is known.

**Speculative verify** (k columns): the union of routed experts across columns is fetched/computed once per layer.

**Prefill**: chunks touch nearly every expert, so prefill streams each layer's experts once per chunk; the chunk
size is a tunable allowed to be much larger than decode's (e.g. 2-4K tokens) so the transfer is amortized. CPU
compute of RAM-resident experts during prefill is a tunable too.

**Instrumentation** (always on, cheap): per-layer hit rate by tier, bytes moved per tier, stall time, CPU expert
time. Exposed via `torsion bench` and `GET /torsion/stats`.

### 6.6 Hybrid CPU expert compute

- CPU kernels: quantized expert FFN (gate, up, SiLU·mul, down) on Q4_K / Q5_K / Q6_K / Q8_0 with AVX-512 VNNI and
  AVX2 paths, int8 activations as in the GPU dp4a path.
- **Same arithmetic on CPU and GPU (author's decision):** CPU expert kernels reproduce the GPU expert kernels'
  results bit for bit. The int8 dot products are exact integers; the float parts (per-block scales, partial-sum
  reduction, SiLU) follow the GPU kernel's order and operations exactly. So where an expert runs never changes the
  output, the expert cache can move experts freely at runtime, and speculative output always equals the greedy
  reference. Tested by comparing CPU and GPU expert outputs bytewise on random data for every quant type, and by
  forcing random compute locations during a model run and checking the logits hash is unchanged.
- Handoff per MoE layer: GPU writes routed ids + hidden state to pinned host memory and records an event; a pinned
  CPU worker pool (thread count tunable, physical cores only) computes RAM-resident experts while the GPU computes
  VRAM-resident ones; results are copied back and combined on the GPU in a fixed order. Busy-wait on events with a
  short spin budget to keep handoff latency to tens of µs.

### 6.7 Generation runtime (`torsion-runtime`)

Ported from qwen-coder-kernel: MTP and prompt-lookup drafting with draft policy v2, verify up to 12 columns, replay
commit, prefix cache with snapshots at chat-message boundaries (including inside a chunk), compressed KV cache
and KV tiering (6.8), split attention.

**Speculative decoding is always on (author's decision).** There is no user-facing plain-decode mode. Plain greedy
decode exists only inside the test suite and autotuner, as the reference that speculative output must equal.

Sampling (my call): temperature 0 uses greedy acceptance (output equals the greedy reference); temperature / top-p /
top-k sampling uses the standard speculative-sampling acceptance rule, so the output distribution is unchanged.
Defaults come from the GGUF's `general.sampling.*` keys when the request does not set them.

**Fused kernels and megakernels (author's decision).** As in qwen-coder-kernel, the decode and verify paths are
built from fused ops (add + RMSNorm + quantize, SiLU·mul + quantize, q/k norm + RoPE + KV write, gate+up fused
GEMVs) replayed as one CUDA graph per (columns, context tier) shape. MoE adds: router + top-k + expert-id handoff
in one kernel, and one grouped GEMV / GEMM launch per layer over all selected experts (cached slots addressed
through an indirection table), instead of a launch per expert. A persistent megakernel decode path (the
`AK_BACKEND_PERSISTENT` approach of qwen-coder-kernel's `megakernel.cu`) is an engine tunable, kept if it measures
faster.

### 6.8 KV cache and context window

Qwen4 keeps a KV cache in only 11 of 41 layers (10 full-attention layers + the MTP layer); the 30 DeltaNet layers
have fixed-size recurrent state. Estimated from the GGUF metadata and llama.cpp's `qwen4exp` loader: ~22.5 KB per
token in fp16 (2 KV heads × 256 dims × K and V × 11 layers), plus the sparse-attention indexer's keys (128 dims,
raw + pooled over blocks of 4 tokens; a few KB per token). The builder confirms the exact layout first.

**KV precision modes** (author's decision: push the envelope):

| mode | per token (est.) | status |
|---|---:|---|
| `k8v4`: 8-bit keys, 4-bit values | ~8.4 KB | **default for qwen4exp** once the KV quality suite passes |
| `kv8`: 8-bit keys and values (ported from qwen-coder-kernel) | ~11.3 KB | fallback if `k8v4` fails the suite on a model |
| `fp16` | ~22.5 KB | reference; always available |

- Values tolerate 4 bits better than keys; key outliers sit in fixed channels, so keys use per-head, per-token
  scales with the scale layout chosen by measurement (builder's call), values use per-token group scales.
- **Quantization is per token**, so chunk boundaries never change stored values: prefix-cache restores are bitwise
  equal to a fresh run, and decode and verify read identical KV, so speculative output equals the greedy reference
  in every mode.
- The default is per engine and per model in the catalog; an engine/model only defaults to `k8v4` after passing
  the suite (§7), otherwise `kv8`, otherwise `fp16`.

**Indexer-guided KV tiering** (qwen4exp; author's decision). Qwen4's sparse attention already selects the 2,048
most relevant past tokens (plus the recent tail) for each query, so the full KV cache does not need to live in VRAM:

- VRAM holds the indexer keys for the whole context, the recent tail, and a **hot KV set** (entries selected
  recently; LRU, size a tunable). Pinned RAM holds the full KV cache. KV never goes to SSD (it is written every
  token).
- Each step: the indexer runs on the GPU over its keys → selected positions → hits are read in place; misses are
  gathered from RAM (one batched copy per layer), or attention over the RAM-resident part runs on the CPU with the
  same arithmetic rule as experts (6.6), whichever the autotuner measures faster.
- Selections change slowly between consecutive tokens, so most should hit the hot set. Worst case per token: ~2 MB
  per layer × 11 layers ≈ 23 MB from RAM (~1.7 ms over PCIe x8); expected ~0.3 ms with the hot set. Measured and
  reported like expert hit rates.
- For speculative verify, the union of selected positions across columns is fetched once per layer.
- Below 2,048 cached tokens attention is dense and everything stays in VRAM.
- The indexer keys also get 8-bit storage if the suite allows it (they dominate VRAM use at very long context).

**Planner trade-off.** KV in RAM competes with experts for RAM. Given the requested context, the planner computes
the RAM the KV cache needs, gives the rest to experts, and reports the expected decode cost of the experts pushed
to SSD. `torsion recommend` shows usable context per fit class; on a 64 GB machine the model's full 1M context is
reachable.

**Ruled out:** lossy KV eviction (StreamingLLM, H2O, SnapKV): it changes output, and the indexer gives the memory
savings without discarding anything.

### 6.9 Server (`torsion-server`)

OpenAI chat completions (streaming and not), tool calls (Qwen `<tool_call>` XML → OpenAI `tool_calls`), `/v1/models`,
chat template rendered from the GGUF with minijinja. Default port 8090 (OpenCode auto-discovers :8000 as vLLM with
tools off). Loads a model on first request, unloads after 1 h idle. Bound to 127.0.0.1 unless `--host` is given.

### 6.10 Autotuner (`torsion-tune`)

Only on `torsion tune`: `serve` and `bench` load a stored result, and without one they use the defaults and print how to
tune. A first request that takes three minutes would look like a hang.

1. Record the reference: greedy tokens and the logits of every step on the calibration prompts with the default
   tunables. This also records the expert usage profile (6.4). If the plan puts every expert in VRAM, the rest of the
   sweep is skipped, because the tunables below are about the others: the defaults are timed and stored.
2. Time the defaults again: how far their runs lie apart is the noise.
3. Change one tunable at a time (CPU threads, lookahead, copy budget, compute location), the most promising values
   first, timing decode only. Every run starts with the expert caches as they are after a load (`set_tunables` in
   `engine.h` puts them back without loading the model again): once a prompt has been repeated, its experts are all in
   RAM, and reading ahead looks useless.
4. A candidate counts only if its tokens, and the logits after the prompt and at the end, are bitwise identical to the
   reference. Tunables that change the arithmetic, KV precision among them, are not tuned.
5. What was faster on the first prompt, by at least 1 % and by more than the noise, is put together and has to win
   again by as much, on every prompt, in fresh runs taken in turn with the defaults. A last pass that is not timed
   compares the logits of every step: what the last layer's experts compute shows only in those of the same step.
   Otherwise the defaults stay: a sweep of many candidates always finds a lucky one.
6. Store the settings that differ from the defaults, the profile and the speed in `tune/<sha256 of the key>.json` in
   the data directory, by a rename and only at the end; `recommend` shows, filters and sorts by the speed in place of
   its estimate. The key: a fingerprint of the model files (sizes, tensor list, 64 sampled blocks of each), the engine
   with its tunables and their defaults, GPU, driver, CPU, RAM size and Torsion version. Not the context, the free
   memory or the drive the files are on: no result can make the output wrong, only the choice may be out of date, and
   `--force` measures again. A file that is damaged or does not fit the engine or model is ignored with a warning.

Budget: 3 minutes by default, progress shown; `--quick` for about 30 s, with one prompt and the first candidate or two.
What does not fit is not tried. Time to load the model again is set aside for a candidate that the engine cannot change
to.

### 6.11 Engines in v1

**`qwen35/cuda`** — port of qwen-coder-kernel (`qwen35_model.cu`, `qgemm.cuh`, `qgemv.cuh`, `ops.cuh`,
`decode_ops.cuh`, `dequant.cuh`) onto the engine ABI. Kernel code changes only where the ABI requires.
Hard-coded knobs (`kPfMin`, split-K max, attention tiers, chunk size) become tunables. Generalized from sm_89 to
fat binaries for sm_75, 80, 86, 89, 90, 120 + PTX; kernels that need sm_80+ features (cp.async, ldmatrix paths)
get fallbacks or the engine declares sm_80 minimum (builder's call per kernel).

**`qwen4exp/cuda`** + **`qwen4exp/cpu` expert kernels** — Qwen4 35B-A3B (HF `Qwen/Qwen4-35B-A3B`).

Model file (my call): Unsloth's `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q6_K`, two shards. Facts read from its GGUF
header (2026-12-12):

- GGUF architecture `qwen4exp`, `block_count` 41 = 40 layers + 1 MTP (`nextn`) layer, which has its own 256 experts
  (Q8_0, ~0.86 GB). MTP is in the main file; Unsloth also ships separate MTP-only files and a small `dflash`
  drafter (not used in v1).
- Shard 1 (29.2 GB): routed experts `ffn_{gate,up,down}_exps` — down Q6_K on all 40 layers, gate/up Q6_K on 24
  layers and Q5_K on 16 (26.1 GB of experts); attention / DeltaNet / shared expert / hyper-connection weights Q8_0;
  router `ffn_gate_inp` F32; indexer projections BF16; `token_embd` Q6_K; `output` Q8_0.
- Shard 2 (21.8 GB): one tensor, `per_layer_token_embd` [128 × 160,003,584] Q8_0 — the n-gram / per-layer embedding
  table (16 hashed heads of ~10M rows over token 3-grams, used at layer 1 with `ple_key` / `ple_value` /
  `ple_conv1d`). Lower Unsloth quants store it at 11.5 GB.
- Text config: 40 layers in groups of 3 Gated DeltaNet + 1 gated full attention, hidden 2048, 256 routed experts
  (8 per token) + 1 shared, expert FFN 512, vocab 248,320, max positions 1M, partial RoPE (64 of 256 dims,
  M-RoPE sections [11, 11, 10]).
- Kernels needed: Q5_K, Q6_K, Q8_0, BF16 and F32 weights (the qwen35 engine has Q4_K / Q6_K / Q8_0).
- The gated file is now `UD-Q4_K_M` (35.2 GB in two shards: 2.6 GB dense weights, 20.7 GB of experts, the n-gram
  table at 11.9 GB). Its per-layer expert tensor types are read from its header at the start of M3 and added to the
  kernel list; the engine must run both files.

New relative to qwen35, each needing a reference implementation + parity tests:

- **MoE routing and expert FFN** (routed + shared, with a shared-expert gate), in the main layers and the MTP layer.
- **Sparse attention indexer** (4 heads, key length 128, top-2048 keys, compression ratio 4 on full-attention
  layers): full-attention layers attend to an indexer-selected subset of compressed keys at long context.
- **Hyper-connections** (4 residual streams, low rank 256; `hc_attn_*`, `hc_ffn_*`, `output_hc_*`). The lookahead
  predictor must define h_L accordingly (builder's call: the stream fed to the next layer's input norm).
- **N-gram / per-layer embeddings** (`ple.*` metadata, `per_layer_token_embd`): rows selected from token ids alone,
  prefetched exactly (6.5).

References: the Hugging Face `transformers` implementation, and llama.cpp's `qwen4exp` support. A llama.cpp
checkout with `qwen4exp` exists at `kernel-sanders/third_party/llama.cpp` (commit `5d4c8ee`); the first task of the
milestone checks that it loads this exact file and otherwise pins the newest llama.cpp release that does. Torsion's
catalog uses Unsloth's files by default and lists `ggml-org/Qwen4-35B-A3B-GGUF` as an alternative source.

## 7. Testing

- **CPU reference parity** (CI, every PR, Windows/Linux/macOS, including Intel runners): every op of every engine
  against the scalar reference on random data; Q-format dequantization against GGUF reference values.
- **Kernel harnesses** (local GPU): bit equality and timing per kernel without loading a model (as
  `attn_bench.cu` / `gemm_bench.cu`).
- **Model tests** (local GPU, opt-in marker): logits hash, speculative == greedy, prefix cache == fresh, llama.cpp
  greedy match (when `LLAMA_CPP_BIN` is set).
- **KV quality suite** (local GPU; gates the default KV mode per model): logit correlation vs fp16 ≥ 0.999 at 4K,
  32K and 128K; needle-in-a-haystack and multi-key retrieval at 32K-256K with a pass rate no lower than fp16;
  llama.cpp greedy agreement no shorter than fp16's; prefix cache == fresh bitwise in every mode; speculative ==
  greedy in every mode; an agent-session replay. Tiered KV must produce logits bitwise equal to untiered KV in the
  same precision mode.
- **Streaming tests** (CI, CPU-only): planner decisions on synthetic hardware profiles; direct-I/O reader against
  buffered reads; prefetcher on recorded routing traces (hit-rate regression on a frozen trace).
- **Benchmarks**: `torsion bench` suites (coding decode, agent-session replay, long context), interleaved A/B
  script, frozen inputs under `bench/data`. Results logged in `docs/perf/` in the qwen-coder-kernel log style.
- Each new test is shown to fail on a deliberately broken build before it is trusted.

## 8. Delivery

### SDLC

- `main` is protected; work happens on `feat/…`, `fix/…`, `docs/…`, `perf/…` branches with PRs.
- Conventional commit messages (`feat(plan): …`), one concern per commit, no AI co-author trailers.
- CI (GitHub Actions): `cargo fmt --check`, `clippy -D warnings`, `cargo test`, native CPU build + parity tests on
  Windows / Linux / macOS; CUDA compile-only job on Linux (no GPU on hosted runners). GPU tests run locally before
  merging GPU changes; results pasted into the PR.
- Releases: tagged `vX.Y.Z`, prebuilt binaries for Windows x64 and Linux x64 (CUDA fat binary) attached by CI.
- License: Apache-2.0 (my call; matches Magnitude and the Rust ecosystem; author to confirm).

### Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Scaffolding | Cargo workspace, CMake native lib built from `build.rs`, CI green on 3 OSes, license, CONTRIBUTING |
| M1 | Hardware + catalog | `torsion hw`, `recommend` (with estimator), `pull`, local GGUF discovery, GGUF parser + tests |
| M2 | Engine ABI + `qwen35/cuda` + server | port lands; numbers within 3% of qwen-coder-kernel; OpenCode works against `torsion serve` |
| M3 | `qwen4exp` reference + `qwen4exp/cuda` with VRAM + RAM tiers | logits within llama.cpp's own spread on the 6 prompts (§2); GPU-only expert streaming from pinned RAM |
| M4 | SSD tier + 2-layer lookahead | Q4_K_M and Q6_K run on the 8 GB card; per-layer hit rates reported; fitted correction evaluated |
| M5 | Hybrid CPU expert compute + autotuner | AVX-512/AVX2 expert kernels bit-identical to GPU; autotuner chooses compute location |
| M6 | Speculative decoding, prefix cache, compressed + tiered KV (6.8) on qwen4exp, then the performance push | every success criterion in §2 met; **v1.0 release** |

M6's performance push pulls in work until the bar is met. Candidates, each adopted only if measured faster
(interleaved A/B, bit-identical where it must be):

- Repacked expert file: one 4 KiB-aligned, expert-contiguous block per expert (gate + up + down), ordered hot to
  cold, built once after download, so an SSD miss is one read instead of three.
- Expert-aware draft policy: draft length and verify width chosen with the cost of the experts the drafts would
  need (resident vs RAM vs SSD), not just acceptance odds.
- Evaluating Unsloth's `dflash` drafter alongside MTP and prompt lookup.
- Persistent megakernel decode path; deeper fusion around the grouped expert GEMV.
- Warp-specialized int8 GEMM (the item qwen-coder-kernel left open) for prefill.
- Overlapping SSD reads, PCIe copies and CPU expert compute across layers during prefill.
| M7 | Metal backend (Apple Silicon, unified memory: memory + SSD tiers) | qwen4exp on Metal, parity tests pass |
| M8 | Optimized CPU-only engine (whole model on CPU) | qwen4exp runs without a GPU on x86 |

## 9. Left to the builder

Kernel-level designs (tile shapes, warp layouts) and their tunable ranges; crate-internal APIs; the exact CUDA
architectures each kernel supports; IoRing vs overlapped-I/O choice on Windows; HTTP framework details; the speed
estimator's formula (must be checked against measured numbers on the author's machine and documented); how the
expert cache's slot allocator is laid out in VRAM.
