# Hybrid experts and SSD lookahead (M5, M4): design

Extends `2026-12-12-torsion-design.md` §6.4-§6.6 and §6.10 with what was measured on 2026-12-25. M5 is built before M4:
the measurements below show that decode is bound by things M4 does not touch.

## What was measured

Author's machine (RTX 4060 8 GB, PCIe 3.0 x4, Ryzen 5 7600X, 2 x 16 GB DDR5 at 4800 MT/s), `UD-Q4_K_M`, `--ctx 32768`,
default placement, decode only. Scratch instrumentation, not committed.

| Part of one decoded token ("refactor", 91 ms) | ms |
|---|---:|
| GPU idle: the host picks slots, reads files and hands work back | 45.5 |
| Routed experts on the GPU, waits for copies included | 23.0 |
| Everything else on the GPU | 22.1 |

- Of a token's 320 expert uses, 205 to 235 hit the VRAM cache, 60 to 95 are in RAM and 23 to 39 in the files. (The 15.9%
  VRAM hit rate in `2026-12-18-qwen4exp.md` counts prompt reading too.)
- With nearly every expert already in VRAM a token still takes 43 to 52 ms. Removing the copies alone cannot reach
  llama.cpp's 31.5 tok/s.
- Each expert takes 6 kernel launches, 1,920 per token, at about 9 us each. Reading the weights takes a fraction of that.
- Cache policy is not the problem: on the recorded routes LRU gives 70%, the current LFU 70%, and a perfect policy 84.5%.
- 39% of the experts of a token were used by the previous token at the same layer.
- An AVX-512 VNNI kernel that equals `quant_ref.cpp` bit for bit (Q4_K, Q5_K; 0 mismatches) computes one expert's
  matrix products in 37 us with 4 threads (53 GB/s, the RAM's limit; more threads do not help). Copying an expert to the
  GPU takes about 600 us.
- Host and GPU can exchange a layer's ids and results through flags in mapped memory in about 7 us per layer with all
  layers queued ahead, against 34 us with an event sync per layer.

**Projection** (to be replaced by measurements): 22 ms dense + 3 ms cached experts + 3 ms CPU experts, partly overlapped,
+ 0.3 ms handoff = 28 to 30 ms, 33 to 36 tok/s before the dense part is improved. 75 tok/s still needs M6's
speculative decoding.

## Goals

- Decode of Qwen4 35B-A3B `UD-Q4_K_M` faster than llama.cpp's best setup on this machine (31.5 tok/s geomean), greedy.
- Where an expert is computed never changes a bit of the output (spec §6.6).
- `UD-Q6_K`, whose experts do not fit in RAM, runs with its file reads hidden as far as lookahead can.
- The compute location, threads and cache settings are picked per machine by a tuner.

Not goals: speculative decoding, KV compression, CPU-only operation (M6, M8).

## Approaches considered

1. **Prefetch to VRAM (M4 as first written).** Predict experts and copy them early. PCIe carries about 5 experts per
   3 ms; a token misses 90. Rejected as the main path on this machine; a faster link may still prefer it, so it stays
   available to the tuner as compute location `gpu`.
2. **CPU experts with an event sync per layer (as llama.cpp does).** Simple, but keeps the host in the critical path of
   every launch.
3. **CPU experts with the token queued ahead (chosen).** The host launches the token's kernels for all layers without
   waiting. GPU kernels post ids and activations to mapped memory and spin on flags the host sets.

## Design

**One arithmetic.** The routed experts' matrix products are already defined exactly by `qgemv_ll_rows_mc` and mirrored by
`quant_ref.cpp`. Their activation is not: `x / (1 + expf(-x))` under `--use_fast_math` uses hardware approximations with
no closed form. The routed experts (not the shared expert) get an explicit SiLU and q8_1 quantization built only from
correctly rounded operations (FMA polynomial, IEEE division), the same source for CPU and GPU. This changes logits in the
last bits: the logit gate is run again and the pinned hashes are replaced. If the gate fails, the change is not adopted
and the hardware functions are tabulated instead.

**CPU kernels** (`native/cpu/`). Scalar, AVX2 and AVX-512 VNNI versions of the expert FFN for IQ4_XS, Q4_K, Q5_K, Q6_K and
Q8_0, chosen at run time. The 16 accumulator lanes, their call order and the xor reduction of the GPU kernel are the
lanes of one 512-bit (two 256-bit) register. Built into the static library too, so CI checks them without a GPU.

**Worker pool.** Physical cores, thread count tunable (default 4 of 6 here), spinning during a token and parked between
requests. One layer's misses are split by rows across all threads: gate + up, barrier, activation, down.

**Decode pass (T <= 16 columns).** Per MoE layer the GPU runs: router, post (ids, q8_1 activations, then a sequence flag),
shared expert, wait A, grouped expert kernels, wait B, fetch, reduce. The host, per layer: wait for the flag; look the
ids up; write the slot pointer table (null = computed on the CPU) and set A; compute the misses into a mapped buffer; set
B. Prompt reading keeps M3's streaming path.

**Grouped expert kernels.** One launch each for gate + up, activation and down over all of a layer's (expert, column)
pairs through the pointer table, replacing six launches per expert.

**VRAM cache in decode.** A miss is computed on the CPU at once. It may also be copied to VRAM in the background for later
tokens while the per-token copy budget lasts (`promote_max`, default 64, spread evenly over the layers). Of a layer's
misses those of the file tier come first, then the most used. A file-tier expert is copied if its aged frequency beats
the victim's, a RAM-tier expert only if it beats it by more than 4 uses. Measured on the reference machine (RTX 4060 on
PCIe 3.0 x4): the kernels beside a copy lose about 0.35 ms, the CPU computes a RAM-tier expert in 0.04 ms, and a file read
takes 0.9 ms. So a copy nearly always pays for the file tier, and for the RAM tier only if the expert stays in use. With
the plain "beats the victim's" rule the refactor prompt took 63.5 ms per token in the second half of 128 tokens, with
this one 34.5 (budget 16). Budget 64 gave 27.3 tok/s in `torsion bench` against 25.2 with 16.

The compute stream never waits on the copy stream: a slot counts as a hit only once the host has seen its copy finish,
and a slot may be overwritten when the current layer does not use it (the layer's flag proves every earlier layer has
finished). Copies from the staging buffers leave at least 8 of the 16 free for reads, whatever the budget.

**Failures.** A failed read sets an abort word. Every queued wait returns at once, the token drains, the call returns the
error and the next prefill starts clean. A wait gives up after 1 s (Windows resets a GPU that hangs for 2 s) and the
call then fails with `TORSION_ERR_DEVICE`.

**RAM tier.** CPU compute needs no pinned memory, so Windows' pinning limit no longer bounds the tier. Pinned memory is
used up to the cap (prompt reading copies from it), ordinary memory for the rest of the budget (available RAM less the 2
GB margin and the engine's other host memory). `--ram-budget` bounds the sum. Ordinary memory reaches the GPU through
the pinned staging ring: a wide pass copies an expert into the next slot of the ring once that slot's last copy is done,
a background copy takes a slot no other one is reading and counts against the 8 it may use. The CPU computes from
ordinary memory in place.

Experts get pinned memory in the order expert 0 of every layer, expert 1 of every layer, and so on, so that every layer
has the same share of it. The tier is allocated and filled in chunks of 256 MiB, after the engine's other buffers, and
the available RAM is read again before each: a chunk takes only what leaves the margin (tunable `ram_margin_mib`, set
from `memory.ram_safety_gb`). What finds no room, or is refused, starts in the file tier. Memory counts as refused when
it would not leave 512 MiB that the process can still get: the CUDA driver crashes when it is refused memory itself.
That bounds what the engine takes while it loads; if other programs need more RAM later, Windows may page ordinary
memory out, which costs time and no correctness. Ordinary memory is not locked.

**File tier (M4).** Asynchronous direct reads. Reads for a layer's file-tier experts start when they are predicted, one or
two layers ahead; a miss that was not predicted is read at once and computed on the CPU. The predictor applies the
routers of layers L+1 and L+2 to layer L's MoE input, plus the experts the previous token used. A per-layer fitted
correction is evaluated and kept only if it raises the measured hit rate. Read experts stay in a RAM cache that replaces
the least used. The n-gram rows of a token are read while the layers before their use run.

**Tuner** (`torsion-tune`). `torsion tune` measures decode over compute location, CPU threads, the copy budget and the
lookahead width, records which experts are used, checks that logits are bitwise unchanged, and stores the result per
model file, GPU, driver and Torsion version. The usage profile decides which experts start in which tier.

## Acceptance

- CPU and GPU expert outputs are bytewise equal on random data for every format, ISA and column count.
- Prefill and decode logits are bitwise equal with experts forced to the GPU, to the CPU and at random.
- The logit gate of spec §2 passes.
- `torsion bench` at `--ctx 32768` decodes above 31.5 tok/s (geomean of the six prompts). If it does not, the result is
  reported as missed with the measured breakdown.
- `UD-Q6_K` runs, with per-layer hit rates and the predictor's hit rate reported.
