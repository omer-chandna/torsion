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

A pass of one column, which is what decoding runs, does the same in fewer launches: router and post in one kernel
(`k_router_post`); wait A (`k_hand_table`); the shared expert together with the grouped ones, one launch each for gate + up,
activation and down (`qwen4exp_fused.cuh`), after wait A because they need the pointer table; the prediction for later
layers, if the lookahead is on (`k_predict`); and wait B, fetch, reduce and the combine of the residual streams in one
(`k_hand_finish`). In a layer whose formats have no fused expert kernels, the shared expert runs on its own before wait A
and the grouped kernels after it, as above.

**Grouped expert kernels.** One launch each for gate + up, activation and down over all of a layer's (expert, column)
pairs through the pointer table, replacing six launches per expert.

**VRAM cache in decode.** A miss is computed on the CPU at once. It may also be copied to VRAM in the background for
later tokens while the per-token copy budget lasts (`promote_max`, default 64, spread evenly over the layers). Of a
layer's misses those in no other memory come first, then the most used. An expert in RAM, also one just read into it, is
copied only if its aged frequency beats the victim's by more than 4 uses; one that found no place in RAM (see "File
tier") if it beats it at all. Measured on the reference machine (RTX 4060 on PCIe 3.0 x4): the kernels beside a copy
lose about 0.35 ms, the CPU computes a RAM-tier expert in 0.04 ms, and a file read takes 0.9 ms. So a copy nearly always
pays for an expert that would be read again, and for one in RAM only if it stays in use. (A margin of 2 instead of 4 was
as fast on average once read experts stayed in RAM, and 2 % slower with the lookahead.) Before they did, with the plain "beats the victim's" rule the
refactor prompt took 63.5 ms per token in the second half of 128 tokens, with this one 34.5 (budget 16). Budget 64 gave
27.3 tok/s in `torsion bench` against 25.2 with 16.

The compute stream never waits on the copy stream: a slot counts as a hit only once the host has seen its copy finish,
and a slot may be overwritten when the current layer does not use it (the layer's flag proves every earlier layer has
finished). Copies from the staging buffers leave at least 8 of the 16 free for reads, whatever the budget.

**Failures.** A failed read sets an abort word. Every queued wait returns at once, the token drains, the call returns the
error and the next prefill starts clean. A wait gives up after 1 s (Windows resets a GPU that hangs for 2 s) and the
call then fails: with `TORSION_ERR_IO` if the layer still lacked experts from the files, which says that the drive is
too slow and leaves the engine as good as it was, else with `TORSION_ERR_DEVICE`. On such a drive a short prompt would
fail every time. So a prefill from position 0 whose wait was given up runs once more, as a whole and the wide way: that
way has no limit, and gives the same bits. No other failure is tried again.

**Stand-in.** The thread that serves the layers also launches them, and a call of the CUDA driver can block for as long
as another program changes the use of video memory. On the reference machine (Windows 11) a thread of the driver then
locks launches out until the GPU has done all it was given, for 0.6 to 3.3 s. If that included a layer not yet served,
the GPU waited for the host, the host for the driver and the driver for the GPU, until the wait gave up. So the serving
thread lets go of the layers around every driver call. When it has not come back after 10 ms or so, a second thread
serves those already launched, without calling the driver: experts from any tier, but no background copies. Decoding then
pauses for the driver's time and goes on, with the same results. When much video memory is taken, Windows also suspends
the GPU for seconds in the middle of a wait. So a wait whose time is up looks at its flag once more before it gives up.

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

**File tier (M4).** An expert that is neither in VRAM nor in RAM is read from the files into the RAM tier and computed
from there. The RAM tier is a cache: its memory is cut into places of an expert's size when it is loaded, and in a
decode pass an expert read from the files replaces the least used one of its size (lowest aged count, then least
recently used). A place is reused only when nothing reads or writes it: no read under way into it, no background copy to
VRAM from it, no use by the layer being served. The new expert counts as resident once all of it is there; a read that
fails or is cancelled leaves the place empty. Wide passes (more than 16 columns) use the tier and do not change it.

All experts a layer lacks are asked for at once through the host's read queue, before the CPU starts on those it has,
and are computed as they arrive. One that cannot be read that way is read again directly, and only if that fails too
does the call fail. The n-gram rows of a token are read while the layers before their use run.

**Lookahead.** In a pass of one column every layer L also predicts the experts of the next `lookahead` layers (0 to 2,
default 1), and the host reads the first `8 + lookahead_extra` of each (default 8) that are only in the files, at most 4
at a time and never while layer L itself waits for a read. One kernel makes the prediction while the GPU waits for the
CPU: the four residual streams as they are before layer L's MoE, normalized with the target layer's `hc_ffn_norm` gains
and averaged, through the target layer's router. A prediction never changes what is computed. The engine
predicts unless every expert has a place in RAM or there is no RAM tier to read into.

Measured on `UD-Q6_K` before it was built (six prompts, 127 tokens each, 16 GB RAM tier, 2.8 GB VRAM cache): the share of
a layer's 8 experts among the first 8 / 12 / 16 predicted, and the share of the experts missing from VRAM and RAM.

| predictor | all experts | experts only in the files |
|---|---|---|
| L+1, its router on layer L's MoE input | 60 / 71 / 77 % | 31 / 43 / 49 % |
| L+1, streams normalized and averaged (built) | 67 / 78 / 84 % | 41 / 54 / 61 % |
| L+1, its whole `hc_ffn` mix | 76 / 87 / 91 % | 49 / 64 / 70 % |
| L+1, whole mix and a fitted rank 16 correction | 81 / 92 / 95 % | 53 / 68 / 74 % |
| L+2, its router on layer L's MoE input | 49 / 59 / 65 % | 22 / 29 / 34 % |
| L+2, streams normalized and averaged (built) | 61 / 72 / 77 % | 33 / 42 % / - |
| L+2, its whole `hc_ffn` mix | 62 / 73 / 79 % | 34 / 44 / 50 % |
| L+2, whole mix and a fitted rank 16 correction | 74 / 85 / 89 % | 39 / 52 / 57 % |

- The whole mix takes five launches per layer and distance instead of one and was no faster in decode.
- The previous token's experts add nothing: the RAM tier has kept them.
- The fitted correction finds 4 to 9 points more at equal reads. It is not built: its weights must be fitted per model
  file and stored, which needs the tuner, and all that prediction can still save is small (below).

What each step brought, decode in ms per token, tokens 1 to 64 / 65 to 128, mean of three prompts and three interleaved
runs (RTX 4060, 32 GB RAM, NVMe):

| step | `UD-Q6_K` | `UD-Q4_K_M` |
|---|---|---|
| before | 53.9 / 37.1 | 33.1 / 24.7 |
| read experts stay in RAM | 39.0 / 28.8 | 29.3 / 24.6 |
| a layer's reads all at once | 32.5 / 26.8 | 26.8 / 23.8 |
| lookahead 1, 8 experts | 31.8 / 26.6 | 26.3 / 23.6 |
| lookahead 2, 8 experts | 31.8 / 26.8 | 26.2 / 23.6 |

Prediction gains little because the first two steps leave little to hide: 4.5 / 2.0 ms per token of waiting on `UD-Q6_K`,
of which it hides 1.3 / 0.7 ms and costs about half of that again. A read takes 0.7 ms (0.45 ms more for each other one
beside it), about as long as a layer, so a prediction one layer ahead is often still being read when it is needed; two
layers ahead more are in time, but more are wrong, and every expert read in vain costs about 0.08 ms.

**Tuner** (`torsion-tune`). `torsion tune` measures decode over CPU threads, the lookahead width, the copy budget and
the compute location, records which experts are used, checks that logits are bitwise unchanged, and stores the result per
model file, GPU, driver, CPU, RAM size and Torsion version (`2026-12-12-torsion-design.md` 6.10). The usage profile
decides which experts of each layer start in RAM; the planner starts none in VRAM, because reading a prompt replaces
them, unless all of them fit: then none of the settings matters, and only the defaults are measured.

On the reference machine no setting beats the defaults (`UD-Q4_K_M`, cold caches before every run, noise 0.3 %): 5 or 6
threads and a lookahead of 2 gain 0.6 %, below the 1 % the tuner asks for; 3 threads lose 2.5 %, 2 threads 13 %, no
lookahead 1.6 %. Copy margins other than 4 lose too (2: 2.0 %, 8: 3.7 %), so the margin is not a setting. The profile
is worth more than any of them. On the six `torsion bench` prompts, none of which it was recorded on, in ms per token
from the caches as they are after a load, tokens 1 to 64 / 65 to 256:

| | `UD-Q6_K` | `UD-Q4_K_M` |
|---|---|---|
| first experts of each layer in RAM | 34.6 / 27.4 | 27.0 / 23.5 |
| most used ones in RAM | 30.5 / 27.2 | 25.7 / 23.4 |

Reading a prompt takes 3 % less time on `UD-Q6_K` and the same on `UD-Q4_K_M`. `torsion bench` shows no difference: it
keeps the best of several runs of a prompt, and by then its experts are in RAM either way.

## Acceptance

- CPU and GPU expert outputs are bytewise equal on random data for every format, ISA and column count.
- Prefill and decode logits are bitwise equal with experts forced to the GPU, to the CPU and at random.
- The logit gate of spec §2 passes.
- `torsion bench` at `--ctx 32768` decodes above 31.5 tok/s (geomean of the six prompts). If it does not, the result is
  reported as missed with the measured breakdown.
- `UD-Q6_K` runs, with per-layer hit rates and the predictor's hit rate reported.
