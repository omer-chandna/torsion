# Prompt reading: closing the gap to llama.cpp (qwen35)

Status: implemented, 2026-12-16. Outcome (`docs/perf/2026-12-16-prompt-reading.md`): prompt-speed geomean 0.920x llama.cpp (target 1.0 not met; was 0.806x); restored TTFT with 1/7/70 tokens left 29.7/31.2/56.8 ms (targets 21.3/24.2/61.6; only 70 met). Parent spec: `docs/specs/2026-12-12-torsion-design.md`.

## Why

After M2, Torsion decodes 3.3x faster than llama.cpp on the coding benchmark but reads prompts about 20% slower
(1,730-1,940 tok/s against llama.cpp's 2,190-2,290 on the same six prompts, RTX 4060). In an agent loop, prompt
reading is the time to first token of every turn, and the first turn of a session is mostly prompt.

## Where the time goes (Nsight Compute, one fresh prefill of the 1,138-token "refactor" prompt)

| | Torsion | llama.cpp (`llama-bench -p 1138 -fa 1`) |
|---|---:|---:|
| FFN gate + up (Q4_K, fused) | 231 ms | 179 ms |
| other Q4_K matrix products | 189 ms | 139 ms |
| Q6_K matrix products | 112 ms | 79 ms |
| delta-rule recurrence | 38 ms | 27 ms |
| activation quantization | 22 ms | 19 ms |
| everything else | 50 ms | 54 ms |
| **total GPU time** | **642 ms** | **497 ms** |

The int8 matrix products are 83% of Torsion's prompt time and ~130 ms of the 145 ms gap. Two causes:

1. **Empty tile columns.** Chunks are balanced (1,138 -> 2 x 569), and 569 is not a multiple of the 128-token tile,
   so 11% of the computed columns are padding. A spike that rounds chunks up to whole tiles gave 1,318 -> 1,215 ms
   on the 2,368-token prompt and 619 -> 588 ms on the 1,138-token one, with logits **bit-identical** on all six
   prompts (since the chunking-exact fix, a column's arithmetic does not depend on its chunk).
2. **Per-tile efficiency.** Per computed column, Torsion's kernels are 15% (gate + up), 21% (Q4_K) and 27% (Q6_K)
   slower than llama.cpp's `mul_mat_q`, at the same tile shape (128 x 128, 256 threads, one block per SM). The
   structural difference: llama.cpp unpacks each weight tile once per block into int8 plus per-32 float scales in
   shared memory and feeds the tensor cores with `ldmatrix`; Torsion's warps mask and shift the nibbles of every
   fragment themselves (twice per weight word, once per token-warp), and decode scales in a separate phase behind an
   extra barrier.

The prefix-restore fix (P40) also made short chunks slower, because it fixed the split-K count per matrix: a
restore that leaves 1-70 tokens now takes ~41-68 ms instead of 21-62 ms, and the 86-token prompt reads at
~1,240 tok/s instead of ~1,356.

## Goals

- Prompt reading at least llama.cpp's speed on the six coding prompts (llama-bench pp at the same lengths).
- Short chunks (restored prefixes, agent follow-ups) back to at least their pre-P40 speed.
- **Output bit-identical to the current engine**: no reference re-freeze, prefix restores stay bitwise exact.

## Non-goals

- Decode speed (unchanged; the A/B against qwen-coder-kernel still gates it).
- The delta-rule recurrence (11 ms of the gap). llama.cpp's faster version is a chunked tensor-core form, which
  changes arithmetic; left for later.
- The 35B (`qwen4exp`, M3).

## Approaches considered

- **A. Exact (chosen).** Keep every output's arithmetic; win only through scheduling and data movement: tile-aligned
  chunks, tile shapes that fill the GPU for short chunks, and a rewritten int8 GEMM whose per-output accumulation
  order and float expressions equal today's kernels. Ceiling: about llama.cpp's kernel speed. Cost: kernel work
  with a bit-equality test as the safety net.
- **B. Arithmetic-changing.** Coarser activation scales (one per 256 instead of per 32) would remove most of the
  float epilogue, and a chunked delta rule would put the recurrence on tensor cores. Higher ceiling, but every
  change moves the references and needs the spec's 6.10 acceptance rule, whose 0.9995 correlation bar sits at this
  engine's own noise floor (0.99950 between two valid summation orders), so it cannot tell a good change from a bad
  one without a better quality measure first.
- **C. Take llama.cpp's MMQ kernels.** MIT-licensed, known speed, but their epilogue rounds scales through half2
  differently, so this is B's arithmetic change without B's upside, plus a large foreign code drop.

## Design (A)

1. **Tile-aligned chunks.** Prefill chunk lengths are whole multiples of the token tile except the last chunk of a
   range: `T = min(rem, pf_cols, roundup(ceil(rem / parts), BN))`. Bit-identical by construction (P40 made a
   column's arithmetic chunk-independent); asserted by a GPU test.
2. **Short chunks fill the GPU without split-K changes.** For chunks below one wave, choose the tile shape (64-token
   tiles, or 64-row tiles) that gives the most resident blocks. The tile configuration does not change a column's
   summation order (only the split count does), so this is exact. Target: restored-prefix TTFT and the 86-token
   prompt at or below their pre-P40 times.
3. **New int8 GEMM kernels for Q4_K and Q6_K** (`qgemm.cuh`), same interface and outputs as `k_mmq4` / `k_mmq6`
   (including the fused gate + up variant):
   - per stage, the block's loader warps unpack the raw Q4_K / Q6_K bytes once into int8 tiles and per-32 float
     scales (`d * sc`, `dmin * m`, computed with today's expressions) in shared memory;
   - compute warps load operands with `ldmatrix` and run the same `mma` and the same epilogue
     (Q4_K: `fmaf(ra * xd, c, fmaf(-rb, xs, o))`, sub-blocks in K order; Q6_K: `fmaf(rs * xd, c, o)` per 16-group in
     `k_mmq6`'s order, per 128-wide stage k / 16 = 0, 2, 4, 6, 1, 3, 5, 7), so every output is bit-identical;
   - selected through the existing `mmq_short` / `mmq_long` tunables, so the old kernels stay available for A/B and
     as a fallback.
   - Gate: bit-identical outputs against the current kernels on every matrix shape of the model (bench and GPU
     test), and faster per GEMM at 64-1024 tokens; adopt per shape only where faster.
4. **Measurement.** `bench/prompt_speed.py`: interleaved Torsion vs `llama-bench` prompt reading at the six prompt
   lengths, plus restored-prefix TTFT; results in `docs/perf/`. A frozen per-prompt sha256 of the prefill-path
   logits (in the reference JSON) pins bit-identity in the GPU tests.

## Expected result

Part 1: ~5-8% (measured in the spike). Part 3 at llama.cpp's per-column kernel speed: GEMM time ~-25%. Together:
~2,200-2,400 tok/s on the long prompts, from ~1,800.

## Left to the builder

Warp layout and stage count of the new kernels, the exact short-chunk tile rule, and the benchmark script's output
format, within the constraints above.
