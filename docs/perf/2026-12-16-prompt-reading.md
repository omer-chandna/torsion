# Prompt reading: the qwen35 prefill against llama.cpp (2026-12-16)

Goal (`docs/specs/2026-12-16-prompt-reading-design.md`): read prompts at least as fast as llama.cpp on the six coding
prompts, and restored short remainders at least as fast as before the chunking-exact fix, with every output
bit-identical to the engine at `62cde6a`. Bit-identity is pinned by `prefill_logits_sha256` per task in
`bench/data/qwen38_9b_reference.json`, checked by `prefill_logits_match_reference` and
`prefill_is_bit_identical_across_tunables` (`crates/torsion-sys/tests/qwen35_gpu.rs`).

## Machine

- NVIDIA GeForce RTX 4060 8 GB, driver 621.40; PCIe gen 3 x4.
- Ryzen 5 7600X, 2 x 16 GB DDR5 at 4800 MT/s. Windows 11.
- Model: Qwen3.8 9B Q4_K_M, GGUF sha256 `c7f6915f1d9c...`. llama.cpp `5d4c8ee`.

## Before

Interleaved, 3 rounds, order alternating, `--reps 5` inside each run; median over rounds. Torsion is the tree after
`bf6d0ce` (K splits follow the matrix shape; default tunables give the same splits as before).

```text
cargo build --release --features cuda -p torsion-sys --example prompt_timing
python bench/prompt_speed.py --model <gguf> --llama-bin <llama.cpp build/bin> --path-add <CUDA runtime DLL folder> --rounds 3
```

Each round runs `target/release/examples/prompt_timing --reps 5` and
`llama-bench -m <gguf> -p 2368,1138,1680,1073,86,984 -n 0 -r 5 -fa 1 -ngl 99 -o json`, one after the other.

Prompt tok/s:

| Task (prompt tokens) | llama.cpp | Torsion | Ratio |
|---|---:|---:|---:|
| write tests (2368) | 2277.5 | 1801.9 | 0.791 |
| refactor (1138) | 2222.1 | 1826.5 | 0.822 |
| explain (1680) | 2234.7 | 1894.2 | 0.848 |
| add comments (1073) | 2188.8 | 1739.8 | 0.795 |
| implement (86) | 1750.1 | 1218.2 | 0.696 |
| to python (984) | 2182.3 | 1964.9 | 0.900 |
| **geometric mean** | 2134.4 | 1720.8 | 0.806 |

Torsion restored-prefix TTFT of the "refactor" prompt (1138 ids), prefill of the last N tokens after `restore`, ms:

| Tokens left | 1 | 7 | 70 |
|---|---:|---:|---:|
| ms | 41.1 | 42.9 | 68.2 |

### Where the time goes (Nsight Compute, "refactor", 1,138 tokens, GPU time)

Measured on 2026-12-16 for the design (`docs/specs/2026-12-16-prompt-reading-design.md`), at 1070b2f plus the restore fix; not re-measured since.

| Component | Torsion | llama.cpp (`llama-bench -p 1138 -fa 1`) |
|---|---:|---:|
| FFN gate + up | 231 ms | 179 ms |
| Other Q4_K | 189 ms | 139 ms |
| Q6_K | 112 ms | 79 ms |
| Delta rule | 38 ms | 27 ms |
| Activation quantization | 22 ms | 19 ms |
| Rest | 50 ms | 54 ms |
| **Total** | **642 ms** | **497 ms** |

The gap is in the int8 GEMMs (gate + up, other Q4_K, Q6_K): about 135 of the 145 ms (52 + 50 + 33).

## After

Torsion at `2a2f4ec` (default tunables: `mmq_short` 5, `mmq_long` 5). Same machine, model and llama.cpp build as
"Before"; same commands:

```text
cargo build --release --features cuda -p torsion-sys --example prompt_timing
python bench/prompt_speed.py --model <gguf> --llama-bin <llama.cpp build/bin> --path-add <CUDA runtime DLL folder> --rounds 3
```

Prompt tok/s, median of 3 interleaved rounds:

| Task (prompt tokens) | llama.cpp | Torsion | Ratio | Before (ratio) |
|---|---:|---:|---:|---:|
| write tests (2368) | 2293.0 | 2148.3 | 0.937 | 1801.9 (0.791) |
| refactor (1138) | 2249.5 | 2145.4 | 0.954 | 1826.5 (0.822) |
| explain (1680) | 2259.5 | 2079.7 | 0.920 | 1894.2 (0.848) |
| add comments (1073) | 2217.3 | 2047.3 | 0.923 | 1739.8 (0.795) |
| implement (86) | 1783.3 | 1478.5 | 0.829 | 1218.2 (0.696) |
| to python (984) | 2222.4 | 2146.0 | 0.966 | 1964.9 (0.900) |
| **geometric mean** | 2163.0 | 1990.8 | **0.920** | 1720.8 (0.806) |

The "Before (ratio)" column is the ratio against the llama.cpp run of the Before table above, not the llama.cpp column of this table.

Restored-prefix TTFT of the "refactor" prompt, ms:

| Tokens left | 1 | 7 | 70 |
|---|---:|---:|---:|
| After | 29.7 | 31.2 | 56.8 |
| Before | 41.1 | 42.9 | 68.2 |
| Target (pre-P40) | 21.3 | 24.2 | 61.6 |

Against the goals: the long prompts went from 0.79-0.90 to 0.92-0.97 of llama.cpp and the geometric mean from 0.806
to 0.920, short of 1.0. The restored remainder of 70 tokens is under its pre-P40 time; those of 1 and 7 tokens are
~11 ms faster than before but still ~8 ms over theirs.

Decode is unchanged: `python bench/ab_qwen35.py --model <gguf> --qck-dir <qwen-coder-kernel> --python <its python>
--rounds 3 --reps 2` passes (geometric mean 150.5 vs qwen-coder-kernel's 146.1 tok/s, ratio 1.030; Torsion's tokens
equal the reference's on every task; Torsion and qwen-coder-kernel (`qck`, the read-only port source) differ on the two
re-frozen tasks "add comments" and "implement" by design, see `revisions` and `qck_greedy_tokens` in
`bench/data/qwen38_9b_reference.json`).

### What changed

- Chunks are cut in whole token tiles (`pf_chunk_len`).
- `k_mmq4u` / `k_mmq6u` unpack each weight tile once per block into int8 in shared memory and feed `ldmatrix`, with
  `k_mmq4` / `k_mmq6`'s per-output order and float expressions (Q6_K: 16-groups per 128-wide stage in `k_mmq6`'s order
  0, 2, 4, 6, 1, 3, 5, 7). Per chunk of 64-1024 tokens, against the old
  kernels' default for that length (Nsight Compute, the model's GEMMs): Q4_K about equal at 64 tokens (30.9 vs 30.6 ms)
  and 9-12% faster at 128-1024; Q6_K 8-14% faster at 64-1024.
- `mmq_short` / `mmq_long` value 5 (the new default for both) runs them with the smallest token tile of 32 / 64 / 96 /
  128 that covers the chunk, so a short chunk (a restored remainder, a short prompt) computes one partly filled tile
  instead of a 128-wide one. Values 0-4 still select the older fixed configurations.

GPU time of every kernel of a restored prefill of the last N tokens of "refactor" (Nsight Compute,
`gpu__time_duration.sum`, ms; all 64-token tiles = configuration 4):

```text
ncu.exe --metrics gpu__time_duration.sum --cache-control none --clock-control none --csv --print-units base --kernel-name-base demangled <test or example binary, restoring a prefix and prefilling N tokens>
```

| N | 1 | 4 | 7 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64-token tiles | 44.5 | | 46.2 | 46.0 | 47.2 | 48.0 | 50.2 |
| 32-token tiles | 30.3 | 31.6 | 31.8 | 32.4 | 34.0 | 47.3 | 48.6 |

96-token tiles against the 128-token configuration 3, `prompt_timing --reps 5`, ms: "implement" (one 86-token chunk)
57.2 vs 67.6, restored remainder of 70 tokens 56.1 vs 66.6.

Tried and dropped: a one-thread-per-row dp4a kernel for chunks of up to 8 tokens (bit-identical to the tiled kernels
in a scratch harness) tied the 32-token tiles at one token (29.6 vs 30.3 ms) and lost at 4 and 7 (32.6 / 37.2 vs 31.6 /
31.8 ms).

### Where 1 and 7 tokens still go

A restored one-token remainder runs the int8 GEMM path (the path follows the whole sequence, for exactness). Its
GEMMs stream every weight once, like decode's GEMVs, but take ~25 of the ~30 ms (the LM head is 3.3 ms): with
32-token tiles the FFN gate + up reads its weights at ~210 GB/s, the 4096 x 4096 Q4_K matrices at ~96 GB/s (32 blocks
of 128 rows, one per SM: 1.33 waves) and the Q6_K FFN down at ~140 GB/s. A tile of fewer than 128 rows, or more than
one block per SM, would be the next step; both mean a new kernel shape, not a new tile width.

### Register pressure

`k_mmq4u` and `k_mmq6u` run one 256-thread block per SM (`__launch_bounds__(256, 1)`) and use most of the register
file (CUDA 12.8 for sm_89, `-Xptxas -v`): `k_mmq4u` 255 registers with 8-24 bytes of spills at 96 / 128-token tiles,
241 at 64, 167-168 at 32; `k_mmq6u` 249-255, no spills. A different toolchain may allocate differently and spill more:
that can cost speed, never bits (spills do not change the arithmetic).
