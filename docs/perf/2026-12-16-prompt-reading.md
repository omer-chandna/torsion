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

The gap is in the int8 GEMMs (gate + up, other Q4_K, Q6_K): about 125 of the 145 ms.
