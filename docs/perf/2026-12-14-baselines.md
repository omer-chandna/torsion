# Baselines on the author's machine (2026-12-14)

Before Torsion generates a token, these are the numbers it is measured against:

- **Qwen3.8 9B (`qwen35`):** qwen-coder-kernel's numbers, which the M2 port must match within 3%.
- **Qwen4 35B-A3B at Q6_K:** llama.cpp's best configuration, which v1.0 must beat (spec §2).

**Machine:**
- NVIDIA GeForce RTX 4060 8 GB, driver 621.40. NVML reports a PCIe 3.0 x8 link; `torsion hw --measure` measures
  3.3 GB/s pinned host→GPU and 251 GB/s device→device.
- Ryzen 5 7600X (AVX-512 VNNI).
- 32 GB DDR5 (31.1 GB visible). About 10-12 GB was free during the runs; the rest was taken by other programs.
- Samsung 980 PRO, measured at 6.4 GB/s sequential and 6.6 GB/s random direct reads.
- Windows 11.

**Benchmark:**
- The six coding chat requests of qwen-coder-kernel's decode benchmark, frozen in `bench/data/coding_prompts.json`.
- Each is rendered with the GGUF's own chat template, in its default mode, and generates exactly 256 tokens greedy.
- Context is 32768.
- The aggregate is the geometric mean of decode tok/s over the six requests (the spec's speed criterion). Each task
  keeps the best of 2 runs unless noted.

**llama.cpp:**
- Commit `5d4c8ee` (`kernel-sanders/third_party/llama.cpp`), CUDA build with `-fa on`.
- `bench/llama_baseline.py` drives it: `llama-completion` for plain greedy, `llama-server` for its own speculative
  decoding.
- llama-server keeps its n-gram tables across requests, so running the same prompt twice replays the first run's
  output. For example, "explain" ran at 62 tok/s, then 190 tok/s on the repeat. Speculative runs therefore use
  `--fresh-server`, a new server per run, so each request stands on its own as the benchmark defines it.

## Qwen3.8 9B Q4_K_M (`qwen35`): the target for the M2 port

Model: Ollama `eriktonon/qwen3.8-uncensored:9b`, blob `sha256-c7f6915f…3408` (5.78 GB). Both engines received the
same prompt token ids. The counts below are identical, and the ids are frozen in
`bench/data/qwen38_9b_reference.json` together with qwen-coder-kernel's 256 greedy tokens per task and its logits
hash.

Decode tok/s:

| Task (prompt tokens) | qwen-coder-kernel, spec | llama.cpp greedy | llama.cpp MTP | llama.cpp MTP + n-gram |
|---|---:|---:|---:|---:|
| write tests (2368) | 97.4 | 44.5 | 60.1 | 60.3 |
| refactor (1138) | 350.3 | 44.8 | 82.9 | 191.0 |
| explain (1680) | 106.6 | 44.7 | 62.9 | 62.2 |
| add comments (1073) | 206.9 | 44.8 | 74.8 | 82.7 |
| implement (86) | 115.7 | 45.2 | 70.4 | 69.7 |
| to python (984) | 111.4 | 44.9 | 65.5 | 66.2 |
| **geometric mean** | **146.0** | **44.8** | **69.0** | **80.6** |

The columns are:
- **qwen-coder-kernel, spec:** `benchmarks/decode_bench.py --ctx 32768` at `8461273`. MTP and prompt-lookup drafts,
  output equal to greedy.
- **llama.cpp greedy:** `llama-completion -ngl 99 -fa on --temp 0 --ignore-eos`.
- **llama.cpp MTP:** `llama-server --spec-type draft-mtp`, 3 drafts per round, the default. With
  `--spec-draft-n-max 6` the geometric mean drops to 64.9.
- **llama.cpp MTP + n-gram:** `llama-server --spec-type draft-mtp,ngram-mod --fresh-server`, one run per task. That
  is llama.cpp's best configuration found for this model.

Plain greedy through llama-server is 41.4 tok/s, against 44.8 through llama-completion, so the server costs about
8%.

qwen-coder-kernel is 3.3× llama.cpp's greedy decode and 1.8× its best speculative configuration. The M2 gate is the
first column within 3%: a geometric mean of at least 141.6 tok/s, with every token equal to the frozen reference.

## Qwen4 35B-A3B UD-Q6_K: what Torsion has to beat

**Model:**
- `torsion pull qwen4-35b-a3b:q6_k`: Unsloth `UD-Q6_K`, two shards of 29.2 GB and 21.8 GB (50.9 GB).
- The download took 27 minutes at about 31 MB/s and was hash-verified.

**llama.cpp version:**
- Spec §6.11 asks M3's first task to check that the pinned llama.cpp (`5d4c8ee`) loads this exact file, and to pin
  the newest llama.cpp release that does if it doesn't. That check was done here.
- `5d4c8ee` refuses the file: it knows the `qwen4exp` architecture but not the file's pre-tokenizer, failing with
  `unknown pre-tokenizer type: 'qwen4'`. Support arrived in `74e7f4465` ("model: qwen4", 2026-12-03).
- The newest release, `b13259` (`8d406b03c`, 2026-12-14), was built with CUDA for sm_89 in a git worktree at
  `kernel-sanders/third_party/llama.cpp-b13259`. That is the pin for Qwen4 comparisons.
- The `5d4c8ee` build stays as it is for qwen-coder-kernel's own checks.

Two workarounds were needed to build `b13259` against the user-local CUDA 12.8 toolkit:
- **`nvml.h`:** `ggml-cuda.cu` now includes it, and the toolkit doesn't ship it. llama.cpp loads NVML at run time,
  so only the header is needed. CUDA 11.2's copy was used, in a folder of its own.
- **Two brand constants:** that copy lacks `NVML_BRAND_QUADRO_RTX` (12) and `NVML_BRAND_NVIDIA_RTX` (13), which
  were added to it. llama.cpp uses them only to choose fp32 accumulation on Quadro / RTX workstation cards, which
  is always false on a GeForce card.

**Template:**
- Qwen4's chat template defaults to thinking on, with "Reasoning effort is set to high." as an extra system message.
  That is why every prompt is 10 tokens longer than the 9B's.
- It uses Hugging Face's `{% generation %}` block. `bench/llama_baseline.py` renders that as its body; Torsion's
  template engine will need the same in M3.
- The default mode is the gate. Thinking off is reported too, per spec §2.

**Placement:**
- 50.9 GB of weights against 8 GB of VRAM and 31 GB of RAM, about 10 GB of it free.
- The 25.3 GB of routed experts that are not on the GPU are paged from the NVMe drive through llama.cpp's mmap and
  the OS page cache.
- `--n-cpu-moe N` keeps the experts of the first N of 40 layers on the CPU. The rest of each layer is always on the
  GPU (`-ngl 99`).

### Greedy, thinking on (template default)

One run per task, one server per configuration. Decode tok/s:

| Configuration | write tests | refactor | explain | add comments | implement | to python | **geomean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--n-cpu-moe 40` (all experts on CPU) | 21.6 | 21.6 | 22.4 | 19.5 | 25.0 | 22.9 | 22.1 |
| `--n-cpu-moe 37` | 26.4 | 25.2 | 26.8 | 25.3 | 27.0 | 25.1 | 26.0 |
| **`--n-cpu-moe 35`** | 26.4 | 28.2 | 28.4 | 28.1 | 27.9 | 28.4 | **27.9** |
| `--n-cpu-moe 34` | 8.2 | 8.3 | 8.3 | 8.4 | 8.4 | 8.4 | 8.3 |
| `--n-cpu-moe 33` | 7.3 | 7.8 | 7.5 | 7.7 | 8.2 | 7.8 | 7.7 |
| auto-fit (no `-ngl`, llama.cpp `--fit`) | 24.2 | 26.2 | 26.6 | 27.8 | 27.1 | 27.1 | 26.5 |

- Each expert layer moved onto the GPU helps, until the sixth. At `--n-cpu-moe 34` VRAM is full (7.6 of 8.0 GB);
  the Windows driver spills into shared system memory, and decode collapses to 8 tok/s.
- llama.cpp's own fitting lands one step short of the best setting.

Prompt reading is where llama.cpp suffers most:

| Configuration | write tests (2378 tokens) | refactor (1148) | add comments (1083) | to python (994) |
|---|---:|---:|---:|---:|
| `--n-cpu-moe 35` | 32 tok/s, **83 s** wall | 71 tok/s, 25 s | 69 tok/s, 25 s | 87 tok/s, 21 s |

Each prompt chunk touches nearly every expert, so each 512-token batch pages most of the 25 GB of CPU-side experts
through the page cache. At that rate the spec's agent turn (a 6K-token first prompt in at most 6 s) would take 1-3 minutes.

### llama.cpp's own speculative decoding, thinking on

- MTP needs VRAM of its own: the MTP layer, plus the draft context's KV cache and buffers. At `--n-cpu-moe 35` it
  spills (11 tok/s, stopped early).
- These runs use `--n-cpu-moe 36` with the MTP layer's experts on the CPU (`--spec-draft-cpu-moe`), and
  `--fresh-server`.

| Configuration | write tests | refactor | explain | add comments | implement | to python | **geomean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--spec-type draft-mtp` | 21.7 | 22.3 | 20.7 | 24.2 | 18.4 | 22.9 | 21.6 |
| `--spec-type draft-mtp,ngram-mod` | 22.9 | 22.6 | 21.0 | 24.9 | 15.7 | 23.3 | 21.5 |

- MTP drafts are accepted 50-66% of the time (for example 161 of 282 on "write tests"), but speculation makes
  llama.cpp slower here.
- A verify pass over 3-4 columns routes each column to its own 8 experts. The union of those experts is read from
  RAM or SSD and computed on the CPU, so a verify step costs far more than a single-token step.
- With thinking on, the reply seldom repeats the prompt, so n-gram drafts add nothing.

### Thinking off (`enable_thinking: false`)

| Configuration | write tests | refactor | explain | add comments | implement | to python | **geomean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| greedy, `--n-cpu-moe 35` | 26.9 | 27.9 | 26.1 | 28.4 | 28.5 | 27.9 | **27.6** |
| MTP + n-gram, `--n-cpu-moe 36` | 21.9 | 18.6 | 25.4 | 14.4 | 20.7 | 25.6 | 20.7 |

- Without thinking, the reply copies code, and n-gram drafts are accepted far more often: 219 of 244 on "refactor",
  215 of 297 on "add comments".
- Those are exactly the tasks that get slower. `ngram-mod` drafts up to 64 tokens, and a wide verify pass touches
  most experts.
- Speculation only pays off here if verifying is cheap. With experts outside VRAM, a verify pass must be planned
  around which experts the drafted columns will need. That is the "expert-aware draft policy" in the spec's M6 list.

### Summary: the bar for Torsion on this machine

| | llama.cpp b13259, best configuration | Torsion v1.0 target (spec §2) |
|---|---:|---:|
| Decode, coding benchmark, geomean (thinking on) | **27.9 tok/s** (greedy, `--n-cpu-moe 35`) | ≥ 75 tok/s |
| Decode, thinking off | 27.6 tok/s | reported |
| Reading a 2.4K-token prompt from cold | 83 s (32 tok/s) | 6K tokens in ≤ 6 s |

Takeaways:
1. **Decode at 27.9 tok/s is 2.5× the `torsion recommend` estimate for this model** ("~11 tok/s*"), even through
   mmap paging. The estimator is too pessimistic for a machine whose page cache can hold a large share of the
   experts. Spec §9 requires checking the estimator against measured numbers; this is the first such number.
2. **The 75 tok/s target is 2.7× llama.cpp's best.** llama.cpp's own speculative decoding makes it slower on this
   model and card, so the gap must come from what Torsion adds:
   - expert caching across columns and tokens;
   - lookahead prefetch over a direct-I/O SSD tier instead of page faults;
   - speculative verify that fetches each expert once for all columns (spec §6.5);
   - an expert-aware draft policy.
3. **Prompt reading is llama.cpp's weakest point.** It is 30-90 tok/s against the agent-turn criterion's ~1000+
   tok/s. Each 512-token batch re-pages the CPU-side experts. Streaming each layer's experts once per much larger
   chunk (spec §6.5, "Prefill") is the planned answer.
4. **PCIe matters less than assumed for decode.** llama.cpp computes CPU-side experts on the CPU and never copies
   them over the 3.3 GB/s link. For Torsion's GPU-side expert path, the link limits a cold expert (~2.4 MB) to about
   0.7 ms. That makes the VRAM cache's hit rate and the CPU compute path (M5) decisive. The M3/M4 plans should be
   built from these measurements, as the earlier hardware finding already said.

## Commands

```powershell
# qwen-coder-kernel (from its checkout, 8461273)
python -m benchmarks.decode_bench --ctx 32768 --output qck.json

# llama.cpp (LLAMA = a build/bin folder, CUDA = the CUDA runtime's bin folder, MODEL = the GGUF, first shard)
python bench/llama_baseline.py --bin $LLAMA --path-add $CUDA --model $MODEL                    # llama-completion, greedy
python bench/llama_baseline.py --server --bin $LLAMA --path-add $CUDA --model $MODEL -- --spec-type draft-mtp
python bench/llama_baseline.py --server --fresh-server --reps 1 --bin $LLAMA --path-add $CUDA --model $MODEL `
    -- --n-cpu-moe 36 --spec-type draft-mtp,ngram-mod --spec-draft-cpu-moe
python bench/llama_baseline.py --server --reps 1 --chat-kwargs '{"enable_thinking": false}' `
    --bin $LLAMA --path-add $CUDA --model $MODEL -- --n-cpu-moe 35
```

Raw JSON for each run was kept outside the repository, as qwen-coder-kernel does with its `experiments/results`.
