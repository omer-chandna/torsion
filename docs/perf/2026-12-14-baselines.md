# Baselines on the author's machine (2026-12-14)

Before Torsion generates a token, these are the numbers it is measured against:

- **Qwen3.8 9B (`qwen35`):** qwen-coder-kernel's numbers, which the M2 port must match within 3%.
- **Qwen4 35B-A3B at Q4_K_M:** llama.cpp's best configuration, which v1.0 must beat (spec §2). The target was
  Q6_K when these runs began and moved to Q4_K_M the same day, to match the 9B's quantization level.
- **Qwen4 35B-A3B at Q6_K:** reported next to Q4_K_M, not gated.

**Machine:**
- NVIDIA GeForce RTX 4060 8 GB, driver 621.40, on an ASRock A620I Lightning WiFi (BIOS 1.28).
  - `torsion hw --measure` measures 3.3 GB/s pinned host→GPU and 251 GB/s device→device.
  - The card supports PCIe 4.0 x8, but its link runs at **PCIe 3.0 x4**: NVML reports the host side's maximum as
    gen 3 and the current width as 4. 3.3 GB/s is what a 3.0 x4 link delivers.
- Ryzen 5 7600X (AVX-512 VNNI).
- 2 × 16 GB DDR5 (31.1 GB visible).
  - The modules are rated DDR5-6000 (part number UD5-6000) but run at **4800 MT/s**: the memory profile is not
    enabled.
  - About 15 GB was available during the runs: programs held about 9.5 GB, and the kernel's non-paged pool held
    5.6 GB, several times its usual size.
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

Model: Qwen3.8 9B Q4_K_M (a fine-tune with the same architecture and quantization), GGUF sha256 `c7f6915f1d9c…`
(5.78 GB). Both engines received the same prompt token ids. The counts below are identical, and the ids are frozen in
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
- Routed experts (26.1 GB in all) that are not on the GPU are paged from the NVMe drive through llama.cpp's mmap and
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

At that rate the spec's agent turn (a 6K-token first prompt in at most 6 s) would take 1-3 minutes. Two costs
compound:
- **PCIe copies.** For each batch of 32 or more tokens, llama.cpp copies the CPU-side experts to the GPU and computes
  them there ("op offload"). Each 512-token batch therefore moves about 22 GB over the 3.3 GB/s link.
- **SSD reads.** The experts the copies read are not all in RAM, so part of each pass comes from the SSD.

`llama-bench`, `--n-cpu-moe 37`, 2048-token prompt, with the experts already in RAM:

| Prompt batch (`-ub`) | 512 | 1024 | 2048 | 512, op offload off (`-nopo 1`) |
|---|---:|---:|---:|---:|
| Prompt tok/s | 116 | 173 | 352 | 153 |

- Fewer, larger batches cut the copies: 3× faster at `-ub 2048`. A 4096-token batch (`--n-cpu-moe 38`) gave 333.
- With op offload off, the CPU computes the experts itself and beats copying them at 512-token batches.
- End to end, `-ub 2048` did not help: the benchmark at `--n-cpu-moe 36` and `37` decoded at 25.5 and 23.6 tok/s, and
  read prompts no faster. The experts did not fit in free RAM, so SSD reads dominated.
- Decode also varies from run to run with free RAM: `--n-cpu-moe 37` gave 26.0 tok/s at night and 23.6 at noon.

Decode, sampled every second (`llama-bench -n 512`, `--n-cpu-moe 35`, after other offload settings had evicted part
of the page cache):
- SSD reads start at about 0.9 GB/s and fall to about 0.1 GB/s as the page cache fills.
- CPU load rises from 25% to 75-85% of all 12 threads.
- Decode is therefore bound by CPU expert compute once the experts are in RAM, and by SSD reads until then. This
  run, warming from partly cold, averaged 20.3 tok/s.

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

| | llama.cpp b13259, best configuration | Torsion v1.0 target (spec §2, now judged at Q4_K_M) |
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
   tok/s. Each 512-token batch copies the CPU-side experts over PCIe again. Streaming each layer's experts once per
   much larger chunk (spec §6.5, "Prefill") is the planned answer.
   - At 3.3 GB/s a single pass over the experts takes about 7 s, so the ≤ 6 s agent-turn criterion cannot be met on
     this link at all.
   - At PCIe 4.0 x8 (about 13 GB/s) a pass takes about 2 s.
4. **PCIe matters for prompts, not for decode.** At decode llama.cpp computes CPU-side experts on the CPU and never
   copies them. For Torsion's GPU-side expert path, the link limits a cold expert (~2.4 MB) to about 0.7 ms. That
   makes the VRAM cache's hit rate and the CPU compute path (M5) decisive. The M3/M4 plans should be built from these
   measurements, as the earlier hardware finding already said.
5. **Three things on this machine hold back every engine,** and none needs code:
   - the PCIe 3.0 x4 link (4× below the card's 4.0 x8);
   - RAM at 4800 instead of its rated 6000 MT/s;
   - the 5.6 GB non-paged pool, which with the open programs leaves the 26 GB of Q6 experts about 15 GB of RAM.

## Qwen4 35B-A3B UD-Q4_K_M: the same quantization level as the 9B

Same benchmark and llama.cpp build (b13259), on `qwen4-35b-a3b:q4_k_m` from the catalog: 35.2 GB in two shards.
- **Size:** 2.6 GB dense weights, 20.7 GB of experts (26.1 GB at Q6) and an 11.9 GB n-gram table (22.2 GB at Q6).
  Unsloth's dynamic quantization keeps some experts above 4 bits, so the experts shrink by only 21%.
- **Download:** Hugging Face served about 2 MB/s per connection that day, so `torsion pull` alone would have taken
  about 5 hours. The shards were fetched with 16 parallel range requests (29 MB/s, 20 minutes), and `torsion pull`
  then verified both against the catalog's SHA-256.

| Configuration | write tests | refactor | explain | add comments | implement | to python | **geomean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| greedy, `--n-cpu-moe 36` | 30.4 | 29.1 | 31.5 | 30.9 | 30.9 | 31.7 | 30.8 |
| **greedy, `--n-cpu-moe 35`** | 30.6 | 32.1 | 32.0 | 31.1 | 31.4 | 32.1 | **31.5** |
| greedy, auto-fit | 29.5 | 31.3 | 30.3 | 31.7 | 31.6 | 31.0 | 30.9 |
| MTP, `--n-cpu-moe 36` | 28.5 | 29.0 | 30.4 | 29.2 | 26.5 | 28.3 | 28.6 |
| MTP + n-gram, `--n-cpu-moe 36` | 29.9 | 30.6 | 31.1 | 29.6 | 26.2 | 25.8 | 28.8 |
| thinking off, greedy, `--n-cpu-moe 35` | 31.4 | 32.5 | 29.8 | 32.1 | 32.3 | 30.9 | 31.5 |
| thinking off, MTP + n-gram, `--n-cpu-moe 36` | 34.9 | 25.9 | 33.1 | 19.7 | 26.8 | 32.2 | 28.2 |

- `--n-cpu-moe 34` would hold 7.6 GB of VRAM once loaded, the level at which Q6 spilled into shared memory, so it
  was not run. Q4 fits the same number of expert layers on the GPU as Q6 (5 of 40).
- Q4 decodes 13% faster than Q6 (31.5 against 27.9) and reads prompts about 40% faster: for example "refactor" at
  99 tok/s against 71, and "write tests" in 65 s against 83 s.
- Speculative decoding still costs speed, by less than on Q6: 28.6-28.8 tok/s against 31.5.

### Against the 9B at the same quantization level

| Decode, geomean tok/s | Qwen3.8 9B Q4_K_M | Qwen4 35B-A3B UD-Q4_K_M |
|---|---:|---:|
| llama.cpp, greedy | 44.8 (5d4c8ee, `llama-completion`) | 31.5 (b13259, `llama-server`) |
| llama.cpp, best speculative | 80.6 (MTP + n-gram) | 28.8 (MTP + n-gram) |
| qwen-coder-kernel / Torsion target | 146.0 (M2 must match) | ≥ 75 (spec §2) |

Qwen4 reads 3B active parameters per token against the 9B's 9B, so with every weight in VRAM it would be the faster
model. On this card, 35 of its 40 expert layers sit in RAM, so llama.cpp runs it at 70% of the 9B's greedy speed.
Speculation, which nearly doubles the 9B, does not help Qwen4 at all.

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
