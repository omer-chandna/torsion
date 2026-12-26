# Contributing to Torsion

## Workflow

- Branch from `main`. Name branches with a prefix: `feat/`, `fix/`, `docs/` or `perf/`
  (for example `feat/m2-cuda-kernels`).
- Use [conventional commit](https://www.conventionalcommits.org/) messages
  (`feat:`, `fix:`, `docs:`, `perf:`, `build:`, `test:`, `refactor:`, `chore:`).
- One concern per commit.
- Open pull requests into `main`. CI must be green before merging.
- Pull requests that touch GPU code must paste GPU test results into the PR description,
  since CI runners have no GPU.

## Checks

CI runs these on Linux, Windows and macOS:

```
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Tests never touch the real network.

## Building with CUDA

The CUDA backend is a separate plugin (`torsion_cuda.dll` / `libtorsion_cuda.so`) that the
main binary loads at run time, so Torsion still works without CUDA. It is off by default.
Enable it with the `cuda` cargo feature (`cargo build --features cuda`); it needs:

- a CUDA toolkit 12.8 or newer with `nvcc`, CMake 3.24+ and Ninja (on Windows also the MSVC build tools);
- `TORSION_CUDA_PATH`, the toolkit folder. Without it `CUDA_PATH` is used. The build refuses an
  `nvcc` older than 12.8 and names the path and version it found;
- optionally `TORSION_CUDA_ARCHS`, in CMake syntax (default `native`, the GPU in this machine).
  CI and releases use `80-real;86-real;89-real;90-real;120-real;120-virtual`. Pre-Ampere GPUs
  (sm_75 and older) are not built.

The plugin is copied next to the `torsion` binary in `target/<profile>/`. CI has a compile-only CUDA
job (no GPU).

## GPU and model tests

Tests that need an NVIDIA GPU, a real model or llama.cpp are `#[ignore]`d, so `cargo test` skips
them. They read these environment variables:

| Variable | Purpose |
| --- | --- |
| `TORSION_QWEN35_GGUF` | Path to the Qwen3.8 9B Q4_K_M GGUF that the `qwen35` tests and the frozen reference in `bench/data/qwen38_9b_reference.json` use (GGUF sha256 `c7f6915f1d9c…`). Tests that need it panic naming it when it is unset. |
| `TORSION_QWEN4_GGUF` | Path to shard 1 of the Qwen4 35B-A3B `UD-Q4_K_M` GGUF (architecture `qwen4exp`, shard 2 beside it). Used by `qwen4exp_gpu` (panics if unset) and the tokenizer/chat-template tests against `bench/data/qwen4_35b_reference.json` (print a note and pass when unset). |
| `LLAMA_CPP_BIN` | llama.cpp's `build/bin` folder. The tokenizer test compares with `llama-tokenize` and the runtime test with `llama-completion`; both skip that comparison when it is unset. |
| `LLAMA_CPP_DLL_DIR` | On Windows, the folder of the CUDA runtime DLLs that llama.cpp was built against. The runtime test puts it on `llama-completion`'s PATH. `llama-tokenize` does not get it, so put the folder on PATH yourself too. |
| `TORSION_TEST_GGUF` | Any GGUF file, for `torsion-gguf`'s `reads_real_model_header`. |

Run them with the `cuda` feature, in release, one test at a time (the `qwen35` engine allows one
live instance per process, and the 9B model fills most of an 8 GB card, so run one suite at a time
too):

```
cargo test --release --features cuda -p torsion-sys --test qwen35_gpu -- --ignored --test-threads=1
cargo test --release --features cuda -p torsion-sys --test qwen4exp_gpu -- --ignored --test-threads=1
cargo test --release --features cuda -p torsion-runtime --test qwen35_gpu -- --ignored --test-threads=1
cargo test --release -p torsion-runtime --test prefix -- --ignored --test-threads=1
cargo test --release --features cuda -p torsion-server --test qwen35_gpu -- --ignored --test-threads=1
cargo test --release -p torsion-tokenizer --test qwen35_model -- --ignored --test-threads=1
```

`cargo test --release --features cuda -- --ignored --test-threads=1` runs all of them, including
the hardware measurements in `torsion-hw`, whose thresholds are for the author's machine.

Kernel bit-equality checks: `native/tools/qgemm_bitcheck/` holds two standalone programs that compare the unpacked-tile int8 GEMMs (`k_mmq4u`, `k_mmq6u`) with the kernels they must equal bit for bit (`k_mmq4`, `k_mmq6`) on random weights, over every tile shape the engine runs, partial tiles, split K and the fused gate + up. They need a GPU and are not part of the cargo or CMake builds. Run them after touching `native/cuda/qgemm.cuh`; each prints `OK: 0 mismatches` and exits 0 (so does `check_qgemv` below):

```
nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda -o check_mmq4u native/tools/qgemm_bitcheck/check_mmq4u.cu && ./check_mmq4u
nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda -o check_mmq6u native/tools/qgemm_bitcheck/check_mmq6u.cu && ./check_mmq6u
```

`native/tools/qgemv_bitcheck/check_qgemv.cu` checks the qwen4exp weight-format kernels against the scalar CPU reference in `native/core/ref/quant_ref.cpp`, bit for bit: row dequantization (Q5_K, IQ4_XS, IQ4_NL, BF16, F16) against values frozen from ggml's own `dequantize_row_*` (`data/README`), the llama.cpp-exact q8_1 activation quantization, and the column-batched GEMVs (Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS with q8_1 activations; BF16 and F32 with f32 activations) at batch widths 1, 2, 7, 16 and 64, each column also against the other widths. Run it from the repository root after touching `native/cuda/qgemv.cuh`, `native/cuda/dequant.cuh` or the reference:

```
nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda -I native/core/ref -o check_qgemv native/tools/qgemv_bitcheck/check_qgemv.cu native/core/ref/quant_ref.cpp && ./check_qgemv
```

`native/tools/qwen4exp_check/check_ops.cu` checks every `qwen4exp` device op (`qwen4exp_ops.cuh`: hyper-connection mix/combine, GDN conv/delta/gated norm, gated attention, QSA indexer pool/q_prep/score/topk/sparse attention, MoE router/SwiGLU/reduce, PLE dequant/gate/dilated conv, `Q5_K`/`Q6_K` token embeddings, and argmax) against the scalar CPU reference in `native/core/ref/qwen4exp_ref.cpp`. It also checks the routed experts' activation (`native/core/expert_act.h`) against its CPU version in `native/cpu/expert_act.cpp`, the grouped expert kernels against the per-expert ones, the lookahead kernel (`qwen4exp_lookahead.cuh`) against the same prediction computed on the CPU, and the fused decode kernels (`qwen4exp_fused.cuh`, and `k_router_post` and `k_hand_finish` in `qwen4exp_hybrid.cuh`) against the kernels they replace. Build it with `--use_fast_math` (matching `qwen4exp_cuda.cu`):

```
nvcc -O3 -std=c++17 --use_fast_math -arch=sm_89 -I native -I native/include -I native/core -I native/cuda -I native/core/ref -I native/engines/qwen4exp -o check_ops native/tools/qwen4exp_check/check_ops.cu native/core/ref/qwen4exp_ref.cpp native/core/ref/quant_ref.cpp native/cpu/expert_act.cpp && ./check_ops
```

(`-arch` is your GPU's compute capability, at least `sm_80`; on Windows run from a shell with the MSVC environment loaded. With GCC or Clang as the host compiler add `-Xcompiler -ffp-contract=off` to the `check_ops` command: the CPU's bits are defined without contraction. The sources turn it off themselves for MSVC.)

Prompt-reading speed: `cargo run --release --features cuda -p torsion-sys --example prompt_timing -- [--reps N] [--set name=value]...` prints Torsion's prefill times as JSON, and `python bench/prompt_speed.py --model <gguf> --llama-bin <llama.cpp build/bin>` compares them with `llama-bench` in interleaved rounds.

## Test hooks

These environment variables exist so tests and developers can control the environment:

| Variable | Purpose |
| --- | --- |
| `TORSION_HOME` | Overrides the Torsion config and data directory. Without it, Windows keeps `config.toml` in `%APPDATA%\torsion` and `models\` and `hw.json` in `%LOCALAPPDATA%\torsion`; Linux and macOS use `~/.torsion`. |
| `TORSION_HW_PROFILE` | Path to a JSON hardware profile that replaces detection; the measurement cache is ignored. |
| `TORSION_CATALOG` | Path to a TOML catalog that replaces the embedded one. |
| `TORSION_DISK_FREE` | Free disk space in bytes, replacing the real value (download space checks only; `recommend` ignores free space). |
| `HF_ENDPOINT` | Overrides the Hugging Face download endpoint (tests point it at a local server). |

Tests that run the CLI also set `HF_TOKEN=""` and `HF_HOME` to a temp directory, so a real Hugging Face token never reaches a test server, and point `OLLAMA_MODELS`, `LLAMA_CACHE` and `HF_HUB_CACHE` (plus every `paths.*` config key a test does not use) at empty temp directories, so `torsion models` never scans the real user's model folders.

## License

By contributing you agree that your contributions are licensed under the Apache License 2.0.
