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

The plugin is copied next to the `torsion` binary in `target/<profile>/`. GPU tests are `#[ignore]`d;
run them with `cargo test --features cuda -- --ignored`. CI has a compile-only CUDA job (no GPU).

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
