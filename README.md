# torsion
an open source inference engine for your pc 

## Build from source

Prerequisites: Rust (install with [rustup](https://rustup.rs)), CMake 3.24 or newer, and a C++17 compiler.

```
cargo build --release
cargo test --workspace
```

`cargo build --release` leaves the binary at `target/release/torsion` (`target\release\torsion.exe` on Windows). To install it onto your PATH instead, run `cargo install --path crates/torsion-cli`.

## Requirements

NVIDIA GPUs need only the NVIDIA driver; no CUDA toolkit is required. The v1 engines need an NVIDIA GPU.

## Quickstart

```
torsion hw --measure          # detect this machine and benchmark disk, RAM and GPU links
torsion recommend             # catalog models that fit, with fit class, speed estimate and context
torsion recommend --quant any --fit any
torsion models                # GGUFs already on disk (Ollama, LM Studio, Hugging Face cache, llama.cpp)
torsion pull qwen4-35b-a3b:q6_k   # resumable, SHA-256 verified download (~51 GB; q4_k_m is ~35 GB)
torsion config set recommend.quant q5_k_m
torsion config get recommend.quant
torsion config path
```

On Linux and macOS everything lives in `~/.torsion` (`config.toml`, `hw.json`, `models/`). On Windows the config file is `%APPDATA%\torsion\config.toml`, while the large data goes to `%LOCALAPPDATA%\torsion` (`models\` and `hw.json`), so roaming profiles never sync model files. `TORSION_HOME` overrides all of it: with it set, everything lives under that one directory.
