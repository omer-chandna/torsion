# torsion
an open source inference engine for your pc 

## Build from source

Prerequisites: Rust (install with [rustup](https://rustup.rs)), CMake 3.24 or newer, and a C++17 compiler.

```
cargo build --release
cargo test --workspace
```

## Quickstart

```
torsion hw --measure          # detect this machine and benchmark disk, RAM and GPU links
torsion recommend             # catalog models that fit, with fit class, speed estimate and context
torsion recommend --quant any --fit any
torsion models                # GGUFs already on disk (Ollama, LM Studio, Hugging Face cache, llama.cpp)
torsion pull qwen4-35b-a3b:q6_k   # resumable, SHA-256 verified download
torsion config set recommend.quant q5_k_m
torsion config get recommend.quant
torsion config path
```

The config file is `~/.torsion/config.toml` (`%APPDATA%\torsion\config.toml` on Windows); `TORSION_HOME` overrides the directory.
