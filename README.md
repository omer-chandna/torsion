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
torsion config set serve.ctx 80K   # torsion serve and torsion connect defaults: serve.port, serve.ctx, serve.kv
torsion config set serve.kv kv8
torsion config path
```

### Serve a model and measure it

The GPU engines live in a plugin that is built only with the `cuda` feature (CUDA toolkit 12.8 or newer; set `TORSION_CUDA_PATH` to it if `CUDA_PATH` points at an older one). Without it, `torsion serve` and `torsion bench` answer a GPU model with an error that names the plugin path.

```
cargo build --release --features cuda
torsion serve                  # OpenAI-compatible API on http://127.0.0.1:8090/v1
torsion serve --port 8080 --ctx 16384 --kv kv8
torsion bench <name from torsion models> --reps 2 --output bench.json
```

`torsion serve` takes no model argument. Each request's `model` field names one: a name printed by `torsion models`, a catalog id of a downloaded model (`qwen4-35b-a3b:q6_k`), or the absolute path of a file ending in `.gguf` (on Windows a drive-letter path such as `C:\models\m.gguf`; network shares and `\\?\` or `\\.\` paths are refused). A model `torsion models` found, such as an Ollama blob with no extension, also answers to its own path. A name that matches more than one model is refused with a 400 that lists the ids to use instead. The model loads on its first request and unloads after an hour without any; requests run one at a time. Decoding is greedy and speculative, so `temperature`, `top_p` and `top_k` are ignored. So are `response_format` and a `tool_choice` that forces a call (`"required"` or a named function): the model may answer in plain text. `n` must be 1. Press Ctrl-C to stop it: the request in progress ends at its next step and the server shuts down; a second Ctrl-C, or a shutdown that takes over 10 seconds, quits at once.

`GET /v1/models` lists the complete models that an engine in this build runs. A request for a model that cannot run here gets a 400 whose `code` says why (`unsupported_architecture`, `engine_unavailable`, `incomplete_model`, `invalid_gguf`, `no_mtp_head` or `unsupported_model`), so clients do not retry it; running out of GPU memory and other engine failures are 500s.

The server reuses the previous request's prompt: when a conversation grows by a turn, only the new part is prefilled. It holds one conversation at a time, so an unrelated request in between (OpenCode's request for a session title, for example) costs the next step of the conversation a full prefill. Text in messages that spells a special token, such as `<|im_start|>`, is read as that token, as llama.cpp reads it.

The API has no authentication. It reads a POST body only when it is sent as `Content-Type: application/json` (else 415), and on a loopback address (the default is 127.0.0.1) it answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]` (else 403), so web pages open in your browser cannot use it. A `--host` that is not a loopback address lets every machine that can reach it use the API; `torsion serve` warns when it starts that way.

A request whose prompt plus `max_tokens` is longer than `--ctx` gets a 400 `context_length_exceeded`, so the agent must know the context `torsion serve` runs with.

### Connect a coding agent

`torsion connect opencode` makes a local model OpenCode's coder: OpenCode's own model keeps the conversation and the planning, and hands substantial coding to a `torsion-coder` subagent that runs on `torsion serve`.

```
torsion connect opencode                       # every project; the coder runs the only model torsion serve can run here
torsion connect opencode --model qwen35-9b:q4_k_m --ctx 80K
torsion connect opencode --project             # only the current directory's project
torsion connect --status                       # what is connected, and whether torsion serve is up
torsion connect opencode --undo                # put everything back (add --project for a project)
```

It writes three things, and prints each path:

- a `torsion` provider in `~/.config/opencode/opencode.json` (or `opencode.jsonc`, keeping its comments), with the model's context and output limits;
- the subagent, `~/.config/opencode/agents/torsion-coder.md`;
- a marked delegation block in `~/.config/opencode/AGENTS.md`, or in the `CLAUDE.md` OpenCode already reads when there is no `AGENTS.md`.

With `--project` the same go to `opencode.json`, `.opencode/agents/` and `AGENTS.md` in the current directory. `--port` and `--ctx` default to the config's `serve.port` and `serve.ctx`, so set those once and `torsion serve` and `torsion connect` agree. After changing `--ctx`, run `torsion connect` again so OpenCode's limit follows. Connect refuses to overwrite a file or setting it did not write, and names it; `--force` overwrites it, and `--undo` still puts your version back. Undo restores each file as it was, unless you changed it since: then it removes only Torsion's entries and keeps your changes. A file whose Torsion part you changed is left as it is, and undo names it and the backup of its original. Connect writes through symlinks (a config linked into a dotfiles directory stays linked) and keeps each file's permissions. Like OpenCode, it uses `$XDG_CONFIG_HOME/opencode` in place of `~/.config/opencode` when that variable is set. The backups live in the data directory, under `connect/`, readable only by you.

To set OpenCode up by hand instead, add this to `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "torsion": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Torsion",
      "options": { "baseURL": "http://127.0.0.1:8090/v1" },
      "models": {
        "<name from torsion models>": {
          "name": "<a label for the model>",
          "limit": { "context": 32768, "output": 8192 }
        }
      }
    }
  }
}
```

Replace `<name from torsion models>` with the name `torsion models` prints for your GGUF (a catalog id such as `qwen4-35b-a3b:q6_k` also works, and is needed when two quants share a name); it is the key under `models`. Keep `context` equal to `--ctx`.

If OpenCode hangs at start on a machine with no internet access, it is fetching its model list: start it with `OPENCODE_DISABLE_MODELS_FETCH=1`.

`torsion bench` runs six coding prompts (warm-up, then the best of `--reps` runs of 256 tokens each), prints decode and prompt tokens per second per task and their geometric mean, and with `--output` saves those numbers and the generated tokens as JSON.

On Linux and macOS everything lives in `~/.torsion` (`config.toml`, `hw.json`, `models/`). On Windows the config file is `%APPDATA%\torsion\config.toml`, while the large data goes to `%LOCALAPPDATA%\torsion` (`models\` and `hw.json`), so roaming profiles never sync model files. `TORSION_HOME` overrides all of it: with it set, everything lives under that one directory.
