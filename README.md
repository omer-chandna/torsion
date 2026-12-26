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
torsion tune <name from torsion models>   # optional: find the fastest settings for this PC
torsion serve                  # OpenAI-compatible API on http://127.0.0.1:8090/v1
torsion serve --port 8080 --ctx 16384 --kv kv8
torsion bench <name from torsion models> --reps 2 --output bench.json
```

A mixture-of-experts model such as Qwen4 35B-A3B keeps its experts in three tiers: a VRAM cache, RAM and the model files. By default the RAM tier takes the free RAM less a 2 GB margin (`memory.ram_safety_gb`) and what the engine needs for itself, or what `--ram-budget GB` says. It is pinned memory as long as all the pinned memory the engine uses stays under 45% of physical RAM on Windows (the driver refuses more) and 70% elsewhere, and ordinary memory beyond that. The engine looks at the free RAM again while it loads: experts that would eat into the margin, or for which memory is refused, are read from the files. Keep the model files on an SSD: from a hard disk those reads take so long that generating fails or crawls. `serve` and `bench` print the planned sizes and the allocated ones.

`torsion tune <model>` runs such a model with its default settings and with others (CPU threads, reading ahead, copies to VRAM, computing on the CPU or the GPU), and stores what is faster by at least 1 % and by more than the measured noise, together with how often each expert was used, so that the most used ones start in RAM. It takes up to 3 minutes, `--quick` about 30 seconds. The settings change only the speed: one that changes a bit of the output is rejected. `serve` and `bench` use the result from then on; without one they use the defaults and say so, and never tune by themselves. A result belongs to the model file, GPU, driver, CPU, RAM size and Torsion version it was measured with. `torsion tune --force` measures again. If every expert fits in VRAM the settings make no difference: the command says so, and measures and stores the defaults. For a model whose engine has nothing to tune, such as Qwen3.5 9B, it only says that.

`torsion serve` takes no model argument. Each request's `model` field names one: a name printed by `torsion models`, a catalog id of a downloaded model (`qwen4-35b-a3b:q6_k`), or the absolute path of a file ending in `.gguf` (on Windows a drive-letter path such as `C:\models\m.gguf`; network shares and `\\?\` or `\\.\` paths are refused). A model `torsion models` found, such as an Ollama blob with no extension, also answers to its own path. A name that matches more than one model is refused with a 400 that lists the ids to use instead. The model loads on its first request and unloads after an hour without any; requests run one at a time. Decoding is greedy (and speculative on engines with MTP support such as `qwen35`; `qwen4exp`, and a model without an MTP head, decode greedily without it), so `temperature`, `top_p` and `top_k` are ignored. So are `response_format` and a `tool_choice` that forces a call (`"required"` or a named function): the model may answer in plain text. `n` must be 1. Press Ctrl-C to stop it: the request in progress ends at its next step and the server shuts down; a second Ctrl-C, or a shutdown that takes over 10 seconds, quits at once.

`GET /v1/models` lists the complete models that an engine in this build runs. A request for a model that cannot run here gets a 400 whose `code` says why (`unsupported_architecture`, `engine_unavailable`, `incomplete_model`, `invalid_gguf` or `unsupported_model`), so clients do not retry it; running out of GPU memory and other engine failures are 500s.

The server reuses the previous request's prompt: when a conversation grows by a turn, only the new part is prefilled. It holds one conversation at a time, so an unrelated request in between (OpenCode's request for a session title, for example) costs the next step of the conversation a full prefill. Text in messages that spells a special token, such as `<|im_start|>`, is read as that token, as llama.cpp reads it.

The API has no authentication. It reads a POST body only when it is sent as `Content-Type: application/json` (else 415), and on a loopback address (the default is 127.0.0.1) it answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]` (else 403), so web pages open in your browser cannot use it. A `--host` that is not a loopback address lets every machine that can reach it use the API; `torsion serve` warns when it starts that way.

A request whose prompt plus `max_tokens` is longer than `--ctx` gets a 400 `context_length_exceeded`, so the agent must know the context `torsion serve` runs with.

It also answers the Anthropic Messages API (`POST /v1/messages`, streaming or not, and `/v1/messages/count_tokens`) for its local models, which is how Claude Code's coder reaches it. There `max_tokens` is cut to the context left after the prompt, and a prompt that leaves less than 1,024 tokens gets the error Claude Code compacts on: `prompt is too long: N tokens > M maximum`, where `M` is `--ctx` − 1024.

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

### Connect Claude Code

`torsion connect claude-code` does the same for Claude Code: your Claude model keeps the conversation, plans and reviews, and hands substantial coding to a `torsion-coder` subagent on the local model.

```
torsion connect claude-code                    # asks before going on (see below); --yes for scripts
torsion connect claude-code --model qwen35-9b:q4_k_m --ctx 80K
torsion connect claude-code --undo
```

It points Claude Code at `torsion serve` and writes:

- `ANTHROPIC_BASE_URL` (`http://127.0.0.1:<port>`) and `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (the coder's `--ctx`) in the `env` of `~/.claude/settings.json`, leaving everything else in it as it is;
- the subagent, `~/.claude/agents/torsion-coder.md`, which cannot start subagents of its own;
- a marked delegation block in `~/.claude/CLAUDE.md`.

With `--project` they go to `.claude/settings.local.json`, `.claude/agents/` and `CLAUDE.md` in the current directory. Like Claude Code, it uses `$CLAUDE_CONFIG_DIR` in place of `~/.claude` when that is set.

Every request goes to `torsion serve`. The coder's run on the local model; everything else, the main conversation included, is forwarded to Anthropic unchanged: your login, headers and request bodies pass through as they are, and nothing is logged. `torsion serve` forwards only while Claude Code is connected and only on a loopback address, and it decides at start, so **restart `torsion serve` after connect** (and after undo), and keep it running while you use Claude Code. If Claude Code already sends its requests through a company gateway (`ANTHROPIC_BASE_URL` set), connect refuses and says so: make that gateway Torsion's upstream with `torsion config set connect.anthropic_upstream https://<gateway>`, then connect with `--force`.

Behind a gateway, Claude Code turns off a few account features that Torsion cannot turn back on. Today that is settings sync: your Claude Code settings do not sync to your other devices while connected. Connect lists them and asks whether to go on: `y`es, `n`o (the default; nothing changes), or `a`lways (go on, and stop asking: it sets `connect.accept_feature_loss`). Without a terminal, pass `--yes`. `--undo` puts the three files back as they were, as for OpenCode.

### Connect Codex

`torsion connect codex` does the same for OpenAI Codex CLI: your frontier model (on a ChatGPT Plus/Pro/Team subscription login or OpenAI API key) keeps the conversation, plans and reviews, and delegates substantial coding to a native `torsion-coder` subagent running locally over the OpenAI Responses API (`/codex/responses` and local-only `/v1/responses`).

```
torsion connect codex                          # ChatGPT subscription login (default)
torsion connect codex --api-key                # OpenAI API key login (https://api.openai.com/v1)
torsion connect codex --model qwen35-9b:q4_k_m --ctx 80K
torsion connect codex --project                # project-local agent + AGENTS.md (provider stays user-level)
torsion connect codex --undo
```

It writes three things (keeping existing comments, `[profiles.*]`, `[mcp_servers.*]` and `[features]` untouched):

- `model_provider = "torsion"` and `[model_providers.torsion]` (`base_url = "http://127.0.0.1:<port>/codex"`, `wire_api = "responses"`, `requires_openai_auth = true`, `supports_websockets = false`) in `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`);
- the subagent, `~/.codex/agents/torsion-coder.toml` (or `./.codex/agents/torsion-coder.toml` with `--project`);
- a marked delegation block in `~/.codex/AGENTS.md` (or `./AGENTS.md` with `--project`).

Local models run on `torsion serve`; everything else forwards byte-for-byte to `https://chatgpt.com/backend-api/codex` (or `https://api.openai.com/v1` with `--api-key`, or `connect.codex_upstream` if set) on loopback only, with `Authorization` and `ChatGPT-Account-ID` untouched. **Restart `torsion serve` after connect** (and after undo), and keep it running while you use Codex. Because Codex mounts under `/codex`, `claude-code`, `opencode`, and `codex` can all stay connected to one `torsion serve` at the same time. If `config.toml` already points `model_provider` at a custom gateway, connect refuses and names `torsion config set connect.codex_upstream <url>`.

### Usage

`torsion serve` appends one JSON line per completed request to `usage.jsonl` in the data directory (beside `connect/`). Each line stores only timestamp, agent, model, local/upstream and token counts — never prompts, completions, headers or credentials.

```bash
torsion usage --since 7d          # summary per agent (units: s, m, h, d, w)
torsion usage --since 1h --models # split by model to compare with Claude Code's /cost or Codex usage
torsion usage --json              # raw counts (input, cache_read, cache_write, output)
```

`LOCAL IN` / `FRONTIER IN` show non-cached input tokens (for Anthropic frontier models, `input_tokens + cache_creation_input_tokens`; for OpenAI Responses / Codex, `input_tokens - cached_tokens`); `LOCAL CACHED` / `FRONTIER CACHED` show cache reads (`cache_read_input_tokens` / `cached_tokens`). OpenCode talks to its frontier provider directly, so its frontier columns stay `-`. If you connected OpenCode before `torsion usage` landed, run `torsion connect opencode` once more so OpenCode sends `X-Torsion-Agent: opencode` (otherwise its requests count under `other`, unless its `User-Agent` names OpenCode).

`torsion bench` runs six coding prompts (warm-up, then the best of `--reps` runs of 256 tokens each), prints decode and prompt tokens per second per task and their geometric mean, and with `--output` saves those numbers and the generated tokens as JSON. It prints the settings it ran with: those `torsion tune` stored, the defaults with `--untuned`, and `--set NAME=VALUE` over either.

On Linux and macOS everything lives in `~/.torsion` (`config.toml`, `hw.json`, `models/`, `connect/`, `tune/`, `usage.jsonl`). On Windows the config file is `%APPDATA%\torsion\config.toml`, while the large data goes to `%LOCALAPPDATA%\torsion` (`models\`, `hw.json`, `connect\`, `tune\`, `usage.jsonl`), so roaming profiles never sync model files. `TORSION_HOME` overrides all of it: with it set, everything lives under that one directory.
