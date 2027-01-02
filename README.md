# hyperburn
an open source inference engine for your pc 

## Prebuilt releases

Release archives for Windows x64 (`.zip`) and Linux x64 (`.tar.gz`) are published on GitHub Releases
for tagged versions (`v*`), along with `SHA256SUMS.txt`. Each archive contains the `hyperburn` binary,
its CUDA plugin (`hyperburn_cuda.dll` / `libhyperburn_cuda.so`, built for Ampere through Blackwell,
`sm_80`–`sm_120`), and the bundled cuBLAS runtime libraries (`cublas64_12.dll` + `cublasLt64_12.dll`
on Windows; `libcublas.so.12` + `libcublasLt.so.12` on Linux). Extract the archive, keep the plugin
and runtime libraries next to the binary, and verify with `hyperburn --version` and `hyperburn recommend`.

## Build from source

Prerequisites: Rust (install with [rustup](https://rustup.rs)), CMake 3.24 or newer, and a C++17 compiler.

```
cargo build --release
cargo test --workspace
```

`cargo build --release` leaves the binary at `target/release/hyperburn` (`target\release\hyperburn.exe` on Windows). To install it onto your PATH instead, run `cargo install --path crates/hyperburn-cli`.

## Requirements

NVIDIA GPUs need only the NVIDIA driver; no CUDA toolkit is required. The v1 engines need an NVIDIA GPU.

## Quickstart

```
hyperburn hw --measure          # detect this machine and benchmark disk, RAM and GPU links
hyperburn recommend             # catalog models that fit, with fit class, speed estimate and context
hyperburn recommend --quant any --fit any
hyperburn models                # GGUFs already on disk (Ollama, LM Studio, Hugging Face cache, llama.cpp)
hyperburn pull qwen4-35b-a3b:q6_k   # resumable, SHA-256 verified download (~51 GB; q4_k_m is ~35 GB)
hyperburn config set recommend.quant q5_k_m
hyperburn config get recommend.quant
hyperburn config set serve.ctx 80K   # hyperburn serve, service and connect defaults: serve.port, serve.ctx, serve.kv, serve.idle_timeout, serve.keep_ram, serve.keep_ssd
hyperburn config set serve.kv kv8
hyperburn config set serve.idle_timeout 15m
hyperburn config path
```

### Serve a model and measure it

The GPU engines live in a plugin that is built only with the `cuda` feature (CUDA toolkit 12.8 or newer; set `HYPERBURN_CUDA_PATH` to it if `CUDA_PATH` points at an older one). Without it, `hyperburn serve` and `hyperburn bench` answer a GPU model with an error that names the plugin path.

```
cargo build --release --features cuda
hyperburn tune <name from hyperburn models>   # optional: find the fastest settings for this PC
hyperburn serve                  # OpenAI-compatible API on http://127.0.0.1:8090/v1
hyperburn serve --port 8080 --ctx 16384 --kv kv8 --idle-timeout 15m
hyperburn bench <name from hyperburn models> --reps 2 --output bench.json
```

A mixture-of-experts model such as Qwen4 35B-A3B keeps its experts in three tiers: a VRAM cache, RAM and the model files. By default the RAM tier takes the free RAM less a 2 GB margin (`memory.ram_safety_gb`) and what the engine needs for itself, or what `--ram-budget GB` says. It is pinned memory as long as all the pinned memory the engine uses stays under 45% of physical RAM on Windows (the driver refuses more) and 70% elsewhere, and ordinary memory beyond that. The engine looks at the free RAM again while it loads: experts that would eat into the margin, or for which memory is refused, are read from the files. Keep the model files on an SSD: from a hard disk those reads take so long that generating fails or crawls. `serve` and `bench` print the planned sizes and the allocated ones.

`hyperburn tune <model>` runs such a model with its default settings and with others (CPU threads, reading ahead, copies to VRAM, computing on the CPU or the GPU), and stores what is faster by at least 1 % and by more than the measured noise, together with how often each expert was used, so that the most used ones start in RAM. It takes up to 3 minutes, `--quick` about 30 seconds. The settings change only the speed: one that changes a bit of the output is rejected. `serve` and `bench` use the result from then on; without one they use the defaults and say so, and never tune by themselves. A result belongs to the model file, GPU, driver, CPU, RAM size and Hyperburn version it was measured with. `hyperburn tune --force` measures again. If every expert fits in VRAM the settings make no difference: the command says so, and measures and stores the defaults. For a model whose engine has nothing to tune, such as Qwen3.5 9B, it only says that.

`hyperburn serve` takes no model argument. Each request's `model` field names one: a name printed by `hyperburn models`, a catalog id of a downloaded model (`qwen4-35b-a3b:q6_k`), or the absolute path of a file ending in `.gguf` (on Windows a drive-letter path such as `C:\models\m.gguf`; network shares and `\\?\` or `\\.\` paths are refused). A model `hyperburn models` found, such as an Ollama blob with no extension, also answers to its own path. A name that matches more than one model is refused with a 400 that lists the ids to use instead. The model loads on its first request and unloads after an hour without any; requests run one at a time. Speculative decoding (MTP + prompt lookup) is active on both `qwen35` and `qwen4exp` and stays token-identical to greedy decoding when `temperature` is 0; requests can also set `temperature`, `top_p`, `top_k` and `seed` (defaulting to the GGUF's `general.sampling.*` metadata when omitted, using exact speculative sampling so the distribution is unchanged). `response_format` and a `tool_choice` that forces a call (`"required"` or a named function) are ignored: the model may answer in plain text. `n` must be 1. Use `--kv auto|fp16|kv8|k8v4` to choose KV cache precision (`auto` is the default: `kv8` on `qwen4exp`, which fits 256K in 8 GB VRAM, and `fp16` on `qwen35`; automatic RAM tiering activates whenever a larger context exceeds VRAM). Press Ctrl-C to stop it: the request in progress ends at its next step and the server shuts down; a second Ctrl-C, or a shutdown that takes over 10 seconds, quits at once.

`GET /v1/models` lists the complete models that an engine in this build runs. A request for a model that cannot run here gets a 400 whose `code` says why (`unsupported_architecture`, `engine_unavailable`, `incomplete_model`, `invalid_gguf` or `unsupported_model`), so clients do not retry it; running out of GPU memory and other engine failures are 500s.

The server reuses cached prompt prefixes via recurrent-state snapshots (up to 4 slots on `qwen4exp`): when a conversation grows by a turn or returns to an earlier cached prefix, only the new tokens are prefilled. `qwen4exp` also keeps the state at the end of a reply: a client that sends a reply back unchanged, reasoning included, does not have it read again. Text in messages that spells a special token, such as `<|im_start|>`, is read as that token, as llama.cpp reads it.

The server also keeps conversations that leave the engine in ordinary RAM (`serve.keep_ram` in `config.toml`, or `hyperburn serve --keep-ram`), so two agents taking turns do not have their whole prompts read again on every switch. The default (`auto`) uses what is left once every expert fits in RAM, up to 2 GiB, and 0 whenever experts stay in the model files on the SSD. Passing a size such as `1GiB` or `512MiB` takes that RAM out of the experts' RAM tier: on a machine where experts already spill to the SSD, setting `1GiB` cuts conversation switches from ~5.7 s to ~0.44 s at the cost of slower coding decode (~2–9 %) and slower 150-token follow-ups (~6–12 %), which is why `auto` stays at 0 there. Set `off` to disable it.

Optionally, you can persist conversations on the SSD across switches and restarts with `serve.keep_ssd` in `config.toml` or `hyperburn serve --keep-ssd <SIZE|off>` (for example `20GB`). It is `off` by default, in which case no folder and no file is ever created. When turned on, Hyperburn writes only between requests (on a conversation switch) or on a clean unload — never while a reply is generated — and writes only new or grown parts, keeping at least 10 GB or 10 % of the drive (whichever is less) free and dropping the least recently used conversations at the size limit. Saved conversations are stored **unencrypted** in a private user-only folder (`conversations/` under the local data directory). Run `hyperburn conversations` to inspect their count, size and age, and `hyperburn conversations --clear` to delete all of them.

The API has no authentication. It reads a POST body only when it is sent as `Content-Type: application/json` (else 415), and on a loopback address (the default is 127.0.0.1) it answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]` (else 403), so web pages open in your browser cannot use it. A `--host` that is not a loopback address lets every machine that can reach it use the API; `hyperburn serve` warns when it starts that way.

A request whose prompt plus `max_tokens` is longer than `--ctx` gets a 400 `context_length_exceeded`, so the agent must know the context `hyperburn serve` runs with.

It also answers the Anthropic Messages API (`POST /v1/messages`, streaming or not, and `/v1/messages/count_tokens`) for its local models, which is how Claude Code's coder reaches it. There `max_tokens` is cut to the context left after the prompt, and a prompt that leaves less than 1,024 tokens gets the error Claude Code compacts on: `prompt is too long: N tokens > M maximum`, where `M` is `--ctx` − 1024.

### Run as a background login service

`hyperburn service` registers `hyperburn serve` to start automatically at login without administrator privileges so connected coding agents and remote orchestrators (such as T3 Code or Orca) always find it listening. It always binds strictly to `127.0.0.1` (loopback only) and unloads the GPU model automatically after `--idle-timeout` (default `1h`, or `serve.idle_timeout` in `config.toml`), freeing VRAM when idle and reloading on the next request.

```
hyperburn service install                         # install and start using config defaults (127.0.0.1:8090)
hyperburn service install --ctx 64K --idle-timeout 15m
hyperburn service status                          # installed backend, running state, binary, args, log path
hyperburn service logs --tail 100                 # inspect recent server logs (`--path` prints the file path)
hyperburn service restart                         # reload after `hyperburn connect` or config changes
hyperburn service stop
hyperburn service uninstall                       # stop and remove the login service
```

- **Windows:** user-level Task Scheduler logon task (`HyperburnServe`) launching headlessly via `conhost.exe --headless` with rotating logs at `%LOCALAPPDATA%\hyperburn\logs\serve.log`.
- **Linux:** `systemd --user` unit (`~/.config/systemd/user/hyperburn.service`) logging to `~/.hyperburn/logs/serve.log`.
- **macOS:** `launchd` user agent (`~/Library/LaunchAgents/dev.hyperburn.serve.plist`) logging to `~/.hyperburn/logs/serve.log`.

### Connect a coding agent

`hyperburn connect opencode` makes a local model OpenCode's coder: OpenCode's own model keeps the conversation and the planning, and hands substantial coding to a `hyperburn-coder` subagent that runs on `hyperburn serve`.

```
hyperburn connect opencode                       # every project; the coder runs the only model hyperburn serve can run here
hyperburn connect opencode --model qwen35-9b:q4_k_m --ctx 80K
hyperburn connect opencode --project             # only the current directory's project
hyperburn connect --status                       # what is connected, and whether hyperburn serve is up
hyperburn connect opencode --undo                # put everything back (add --project for a project)
```

It writes three things, and prints each path:

- a `hyperburn` provider in `~/.config/opencode/opencode.json` (or `opencode.jsonc`, keeping its comments), with the model's context and output limits;
- the subagent, `~/.config/opencode/agents/hyperburn-coder.md`;
- a marked delegation block in `~/.config/opencode/AGENTS.md`, or in the `CLAUDE.md` OpenCode already reads when there is no `AGENTS.md`.

With `--project` the same go to `opencode.json`, `.opencode/agents/` and `AGENTS.md` in the current directory. `--port` and `--ctx` default to the config's `serve.port` and `serve.ctx`, so set those once and `hyperburn serve` and `hyperburn connect` agree. After changing `--ctx`, run `hyperburn connect` again so OpenCode's limit follows. Connect refuses to overwrite a file or setting it did not write, and names it; `--force` overwrites it, and `--undo` still puts your version back. Undo restores each file as it was, unless you changed it since: then it removes only Hyperburn's entries and keeps your changes. A file whose Hyperburn part you changed is left as it is, and undo names it and the backup of its original. Connect writes through symlinks (a config linked into a dotfiles directory stays linked) and keeps each file's permissions. Like OpenCode, it uses `$XDG_CONFIG_HOME/opencode` in place of `~/.config/opencode` when that variable is set. The backups live in the data directory, under `connect/`, readable only by you.

To set OpenCode up by hand instead, add this to `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "hyperburn": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Hyperburn",
      "options": {
        "baseURL": "http://127.0.0.1:8090/v1",
        "headers": { "X-Hyperburn-Agent": "opencode" }
      },
      "models": {
        "<name from hyperburn models>": {
          "name": "<a label for the model>",
          "limit": { "context": 32768, "output": 8192 }
        }
      }
    }
  }
}
```

Replace `<name from hyperburn models>` with the name `hyperburn models` prints for your GGUF (a catalog id such as `qwen4-35b-a3b:q6_k` also works, and is needed when two quants share a name); it is the key under `models`. Keep `context` equal to `--ctx`.

If OpenCode hangs at start on a machine with no internet access, it is fetching its model list: start it with `OPENCODE_DISABLE_MODELS_FETCH=1`.

### Connect Claude Code

`hyperburn connect claude-code` does the same for Claude Code: your Claude model keeps the conversation, plans and reviews, and hands substantial coding to a `hyperburn-coder` subagent on the local model.

```
hyperburn connect claude-code                    # asks before going on (see below); --yes for scripts
hyperburn connect claude-code --model qwen35-9b:q4_k_m --ctx 80K
hyperburn connect claude-code --undo
```

It points Claude Code at `hyperburn serve` and writes:

- `ANTHROPIC_BASE_URL` (`http://127.0.0.1:<port>`) and `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (the coder's `--ctx`) in the `env` of `~/.claude/settings.json`, leaving everything else in it as it is;
- the subagent, `~/.claude/agents/hyperburn-coder.md`, which cannot start subagents of its own;
- a marked delegation block in `~/.claude/CLAUDE.md`.

With `--project` they go to `.claude/settings.local.json`, `.claude/agents/` and `CLAUDE.md` in the current directory. Like Claude Code, it uses `$CLAUDE_CONFIG_DIR` in place of `~/.claude` when that is set.

Every request goes to `hyperburn serve`. The coder's run on the local model; everything else, the main conversation included, is forwarded to Anthropic unchanged: your login, headers and request bodies pass through as they are, and nothing is logged. `hyperburn serve` forwards only while Claude Code is connected and only on a loopback address, and it decides at start, so **restart `hyperburn serve` after connect** (and after undo), and keep it running while you use Claude Code. If Claude Code already sends its requests through a company gateway (`ANTHROPIC_BASE_URL` set), connect refuses and says so: make that gateway Hyperburn's upstream with `hyperburn config set connect.anthropic_upstream https://<gateway>`, then connect with `--force`.

Behind a gateway, Claude Code turns off a few account features that Hyperburn cannot turn back on. Today those are **settings sync** (your Claude Code settings do not sync to your other devices while connected) and **remote control** (`claude remote-control` / `/rc` and the Claude mobile/web app refuse to start while `ANTHROPIC_BASE_URL` is not `api.anthropic.com`). Connect lists them and asks whether to go on: `y`es, `n`o (the default; nothing changes), or `a`lways (go on, and stop asking: it sets `connect.accept_feature_loss`). Without a terminal, pass `--yes`. `--undo` puts the three files back as they were, as for OpenCode.

### Connect Codex

`hyperburn connect codex` does the same for OpenAI Codex CLI: your frontier model (on a ChatGPT Plus/Pro/Team subscription login or OpenAI API key) keeps the conversation, plans and reviews, and delegates substantial coding to a native `hyperburn-coder` subagent running locally over the OpenAI Responses API (`/codex/responses` and local-only `/v1/responses`).

```
hyperburn connect codex                          # ChatGPT subscription login (default)
hyperburn connect codex --api-key                # OpenAI API key login (https://api.openai.com/v1)
hyperburn connect codex --model qwen35-9b:q4_k_m --ctx 80K
hyperburn connect codex --project                # project-local agent + AGENTS.md (provider stays user-level)
hyperburn connect codex --undo
```

It writes three things (keeping existing comments, `[profiles.*]`, `[mcp_servers.*]` and `[features]` untouched):

- `model_provider = "hyperburn"` and `[model_providers.hyperburn]` (`base_url = "http://127.0.0.1:<port>/codex"`, `wire_api = "responses"`, `requires_openai_auth = true`, `supports_websockets = false`) in `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`);
- the subagent, `~/.codex/agents/hyperburn-coder.toml` (or `./.codex/agents/hyperburn-coder.toml` with `--project`);
- a marked delegation block in `~/.codex/AGENTS.md` (or `./AGENTS.md` with `--project`).

Local models run on `hyperburn serve`; everything else forwards byte-for-byte to `https://chatgpt.com/backend-api/codex` (or `https://api.openai.com/v1` with `--api-key`, or `connect.codex_upstream` if set) on loopback only, with `Authorization` and `ChatGPT-Account-ID` untouched. **Restart `hyperburn serve` after connect** (and after undo), and keep it running while you use Codex. Because Codex mounts under `/codex`, `claude-code`, `opencode`, and `codex` can all stay connected to one `hyperburn serve` at the same time. If `config.toml` already points `model_provider` at a custom gateway, connect refuses and names `hyperburn config set connect.codex_upstream <url>`.

### Connect T3 Code

`hyperburn connect t3code` configures **T3 Code** (`pingdotgg/t3code`) in **Mode A (direct frontier + isolated local OpenCode worker)**: your frontier Claude Code and Codex threads keep talking directly to Anthropic / OpenAI with zero gateway feature loss (keeping Claude Code settings sync and standalone CLI Remote Control intact), while T3 Code delegates substantial coding and test tasks in-place (`delegate_task` with `isolation: "shared"`, `mode: "async"`) to a locked local `hyperburn` provider instance backed by OpenCode + `hyperburn serve`.

```
hyperburn connect t3code                         # registers providerInstances.hyperburn in ~/.t3/userdata/settings.json
hyperburn connect t3code --model qwen4-35b-a3b:Q4_K_M --ctx 64K
hyperburn connect t3code --undo
```

It writes three things (leaving your standalone `~/.config/opencode/opencode.json` untouched):

- an isolated OpenCode config under Hyperburn's data directory (`profiles/t3code/config/opencode/opencode.json`) locked to `enabled_providers: ["hyperburn"]` with `timeout: false` and `X-Hyperburn-Agent: t3code`;
- `providerInstances.hyperburn` (`driver: "opencode"`) in `~/.t3/userdata/settings.json` (or `$T3CODE_HOME/userdata/settings.json`, preserving JSONC comments), pointing T3 Code's managed OpenCode instance at that isolated config;
- a marked `delegate_task` block in `~/.claude/CLAUDE.md` (and `~/.codex/AGENTS.md` when `~/.codex` exists) enforcing one local GPU delegation at a time.

Pair with `hyperburn service install` so `hyperburn serve` stays listening on `127.0.0.1:8090` while you steer threads remotely via `T3 Connect` from web or mobile. For stricter isolation on remote `T3 Connect` sessions, set `"enablePreviewTunnel": false` in `~/.t3/userdata/settings.json`.

### Connect Orca

`hyperburn connect orca` prepares isolated Hyperburn profiles for **Orca** (`stablyai/orca`) without touching Orca's live SQLite profile database (`profile-state.db`) or your global `~/.claude/settings.json`:

```
hyperburn connect orca                           # isolated Hyperburn OpenCode profile + customAcpAgents snippet
hyperburn connect orca --claude-profile          # also creates an isolated Claude Code profile (keeps global /rc intact)
hyperburn connect orca --undo
```

- **Structured Chat / CLI delegation (default):** writes `profiles/orca/opencode/opencode.json` (locked to `enabled_providers: ["hyperburn"]`, `timeout: false`, `X-Hyperburn-Agent: orca`) and prints the ready-to-paste `customAcpAgents` entry (`opencode acp` with isolated `OPENCODE_CONFIG_DIR` + XDG dirs) plus the `orca orchestration worker-start --worktree new-child --agent hyperburn` command (or `--agent opencode --model hyperburn/<model>` when `hyperburn connect opencode` is also connected).
- **Isolated hybrid Claude Code (`--claude-profile`):** writes a standalone Claude Code config under `profiles/orca/claude/` and prints the `customCliAgents` entry (`hookPreset: "claude-hooks"`, `CLAUDE_CONFIG_DIR`), enabling Anthropic pass-through on `hyperburn serve` without modifying `~/.claude/settings.json`.
- **Remote GPU rig & gotchas:** pair `hyperburn service install` on your GPU workstation with `orca serve` (or SSH-managed `orcad`) and Orca's mobile companion app — agents inherit `127.0.0.1:8090` directly on the GPU host (note Windows WSL2 NAT hosts isolate localhost from Windows). Do not put `ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL` in Orca's per-project `envVars` (Orca strips them); if Orca's `httpProxyUrl` setting is enabled, include `127.0.0.1,localhost` in `httpProxyBypassRules`.

### Usage

`hyperburn serve` appends one JSON line per completed request to `usage.jsonl` in the data directory (beside `connect/`). Each line stores only timestamp, agent, model, local/upstream and token counts — never prompts, completions, headers or credentials.

```bash
hyperburn usage --since 7d          # summary per agent (units: s, m, h, d, w)
hyperburn usage --since 1h --models # split by model to compare with Claude Code's /cost or Codex usage
hyperburn usage --json              # raw counts (input, cache_read, cache_write, output)
```

`LOCAL IN` / `FRONTIER IN` show non-cached input tokens (for Anthropic frontier models, `input_tokens + cache_creation_input_tokens`; for OpenAI Responses / Codex, `input_tokens - cached_tokens`); `LOCAL CACHED` / `FRONTIER CACHED` show cache reads (`cache_read_input_tokens` / `cached_tokens`). OpenCode, T3 Code (Mode A), and Orca (unproxied) talk to their frontier providers directly, so their frontier columns stay `-`. Requests carrying `X-Hyperburn-Agent: t3code`, `orca`, `opencode`, or `codex` (as well as legacy `X-Torsion-Agent`) are attributed to their respective agent rows.

`hyperburn bench` supports five suites via `--suite`: `coding` (default: six coding prompts, warm-up then best of `--reps` runs of 256 tokens each, printing per-task decode/prompt tok/s and geometric mean), `edit` (the two prompts that rewrite code, without thinking, 512 tokens each), `agent` (6,144-token first prompt followed by 150-token and 750-token prefix-cached follow-ups), `session` (four turns of one conversation, each with the last reply in its prompt, then two conversations in turn), and `long` (32K or 256K long-context prefill and decode, controlled by `--ctx`). `--keep-ram` sets the conversation RAM budget for `session` (and shows its expert-tier cost on the other suites). `--text FILE` takes the prompts of `agent`, `session` and `long` from a text file of your own instead of the built-in text, which repeats itself; the JSON then names the file and holds a hash of each reply instead of its tokens. `--sampling` runs `coding` and `edit` with the model file's sampling defaults and seeds 1 to `--reps`. Each run prints the load time and the RAM and VRAM that were free before it. With `--output`, it saves the measurements and generated tokens as JSON. It prints the settings it ran with: those `hyperburn tune` stored, the defaults with `--untuned`, and `--set NAME=VALUE` over either.

On Linux and macOS everything lives in `~/.hyperburn` (`config.toml`, `hw.json`, `models/`, `connect/`, `tune/`, `usage.jsonl`, and `conversations/` only when `serve.keep_ssd` is turned on). On Windows the config file is `%APPDATA%\hyperburn\config.toml`, while the large data goes to `%LOCALAPPDATA%\hyperburn` (`models\`, `hw.json`, `connect\`, `tune\`, `usage.jsonl`, and `conversations\` only when `serve.keep_ssd` is turned on), so roaming profiles never sync model files or conversations. `HYPERBURN_HOME` (or legacy `TORSION_HOME`) overrides all of it: with it set, everything lives under that one directory. If a Hyperburn directory does not exist yet and a legacy `~/.torsion` (or `%APPDATA%\torsion` / `%LOCALAPPDATA%\torsion`) directory already exists, Hyperburn automatically falls back to reading it, and `hyperburn models` also discovers models previously downloaded to the legacy `torsion/models` folder.
