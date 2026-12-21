# Agent connect C4 (OpenAI Codex CLI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `torsion connect codex`. OpenAI Codex CLI keeps its main conversation on the user's existing frontier
login (ChatGPT Plus/Pro/Team subscription or OpenAI API key), while Torsion serves the native `torsion-coder`
subagent (`~/.codex/agents/torsion-coder.toml`) from a local model over the OpenAI Responses API and forwards every
other Codex request upstream unchanged, with full `torsion usage` accounting.

**Why this revisits spec §2's Codex non-goal:** In `docs/specs/2026-12-16-agent-connect-design.md` §2, Codex was
deferred because Codex subagent roles (`~/.codex/agents/*.toml`) may override `model` but inherit the parent session's
`model_provider` (cannot point a subagent at a separate base URL). Codex's gateway configuration
(`model_providers.<id>` with `wire_api = "responses"`, `requires_openai_auth = true`, `supports_websockets = false`)
uses the **same pass-through gateway pattern** already built and hardened for Claude Code (C2 + C3). Mounting Codex
under `/codex` lets `claude-code`, `opencode`, and `codex` coexist against one `torsion serve` instance with zero
route collisions.

**Architecture:**
- **Protocol spike (Task 0):** Capture real Codex CLI traffic (ChatGPT subscription login + API key login, subagent
  spawn, tool calls including `apply_patch`/shell, context compaction, `/models`) through a local sniffer to verify
  every wire detail before writing server code (same discipline as C0).
- **Responses API front door (Tasks 1–2):** A new `responses.rs` in `torsion-server` translates OpenAI Responses API
  requests (`POST /codex/responses` and local-only `POST /v1/responses`) into the existing format-neutral
  `ChatRequest` and renders the engine's `Msg` stream as Responses JSON or SSE (`response.created`,
  `response.output_item.added`, `response.output_text.delta`, `response.function_call_arguments.delta`,
  `response.completed`, etc.). The engine thread, tokenizer, prefix cache, and tool-call parser are shared unchanged.
- **Codex pass-through & metering (Task 3):** `app.rs` routes `/codex/*` independently from Claude Code's
  `/v1/messages` + `/*`:
  - `POST /codex/responses`: local model → `responses.rs`; non-local model → forwarded byte-for-byte to
    `codex_upstream` (`https://chatgpt.com/backend-api/codex` by default, or `https://api.openai.com/v1` with
    `--api-key`, overridable via `connect.codex_upstream`) with `Authorization`, `ChatGPT-Account-ID`, and all
    non-hop-by-hop headers untouched.
  - `GET /codex/models`: merges local models ahead of upstream `/models` (with the same 5 s timeout fallback).
  - Any other `/codex/<path>`: forwarded transparently to `{codex_upstream}/<path>`.
  - `proxy.rs` adds a streaming Responses usage tap reading `response.completed` / `response.incomplete` SSE events
    (and JSON `usage`) into `usage.jsonl` under `Agent::Codex`.
- **CLI connect / undo / status (Task 4):** `crates/torsion-cli/src/connect/codex.rs` manages `~/.codex/config.toml`
  (via `toml_edit` to preserve user comments/formatting), `~/.codex/agents/torsion-coder.toml`, and
  `~/.codex/AGENTS.md` (marked delegation block), with full backup and byte-identical `--undo`.

**Tech Stack:** Rust 2024, axum 0.8, tokio, reqwest 0.12 (`rustls-tls`, `stream`), serde/serde_json, `toml_edit` (for
comment-preserving edits of `~/.codex/config.toml`). Tests use the CPU toy engine (`tests/common`), the raw TCP fake
upstream in `tests/proxy.rs`, `tempfile`, and `assert_cmd`.

**Spec:** Extends `docs/specs/2026-12-16-agent-connect-design.md` (amending §2 Non-goals and §3 "Phoning home" to
allow forwarding Codex's own requests to OpenAI / ChatGPT while `codex` is connected). Builds on C1 (PR #4), C2
(PR #5, PR #6), and C3 (PR #7).

---

## Global Constraints

- Feature branch (`feat/c4-connect-codex`), one concern per commit, PR into `main`, CI green on ubuntu, windows, macos,
  and cuda-compile:
  `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.
- Commits carry **no AI co-author trailers**.
- **Anti-goals (spec §2) apply identically to Codex:**
  - Never alter, buffer, or delay forwarded frontier traffic. Forward headers (except hop-by-hop and `Host`), body
    bytes, status, and error bodies unchanged.
  - Never log, print, or store credentials, `Authorization`, `ChatGPT-Account-ID`, prompts, or completions of
    pass-through traffic.
  - Forwarding is enabled **only** when `codex` is connected (or `connect.codex_upstream` is configured for a connected
    target) and **only** on a loopback bind. Non-loopback binds refuse forwarding with 403.
  - A frontier request never waits for the engine thread and never triggers a disk rescan.
  - The 2 MiB body limit applies to local requests only (checked on `Content-Length` and while reading); forwarded
    bodies pass at any size.
- **Zero regressions:** All existing Chat Completions, Anthropic Messages, OpenCode, Claude Code, and `torsion usage`
  tests continue to pass untouched; `claude-code` and `codex` can both be connected to the same `torsion serve`
  simultaneously without colliding.
- **Connect safety (C1/C2 rules):** Conflicts refused unless `--force`; backup taken before any write; `--undo`
  restores every touched file byte-identically; preserves symlinks, file modes, spaces, and non-ASCII paths.

## Review Focus

1. **Coexistence with Claude Code.** A single `torsion serve` with both `anthropic_upstream` and `codex_upstream`
   active routes `/v1/messages` → Anthropic, `/codex/responses` → Codex upstream, `/v1/chat/completions` → local-only,
   and never cross-leaks headers or upstreams.
2. **Subscription login headers & path mapping.** `Authorization`, `ChatGPT-Account-ID`, and query strings on
   `/codex/responses` and `/codex/models` reach `{codex_upstream}/responses` and `{codex_upstream}/models` unchanged.
3. **Responses API tool-call streaming.** Local generation with tool calls emits strictly monotonic `sequence_number`s,
   valid `call_id` / `fc_*` item ids, `response.function_call_arguments.{delta,done}`, `response.output_item.done`,
   and final `response.completed` with exact `usage`.
4. **OpenAI `input_tokens` vs `cached_tokens` accounting.** In OpenAI's Responses API, `usage.input_tokens` *includes*
   `input_tokens_details.cached_tokens`. Both local and forwarded Codex usage records store non-overlapping
   `input = input_tokens - cached_tokens` and `cache_read = cached_tokens`, matching `usage.rs` and `torsion usage`.
5. **Codex `config.toml` safety.** Existing `[profiles.*]`, `[mcp_servers.*]`, `[features]`, comments, and top-level
   `model` in `~/.codex/config.toml` are untouched; a pre-existing custom `model_provider` is refused as a conflict
   naming `connect.codex_upstream`; `--undo` restores the file byte-identically.

---

### Task 0 (C4.0): Codex Protocol Spike (Author's Machine)

Before writing production code, capture real Codex CLI traffic with a throwaway localhost recording proxy (same
process as C0 in `docs/plans/2026-12-16-c0-c1-connect-opencode.md`) and record findings in
`docs/specs/2026-12-16-agent-connect-design.md` §10 ("Codex findings").

**Questions the spike must answer:**
1. **ChatGPT subscription login via HTTP SSE (`supports_websockets = false`):**
   - Confirm `[model_providers.torsion]` with `base_url = "http://127.0.0.1:<port>/codex"`, `wire_api = "responses"`,
     `requires_openai_auth = true`, `supports_websockets = false` routes both parent and subagent turns over HTTP
     `POST /codex/responses` to `https://chatgpt.com/backend-api/codex/responses` without WebSocket errors or
     Cloudflare/TLS rejections from `reqwest` (`rustls`).
   - Confirm exact auth & routing headers sent (`Authorization`, `ChatGPT-Account-ID`, `OpenAI-Beta`, etc.) and any
     auxiliary paths Codex hits (`GET /codex/models`, `/codex/responses/compact`, etc.).
2. **API key login (`--api-key`):**
   - Confirm `https://api.openai.com/v1` works identically when Codex is authenticated via `OPENAI_API_KEY` /
     `codex login --with-api-key`.
3. **Subagent model routing & catalog metadata:**
   - Verify `~/.codex/agents/torsion-coder.toml` (`name`, `description`, `model = "<local id>"`,
     `developer_instructions`) actually sends `model: "<local id>"` in the `POST /codex/responses` JSON body.
   - Check what Codex prints if `<local id>` is absent from `GET /codex/models` vs returned with `context_window` /
     metadata (does Codex show an "Unknown model" fallback warning, and what JSON shape suppresses it?).
4. **Tool schemas Codex sends to subagents:**
   - Capture the exact `tools[]` array Codex sends on a `torsion-coder` turn (standard `type: "function"` tools vs
     freeform `type: "custom"` tools like `apply_patch`!).
   - Record one full real `torsion-coder` request payload (redacted) as a fixture
     `crates/torsion-server/tests/fixtures/codex_coder.json`.
5. **Context compaction error shape:**
   - Record the exact HTTP status + error `code`/`message` that makes Codex compact a subagent's context cleanly.
6. **Project-level `--project` scope:**
   - Confirm Codex ignores `model_provider` in project-local `.codex/config.toml` (only user `~/.codex/config.toml`
     defines `model_providers`), while `.codex/agents/torsion-coder.toml` and `./AGENTS.md` work per-project.
7. **Feature-loss check:**
   - Record whether any Codex features (e.g. WebSocket fast path, cloud tasks, voice sideband) are disabled when
     `model_provider = "torsion"` + `supports_websockets = false`, so `torsion connect codex` can disclose them clearly
     just like Claude Code does.

- [ ] **Step 1:** Run the capture spike on the author's machine against both ChatGPT login and API-key login.
- [ ] **Step 2:** Append "Codex findings" to `docs/specs/2026-12-16-agent-connect-design.md` §10 and amend §2/§3.
- [ ] **Step 3:** Save the redacted fixture `crates/torsion-server/tests/fixtures/codex_coder.json`.
- [ ] **Step 4:** Commit `docs(spec): record Codex CLI protocol spike findings (C4.0)`.

---

### Task 1: OpenAI Responses API Front Door — Request Translation & Non-Streaming (`responses.rs`)

**Files:**
- Create: `crates/torsion-server/src/responses.rs`
- Modify:
  - `crates/torsion-server/src/usage.rs` (add `Agent::Codex` → `"codex"`)
  - `crates/torsion-server/src/app.rs` (wire `POST /v1/responses` local-only handler; `/codex/*` routing comes in Task 3)
  - `crates/torsion-server/src/lib.rs` (module + docs)
- Create: `crates/torsion-server/tests/responses.rs`

**Interfaces:**
- Produces, in `responses.rs`:
  - `pub(crate) struct ResponsesError` (renders OpenAI error JSON `{error: {message, type, param, code}}`, mapping
    context overflow to HTTP 400 with `code: "context_length_exceeded"`, unknown local model to 404, shutting down
    to 503, invalid JSON/params to 400).
  - `pub(crate) fn to_chat(body: &[u8], ctx: usize, agent: Agent) -> Result<(ChatRequest, bool /* stream */), ResponsesError>`:
    - Translates `instructions` → `system` message.
    - Translates `input` (plain string OR array of `message`, `function_call`, `function_call_output`, `reasoning`,
      plus any Codex `custom` tool item format confirmed by Task 0) into `ChatRequest.messages`.
    - Translates `tools[]` (`type: "function"` flat `{name, description, parameters}` → OpenAI `Tool`; drops hosted
      server tools; handles any Codex `custom` tool format confirmed by Task 0).
    - Clamps `max_output_tokens` to remaining context with the 1,024-token output floor (`clamp_max_tokens = true`,
      reusing `model.rs`'s existing clamp path from C2).
    - Rejects non-null `previous_response_id` on local models with a clear 400 `invalid_request_error`.
    - Accepts and ignores `reasoning`, `store`, `truncation`, `temperature`, `top_p`, `parallel_tool_calls`,
      `metadata`, `prompt_cache_key`, `include`, `service_tier`.
  - `pub(crate) fn response_json(id: &str, created: u64, model: &str, c: &Completion) -> Value`:
    - Builds `{id: "resp_...", object: "response", created_at, status, model, output: [...], incomplete_details, usage}`
      with `input_tokens = prompt_tokens`, `input_tokens_details: {cached_tokens}`, `output_tokens`, `total_tokens`.
- `Agent::Codex` added to `usage.rs` (`serde(rename_all = "kebab-case")` → `"codex"`).

- [ ] **Step 1: Write unit & integration tests** in `responses.rs` and `tests/responses.rs`:
  - `string_input_and_instructions_translate`
  - `multi_turn_function_call_and_output_round_trip`
  - `codex_coder_fixture_translates_and_runs_end_to_end` (using `tests/fixtures/codex_coder.json` from Task 0)
  - `oversized_max_output_tokens_is_clamped`
  - `prompt_exceeding_ctx_returns_context_length_exceeded`
  - `previous_response_id_is_rejected_clearly`
  - `hosted_server_tools_are_dropped_and_reasoning_items_ignored`
- [ ] **Step 2: Implement** `responses.rs`, `Agent::Codex`, and `POST /v1/responses` (non-streaming).
- [ ] **Step 3: Verify** `cargo test -p torsion-server`.
- [ ] **Step 4: Commit** `feat(server): OpenAI Responses API front door (non-streaming)`.

---

### Task 2: OpenAI Responses API Streaming SSE (`responses.rs`)

**Files:**
- Modify: `crates/torsion-server/src/responses.rs` (`SseState`, `responses_sse`)
- Modify: `crates/torsion-server/src/app.rs` (streaming branch of `POST /v1/responses`)
- Modify: `crates/torsion-server/tests/responses.rs`

**Interfaces:**
- Produces, in `responses.rs`:
  - `pub(crate) struct SseState` implementing `Render` (same trait used by `openai.rs` and `anthropic.rs` via
    `render::MsgStream`), tracking `sequence_number: u64`, `output_index: usize`, `item_id`, accumulated text, and
    emitted tool calls.
  - Event sequence:
    1. On `Msg::Started`: emits `event: response.created` and `event: response.in_progress`.
    2. On first non-empty content `Msg::Delta`: emits `response.output_item.added` (`type: "message"`),
       `response.content_part.added` (`type: "output_text"`), then `response.output_text.delta` for every content chunk.
       (Model `<think>` reasoning is dropped by default, matching Anthropic Messages in C2.)
    3. On `Msg::Done`:
       - If text item opened: emits `response.output_text.done`, `response.content_part.done`,
         `response.output_item.done`.
       - For each parsed tool call: emits `response.output_item.added` (`type: "function_call"`),
         `response.function_call_arguments.delta`, `response.function_call_arguments.done`,
         `response.output_item.done`.
       - Emits `response.completed` (or `response.incomplete` when `finish_reason == "length"`) with the complete
         `response` object including `output` and `usage`.
    4. On `Msg::Fail` after `Started`: emits `event: response.failed` (or `event: error`).
    5. Periodic SSE keepalive comments (`: keepalive\n\n` every `ping_every`, default 10 s) during prefill so Codex's
       `stream_idle_timeout_ms` never drops long prompts.

- [ ] **Step 1: Write streaming tests** in `tests/responses.rs`:
  - `streaming_text_emits_monotonic_sequence_numbers_and_completed_usage`
  - `streaming_tool_calls_emit_function_call_events_in_order`
  - `streaming_length_limit_emits_response_incomplete`
  - `streaming_sends_keepalive_during_slow_prefill`
- [ ] **Step 2: Implement** `SseState` and wire streaming into `app.rs`.
- [ ] **Step 3: Verify** `cargo test -p torsion-server`.
- [ ] **Step 4: Commit** `feat(server): streaming SSE for OpenAI Responses API`.

---

### Task 3: Codex Pass-Through Proxy, `/codex/*` Routing & Frontier Usage Metering

**Files:**
- Modify: `crates/torsion-server/src/model.rs` (`ServerConfig.codex_upstream: Option<String>`)
- Modify: `crates/torsion-server/src/proxy.rs` (generalize `TapFormat::{Anthropic, Responses}` for streaming SSE + JSON
  usage extraction; helper `forward_with_path` / path prefix stripping)
- Modify: `crates/torsion-server/src/app.rs`:
  - Mount `/codex/responses` (`POST`), `/codex/models` (`GET`), and `/codex/{*rest}` (`ANY` fallback).
  - Add `AppState.codex_upstream: Option<Arc<Upstream>>` (loopback-only, independent of Anthropic `upstream`).
  - Keep `guard` middleware returning OpenAI-shaped 403/415 on `/codex/*` and `/v1/responses` (just as Messages
    paths return Anthropic-shaped errors).
  - On `POST /codex/responses`: peek `model` in cached local model list; if local → `responses.rs` (`Agent::Codex`,
    2 MiB cap checked immediately on `Content-Length` and while reading); if non-local → forward to
    `{codex_upstream}/responses` with `Meter { agent: Agent::Codex, format: TapFormat::Responses, ... }` (no body cap).
  - If `codex_upstream` is `None` (e.g., `torsion serve` started before `torsion connect codex`), return a clear
    OpenAI-format error saying to restart `torsion serve` (matching C2's restart message for Claude Code).
  - On `GET /codex/models`: fetch `{codex_upstream}/models` with `models_timeout` (5 s) and merge local models ahead
    of upstream models (using the catalog shape verified in Task 0); on upstream failure return local models only.
- Create: `crates/torsion-server/tests/codex_proxy.rs`

**Interfaces:**
- `proxy.rs` `TapFormat::Responses`:
  - SSE: parses `data: {...}` lines looking for `"type":"response.completed"` or `"type":"response.incomplete"`;
    extracts `response.usage.{input_tokens, input_tokens_details.cached_tokens, output_tokens}`.
  - JSON: extracts top-level `usage.{input_tokens, input_tokens_details.cached_tokens, output_tokens}`.
  - Maps to `Counts { input: input_tokens.saturating_sub(cached), cache_read: cached, cache_write: 0, output }`.
  - Shares the existing gzip/deflate/brotli side-copy decompression and `Content-Length` completion tracking.

- [ ] **Step 1: Write tests** in `tests/codex_proxy.rs`:
  - `codex_local_model_is_served_locally_and_recorded_under_codex`
  - `codex_frontier_request_forwards_headers_and_body_byte_identically` (checks `Authorization`,
    `ChatGPT-Account-ID`, query params, and path `/codex/responses` → `/responses`)
  - `codex_frontier_sse_and_json_usage_are_recorded_including_cached_tokens`
  - `codex_compressed_sse_usage_is_recorded_without_altering_client_bytes`
  - `codex_and_claude_code_coexist_without_cross_routing`
  - `codex_non_loopback_bind_refuses_forwarding_with_403`
  - `codex_without_upstream_says_to_restart_torsion_serve`
  - `codex_models_merges_local_ahead_of_upstream_and_survives_timeout`
  - `codex_client_disconnect_drops_upstream_and_records_nothing_without_completed`
- [ ] **Step 2: Implement** `codex_upstream`, `/codex/*` routes, and `TapFormat::Responses`.
- [ ] **Step 3: Verify** `cargo test -p torsion-server`.
- [ ] **Step 4: Commit** `feat(server): /codex pass-through proxy, model merge and Responses usage tap`.

---

### Task 4: CLI `torsion connect codex`, Config Key & `torsion serve` / `torsion usage` Wiring

**Files:**
- Modify: `crates/torsion-cli/Cargo.toml` (add `toml_edit = "0.22"` for comment-preserving `config.toml` edits)
- Create: `crates/torsion-cli/src/connect/codex.rs`
- Modify:
  - `crates/torsion-cli/src/connect/mod.rs` (export `codex`)
  - `crates/torsion-cli/src/connect/store.rs` (add `Target::Codex`, `codex_home()` respecting `CODEX_HOME`,
    default `~/.codex`)
  - `crates/torsion-cli/src/config.rs` (add `connect.codex_upstream: Option<String>` and
    `connect.codex_auth: Option<String>` or store auth mode cleanly; validate URL scheme as `anthropic_upstream` does)
  - `crates/torsion-cli/src/commands/connect.rs`:
    - Add `codex` sub-target (`torsion connect codex [--model <id>] [--project] [--api-key] [--port <p>] [--ctx <n>] [--force] [--undo]`).
    - Default upstream: `https://chatgpt.com/backend-api/codex` (ChatGPT subscription login), or
      `https://api.openai.com/v1` when `--api-key` is passed (or overridden by `connect.codex_upstream`).
    - Prints the exact files written, backup path, restart hint (on first connect only), and `--undo` command.
  - `crates/torsion-cli/src/commands/serve.rs`:
    - Pass `codex_upstream` into `ServerConfig` whenever `Target::Codex` is connected (reading `connect.codex_upstream`
      or the connected mode's default).
  - `crates/torsion-cli/src/commands/usage.rs`:
    - Include `Agent::Codex` (`codex`) in display ordering / summaries (`torsion usage` already groups by `Agent`!).
  - `crates/torsion-cli/tests/cli.rs` (or `crates/torsion-cli/tests/connect_codex.rs`)

**What `torsion connect codex` writes:**
1. **`$CODEX_HOME/config.toml`** (default `~/.codex/config.toml`; always user-level since Codex ignores
   `model_provider` in project-local `.codex/config.toml`):
   ```toml
   model_provider = "torsion"

   [model_providers.torsion]
   name = "Torsion"
   base_url = "http://127.0.0.1:8090/codex"
   wire_api = "responses"
   requires_openai_auth = true
   supports_websockets = false
   ```
   - Preserves all existing comments, `[profiles.*]`, `[mcp_servers.*]`, `[features]`, and top-level `model`.
   - Note on TOML key placement: `toml_edit` inserts `model_provider = "torsion"` in the root table *before* any
     `[table]` header (Codex rejects keys placed beneath a table header).
   - Conflict check: if `model_provider` is already set to a non-built-in provider other than `"torsion"` (and not
     `"openai"`), refuse unless `--force` and tell the user about `torsion config set connect.codex_upstream <url>`.
2. **`$CODEX_HOME/agents/torsion-coder.toml`** (or `./.codex/agents/torsion-coder.toml` with `--project`):
   ```toml
   name = "torsion-coder"
   description = "..."
   model = "<local model id>"
   developer_instructions = """
   ...
   """
   ```
   Rendered from `crates/torsion-cli/assets/coder/{description,system}.md` (adding a short note that `torsion-coder`
   runs one at a time, never in parallel).
3. **`$CODEX_HOME/AGENTS.md`** (or `./AGENTS.md` with `--project`):
   - Appends the canonical delegation block between `<!-- torsion-connect:begin codex -->` and
     `<!-- torsion-connect:end codex -->` markers via existing `connect/block.rs`.

- [ ] **Step 1: Write CLI & store tests**:
  - `connect_codex_writes_provider_agent_and_block_preserving_comments`
  - `connect_codex_undo_is_byte_identical` (for pre-existing `config.toml` + `AGENTS.md`, and when files did not exist)
  - `connect_codex_refuses_foreign_model_provider_naming_codex_upstream`
  - `connect_codex_api_key_flag_selects_openai_api_upstream`
  - `connect_codex_project_writes_project_agent_and_agents_md`
  - `connect_status_lists_codex_alongside_claude_code_and_opencode`
  - `usage_reports_codex_local_and_frontier_rows`
- [ ] **Step 2: Implement** `connect/codex.rs`, config key, CLI subcommand, and `serve.rs` wiring.
- [ ] **Step 3: Verify** `cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`.
- [ ] **Step 4: Commit** `feat(cli): torsion connect codex with backup, undo and serve wiring`.

---

### Task 5: Live Gate on Author's Machine & Docs

**Files:**
- Modify:
  - `docs/perf/2026-12-agent-connect-live-checklist.md` (add C4 Codex live checklist and fill results)
  - `docs/specs/2026-12-16-agent-connect-design.md` (update §1, §2, §5.2, §7 status for C4)
  - `README.md` (document `torsion connect codex`)
  - `AGENT_MEMORY.md` (record C4 status)

**Live acceptance checklist (on author's RTX 4060 PC with real Codex CLI + Qwen4 / Qwen3.5):**
1. Run `torsion connect codex` with existing ChatGPT subscription login; confirm `torsion serve` forwards parent
   frontier turns transparently (`Authorization` + `ChatGPT-Account-ID` intact, zero buffering).
2. Run a multi-file coding task in Codex: verify Codex spawns native `torsion-coder` subagent, `torsion-coder` edits
   files and runs tests using Codex's own tools and sandbox, and parent reviews the diff.
3. Verify `/subagents` shows the running `torsion-coder` thread and mid-turn steering works natively.
4. Compare frontier output tokens against a baseline run with `torsion connect codex --undo`: confirm ≥ 50% frontier
   output reduction in `torsion usage --since 1h --models` and confirm `torsion usage` agrees with Codex's own token
   display.
5. Verify `torsion connect codex --undo` restores `~/.codex/config.toml` and `~/.codex/AGENTS.md` byte-identically and
   removes `~/.codex/agents/torsion-coder.toml`.
6. Verify connecting both `claude-code` and `codex` to one `torsion serve` works simultaneously without interference.

- [ ] **Step 1:** Run the 6 live checks on the RTX 4060 machine and log results in
  `docs/perf/2026-12-agent-connect-live-checklist.md`.
- [ ] **Step 2:** Update `README.md`, `docs/specs/2026-12-16-agent-connect-design.md`, and `AGENT_MEMORY.md`.
- [ ] **Step 3:** Commit `docs: document torsion connect codex and C4 live gate results` and open PR into `main`.
