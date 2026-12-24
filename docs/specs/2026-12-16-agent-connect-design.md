# Torsion: agent connect and the local coder

Status: for the author's approval · 2026-12-16

Extends `docs/specs/2026-12-12-torsion-design.md` (the main spec). Section numbers like "main §2" point there.

## 1. Intent

Two features, one goal: let people keep frontier-level results from their coding agent while most of the tokens
that agent generates come from a model running on their own PC through Torsion.

1. **One-command connect.** `torsion connect <agent>` points an existing coding agent at `torsion serve`, the way
   Magnitude's one-click connect does: no hand-edited config files.
2. **Frontier plans, local codes.** The agent's main conversation stays on a frontier model (Claude Opus/Sonnet,
   GPT): it talks to the user, plans, and reviews. Substantial implementation work is handed to a `torsion-coder`
   subagent that runs on a local model through Torsion and uses the agent's own tools (read, edit, shell). The
   frontier model reviews the coder's diff before accepting it.

Agents: **Claude Code** (primary), **OpenCode**, and **OpenAI Codex CLI** (added in C4, 2026-12-21, using the same pass-through gateway pattern under `/codex/*`).

Why: frontier output tokens are the expensive part of agentic coding and most of them are code. Moving the
writing to local hardware cuts frontier spend and usage-limit burn, while planning and review keep frontier
judgment. It also gives Torsion's speed work (main §2) a reason to exist inside the agents people already use.

The user works in the agent they already use (Claude Code first). Torsion stays a background server: no Torsion
IDE, chat UI or agent of its own.

## 2. Goals, non-goals, anti-goals

### Goals

1. `torsion connect claude-code | opencode | codex` writes that agent's config (backup first) and installs the
   `torsion-coder` subagent and a marked delegation block in the agent's global instructions (5.5);
   `torsion connect <agent> --undo` restores the backup; `torsion connect --status`
   shows what is connected.
2. In each agent, the main conversation keeps working on the user's existing frontier login, **including
   subscription logins** (Claude Pro/Max, ChatGPT Plus/Pro/Team), unchanged in billing and, apart from features
   the agent itself turns off behind a gateway (5.9; WebSocket transport disabled for Codex in favor of HTTP SSE),
   in behaviour.
3. The coder subagent is **default-on**: the frontier model hands off substantial implementation work on its own,
   with a self-contained task, the way it would to a cheaper-model subagent. Tiny edits it makes itself.
4. Review is part of the protocol: the frontier model reviews the coder's diff; it sends work back with specific
   notes up to twice, then fixes the rest itself.
5. Coders run **one at a time** (Torsion holds one conversation's state; see 5.6).
6. `torsion usage` reports tokens generated locally against tokens sent to and received from frontier providers.

### Non-goals (this design)

- ~~**Codex.**~~ *(Amended 2026-12-21 — moved into scope as C4, `docs/plans/2026-12-21-c4-connect-codex.md`.)*
  Originally deferred because Codex subagents inherit `model_provider` from the parent session; C4 uses the same
  pass-through gateway pattern built for Claude Code, mounted independently under `/codex/*` over the OpenAI
  Responses API so `claude-code`, `opencode`, and `codex` coexist on one `torsion serve`.
- A Torsion IDE, GUI, chat client or agent loop of its own (rejected approach 2, section 4).
- Running Torsion as an OS service that starts at login (worth doing later; see 9).
- Parallel coders, i.e. holding several conversations' KV state at once (see 5.6).
- Editor extensions without per-subagent models (Continue, Cline, ...): `torsion connect` may later switch them
  wholesale to a local model, but the frontier/local split does not apply to them.
- Choosing which frontier model the user runs, or pricing their usage in currency.

### Anti-goals (failure even if it "works")

- Torsion breaking, slowing or altering the user's frontier traffic: dropped or rewritten headers, buffered
  streams, a frontier request waiting behind local generation, changed error bodies.
- Torsion storing, logging or printing credentials, prompts or completions of pass-through traffic.
- A connect that leaves an agent's config in a state `--undo` cannot restore, or that silently overwrites the
  user's own settings.
- The coder shipping unreviewed work: a local result reaches the user's tree only through the agent's normal
  edit tools and permission prompts, and is reviewed by the frontier model before it is reported as done.

### Success criteria

- In Claude Code, OpenCode, and Codex on the author's machine: a multi-file task where the frontier model
  delegates to `torsion-coder`, the coder edits files and runs tests with the agent's tools, the frontier model
  reviews and accepts (or sends back once) — with the main conversation on a subscription login.
- Frontier output tokens for the task drop by at least half against a baseline run of the same task with the
  coder disconnected (same agent, same frontier model, same settings), as reported by `torsion usage` and the
  agent's own usage display. (Builder's call: a counterfactual run, because frontier output also holds planning,
  thinking and review tokens that no local model replaces, so "local > frontier" would not measure delegation.)
- Pass-through adds no visible latency: time to first byte through Torsion within 20 ms of direct, streams
  arriving chunk by chunk (measured with a local fake upstream in tests, and by eye in the live run).
- Connect → undo on each agent leaves its config byte-identical to before.

## 3. Constraints

- Everything in main §3 holds (Rust host, feature branches, PRs, CI green; commits carry no AI co-author
  trailers).
- **Amendment to main §2 "Phoning home":** Torsion may open network connections for (a) model downloads the user
  asked for and (b) **forwarding a connected agent's own frontier requests**, only to that agent's provider
  (Anthropic for Claude Code; OpenAI / ChatGPT for Codex), only while the user has connected that
  agent, adding nothing and storing nothing but token counts. Still no telemetry.
- Each agent fixes how a subagent can reach a different model (researched 2026-12-16; Codex updated 2026-12-21):
  - **Claude Code**: a subagent's `model` field takes an alias or a full model ID; base URL and provider are
    global per session (no per-subagent endpoint). So all of Claude Code's traffic goes to `ANTHROPIC_BASE_URL`,
    and Torsion must serve local model IDs and forward everything else to Anthropic. Claude Code's gateway
    protocol requires forwarding `anthropic-version`, `anthropic-beta` and `Authorization` unchanged (subscription
    logins depend on it), forwarding error bodies unmodified, and streaming without buffering.
  - **OpenCode**: agents are Markdown files (`~/.config/opencode/agents/<name>.md`) with `mode: subagent` and
    `model: provider/model`; a subagent may use a different provider than the primary agent. So OpenCode needs no
    pass-through: Torsion is just one more provider. OpenCode's docs on main describe a V2 provider format
    (`providers.<id>.package` / `settings.baseURL`), but the current release (1.19.6) runs the V1 format
    (`provider.<id>.npm` / `options.baseURL`), which V2 also reads; connect writes V1 (§10).
  - **Codex**: subagent roles (`~/.codex/agents/<name>.toml`) may override `model` but inherit the parent session's
    `model_provider`. `[model_providers.torsion]` in `~/.codex/config.toml` points Codex at
    `http://127.0.0.1:<port>/codex` with `wire_api = "responses"`, `requires_openai_auth = true`, and
    `supports_websockets = false`; Torsion serves local models via the Responses API and forwards everything else
    to `https://chatgpt.com/backend-api/codex` (default) or `https://api.openai.com/v1` (`--api-key`), keeping
    `Authorization` and `ChatGPT-Account-ID` untouched.
- Torsion's server runs one generation at a time on one engine thread (main §2 non-goal "serving many users").

## 4. Approaches considered — **chosen: 1**

| | Approach | Trade-off |
|---|---|---|
| **1** | **Torsion as the agent's gateway**: Torsion serves the agent's API format for local models and forwards every other request to the real provider. Connect writes the agent's settings and a coder subagent definition. | The coder is a real subagent in the user's agent: its tools, permission prompts, transcript and review flow. Costs: Torsion carries frontier traffic (spec amendment, section 3), and the agent fails if Torsion is not running. |
| 2 | Torsion as an MCP tool ("implement this task") running its own coding loop on the local model | No frontier traffic through Torsion, agent works without Torsion. But Torsion must build its own file and shell tools; the coder's edits bypass the agent's permission prompts and transcript. That is a second agent hidden inside a tool — what the author does not want. |
| 3 | A third-party router (e.g. claude-code-router) in front of Torsion | Less code, but a second program to install and keep working; "one command" becomes two installs. |

Chosen by the author on 2026-12-16. For OpenCode, approach 1 degenerates to "Torsion is a provider": no
forwarding is needed (section 3).

## 5. Design

### 5.1 What the user sees

```
$ torsion connect claude-code
  model for torsion-coder: qwen35-9b:q4_k_m   (change with --model)
  ✓ ~/.claude/settings.json: env ANTHROPIC_BASE_URL=http://127.0.0.1:8090, CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768
  ✓ ~/.claude/agents/torsion-coder.md
  ✓ ~/.claude/CLAUDE.md: added the torsion delegation block
  ✓ backup: ~/.torsion/connect/claude-code/2026-12-16T22-41-07/
  Claude models pass through to Anthropic unchanged. Keep `torsion serve` running while you use Claude Code.
  Undo: torsion connect claude-code --undo

$ torsion connect --status
  AGENT        CONNECTED   CODER MODEL          SERVER
  claude-code  yes         qwen35-9b:q4_k_m     running on 127.0.0.1:8090
  opencode     no
  codex        no

$ torsion usage --since 7d
  AGENT        LOCAL OUT  LOCAL IN  LOCAL CACHED  FRONTIER OUT  FRONTIER IN  FRONTIER CACHED
  claude-code  412,880    185,400   2.9M          96,204        142,100      2.3M
```

- `--model <name>`: the local model for the coder (a name from `torsion models` or a catalog id). Default: the
  only model an engine in this build runs; with none, connect stops and says what to `torsion pull`; with several,
  it lists them and asks for `--model`.
- `--project`: write the agent's project-level config in the current directory instead of the user-level one.
- `--port`, `--ctx`: what `torsion serve` uses. Both commands default to config `serve.port` / `serve.ctx`, then
  8090 / 32768, so they agree unless one is overridden.
- Connect checks that a `torsion serve` answers on that port and warns (does not fail) if not.

### 5.2 Wiring per agent

| | Claude Code | OpenCode | Codex |
|---|---|---|---|
| API Torsion serves locally | Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`) | OpenAI Chat Completions (exists) | OpenAI Responses (`/codex/responses`, `/v1/responses`) |
| Frontier traffic | forwarded by Torsion to `https://api.anthropic.com` | direct from OpenCode; Torsion never sees it | forwarded by Torsion to `https://chatgpt.com/backend-api/codex` (or `https://api.openai.com/v1` with `--api-key`) |
| Settings written | `~/.claude/settings.json` `env`: `ANTHROPIC_BASE_URL`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (= `--ctx`) | `~/.config/opencode/opencode.json(c)`: `provider.torsion` (V1 shape, read by OpenCode 1 and 2: `npm: @ai-sdk/openai-compatible`, `options.baseURL`, the model with `limit.context`/`limit.output`; see 10) | `~/.codex/config.toml`: `model_provider = "torsion"` and `[model_providers.torsion]` (`base_url = "http://127.0.0.1:<port>/codex"`, `wire_api = "responses"`, `requires_openai_auth = true`, `supports_websockets = false`) |
| Coder definition | `~/.claude/agents/torsion-coder.md` (`model: <local id>`, description, system prompt) | `~/.config/opencode/agents/torsion-coder.md` (`mode: subagent`, `model: torsion/<local id>`) | `~/.codex/agents/torsion-coder.toml` (`name`, `description`, `model = "<local id>"`, `developer_instructions`) |
| Delegation block | `~/.claude/CLAUDE.md` | `~/.config/opencode/AGENTS.md` | `~/.codex/AGENTS.md` |

The local model id the agent sends is Torsion's model name (as `torsion models` prints it, or the catalog id).
Routing (5.3) needs no special prefix, because frontier model names never resolve to a local model.

### 5.3 Server: front doors, routing, pass-through

`torsion-server` gains an Anthropic Messages front door next to Chat Completions. It translates its wire format into the
existing internal request (OpenAI-shaped `messages` + `tools`, the shape `ChatTemplate::render` and the
engine thread already take) and translates the engine's events back. The engine thread, tokenizer, prefix cache
and tool-call parser are unchanged and shared.

**Routing** (Messages only; Chat Completions stays local-only): the request body's `model` is resolved with `ModelSource::resolve`.
If it resolves, the request is served locally. If the name is not a local model, the request is forwarded
upstream. Resolution errors other than "no such model" (ambiguous name, unusable model) are answered by Torsion
as today, in Anthropic's error format. Resolution must not touch the engine thread (it runs on the HTTP
side, against the same model list), so a forwarded request never waits for local generation. It must not trigger
the disk rescan `ModelSource::resolve` does on a miss today (every frontier request is a miss): the front door
looks names up in the cached list, and only the local path may rescan. The 2 MiB body limit applies to local
requests only; forwarded bodies pass at any size.

**Pass-through rules** (from Claude Code's gateway protocol):

- Forward method, path and query, body bytes unchanged, and every request header except hop-by-hop headers and
  `Host`. Never allowlist `anthropic-beta` values.
- Stream the response back as it arrives: status, headers (except hop-by-hop) and body chunks, no buffering,
  `ping` events and error bodies untouched.
- Other paths the agent sends to the base URL that Torsion does not serve (e.g. Claude Code's `HEAD /api/hello`)
  are forwarded too; `GET /v1/models` answers with the local list merged ahead of the upstream list (upstream
  failure → local list only).
- Never log headers or bodies. Record token counts only (5.7).
- Forwarding is refused (403 in Anthropic's error format) when `torsion serve` is bound to a non-loopback address,
  so Torsion is never an open relay on a LAN.
- The upstream base URL defaults to `https://api.anthropic.com`, overridable in config
  (`connect.anthropic_upstream`) for users behind a corporate gateway.
- Upstream connection errors become a 502 in Anthropic's error format with `x-should-retry: true`.

Forwarded requests run on the async HTTP side with their own HTTPS client (reqwest with rustls, already in the
workspace via `torsion-fetch`), concurrently with each other and with local generation.

### 5.4 Translation

**Anthropic Messages → internal**

- `system` (string or text blocks) → a `system` message. `messages[].content` blocks: `text` → text;
  `tool_use` → an assistant `tool_calls` entry (id, name, input as arguments); `tool_result` → a `tool`
  message with `tool_call_id` (content blocks flattened to text; images replaced by `[image omitted]`);
  `thinking` / `redacted_thinking` → dropped; `image` / `document` in user turns → `[image omitted]` /
  `[document omitted]`. `cache_control` and unknown fields ignored.
- `tools[]` (`name`, `description`, `input_schema`) → OpenAI function tools. Server tools and tool types with no
  `input_schema` are dropped. `tool_choice` `{type: none}` → no tools; others ignored as today.
- `max_tokens` → `max_new`, **clamped** to the context left after the prompt (Builder's call: Claude Code has no
  per-model output cap and sends its usual output budget to every model, so refusing prompt + `max_tokens` >
  `--ctx` as Chat Completions does would fail every coder request). The too-long error is returned only when the
  prompt plus a 1,024-token output floor does not fit, so `M` in its "N tokens > M maximum" is `--ctx` − 1024
  (C2). Chat Completions keeps today's rule. `stop_sequences` → stop strings; `temperature`, `top_p`, `top_k`, `thinking`,
  `metadata`, `output_config`, `context_management` accepted and ignored (decoding is greedy, main §6.9).

**internal → Anthropic Messages response**

- Non-streaming: `{id: "msg_…", type: "message", role: "assistant", model, content: [text block?, tool_use
  blocks…], stop_reason: end_turn | max_tokens | stop_sequence | tool_use, stop_sequence, usage: {input_tokens,
  output_tokens, cache_read_input_tokens (prefix-cache reuse), cache_creation_input_tokens: 0}}`.
- Streaming (`text/event-stream`): `message_start`; for each block `content_block_start` /
  `content_block_delta` (`text_delta`, or `input_json_delta` for tool input) / `content_block_stop`;
  `message_delta` (stop_reason, usage); `message_stop`; `ping` at least every 10 s while prefill runs.
  Tool-use blocks are emitted when the parser has a complete call (the existing parser's behaviour).
- The model's reasoning (Qwen `<think>`) is not sent to the agent (it is the subagent's scratchpad; the frontier
  reviewer sees the result and the diff). The builder may emit it as a `thinking` block if Claude Code accepts
  unsigned thinking from a gateway; default is to drop it.
- `count_tokens`: render and tokenize the prompt exactly as generation would, return `{input_tokens}`.
- Errors use Anthropic's shape `{type: "error", error: {type, message}}`: `invalid_request_error` (400),
  `not_found_error` (404), `overloaded_error` (529) for a queue that is shutting down, `api_error` (500). A prompt
  plus `max_tokens` longer than `--ctx` is a 400 `invalid_request_error` whose message is the wording Claude Code
  recognizes for too-long prompts ("prompt is too long: N tokens > M maximum"), so it compacts the subagent's
  context; verified in the spike (section 7).

### 5.5 The coder subagent

One canonical text lives in the repo (`crates/torsion-cli/assets/coder/`), rendered into each agent's format.

**Description** (what the frontier model reads when deciding to delegate):

> Local implementation agent running on the user's own GPU through Torsion; its tokens are free. Use it
> proactively for any substantial implementation: writing or changing more than a few lines, new files,
> refactors, writing tests, fixing failing tests. Give it a self-contained task, as you would a junior engineer
> who has not seen this conversation: the goal, the files and functions involved, constraints and conventions to
> follow, and how to check the result (the exact test or command). Run one torsion-coder at a time, never in
> parallel. When it returns, review its changes (read the diff) before you accept them or report them as done. If
> they fall short, send it back with specific, concrete notes; after two rounds, finish the work yourself. Make
> one- or two-line edits yourself instead of delegating.

**Delegation block** (approved by the author, 2026-12-16): frontier models often ignore a custom subagent's
description and skip reviews nothing reminds them of, so connect also appends a short block to the agent's global
instructions file (table in 5.2), between `<!-- torsion-connect:begin <agent> -->` and
`<!-- torsion-connect:end <agent> -->` markers. OpenCode reads a folder's `CLAUDE.md` only when it has no
`AGENTS.md` (and `~/.claude/CLAUDE.md` when there is no global `AGENTS.md`), so connect never creates an
`AGENTS.md` that would hide one: the block goes into the file OpenCode already reads. It states the same protocol as the description in imperative form: delegate substantial implementation
to `torsion-coder` by default, one at a time, with a self-contained task; review its diff before accepting or
reporting done; send back with notes at most twice, then finish yourself; do small edits yourself. With
`--project`, the block goes into the project's `CLAUDE.md` / `AGENTS.md` instead. (Builder's call: no
review-reminder hook for now; add a Claude Code `SubagentStop` hook only if the live run shows reviews skipped.)

**Coder system prompt** (what the local model reads): implement exactly the task given; read the relevant code
first; follow existing conventions; do not expand scope or refactor beyond the task; run the given check and fix
what fails; finish with a short report — files changed, what was run and its result, anything left undone or
uncertain. Tools: the agent's default edit, read, search and shell tools; no subagent-spawning tool (no nesting).

### 5.6 One coder at a time

The engine holds one conversation's KV and recurrent state, plus prefix snapshots within it (main §6.7, 6.8). Two
coders interleaving would each force a full prefill of the other's context every step. Parallel coders are
prevented by the description text (5.5) and, if they happen anyway, served in order by the existing queue —
correct, only slower. Back-to-back coders share their long common prefix (the agent's system prompt and tool
definitions, typically 10K+ tokens), which the prefix cache already reuses, so each new coder task prefills only
its task text. Holding several conversations at once is a later engine change, not part of this design.

### 5.7 Usage accounting

Torsion appends one JSON line per completed request to `usage.jsonl` in the data directory (beside `connect/`,
under `TORSION_HOME` or the platform data dir) via a non-blocking writer thread. Each record has eight keys:
`ts` (Unix seconds), `agent` (`claude-code`, `opencode`, or `other`), `model`, `served` (`local` or `upstream`),
`input`, `cache_read`, `cache_write`, and `output`. Messages requests are attributed to `claude-code`; Chat
Completions requests are attributed to `opencode` via `X-Torsion-Agent: opencode` (written into OpenCode's
provider `options.headers` by connect) or an `opencode` `User-Agent`, else `other`.

For forwarded `/v1/messages` responses, counts are tapped as chunks stream past (`message_start` and
`message_delta` for SSE, or `usage` for JSON) without holding back a byte; compressed responses (`gzip`,
`deflate`, `br`) are decoded into a side copy while the client receives the original bytes unchanged. Anthropic's
`input_tokens`, `cache_read_input_tokens` and `cache_creation_input_tokens` map to `input`, `cache_read` and
`cache_write`; responses with no usage (errors, unsupported encodings, `count_tokens`) record nothing. No prompts,
completions, headers or credentials are stored. `torsion usage [--since <dur>] [--models] [--json]` sums the log
(splitting `IN` = uncached input + cache writes from `CACHED` = cache reads). OpenCode's frontier traffic does not
pass through Torsion, so its frontier columns stay `-` (documented).

### 5.8 Config editing, backup and undo

- One backup per connection (agent + scope), in `<data>/connect/<key>/`: the first connect copies each file it
  will touch and records whether it existed; later connects add files not yet recorded and update the SHA-256 of
  what Torsion wrote. `--undo` returns every file to its state before the first connect (files that did not exist
  are deleted) — but only where the current file still matches the SHA-256 Torsion wrote; a file the user changed
  since is left alone and reported, so later user edits are never lost.
- Edits are minimal and structural: JSON via a parse–modify–write that keeps key order; JSONC (OpenCode) via an
  edit that preserves comments, or if the builder finds no reliable way, connect prints the snippet and asks the
  user to paste it; TOML via `toml_edit` (keeps comments and layout).
- Existing user values that connect would change (e.g. an `ANTHROPIC_BASE_URL` already set to a corporate
  gateway) stop the connect with a message; `--force` overrides. A corporate upstream can then be kept by
  setting `connect.anthropic_upstream` to it.
- Running connect twice is idempotent (no new backup if nothing would change).
- The delegation block is handled by its markers, not by whole-file restore: connect replaces an existing block in
  place, and `--undo` removes exactly the block (and a file connect created, if it is otherwise empty), so the
  user's own edits to the rest of `CLAUDE.md` / `AGENTS.md` survive undo.

### 5.9 Claude Code features that change behind a gateway

Claude Code turns some first-party features off by default when `ANTHROPIC_BASE_URL` is not Anthropic's (MCP
tool search is the known example; the spike, section 7, lists them all). Torsion forwards everything unchanged,
so where Claude Code has a setting that turns a feature back on, connect sets it in the same `env` block. For
features it cannot restore, connect (approved by the author, 2026-12-16):

```
  ! Claude Code turns these off when it talks to a gateway, and Torsion cannot turn them back on:
      - <feature>: <what the user loses>
  Continue without them? [y]es / [n]o / [a]lways (don't ask again): _
```

- `n` (the default) stops without changing anything. `y` continues. `a` continues and stores
  `connect.accept_feature_loss = true` in Torsion's config, so later connects only print the list.
- `--yes` answers `y` for scripts; without a terminal and without `--yes`, connect stops with the list and says
  to rerun with `--yes`.
- The list lives in one table in the connect code (`claude_code::LOST`), with the Claude Code version each entry
  was checked against, so it is updated in one place when Claude Code changes. As shipped in C2:

| Feature | What the user loses | Checked against |
|---|---|---|
| settings sync | your Claude Code settings do not sync to your other devices while connected | 2.1.350 |

## 6. Testing

- **Translation**: fixture pairs for the Messages front door (request JSON → internal messages/tools; engine event sequences →
  response JSON and exact SSE byte streams), including tool use, tool results with images, stop reasons, the
  too-long error. Each test shown to fail on a broken mapping (main §3).
- **Routing and pass-through**: a fake upstream (`tiny_http`, as in `torsion-fetch` tests) asserts headers and
  body arrive byte-identical (including `anthropic-beta`, `Authorization`), that a slow streamed response reaches
  the client chunk by chunk before it ends, that error statuses and bodies pass unchanged, that a forwarded
  request completes while a local generation is in progress (fake engine hook), that a non-loopback bind refuses
  forwarding, and that nothing is logged.
- **Connect**: on a temp `HOME` / `TORSION_HOME` for each agent: fresh install, existing configs with comments
  and unrelated keys, conflicting values (refused without `--force`), idempotence, connect → undo byte-identical,
  undo after a user edit refuses.
- **Usage**: counts extracted from recorded upstream streams; summing and `--since`.
- **Live, author's machine** (not CI): the success-criteria task in each agent, recorded in a short report under
  `docs/perf/` like the M2 OpenCode session.

## 7. Delivery

A track alongside the engine milestones M3–M6, branch per phase, PR each, CI green:

| Phase | Work | Done when |
|---|---|---|
| C0 | **Spike** (throwaway). Protocol checks run in a dev container with a fake gateway that scripts both the main model and the coder (no GPU or Anthropic account needed): (a) Claude Code accepts a non-Claude model id in a subagent's `model` and sends it to `ANTHROPIC_BASE_URL`; `CLAUDE_CODE_MAX_CONTEXT_TOKENS` applies to that subagent and not to the main model; the too-long wording that triggers compaction; the `max_tokens` it sends the coder; which Claude Code features change when `ANTHROPIC_BASE_URL` is not Anthropic's (e.g. MCP tool search) and which env settings restore them when Torsion forwards everything. (b) OpenCode: a subagent on a `torsion/…` model under a primary agent on another provider. A checklist then goes to the author for the live run on their machine (GPU, subscription login). | Findings written into this spec; open points in section 9 closed or re-scoped |
| C1 | `torsion connect opencode` (+ README's OpenCode section updated to the current format), backup/undo, `--status` | Success-criteria task passes in OpenCode |
| C2 | Anthropic Messages front door, routing, pass-through, `torsion connect claude-code` | Success-criteria task passes in Claude Code on a subscription login |
| C3 | Usage accounting and `torsion usage` | Counts match the agents' own reports within 1% for a recorded session |
| C4 | OpenAI Responses API front door, `/codex/*` pass-through + Responses usage tap, `torsion connect codex` (`docs/plans/2026-12-21-c4-connect-codex.md`) | C4.0 protocol spike recorded in §10 and success-criteria task passes in Codex on a subscription login |

The coder's quality depends on the local model. Until `qwen4exp` lands (M3+), the only engine is `qwen35`; C1–C2
are built and tested against it.

## 8. Decided by the author

- Approach 1 (2026-12-16). Claude Code is the primary host; no Torsion IDE.
- Agents: Claude Code and OpenCode; Codex dropped because its subagents cannot use another provider.
- Default-on delegation of substantial work, written like a delegation to a cheaper-model subagent.
- One coder at a time.
- Connect adds a marked delegation block to the agent's global instructions (`CLAUDE.md` / `AGENTS.md`).
- Claude Code features lost behind the gateway: warn and ask to continue, with a "don't ask again" option.
- Review loop: back to the coder up to twice, then the frontier model finishes; tiny edits stay with the frontier
  model.

## 9. Left to the builder (and the spike)

- Everything section 7's C0 lists; if a finding breaks an assumption here (e.g. Claude Code rejects unknown model
  ids in subagents, in which case the fallback is remapping the `haiku` alias with
  `ANTHROPIC_DEFAULT_HAIKU_MODEL` and accepting that Claude Code's background haiku calls run locally), update
  this spec before building.
- Crate layout: whether the front doors live in `torsion-server` modules (`anthropic.rs`,
  `proxy.rs`) or a new crate; the connect writers in `torsion-cli` (`commands/connect.rs`, one module per agent).
- Exact SSE event sequences, checked against each agent's real parser in the spike.
- The JSONC editing method for OpenCode.
- How `torsion serve` learns the config override for the upstream (config file keys, flags).
- A later, separate design: running `torsion serve` as a login service so connected agents never find it down.

## 10. Spike findings (C0, 2026-12-16)

Run in a dev container against fake servers that log every request (path, method, header names, `model`, token
limits, tool names) and script the frontier model to delegate once to `torsion-coder`. No GPU, no real account.

### OpenCode 1.19.6 (`opencode-ai` on npm, the current release)

- **The release still runs the V1 config.** With the V2 shape (`providers` / `package` / `settings.baseURL`, as
  OpenCode's docs on `main` describe) it logs `configuration compatibility diagnostic … path=["providers"]
  kind=unsupported action="Omitted native setting that cannot be represented in V1"` and the provider is missing.
  The V1 shape (`provider.<id>.npm = "@ai-sdk/openai-compatible"`, `options.baseURL`, `models.<id>.limit`) works,
  and OpenCode's V2 migration guide says V2 reads V1 config unchanged. **So connect writes the V1 shape**
  (`provider.torsion`), which the README already documents; section 5.2's V2 keys are superseded.
- A subagent file `~/.config/opencode/agents/torsion-coder.md` with `mode: subagent` and
  `model: torsion/qwen35-9b:q4_k_m` (a `:` in the model id is fine) routes the coder's requests to the Torsion
  provider while the primary agent stays on its own provider: the primary's requests reached the "frontier"
  server, the coder's (`x-opencode-parent-session-id` set) reached the "torsion" server with
  `model: qwen35-9b:q4_k_m`.
- No API key or `env` entry is needed for the Torsion provider.
- The coder's `max_tokens` is the model's `limit.output` (8192 sent for `limit.output = 8192`); the primary sent
  32000. So for OpenCode, `limit.output` alone keeps prompt + output inside `--ctx` as long as
  `limit.context` = `--ctx`.
- The coder gets `bash, edit, glob, grep, read, skill, webfetch, write` and no `task` tool, so it cannot start
  subagents of its own; no permission rule is needed.
- The coder's first request was ~15.6 KB (OpenCode's system prompt plus tools, ~4K tokens) before the task text:
  the common prefix the prefix cache reuses between coder tasks.
- The subagent tool is `task(description, prompt, subagent_type, task_id?)`; the primary chooses by the agent's
  `description`, as designed.
- In an offline environment OpenCode hangs fetching its model catalog unless `OPENCODE_DISABLE_MODELS_FETCH=1`
  (worth a line in the README's troubleshooting, not something connect sets).

### Claude Code 2.1.350

- **(a) A non-Claude model id in a subagent works.** `model: qwen35-9b:q4_k_m` in
  `~/.claude/agents/torsion-coder.md` sends that subagent's requests to `ANTHROPIC_BASE_URL` with
  `"model": "qwen35-9b:q4_k_m"`; the main conversation's requests keep `claude-opus-5-5`. The `haiku` fallback is
  not needed.
- **(b) The coder is sent `max_tokens: 32000`** (the main model: 128000), with or without
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768`. The clamp in 5.4 is required: without it every coder request at
  `--ctx 32768` would be refused.
- **(c)** `CLAUDE_CODE_MAX_CONTEXT_TOKENS` had no visible effect on request size or `max_tokens` in a one-turn
  task; whether it moves the coder's compaction point is checked in the live run (C2 checklist).
- **(d) The too-long wording is recognized.** A 400 `invalid_request_error` with message
  `prompt is too long: 40000 tokens > 32768 maximum` is parsed: the subagent ends with "Prompt is too long · the
  request is ~40000 tokens (limit 32768) but this conversation is only ~2196 tokens … A single-exchange
  conversation cannot be compacted", and the main model receives a `failed` task notification with that text. A
  longer coder conversation would be compacted. So a request whose fixed prefix (system prompt + tools) alone
  exceeds `--ctx` cannot be rescued by compaction: `--ctx` must be well above the coder's ~7K-token prefix.
- **(e) Traffic to the base URL:** one `HEAD /api/hello`, then only `POST /v1/messages?beta=true` (streaming). No
  `count_tokens`, no `GET /v1/models` (discovery is off by default). Request headers: `anthropic-version`,
  `anthropic-beta` (the coder's list differs from the main model's), `x-api-key` (API key login; `Authorization`
  with a subscription login per the gateway docs), `x-app`, `X-Claude-Code-Session-Id`,
  `x-claude-code-agent-id` (subagent requests only), `anthropic-dangerous-direct-browser-access`, `X-Stainless-*`.
  Bodies carry `thinking`, `output_config`, `context_management`, `metadata`, `cache_control` blocks, which the
  Messages front door must accept and ignore for local models.
- **Subagents run in the background by default** ("Async agent launched successfully"): the main model can
  continue, and can launch a second coder before the first ends. Torsion's queue serializes them; the delegation
  block's "one at a time" rule matters more than expected.
- **The coder is offered the `Agent` tool** (and `Skill`, `ToolSearch`). The C2 agent file should drop `Agent`
  from the coder's tools (`disallowedTools`), so it cannot start subagents of its own.
- The coder's first request was ~28 KB (~7K tokens) of Claude Code system prompt and tools before the task.
- **(f) Gateway-gated features:** `cli.js` has one first-party base-URL check (host `api.anthropic.com`) with four
  call sites. Those traced gate account features that also need an OAuth token or key: settings sync
  (`/api/claude_code/user_settings`) and two account-level checks; event logging posts to `api.anthropic.com`
  directly. Tool search stayed on behind the gateway (the `ToolSearch` tool was offered). No inference feature
  was seen turned off. C2 maps the four call sites exactly and fills the 5.9 table; until then connect's warning
  list for Claude Code is: settings sync.

## 11. Simulation findings: real clients, fake upstreams (2026-12-21)

The real Claude Code 2.1.354 and Codex CLI 0.179.0 binaries ran in a dev container against the real `torsion serve`
built from `main`, after `torsion connect claude-code` / `torsion connect codex` wrote their files into a fake home.
Fake frontier servers stood in for Anthropic and ChatGPT/OpenAI, scripted to delegate once to `torsion-coder` and then
review. A TLS stand-in answered the vendors' account hosts, and logging relays recorded every request in front of
Torsion. The local model was a 4 KB toy GGUF (byte-level tokenizer) on the CPU toy engine, its vocabulary check
widened in a throwaway build. So these runs prove routing, request shapes and accounting, not model quality, the
real vendor backends or real logins. The live gates still stand.

### Claude Code 2.1.354 (OAuth token login)

- **End to end works:** main turn → `Agent(subagent_type: torsion-coder)` → the coder's `POST /v1/messages` reached
  Torsion with `model: toy-coder` and was served locally → task notification → the main model's review turn.
  `usage.jsonl` held `claude-code` rows `served: upstream` and `served: local`. The second local request showed a
  prefix-cache hit (11,069 of 11,080 prompt tokens cached).
- **Subscription headers pass through unchanged:** Claude Code sends `Authorization: Bearer sk-ant-oat01-…` and an
  `anthropic-beta` list including `oauth-2025-04-20` to the custom base URL. Torsion forwarded every header except
  `connection` byte for byte (`host` rewritten). Whether Anthropic accepts an OAuth token arriving through a
  gateway is still the C2 live gate.
- **Claude Code also calls `api.anthropic.com` directly** with the OAuth token, whatever the base URL: bootstrap,
  plugin directory, eval and event logging. If those calls fail it **fails closed** at turn setup ("Claude couldn't
  load your organization's settings"). Torsion does not sit in that path. A user whose network blocks
  `api.anthropic.com` cannot use a subscription login behind Torsion either.
- **Bug found and fixed (71dd314):** Claude Code now sends subagents a `role: "system"` message after the first user
  turn (deferred tools list, environment block). The Messages front door answered 400 `unknown message role
  system`. Claude Code then retried "with optional API features off" (plain mode), dropping the coder's
  environment block and deferred tools. Torsion now folds system messages before the first turn into the system
  prompt and turns later ones into `<system-reminder>` user turns. That keeps templates that allow only a leading
  system message working. The Responses front door does the same for Codex `developer` messages.
- `disallowedTools: Agent` works: the coder was offered `Bash, Edit, Read, Skill, ToolSearch,
  DeferredToolPlaceholder, Write` (later turns add `EnterWorktree`, `Monitor`, `SendMessage`, `WebFetch`, ...),
  never `Agent`. The coder still gets `max_tokens: 32000`.
- Claude Code prints `[claude-code:unrecognized_model] {"model":"toy-coder",...}` to stderr for a non-Claude
  subagent model. It is a notice only; the request goes out.

### Codex CLI 0.179.0 (ChatGPT login and API key login)

- **Codex runs every current model over "Responses-lite":** header `x-openai-internal-codex-responses-lite: true`,
  `x-codex-exclude: tools`, no top-level `tools`; the tools arrive as an `additional_tools` input item of
  `namespace` groups (`functions`: `exec` (custom, JavaScript "code mode"), `wait`, ...; `collaboration`:
  `spawn_agent`, `wait_agent`, `send_message`, `followup_task`, ...). The bundled catalog marks every listed model
  `tool_mode: code_mode_only`, `multi_agent_version: v2`, `prefer_websockets: true`. Forwarded unchanged; Torsion
  never parses these.
- **Subagent routing works:** `spawn_agent` lists the role as "torsion-coder: … This role's model is set to
  `toy-coder` and cannot be changed". A `spawn_agent(agent_type: "torsion-coder")` call (namespace
  `collaboration`) made Codex send the coder's turn to `POST /codex/responses` with `model: toy-coder` and header
  `x-openai-subagent`, served locally. `wait_agent` returned its result to the main model. Usage rows: `codex`
  `served: local` and `served: upstream`. Same with API key login (`Bearer sk-…`, no `ChatGPT-Account-ID`, no
  `/models` fetch, frontier turns to `{upstream}/responses`).
- **Headers pass through unchanged** (ChatGPT login): `Authorization: Bearer <JWT>`, `ChatGPT-Account-ID`,
  `originator`, `session-id`, `thread-id`, `x-codex-*`. Only `host` changes.
- **The coder's request** (now `crates/torsion-server/tests/fixtures/codex_coder.json`, trimmed) is plain Responses:
  real `tools` (`exec_command`, `write_stdin`, MCP resource tools, `view_image`, three `namespace` groups, a hosted
  `web_search`), no `apply_patch` (a model missing from the catalog gets generic settings), and input = parent's
  GPT base instructions (~18 KB) + a `<model_switch>` developer message (~19 KB) + multi-agent role text + AGENTS.md
  + the task. Expect a ~10K-token fixed prefix on a real tokenizer. Torsion drops the `namespace` groups
  (`message_user`, `goals`, `image_gen`) and hosted `web_search`; the coder keeps the shell tools.
- **Bug found and fixed (e4d874f):** the task arrives as an `agent_message` input item ("Message Type: NEW_TASK …
  Payload:" + an `encrypted_content` part holding the spawn `message`). The Responses front door ignored the item,
  so the local coder ran without its task. It is now a user turn. **Open:** the client copied the plain spawn
  message into `encrypted_content`. Verify on the live gate that the real backend's spawn arguments are not
  ciphertext, which a local model cannot read.
- **Bug found and fixed (e4d874f):** Codex parses every `/models` catalog entry strictly ("failed to decode models
  response"), so the merged catalog with minimal local entries was dropped whole, three times per start. A ChatGPT
  `{"models": [...]}` catalog now passes through unchanged. **Open:** Codex therefore does not know the local
  model's context window. The coder's oversized first request got 400 `context_length_exceeded` and Codex ended
  the subagent without compacting (a one-exchange conversation). Try `model_context_window` /
  `model_auto_compact_token_limit` in the role file on the live gate.
- **Delegation is opt-in in multi-agent v2:** Codex tells the main model "Do not spawn sub-agents unless the user or
  applicable AGENTS.md/skill instructions explicitly ask for sub-agents, delegation, or parallel agent work". The
  scripted fake cannot show whether connect's AGENTS.md block counts as that explicit ask for a real model. Check
  on the live gate.
- Codex also calls `chatgpt.com/backend-api/...` directly (plugins, `wham` account and settings, analytics, apps MCP)
  with the ChatGPT token; failures there only warn.
