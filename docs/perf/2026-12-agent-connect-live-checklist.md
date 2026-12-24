# Agent connect: live checklist (author's machine)

For the live gates of `docs/specs/2026-12-16-agent-connect-design.md` (C1: OpenCode; C2: Claude Code). Fill in the
blanks and commit this file with the results. Machine: RTX 4060 8 GB, Ryzen 5 7600X, 32 GB DDR5, 980 PRO.

## Common setup

- Torsion build (commit): ______
- Coder model (`torsion models` name): ______ (until `qwen4exp` lands: the `qwen35` 9B model)
- Server: `torsion config set serve.ctx 81920` and `torsion config set serve.kv kv8` once (80K fits the 8 GB card
  with the 8-bit KV cache, as measured in qwen-coder-kernel), then `torsion serve`; `torsion connect` reads the same
  values. The context must stay well above the coder's fixed prefix: ~4K tokens in OpenCode, ~7K in Claude Code.

### The task

Use the same task in every run, in a scratch copy of a real repository (reset with `git checkout . && git clean -fd`
between runs):

> Add a `--json` flag to `torsion connect --status` that prints the connections as a JSON array of objects with
> keys `agent`, `scope`, `model`, `port`, `ctx`, `server`. Add a CLI test for it.

(Or any multi-file change of similar size; write the chosen task here: ______)

### What to record per run

| | Delegated to torsion-coder? (how many times) | Coder tasks ran one at a time? | Frontier read the diff before "done"? | Sent back? (rounds) | Tests pass at the end? | Frontier output tokens | Frontier input tokens | Wall time | Notes |
|---|---|---|---|---|---|---|---|---|---|
| OpenCode, coder connected | | | | | | | | | |
| OpenCode, baseline (`--undo`) | — | — | — | — | | | | | |
| Claude Code, coder connected | | | | | | | | | |
| Claude Code, baseline (`--undo`) | — | — | — | — | | | | | |
| Codex, coder connected | | | | | | | | | |
| Codex, baseline (`--undo`) | — | — | — | — | | | | | |

Pass (spec section 2): frontier output tokens with the coder connected ≤ half of the baseline's, the frontier model
delegated and reviewed, and the tests pass.

## C1: OpenCode

1. `torsion serve` running; `torsion connect opencode` (note what it printed): ______
2. Start OpenCode with the primary agent on your frontier model; run the task. Token counts: OpenCode's session
   usage display.
3. `torsion connect opencode --undo`; check `~/.config/opencode` is back as before (`git diff` if you keep it in
   git, else by eye): ______
4. Baseline run of the same task.

## C2: Claude Code (after the C2 plan lands)

1. `torsion connect claude-code` on your subscription login; note any feature warning: ______
2. Restart `torsion serve` (it decides at start whether to forward; if `torsion serve` was already running before
   step 1, first confirm Claude Code surfaces Torsion's "restart `torsion serve`" 404 clearly, then restart it; its
   first line should end with `forwarding other models to https://api.anthropic.com`): ______
3. Claude Code works as usual for a plain question (no coder): ______
   In the same session, `/context` must still show the main model's full context window, not `--ctx`: if
   `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (set by connect) also limits the main conversation, record it here and remove
   that setting from connect: ______
4. Ask the coder to list its tools (or check `/agents`): `Agent` must not be among them (`disallowedTools`): ______
5. The task. Token counts: `/cost` or `/status`, and `torsion usage` once C3 lands.
6. Over a long coder task, does the coder compact before hitting `--ctx` (with `CLAUDE_CODE_MAX_CONTEXT_TOKENS` set
   by connect)? ______
7. `torsion connect claude-code --undo`, restart `torsion serve`, then the baseline run.

## C3: Usage accounting

1. After a Claude Code session with the coder connected, run `torsion usage --since 1h --models` and compare each
   frontier model's `FRONTIER OUT`, `FRONTIER IN` (`input + cache_write`) and `FRONTIER CACHED` (`cache_read`)
   against Claude Code's `/cost` (gate: within 1% per model and count): ______
2. Confirm the coder's work shows under `LOCAL OUT` / `LOCAL IN` / `LOCAL CACHED` for `claude-code`: ______
3. Run `torsion connect opencode` (to write `X-Torsion-Agent: opencode`), run a quick OpenCode coder turn, and
   confirm `torsion usage --since 1h` attributes it to `opencode` (not `other`) with `-` in the frontier columns:
   ______

## C4: OpenAI Codex CLI

1. **C4.0 protocol spike:** capture a real `torsion-coder` request payload (ChatGPT subscription login + `--api-key`
   mode), replace synthetic `crates/torsion-server/tests/fixtures/codex_coder.json`, confirm tool schemas (`function`
   vs `custom` `apply_patch`), `GET /codex/models` shape, compaction error wording, and any features disabled by
   `supports_websockets = false`; record findings in `docs/specs/2026-12-16-agent-connect-design.md` §10: ______
2. Run `torsion connect codex` with existing ChatGPT subscription login and restart `torsion serve`; confirm parent
   frontier turns forward transparently (`Authorization` + `ChatGPT-Account-ID` intact, zero buffering): ______
3. Run the multi-file task in Codex: confirm Codex spawns native `torsion-coder`, `torsion-coder` edits files and
   runs tests using Codex's tools/sandbox, and parent reviews the diff: ______
4. Confirm `/subagents` shows the running `torsion-coder` thread and mid-turn steering works natively: ______
5. Compare frontier output tokens against a baseline run with `torsion connect codex --undo`: confirm ≥ 50%
   frontier output reduction in `torsion usage --since 1h --models` and agreement with Codex's usage display: ______
6. Confirm `torsion connect codex --undo` restores `~/.codex/config.toml` and `~/.codex/AGENTS.md` byte-identically
   and removes `~/.codex/agents/torsion-coder.toml`: ______
7. Confirm connecting both `claude-code` and `codex` to one `torsion serve` works simultaneously without interference:
   ______

## Anything that broke

______
