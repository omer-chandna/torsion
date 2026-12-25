# Torsion Agent Memory & Handoff Log

> **Purpose:** Shared state across coding agents and sessions so interrupted work can resume cleanly without
> rediscovering branch history, specs, or open gates.
> **Rule:** Update this file whenever a task finishes, a PR merges, a blocker appears, or work is paused.
> Never add AI co-author trailers to commits.

---

## 1. Repository Conventions & Checks

- **Specs:**
  - Main engine design: `docs/specs/2026-12-12-torsion-design.md`
  - Agent connect design: `docs/specs/2026-12-16-agent-connect-design.md`
  - Qwen4Exp model facts (on `feat/m3-qwen4exp-engine-v2`): `docs/specs/2026-12-18-qwen4exp-facts.md`
- **Workflow (`CONTRIBUTING.md`):**
  - Branch from `main` with prefix `feat/`, `fix/`, `docs/`, or `perf/`.
  - Conventional commits, one concern per commit, **no AI co-author trailers**.
  - Open a PR into `main`, verify CI green on Ubuntu / Windows / macOS, and merge cleanly.
  - PRs touching GPU code must include GPU test results from the author's RTX 4060 machine.
- **Required CPU/CI checks:**
  ```bash
  cargo fmt --all --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  ```

---

## 2. Current Status Snapshot (2026-12-25)

- **State:** M3 is built, reviewed and GPU-tested on the author's RTX 4060 PC on `feat/m3-qwen4exp-engine-v2`, with `main`
  merged in. Its gate is met as changed on 2026-12-25 (see Track B). Waiting for the author: review and merge of PR #13.
  The Agent Connect live gates (C1–C4) are still open.
- **Open PRs:** #13, M3 (`feat/m3-qwen4exp-engine-v2` into `main`): waiting for the author's review and merge.
- **Active unmerged branches on `origin`:**
  - `feat/m3-qwen4exp-engine-v2` — **the M3 to continue from.** Tasks 1–10, review fixes, `main` merged in.
  - `feat/m3-qwen4exp-engine` (HEAD `15f4b57`) — the earlier cloud build of Tasks 6–9, superseded by `-v2`. On the
    author's PC its default placement runs out of pinned memory; its arithmetic is no closer to llama.cpp in any
    systematic way (`docs/perf/2026-12-18-qwen4exp.md`, "Distance from llama.cpp in logits"). Do not build on it.

---

## 3. Track A: Agent Connect (`docs/specs/2026-12-16-agent-connect-design.md`)

| Phase | Scope | Status | PR / Branch | Notes |
| --- | --- | --- | --- | --- |
| **C0** | Protocol spike (OpenCode + Claude Code) | Done | PR #4 (`main`) | Findings in spec §10. |
| **C1** | `torsion connect opencode`, backup/undo, `--status`, `torsion-coder` assets | Code Done; Live Gate Open | PR #4 (`main`) | Live checklist in `docs/perf/2026-12-agent-connect-live-checklist.md`. |
| **C2** | Anthropic Messages front door, SSE streaming, pass-through proxy, `torsion connect claude-code` | Code Done + Deferred Polish Merged; Live Gate Open | PR #5, PR #6 (`main`) | See deferred triage below & live checklist. |
| **C3** | Usage accounting (`usage.jsonl`, streaming frontier meter, `torsion usage`) | Code Done; Live Gate Open | PR #7 (`main`) | Tasks 1–3 merged; Task 4 live gate on author's machine. |
| **C4** | OpenAI Codex CLI (`responses.rs`, `/codex/*` pass-through + usage tap, `torsion connect codex`) | Code Done (Tasks 1–4); C4.0 answered by container sim (spec §11) except real-backend items; Live Gate Open | PR #11 (`main`); fixes on `claude/magical-meitner-9t89cp` | Sim proved native `torsion-coder` routing on ChatGPT + API-key login; `codex_coder.json` is now a real (trimmed) capture. |

### C2 Deferred Review Items (from PR #5)

- **Resolved in PR #6 (`fix/c2-deferred-polish`, merged into `main`):**
  - `guard` now returns Anthropic-shaped 403/415 errors on Messages paths (`/v1/messages`, `/messages`, `*/count_tokens`).
  - Messages routes enforce the 2 MiB limit while reading the body when forwarding is off (no unbounded buffering).
  - `GET /v1/models` upstream merge now has a 5 s timeout (`ServerConfig::models_timeout`) and omits local models on paginated queries (`after_id=` / `before_id=`).
  - Added end-to-end API test posting `tests/fixtures/claude_code_coder.json` through `to_chat`, `check()`, template rendering, and the toy engine.
  - `torsion connect claude-code` now persists `connect.accept_feature_loss = true` only after `store.connect` succeeds, and prints "restart torsion serve so it starts forwarding" only on a first connect.
  - Added optional check for the pre-restart 404 wording to `docs/perf/2026-12-agent-connect-live-checklist.md`.
- **Intentionally left as-is / low-priority:**
  - Startup-scan routing cache (spec §5.3 forbids disk rescans on frontier misses).
  - 2 MiB local limit counting raw JSON base64 images before translation strips them.
  - `guard` requiring `Content-Type: application/json` on POSTs (CSRF defense; Claude Code spike only sent `HEAD /api/hello` and JSON `POST /v1/messages`).
  - `--project` writing the delegation block into `CLAUDE.md` (explicitly required by spec §5.5).
  - `connect` checking shell/project `ANTHROPIC_BASE_URL` or Bedrock/Vertex env vars (only `settings.json` checked today).

### Container Simulation (2026-12-21, spec §11)

Real Claude Code 2.1.354 and Codex CLI 0.179.0 ran through a real `torsion serve` against fake frontier servers and a toy
local model. Proven: frontier → `torsion-coder` subagent → local model → review, on both clients; header pass-through
(OAuth bearer + `anthropic-beta`; ChatGPT JWT + `ChatGPT-Account-ID`; API key); `disallowedTools: Agent`; usage split
local/upstream. Not provable offline (still live-gate items): real vendor backends accepting gateway-forwarded
subscription tokens, Codex spawn payload being plaintext (`encrypted_content`), whether a real Codex model delegates
under multi-agent v2's opt-in rule, Codex compaction for the local model (it no longer learns the window from
`/models`; try `model_context_window` in the role file). Sim harness lived in a session scratchpad (not committed).

### Pending Manual Live Gates (Author's RTX 4060 Machine)

Fill in and commit `docs/perf/2026-12-agent-connect-live-checklist.md`:
1. **C1 (OpenCode):** run the multi-file task with coder connected vs. baseline (`--undo`), confirm frontier output drops ≥ 50% and undo is byte-identical.
2. **C2 (Claude Code):** run on a subscription login; verify `Authorization` pass-through, `disallowedTools: Agent`, `/context` unaffected by `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, compaction behavior, and ≥ 50% frontier output drop.
3. **C3 (`torsion usage`):** compare `torsion usage --since 1h --models` against Claude Code's `/cost` (must match within 1% per model) and verify OpenCode coder attribution (`X-Torsion-Agent: opencode`).
4. **C4 (OpenAI Codex CLI — C4.0 spike + live gate):**
   - C4.0 leftovers the container sim (spec §11) could not answer: against the real ChatGPT backend, confirm the `torsion-coder` task payload (`agent_message` → `encrypted_content`) is plaintext, that a real model delegates under multi-agent v2's opt-in rule, how Codex compacts the local coder (try `model_context_window` / `model_auto_compact_token_limit` in the role file), and any `supports_websockets = false` feature loss.
   - Run `torsion connect codex` (ChatGPT login) and restart `torsion serve`; verify transparent pass-through (`Authorization` + `ChatGPT-Account-ID`), native `torsion-coder` subagent delegation + `/subagents` steering, ≥ 50% frontier output drop in `torsion usage --since 1h --models`, byte-identical `--undo`, and simultaneous coexistence with `claude-code`.

---

## 4. Track B: Engine Milestones (`docs/specs/2026-12-12-torsion-design.md`)

| Milestone | Scope | Status | Branch / PR |
| --- | --- | --- | --- |
| **M0** | Cargo workspace + CMake native lib + 3-OS CI | Done | PR #1 (`main`) |
| **M1** | Hardware detection, catalog, recommend, pull, GGUF parser + hardening | Done | PR #1, PR #2 (`main`) |
| **M2** | Engine ABI, `qwen35/cuda` port, `torsion-server` OpenAI API | Done | PR #2 (`main`) |
| **M2.5 (on M3 branch)** | Exact prompt-reading speedups for `qwen35` (`docs/plans/2026-12-16-prompt-reading.md`) | Done (unmerged) | `feat/m3-qwen4exp-engine-v2` |
| **M3** | `qwen4exp` reference + `qwen4exp/cuda` with VRAM + RAM tiers (`docs/plans/2026-12-18-m3-qwen4exp-engine.md`) | **Done, gate met as changed (unmerged)** | PR #13 (`feat/m3-qwen4exp-engine-v2`) |
| **M4** | SSD tier + 2-layer lookahead | Not started | — |
| **M5** | Hybrid CPU expert compute (AVX-512/AVX2) + autotuner | Not started | — |
| **M6** | Speculative decoding, prefix cache, `k8v4` tiered KV on `qwen4exp`, perf push → **v1.0** | Not started | — |
| **M7 / M8** | Metal backend (Apple Silicon) / Optimized CPU-only engine | Not started | — |

### M3 Detailed Progress (`origin/feat/m3-qwen4exp-engine-v2`)

- **Done:** Tasks 1–10, a whole-branch review and its fixes. Results and measurements:
  `docs/perf/2026-12-18-qwen4exp.md`. GPU suites: `qwen4exp_gpu` and `qwen35_gpu` (commands in `CONTRIBUTING.md`).
- **Gate (changed 2026-12-25, author's decision):** Torsion's logits are no farther from the llama.cpp reference than
  llama.cpp's two farthest configurations are from each other. Torsion is at 0.370, the bound is 0.389
  (`bench/data/qwen4_35b_logits.json`, test `qwen4exp_logits_are_within_llama_cpp_spread`). The same rule replaces the
  64-token match in the v1.0 criteria, for `qwen4exp` only (spec §2).
- **What the gate does not show:** the original gate, 64 equal greedy tokens, holds on 0 of 6 prompts (2, 18, 17, 37, 29
  and 35 tokens). The bound was picked after measuring; the stricter one set before it (0.346, llama.cpp's farthest
  batched configuration) is missed. An offset of about 0.15 RMS from llama.cpp is unexplained.
- **Open issue, seen once (2026-12-25), cause unknown:** in `qwen4exp_placement_does_not_change_bits`, a prefill returned
  `CUDA: out of memory` with the RAM tier pinned up to the driver's refusal (14,651 MiB; the planner's default stops at
  13,906). The panic then unloaded the plugin, and `cuLibraryUnload` spun inside the NVIDIA driver until the process was
  killed. Two reruns and 15 more engine starts, 10 of them pinned to the refusal, did not reproduce it.
- **Speed:** 10.7 tok/s decode at `--ctx 32768` with the default placement (llama.cpp's best is 31.5, the v1.0 target 75).
  About 56% of the time is spent waiting for experts. The GPU link on this PC runs at PCIe 3.0 x4 (3.3 GB/s); the design
  spec assumed 4.0 x8.
- **Lowered context:** the planner may load a smaller context than `--ctx` to fit VRAM. Agent requests (Messages,
  Responses) are then cut to the loaded context, and a prompt that is too long for it gets the "prompt is too long"
  error agents compact on.

---

## 5. Session Action Log

- **2026-12-17:** Merged PR #4 (C0–C1 OpenCode connect) and PR #5 (C2 Claude Code connect) into `main` (`355fa58`).
- **2026-12-18:**
  - `feat/m3-qwen4exp-engine` completed `qwen35` prompt-reading speedups and M3 Tasks 1–5 (`4621ccd`, CI green).
  - `claude/magical-meitner-9t89cp` added C3 usage accounting plan (`ebd94a5`, `docs/plans/2026-12-18-c3-usage.md`).
- **2026-12-21:**
  - Merged PR #6 (`fix/c2-deferred-polish`): resolved high-value C2 deferred review items and added `AGENT_MEMORY.md`.
  - Merged PR #7 (`feat/c3-usage`): implemented Agent Connect C3 (`usage.rs`, frontier streaming meter, `torsion usage`).
  - Built M3 `qwen4exp/cuda` online on `feat/m3-qwen4exp-engine` (`c2de069`..`15f4b57`): CPU scalar reference + Python PLE hash check, full CUDA engine + plugin wiring, `check_ops.cu`, `qwen4exp_gpu.rs`, and catalog KV bytes fix; verified all 4 CI jobs green including CUDA 12.8.1 compile (`cuda-compile`). Left unmerged (no open PR) pending RTX 4060 GPU test run.
  - Built Agent Connect C4 (OpenAI Codex CLI) Tasks 1–4 on `feat/c4-connect-codex`: OpenAI Responses API front door (non-streaming + streaming SSE with keepalives), `/codex/*` pass-through proxy + model merge + Responses `UsageTap` (`Agent::Codex`), `torsion connect codex` with comment-preserving `toml_edit`, backup/undo, `--api-key`, `--project`, `connect.codex_upstream`, and `torsion serve`/`usage` wiring. Synthetic fixture `tests/fixtures/codex_coder.json` in place pending C4.0 protocol spike on PC.
  - Next up on PC remote session: run M3 GPU tests (`check_ops`, `qwen4exp_gpu`, `llama_match.py`, perf logging), C4.0 Codex protocol spike, and manual live gates for Agent Connect C1–C4.
- **2026-12-24:**
  - Compared the two M3 builds on the author's PC, pushed the PC build as `feat/m3-qwen4exp-engine-v2`, and merged `main`
    into it (conflicts in `serve.rs`, `lib.rs`, `model.rs`).
  - Checked the merge on the PC: `qwen35_gpu` 18/18, `qwen4exp_gpu` 13/13, and Qwen4 through `torsion serve` on
    `/v1/messages`, `/v1/responses` and `/v1/chat/completions`. At `--ctx 262144` the planner loads 65536 tokens.
    The runtime suite's `decode_speed_close_to_qck` is borderline with desktop apps on the GPU: it failed once, then
    passed alone at 141.8 tok/s against a floor of 141.6. The merge changed no engine or runtime code.
  - Opened PR #13 for M3.
  - Measured all seven llama.cpp configurations against each other in logits, and let `qwen4exp`'s prefill continue from
    the committed end. `qwen35_gpu` 18/18, `qwen4exp_gpu` 14/14.
- **2026-12-25:**
  - The author set the M3 gate to logit distance with a bound of 0.389. Replaced the 64-token floor tests with the gate
    test and updated the spec, plan and perf log. The gate passes at 0.3698.
  - `qwen4exp_gpu`: 12 of 13 passed first time; `qwen4exp_placement_does_not_change_bits` failed once, then passed twice
    (see the open issue in Track B).
