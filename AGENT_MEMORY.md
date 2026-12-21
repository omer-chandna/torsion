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
  - Qwen4Exp model facts (on `feat/m3-qwen4exp-engine`): `docs/specs/2026-12-18-qwen4exp-facts.md`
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

## 2. Current Status Snapshot (2026-12-21)

- **State:** **WAITING FOR PC REMOTE SESSION (RTX 4060)** — All cloud/CPU-only work for Agent Connect (C0–C4) and Engine M3 (`feat/m3-qwen4exp-engine`) is complete and CI-green. Resume on the author's RTX 4060 PC to run the M3 GPU parity/gate tests, C4.0 Codex protocol spike, and C1–C4 live gates.
- **Open PRs:** none (keep empty when handing off).
- **Active unmerged branches on `origin`:**
  - `feat/m3-qwen4exp-engine` (HEAD `15f4b57`, CI green including `cuda-compile` on CUDA 12.8.1) — Engine Milestone M3 Tasks 1–9 + Task 10 catalog/tests are implemented and CUDA-compiled; waiting for RTX 4060 PC session for GPU parity (`check_ops.cu`), `qwen4exp_gpu`, 6/6 `llama.cpp` greedy gate, and perf logging (Task 10).
  - `claude/magical-meitner-9t89cp` — Real-client simulation of Claude Code 2.1.354 and Codex CLI 0.179.0 through `torsion serve` (spec §11) and three server fixes it found: mid-conversation `system`/`developer` messages (`71dd314`), Codex `agent_message` task items, ChatGPT `/codex/models` catalog pass-through + real `codex_coder.json` fixture (`e4d874f`). Not yet a PR.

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
| **M2.5 (on M3 branch)** | Exact prompt-reading speedups for `qwen35` (`docs/plans/2026-12-16-prompt-reading.md`) | Done (unmerged) | `feat/m3-qwen4exp-engine` |
| **M3** | `qwen4exp` reference + `qwen4exp/cuda` with VRAM + RAM tiers (`docs/plans/2026-12-18-m3-qwen4exp-engine.md`) | **Code Done & CI CUDA-Compiled; GPU Verification Pending** | `feat/m3-qwen4exp-engine` (`15f4b57`) |
| **M4** | SSD tier + 2-layer lookahead | Not started | — |
| **M5** | Hybrid CPU expert compute (AVX-512/AVX2) + autotuner | Not started | — |
| **M6** | Speculative decoding, prefix cache, `k8v4` tiered KV on `qwen4exp`, perf push → **v1.0** | Not started | — |
| **M7 / M8** | Metal backend (Apple Silicon) / Optimized CPU-only engine | Not started | — |

### M3 Detailed Progress (`origin/feat/m3-qwen4exp-engine`, HEAD `15f4b57`)

- **Completed & CI Green (`ubuntu`, `macos`, `windows`, `cuda-compile` on CUDA 12.8.1):**
  - [x] Task 1: Frozen `llama.cpp` b13259 greedy reference (`bench/data/qwen4_35b_reference.json`, config C).
  - [x] Task 2: `qwen4` pre-tokenizer (`ignore_merges = true`) and Qwen4 chat template.
  - [x] Task 3: CUDA `Q5_K`, `IQ4_XS`, `IQ4_NL`, `BF16`, `F32` GEMV and dequant + bitcheck harness.
  - [x] Task 4: Engine ABI v3 (placement, host I/O reads, expert stats, greedy-only engines).
  - [x] Task 5: `torsion-plan` placement planner (`crates/torsion-plan`, `--ram-budget`, `memory.ram_safety_gb`).
  - [x] Task 6–9 code (`c2de069`, `f3c9d5f`, `9bb0b39`, `a738455`, `8712093`, `15f4b57`):
    - Scalar CPU reference (`native/core/ref/qwen4exp_ref.{h,cpp}`), independent Python PLE hash port (`bench/ple_hash_ref.py`), and CPU self-test (`native/tools/qwen4exp_check/test_ref_cpu.cpp`, verified 0 mismatches across 1,627 tokens).
    - Full `qwen4exp/cuda` engine (`native/engines/qwen4exp/{qwen4exp_kernels.cuh,qwen4exp_cuda.cu}`) wired into `native/cuda/plugin.cu` and `native/CMakeLists.txt`: two-shard GGUF loader, 4-stream hyper-connections, layer-1 PLE via `torsion_host_io`, 30 GDN layers (`[beta|alpha]`, sigmoid gate), 10 QSA layers with exact 4-token pooled fp16 indexer + deterministic bitonic top-512 block selection + dense/sparse GQA-8 attention, and MoE with global VRAM slot cache (LFU + aging), chunked pinned RAM tier (graceful `TORSION_ERR_OOM`), and file-tier reads.
    - GPU op parity harness (`native/tools/qwen4exp_check/check_ops.cu`), full `qwen4exp_gpu` Rust test suite (`crates/torsion-sys/tests/qwen4exp_gpu.rs`), `CONTRIBUTING.md` docs, and `crates/torsion-catalog/catalog.toml` `kv_bytes_per_token_fp16 = 28160` (facts §4).
- **Remaining on Author's RTX 4060 PC (checkout `feat/m3-qwen4exp-engine`):**
  1. Run GPU op parity harness (`check_ops.cu`):
     ```bash
     nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda -I native/core/ref -I native/engines/qwen4exp -o check_ops native/tools/qwen4exp_check/check_ops.cu native/core/ref/qwen4exp_ref.cpp && ./check_ops
     ```
  2. Run the `qwen4exp_gpu` suite (with `TORSION_QWEN4_GGUF` set to shard 1 of `UD-Q4_K_M`):
     ```bash
     cargo test --release --features cuda -p torsion-sys --test qwen4exp_gpu -- --ignored --test-threads=1
     ```
  3. Re-verify `qwen35_gpu` bits are unchanged:
     ```bash
     cargo test --release --features cuda -p torsion-sys --test qwen35_gpu -- --ignored --test-threads=1
     ```
  4. Run `bench/llama_match.py --reference bench/data/qwen4_35b_reference.json` against `torsion serve` (6/6 greedy gate), pin Torsion's `logits_sha256` / `prefill_logits_sha256`, log RTX 4060 perf metrics into `docs/perf/2026-12-18-qwen4exp.md`, rebase onto `main`, and open the M3 PR with GPU results pasted in the description.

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
