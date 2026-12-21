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

- **Open PRs:** none (keep empty when handing off).
- **Active unmerged branches on `origin`:**
  - `feat/m3-qwen4exp-engine` (HEAD `4621ccd`, CI green) — Engine Milestone M3, paused after Task 5 (needs CUDA/GPU machine for Tasks 6–10).
  - `claude/magical-meitner-9t89cp` (HEAD `ebd94a5`) — Superseded; its 2 C3 plan commits (`100a438`, `ebd94a5`) were cherry-picked and landed in `main` with C3 (`feat/c3-usage`).

---

## 3. Track A: Agent Connect (`docs/specs/2026-12-16-agent-connect-design.md`)

| Phase | Scope | Status | PR / Branch | Notes |
| --- | --- | --- | --- | --- |
| **C0** | Protocol spike (OpenCode + Claude Code) | Done | PR #4 (`main`) | Findings in spec §10. |
| **C1** | `torsion connect opencode`, backup/undo, `--status`, `torsion-coder` assets | Code Done; Live Gate Open | PR #4 (`main`) | Live checklist in `docs/perf/2026-12-agent-connect-live-checklist.md`. |
| **C2** | Anthropic Messages front door, SSE streaming, pass-through proxy, `torsion connect claude-code` | Code Done + Deferred Polish Merged; Live Gate Open | PR #5, PR #6 (`main`) | See deferred triage below & live checklist. |
| **C3** | Usage accounting (`usage.jsonl`, streaming frontier meter, `torsion usage`) | Code Done; Live Gate Open | PR #7 (`main`) | Tasks 1–3 merged; Task 4 live gate on author's machine. |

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

### Pending Manual Live Gates (Author's RTX 4060 Machine)

Fill in and commit `docs/perf/2026-12-agent-connect-live-checklist.md`:
1. **C1 (OpenCode):** run the multi-file task with coder connected vs. baseline (`--undo`), confirm frontier output drops ≥ 50% and undo is byte-identical.
2. **C2 (Claude Code):** run on a subscription login; verify `Authorization` pass-through, `disallowedTools: Agent`, `/context` unaffected by `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, compaction behavior, and ≥ 50% frontier output drop.
3. **C3 (`torsion usage`):** compare `torsion usage --since 1h --models` against Claude Code's `/cost` (must match within 1% per model) and verify OpenCode coder attribution (`X-Torsion-Agent: opencode`).

---

## 4. Track B: Engine Milestones (`docs/specs/2026-12-12-torsion-design.md`)

| Milestone | Scope | Status | Branch / PR |
| --- | --- | --- | --- |
| **M0** | Cargo workspace + CMake native lib + 3-OS CI | Done | PR #1 (`main`) |
| **M1** | Hardware detection, catalog, recommend, pull, GGUF parser + hardening | Done | PR #1, PR #2 (`main`) |
| **M2** | Engine ABI, `qwen35/cuda` port, `torsion-server` OpenAI API | Done | PR #2 (`main`) |
| **M2.5 (on M3 branch)** | Exact prompt-reading speedups for `qwen35` (`docs/plans/2026-12-16-prompt-reading.md`) | Done (unmerged) | `feat/m3-qwen4exp-engine` |
| **M3** | `qwen4exp` reference + `qwen4exp/cuda` with VRAM + RAM tiers (`docs/plans/2026-12-18-m3-qwen4exp-engine.md`) | **Paused at Task 6/10** | `feat/m3-qwen4exp-engine` (`4621ccd`) |
| **M4** | SSD tier + 2-layer lookahead | Not started | — |
| **M5** | Hybrid CPU expert compute (AVX-512/AVX2) + autotuner | Not started | — |
| **M6** | Speculative decoding, prefix cache, `k8v4` tiered KV on `qwen4exp`, perf push → **v1.0** | Not started | — |
| **M7 / M8** | Metal backend (Apple Silicon) / Optimized CPU-only engine | Not started | — |

### M3 Detailed Progress (`origin/feat/m3-qwen4exp-engine`, HEAD `4621ccd`)

- **Completed (CI green):**
  - [x] Task 1: Frozen `llama.cpp` b13259 greedy reference (`bench/data/qwen4_35b_reference.json`, config C).
  - [x] Task 2: `qwen4` pre-tokenizer (`ignore_merges = true`) and Qwen4 chat template.
  - [x] Task 3: CUDA `Q5_K`, `IQ4_XS`, `IQ4_NL`, `BF16`, `F32` GEMV and dequant + bitcheck harness.
  - [x] Task 4: Engine ABI v3 (placement, host I/O reads, expert stats, greedy-only engines).
  - [x] Task 5: `torsion-plan` placement planner (`crates/torsion-plan`, `--ram-budget`, `memory.ram_safety_gb`).
- **Remaining (requires NVIDIA GPU + CUDA 12.8+ & `TORSION_QWEN4_GGUF` for verification):**
  - [ ] Task 6: `qwen4exp` engine skeleton (two-shard loader, hyper-connections, GDN, gated attention, `qwen4exp_ref`, `check_ops.cu`).
  - [ ] Task 7: Layer-1 n-gram embedding (PLE) + `bench/ple_hash_ref.py`.
  - [ ] Task 8: MoE router, VRAM slot cache, pinned RAM tier, file-tier reads, `expert_stats`.
  - [ ] Task 9: QSA sparse attention indexer.
  - [ ] Task 10: CLI `serve`/`bench` integration, 6/6 `llama.cpp` greedy gate, perf log, PR into `main`.

---

## 5. Session Action Log

- **2026-12-17:** Merged PR #4 (C0–C1 OpenCode connect) and PR #5 (C2 Claude Code connect) into `main` (`355fa58`).
- **2026-12-18:**
  - `feat/m3-qwen4exp-engine` completed `qwen35` prompt-reading speedups and M3 Tasks 1–5 (`4621ccd`, CI green).
  - `claude/magical-meitner-9t89cp` added C3 usage accounting plan (`ebd94a5`, `docs/plans/2026-12-18-c3-usage.md`).
- **2026-12-21:**
  - Merged PR #6 (`fix/c2-deferred-polish`): resolved high-value C2 deferred review items and added `AGENT_MEMORY.md`.
  - Implemented Agent Connect C3 (`feat/c3-usage`, PR #7):
    - Task 1: `usage.rs` JSONL writer thread + local token logging with agent attribution (`X-Torsion-Agent` / `User-Agent`).
    - Task 2: Non-blocking streaming frontier usage tap in `proxy.rs` with gzip/deflate/brotli side-copy decompression and `Content-Length` completion tracking.
    - Task 3: `torsion usage` CLI (`--since`, `--models`, `--json`), `X-Torsion-Agent: opencode` in `connect opencode`, `serve` wiring, README/spec/checklist updates.
  - Next up: run manual live gates (C1, C2, C3) on the RTX 4060 machine, and resume Engine M3 Task 6 on `feat/m3-qwen4exp-engine` on a CUDA-capable machine.
