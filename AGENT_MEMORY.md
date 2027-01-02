# Hyperburn Agent Memory & Handoff Log

> **Purpose:** Shared state across coding agents and sessions so interrupted work can resume cleanly without
> rediscovering branch history, specs, or open gates.
> **Rule:** Update this file whenever a task finishes, a PR merges, a blocker appears, or work is paused.
> Never add AI co-author trailers to commits.

---

## 1. Repository Conventions & Checks

- **Specs:**
  - Main engine design: `docs/specs/2026-12-12-hyperburn-design.md`
  - Agent connect design: `docs/specs/2026-12-16-agent-connect-design.md`
  - Qwen4Exp model facts: `docs/specs/2026-12-18-qwen4exp-facts.md`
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

## 2. Current Status Snapshot (2027-01-02, M6 + Hyperburn Rename + C5 Merged, Engine Speed Round 2 Under Way)

- **Engine speed, round 2** (plan `docs/plans/2026-12-30-engine-speed-round-2.md`, results
  `docs/perf/2026-12-30-engine-speed-round-2.md`): phase A is in `main` (PR #25, `6701e17`, and
  PR #26, `718c4f7`). `coding` 67.5 -> 72.2 tok/s, with sampling 60.5 -> 66.9, at 256K 56.9 -> 68.7, the
  next turn after a reply 834 -> 391 ms. Phase B: the prompt work is in
  `main` (PR #27, `51b25e7`): 6,144 tokens 5.95 -> 4.41 s, 750 tokens 1.00 -> 0.87 s, 260,000 tokens 356 -> 216 s.
- **Next:** Task 8 (tiered `kv8` at 256K measurement), Phase C (measurement only), final benchmarks (D1), clean-up (D2),
  and a new speed review + throwaway spike. Tasks 6 and 7 (conversations kept in RAM via `serve.keep_ram` and opt-in SSD
  persistence via `serve.keep_ssd` + `hyperburn conversations`) are complete on `feat/keep-conversations`.
- **State:** M6 (PR #15, `b292970`), `perf/v1-targets` (PR #16, `86d1526`), Hyperburn rename (PR #17, `ed21735`),
  docs rename (PR #18, `c3f18ff`), Claude Code Remote Control warning + C5 plan (PR #19, `84fb153`), `hyperburn service`
  background login daemon (PR #20, `8385d82`), `perf/m6-finish` (PR #21, `78b566d`), C5.0 orchestrator spike findings
  (PR #22, `cd76bdf`), and C5.1/C5.3/C5.4 (`/v1/chat/completions` keepalives + `t3code`/`orca` usage + `hyperburn
  connect t3code` + `hyperburn connect orca`, PR #23, `6293c2a`) are all merged into `main`. Release dry-run
  `52602956471` passed 3/3 on `main` (Linux x64 `.tar.gz`, Windows x64 `.zip`, `SHA256SUMS.txt` with `hyperburn` /
  `hyperburn_cuda` and bundled cuBLAS). Automatic legacy fallbacks remain active for `~/.torsion` /
  `%APPDATA%\torsion` / `%LOCALAPPDATA%\torsion`, `TORSION_*` env vars, legacy `torsion/models` discovery, and
  `X-Torsion-Agent`.
- **CI hygiene:** `.github/workflows/ci.yml` scopes `push` to `main` plus `pull_request` with `concurrency`
  (`cancel-in-progress: true`) and marks `macos-latest` `continue-on-error` so GitHub arm64 runner capacity outages
  do not block PR checks.
- **Before M6:** M5 and M4 were merged into `main` (PR #14, 2026-12-26); results in `docs/perf/2026-12-25-hybrid-experts.md`.
  The interactive Agent Connect live gates (C1–C5) are still open for the author's real-account test pass.
- **Open PRs:** none (pending only `docs/update-handoff-docs` if unmerged).
- **Name:** Hyperburn (formerly Torsion; GitHub repo `omer-chandna/hyperburn`). All code, CLI, C ABI, workflows,
  `README.md`, `CONTRIBUTING.md`, and `docs/` now use Hyperburn.
- **Superseded branch on `origin`:** `feat/m3-qwen4exp-engine` (HEAD `15f4b57`), an earlier cloud build of M3's Tasks
  6–9. Do not build on it.

---

## 3. Track A: Agent Connect (`docs/specs/2026-12-16-agent-connect-design.md`)

| Phase | Scope | Status | PR / Branch | Notes |
| --- | --- | --- | --- | --- |
| **C0** | Protocol spike (OpenCode + Claude Code) | Done | PR #4 (`main`) | Findings in spec §10. |
| **C1** | `hyperburn connect opencode`, backup/undo, `--status`, `hyperburn-coder` assets | Code Done; Live Gate Open | PR #4 (`main`) | Live checklist in `docs/perf/2026-12-agent-connect-live-checklist.md`. |
| **C2** | Anthropic Messages front door, SSE streaming, pass-through proxy, `hyperburn connect claude-code` | Code Done + Deferred Polish Merged; Live Gate Open | PR #5, PR #6 (`main`) | See deferred triage below & live checklist. |
| **C3** | Usage accounting (`usage.jsonl`, streaming frontier meter, `hyperburn usage`) | Code Done; Live Gate Open | PR #7 (`main`) | Tasks 1–3 merged; Task 4 live gate on author's machine. |
| **C4** | OpenAI Codex CLI (`responses.rs`, `/codex/*` pass-through + usage tap, `hyperburn connect codex`) | Code Done (Tasks 1–4); C4.0 answered by container sim (spec §11) except real-backend items; Live Gate Open | PR #11 (`main`); fixes on `claude/magical-meitner-9t89cp` | Sim proved native `hyperburn-coder` routing on ChatGPT + API-key login; `codex_coder.json` is now a real (trimmed) capture. |
| **C5.0** | Orchestrator spike (`pingdotgg/t3code` v0.1.18, `stablyai/orca` v1.4.214, live `opencode v2.3.2` ACP + GPU) | Done | PR #22 (`main`, `cd76bdf`) | Findings in spec §12; updated C5 plan locked. |
| **C5.1** | `/v1/chat/completions` queued SSE keepalives + late-error frames; `Agent::T3Code` / `Agent::Orca` attribution | Done | PR #23 (`main`, `6293c2a`) | Explicit `X-Hyperburn-Agent` overrides `User-Agent` on Chat & Responses; `hyperburn usage` displays `t3code` and `orca`. |
| **C5.2** | `hyperburn service` user-level loopback login daemon (Windows, Linux, macOS) + `serve.idle_timeout` + Unix `SIGTERM` | Done | PR #20 (`main`, `8385d82`) | Verified with workspace tests + live CUDA Windows 11 Task Scheduler RTX 4060 smoke test. |
| **C5.3** | `hyperburn connect t3code` (Mode A direct frontier + isolated `providerInstances.hyperburn` OpenCode worker + `delegate_task` block) | Code Done + Live RTX 4060 Verified; Interactive T3 Connect Gate Open | PR #23 (`main`, `6293c2a`) | Isolated `profiles/t3code/` locked via `enabled_providers: ["hyperburn"]`; live `opencode v2.3.2` tool call + `t3code` usage + byte-identical `--undo` verified on RTX 4060. |
| **C5.4** | `hyperburn connect orca` (isolated `profiles/orca/opencode/` + optional `--claude-profile` + `customAcpAgents`/`customCliAgents` snippets) | Code Done + Live RTX 4060 Verified; Interactive Orca UI/Mobile Gate Open | PR #23 (`main`, `6293c2a`) | Zero direct Orca SQLite mutation; live `opencode v2.3.2 acp` + `orca` usage + `--claude-profile` toggle on/off verified. |

### C2 Deferred Review Items (from PR #5)

- **Resolved in PR #6 (`fix/c2-deferred-polish`, merged into `main`):**
  - `guard` now returns Anthropic-shaped 403/415 errors on Messages paths (`/v1/messages`, `/messages`, `*/count_tokens`).
  - Messages routes enforce the 2 MiB limit while reading the body when forwarding is off (no unbounded buffering).
  - `GET /v1/models` upstream merge now has a 5 s timeout (`ServerConfig::models_timeout`) and omits local models on paginated queries (`after_id=` / `before_id=`).
  - Added end-to-end API test posting `tests/fixtures/claude_code_coder.json` through `to_chat`, `check()`, template rendering, and the toy engine.
  - `hyperburn connect claude-code` now persists `connect.accept_feature_loss = true` only after `store.connect` succeeds, and prints "restart hyperburn serve so it starts forwarding" only on a first connect.
  - Added optional check for the pre-restart 404 wording to `docs/perf/2026-12-agent-connect-live-checklist.md`.
- **Intentionally left as-is / low-priority:**
  - Startup-scan routing cache (spec §5.3 forbids disk rescans on frontier misses).
  - 2 MiB local limit counting raw JSON base64 images before translation strips them.
  - `guard` requiring `Content-Type: application/json` on POSTs (CSRF defense; Claude Code spike only sent `HEAD /api/hello` and JSON `POST /v1/messages`).
  - `--project` writing the delegation block into `CLAUDE.md` (explicitly required by spec §5.5).
  - `connect` checking shell/project `ANTHROPIC_BASE_URL` or Bedrock/Vertex env vars (only `settings.json` checked today).

### Container Simulation (2026-12-21, spec §11)

Real Claude Code 2.1.354 and Codex CLI 0.179.0 ran through a real `hyperburn serve` against fake frontier servers and a toy
local model. Proven: frontier → `hyperburn-coder` subagent → local model → review, on both clients; header pass-through
(OAuth bearer + `anthropic-beta`; ChatGPT JWT + `ChatGPT-Account-ID`; API key); `disallowedTools: Agent`; usage split
local/upstream. Not provable offline (still live-gate items): real vendor backends accepting gateway-forwarded
subscription tokens, Codex spawn payload being plaintext (`encrypted_content`), whether a real Codex model delegates
under multi-agent v2's opt-in rule, Codex compaction for the local model (it no longer learns the window from
`/models`; try `model_context_window` in the role file). Sim harness lived in a session scratchpad (not committed).

### Pending Manual Live Gates (Author's RTX 4060 Machine)

Fill in and commit `docs/perf/2026-12-agent-connect-live-checklist.md`:
1. **C1 (OpenCode):** run the multi-file task with coder connected vs. baseline (`--undo`), confirm frontier output drops ≥ 50% and undo is byte-identical.
2. **C2 (Claude Code):** run on a subscription login; verify `Authorization` pass-through, `disallowedTools: Agent`, `/context` unaffected by `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, compaction behavior, and ≥ 50% frontier output drop.
3. **C3 (`hyperburn usage`):** compare `hyperburn usage --since 1h --models` against Claude Code's `/cost` (must match within 1% per model) and verify OpenCode coder attribution (`X-Hyperburn-Agent: opencode`).
4. **C4 (OpenAI Codex CLI — C4.0 spike + live gate):**
   - C4.0 leftovers the container sim (spec §11) could not answer: against the real ChatGPT backend, confirm the `hyperburn-coder` task payload (`agent_message` → `encrypted_content`) is plaintext, that a real model delegates under multi-agent v2's opt-in rule, how Codex compacts the local coder (try `model_context_window` / `model_auto_compact_token_limit` in the role file), and any `supports_websockets = false` feature loss.
   - Run `hyperburn connect codex` (ChatGPT login) and restart `hyperburn serve`; verify transparent pass-through (`Authorization` + `ChatGPT-Account-ID`), native `hyperburn-coder` subagent delegation + `/subagents` steering, ≥ 50% frontier output drop in `hyperburn usage --since 1h --models`, byte-identical `--undo`, and simultaneous coexistence with `claude-code`.
5. **C5 (T3 Code & Orca + `hyperburn service` interactive remote gates):**
   - Install the login service (`hyperburn service install --ctx 32K --idle-timeout 15m`), confirm `hyperburn service status` + `hyperburn connect --status` show `up`, and confirm idle VRAM unload/reload works across a remote break.
   - **T3 Code:** run `hyperburn connect t3code`; in T3 Code (desktop + phone via `T3 Connect`), confirm a direct unproxied Claude Code / Codex thread delegates via `delegate_task` (`isolation: "shared"`, `mode: "async"`) to `providerInstances.hyperburn`, reviews `git diff`, logs under `t3code` in `hyperburn usage`, and keeps standalone CLI `claude remote-control` unaffected.
   - **Orca:** run `hyperburn connect orca` (and optionally `--claude-profile`), add the printed `customAcpAgents` (and/or `customCliAgents`) entry in Orca Settings, verify remote desktop/mobile steering + `orca orchestration worker-start` against `hyperburn service`, and confirm local tokens log under `orca` in `hyperburn usage`.

---

## 4. Track B: Engine Milestones (`docs/specs/2026-12-12-hyperburn-design.md`)

| Milestone | Scope | Status | Branch / PR |
| --- | --- | --- | --- |
| **M0** | Cargo workspace + CMake native lib + 3-OS CI | Done | PR #1 (`main`) |
| **M1** | Hardware detection, catalog, recommend, pull, GGUF parser + hardening | Done | PR #1, PR #2 (`main`) |
| **M2** | Engine ABI, `qwen35/cuda` port, `hyperburn-server` OpenAI API | Done | PR #2 (`main`) |
| **M2.5 (on M3 branch)** | Exact prompt-reading speedups for `qwen35` (`docs/plans/2026-12-16-prompt-reading.md`) | Done | PR #13 (`main`) |
| **M3** | `qwen4exp` reference + `qwen4exp/cuda` with VRAM + RAM tiers (`docs/plans/2026-12-18-m3-qwen4exp-engine.md`) | **Done, gate met as changed** | PR #13 (`main`) |
| **M4** | SSD tier + 2-layer lookahead (after M5) | Done | PR #14 (`main`) |
| **M5** | Hybrid CPU expert compute (AVX-512/AVX2) + autotuner | Done | PR #14 (`main`) |
| **M6** | Speculative decoding, prefix cache, compressed + tiered KV, sampling (ABI 5), release workflow, `/hyperburn/stats`, perf push | Done (`docs/perf/2026-12-26-m6.md` §6–§8) | PR #15, PR #16, PR #21 (`main`) |
| **M7** | Metal backend (Apple Silicon) | Deferred / dropped (no Mac hardware to test) | — |
| **M8** | Optimized CPU-only engine | Dropped (author decision 2026-12-29) | — |

### M3 Detailed Progress (`origin/feat/m3-qwen4exp-engine-v2`)

- **Done:** Tasks 1–10, a whole-branch review and its fixes. Results and measurements:
  `docs/perf/2026-12-18-qwen4exp.md`. GPU suites: `qwen4exp_gpu` and `qwen35_gpu` (commands in `CONTRIBUTING.md`).
- **Gate (changed 2026-12-25, author's decision):** Hyperburn's logits are no farther from the llama.cpp reference than
  llama.cpp's two farthest configurations are from each other. Hyperburn was at 0.370 at M3 and is at 0.366 since M5; the
  bound is 0.389 (`bench/data/qwen4_35b_logits.json`, test `qwen4exp_logits_are_within_llama_cpp_spread`). The same rule replaces the
  64-token match in the v1.0 criteria, for `qwen4exp` only (spec §2).
- **What the gate does not show:** the original gate, 64 equal greedy tokens, held on 0 of 6 prompts at M3 (2, 18, 17, 37, 29
  and 35 tokens). The bound was picked after measuring; the stricter one set before it (0.346, llama.cpp's farthest
  batched configuration) is missed. An offset of about 0.15 RMS from llama.cpp is unexplained.
- **Open issue, seen once (2026-12-25), cause unknown:** in `qwen4exp_placement_does_not_change_bits`, a prefill returned
  `CUDA: out of memory` with the RAM tier pinned up to the driver's refusal (14,651 MiB; the planner's default stops at
  13,906). The panic then unloaded the plugin, and `cuLibraryUnload` spun inside the NVIDIA driver until the process was
  killed. Two reruns and 15 more engine starts, 10 of them pinned to the refusal, did not reproduce it.
- **Speed at M3** (M5 and M4 have changed it, see below): 10.7 tok/s decode at `--ctx 32768` with the default placement.
  About 56% of the time is spent waiting for experts. The GPU link on this PC runs at PCIe 3.0 x4 (3.3 GB/s); the design
  spec assumed 4.0 x8.
- **Lowered context:** the planner may load a smaller context than `--ctx` to fit VRAM. Agent requests (Messages,
  Responses) are then cut to the loaded context, and a prompt that is too long for it gets the "prompt is too long"
  error agents compact on.

### M5 and M4 Detailed Progress (`feat/m5-qwen4exp-decode-speed`)

- **Speed (2026-12-26, geomean at `--ctx 32768`):** 42.7 and 42.9 tok/s on `UD-Q4_K_M`, 38.8 on `UD-Q6_K`. llama.cpp's best
  setup on the same day: 34.2 and 30.8. The v1.0 target is 75.
- **How it works:** the GPU gets a whole token's work ahead and waits for the host through flags in mapped memory; experts
  missing in VRAM are computed on the CPU with the GPU's exact bits (`native/cpu/`). The RAM tier is a cache for experts
  read from the files. A second thread (`native/cpu/stand_in.h`) serves the layers while the CUDA driver holds the first.
- **Rules that must stay true:** where an expert is computed never changes a bit; the compute stream never waits for the copy
  stream in a hybrid pass; the thread that serves the layers gives up its turn (`Away`) around every driver call; a GPU
  wait gives up after 1 s.
- **`hyperburn tune`** stores settings and an expert-use profile per model file and machine. On the author's PC nothing beats
  the defaults.
- **Open points:** the list in the pull request. The largest are: short prompts (96 tokens measured) are read slower than by
  llama.cpp; decoding fails on a drive that needs more than 1 s for a layer's experts (the model stays loaded); decoding
  pauses for seconds while other programs take video memory; the NVIDIA driver can crash when Windows' commit limit is used
  up after loading.

---

### M6 Detailed Progress (`feat/m6-speculation-kv-prefill`)

| Plan task | Status |
| --- | --- |
| 1 wide GPU products, 2 CPU kernels for several columns, 3 prompts in one walk over the experts, 16 faster GPU math | Done |
| 4 rounds that can be taken back, and stalled steps that run again | Done |
| 5 snapshots and prompt prefix reuse (4 slots of 63 MiB in pinned RAM) | Done (initial prefill targets later met for 6K & 150-tok turns after Tasks 8/17) |
| 6 the model's draft layer | Done |
| 7 speculative decoding | Done (`qwen4exp_gpu` 60/60, `hyperburn-server` 3/3, `qwen35` 18/18 + 8/8; 61.8 tok/s think=on / 76.5 tok/s think=off in quiet GPU test; +37.5% median in alternating bench) |
| 17 tensor cores for the trunk's products | Done (`1868763..10c5c4e`; 6,144-tok prompt `6.83s -> 5.59s` / `-18.1%`, `1,098.5 tok/s`; 1-col pass `-0.2%` p10 / `-0.8%` p50; logit distance `0.3700 <= 0.3886`; `qwen4exp_gpu` 60/60, `hyperburn-server` 3/3, `check_ops` & `check_draft` Q4_K_M/Q6_K 0 failures; Hyperburn's 11 pinned hashes regenerated once in `c31930c`) |
| 8 measure, then tune what is slowest | Done (`docs/perf/2026-12-26-m6.md`; high-res Windows StandIn timer `41.4 -> 56.0 tok/s` Q4_K_M `+35.3%`, `35.0 -> 50.5 tok/s` Q6_K `+44.3%`; wide-pass CPU/copy overlap `150` follow-up `-7.3%` to `487 ms`, `750` `-6.5%`, `6144` warm `-4.8%` to `5.92 s`; `snapshot_slots=4` cost `+0.96%`; `qwen4exp_gpu` 60/60, `hyperburn-server` 3/3) |
| 9 sampling (ABI 5) | Done (`hyperburn_sampling`, `set_sampling`, `native/core/sample_math.h`, `native/cuda/sample.cuh`, `toy`/`qwen35`/`qwen4exp`, `hyperburn-gguf` `general.sampling.*`, `hyperburn-server` all 3 APIs; 20,000-draw GPU+CPU chi-squared tests pass; `check_ops` 0 failures; `qwen35_gpu` 18/18 + 9/9 + 1/1; `qwen4exp` sampling/logits/gate/server 3/3) |
| 10 compressed KV cache (`fp16` / `kv8` / `k8v4`) + raw indexer key ring | Done (`qwen4exp_kv.cuh`, `kv_mode` tunable, 32-entry raw indexer ring + 0..3 open-block keys in snapshots; ctx=32768 VRAM `4090 -> 3741 (kv8) -> 3674 (k8v4)` MiB; `check_ops` 0 failures incl. dense/sparse/keys/edge/ring; `qwen4exp_gpu` dense & sparse 2100-tok chunk/round/restore invariant, pinned hashes & logit gate unchanged, server 3/3) |
| 11 KV quality suite & default mode | Done (`qwen4exp_kv_quality.rs` + `bench/data/kv_quality.json`; retrieval 4/4 at 32K/128K/256K across modes, agent replay bitwise restore==fresh & valid `edit_file` calls, `kv8` llama spread `0.3778 <= 0.3886`; neither `k8v4` (`r=0.957–0.968`) nor `kv8` (`r=0.972–0.980`) cleared `0.999` due to 256-expert MoE routing floor, so default stays `fp16` per §4.7; `catalog.toml` `kv_bytes_per_token_fp16` updated to `23232`) |
| 12 tiered KV in RAM (256K) | Done (`kv_vram_mib` create-only tunable, O(1) LRU per-layer VRAM block cache + pinned RAM backing with batched `k_kv_gather`/`k_kv_scatter`; planner budgets VRAM+RAM and subtracts KV RAM from experts/pin cap; `recommend` reports 256K; `check_ops` 0 failures; `qwen4exp_gpu` bitwise == untiered at 8K & 30K + 512 tok at min 89/45/36 MiB incl. MTP rounds & non-mod-4 restores; 32K vs 256K measured in `docs/perf/2026-12-26-m6.md` §4; pinned hashes & logit gate `0.3700 <= 0.3886` unchanged, server 3/3) |
| 13 remaining speed candidates & `hyperburn tune` | Done (all §4.9 candidates decided with numbers in `docs/perf/2026-12-26-m6.md` §5; threshold-filtered `k_idx_topk` kept: 0 mismatches in `check_ops` up to 65,536 blks, 32K prefill `35.2 -> 32.7s`, 256K prefill `851 -> 800s`, 256K plain `21.57 -> 26.70 tok/s` (+23.8%), 256K spec `28.51 -> 32.96 tok/s` (+15.6%); `hyperburn-tune` sweeps SMT `cpu_threads`, `lookahead_extra`, `pf_block`, `pf_split` with bitwise prompt probe — confirmed `pf_block 256` `+10.2%` on `UD-Q4_K_M`) |
| 14 release workflow | Done (`.github/workflows/release.yml`, `CONTRIBUTING.md`, `README.md`; Windows x64 `.zip` + Linux x64 `.tar.gz` with CUDA plugin & `SHA256SUMS.txt` + extracted smoke test; `workflow_dispatch` uploads artifacts only, `v*` tag push publishes Release; no tag pushed) |
| 15 benchmark suites, docs, whole-branch review & v1.0 report | Done (`hyperburn bench --suite coding\|agent\|long`, same-day `UD-Q4_K_M` & `UD-Q6_K` vs `llama.cpp b13259` incl. `draft-mtp` & `llama-bench`, 256K `fp16` & `kv8`, `UD-Q6_K` GPU verification, live streaming tool-call agent check, `docs/perf/2026-12-26-m6.md` §6, main design §2/§6.8/§8, `README.md`, whole-branch review) |

- **Final M6 measurements (2026-12-28, `--ctx 32768`, `UD-Q4_K_M` / `UD-Q6_K`, `docs/perf/2026-12-26-m6.md` §6):**
  - Coding decode geomean (default think=on): `UD-Q4_K_M` **`57.4 tok/s`** (`61.8` quiet; `76.5` think=off quiet; v1.0 goal 75 missed on think=on) vs `llama.cpp b13259` best `37.7 tok/s` (`draft-mtp`, **`+52.3%`**); `UD-Q6_K` **`50.3 tok/s`** vs `34.9 tok/s` (**`+44.1%`**).
  - Agent turns (`UD-Q4_K_M`, 32K): `first_6k` **`5.98 s`** (`1,027.4 tok/s`, goal `<= 6 s` **met**; `llama.cpp` `30.8 s`, `5.1×` faster), `followup_150` **`0.494 s`** default / **`0.469 s`** tuned (goal `<= 0.5 s` **met**; `llama.cpp` `2.69 s`, `5.4–5.7×` faster), `followup_750` **`1.302 s`** default / **`1.276 s`** tuned (goal `<= 1.0 s` **missed**; `llama.cpp` `5.28 s`, `4.1×` faster); `UD-Q6_K` `7.07 s` / `0.939 s` / `2.034 s`.
  - Long context (`UD-Q4_K_M`, 256K): default `fp16` (tiered RAM) `799.6 s` prefill, `26.70 tok/s` plain (`-26.4%` vs 32K) / `32.96 tok/s` spec (`-54.9%`, goal `<= 15%` **missed** on 32 GB RAM); explicit `--kv kv8` fits 256K in VRAM, `408.2 s` prefill (`637 tok/s`), **`44.2 tok/s`** vs `44.6 tok/s` at 32K (**`-0.9%`**).
  - Correctness: `qwen4exp` logit distance **`0.3700`** (bound `0.3886`, `374/384` next tokens equal); `qwen35` 6/6 and `qwen35_gpu` unchanged; `UD-Q6_K` GPU verification (`loads_and_reports_info`, `rounds_with_drafts_equal_plain_decoding`) passed `2/2`; streaming 4-turn OpenAI tool-call loop passed against `hyperburn serve` (`ALL_TESTS_PASSED`, `opencode` usage attribution, prefix reuse `0->588`).
- **Draft layer:** its first draft is the next greedy token in 75–94 % of the cases, depending on the prompt.
- **Rules that must stay true:** speculative output equals plain greedy output, token for token; pinned hashes, the logit bound
  and the reference data are not edited; `qwen35` keeps its bits, speed and draft policy. One exception: Task 17 makes
  Hyperburn's own hashes anew, once. llama.cpp's reference and the bound (0.3886) stay.
- **Open points:** the cause of a rare "GPU gave up waiting" after 1 s is not proven; the GPU's timer stepping back is
  suspected. Such jumps no longer end a wait and are logged. Headless `opencode run --standalone` v2.3.2 hung in its own
  Windows `serve --stdio` startup (though `opencode run --pure` and `opencode acp` both passed live RTX 4060 runs in
  C5), so interactive primary-frontier delegation for OpenCode C1 remains on the manual checklist alongside C2–C5.
- **Since round 2 (2026-12-31):** the engine ABI is 7 (6: `keep_above`, `draft_p`; 7: a conversation's state as bytes,
  `kv_save` to `slot_load`; the engine checks sizes and positions, not contents). Memory of the KV cache that no
  sequence has reached holds experts: whatever writes a KV entry must call `reserve_kv` first (`qwen4exp_serve.cuh`), or
  it fails in `check_reserved`. `lend_kv` is a test hook, no setting for users. A snapshot is also taken at the end of a
  reply, except on `qwen35` (`ModelInfo::decodes_as_prefill`).
- **Prompts since phase B:** `hyperburn bench --text FILE` takes prompts from a file. Measure with real text: the built-in
  prompts repeat themselves and hide the cost of the n-gram table. On Windows three more threads read short requests
  while many wait; experts are read by the first thread only. Compare speeds in alternating old/new pairs, and settle
  differences below 2 % with counters: the draft policy makes single runs of 128 tokens vary by 3 to 7 %.
- **Order at the end of a reply:** the server sends `Done`, then calls `PrefixCache::finish`, which takes the snapshot. A device
  error there unloads the engine. A reply cut by a stop string takes none.
- **For `git bisect`:** `04af0e7`, `84e2ba6`, `cf60a64` and `f87f9aa` do not build alone; `d3f808b` repairs them.
- **After M6 (completed & merged):** `perf/v1-targets` (PR #16, `kv8` default), full Hyperburn rename (PR #17–#18),
  `perf/m6-finish` (PR #21, `66.9 tok/s` coding / `83.1 tok/s` 8K server think=off), and C5 (`hyperburn service` +
  `t3code` + `orca`, PR #19–#20, #22–#23). Remaining open work: author's interactive live checklist (C1–C5) and release
  tagging when ready.

---

## 5. Session Action Log

- **2026-12-17:** Merged PR #4 (C0–C1 OpenCode connect) and PR #5 (C2 Claude Code connect) into `main` (`355fa58`).
- **2026-12-18:**
  - `feat/m3-qwen4exp-engine` completed `qwen35` prompt-reading speedups and M3 Tasks 1–5 (`4621ccd`, CI green).
  - `claude/magical-meitner-9t89cp` added C3 usage accounting plan (`ebd94a5`, `docs/plans/2026-12-18-c3-usage.md`).
- **2026-12-21:**
  - Merged PR #6 (`fix/c2-deferred-polish`): resolved high-value C2 deferred review items and added `AGENT_MEMORY.md`.
  - Merged PR #7 (`feat/c3-usage`): implemented Agent Connect C3 (`usage.rs`, frontier streaming meter, `hyperburn usage`).
  - Built M3 `qwen4exp/cuda` online on `feat/m3-qwen4exp-engine` (`c2de069`..`15f4b57`): CPU scalar reference + Python PLE hash check, full CUDA engine + plugin wiring, `check_ops.cu`, `qwen4exp_gpu.rs`, and catalog KV bytes fix; verified all 4 CI jobs green including CUDA 12.8.1 compile (`cuda-compile`). Left unmerged (no open PR) pending RTX 4060 GPU test run.
  - Built Agent Connect C4 (OpenAI Codex CLI) Tasks 1–4 on `feat/c4-connect-codex`: OpenAI Responses API front door (non-streaming + streaming SSE with keepalives), `/codex/*` pass-through proxy + model merge + Responses `UsageTap` (`Agent::Codex`), `hyperburn connect codex` with comment-preserving `toml_edit`, backup/undo, `--api-key`, `--project`, `connect.codex_upstream`, and `hyperburn serve`/`usage` wiring. Synthetic fixture `tests/fixtures/codex_coder.json` in place pending C4.0 protocol spike on PC.
  - Next up on PC remote session: run M3 GPU tests (`check_ops`, `qwen4exp_gpu`, `llama_match.py`, perf logging), C4.0 Codex protocol spike, and manual live gates for Agent Connect C1–C4.
- **2026-12-24:**
  - Compared the two M3 builds on the author's PC, pushed the PC build as `feat/m3-qwen4exp-engine-v2`, and merged `main`
    into it (conflicts in `serve.rs`, `lib.rs`, `model.rs`).
  - Checked the merge on the PC: `qwen35_gpu` 18/18, `qwen4exp_gpu` 13/13, and Qwen4 through `hyperburn serve` on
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
- **2026-12-25 / 26:**
  - Merged PR #13 (M3). Planned and built M5 and M4 in 10 tasks, each reviewed, then a review of the whole branch with one
    round of fixes. `qwen4exp_gpu` 35/35, `check_ops` 0 failures, CI green on all four jobs.
  - Found why decoding failed with "the GPU gave up waiting for experts": other programs changing their use of video memory,
    not a busy CPU. Fixed with the stand-in thread and a second look at the flag
    before a wait gives up.
  - Benchmarked the finished branch against llama.cpp on the same day.
- **2026-12-26 / 27:**
  - Renamed the GitHub repo to `omer-chandna/hyperburn`. Built M6's Tasks 1–6 and 16, each with a review and green CI
    (`29a8e78`).
  - Began Task 7. Paused at the author's request to hand over: `a55988c` is committed without a review yet, the rest is in the
    working tree. On that tree `hyperburn-runtime`'s tests pass (42), and so does the GPU test that rounds with drafts equal
    plain decoding.
  - The author decided to use the GPU's tensor cores for the trunk's products (plan Task 17).
- **2026-12-27 / 28:**
  - Completed M6 Tasks 7, 17, 8, 9, 10, 11, 12, 13, 14, and 15 plus independent per-task and whole-branch reviews on
    `feat/m6-speculation-kv-prefill`.
  - Delivered speculative decoding (`qwen4exp`), trunk Q8_0 tensor cores (11 pinned hashes regenerated once; logit
    distance `0.3700 <= 0.3886`), Windows high-res `StandIn` timer + wide-pass CPU/copy overlap, ABI 5 sampling
    (`temperature`/`top_p`/`top_k`/`seed`), compressed KV (`fp16`/`kv8`/`k8v4`) + KV quality suite (`fp16` default),
    RAM-tiered 256K KV cache + threshold-filtered `k_idx_topk`, `hyperburn tune` SMT & wide-pass sweeps, release workflow
    with bundled cuBLAS runtimes, and `hyperburn bench --suite coding|agent|long`.
  - Recorded final same-day benchmarks against `llama.cpp b13259` (incl. `draft-mtp` and `llama-bench`), verified
    `UD-Q6_K` GPU tests and streaming multi-step tool calls on `hyperburn serve`, and logged every v1.0 criterion as
    met/missed/partial in `docs/perf/2026-12-26-m6.md` §6 and `docs/specs/2026-12-12-hyperburn-design.md` §2.
  - Merged PR #15 (M6) into `main` (`b292970`); ran `release.yml` dry-run (`52369347449`) and fixed Linux `shell: bash`
    + Windows `windows-2022` CUDA 12.8 runner issues on `perf/v1-targets`.
  - Delivered `perf/v1-targets` (`docs/perf/2026-12-26-m6.md` §7): default `kv8` on `qwen4exp` (`0.3778 <= 0.3886`,
    256K fits in 8 GB VRAM, 256K prefill `799.6 -> 402.0 s`, 256K decode `32.96 -> 45.8 tok/s`), wide scratch aliasing
    (`+95 MiB` VRAM cache), SMT `wide_pool` + overlapped `k_cpu_outputs`, size-class VRAM slots + VRAM-only protection +
    `lfu_age=4096`, and deduplicated multi-column VRAM experts. `UD-Q4_K_M` `coding` rose `57.4 -> 64.2 tok/s` (`65.4`
    think=on / `82.3 tok/s` think=off quiet; `+70.3%` over `llama.cpp`), `followup_150` dropped `493.9 -> 401.3 ms`,
    `followup_750` dropped `1,301.6 -> 1,006.8 ms` tuned (`1,050.2 ms` untuned), and `UD-Q6_K` rose `50.3 -> 52.3 tok/s`
    with `followup_150` `-41.0%` (`554.0 ms`) and `followup_750` `-21.8%` (`1,590.7 ms`). Verified `check_ops` 0
    failures, `qwen4exp_gpu` 6/6, `hyperburn-server` GPU 3/3, `fmt`, CPU+CUDA `clippy`, and `cargo test --workspace --release`.
- **2026-12-29:**
  - Merged PR #16 (`perf/v1-targets`) into `main` (`86d1526`) and ran `release.yml` dry-run (`52461899501`, 3/3 green).
  - Completed and merged PR #17 (`feat/rename-hyperburn`, `ed21735`): full Hyperburn rename (binary `hyperburn`, crates
    `hyperburn-*`, native `hyperburn_native`/`hyperburn_cuda`, C ABI `hyperburn_*`, paths/env/headers with automatic
    legacy `torsion` fallbacks, workflows + `ci.yml` concurrency & non-blocking `macos-latest`), and verified Hyperburn
    `release.yml` dry-run (`52602956471`, 3/3 green).
  - Renamed `docs/specs/2026-12-12-torsion-design.md` -> `docs/specs/2026-12-12-hyperburn-design.md` and updated all
    files under `docs/`, `README.md`, and `AGENT_MEMORY.md` on `docs/rename-hyperburn`.
  - Completed `perf/m6-finish` (`docs/perf/2026-12-26-m6.md` §8): dropped M8 and deferred M7 in roadmap docs; shipped
    wide-scratch/decode VRAM slot overlap (`+440 MiB` decode cache while keeping `kReserve = 256 MiB` to avoid Windows
    WDDM VRAM spill), multi-column AVX-512/AVX2 `IQ4_XS`/`Q8_0` CPU kernels + 6-core narrow pool, fused verify to
    `T <= 6` + multi-column `k_hc_up_pre`, accepted-only `mtp_fill` in `commit()` + persistent `ExpertPool` across
    round, multi-column verify lookahead (`28–35%` predicted file reads at `46–59%` precision), wide-pass past-layer
    async file prefetch (protecting decode-touched and future-layer RAM experts), and `GET /hyperburn/stats` in
    `hyperburn-server`. Final same-day results (`UD-Q4_K_M`, default `kv8`, untuned, 100% token-identical): `coding`
    `61.0 -> 66.9 tok/s` (`+9.7%`, `+77.5%` vs `llama.cpp`; server 8K think=off **`83.1 tok/s`**), `followup_150`
    `505.4 -> 429.2 ms` (`-15.1%`), `followup_750` `1,163.5 -> 1,063.5 ms` (`-8.6%`), `long 32K/256K` **`60.6 / 47.9 tok/s`**
    (`380 s` 256K prefill), `UD-Q6_K` `coding` **`55.8 tok/s`** (`+59.9%` vs `llama.cpp`) & `followup_750` `1,292.4 ms`.
    Full verification passed: `check_ops` 0 failures, `check_draft` 0 failures, `qwen4exp_gpu` 64/64 (`UD-Q4_K_M`) &
    2/2 (`UD-Q6_K`), `hyperburn-server` GPU 3/3, `qwen35_gpu` 18/18, `cargo fmt`, CPU+CUDA `clippy -D warnings`, and
    `cargo test --workspace --release`.
- **2026-12-30:**
  - Merged PR #18 (`docs/rename-hyperburn`, `c3f18ff`) and ran an isolated live RTX 4060 end-to-end connect suite
    across OpenCode, Claude Code (incl. `count_tokens` + mock Anthropic), Codex (`/codex/responses` + `/codex/models`
    + mock Codex), `hyperburn usage` (0% error), and byte-identical `--undo`.
  - Merged PR #19 (`feat/claude-remote-control-notice`, `84fb153`): added Claude Code `remote control` (`2.1.196+`) to
    `claude_code::LOST`, tests, spec §5.9, and README, and drafted the C5 T3 Code & Orca plan
    (`docs/plans/2026-12-29-c5-t3code-orca-integration.md`).
  - Merged PR #20 (`feat/c5-service`, `8385d82`): implemented spec §9 / C5.2 `hyperburn service` user-level loopback
    login daemon across Windows (Task Scheduler `HyperburnServe` via `conhost.exe --headless` + pure-ASCII SID
    `<UserId>` + supervised log rotation), Linux (`systemd --user`), and macOS (`launchd`), plus `serve.idle_timeout` /
    `--idle-timeout` and Unix `SIGTERM` graceful drain in `hyperburn-server`. Passed independent review (6 blocking
    fixes), workspace tests, and live Windows 11 Task Scheduler verification.
  - Merged PR #21 (`perf/m6-finish`, `78b566d`).
  - Completed and merged PR #22 (`docs/c5-0-spike-findings`, `cd76bdf`): C5.0 protocol & schema spike against upstream
    `pingdotgg/t3code` v0.1.18, `stablyai/orca` v1.4.214, and live `opencode v2.3.2` ACP + 2-worktree RTX 4060 tests
    (spec §12); caught `/v1/chat/completions` missing keepalives, T3 native `driver: "opencode"` multi-instance
    advantage on Windows, and Orca's host SQLite + `customAcpAgents`/`customCliAgents` + `orca orchestration` design.
  - Implemented and merged PR #23 (`feat/c5-orchestrators`, `6293c2a`): C5.1 (`/v1/chat/completions` queued SSE
    keepalives + late-error frames + `Agent::T3Code`/`Agent::Orca`), C5.3 (`hyperburn connect t3code` Mode A), and C5.4
    (`hyperburn connect orca` with isolated `profiles/orca/` + optional `--claude-profile`). Passed independent review
    (3 blocking fixes), 4/4 CI on PR #22 and PR #23, and a full-stack live RTX 4060 test (68.2 s) running the fresh
    CUDA release binary inside a real headless Windows Task Scheduler `hyperburn service` with all 5 connect targets
    (`claude-code`, `codex`, `opencode`, `t3code`, `orca`) simultaneously `up`, live GPU tool calls, concurrent queued
    streams, clean 5-agent `hyperburn usage`, byte-identical `--undo`, and clean service uninstall.
- **2026-12-30 / 31:**
  - Planned engine speed round 2 and built its phase A, each task with a review and its measurements, then a review of the
    whole. Merged PR #25 (A1–A4, `6701e17`). Built A5 (experts in unused KV memory) and longer lookup matches; rejected A6 (another
    choice of cached experts), two slot sizes at 256K and fused passes of 7 to 12 columns.
- **2026-12-31 / 2027-01-01:**
  - Merged PR #26 (A5, longer lookup matches, `718c4f7`) after the full GPU suites. Built the prompt work of phase B, each part with a
    review and its measurements: the reply ends before its snapshot, ABI 7, a better split of a prompt's experts between CPU
    and GPU, outputs by the copy engine, an index four times as fast, n-gram rows read by four threads. Dropped reading
    experts ahead of their layer: with the usual RAM the
    GPU hardly waits for the SSD from 750 tokens on.
- **2027-01-02:** Merged PR #27. Completed Tasks 6 and 7 on `feat/keep-conversations` (RAM conversation cache via
  `serve.keep_ram`, opt-in SSD persistence via `serve.keep_ssd` + `hyperburn conversations [--clear]`, `kStateVersion`
  byte-hash GPU test, full GPU suites, and independent reviews).
