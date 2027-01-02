# Engine speed round 2, phase B — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan
> task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prompts are read faster, and going back to an earlier conversation costs a tenth of a second instead of seconds.

**Architecture:** A profile decides which of the three ideas for prompts are built. Then the engine learns to hand out and take
back the attention state of a conversation, and the runtime keeps the last conversations in spare RAM and, if the user
turns it on, on the SSD.

**Tech Stack:** Rust 2024 workspace; C++17 with AVX-512 / AVX2; CUDA 12.8 plugin.

**Spec:** `docs/plans/2026-12-30-engine-speed-round-2.md` (sections 3 and 4, B1 to B5), extending
`docs/specs/2026-12-12-hyperburn-design.md`. Results of phase A: `docs/perf/2026-12-30-engine-speed-round-2.md`.

## Global Constraints

- Output does not change: speculative equals plain output token for token, greedy and sampled; a restored conversation equals
  the same one that never left the engine, bit for bit. Never edit pinned hashes, the logit bound (0.3886) or reference data.
- `qwen35` keeps its bits and speed: no change to its translation unit or to functions it uses in `native/cuda/`.
- A speed change is kept only if it gains at least 2 % on its target in runs that alternate old and new (at least 3 pairs), and
  costs no other suite more than 1 %. Otherwise it is taken out, and its numbers go into the report.
- Nothing is written to disk during inference. The one exception is the user's setting of Task 7, and it writes only between
  requests.
- Every VRAM and pinned allocation is counted by `vram_bytes` or the planner.
- A GPU wait for the host gives up after 1 s; nothing may make a healthy wait longer than that.
- Whatever writes a KV entry calls `reserve_kv` first (`qwen4exp_serve.cuh`): memory behind `kv_limit` holds experts.
- The static library builds and its tests pass on x86-64 Windows and Linux and on arm64 macOS.
- One GPU job at a time. Leave at least 1.5 GB of RAM free. Stop only processes you started, by id.
- Files are LF, 120 columns. Conventional commits, one concern each. No attribution to any tool or assistant. No personal
  paths and no email address in committed files. Stage files by name.
- Never commit `crates/*/tests/zz_*.rs` or `.superpowers/`. Never touch `crates/torsion-sys/tests/zz_pf_profile.rs`.
- Every task ends with `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`; for native code also clippy with `--features cuda`, `check_ops`, and the `qwen4exp_gpu` tests that
  reach the change. The full GPU suites run once before each pull request.

## Review Focus

- A device error in the snapshot after a reply: the client has its whole reply, and the next request works (Task 1).
- An expert is read ahead into a place that the current layer still uses: refused, never overwritten (Task 3).
- The same conversation comes back shorter, or with its last reply rewritten: only the shared part is used (Task 6).
- The drive is full, the file is cut off, or the model file was replaced: the prompt is read as today, no request fails
  (Task 7).
- The setting is off: no folder and no file is made (Task 7).

---

### Task 1: Finish a reply before its snapshot

**Files:**
- Modify: `crates/hyperburn-runtime/src/{generate,prefix,learned}.rs`, `crates/hyperburn-server/src/model.rs`
- Test: `#[cfg(test)]` in the same files, on the toy engine

**Interfaces — produces:** `generate_with` returns its `GenOutput` before the snapshot at the end; `PrefixCache::finish(&mut self,
e: &mut E) -> Result<(), EngineError>` takes the pending one. `PrefixCache::generate` leaves it pending; the next call to
`generate` finishes it first if the caller did not.

- [x] Failing tests: `a_reply_is_done_before_its_snapshot` (the toy engine records the order of calls and the server's `Done`),
  `a_device_error_in_the_snapshot_unloads_the_engine_after_the_reply`, `a_reply_cut_by_a_stop_string_takes_no_snapshot`,
  `a_pending_snapshot_is_taken_before_the_next_request`.
- [x] Implement. The server sends `Done`, then calls `finish`, and treats a device error there as one in a request.
- **Reverted (146ba9a), the bound on what drafts may cost would not hold:** `Learned::learn`: cap `first_ms` and `chain_ms` in `lead` as `verify_ms` is capped. Test:
  `one_slow_draft_does_not_stop_drafts`.
- [x] Measure `session` (follow-up times unchanged) and the time from the last token to `Done` through the server.
- [x] Commits: `perf(server): finish a reply before its snapshot`, `fix(runtime): do not let one slow draft stop drafts` (reverted).

### Task 2: Profile of prompts

**Files:** none in the repository. Scratch instrumentation, taken out again; the numbers go into the task's report.

- [x] For prompts of 150, 300, 750, 1,500, 6,144, 32,000 and 260,000 tokens (`--ctx 262144` for the last): time on the GPU by
  part, waits by cause (copies, CPU experts, files), use of the link, use of the SSD, CPU time. Each with all experts in RAM or
  VRAM, and with 2,400 experts on the SSD (`--ram-budget`).
- [x] Bounds for B1, B2 and B3: what each prompt would take if file waits were zero, if the link and the CPU shared the misses
  perfectly, and if `k_idx_score` read its keys once for 16 columns.
- [x] Name every other part that is worth 3 % or more of one of these prompts.
- [x] Decide with the rule: Task 3 is built if B1's bound is 4 % or more of the 6,144 or 750 prompt with experts on the SSD;
  Task 4's index part if its bound is 4 % of the 260,000 prompt; its follow-up part if the profile names a cause worth 4 % of
  the 750 prompt.

### Task 3: Read SSD experts ahead of the layer (only if Task 2 says so)

**Files:**
- Modify: `native/engines/qwen4exp/qwen4exp_wide.cuh`, `qwen4exp_lookahead.cuh`, `qwen4exp_cuda.cu`
- Test: `crates/hyperburn-sys/tests/qwen4exp_gpu.rs`

**Result: reading ahead was dropped.** A prototype changed prompts of 750 to 6,144 tokens by -0.1 to +0.6 % with a RAM
tier of 15.3 GB and by -0.2 to -2.3 % with 12 GB. The `ram_place` step is built. Numbers: `docs/perf/2026-12-30-engine-speed-round-2.md`, section 5.

- **Not written, nothing left to test:** failing GPU tests: `experts_read_ahead_change_no_bit` (6,144 and 750 tokens, a third of the experts on the SSD, against an
  engine without reading ahead), `a_failed_read_ahead_is_read_again`.
- [x] First: `ram_place` finds no place for the first layer of each expert size (0, 8, 32), so their experts are read one by one
  (683 reads, 530 ms of waits in one prompt of 6,144 tokens). They may take the place of the farthest later layer.
- **Dropped:** without an oracle only 40 to 60 % of the experts read ahead are used: keep it limited, and off below about 300 tokens.
- **Dropped:** a wide pass of 512 columns or more reads the file-tier experts of the next one or two layers into places of layers that
  are done. Not into places that a later layer of this pass needs, and only while reads for the current layer do not wait.
- [x] Measure `agent`, `session`, `coding` on both model files, 3 alternating pairs, with the RAM as it is and with
  `--ram-budget` as in Task 2. Left out: `session` with a budget, `session` on Q6_K, Q6_K with a budget.
- [x] Commit: `perf(qwen4exp): read no expert of a prompt past the queue`.

### Task 4: Share the CPU's output buffer, and time the early copies right

The profile of Task 2 (1,150 to 1,500 experts on the SSD) found four things, built as Tasks 4, 9, 10 and 11, in this order and
before Task 3. Each is measured and kept or dropped alone. Prototypes, with equal tokens:

| Task | Cause | 750 tokens | 6,144 | 260,000 |
|---|---|---:|---:|---:|
| 4 | `cpu_early` fills the CPU's output buffer, so the split sends nearly all experts over the link | 0 | -15 % | part of -18 % |
| 4 | `copy_early` queues copies for longer than the routers take, and block 0 waits for the last of them | -6 to -9 % | -3 % | - |
| 9 | `k_idx_score` is 25 % of a prompt of 260,000 tokens | 0 | 0 | -8.6 % (built: -24 %) |
| 10 | The GPU waits for n-gram rows that one thread reads (text that does not repeat) | -4 to -6 % | -5 to -8 % | - |
| 11 | A kernel fetches the CPU's outputs over PCIe | -8.7 % | -3 to -4 % | - |

**Files:** `native/engines/qwen4exp/qwen4exp_wide.cuh`, `qwen4exp_engine.cuh`; test: `crates/hyperburn-sys/tests/qwen4exp_gpu.rs`

- [x] `cpu_early` uses at most half of `kCpuUses` places of a layer, so that the split always has the other half. The buffer keeps
  its size. A GPU test reads a prompt of 6,144 tokens in one pass and in short ones and compares the output bit for bit.
- [x] `copy_early` stops where the last router really runs. Not a constant factor: the engine learns from its own passes how
  long it takes until a router has run (today `ms_per_col` stands for that), as it learns `ms_per_byte`. If a learned value
  does not gain what the factor of 0.5 gains, say why.
- [x] Look at the price of a copy in the split (30 % dearer: -6 to -9 % at 150 tokens, 0 to -3 % above). Same rule: learned or left.
- [x] Measure the three apart: `agent`, `session`, prompts of 6,144 and 32,000 tokens, `coding`.
- [x] Commits: `perf(qwen4exp): leave the split half of the CPU's output buffer`, `perf(qwen4exp): <early copies>`.

### Task 9: Score four keys of the index at once

**Files:** `native/engines/qwen4exp/qwen4exp_ops.cuh` (`k_idx_score`), its launch, `native/tools/qwen4exp_check/check_ops.cu`

- [x] `check_ops` compares every score with the kernel of today bit for bit, for 1 to `kIdxBatch` columns, every remainder and
  positions from 1 to 262,079. The old kernel stays in the check tool only.
- [x] The prototype served four columns with one load of a key (8 and 16 at once were slower, 0.35 to 0.8 times). Built
  instead: four keys at once for one column, which is 4.1 to 4.7 times as fast as the old kernel with 64 columns.
- [x] Measure `long`, `long --ctx 262144` (1 pair), `agent`, `coding` (narrow passes must not get slower).
- [x] Commit: `perf(qwen4exp): score four keys of the index at once`.

### Task 10: Read n-gram rows with several threads, and wait for them later

**Files:** the read queue behind `hyperburn_host_io` (runtime), `native/engines/qwen4exp/qwen4exp_cuda.cu` (rows of a pass), `bench`

- [x] The benchmark's text repeats and hides this cost: `bench` can read its prompts from a text file, and the measurement uses
  one that does not repeat (the repository's own source code and documents).
- [x] Rows are read by several threads (4 in the prototype). Experts keep their order and their share of the drive. Tests: a
  failed row read is an error as today, a failed expert read is read again, no buffer is used after the queue ends.
- **Dropped (-1.1 to -1.4 %):** the pass waits for its rows where layer 1 is launched, not at its start.
- [x] Measure 750, 1,500, 6,144 tokens of both texts, `coding`, `edit`.
- [x] Commits: `feat(bench): prompts from a text file`, `perf(runtime): <threads>`, `perf(qwen4exp): <wait later>`
  (dropped).

### Task 11: Copy the CPU's outputs to VRAM instead of fetching them with a kernel

**Files:** `native/engines/qwen4exp/qwen4exp_wide.cuh`, `qwen4exp_cuda.cu`, `qwen4exp_engine.cuh`

- [x] The copy engine brings the CPU's outputs of a batch to VRAM; the kernel that adds them reads VRAM. Wide passes only.
- [x] The buffer (64 MiB in the prototype) is counted by `vram_bytes` and the planner. Make it as small as the gain allows: 64 MiB
  are about 34 expert slots, and decoding has fewer then.
- [x] Measure `agent`, `session`, 6,144 and 32,000 tokens, `coding` and `edit` (fewer slots).
- [x] Commit: `perf(qwen4exp): copy the CPU's outputs to VRAM`.

### Task 5: Hand out and take back a conversation's state

**Files:**
- Modify: `native/include/hyperburn/engine.h` (ABI 7), `native/engines/qwen4exp/qwen4exp_state.cuh`, `qwen4exp_kv.cuh`,
  `qwen4exp_cuda.cu`, the toy engine, `qwen35`'s table (all five `HYPERBURN_ERR_UNSUPPORTED`),
  `crates/hyperburn-sys/src/engine.rs`
- Test: `crates/hyperburn-sys/tests/qwen4exp_gpu.rs`, the toy engine's tests

**Interfaces — produces** (C, and the same names in `trait Engine` with a default of `Status::Unsupported`):

```c
/* Bytes of what attention keeps for positions [from, to). `from` is a multiple of 4. */
hyperburn_status (*kv_bytes)(hyperburn_engine *, int32_t from, int32_t to, uint64_t *out);
/* Copies it to `dst`. The engine must hold [0, to). */
hyperburn_status (*kv_save)(hyperburn_engine *, int32_t from, int32_t to, void *dst, uint64_t bytes);
/* Makes [0, n) of `tokens` the engine's sequence, from parts that kv_save made, in order and without gaps. Every slot is
 * dropped. The engine has no recurrent state after it: slot_load and restore come next. */
hyperburn_status (*kv_load)(hyperburn_engine *, const int32_t *tokens, int32_t n, const hyperburn_kv_part *parts,
                            int32_t n_parts);
/* A snapshot slot, as bytes, and back into a slot of the same model. Its prefix must be held. */
hyperburn_status (*slot_save)(hyperburn_engine *, int32_t slot, void *dst, uint64_t bytes);
hyperburn_status (*slot_load)(hyperburn_engine *, int32_t slot, int32_t pos, const void *src, uint64_t bytes);
```

with `hyperburn_kv_part { int32_t from, to; const void *data; uint64_t bytes; }`, and `ModelInfo::slot_bytes` and
`ModelInfo::state_format: String` (engine, format version, KV mode), empty for an engine without this.

- [x] Failing GPU tests, for `fp16`, `kv8`, `k8v4` and for KV in RAM (`kv_vram_mib`):
  `a_conversation_taken_back_equals_one_that_stayed` (6,000 tokens and 300 decoded ones, another conversation in between, then
  64 more tokens: logits, drafts and tokens bit-equal), in one part and in three; `kv_load_drops_all_slots`; wrong sizes, gaps
  and positions past the end are refused and leave the engine usable.
- [x] Implement: copies go through pinned memory that exists already (the staging of `load_ram_tier` or a snapshot's); no new
  VRAM. `kv_load` calls `reserve_kv(n)` before it writes.
- [x] Measure saving and loading 10,000 tokens: at most 150 ms each.
- [x] Commit: `feat(engine): hand out and take back a conversation's state (ABI 7)`.

### Task 6: Keep the last conversations in RAM

**Files:**
- Create: `crates/hyperburn-runtime/src/kept.rs`
- Modify: `crates/hyperburn-runtime/src/prefix.rs`, `crates/hyperburn-server/src/{model,placement,settings}.rs`,
  `crates/hyperburn-plan/src/lib.rs`, `README.md`

**Interfaces — produces:**
- `Kept::new(budget: u64)`; `Kept::save<E: Engine>(&mut self, e: &mut E, tokens: &[i32], slots: &[(usize, usize)])`;
  `Kept::best(&self, ids: &[i32]) -> Option<(KeptId, usize)>` (the longest snapshot position whose tokens start `ids`);
  `Kept::load<E: Engine>(&mut self, e: &mut E, id: KeptId)`.
- `PrefixCache::with_kept(self, kept: Kept) -> Self`.

- [x] Rules: a conversation is saved when a request is about to rewrite 1,024 or more of its tokens, with its newest snapshot and
  the one its system prompt ends at; one is loaded if it saves reading 512 or more tokens against what the engine holds.
  Conversations that share a beginning share its parts. Least recently used goes first.
- [x] Budget: `serve.keep_ram`, `"auto"` by default: what is left of the RAM budget once every expert has a place, at most
  2 GiB; 0 if experts lie on the SSD. The planner names it. Ordinary memory, not pinned.
- [x] Failing tests on the toy engine: `two_conversations_in_turn_are_read_once`, `a_shared_start_is_kept_once`,
  `the_oldest_goes_first`, `a_failed_load_reads_the_prompt`, `no_budget_keeps_nothing`; on the GPU: replies of two agents in turn
  equal those of a fresh engine.
- [x] Measure `session` with `keep_ram` 1 GiB against 0 (`switch_ms`), and that `followup_ms` and the first prompt lose at most
  1 %.
- [x] Commit: `feat(runtime): keep the last conversations in RAM`.

### Task 7: Keep conversations on the SSD, if the user turns it on

**Files:**
- Create: `crates/hyperburn-runtime/src/kept_files.rs`, `crates/hyperburn-cli/src/commands/conversations.rs`
- Modify: `crates/hyperburn-server/src/{model,settings}.rs`, `crates/hyperburn-cli/src/commands/{mod,serve,config}.rs`,
  `README.md`, `docs/specs/2026-12-12-hyperburn-design.md` (the anti-goal)

**Interfaces — produces:** `serve.keep_ssd = "off"` (default) or a size such as `"20GB"`; `hyperburn serve --keep-ssd <SIZE|off>`;
`hyperburn conversations` lists number, size and age, `hyperburn conversations --clear` deletes all.

- [x] The rules of the spec's B4 apply word for word. In short: off makes no folder and no file; it writes when the engine changes
  to another conversation or unloads, never while a reply is made, and only what is new; a folder only this user can open;
  the limit drops the conversation used longest ago; 10 GB or 10 % of the drive, whichever is less, stay free; model file (size,
  time and header hash), `state_format`, tokens and checksums must fit, else the file is ignored and deleted.
- [x] A conversation is a folder with an index (JSON) and part files. A part is written under another name and renamed when it
  is complete; the index is written last.
- [x] Failing tests: `off_writes_nothing`, `a_conversation_goes_on_after_a_restart`, `only_new_tokens_are_written`,
  `a_cut_off_file_is_ignored`, `a_changed_model_file_is_ignored`, `a_full_drive_fails_no_request`, `the_limit_holds`,
  `clear_deletes_all`, `nothing_is_written_while_a_reply_is_made`, `the_folder_is_private` (Unix mode; on Windows the ACL).
- [x] The help text and `README.md` say that conversations then lie on the drive unencrypted, and how to delete them.
- [x] Measure on the GPU: a switch of 10,000 tokens from the SSD, after a restart too; what a switch costs that finds nothing.
- [x] Commits: `feat(runtime): keep conversations on the SSD on request`, `feat(cli): list and delete kept conversations`,
  `docs: say when conversations are written to disk`.

### Task 8: KV entries in RAM at 256K with the 8-bit format

**Files:** none unless the measurement passes.

- [ ] Measure `coding`, `agent` and `long` at `--ctx 262144` with `kv8`: all KV entries in VRAM (today) against `kv_vram_mib` 45, 256
  and 1,024, 3 alternating pairs each, `long` 1 pair. Report hits in VRAM, the time that gathering blocks takes, and the RAM left
  for experts.
- [ ] If one of them gains 2 % on `long`'s decoding without losing 1 % elsewhere: the planner chooses it, with a test. If not:
  rejected, with the table.

### After Task 8

Whole-branch review for each pull request, all GPU suites on `UD-Q4_K_M` and the smoke tests on `UD-Q6_K`, results in
`docs/perf/2026-12-30-engine-speed-round-2.md`. Pull requests: Tasks 1 to 4, Tasks 5 to 7, Task 8 with whatever is left.
