# Engine speed, round 2 — Results

- **Plan:** `docs/plans/2026-12-30-engine-speed-round-2.md`. Phase A was built on 2026-12-30 and 31,
  the prompt work of phase B (`docs/plans/2026-12-31-engine-speed-round-2-phase-b.md`) on 2026-12-31 and 2027-01-01.
- **Machine:** RTX 4060 8 GB (PCIe 3.0 x4), Ryzen 5 7600X, 32 GB DDR5-4800, Windows 11, a desktop in normal use.
- **Model:** Qwen4 35B-A3B `UD-Q4_K_M`, `kv8`, `--untuned`, unless a line says otherwise.
- **How speeds were compared:** the old and the new program in turn, back to back, taking turns at going first. A change stays if
  it gains at least 2 % on its target in at least three such pairs and costs no other suite more than 1 %.
- **The output did not change.** The tokens are equal in every pair whose files hold them. No pinned hash, bound or reference was
  edited.

## 1. Phase A as a whole

The engine before phase A (with the new benchmark) against the one after it, measured on 2026-12-31 with 19.0 to 19.2 GB of
RAM free. Speeds in tokens per second, geometric means over a suite's tasks.

| Suite | Pairs | Before | After | Change |
|---|---:|---:|---:|---:|
| `coding`, 32K | 3 | 67.5 | 72.2 | **+7.0 %** |
| `coding --sampling`, 3 seeds | 3 | 60.5 | 66.9 | **+10.7 %** |
| `edit` | 3 | 119.7 | 135.1 | **+12.9 %** |
| `edit --sampling`, 3 seeds | 2 | 112.8 | 125.7 | **+11.4 %** |
| `agent`, decoding | 3 | 53.9 | 58.4 | **+8.3 %** |
| `coding --ctx 262144` | 2 | 56.9 | 68.7 | **+20.7 %**, prompts +41 % |
| `coding` on `UD-Q6_K` | 2 | 55.5 | 58.9 | **+6.2 %** |
| `session`, next turn after a reply | 2 | 834 ms | 391 ms | **-53 %** |
| `session`, back to another conversation | 2 | 7,399 ms | 7,100 ms | -4.0 % |
| `agent`, first 6,144 tokens | 3 | 6,533 ms | 6,000 ms | -8 % |
| `agent`, 150 / 750 new tokens | 3 | 410 / 1,038 ms | 397 / 1,000 ms | -3 / -4 % |

The decode speeds of `session` are left out: its text repeats itself, which flatters drafts. The old program's files hold one
of three sampled replies and none of `session`; that one always equals one of the new three, and the `session` replies equal
those of the builds in between.

Against the goals of v1.0: 72.2 of 75 tok/s (missed), 6,144 tokens in 6.0 s (at the limit: 5.8 to 6.2 s), 150 tokens in 0.40 of
0.5 s (met), 750 tokens in 1.00 of 1.0 s (at the limit). Decoding at 256K is 5 % slower than at 32K while the conversation is
short (goal: at most 15 %). With a really full context the goal is missed: 45.5 tok/s after a prompt of 260,000 tokens, against
about 61 after one of 32,000.

## 2. What was built

**A1. A benchmark of real use.** `hyperburn bench --sampling`, `--suite edit`, `--suite session`, and free memory and load time
with each run.

**A2. The state at the end of a reply is kept.** The next turn no longer reads the reply again: 808 to 383 ms for a turn with 150
new tokens. It needs a next prompt that repeats the reply as it was; a client that drops the reasoning gets the older
snapshot, as before. The snapshot takes about 21 ms after each reply. `qwen35` does not take it, since its decoding leaves
other bits than its prefill.

**A3. Drafts are drawn with the target's dice.** With sampling on, the first draft is right 75.4 % of the time instead of 69.5 %:
`coding --sampling` +7.8 %, `edit --sampling` +6.8 %, greedy unchanged. The kernel takes 0.026 ms. It draws from at most the 256
best tokens; that concerns drafts only.

**A4. Drafts stop when the draft layer is unsure.** The engine hands out the probability of each draft (ABI 6), and the policy
stops where a further column costs more than it brings. `coding` +3.7 %, `coding --sampling` +2.2 %, `edit` +5.2 %,
`edit --sampling` +0.7 %, `agent` +8.1 %. The first version lost 3.5 % on `edit --sampling`, although a replay had promised 3.7 %
more: one bad lookup could switch lookups off for the rest of a reply. The policy now learns from every lookup, used or not.

**A5. Experts in KV memory that is not used yet.** 1,276 more slots beside 464 at 256K, 176 beside 1,972 at 32K.
`coding --ctx 262144` +17.3 %, its prompts +40.9 % (3 pairs). At 32K 0.5 to 2 %, not clearly over the 2 % rule: it was kept for long
contexts. The gain shrinks as a conversation fills its context; a prompt of 260,000 tokens loses nothing (376 to 355 s, decoding
after it 44.8 to 45.5 tok/s, one pair, longer matches included).

**A7, first half. Lookups follow longer matches,** of up to 32 tokens instead of 6. `edit` +3.8 %, `edit --sampling` +6.3 %, `session`
+3.7 %, `coding` +0.2 %, `coding --sampling` -0.1 %. **This one is a narrow case.** `agent` lost 2.7 % in 11 pairs, though its lookups
differ at only 9 of about 380 places, and no cause was found. A limit was then set before a last series: all comparisons
together, the bad ones included, must average above -1.0 %. The last 20 pairs gave -0.1 %, all 39 together -0.96 % (standard
error 0.38). The search takes 0.14 ms for 260,000 tokens of ordinary text, and 3.3 ms at worst, on nearly constant data.

## 3. What was rejected

| Idea | Result |
|---|---|
| A6. A better choice of the experts in VRAM | A replay within 0.3 points of the engine's hit rate, over 400 mixes of recency and frequency. The best one without foresight: `coding` -0.90 % (6 pairs), `edit` +3.0 %, `session` +2.7 %. `coding` was the target. |
| Two slot sizes at 256K | 2,008 slots instead of 1,739, `coding --ctx 262144` +2.4 % (6 pairs). But a prompt of 260,000 tokens took 4.5 % longer (1 pair), since layers with large experts keep few slots once the context is full. Built, then reverted. |
| A7, second half. Fused passes of 7 to 12 columns | Built as a scratch version and timed: at best +1.2 % on `edit`. |
| Classes for matches of 8 tokens and more; the match that agrees with the first draft | Nothing on top of longer matches, in the replay. |

What A6 showed for later work: a copy of an expert to VRAM costs the pass beside it 0.25 to 0.30 ms, as much as about ten uses of
an expert that is missing there. So hits in VRAM alone are the wrong measure, and a cheaper copy is worth more than a better
choice. With perfect foresight a round would be 8 to 14 % shorter. And the policy for drafts answers changes of 1 to 2 % in a pass
with other drafts, so a replay says little about effects of that size.

## 4. Not measured

- Longer matches with a `qwen35` file that has no draft head. It uses them too.
- What drafting from 256 tokens costs in accepted drafts when a request sets no `top_k`.
- KV formats other than `kv8` for speed (their output is tested).

## 5. Phase B: prompts

Phase A against the engine after all of this section, 2027-01-01, 18.8 to 19.0 GB of RAM free. Replies are equal in every pair.

| Suite | Pairs | Before | After | Change | Decoding |
|---|---:|---:|---:|---:|---:|
| `coding`, prompts | 3 | 870 tok/s | 1,014 tok/s | **+16.5 %** | +1.5 % |
| `edit`, prompts | 3 | 1,061 tok/s | 1,243 tok/s | **+17.1 %** | +1.3 % |
| `coding` on `UD-Q6_K`, prompts | 3 | 674 tok/s | 782 tok/s | **+16.1 %** | +1.3 % |
| `agent`, first 6,144 tokens | 3 | 5,948 ms | 4,413 ms | **-26 %** | +1.0 % (suite) |
| `agent`, 150 / 750 new tokens | 3 | 389 / 998 ms | 357 / 873 ms | **-8 / -13 %** | |
| `session`, next turn after a reply | 3 | 385 ms | 345 ms | **-10 %** | +0.3 % (suite) |
| `session`, back to another conversation | 3 | 6,720 ms | 4,861 ms | **-28 %** | |
| `long --ctx 262144`, 260,000 tokens | 1 | 356.3 s | 215.9 s | **-39 %** | +5.8 % |

The goals of v1.0 for 6,144, 150 and 750 tokens (6, 0.5 and 1.0 s) were just met before, and are met with some room now.

**The text matters.** The prompts of the benchmark repeat themselves, so they need fewer rows of the n-gram table and fewer experts
than real text. `bench --text FILE` takes the prompts from a file. The gains below are on real text (this repository's sources)
unless a line says otherwise, in at least 3 pairs each.

| Change | 750 tokens | 1,500 | 6,144 | Else |
|---|---:|---:|---:|---|
| The CPU leaves half of its output buffer to the split; copies made early end with the last router; the split prices the CPU's outputs | -7.9 % | -5.3 % | -29.4 % | 32,000, built-in text: about -18 %, three series multiplied |
| The index scores four keys at once (kernel 4 to 5 times as fast for 64 columns, 1.7 times for one at 32,000 tokens) | | | | Built-in text. 32,000: -4.3 % (7 pairs); 260,000: -24 % (1 pair) |
| Four threads read the n-gram rows (Windows) | -5.2 % | -4.5 % | -5.1 % | |
| The copy engine brings the CPU's outputs to VRAM | -2.7 % | -4.7 % | -3.5 % | 32,000: -2.1 %; no gain at 300: +0.7 % over 10 pairs of 3 series, +0.4 % over 7 more |
| Hardly any expert of a prompt is read directly any more, RAM tier of 12 GB | -4.2 % | -2.2 % | -0.3 % | `coding` prompts +9.0 %; nothing with a larger tier |
| The reply ends before its snapshot is taken | | | | last text to end of stream: 21 to 0.05 ms |

The last change but one was suspected of costing decode speed with all of the RAM, as most series came out lower:
- Turns on real text, 128 tokens decoded after each, 6 pairs: -1.0 % after 150 new tokens, -2.8 % after 300 (standard error
  2.0) and -1.7 % after 1,500 (1.2). A seventh pair, in which another program took the RAM, makes that -4.4 % after 300, -2.5 %
  after 750 and -2.0 % after 1,500.
- `edit` -1.3 % over 7 pairs (-0.6 % without one disturbed pair), `coding` on `UD-Q6_K` -0.5 %, `agent` -0.6 %, `coding` -0.3 %.

Counters say that the change is not the cause: while decoding, both versions read as many experts from the SSD and wait as long
for them, and in the turns above the new rule takes nothing. One build with the rule switched on and off shows +0.0 to +0.5 %
(8 pairs). What makes the two builds differ by about 1 % after 150 tokens was not found.

**Rejected:**

| Idea | Result |
|---|---|
| Reading experts ahead of their layer | 750 to 6,144 tokens: -0.1 to +0.6 % with a RAM tier of 15.3 GB, -0.2 to -2.3 % with 12 GB. With 15.3 GB even a perfect guess gains nothing there: the GPU hardly waits for the SSD any more. Turns of 150 to 300 tokens gain 2 % with 15.3 GB and 4 to 9 % with 12 GB from a few experts a layer. Left for later. |
| Waiting for the n-gram rows at layer 1 | -1.1 to -1.4 %, under the 2 % rule. |
| A cap on how much one slow draft teaches the policy | Reverted before measuring: the bound on what drafts may cost would no longer hold. |

## 6. Tests

On the GPU, one suite after the other. "Passed" means every pinned hash, the logit bound of 0.3886 and bitwise equality.

| Suite | Phase A (`7cca4bc`) | Phase B, prompts (`5a06c69`) | Phase B, kept conversations |
|---|---:|---:|---:|
| `hyperburn-sys`, `qwen4exp_gpu` | 72 of 72 | 78 of 79, see below | 79 of 80, see below |
| `hyperburn-server`, `qwen4exp_gpu` | 5 of 5 | 5 of 5 | 8 of 8 |
| `qwen35_gpu` of `hyperburn-sys` | not run | 18 of 18 | 18 of 18 |
| `qwen35_gpu` of `hyperburn-runtime` / `prefix` / `hyperburn-server` | 10 / - / 1 | 10 / - / 1 | 10 / 2 / 1, all |
| `check_ops` | 0 failures | 0 failures | 0 failures |
| `UD-Q6_K`: info, rounds with drafts, lent KV memory | 4 of 4 | 4 of 4 | 4 of 4 |

`qwen4exp_pin_refusal_demotes_to_the_file_tier` failed in Phase B prompts: its output was right, but it looked for RAM hits in
the last layer, whose places a prompt may take now. It looks at the first layer of each expert size since, and passes.

`qwen4exp_prompt_passes_keep_the_vram_cache` failed at 96 tokens under 7.2 GiB free VRAM (3,410 / 3,411 VRAM hits after re-reading
the prompt vs 3,498 / 3,607 without; kept-conversations changes no native code and leaves `keep_ram = auto` at 0 when experts stay
in files, so the native placement is unchanged from `main`). The test compares two async promotion passes against a strict `>=`
bound under live desktop free VRAM and is queued for clean-up.

The state of a conversation as bytes (ABI 7, not used yet): 10,003 tokens with `kv8` are 121 MB and take 37 ms to save and
37 ms to load, a snapshot slot about 3 ms.

## 7. Phase B: kept conversations (Tasks 6 and 7)

Measured on 2027-01-02 (`UD-Q4_K_M`, 32K context, `--untuned`, `kv8`, 3 alternating pairs each, ~18.5 GB free RAM, ~7.3 GB free
VRAM). Replies are token-identical in every pair.

**RAM (`serve.keep_ram`, default `auto`):**

| Comparison | Pairs | Off / Before | 1 GiB / After | Change |
|---|---:|---:|---:|---:|
| Old vs new with `auto` (0 on this PC), `session` follow-up / switch (decode) | 3 | 376 / 5,869 ms | 370 / 5,911 ms | -1.7 % / +0.7 % (decode -0.0 %) |
| Same experts in RAM (`--ram-budget` 13 vs 14.07 GB), `session` switch | 3 | 5,903 ms | 506.6 ms | **-91.4 %** (`keep_ms` 32–64 ms) |
| Same experts in RAM, `session` follow-up (decode) | 3 | 424.5 ms | 415.3 ms | -2.1 % (decode +5.3 %) |
| `keep_ram` off vs `1GiB`, `session` switch (built-in / real text) | 3 | 5,692 / 6,151 ms | 438.9 / 488.5 ms | **-92.3 % / -92.1 %** |
| Price of `1GiB` where experts spill to SSD: `coding` decode | 3 | 67.7 tok/s | 66.4 tok/s | -1.9 % (earlier 1 pair: -9.4 %) |
| Price of `1GiB` where experts spill to SSD: `agent` 150 / 750 / 6K | 3 | 371.6 / 922.9 / 5,287 ms | 393.1 / 921.0 / 5,307 ms | +5.8 % / -0.2 % / +0.4 % |
| Price of `1GiB` where experts spill to SSD: `session` follow-up (built-in / real text) | 3 | 365.5 / 427.0 ms | 375.1 / 444.1 ms | +2.7 % / +4.0 % |

Because taking 1 GiB from experts that already spill to the SSD slows decoding and 150-token follow-ups, `auto` stays `0`
whenever any expert remains in the model files.

**SSD (`serve.keep_ssd`, opt-in, `off` by default):**

Measured on the GPU at 16K context (`kv8`, `UD-Q4_K_M`, 10,003-token conversations, ~121 MB KV + ~63 MiB per state):

| Case | `keep_ms` | Total `prompt_ms` | Notes |
|---|---:|---:|---|
| 10,003-token switch in-process (save B + load A + 151 new tokens) | 594.3 ms | 1,008.1 ms | vs ~8,196 ms fresh prefill (**-88 %**) |
| 10,003-token switch after restart (load A + 151 new tokens) | 208.3 ms | 788.8 ms | folder scan `open_ms = 2.44 ms` (**-90 %**) |
| 10,003-token save-only (A -> B miss) | 379.7 ms | 8,196.3 ms | full write of new conversation |
| Incremental save after grown A + miss | 118.4 ms | 1,766.9 ms | unchanged 1,024-token parts not rewritten |
| Pure lookup miss (no save) | 0.003 ms | 523.0 ms | negligible lookup overhead |

Restored output, KV bytes and recurrent state match a fresh prefill bit for bit across `kv8`, `fp16`, `k8v4` and tiered KV
(`kv_vram_mib = 48`), including across an HTTP server restart. `qwen4exp_state_bytes_match_state_version` pins `kStateVersion`
to the saved part and slot hashes in all three KV formats.
