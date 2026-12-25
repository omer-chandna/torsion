# qwen4exp: reference facts for the M3 port (2026-12-18)

What an engineer porting Qwen4 35B-A3B (`qwen4exp`) to CUDA needs, read from the two GGUF files Torsion's catalog
points to and from the llama.cpp build that is the reference for the M3 gate. Supersedes the qwen4exp facts in the
design (§6.8, §6.11), which were read from the Q6_K header alone; corrections to the design are marked **[corrects
§x]**.

**Sources**
- llama.cpp `b13259` (`8d406b03c`), the pin for Qwen4 (`docs/perf/2026-12-14-baselines.md`), at
  `$LLAMA_CPP` (the source tree; `$LLAMA_CPP_BIN` is its `build/bin`). Citations without a directory are under its
  `src/`: `qwen4exp.cpp` is `src/models/qwen4exp.cpp`. `ggml-cuda/...` is `ggml/src/ggml-cuda/...`.
- The GGUF headers (metadata and the full tensor table; no tensor data read) of
  `%LOCALAPPDATA%/torsion/models/unsloth__Qwen4-35B-A3B-GGUF/UD-{Q4_K_M,Q6_K}/Qwen4-35B-A3B-UD-*-0000{1,2}-of-00002.gguf`
  (the folder `torsion pull` uses: `crates/torsion-cli/src/paths.rs`). Both files: GGUF v3, 70 metadata keys,
  912 tensors (911 in shard 1, `per_layer_token_embd.weight` alone in shard 2), alignment 32.
- Torsion at `1cb8966` (`feat/m2-qwen35-engine`).
- Not consulted: the Hugging Face `transformers` implementation (no checkout available offline). What is known of
  it comes from llama.cpp's comments, quoted where relevant.

Notation: `d = 2048` (hidden), `hc = 4` (hyper-connection streams), `D = hc*d = 8192`. A matrix "`W` [K → N]" reads
K inputs and writes N outputs; GGUF lists its dims as `[K, N]` (ne0 = K). "RMSNorm(x)·w" is
`x / sqrt(mean(x²) + eps) * w` in f32 (`ggml_rms_norm`, `llama-graph.cpp:2043`); `eps = 1e-6` everywhere (from
`qwen4exp.attention.layer_norm_rms_epsilon` = 9.999999974752427e-07, read at `qwen4exp.cpp:30`). σ is the logistic
sigmoid, `silu(x) = x·σ(x)`.

---

## 1. Hyperparameters

All keys are prefixed `qwen4exp.`. Identical in both files (the only metadata difference is `general.file_type`,
15 vs 18).

| Key | Value | Meaning / where llama.cpp reads it |
|---|---|---|
| `block_count` | 41 | 40 trunk layers + 1 MTP layer (`nextn_predict_layers` = 1); `n_layer()` = 40 |
| `context_length` | 1048576 | max positions; no rope-scaling keys in the file |
| `embedding_length` | 2048 | d |
| `attention.head_count` / `head_count_kv` | 16 / 2 | GQA ratio **8** |
| `attention.key_length` / `value_length` | 256 / 256 | full-attention head dim |
| `rope.dimension_count` | 64 | partial RoPE: first 64 of each head's dims |
| `rope.dimension_sections` | [11, 11, 10, 0] | M-RoPE sections (i32 array); rope type IMROPE (`llama-model.cpp:4037`) |
| `rope.freq_base` | 1e7 | θ |
| `attention.layer_norm_rms_epsilon` | 1e-6 | every norm in the model |
| `expert_count` / `expert_used_count` | 256 / 8 | routed experts |
| `expert_feed_forward_length` | 512 | routed expert FFN width |
| `expert_shared_feed_forward_length` | 512 | shared expert FFN width |
| `ssm.conv_kernel` | 4 | GDN causal conv |
| `ssm.state_size` | 128 | GDN head dim (k and v) |
| `ssm.group_count` | 16 | GDN key heads |
| `ssm.time_step_rank` | 32 | GDN value heads |
| `ssm.inner_size` | 4096 | 32 × 128 |
| `attention.recurrent_layers` | bool[41]: false at 3, 7, …, 39 and 40 | GDN layers; read first, `full_attention_interval` (4) only as fallback (`qwen4exp.cpp:154-161`) |
| `full_attention_interval` | 4 | |
| `hyper_connection.count` | 4 | hc (`qwen4exp.cpp:46`) |
| `hyper_connection.low_rank` | 256 | HC bottleneck (`qwen4exp.cpp:47`) |
| `attention.indexer.head_count` | 4 | QSA indexer heads |
| `attention.indexer.key_length` | 128 | indexer head dim |
| `attention.indexer.top_k` | 2048 | token budget; selected as 2048/4 = **512 blocks** |
| `attention.compress_ratios` | i32[41]: 4 at 3, 7, …, 39, 40; else 0 | block size (`indexer_kpool`) of the QSA layers (`qwen4exp.cpp:63-80`) |
| `ple.layers` | [1] | the n-gram embedding is injected at layer 1 (a GDN layer, required: `qwen4exp.cpp:163-168`) |
| `ple.ngram_size` | 3 | |
| `ple.heads_per_ngram` | 8 | heads = (3−1)·8 = 16 (`qwen4exp.cpp:123-128`) |
| `ple.conv_kernel` | 4 | PLE depthwise conv taps |
| `ple.eos_token_id` | 248044 (`<\|endoftext\|>`) | resets the n-gram window (not the tokenizer EOS) |
| `ple.image_token_id` | 248056 | stands in for image embeddings; unused for text |
| `embedding_length_per_layer_input` | 128 | row width of the n-gram table (`ple_head_dim`) |
| `ple.layer_multipliers` | u64 [23703573157769, 20109073645365, 8052911324071] | hash multipliers |
| `ple.head_offsets` | u64[16], 0, 10000019, … 150002747 | first table row of each head |
| `ple.head_vocab_sizes` | u64[16], 10000019 … 10000339 (primes) | rows per head |

Not in the file, so default: `expert_weights_scale` 0 (no scaling), `expert_weights_norm_eps` 0 (clamp instead),
`expert_group_count` 0, `attention.scale` 0 (→ 1/√256), no swiglu clamps (`llama-model.cpp:1712`), no rope
scaling.

Tokenizer keys: `tokenizer.ggml.model` gpt2, `pre` **qwen4**, 248320 tokens, 247587 merges, `eos_token_id` 248046
(`<|im_end|>`), `padding_token_id` 248044, `add_bos_token` false, `add_eos_token` false. `general.sampling.*`:
top_k 20, top_p 0.95, temp 1.0.

## 2. Tensors

Layer kinds: GDN layers L ∈ {0,1,2, 4,5,6, …, 36,37,38} (30), full-attention layers A ∈ {3,7,…,39} (10), MTP
layer 40 (full attention). There is **no `attn_norm`, `post_attention_norm`, `ffn_norm` or `output_norm`**: the
hyper-connection mixers carry the norms (`qwen4exp.cpp:190`, `:581`). Separate gate and up expert tensors (no merged
`ffn_gate_up_exps`); full-attention q/k/v are separate tensors; GDN uses the merged `attn_qkv_gate` and
`ssm_beta_alpha`.

### 2.1 Per-tensor table

Type columns: Q4_K_M file | Q6_K file. Shape as GGUF dims [K, N] (or [K, N, experts]).

| Tensor | Shape | Q4_K_M | Q6_K | Layers |
|---|---|---|---|---|
| `token_embd.weight` | [2048, 248320] | Q5_K | Q6_K | — |
| `output.weight` (LM head, not tied) | [2048, 248320] | Q8_0 | Q8_0 | — |
| `output_hc_norm.weight` | [8192] | F32 | F32 | — |
| `output_hc_down.weight` | [8192, 256] | Q8_0 | Q8_0 | — |
| `output_hc_up.weight` | [256, 8192] | Q8_0 | Q8_0 | — |
| `per_layer_token_embd.weight` (shard 2) | [128, 160003584] | **IQ4_NL** | Q8_0 | — |
| `blk.N.hc_{attn,ffn}_norm.weight` | [8192] | F32 | F32 | all 41 |
| `blk.N.hc_{attn,ffn}_down_inject.weight` | [8192, 260] | Q8_0 (L40: Q5_K) | Q8_0 | all 41 |
| `blk.N.hc_{attn,ffn}_up.weight` | [256, 8192] | Q8_0 (L40: Q5_K) | Q8_0 | all 41 |
| `blk.N.attn_qkv_gate.weight` | [2048, 12288] | Q8_0 | Q8_0 | GDN |
| `blk.N.ssm_beta_alpha.weight` | [2048, 64] | Q8_0 | Q8_0 | GDN |
| `blk.N.ssm_conv1d.weight` | [4, 8192] | F32 | F32 | GDN |
| `blk.N.ssm_dt.bias`, `blk.N.ssm_a` | [32] | F32 | F32 | GDN |
| `blk.N.ssm_norm.weight` | [128] | F32 | F32 | GDN |
| `blk.N.ssm_out.weight` | [4096, 2048] | Q8_0 | Q8_0 | GDN |
| `blk.N.attn_q.weight` (q and gate interleaved per head) | [2048, 8192] | Q8_0 (L40: Q5_K) | Q8_0 | A, 40 |
| `blk.N.attn_k.weight`, `attn_v.weight` | [2048, 512] | Q8_0 (L40: Q5_K) | Q8_0 | A, 40 |
| `blk.N.attn_output.weight` | [4096, 2048] | Q8_0 (L40: Q5_K) | Q8_0 | A, 40 |
| `blk.N.attn_{q,k}_norm.weight` | [256] | F32 | F32 | A, 40 |
| `blk.N.indexer.q_proj.weight` | [2048, 512] | BF16 | BF16 | A, 40 |
| `blk.N.indexer.k_proj.weight` | [2048, 128] | BF16 | BF16 | A, 40 |
| `blk.N.indexer.{q,k}_norm.weight` | [128] | F32 | F32 | A, 40 |
| `blk.1.ple_key.weight` | [2048, 8192] | BF16 | BF16 | 1 |
| `blk.1.ple_value.weight` | [2048, 2048] | BF16 | BF16 | 1 |
| `blk.1.ple_norm_{key,query,conv}.weight` | [8192] | F32 | F32 | 1 |
| `blk.1.ple_conv1d.weight` | [4, 8192] | **F16** | F16 | 1 |
| `blk.N.ffn_gate_inp.weight` (router) | [2048, 256] | F32 | F32 | all 41 |
| `blk.N.ffn_gate_inp_shexp.weight` (shared gate) | [2048] | F32 | F32 | all 41 |
| `blk.N.ffn_{gate,up}_shexp.weight` | [2048, 512] | Q8_0 (L40: Q5_K) | Q8_0 | all 41 |
| `blk.N.ffn_down_shexp.weight` | [512, 2048] | Q8_0 (L40: Q5_K) | Q8_0 | all 41 |
| `blk.N.ffn_{gate,up}_exps.weight` | [2048, 512, 256] | see 2.2 | see 2.2 | all 41 |
| `blk.N.ffn_down_exps.weight` | [512, 2048, 256] | see 2.2 | see 2.2 | all 41 |
| `blk.40.nextn.eh_proj.weight` | [4096, 2048] | Q5_K | Q8_0 | 40 |
| `blk.40.nextn.enorm.weight` | [2048] | F32 | F32 | 40 |
| `blk.40.nextn.hnorm.weight` | [8192] | F32 | F32 | 40 |
| `blk.40.nextn.hc_head_norm.weight` | [8192] | F32 | F32 | 40 |
| `blk.40.nextn.hc_head_{down,up}.weight` | [8192, 256] / [256, 8192] | Q5_K | Q8_0 | 40 |

The trunk's dense weights are Q8_0 in **both** files (the two files differ only in `token_embd`, the experts, the
MTP layer and the n-gram table). Norm gammas are stored already folded to `(1 + w)` (`qwen4exp.cpp:376`).

### 2.2 Routed experts per layer **[corrects §6.11 for Q4_K_M]**

| Layers | Q4_K_M gate / up | Q4_K_M down | Q6_K gate / up | Q6_K down |
|---|---|---|---|---|
| 0-7 | **IQ4_XS** | Q5_K | Q5_K | Q6_K |
| 8-15 | Q4_K | Q5_K | Q5_K | Q6_K |
| 16-31 | Q4_K | Q5_K | Q6_K | Q6_K |
| 32-39 | Q5_K | Q6_K | Q6_K | Q6_K |
| 40 (MTP) | Q5_K | Q5_K | Q8_0 | Q8_0 |

Layout: `ffn_gate_exps` [2048, 512, 256] is 256 consecutive [512 rows × K 2048] matrices; `ffn_down_exps`
[512, 2048, 256] is 256 consecutive [2048 rows × K 512] matrices. Expert e of a tensor is one contiguous slice at
`e × slice_bytes`.

| Slice | IQ4_XS | Q4_K | Q5_K | Q6_K | Q8_0 |
|---|---:|---:|---:|---:|---:|
| gate or up (512 × 2048) | 557,056 | 589,824 | 720,896 | 860,160 | 1,114,112 |
| down (2048 × 512) | — | — | 720,896 | 860,160 | 1,114,112 |

One expert (gate + up + down):

| Layers | Q4_K_M | Q6_K |
|---|---:|---:|
| 0-7 | 1,835,008 B | 2,301,952 B |
| 8-15 | 1,900,544 B | 2,301,952 B |
| 16-31 | 1,900,544 B | 2,580,480 B |
| 32-39 | 2,301,952 B | 2,580,480 B |
| 40 (MTP) | 2,162,688 B | 3,342,336 B |

Per layer (256 experts): Q4_K_M 469.8 MB (0-7), 486.5 MB (8-31), 589.3 MB (32-39), 553.6 MB (40); Q6_K
589.3 MB (0-15), 660.6 MB (16-39), 855.6 MB (40). Per token, 8 experts × 40 trunk layers read **629.7 MB** (Q4_K_M)
or **790.1 MB** (Q6_K).

Alignment: every slice size is a multiple of 4096, but the expert tensors start at file offsets ≡ 1120 (mod 4096)
(120 of 123 tensors; 3168 for the other 3) in both files, so a direct-I/O read of one slice spans
`slice_bytes/4096 + 1` pages.

### 2.3 Sizes by class (bytes; shard 1 + shard 2)

| Class | Q4_K_M | Q6_K |
|---|---:|---:|
| Routed experts, trunk (40 layers) | 20,149,436,416 | 25,283,264,512 |
| Routed experts, MTP | 553,648,128 | 855,638,016 |
| n-gram table `per_layer_token_embd` | 11,520,258,048 | 21,760,487,424 |
| `token_embd` | 349,634,560 | 417,177,600 |
| Trunk dense, total | 2,560,365,056 | 2,560,365,056 |
| – of which GDN (`attn_qkv_gate`, `ssm_*`) | 1,077,680,640 | same |
| – `output` | 540,344,320 | same |
| – hyper-connections (40 layers + `output_hc_*`) | 366,411,776 | same |
| – full attention (q/k/v/o, norms) | 289,689,600 | same |
| – shared experts | 134,021,120 | same |
| – routers (F32) + shared gates | 83,886,080 | same |
| – PLE (`ple_*`, layer 1) | 42,106,880 | same |
| – indexer | 26,224,640 | same |
| MTP dense (layer 40 non-expert) | 40,238,080 | 59,530,240 |
| **File total** | 35,173,580,288 | 50,936,462,848 |

The catalog's `dense_bytes` = trunk dense + MTP dense, `expert_bytes` = trunk + MTP experts, `table_bytes` = n-gram
table + `token_embd` (all three match the catalog exactly). The "20.7 GB of experts" in §2 includes the 0.55 GB of
MTP experts; the trunk's are 20.15 GB.

n-gram table rows: 128 values = 72 B (IQ4_NL: 4 blocks × 18 B) in Q4_K_M, 136 B (Q8_0) in Q6_K. Shard 2's data
starts at byte 192; row r is at `192 + r × row_bytes`. **[corrects §6.5: "16 rows × 136 B" holds for Q6_K only.]**

---

## 3. Forward pass, in execution order

Per token column t at position p (text: M-RoPE position [p, p, p, 0], `llama-batch.cpp:200-213`). All activations
f32.

### 3.1 Inputs

1. `x0 = dequant(token_embd[tok])` (d floats). `build_inp_embd` (`qwen4exp.cpp:490`), no scaling.
2. `R = [x0, x0, x0, x0]` — the residual is four streams [d, hc] (`qwen4exp.cpp:504-507`, "hc_init").
3. n-gram rows (needed at layer 1), §3.6.

### 3.2 Hyper-connection mix (`build_hc_mix`, `qwen4exp.cpp:362-433`)

Used before every block. Inputs: the residual `R` [d, hc]; per module: `γ` [D] (`hc_*_norm`), `W_di` [D → 260]
(`hc_*_down_inject`), `W_up` [256 → D] (`hc_*_up`). Stream s occupies flat indices `s·d .. s·d+d−1`.

```
xn[:, s]   = RMSNorm(R[:, s]) · γ[s·d : s·d+d]          # per-stream norm over d (qwen4exp.cpp:377-381)
y          = W_di · flat(xn) / hc                       # 260 outputs, one GEMV, scaled by 1/4 (386-391)
lo         = silu(y[0:256])                             # 398
inject     = y[256:260]                                 # 4 values, kept for the combine (393)
g          = W_up · lo                                  # D outputs (399)
cur        = (1/hc) · Σ_s xn[:, s] ⊙ σ(g[s·d : s·d+d])  # (402-424; ggml_dsv4_hc_pre_gated is the same sum)
```

Return `cur` [d] (the block input) and `inject` [4]. The output head's mixer (`output_hc_*`, and
`nextn.hc_head_*` in the MTP) is the same with `W_down` [D → 256] alone and no inject (`qwen4exp.cpp:396`).
In llama.cpp the unfused path sums the four streams in order s = 0, 1, 2, 3, then scales (`:414-423`).

### 3.3 Hyper-connection combine (`build_hc_combine`, `qwen4exp.cpp:435-463`)

```
R[:, s] = R[:, s] + block_out · (2·σ(inject[s]))       # s = 0..3
```

### 3.4 One trunk layer l (`qwen4exp.cpp:512-568`)

```
if l == 1:            R = PLE(R)                                   # 519-521, §3.6
(a, inj_a)          = hc_mix(R, hc_attn_norm, hc_attn_down_inject, hc_attn_up)
o                   = GDN(a) if l is linear else Attn(a)            # 534-538
R                   = combine(R, o, inj_a)                          # 550
(f, inj_f)          = hc_mix(R, hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up)
o                   = MoE(f) + SharedExpert(f)                      # 561, §3.9
R                   = combine(R, o, inj_f)                          # 564
```

**The hidden state for §6.5's lookahead** is `R` after layer l (`l_last`, [d × 4] = 8192 floats): it is what the
next layer's input norm (the grouped RMSNorm inside its `hc_attn` mix) reads. Layer l+1's router does not read `R`
directly: it reads the output of layer l+1's `hc_ffn` mix, which itself follows layer l+1's attention combine. So
"router of L+1 applied to h_L" means: run the `hc_ffn` mix of layer L+1 on h_L (norm with `hc_ffn_norm`, the
[8192 → 260] and [256 → 8192] GEMVs, sigmoid-gated mean), then `ffn_gate_inp` of L+1. That reads ~4.5 MB of Q8_0
and 2 MB of F32 router per predicted layer. llama.cpp's own drafter-facing summary of a layer input is the plain
stream mean (`hc_stream_mean`, `qwen4exp.cpp:347-358, 513-517`), which skips the norm.

### 3.5 Output (`qwen4exp.cpp:570-592`)

```
h_nextn = flat(R)                                     # 8192, kept for the MTP head (571)
cur     = hc_mix(R, output_hc_norm, output_hc_down, output_hc_up)   # the final norm (582-585)
logits  = output · cur                                # Q8_0 [2048 → 248320], no softcap, no scale (590)
```

### 3.6 N-gram / per-layer embedding (PLE), layer 1

**Row selection** (host side in llama.cpp, `qwen4exp.cpp:1404-1503`). For the token at sequence rank i with id
`c0`, predecessors `c1` (one back) and `c2` (two back), taken from the sequence's own cached tokens (the attention
cache cells' `ext.tok`, `llama-kv-cache.cpp:2159`, `qwen4exp.cpp:1463`; tokens of the current batch count too):

```
ctx[0] = c0
cut = false
for s in 1..2:
    t = cut ? NULL : c_s                       # NULL before the sequence start
    cut = cut || t is NULL || t == 248044      # ple.eos_token_id; c0 itself never cuts (1468)
    ctx[s] = cut ? 248044 : t
for n in 2..3:                                  # bigram heads 0-7, trigram heads 8-15
    mixed = (u64)ctx[0]*M[0]  ^ ... ^  (u64)ctx[n-1]*M[n-1]      # wrapping u64 multiply, xor
    for g in 0..7:  h = (n-2)*8 + g
        row[h] = (i32)(mixed % V[h] + O[h])      # V = head_vocab_sizes, O = head_offsets
```

So the first token of a sequence hashes `[c0, EOS, EOS]`, the second `[c1', c0', EOS]`, and an `<|endoftext|>`
anywhere in the window resets everything at or before it. `<|im_end|>` (248046) does not reset.

**Gather** (`build_inp_ple`, `qwen4exp.cpp:1540-1561`): `e = [dequant(table[row[0]]), …, dequant(table[row[15]])]`,
2048 floats with head h at `h·128 .. h·128+127`. No per-tensor scale in these files.

**Injection** (`build_ple`, `qwen4exp.cpp:1563-1647`), before layer 1's `hc_attn` mix, with `R` the residual
after layer 0:

```
key   = ple_key · e                     # BF16 [2048 → 8192], viewed [d, hc]
value = ple_value · e                   # BF16 [2048 → 2048]
kn[:, s] = RMSNorm(key[:, s]) · ple_norm_key[s·d : …]
qn[:, s] = RMSNorm(R[:, s])   · ple_norm_query[s·d : …]
sc[s]  = (Σ_i kn[i, s]·qn[i, s]) / sqrt(2048)
gate[s] = σ( sign(sc[s]) · sqrt(max(|sc[s]|, 1e-6)) )           # sign(0) = 0 → 0.5 (1587-1588)
gv[:, s] = value · gate[s]
nv[:, s] = RMSNorm(gv[:, s]) · ple_norm_conv[s·d : …]          # flat 8192 channels
conv[c]  = Σ_{k=0..3} w[k, c] · nv_hist[c, t − (3−k)·3]        # depthwise, dilation 3 (= ngram_size), w F16 [4, 8192]
R = R + gv + silu(conv)                                         # 1642-1646
```

The conv history is the previous 9 tokens' `nv` (8192 channels each), zero at sequence start, kept as a row of the
recurrent cache (`hparams.ple_conv_state()` = 9 × 8192 floats, `llama-hparams.cpp:283-290`;
`qwen4exp.cpp:1606-1617`). It needs the same snapshot / rollback treatment as the GDN conv state.

### 3.7 Gated DeltaNet layer (`build_layer_attn_linear`, `qwen4exp.cpp:1216-1346`)

Input `a` = the `hc_attn` mix output (there is no attention RMSNorm).

```
qkvz  = attn_qkv_gate · a          # Q8_0 [2048 → 12288]: rows 0..8191 = qkv (conv channels), 8192..12287 = z (701-707)
ba    = ssm_beta_alpha · a         # Q8_0 [2048 → 64]: rows 0..31 = beta, 32..63 = alpha (1241-1249)
beta  = σ(ba[0:32])
g     = softplus(ba[32:64] + ssm_dt.bias) · ssm_a             # ssm_a = −exp(A_log) (1263-1267)
conv  = silu(causal_conv1d_k4(qkv, ssm_conv1d))               # 8192 channels, 3-token state (1281-1291)
q = conv[0:2048] (16 heads × 128), k = conv[2048:4096], v = conv[4096:8192] (32 heads × 128)   (1299-1315)
q, k  = q / sqrt(Σq² + 1e-6), k likewise   per head            # build_gdn_l2_norm, models/models.h:14-18
o     = gated delta rule (llm_build_delta_net_base::build_recurrent_attn, models/delta-net-base.cpp:287)
y     = RMSNorm(o per value head, 128) · ssm_norm  ⊙  σ(z)     # SIGMOID, not silu (723-733)
out   = ssm_out · y                # Q8_0 [4096 → 2048]
```

**Difference from Qwen3.5's GDN (llama.cpp `models/qwen35.cpp`) and from Torsion's `qwen35` engine:** the only
numerical difference is the output gate, `σ(z)` instead of `silu(z)` (`qwen4exp.cpp:728` vs `qwen35.cpp:292`;
Torsion `k_gated_norm` computes `zz * sigmoidf(zz)`, `native/engines/qwen35/qwen35_cuda.cu:775`). The delta rule,
conv, l2 norm, decay and beta are the same shared code. Layout differences for the loader: merged `[qkv | z]` and
`[beta | alpha]` matrices (Torsion's qwen35 loads separate `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`:
`qwen35_cuda.cu:2811-2814`; note the merged order is beta first); hidden 2048 instead of 4096. Head counts
(16 key / 32 value heads of 128) and conv width 8192 are those of Qwen3.8 9B.

### 3.8 Gated full-attention layer with the QSA indexer (`build_layer_attn`, `qwen4exp.cpp:1138-1214`)

Input `a` = the `hc_attn` mix output; the indexer reads the same `a` (`:1148`).

**Attention proper:**

```
QG = attn_q · a                      # [2048 → 8192]; head h: q = QG[h·512 : h·512+256], gate = QG[h·512+256 : h·512+512]
K  = attn_k · a, V = attn_v · a      # 2 heads × 256 each
q_h = RMSNorm(q_h) · attn_q_norm ; k_j = RMSNorm(k_j) · attn_k_norm     # per head, 256 (1169, 1173)
q, k: RoPE (IMROPE, NeoX pairing (i, i+32) on dims 0..63, θ_i = p·1e7^(−2i/64); dims 64..255 untouched)   (1186-1187)
store k, v (fp16 cache)
o_h = Σ_j softmax_j(q_h·k_j / 16) v_j     over the cells S_t selected below; KV head = h / 8
y  = o ⊙ σ(gate)                     # elementwise per dim (1204-1208)
out = attn_output · y                # [4096 → 2048]
```

For text, IMROPE with equal t/h/w positions is plain NeoX RoPE over the first 64 dims (`ggml-cuda/rope.cu:204-216,
294`; `ggml.h:1758`): the same rotation as Torsion's qwen35 `k_attn_prep` ("NeoX RoPE on the first n_rot dims").

**Indexer keys, every token, every QSA layer** (`build_qsa_sel`, `qwen4exp.cpp:899-1056`):

```
k_raw = indexer.k_proj · a                                     # BF16 [2048 → 128]; no norm, no RoPE (916-917)
cache row (type_k, fp16 by default) = [k_raw | 0…0]            # 256 halves per token per layer (920-922)
```

Blocks ("pools") are 4 consecutive tokens of the sequence in order, starting at its first token (block b = ranks
4b..4b+3; `kpool_by_order`, `llama-memory-hybrid-idx.cpp:446-451`). When a block completes, its pooled key is
formed once and stored in the pooled half of its last member's row (`:604-616`, `qwen4exp.cpp:927-947`):

```
pk = ((k0 + k1) + k2 + k3) · 0.25      # k_i = the four raw keys as read back from the fp16 cache (931-937)
pk = RMSNorm(pk) · indexer.k_norm
pk = RoPE(pk) at the position of the block's FIRST member       # same IMROPE/n_rot 64 on a 128-dim head: dims 0..63 rotate
store pk as fp16
```

**Indexer query and score, per token** (`qwen4exp.cpp:952-961`):

```
iq_h = RMSNorm(indexer.q_proj · a  [head h of 4, 128 dims]) · indexer.q_norm,  RoPE at p
score[b] = (1/sqrt(128)) · Σ_{h=0..3} max(iq_h · pk_b, 0)   + mask[b]      # ggml_lightning_indexer, ggml-cpu/ops.cpp:12988-12996
mask[b] = 0 if block b is visible to the token, −inf otherwise
```

A token at sequence rank r sees blocks `b < floor((r+1)/4)` (the completed ones, including its own block if r ≡ 3
mod 4) (`llama-memory-hybrid-idx.cpp:971-975`). Its **tail** is its own incomplete block: the `(r+1) mod 4` tokens
r, r−1, … (0 to 3 tokens) (`:993-1012`).

**Selection** (`qwen4exp.cpp:964-1055`): `n_top = min(n_pool, 512)` blocks by score (`ggml_top_k`), keeping only
picks with a finite score; the attended set is `S_t = ∪ {4 cells of each picked block} ∪ tail`. All 16 query heads
of the layer share `S_t`; each QSA layer has its own indexer weights and so its own selection. There is no other
recent-token window: the "tail" is 0-3 tokens. **[corrects §6.8, which assumed a "recent tail" kept besides the
2048 selected tokens.]**

**When it changes anything.** If the token sees ≤ 512 completed blocks, every visible block is picked and
`S_t` = all tokens 0..r: mathematically dense causal attention, and the scores do not matter. That holds for
**r ≤ 2050** (at most 2051 tokens including the token itself). From rank 2051 on, the token sees 513+ blocks and
attends to 512 of them plus its tail. Exact shortcut: skip scoring and top-k while `floor((r+1)/4) ≤ 512`, but
compute and cache `k_raw` and the pooled keys from token 0.

**For the M3 gate (the reference's 64 tokens on each of the six coding prompts):** prompt lengths with the template's
default mode are 2378 (write tests), 1148 (refactor), 1690 (explain), 1083 (add comments), 96 (implement) and 994 (to python)
tokens (llama-server counts, `docs/perf` runs; +1 each with thinking off). Five prompts never pass rank 1753, so the
indexer changes no computation. **"write tests" does**: ranks 2051-2377 of its prompt and all 64 generated tokens
attend sparsely, in every one of the 10 trunk attention layers. The indexer must therefore be implemented exactly
for M3, not deferred to M6.

**Precision that can move a borderline pick** (relevant only past rank 2050): raw keys are rounded to fp16 before
pooling, pooled keys are rounded to fp16 after RoPE, queries stay f32; the CUDA 4-head kernels widen fp16 keys and
use f32 queries (`ggml-cuda/lightning-indexer.cu:331-335, 667-704`). Ties: ReLU makes score exactly 0 for any block
whose four head dots are all negative, so ties at 0 are possible; llama.cpp's CUDA `ggml_top_k` breaks them by
whatever path it takes (bitonic argsort, radix, or CUB `DeviceTopK` with `determinism::not_guaranteed`,
`ggml-cuda/top-k.cu:50-58, 320-370`). A tie straddling the 512th place is implementation-defined in the reference
itself.

llama.cpp execution detail (no effect on the math): with flash attention it attends through per-token (decode) or
per-8-token (prompt) cell lists and a mask (`qwen4exp.cpp:772-787, 973-992, 1103-1118`).

### 3.9 MoE + shared expert (`build_layer_ffn`, `qwen4exp.cpp:1348-1402`; `build_moe_ffn`, `llama-graph.cpp:2418-2836`)

Input `f` = the `hc_ffn` mix output (2048).

```
logits = ffn_gate_inp · f                      # F32 [2048 → 256] (llama-graph.cpp:2450)
p      = softmax(logits)                       # over 256 (2465)
ids    = top-8 of p, descending                # (2531)
w_i    = p[ids_i] / max(Σ_i p[ids_i], 6.103515625e-5)     # norm_w = true, no bias, no scale (2542-2583)
for i in 0..7:  e = ids_i
    u = up_exps[e] · f ;  g = gate_exps[e] · f           # 512 each
    y_e = down_exps[e] · (silu(g) ⊙ u)                    # swiglu_split (2689)
moe = ((((w_0 y_0 + w_1 y_1) + w_2 y_2) + …) + w_7 y_7)   # in selection order (2800, 2806-2826)
sh  = ffn_down_shexp · (silu(ffn_gate_shexp · f) ⊙ (ffn_up_shexp · f))   # LLM_FFN_SILU, LLM_FFN_PAR
sh  = sh · σ(ffn_gate_inp_shexp · f)          # F32 [2048 → 1] (1386-1392)
out = moe + sh                                # (1395)
```

On CUDA llama.cpp fuses softmax → top-k → normalize (`ggml-cuda/topk-moe.cu`): selection is iterative argmax,
**ties go to the lower expert index** (`:289, :313`), ids come out in descending-weight order, and the
normalization multiplies by `1/max(sum, clamp)` instead of dividing (`:336-343`). The expert sum order (selection
order) only affects llama.cpp's own float bits.

### 3.10 MTP layer (layer 40; `graph_mtp`, `qwen4exp.cpp:595-688`)

Not needed for the M3 gate (greedy). Structure, for M6:

```
inputs: token τ (embedding from token_embd), h = the trunk's h_nextn (8192, the residual before the output mixer)
hn   = RMSNorm(h over all 8192) · nextn.hnorm, viewed [d, hc]          # one RMS over the full width (647-648; :331)
en   = RMSNorm(token_embd[τ]) · nextn.enorm, repeated to 4 streams      # (651-652)
R    = nextn.eh_proj · [en ; hn[:, s]]  per stream                      # [4096 → 2048] (656-658)
then one full layer exactly as §3.4 with layer 40's weights: hc_attn mix → gated attention with its own QSA
indexer and its own KV cache → combine → hc_ffn mix → MoE over layer 40's 256 experts + shared → combine
h_next = flat(R)                                                         # the next draft's h (671-675)
logits = output · hc_mix(R, nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up)   # shared LM head (678-687)
```

Differences from the qwen35 MTP Torsion runs today: h is the pre-head, 8192-wide HC residual (not the final-normed
hidden), the MTP block has 256 routed experts + a shared expert, and drafts chain through the MTP's residual, not
its normed output. In llama.cpp the MTP layer's KV and indexer cache live in a separate draft context
(`llama-model.cpp:3501-3508`). The (h, τ) position pairing was not re-traced for qwen4exp; it goes through
llama.cpp's generic `LLM_GRAPH_TYPE_DECODER_MTP` flow.

---

## 4. Caches and state

**Attention KV, fp16, per token** **[corrects §6.8]**:

| | Bytes / token |
|---|---:|
| K + V, 10 trunk attention layers (2 heads × 256 × 2 × 2 B × 10) | 20,480 |
| Indexer rows, 10 trunk layers (256 halves = raw 128 + pooled 128, × 10), as llama.cpp stores them | 5,120 |
| MTP layer K + V + indexer row | 2,560 |
| **Total with MTP** | **28,160** (27.5 KiB) |

The catalog's `kv_bytes_per_token_fp16 = 22528` is K + V of 11 layers and leaves out the indexer's 5,632 B. llama.cpp
keeps one indexer row per token per QSA layer, half of it unused (only a block's last member holds a pooled key;
`llama-memory-hybrid-idx.cpp:53-64, 638-641`). A compact layout with the same values — raw keys (needed only for
blocks not yet complete, and for re-pooling after a rollback that cuts into a block) plus one pooled key per block
— needs 256 B/token for raw keys + 64 B/token for pooled keys per layer, or just the 64 B plus the open block's raw
keys. At 32K context: 0.84 GB (trunk KV + indexer) + 0.08 GB (MTP); at 256K: 6.7 GB + 0.67 GB.

Spec §6.8's "8-bit indexer keys" would change the reference's fp16 rounding of keys, so it is arithmetic-changing
past rank 2050 (borderline block picks can differ from llama.cpp).

**Recurrent state** (f32, `llama-model.cpp:3530-3551`): per GDN layer conv 3 × 8192 × 4 B = 98,304 B and state
32 × 128 × 128 × 4 B = 2,097,152 B; × 30 layers = 65,863,680 B (62.8 MiB). PLE conv history at layer 1:
9 × 8192 × 4 B = 294,912 B. A prefix-cache snapshot is ~66.2 MB.

**Per-token streaming tables:** 16 n-gram rows (1,152 B in Q4_K_M, 2,176 B in Q6_K, 16 random 4 KiB reads) and one
`token_embd` row (d = 2048: 1,408 B Q5_K, 1,680 B Q6_K).

---

## 5. Tokenizer and chat template

**Pre-tokenizer `qwen4`** = llama.cpp's `qwen35` regex plus `ignore_merges = true` (`llama-vocab.cpp:2612-2616`):

```
(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

(`llama-vocab.cpp:419-424`). `ignore_merges`: if a pre-tokenized word (in its byte-level encoded form) is itself a
vocabulary token, it becomes that token without running BPE merges (`llama-vocab.cpp:763-766`). Torsion's
`PreKind::parse` accepts only `qwen2` and `qwen35` (`crates/torsion-tokenizer/src/pretok.rs:24-33`), and its BPE has
no ignore-merges step: both are needed.

Special tokens (token_type 3): 248044 `<|endoftext|>`, 248045 `<|im_start|>`, 248046 `<|im_end|>`, 248058/248059
`<tool_call>`/`</tool_call>`, 248066/248067 `<tool_response>`/`</tool_response>`, 248068/248069 `<think>`/`</think>`,
vision/audio/fim tokens, and `[PAD248077]`…`[PAD248319]` (276 in all). No BOS is added.

**Chat template** (11,373 chars, identical in both files). What it renders:

- Always first: its own system message `<|im_start|>system\nReasoning effort is set to {effort}.` (plus
  `\n\n# Tools…` when tools are given) `<|im_end|>\n`. A user system message is rendered after it as a second
  `<|im_start|>system` block.
- `effort`: `high` by default (thinking on); `enable_thinking: false` → `off`; `reasoning_effort` ∈ {xhigh, high,
  low, off} also accepted. The default mode is the gate (spec §2).
- Generation prompt: `<|im_start|>assistant\n<think>` (thinking on; no newline after `<think>`), or
  `<|im_start|>assistant\n<think></think>` (off).
- Assistant history: `<|im_start|>assistant\n<think>{reasoning}</think>{content}{tool calls}<|im_end|>\n`, inside
  `{%- generation -%} … {%- endgeneration -%}`; `preserve_thinking` defaults to true (reasoning kept on every turn).
- Tool calls: `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`;
  arguments must be a mapping. Tool results: `<|im_start|>tool\n{content}\n<|im_end|>\n` (a `tool` role, not
  Qwen3.5's user-wrapped `<tool_response>`), reordered by `tool_call_id` when every id resolves.

Torsion's minijinja environment (`crates/torsion-tokenizer/src/template.rs`), checked with a scratch build against
the real file:
1. Fails to compile: `unknown statement generation` (template line 200). Fix: render `{% generation %}` as its body,
   as `bench/llama_baseline.py:84-105` does.
2. With that tag removed, rendering fails: `map has no method named get` (line 129). The template calls
   `.get(key[, default])` on dicts; the unknown-method callback only handles strings (`template.rs:160-189`).
3. With a dict `.get` added, everything else works in minijinja 2.24 with Torsion's features (namespace attribute
   sets, `sort(attribute=)`, `items`, `default(x, true)`, `is boolean/mapping/iterable`), for the default mode,
   `enable_thinking: false`, multi-turn with `reasoning_content`, and tools with a tool result.
4. `render` takes no template kwargs (`enable_thinking`, `reasoning_effort`); the default mode needs none.
5. Runtime follow-up (not M3-gating): `torsion-runtime/src/prefix.rs::snap_points` keys on Qwen3.5's message
   boundaries; Qwen4 tool results start with `<|im_start|>tool`.

---

## 6. Quant types: needed vs. supported

| Type | Where (Q4_K_M) | Where (Q6_K) | Torsion CUDA today |
|---|---|---|---|
| Q8_0 | all trunk dense matrices, `output` | same + all of layer 40 | GEMV (dp4a); prefill GEMM only via dequant + cuBLAS (`qwen35_cuda.cu:1927-1934`), not the int8 tensor-core path |
| Q4_K | experts gate/up 8-31 | — | GEMV + int8 GEMM (`k_mmq4u`) |
| Q5_K | experts down 0-31, gate/up 32-39, all of layer 40, `token_embd` | experts gate/up 0-15 | **none** |
| Q6_K | experts down 32-39 | experts gate/up 16-39, down 0-39, `token_embd` | GEMV + int8 GEMM (`k_mmq6u`) |
| IQ4_XS | experts gate/up 0-7 | — | **none** |
| IQ4_NL | n-gram table rows (row dequant only) | — | **none** |
| BF16 | indexer q/k proj, `ple_key`, `ple_value` | same | **none** |
| F16 | `ple_conv1d` (128 KB; can be widened at load) | same | none for weights |
| F32 | routers [2048 → 256], shared gates, norms, conv, ssm_* | same | norms / conv only; no F32 GEMV |

(Torsion's types: `qcode`, `tensor_bytes` at `qwen35_cuda.cu:244-266`; `qgemv.cuh:291`; `qgemm.cuh:5`.)
`torsion-gguf` already knows every type's block size, including IQ4_XS, IQ4_NL, Q5_K and BF16
(`crates/torsion-gguf/src/types.rs:55-72`). Spec §6.6's CPU expert kernel list (Q4_K/Q5_K/Q6_K/Q8_0) needs IQ4_XS
added for Q4_K_M's layers 0-7.

llama.cpp's arithmetic per type (for matching): quantized weights take q8_1 activations (MMVQ/MMQ), the int8
activation scheme Torsion's qwen35 already reproduces; IQ4_XS dots look up `kvalues_iq4nl` int8 values and use
dp4a the same way. F32 and BF16 weights take f32 activations at decode; in prefill (cuBLAS) BF16 weights run with
BF16 compute on sm_80+ (`ggml-cuda/ggml-cuda.cu:2137-2160`), so llama.cpp rounds the activations feeding the
indexer and PLE projections to bf16 in prompt batches but not at decode.

---

## 7. Reuse from qwen35

- Engine ABI shape: prefill / forward / round / commit / snapshot / restore (`native/include/torsion/engine.h`).
- Q8_0 / Q4_K / Q6_K dp4a GEMVs with per-column summation order (`native/cuda/qgemv.cuh`).
- Q4_K / Q6_K int8 tensor-core prefill GEMMs (`native/cuda/qgemm.cuh`, `k_mmq4u`, `k_mmq6u`).
- Q8_1 activation quantization fused into norms (`k_norm`, `quant32`).
- GDN conv + delta rule + replay-commit rollback + in-chunk snapshots (`k_conv`, `k_gdn`), unchanged math.
- `k_gated_norm` with the gate changed from silu to sigmoid.
- q/k RMSNorm + NeoX partial RoPE (64 of 256) + fp16 KV write (`k_attn_prep`); its qk layout `[Hq × (q|gate) | Hkv × k]` is qwen4exp's.
- Split-key fp16 attention and kv8 kernels, once instantiated for GQA ratio 8.
- SiLU·mul + quantize (`k_silu_quant`), argmax, CUDA-graph capture per shape, profile buckets.
- Pinned host `token_embd` with one row per token (`k_embed`, after adding Q5_K rows).
- Rust side: `torsion-gguf` split-model view (`GgufModel`), `torsion-stream` direct-I/O reader, `torsion-runtime`
  greedy reference and speculative loop, `torsion-tokenizer` BPE and template, `bench/llama_match.py`.

## 8. New for qwen4exp

- Loader over two shards (the qwen35 engine parses one file itself, `qwen35_cuda.cu:189-240`; the ABI passes one path).
- Hyper-connection residual: 4 streams, mix (grouped norm, [8192 → 260] GEMV, silu, [256 → 8192] GEMV, sigmoid mean), combine.
- Output head mixer in place of `output_norm`.
- PLE: host-side n-gram hash, 16-row gather from an SSD/RAM table, IQ4_NL / Q8_0 row dequant, BF16 key/value GEMVs, gate, grouped norms, dilated depthwise conv with 9-token history (snapshot / rollback).
- QSA indexer: BF16 projections, raw-key cache, block pooling + norm + RoPE, ReLU-sum scoring, top-512 block selection, sparse attention over picked blocks + tail.
- GQA ratio 8 in every attention kernel (today 1, 2, 4: `qwen35_cuda.cu:2016-2059`, `check_shape` at `:2738-2748`).
- MoE: F32 router GEMV, softmax, top-8 (lower index wins ties), normalized weights, grouped expert GEMV/GEMM over slot indirection, ordered weighted sum.
- Shared expert with sigmoid scalar gate (F32 [2048 → 1]).
- Kernels for Q5_K and IQ4_XS (GEMV and int8 GEMM), BF16 and F32 GEMV, Q8_0 on the int8 GEMM path.
- Expert tiering: VRAM slot cache + pinned RAM tier, H2D copy stream, expert hooks in the ABI (spec §6.2; the ABI has none yet).
- MTP head with HC (M6): full-width hnorm, per-stream eh_proj, own experts, own KV and indexer cache.
- Tokenizer `qwen4` (ignore_merges); template `{% generation %}`, dict `.get`, template kwargs.

## 9. Risks and open questions

1. **The indexer is live on one gate prompt.** "write tests" (2378 tokens) passes rank 2050, so 327 prompt tokens
   and all 64 generated tokens attend sparsely. Block choice near the 512th place depends on fp16 key rounding,
   and ties at score 0 are broken by llama.cpp's top-k path in an implementation-defined way. Match the rounding
   (fp16 raw keys before pooling, fp16 pooled keys) and expect the remaining risk to be ties.
2. **llama.cpp's reference arithmetic depends on its placement.** With `--n-cpu-moe`, decode computes those
   experts on the CPU (K-quant dots against q8_K activations) and prompt batches of ≥ 32 tokens compute them on
   the GPU (q8_1) after copying them. A 64-token match against one llama.cpp configuration may fail against
   another. Measure llama.cpp against itself (all-GPU on a bigger card vs `--n-cpu-moe 35`) before judging
   Torsion, and fix the reference configuration in `bench/llama_match.py`'s notes.
3. **Memory for M3 on the author's machine.** M3 has VRAM + RAM tiers only. Q4_K_M needs 20.15 GB of trunk experts
   (+0.55 GB MTP) plus an 11.5 GB n-gram table; about 15 GB of RAM was free on 2026-12-14, and Windows (WDDM) limits
   on pinning ~20 GB are untested. The n-gram table is read 16 rows per token, so reading it with direct I/O from
   the start (not pinning it) keeps M3 from needing 32 GB of RAM for it. On the author's 8 GB card M3 can only pass
   if RAM holds every expert outside the VRAM cache; the bigger card the author plans to use relaxes this.
4. **Every trunk dense matrix is Q8_0**, which Torsion's int8 GEMM does not cover; prefill today would go through
   dequant + cuBLAS (fp16), whose arithmetic differs from the dp4a decode path. Speculative == greedy and
   prefix-cache == fresh need prefill to use decode's arithmetic, as the qwen35 int8 path does.
5. **No recent-token window in QSA.** Spec §6.8's KV tiering assumed "the recent tail" stays hot; the tail is only
   the open block (0-3 tokens). Recent blocks are attended only when they score into the top 512.
6. **HF transformers not consulted.** llama.cpp's comments attribute these choices to "the reference": cache-order
   block grouping with the tail always kept (`qwen4exp.cpp:81`), unweighted ReLU head sum scaled by 1/√128
   (`:958`), MTP hnorm over the full 8192 width (`:331`), sigmoid GDN gate (`:728`), the token's own EOS not
   cutting its n-gram (`:1468`), head-major PLE layout (`:1552`). Nothing in `qwen4exp.cpp` is marked as an
   approximation; the only TODO is about compute-buffer size (`:1015`). The indexer applies the model's partial
   IMROPE (64 of 128 dims) through the generic `build_rope` (`:941, :955`), not `build_rope_indexer`; whether HF
   rotates the same 64 dims is unconfirmed.
7. **Precision differences inside llama.cpp itself** (prefill vs decode): BF16 GEMMs in bf16 compute for prompt
   batches; the PLE conv uses an F16 kernel through `ggml_conv_2d_dw_direct` (`qwen4exp.cpp:1622-1627`).
   Harmless for a token gate, but the logits hash of llama.cpp's prefill and decode are not comparable.
8. **The PLE window cut uses `ple.eos_token_id` (248044, `<|endoftext|>`), not the tokenizer EOS (248046).**
   Multi-turn chats never contain 248044 unless a template or a user inserts it.
9. **Direct-I/O alignment.** Expert slices start at offset ≡ 1120 (mod 4096), so each slice read costs one extra
   page; IQ4_NL table rows (72 B) sometimes straddle a page. A repacked expert file (M6 candidate) would remove both.
10. **Spec §6.11 corrections**: Q4_K_M experts use IQ4_XS (layers 0-7 gate/up) and Q4_K, not only K-quants ≥ Q5;
    its n-gram table is IQ4_NL; its `token_embd` and whole MTP layer are Q5_K; the main context caches 10 attention
    layers (the MTP layer's cache is separate). The catalog's `Q5_K_M` file was not read.
