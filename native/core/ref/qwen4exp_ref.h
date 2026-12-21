#pragma once

// Scalar CPU reference for the qwen4exp ops (facts §3, docs/specs/2026-12-18-qwen4exp-facts.md):
//   - Hyper-connection mix and combine (§3.2, §3.3, §3.5)
//   - N-gram / PLE row hash and layer-1 injection (§3.6)
//   - GDN step with merged [beta|alpha] and sigmoid output gate (§3.7)
//   - QSA full attention, NeoX partial RoPE, fp16 raw/pooled indexer keys, ReLU scoring, top-k blocks (§3.8)
//   - MoE router (softmax, iterative top-k with lower-index ties, clamped normalization) and combine (§3.9)
//
// Plain C++17 (not part of the plugin build). Used by CPU self-tests and native/tools/qwen4exp_check/check_ops.cu.

#include <cstdint>

namespace akd::ref {

// IEEE-754 float32 <-> float16 bit conversions (round-to-nearest-even).
uint16_t f32_to_f16_bits(float v);
float f16_bits_to_f32(uint16_t h);

// RMSNorm(x) * w in f32 (w may be nullptr for unit weights).
void rmsnorm(const float* x, const float* w, float* y, int n, float eps);

// ---- §3.2 / §3.3 / §3.5 Hyper-connections ----
// Residual R has shape [hc, d] flat: stream s occupies indices [s*d .. s*d + d - 1].

// Step 1 of hc_mix: per-stream RMSNorm(R[:, s]) * norm_w[s*d ..].
void hc_mix_norm(const float* R, const float* norm_w, float* xn_out, int d, int hc, float eps);

// Step 2 of hc_mix: given raw y = W_di * flat(xn) (length low_rank + (has_inject ? hc : 0)),
// scales by 1/hc, outputs lo = silu(y_scaled[0..low_rank)) and (if has_inject) inject = y_scaled[low_rank..+hc).
void hc_mix_lo_inject(const float* y_raw, float* lo_out, float* inject_out, int hc, int low_rank, bool has_inject);

// Step 3 of hc_mix: given xn [hc * d] and g = W_up * lo [hc * d], computes
// cur[i] = (1/hc) * sum_{s=0..hc-1} xn[s*d + i] * sigmoid(g[s*d + i]), summed in order s = 0..hc-1.
void hc_mix_finish(const float* xn, const float* g, float* cur_out, int d, int hc);

// Full hc_mix using f32 weight matrices W_di [out_di, hc*d] and W_up [hc*d, low_rank] (row-major).
void hc_mix_f32(const float* R, const float* norm_w, const float* W_di, const float* W_up, float* cur_out,
                float* inject_out, int d, int hc, int low_rank, bool has_inject, float eps);

// §3.3: R[s*d + i] += block_out[i] * (2 * sigmoid(inject[s])) for s = 0..hc-1.
void hc_combine(float* R, const float* block_out, const float* inject, int d, int hc);

// ---- §3.6 N-gram / PLE ----

// Host-side row selection for token at sequence rank `rank` (0-based into `tokens[0..rank]`).
// Produces 16 table row indices in `rows_out[0..15]`.
void ple_rows(const int32_t* tokens, int rank, const uint64_t mult[3], const uint64_t head_offsets[16],
              const uint64_t head_vocab_sizes[16], int32_t eos_token_id, int32_t rows_out[16]);

// One token of PLE injection before layer 1:
//   key: [hc * d] (= ple_key * e), value: [d] (= ple_value * e)
//   norm_key, norm_query, norm_conv: [hc * d]
//   conv_w: [hc * d * 4] (4 taps contiguous per channel: k = 0..3 for t-9, t-6, t-3, t)
//   conv_hist: [9 * hc * d] (oldest t-9 at index 0, newest t-1 at index 8; updated in-place)
//   R: [hc * d] (updated in-place: R = R + gv + silu(conv))
void ple_inject_step(float* R, const float* key, const float* value, const float* norm_key, const float* norm_query,
                     const float* norm_conv, const float* conv_w, float* conv_hist, int d, int hc, float eps);

// ---- §3.7 Gated DeltaNet ----

// One token of GDN from projected qkvz [C + Hv*dk] (qkv = 0..C-1, z = C..C+Hv*dk-1) and ba [2*Hv] (beta = 0..Hv-1,
// alpha = Hv..2*Hv-1):
//   conv_w: [C * 4], conv_state: [3 * C] (updated in-place)
//   dt_bias, ssm_a: [Hv], ssm_norm: [dk], ssm_state: [Hv * dk * dk] (row-major [h][v_dim][k_dim], updated in-place)
//   y_out: [Hv * dk] (ready for ssm_out projection; gated by sigmoid(z), NOT silu(z))
void gdn_step(const float* qkvz, const float* ba, const float* conv_w, float* conv_state, const float* dt_bias,
              const float* ssm_a, const float* ssm_norm, float* ssm_state, float* y_out, int Hk, int Hv, int dk,
              float eps);

// ---- §3.8 QSA full attention + indexer ----

// Partial NeoX RoPE in-place on first `n_rot` dims of `x[0..head_dim)` at position `pos`.
void qsa_rope_neox(float* x, int head_dim, int n_rot, int pos, float theta);

// Pool 4 fp16 raw indexer keys [4 * dim] -> RMSNorm * k_norm_w -> NeoX RoPE at `block_idx * 4` -> fp16 pooled key.
void qsa_pool_key(const uint16_t* raw_k_f16_4, const float* k_norm_w, int block_idx, int dim, int n_rot, float theta,
                  float eps, uint16_t* pooled_out_f16);

// Indexer block scores for one query token:
//   iq: [n_heads * dim] (already RMSNorm + RoPE in f32)
//   pooled_k_f16: [n_pool * dim] (fp16)
//   scores_out[b] = (1/sqrt(dim)) * sum_{h=0..n_heads-1} max(dot(iq[h], widen(pooled_k_f16[b])), 0)
void qsa_indexer_scores(const float* iq, const uint16_t* pooled_k_f16, int n_pool, int n_heads, int dim,
                        float* scores_out);

// Select min(n_pool, k) block indices descending by score; ties go to the lower block index.
// Returns the number of selected blocks.
int qsa_top_k_blocks(const float* scores, int n_pool, int k, int32_t* out_ids);

// GQA full/sparse attention for one token at sequence rank `rank`:
//   q: [Hq * hd] (already normed & RoPE'd f32), gate: [Hq * hd] (f32)
//   kc_f16, vc_f16: [seq * Hkv * hd] (fp16 KV cache, seq >= rank + 1)
//   picked_blocks: [n_picked] (ignored when dense, i.e. floor((rank+1)/4) <= top_k_blocks)
//   y_out: [Hq * hd] (= o * sigmoid(gate))
void qsa_attn_step(const float* q, const float* gate, const uint16_t* kc_f16, const uint16_t* vc_f16, int rank,
                   int Hq, int Hkv, int hd, int block_size, int top_k_blocks, const int32_t* picked_blocks,
                   int n_picked, float* y_out);

// ---- §3.9 MoE router & combine ----

// Softmax over `n_experts` logits, iterative top-k (ties to lower expert index), normalized by
// `1 / max(sum, 6.103515625e-5f)`.
void moe_route(const float* logits, int n_experts, int k, int32_t* ids_out, float* weights_out);

// Weighted sum of `k` expert outputs [k][d] in selection order 0..k-1, plus `shared_out * sigmoid(shared_gate_logit)`.
void moe_combine_with_shared(const float* expert_outs, const float* weights, int k, const float* shared_out,
                             float shared_gate_logit, float* out, int d);

}  // namespace akd::ref
