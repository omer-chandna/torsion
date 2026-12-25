#pragma once

// Scalar CPU reference of the qwen4exp ops between the matrix products (facts §3,
// docs/specs/2026-12-18-qwen4exp-facts.md), in f32: the hyper-connection mix and combine (§3.2, §3.3, §3.5), the
// Gated DeltaNet conv, delta rule and gated norm (§3.7), the attention q/k norm + partial RoPE and dense attention
// (§3.8), and the MoE router, SwiGLU and expert sum (§3.9). The matrix products themselves are quant_ref.h's.
//
// Each function follows the GPU kernel's arithmetic (native/engines/qwen4exp/qwen4exp_ops.cuh), which writes every
// op in the form llama.cpp's ggml-cuda builds it: which products are fused (FMA), which are rounded, the order of the
// additions. The approximate functions of the fast-math GPU build (expf, the sigmoid and SiLU quotients, 1 / x,
// softplus, and RoPE's exp2, log2, cos and sin) come from a Math object: libm() evaluates them in double and rounds, which is what the tolerance checks
// use; the harness can substitute the values the GPU computes for the same arguments, and then an op without a
// reduction must match the GPU bit for bit. Reductions (sums of squares, softmax, attention, the delta rule) keep
// their own order here and are compared within a tolerance.
//
// Not part of the plugin build; native/tools/qwen4exp_check compiles it in.

#include <cstdint>

namespace akd::ref::q4x {

// Dimensions of Qwen4 35B-A3B (facts §1).
constexpr int kD = 2048;            // hidden
constexpr int kHc = 4;              // hyper-connection streams
constexpr int kDH = kHc * kD;       // flat residual
constexpr int kLow = 256;           // hyper-connection bottleneck
constexpr int kDk = 128;            // GDN head size (key and value)
constexpr int kHk = 16;             // GDN key heads
constexpr int kHv = 32;             // GDN value heads
constexpr int kConvC = 2 * kHk * kDk + kHv * kDk;  // 8192 conv channels [q | k | v]
constexpr int kDInner = kHv * kDk;  // 4096
constexpr int kHd = 256;            // attention head size
constexpr int kHq = 16;             // query heads
constexpr int kHkv = 2;             // KV heads (GQA ratio 8)
constexpr int kNRot = 64;           // RoPE dims
constexpr int kNExp = 256;          // routed experts
constexpr int kNUsed = 8;           // experts per token
constexpr float kMoeClamp = 6.103515625e-5f;  // facts §3.9
constexpr int kPleHeads = 16;       // (ngram_size - 1) * heads_per_ngram
constexpr int kPleHeadDim = 128;    // embedding_length_per_layer_input
constexpr int kPleDim = kPleHeads * kPleHeadDim;  // 2048
constexpr int kPleNgram = 3;        // dilation
constexpr int kPleConvK = 4;        // taps
constexpr int kPleHist = (kPleConvK - 1) * kPleNgram;  // 9 tokens of history
constexpr int kIdxHq = 4;           // QSA indexer heads
constexpr int kIdxHd = 128;         // QSA indexer head dim
constexpr int kIdxPool = 4;         // QSA compression ratio
constexpr int kIdxTopK = 2048;      // QSA token budget
constexpr int kIdxTopBlocks = kIdxTopK / kIdxPool;  // 512 blocks

enum class Fn { Exp, Sigmoid, Silu, Recip, Softplus, Exp2, Log2, Cos, Sin };

// The approximate functions: Exp expf(x); Sigmoid 1 / (1 + expf(-x)); Silu x / (1 + expf(-x)); Recip 1 / x;
// Softplus x > 20 ? x : log1pf(expf(x)) (ggml-cuda unary.cu / unary.cuh); Exp2, Log2 (the fast-math powf(b, e) is
// exp2f(e * log2f(b))), Cos, Sin (rope.cu).
struct Math {
    virtual ~Math() = default;
    virtual float operator()(Fn f, float x) const;
};
const Math& libm();

// §3.2, one column: xn[s * d + i] = RMSNorm(R[:, s])[i] * gamma[s * d + i].
void hc_norm(const float* R, const float* gamma, float* xn, float eps);

// §3.2, one column, y = the [D -> 260] (or [D -> 256], inj = nullptr) product: lo = silu(y[0:256] / 4),
// inj = y[256:260] / 4.
void hc_lo(const float* y, float* lo, float* inj, const Math& m);

// §3.2, one column, g = the [256 -> D] product: cur = (1 / hc) sum_s xn_s * sigmoid(g_s). fused: the trunk layers'
// ggml_dsv4_hc_pre_gated (sum = fma(x, sigmoid(g), sum) over s = 0..3, then * 1/4); otherwise the output head's
// unfused graph (rounded products sigmoid(g) * x, added in stream order, then * 1/4).
void hc_pre(const float* xn, const float* g, float* cur, bool fused, const Math& m);

// §3.3, one column: R[:, s] = fma(o, 2 * sigmoid(inj[s]), R[:, s]).
void hc_post(float* R, const float* o, const float* inj, const Math& m);

// §3.7 causal conv over T columns (in[c * in_stride + ch]), state [3][C] oldest first, w [C][4]; out [T][C] =
// silu(fma chain from 0 over oldest .. newest). The state is advanced.
void gdn_conv(const float* in, int in_stride, float* state, const float* w, float* out, int T, const Math& m);

// §3.7 delta rule over T columns. conv [T][kConvC] (silu outputs), ba [T][64] = [beta 32 | alpha 32], state
// [kHv][kDk (value)][kDk (key)], out [T][kDInner]. Value head h reads key head h % kHk.
void gdn_rule(const float* conv, const float* ba, const float* dt_bias, const float* ssm_a, float* state, float* out,
              int T, float eps, const Math& m);

// §3.7 output gate, one column: y = sigmoid(z) * (RMSNorm(o per value head) * w).
void gdn_gated_norm(const float* o, const float* z, const float* w, float* y, float eps, const Math& m);

// §3.8, one column at position pos: q_h = RMSNorm(q_h) * qw, k_j = RMSNorm(k_j) * kw, then NeoX RoPE on dims
// 0..63 (pairs (i, i + 32), theta_i = pos * theta_scale^i = pos * exp2(i * log2(theta_scale))), the rotation as
// rope.cu computes it (x0 cos - x1 sin: two rounded products; x0 sin + x1 cos: fma(x0, sin, cos x1)). qg [kHq * 512]
// (q | gate per head), k [kHkv * 256]; qout [kHq * 256], kout [kHkv * 256].
void attn_prep(const float* qg, const float* k, const float* qw, const float* kw, int pos, float eps,
               float theta_scale, float* qout, float* kout, const Math& m);

// §3.8, one column that sees keys [0, seq): kc, vc [seq][kHkv][256] (values as the fp16 cache holds them),
// q [kHq][256], gate from qg; y [kHq * 256] = sigmoid(gate) * softmax(q k / 16) v, query head h on KV head h / 8.
void attn(const float* q, const float* kc, const float* vc, const float* qg, int seq, float* y, const Math& m);

// §3.9 router, one column (ggml-cuda topk-moe.cu, one warp, lane l holding experts l + 32 i): softmax over 256,
// eight rounds of argmax with ties to the lower expert, weights * 1 / max(sum, kMoeClamp). The lane order of every
// sum and comparison is the kernel's.
void router(const float* logits, int* ids, float* w, const Math& m);

// §3.9 y = up * silu(gate) over n values (llama.cpp's MMVQ-fused SwiGLU), for the shared expert. The routed experts'
// activation is defined in native/core/expert_act.h; its CPU version is torsion::cpu::expert_swiglu_quant.
void swiglu(const float* gate, const float* up, float* y, int n, const Math& m);

// §3.9, one column: out = (y_0 w_0 + fma over the selection order) + sh * sigmoid(sg). ybuf [kNUsed][kD].
void moe_reduce(const float* ybuf, const float* w, const float* sh, float sg, float* out, const Math& m);

// §3.6 PLE gate + norms, one column: key [kDH], value [kD], R [kDH], norms [kDH] -> gv [kDH], nv [kDH].
void ple_gate_norm(const float* key, const float* value, const float* R, const float* norm_key, const float* norm_query,
                   const float* norm_conv, float* gv, float* nv, float eps, const Math& m);

// §3.6 PLE dilated depthwise conv (K = 4, dilation = 3, history = 9) + silu + residual update over T columns:
// state [kPleHist][kDH] oldest first (advanced), w [kDH][4] (widened F16), R [T][kDH] += gv + silu(conv(nv)).
void ple_conv_add(const float* nv, const float* gv, float* state, const float* w, float* R, int T, const Math& m);

// §3.8 QSA indexer: pool 4 fp16 raw keys of block b (mean -> RMSNorm * k_norm -> RoPE at 4*b).
void idx_pool(const float* raw4, const float* k_norm, int block_b, float eps, float theta_scale, float* out,
              const Math& m);

// §3.8 QSA indexer query prep: 4 heads of 128, RMSNorm * q_norm -> RoPE at pos.
void idx_q_prep(const float* qin, const float* q_norm, int pos, float eps, float theta_scale, float* qout,
                const Math& m);

// §3.8 QSA indexer scoring: score[b] = sum_{h=0..3} max(iq_h . pk_b, 0) / sqrt(128) over b in [0, n_vis).
void idx_score(const float* iq, const float* pk, int n_vis, float* scores);

// §3.8 QSA top-512 selection (n_vis >= 512, ties to lower block index), returned sorted ascending by block index.
void idx_topk(const float* scores, int n_vis, int* sel);

// §3.8 QSA sparse attention at rank r over 512 selected blocks (2048 cells) + open-block tail ((r + 1) % 4 cells).
void attn_sparse(const float* q, const float* kc, const float* vc, const float* qg, const int* sel, int rank, float* y,
                 const Math& m);

}  // namespace akd::ref::q4x
