#pragma once

// qwen4exp device ops between the matrix products (facts §3, docs/specs/2026-12-18-qwen4exp-facts.md): the
// hyper-connection mix and combine, the Gated DeltaNet conv / delta rule / gated norm, attention prep and dense
// attention for GQA 8, the MoE router, SwiGLU and expert sum, the token embedding rows and the argmax.
//
// Arithmetic as llama.cpp b13259 computes this model on the GPU (rulings PF4 / PF5). Its CUDA backend is built with
// -use_fast_math (ggml/src/ggml-cuda/CMakeLists.txt:195), so expf, division, rsqrtf, powf, cosf and sinf are the
// approximate instructions and subnormals are flushed. Every TU that includes this header must be compiled with
// --use_fast_math too (CMake sets it on qwen4exp_cuda.cu alone; the harness passes it; nvcc defines no macro for it,
// so k_fast_math_probe below lets a TU check at run time), and each op is written in
// the source form ggml-cuda uses (unary.cu / unary.cuh, norm.cu, rope.cu, dsv4-hc.cu, ssm-conv.cu, topk-moe.cu,
// moe-weighted-reduction.cu), so the compiler emits the same approximations. Where llama.cpp's build fuses a
// product into an FMA or rounds it (read from the PTX of those kernels under -use_fast_math), the kernels say so
// with __fmaf_rn / __fmul_rn / __fadd_rn, which no compiler setting can contract differently. Reductions (sums of
// squares, softmax, attention, the delta rule) keep their own order (ruling PF5); the router's warp reductions are
// topk-moe.cu's, lane for lane. The routed experts' activation differs from llama.cpp's in the last bits,
// because it must give the same bits on the CPU (core/expert_act.h).
//
// CPU reference: native/core/ref/qwen4exp_ref.cpp. Harness: native/tools/qwen4exp_check.
// Kernels live in an anonymous namespace: their host stubs must not merge with any other TU's (qwen35's TU includes
// the same GEMV headers without fast-math).

#include <cuda_fp16.h>
#include <cstdint>

#include "dequant.cuh"
#include "expert_act.h"
#include "qgemv.cuh"
#include "qtypes.h"

namespace q4x {

// Dimensions of Qwen4 35B-A3B (facts §1); the loader refuses a file with other values.
constexpr int kD = 2048;            // embedding_length
constexpr int kHc = 4;              // hyper_connection.count
constexpr int kDH = kHc * kD;       // flat residual, 8192
constexpr int kLow = 256;           // hyper_connection.low_rank
constexpr int kInjRows = kLow + kHc;  // rows of hc_*_down_inject
constexpr int kDk = 128;            // ssm.state_size
constexpr int kHk = 16;             // ssm.group_count
constexpr int kHv = 32;             // ssm.time_step_rank
constexpr int kConvC = 2 * kHk * kDk + kHv * kDk;  // 8192 conv channels [q | k | v]
constexpr int kDInner = kHv * kDk;  // ssm.inner_size, 4096
constexpr int kQkvz = kConvC + kDInner;  // attn_qkv_gate rows, 12288
constexpr int kHd = 256;            // attention key_length / value_length
constexpr int kHq = 16;             // attention.head_count
constexpr int kHkv = 2;             // attention.head_count_kv (GQA ratio 8)
constexpr int kNRot = 64;           // rope.dimension_count
constexpr int kNExp = 256;          // expert_count
constexpr int kNUsed = 8;           // expert_used_count
constexpr int kFf = 512;            // expert_feed_forward_length (and the shared expert's)
constexpr float kMoeClamp = 6.103515625e-5f;  // facts §3.9
constexpr int kPleHeads = 16;       // (ple.ngram_size - 1) * ple.heads_per_ngram
constexpr int kPleHeadDim = 128;    // embedding_length_per_layer_input
constexpr int kPleDim = kPleHeads * kPleHeadDim;  // 2048
constexpr int kPleNgram = 3;        // dilation
constexpr int kPleConvK = 4;        // taps
constexpr int kPleHist = (kPleConvK - 1) * kPleNgram;  // 9 tokens of history
constexpr int kIdxHq = 4;           // attention.indexer.head_count
constexpr int kIdxHd = 128;         // attention.indexer.key_length
constexpr int kIdxPool = 4;         // attention.compress_ratios on attention layers
constexpr int kIdxTopK = 2048;      // attention.indexer.top_k
constexpr int kIdxTopBlocks = kIdxTopK / kIdxPool;  // 512 selected blocks
constexpr int kIdxBatch = 64;       // sparse columns scored per scratch slice

// ---- ggml-cuda's elementwise forms (unary.cu:48-94, unary.cuh:98). Under -use_fast_math: sigmoid is
// rcp.approx(1 + ex2.approx(-x log2 e)), silu div.approx(x, 1 + ex2.approx(...)).
__device__ __forceinline__ float g_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float g_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float g_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }
__device__ __forceinline__ float g_exp(float x) { return expf(x); }
__device__ __forceinline__ float g_recip(float x) { return 1.0f / x; }

// Block-wide sum of v over NW warps (fixed order: xor butterfly per warp, then warps 0..NW-1).
template <int NW>
__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = akd::qg_warp_sum(v);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) t += sm[w];
    __syncthreads();
    return t;
}

namespace {

// True when this TU was compiled with --use_fast_math: expf is then ex2.approx(x * log2 e) and 1 / x rcp.approx.
// Run on one thread.
__global__ void k_fast_math_probe(int* ok) {
    int good = 1;
    for (int i = 1; i < 64; ++i) {
        const float x = 0.37f * static_cast<float>(i) - 11.0f;
        float e, r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * 1.44269504f));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        if (__float_as_uint(g_exp(x)) != __float_as_uint(e) || __float_as_uint(g_recip(x)) != __float_as_uint(r)) good = 0;
    }
    *ok = good;
}

// ---- Token embedding (facts §3.1): rows of token_embd (Q5_K in Q4_K_M, Q6_K in Q6_K; gathered on the host),
// dequantized as ggml's dequantize_row_q{5,6}_K, copied into the four residual streams. grid T, 256 threads.
template <int code>
__global__ void __launch_bounds__(256) k_embed(const uint8_t* rows, size_t row_bytes, float* R) {
    const size_t c = blockIdx.x;
    const uint8_t* row = rows + c * row_bytes;
    for (int i = threadIdx.x; i < kD; i += blockDim.x) {
        float v;
        if constexpr (code == akd::kQtQ5_K) {
            v = akd::dequant_at<akd::kQtQ5_K>(row, i);
        } else {
            static_assert(code == akd::kQtQ6_K, "k_embed: Q5_K or Q6_K");
            v = akd::q6k_at(row + (i >> 8) * 210, i & 255);
        }
#pragma unroll
        for (int s = 0; s < kHc; ++s) R[c * kDH + s * kD + i] = v;
    }
}

// ---- Hyper-connection mix (facts §3.2, qwen4exp.cpp:362-433).
// Grouped RMSNorm: per stream s, xn = (rsqrtf(sum(x^2) / d + eps) * x) * gamma (norm.cu rms_norm_f32 with the
// fused multiply), written as f32 and as llama.cpp-exact q8_1 for the down_inject GEMV. grid (hc, T), 256 threads.
__global__ void __launch_bounds__(256) k_hc_norm(const float* R, const float* gamma, float* xn, int8_t* xq, float* xd,
                                                 float eps) {
    __shared__ float sm[8];
    const int s = blockIdx.x;
    const size_t c = blockIdx.y;
    const float* x = R + c * kDH + s * kD;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = x[threadIdx.x + 256 * j];
        ss = __fmaf_rn(v[j], v[j], ss);
    }
    ss = block_sum<8>(ss, sm);
    const float inv = rsqrtf(ss / static_cast<float>(kD) + eps);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float y = __fmul_rn(__fmul_rn(inv, v[j]), gamma[s * kD + threadIdx.x + 256 * j]);
        const size_t base = c * kDH + s * kD + 32 * warp + 256 * j;  // this warp's 32-value block
        xn[base + lane] = y;
        akd::q8_1_ll_lane(y, xq + base, xd + base / 32, lane);
    }
}

// lo = silu(y[0:256] * 1/4) -> q8_1 for the up GEMV; inj = y[256:260] * 1/4 (ggml_scale before the split, scale.cu's
// `scale * x + 0`, an exact product). One column, threads 0..255 (warp w: block w of lo).
__device__ __forceinline__ void hc_lo_block(const float* y, int8_t* loq, float* lod) {
    const int warp = threadIdx.x >> 5;
    const float v = __fmul_rn(0.25f, y[threadIdx.x]);
    akd::q8_1_ll_lane(g_silu(v), loq + 32 * warp, lod + warp, threadIdx.x & 31);
}

__device__ __forceinline__ float hc_inject(const float* y, int s) { return __fmul_rn(0.25f, y[kLow + s]); }

// y columns ystride apart; inj may be null (the output head has no inject). grid T, 256 threads.
__global__ void __launch_bounds__(256) k_hc_lo(const float* y, int ystride, int8_t* loq, float* lod, float* inj) {
    const size_t c = blockIdx.x;
    const float* yc = y + c * ystride;
    hc_lo_block(yc, loq + c * kLow, lod + c * (kLow / 32));
    if (inj && threadIdx.x < kHc) inj[c * kHc + threadIdx.x] = hc_inject(yc, threadIdx.x);
}

// cur = (1/hc) sum_s xn_s * sigmoid(g_s), f32 and q8_1. FUSED (trunk layers, ggml_dsv4_hc_pre_gated, dsv4-hc.cu:
// `sum += x * w` compiles to an FMA chain from 0, then `scale * sum`); otherwise the output head's unfused graph
// (qwen4exp.cpp:414-423: ggml_mul(xn, sigmoid(g)) rounded per stream, ggml_add in stream order, ggml_scale).
// One value; x and g: that of every stream.
template <bool FUSED>
__device__ __forceinline__ float hc_mean(const float (&x)[kHc], const float (&g)[kHc]) {
    float sum;
    if constexpr (FUSED) {
        sum = 0.f;
#pragma unroll
        for (int s = 0; s < kHc; ++s) sum = __fmaf_rn(x[s], g_sigmoid(g[s]), sum);
    } else {
        sum = __fmul_rn(g_sigmoid(g[0]), x[0]);
#pragma unroll
        for (int s = 1; s < kHc; ++s) sum = __fadd_rn(sum, __fmul_rn(g_sigmoid(g[s]), x[s]));
    }
    return __fmul_rn(0.25f, sum);
}

// grid (d / 256, T), 256 threads.
template <bool FUSED>
__global__ void __launch_bounds__(256) k_hc_pre(const float* xn, const float* g, float* cur, int8_t* cq, float* cd) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t c = blockIdx.y;
    const float* xc = xn + c * kDH;
    const float* gc = g + c * kDH;
    float x[kHc], gate[kHc];
#pragma unroll
    for (int s = 0; s < kHc; ++s) {
        x[s] = xc[s * kD + i];
        gate[s] = gc[s * kD + i];
    }
    const float r = hc_mean<FUSED>(x, gate);
    cur[c * kD + i] = r;
    const int lane = threadIdx.x & 31;
    const int b0 = blockIdx.x * 256 + 32 * (threadIdx.x >> 5);
    akd::q8_1_ll_lane(r, cq + c * kD + b0, cd + c * (kD / 32) + b0 / 32, lane);
}

// ---- Hyper-connection combine (facts §3.3, qwen4exp.cpp:435-463): R[:, s] += o * 2 sigmoid(inj[s]), as the fused
// dsv4_hc_post computes it (dsv4-hc.cu: p = gate_scale_out * sigmoid(p); sum = x * p; sum += residual -> one FMA).
// One value: r of stream s, inj_s its inject.
__device__ __forceinline__ float hc_combine(float r, float o, float inj_s) {
    return __fmaf_rn(o, __fmul_rn(g_sigmoid(inj_s), 2.0f), r);
}

// grid (D / 256, T), 256 threads.
__global__ void __launch_bounds__(256) k_hc_post(float* R, const float* o, const float* inj) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const size_t c = blockIdx.y;
    const int s = idx / kD;
    const int i = idx - s * kD;
    R[c * kDH + idx] = hc_combine(R[c * kDH + idx], o[c * kD + i], inj[c * kHc + s]);
}

// ---- Gated DeltaNet (facts §3.7).
// Causal conv (ssm-conv.cu: sumf = 0; sumf += x[j] * w[j] oldest first -> an FMA chain from 0; sumf += 0 (no bias);
// silu) over T columns; state [3][C] oldest first, advanced; w [C][4] (ggml ssm_conv1d [4, C]). grid C / 128, 128.
__global__ void __launch_bounds__(128) k_gdn_conv(const float* in, int in_stride, float* state, const float* w,
                                                  float* out, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kConvC) return;
    float s0 = state[ch], s1 = state[kConvC + ch], s2 = state[2 * kConvC + ch];
    const float4 ww = reinterpret_cast<const float4*>(w)[ch];
    for (int c = 0; c < T; ++c) {
        const float xn = in[static_cast<size_t>(c) * in_stride + ch];
        float y = __fmaf_rn(s0, ww.x, 0.0f);
        y = __fmaf_rn(s1, ww.y, y);
        y = __fmaf_rn(s2, ww.z, y);
        y = __fmaf_rn(xn, ww.w, y);
        y = __fadd_rn(y, 0.0f);
        out[static_cast<size_t>(c) * kConvC + ch] = g_silu(y);
        s0 = s1;
        s1 = s2;
        s2 = xn;
    }
    state[ch] = s0;
    state[kConvC + ch] = s1;
    state[2 * kConvC + ch] = s2;
}

// 8-lane sum (the lanes of one state row in k_gdn).
__device__ __forceinline__ float sum8(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

// One delta-rule step on a state row held by 8 lanes: S *= decay; S += k (v - S.k) beta (qwen35's gdn_step8).
__device__ __forceinline__ void gdn_step8(float4* m, const float4* kk, float decay, float beta, float vj) {
    float sk = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        m[q].x *= decay;
        m[q].y *= decay;
        m[q].z *= decay;
        m[q].w *= decay;
        sk += m[q].x * kk[q].x + m[q].y * kk[q].y + m[q].z * kk[q].z + m[q].w * kk[q].w;
    }
    const float delta = (vj - sum8(sk)) * beta;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        m[q].x += kk[q].x * delta;
        m[q].y += kk[q].y * delta;
        m[q].z += kk[q].z * delta;
        m[q].w += kk[q].w * delta;
    }
}

__device__ __forceinline__ float dot8(const float4* m, const float4* qq) {
    float o = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) o += m[q].x * qq[q].x + m[q].y * qq[q].y + m[q].z * qq[q].z + m[q].w * qq[q].w;
    return sum8(o);
}

// Gated delta rule over T columns (qwen35's k_gdn layout without its replay / snapshot machinery: greedy-only engine,
// ruling M3-R4). grid (Hv, Dk / 32), 256 threads; each warp holds 4 state rows j of value head h in registers, 8 lanes
// per row. Value head h reads key head h % Hk. conv [T][C] = [q | k | v]; ba [T][64] = [beta 32 | alpha 32] (merged
// order, facts §3.7). Per column, as llama.cpp's graph: q, k = build_gdn_l2_norm = (rsqrtf(sum / 128 + eps / 128) * x)
// * 1/sqrt(128) (models.h:14-18); decay = expf(softplus(alpha + dt_bias) * ssm_a); beta = sigmoid; o = (S q) /
// sqrt(128) (gated_delta_net.cu).
constexpr int kSub = 8;
constexpr int kGdnRows = 32;
__global__ void __launch_bounds__(256) k_gdn(const float* conv, const float* ba, const float* dt_bias,
                                             const float* ssm_a, float* state, float* out, int T, float eps_n,
                                             float qk_scale) {
    __shared__ __align__(16) float qs[kSub][kDk];
    __shared__ __align__(16) float ks[kSub][kDk];
    __shared__ float vs[kSub][kGdnRows];
    __shared__ float sdecay[kSub], sbeta[kSub];
    const int h = blockIdx.x;
    const int kh = h % kHk;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 3;
    const int sub = lane & 7;
    const int rl = warp * 4 + g;
    const int jb = blockIdx.y * kGdnRows;
    const int j = jb + rl;
    const int d0 = sub * 4;
    float* Srow = state + (static_cast<size_t>(h) * kDk + j) * kDk;
    float4 m[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) m[q] = *reinterpret_cast<const float4*>(Srow + d0 + 32 * q);
    for (int c0 = 0; c0 < T; c0 += kSub) {
        const int n = min(kSub, T - c0);
        __syncthreads();
        if (warp < n) {
            const int c = c0 + warp;
            const float* col = conv + static_cast<size_t>(c) * kConvC;
            float rq[4], rk[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                rq[i] = col[kh * kDk + lane + 32 * i];
                rk[i] = col[kHk * kDk + kh * kDk + lane + 32 * i];
            }
            float tq = 0.f, tk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                tq += akd::qg_warp_sum(rq[i] * rq[i]);
                tk += akd::qg_warp_sum(rk[i] * rk[i]);
            }
            const float iq = rsqrtf(tq / static_cast<float>(kDk) + eps_n);
            const float ik = rsqrtf(tk / static_cast<float>(kDk) + eps_n);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qs[warp][lane + 32 * i] = __fmul_rn(__fmul_rn(iq, rq[i]), qk_scale);
                ks[warp][lane + 32 * i] = __fmul_rn(__fmul_rn(ik, rk[i]), qk_scale);
            }
            vs[warp][lane] = col[2 * kHk * kDk + h * kDk + jb + lane];
            if (lane == 0) {
                const float* bac = ba + static_cast<size_t>(c) * 2 * kHv;
                const float a = __fadd_rn(bac[kHv + h], dt_bias[h]);
                sdecay[warp] = g_exp(__fmul_rn(g_softplus(a), ssm_a[h]));
                sbeta[warp] = g_sigmoid(bac[h]);
            }
        }
        __syncthreads();
        for (int cc = 0; cc < n; ++cc) {
            float4 kk[4], qq[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                kk[q] = *reinterpret_cast<const float4*>(&ks[cc][d0 + 32 * q]);
                qq[q] = *reinterpret_cast<const float4*>(&qs[cc][d0 + 32 * q]);
            }
            gdn_step8(m, kk, sdecay[cc], sbeta[cc], vs[cc][rl]);
            const float oj = dot8(m, qq);
            if (sub == 0) out[static_cast<size_t>(c0 + cc) * kDInner + h * kDk + j] = oj * qk_scale;
        }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) *reinterpret_cast<float4*>(Srow + d0 + 32 * q) = m[q];
}

// Output gate per value head: y = sigmoid(z) * ((rsqrtf(sum / 128 + eps) * o) * w) (build_norm_gated,
// qwen4exp.cpp:723-733: rms_norm with fused multiply, then the fused sigmoid-multiply), -> q8_1 for ssm_out.
// z = rows 8192.. of the qkvz product; yf (may be null) receives y in f32. grid (Hv, T), 128 threads.
__global__ void __launch_bounds__(128) k_gdn_gated_norm(const float* o, const float* qkvz, const float* w,
                                                        int8_t* yq, float* yd, float eps, float* yf = nullptr) {
    __shared__ float sm[4];
    const int h = blockIdx.x;
    const size_t c = blockIdx.y;
    const int t = threadIdx.x;
    const float val = o[c * kDInner + h * kDk + t];
    const float ss = block_sum<4>(__fmul_rn(val, val), sm);
    const float inv = rsqrtf(ss / static_cast<float>(kDk) + eps);
    const float z = qkvz[c * kQkvz + kConvC + h * kDk + t];
    const float y = __fmul_rn(g_sigmoid(z), __fmul_rn(__fmul_rn(inv, val), w[t]));
    const size_t b0 = c * kDInner + h * kDk + 32 * (t >> 5);
    if (yf) yf[c * kDInner + h * kDk + t] = y;
    akd::q8_1_ll_lane(y, yq + b0, yd + b0 / 32, t & 31);
}

// ---- Gated attention (facts §3.8 "Attention proper").
// q/k RMSNorm per head ((rsqrtf(sum / 256 + eps) * x) * w), then RoPE on dims 0..63 as rope.cu's rope_multi
// (IMROPE with equal positions = NeoX pairs (i, i + 32)): theta = pos * powf(theta_scale, i) with theta_scale =
// powf(1e7, -2/64) from the host, cosf / sinf, x0 cos - x1 sin as two rounded products and a subtraction, x0 sin + x1
// cos as fma(x0, sin, cos x1) (its PTX). k and v go to the fp16 cache at pos0 + c; q is written compact [c][Hq][256].
// One warp per head (Hq query heads, then Hkv key heads); lanes hold dims lane + 32 j. qg columns [Hq x (q | gate)]
// (8192), k / v columns [Hkv x 256]. grid ((Hq + Hkv + 7) / 8, T), 256 threads.
__global__ void __launch_bounds__(256) k_attn_prep(const float* qg, const float* kin, const float* vin,
                                                   const float* qw, const float* kw, float* qout, __half* kc,
                                                   __half* vc, int pos0, float eps, float theta_scale) {
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int c = blockIdx.y;
    if (head >= kHq + kHkv) return;
    const bool isk = head >= kHq;
    const int hh = isk ? head - kHq : head;
    const float* src = isk ? kin + static_cast<size_t>(c) * kHkv * kHd + hh * kHd
                           : qg + static_cast<size_t>(c) * kHq * 2 * kHd + hh * 2 * kHd;
    const float* w = isk ? kw : qw;
    float vals[8];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        vals[j] = src[lane + 32 * j];
        ss = __fmaf_rn(vals[j], vals[j], ss);
    }
    ss = akd::qg_warp_sum(ss);
    const float inv = rsqrtf(ss / static_cast<float>(kHd) + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) vals[j] = __fmul_rn(__fmul_rn(inv, vals[j]), w[lane + 32 * j]);
    const int pos = pos0 + c;
    static_assert(kNRot == 64, "lane i rotates the pair (i, i + 32) in vals[0], vals[1]");
    const float theta = __fmul_rn(static_cast<float>(pos), powf(theta_scale, static_cast<float>(lane)));
    const float cs = cosf(theta), sn = sinf(theta);
    const float x0 = vals[0], x1 = vals[1];
    vals[0] = __fsub_rn(__fmul_rn(x0, cs), __fmul_rn(x1, sn));
    vals[1] = __fmaf_rn(x0, sn, __fmul_rn(cs, x1));
    if (!isk) {
        float* dst = qout + (static_cast<size_t>(c) * kHq + hh) * kHd;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[lane + 32 * j] = vals[j];
    } else {
        const size_t off = (static_cast<size_t>(pos) * kHkv + hh) * kHd;
        const float* vsrc = vin + static_cast<size_t>(c) * kHkv * kHd + hh * kHd;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            kc[off + lane + 32 * j] = __float2half(vals[j]);
            vc[off + lane + 32 * j] = __float2half(vsrc[lane + 32 * j]);
        }
    }
}

// Dense causal attention, one block per (group of kAttnNr query heads, column): the column sees keys
// [0, pos0 + c]; query head h reads KV head h / 8. Eight warps take keys in turn with an online softmax (scores
// q k / 16, expf), merged in shared memory; then y = sigmoid(gate) * o (the fused sigmoid-multiply), f32
// [c][Hq * 256]. Lanes hold 8 contiguous dims (one 16-byte fp16 load per key). grid (Hq / kAttnNr, T), 256 threads.
constexpr int kAttnNr = 4;
__global__ void __launch_bounds__(256) k_attn(const float* q, const __half* kc, const __half* vc, const float* qg,
                                              float* y, int pos0) {
    __shared__ float sm_m[8][kAttnNr];
    __shared__ float sm_l[8][kAttnNr];
    __shared__ float sm_o[8][kAttnNr][kHd];
    const int h0 = blockIdx.x * kAttnNr;
    const int g = h0 / (kHq / kHkv);
    const int c = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int seq = pos0 + c + 1;
    float qr[kAttnNr][8], acc[kAttnNr][8], m[kAttnNr], l[kAttnNr];
#pragma unroll
    for (int r = 0; r < kAttnNr; ++r) {
        m[r] = -1.0e30f;
        l[r] = 0.f;
        const float* qh = q + (static_cast<size_t>(c) * kHq + h0 + r) * kHd + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qr[r][j] = qh[j] * 0.0625f;  // 1/sqrt(256), exact
            acc[r][j] = 0.f;
        }
    }
    for (int t = warp; t < seq; t += 8) {
        const size_t off = (static_cast<size_t>(t) * kHkv + g) * kHd + lane * 8;
        const uint4 kraw = *reinterpret_cast<const uint4*>(kc + off);
        const uint4 vraw = *reinterpret_cast<const uint4*>(vc + off);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kraw);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vraw);
        float kf[8], vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 a = __half22float2(k2[j]);
            const float2 b = __half22float2(v2[j]);
            kf[2 * j] = a.x;
            kf[2 * j + 1] = a.y;
            vf[2 * j] = b.x;
            vf[2 * j + 1] = b.y;
        }
        float dots[kAttnNr];
#pragma unroll
        for (int r = 0; r < kAttnNr; ++r) {
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot += qr[r][j] * kf[j];
            dots[r] = dot;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (int r = 0; r < kAttnNr; ++r) dots[r] += __shfl_xor_sync(0xffffffff, dots[r], o);
        }
#pragma unroll
        for (int r = 0; r < kAttnNr; ++r) {
            const float mn = fmaxf(m[r], dots[r]);
            const float corr = g_exp(m[r] - mn);
            const float p = g_exp(dots[r] - mn);
            l[r] = l[r] * corr + p;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][j] = acc[r][j] * corr + p * vf[j];
            m[r] = mn;
        }
    }
#pragma unroll
    for (int r = 0; r < kAttnNr; ++r) {
        if (lane == 0) {
            sm_m[warp][r] = m[r];
            sm_l[warp][r] = l[r];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sm_o[warp][r][lane * 8 + j] = acc[r][j];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < kAttnNr * kHd; idx += blockDim.x) {
        const int r = idx / kHd;
        const int dd = idx - r * kHd;
        float M = -1.0e30f;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, sm_m[w][r]);
        float L = 0.f, o = 0.f;
        for (int w = 0; w < 8; ++w) {
            const float e = sm_l[w][r] > 0.f ? g_exp(sm_m[w][r] - M) : 0.f;
            L += sm_l[w][r] * e;
            o += sm_o[w][r][dd] * e;
        }
        const int h = h0 + r;
        const float val = o / L;
        const float gate = qg[static_cast<size_t>(c) * kHq * 2 * kHd + h * 2 * kHd + kHd + dd];
        y[static_cast<size_t>(c) * kHq * kHd + h * kHd + dd] = __fmul_rn(g_sigmoid(gate), val);
    }
}

// ---- QSA sparse attention indexer (facts §3.8, qwen4exp.cpp:899-1136).
// Stores raw indexer keys [T][128] rounded to fp16 into cache_raw at [pos0..pos0+T).
// grid ceil(T * 128 / 256), 256 threads.
__global__ void __launch_bounds__(256) k_idx_store_raw(const float* kraw, __half* cache_raw, int pos0, int T) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(T) * kIdxHd;
    if (i >= n) return;
    cache_raw[static_cast<size_t>(pos0) * kIdxHd + i] = __float2half(kraw[i]);
}

// Pools completed 4-token blocks [b_start, b_start + n_blocks): mean of the 4 fp16 raw keys
// ((((k0 + k1) + k2) + k3) * 0.25), RMSNorm * k_norm, NeoX RoPE on dims 0..63 at block's first position 4*b,
// stored as fp16 in cache_pool[b]. 1 warp per block (4 blocks per CTA). grid ceil(n_blocks / 4), 128 threads.
__global__ void __launch_bounds__(128) k_idx_pool(const __half* cache_raw, const float* k_norm, __half* cache_pool,
                                                  int b_start, int n_blocks, float eps, float theta_scale) {
    const int lane = threadIdx.x & 31;
    const int bi = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (bi >= n_blocks) return;
    const int b = b_start + bi;
    float vals[4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        const float k0 = __half2float(cache_raw[(static_cast<size_t>(b) * kIdxPool + 0) * kIdxHd + d]);
        const float k1 = __half2float(cache_raw[(static_cast<size_t>(b) * kIdxPool + 1) * kIdxHd + d]);
        const float k2 = __half2float(cache_raw[(static_cast<size_t>(b) * kIdxPool + 2) * kIdxHd + d]);
        const float k3 = __half2float(cache_raw[(static_cast<size_t>(b) * kIdxPool + 3) * kIdxHd + d]);
        const float pk = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(k0, k1), k2), k3), 0.25f);
        vals[j] = pk;
        ss = __fmaf_rn(pk, pk, ss);
    }
    ss = akd::qg_warp_sum(ss);
    const float inv = rsqrtf(ss / static_cast<float>(kIdxHd) + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) vals[j] = __fmul_rn(__fmul_rn(inv, vals[j]), k_norm[lane + 32 * j]);
    const float theta = __fmul_rn(static_cast<float>(b * kIdxPool), powf(theta_scale, static_cast<float>(lane)));
    const float cs = cosf(theta), sn = sinf(theta);
    const float x0 = vals[0], x1 = vals[1];
    vals[0] = __fsub_rn(__fmul_rn(x0, cs), __fmul_rn(x1, sn));
    vals[1] = __fmaf_rn(x0, sn, __fmul_rn(cs, x1));
    __half* dst = cache_pool + static_cast<size_t>(b) * kIdxHd;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = __float2half(vals[j]);
}

// Indexer query prep in-place on iq [n_cols][4][128]: RMSNorm * q_norm, NeoX RoPE on dims 0..63 at pos0 + c.
// 1 warp per head. grid (kIdxHq, n_cols), 32 threads.
__global__ void __launch_bounds__(32) k_idx_q_prep(float* iq, const float* q_norm, int pos0, float eps,
                                                   float theta_scale) {
    const int lane = threadIdx.x;
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    float* qh = iq + (static_cast<size_t>(c) * kIdxHq + h) * kIdxHd;
    float vals[4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        vals[j] = qh[lane + 32 * j];
        ss = __fmaf_rn(vals[j], vals[j], ss);
    }
    ss = akd::qg_warp_sum(ss);
    const float inv = rsqrtf(ss / static_cast<float>(kIdxHd) + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) vals[j] = __fmul_rn(__fmul_rn(inv, vals[j]), q_norm[lane + 32 * j]);
    const float theta = __fmul_rn(static_cast<float>(pos0 + c), powf(theta_scale, static_cast<float>(lane)));
    const float cs = cosf(theta), sn = sinf(theta);
    const float x0 = vals[0], x1 = vals[1];
    vals[0] = __fsub_rn(__fmul_rn(x0, cs), __fmul_rn(x1, sn));
    vals[1] = __fmaf_rn(x0, sn, __fmul_rn(cs, x1));
#pragma unroll
    for (int j = 0; j < 4; ++j) qh[lane + 32 * j] = vals[j];
}

// Indexer scoring: score[c, b] = sum_{h=0..3} max(iq[c, h] . pk[b], 0) * (1/sqrt(128)) for b < (pos0 + c + 1) / 4.
// 8 warps per CTA (1 warp per pooled block), query staged in shared memory. grid (ceil(max_vis / 8), n_cols), 256.
__global__ void __launch_bounds__(256) k_idx_score(const float* iq, const __half* cache_pool, float* scores,
                                                   int score_stride, int pos0, float inv_sqrt_hd) {
    __shared__ float sq[kIdxHq][kIdxHd];
    const int c = blockIdx.y;
    const float* qc = iq + static_cast<size_t>(c) * kIdxHq * kIdxHd;
    for (int i = threadIdx.x; i < kIdxHq * kIdxHd; i += blockDim.x) {
        sq[i / kIdxHd][i % kIdxHd] = qc[i];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int n_vis = (pos0 + c + 1) / kIdxPool;
    if (b >= n_vis) return;
    const uint2 raw = *reinterpret_cast<const uint2*>(cache_pool + static_cast<size_t>(b) * kIdxHd + lane * 4);
    const __half2* k2 = reinterpret_cast<const __half2*>(&raw);
    const float2 a0 = __half22float2(k2[0]);
    const float2 a1 = __half22float2(k2[1]);
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < kIdxHq; ++h) {
        const float* qh = sq[h] + lane * 4;
        float dot = qh[0] * a0.x + qh[1] * a0.y + qh[2] * a1.x + qh[3] * a1.y;
        dot = akd::qg_warp_sum(dot);
        if (lane == 0) sc += fmaxf(dot, 0.0f) * inv_sqrt_hd;
    }
    if (lane == 0) scores[static_cast<size_t>(c) * score_stride + b] = sc;
}

__device__ __forceinline__ bool idx_better(float v1, int i1, float v2, int i2) {
    return v1 > v2 || (v1 == v2 && i1 < i2);
}

// Top-512 block selection per sparse column (n_vis > 512), ties to the lower block index, output sorted ascending
// by block index for canonical sparse attention order. grid n_cols, 512 threads.
__global__ void __launch_bounds__(512) k_idx_topk(const float* scores, int score_stride, int* sel, int pos0) {
    __shared__ float sv[kIdxTopBlocks];
    __shared__ int si[kIdxTopBlocks];
    __shared__ float cv[kIdxTopBlocks];
    __shared__ int ci[kIdxTopBlocks];
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_vis = (pos0 + c + 1) / kIdxPool;
    const float* sc = scores + static_cast<size_t>(c) * score_stride;

    sv[tid] = sc[tid];
    si[tid] = tid;
    __syncthreads();
    // Bitonic sort (sv, si) descending by idx_better (sv[0] best, sv[511] 512th best).
    for (int k = 2; k <= kIdxTopBlocks; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = (tid & k) != 0;
                const bool do_swap =
                    asc ? idx_better(sv[tid], si[tid], sv[ixj], si[ixj]) : idx_better(sv[ixj], si[ixj], sv[tid], si[tid]);
                if (do_swap) {
                    const float tv = sv[tid];
                    sv[tid] = sv[ixj];
                    sv[ixj] = tv;
                    const int ti = si[tid];
                    si[tid] = si[ixj];
                    si[ixj] = ti;
                }
            }
            __syncthreads();
        }
    }

    for (int b0 = kIdxTopBlocks; b0 < n_vis; b0 += kIdxTopBlocks) {
        const int b = b0 + tid;
        if (b < n_vis) {
            cv[tid] = sc[b];
            ci[tid] = b;
        } else {
            cv[tid] = -INFINITY;
            ci[tid] = 0x7fffffff;
        }
        __syncthreads();
        // Bitonic sort (cv, ci) ascending by idx_better (cv[511] best, cv[0] worst).
        for (int k = 2; k <= kIdxTopBlocks; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool asc = (tid & k) == 0;
                    const bool do_swap = asc ? idx_better(cv[tid], ci[tid], cv[ixj], ci[ixj])
                                             : idx_better(cv[ixj], ci[ixj], cv[tid], ci[tid]);
                    if (do_swap) {
                        const float tv = cv[tid];
                        cv[tid] = cv[ixj];
                        cv[ixj] = tv;
                        const int ti = ci[tid];
                        ci[tid] = ci[ixj];
                        ci[ixj] = ti;
                    }
                }
                __syncthreads();
            }
        }
        // Pairwise max keeps the exact top-512 as a bitonic sequence; one merge pass restores descending order.
        if (idx_better(cv[tid], ci[tid], sv[tid], si[tid])) {
            sv[tid] = cv[tid];
            si[tid] = ci[tid];
        }
        __syncthreads();
        for (int j = kIdxTopBlocks >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid && idx_better(sv[ixj], si[ixj], sv[tid], si[tid])) {
                const float tv = sv[tid];
                sv[tid] = sv[ixj];
                sv[ixj] = tv;
                const int ti = si[tid];
                si[tid] = si[ixj];
                si[ixj] = ti;
            }
            __syncthreads();
        }
    }

    // Canonical ascending block-index order for sparse attention.
    for (int k = 2; k <= kIdxTopBlocks; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = (tid & k) == 0;
                const bool do_swap = asc ? (si[tid] > si[ixj]) : (si[tid] < si[ixj]);
                if (do_swap) {
                    const int ti = si[tid];
                    si[tid] = si[ixj];
                    si[ixj] = ti;
                }
            }
            __syncthreads();
        }
    }
    sel[static_cast<size_t>(c) * kIdxTopBlocks + tid] = si[tid];
}

// Sparse causal attention over the 512 selected blocks (2048 cells) + open-block tail ((pos0 + c + 1) % 4 cells).
// Same arithmetic and layout as k_attn. grid (Hq / kAttnNr, n_cols), 256 threads.
__global__ void __launch_bounds__(256) k_attn_sparse(const float* q, const __half* kc, const __half* vc,
                                                     const float* qg, const int* sel, float* y, int pos0) {
    __shared__ float sm_m[8][kAttnNr];
    __shared__ float sm_l[8][kAttnNr];
    __shared__ float sm_o[8][kAttnNr][kHd];
    const int h0 = blockIdx.x * kAttnNr;
    const int g = h0 / (kHq / kHkv);
    const int c = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = pos0 + c;
    const int tail = (r + 1) & (kIdxPool - 1);
    const int tail_base = (r + 1) - tail;
    const int n_cells = kIdxTopK + tail;
    const int* sel_c = sel + static_cast<size_t>(c) * kIdxTopBlocks;
    float qr[kAttnNr][8], acc[kAttnNr][8], m[kAttnNr], l[kAttnNr];
#pragma unroll
    for (int ri = 0; ri < kAttnNr; ++ri) {
        m[ri] = -1.0e30f;
        l[ri] = 0.f;
        const float* qh = q + (static_cast<size_t>(c) * kHq + h0 + ri) * kHd + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qr[ri][j] = qh[j] * 0.0625f;
            acc[ri][j] = 0.f;
        }
    }
    for (int u = warp; u < n_cells; u += 8) {
        const int t = (u < kIdxTopK) ? (sel_c[u >> 2] * kIdxPool + (u & 3)) : (tail_base + (u - kIdxTopK));
        const size_t off = (static_cast<size_t>(t) * kHkv + g) * kHd + lane * 8;
        const uint4 kraw = *reinterpret_cast<const uint4*>(kc + off);
        const uint4 vraw = *reinterpret_cast<const uint4*>(vc + off);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kraw);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vraw);
        float kf[8], vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 a = __half22float2(k2[j]);
            const float2 b = __half22float2(v2[j]);
            kf[2 * j] = a.x;
            kf[2 * j + 1] = a.y;
            vf[2 * j] = b.x;
            vf[2 * j + 1] = b.y;
        }
        float dots[kAttnNr];
#pragma unroll
        for (int ri = 0; ri < kAttnNr; ++ri) {
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot += qr[ri][j] * kf[j];
            dots[ri] = dot;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (int ri = 0; ri < kAttnNr; ++ri) dots[ri] += __shfl_xor_sync(0xffffffff, dots[ri], o);
        }
#pragma unroll
        for (int ri = 0; ri < kAttnNr; ++ri) {
            const float mn = fmaxf(m[ri], dots[ri]);
            const float corr = g_exp(m[ri] - mn);
            const float p = g_exp(dots[ri] - mn);
            l[ri] = l[ri] * corr + p;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[ri][j] = acc[ri][j] * corr + p * vf[j];
            m[ri] = mn;
        }
    }
#pragma unroll
    for (int ri = 0; ri < kAttnNr; ++ri) {
        if (lane == 0) {
            sm_m[warp][ri] = m[ri];
            sm_l[warp][ri] = l[ri];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sm_o[warp][ri][lane * 8 + j] = acc[ri][j];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < kAttnNr * kHd; idx += blockDim.x) {
        const int ri = idx / kHd;
        const int dd = idx - ri * kHd;
        float M = -1.0e30f;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, sm_m[w][ri]);
        float L = 0.f, o = 0.f;
        for (int w = 0; w < 8; ++w) {
            const float e = sm_l[w][ri] > 0.f ? g_exp(sm_m[w][ri] - M) : 0.f;
            L += sm_l[w][ri] * e;
            o += sm_o[w][ri][dd] * e;
        }
        const int h = h0 + ri;
        const float val = o / L;
        const float gate = qg[static_cast<size_t>(c) * kHq * 2 * kHd + h * 2 * kHd + kHd + dd];
        y[static_cast<size_t>(c) * kHq * kHd + h * kHd + dd] = __fmul_rn(g_sigmoid(gate), val);
    }
}

// ---- MoE (facts §3.9).
// The highest of the warp's 256 values, v[i] of lane l being number l + 32 i, and its number; ties go to the lower one.
// The value is replaced by -infinity.
__device__ __forceinline__ int take_highest(float* v, float* value) {
    const int lane = threadIdx.x & 31;
    float mv = v[0];
    int me = lane;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        if (v[i] > mv) {
            mv = v[i];
            me = lane + 32 * i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float val = __shfl_xor_sync(0xffffffff, mv, o);
        const int ex = __shfl_xor_sync(0xffffffff, me, o);
        if (val > mv || (val == mv && ex < me)) {
            mv = val;
            me = ex;
        }
    }
    if ((me & 31) == lane) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i == me / 32) v[i] = -INFINITY;
        }
    }
    *value = mv;
    return me;
}

// Router, one warp per column, topk-moe.cu's topk_moe_cuda for 256 experts (8 per lane, lane l holds experts
// l + 32 i): softmax_warp_inplace (max, expf(x - max), sum, * 1/sum, xor-butterfly warp reductions), NaN -> -FLT_MAX,
// eight rounds of argmax with ties to the lower expert (the selected weight's lane accumulates it), then
// weights * 1 / (max(sum, clamp) + 0). logits [T][256] (the F32 router GEMV); ids, w [T][8]. Column c, one warp.
__device__ __forceinline__ void route_column(const float* logits, int* ids, float* wts, size_t c) {
    const int lane = threadIdx.x & 31;
    float wt[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wt[i] = logits[c * kNExp + lane + 32 * i];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, wt[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = g_exp(__fsub_rn(wt[i], mx));
        wt[i] = v;
        sum = __fadd_rn(sum, v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, o));
    const float inv = g_recip(sum);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wt[i] = __fmul_rn(wt[i], inv);
        if (__isnanf(wt[i])) wt[i] = -3.402823466e38f;
    }
    float wsum = 0.f, outw = 0.f;
    for (int k = 0; k < kNUsed; ++k) {
        float mv;
        const int me = take_highest(wt, &mv);
        if ((me & 31) == lane) {
            ids[c * kNUsed + k] = me;
            wsum = __fadd_rn(wsum, mv);
        }
        if (k == lane) outw = mv;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wsum = __fadd_rn(wsum, __shfl_xor_sync(0xffffffff, wsum, o));
    const float inv_sum = g_recip(__fadd_rn(fmaxf(wsum, kMoeClamp), 0.0f));
    if (lane < kNUsed) wts[c * kNUsed + lane] = __fmul_rn(__fmul_rn(outw, inv_sum), 1.0f);
}

// grid T, 32 threads.
__global__ void __launch_bounds__(32) k_router(const float* logits, int* ids, float* wts) {
    route_column(logits, ids, wts, blockIdx.x);
}

// The shared expert's y = up * silu(gate) (MMVQ's fused SwiGLU, mmvq.cu: result *= silu(gate)) -> q8_1 for the down
// GEMV: 256 values, a warp per block of 32.
__device__ __forceinline__ void swiglu_block(const float* gate, const float* up, int8_t* yq, float* yd) {
    const int i = threadIdx.x;
    const float v = __fmul_rn(up[i], g_silu(gate[i]));
    akd::q8_1_ll_lane(v, yq + 32 * (i >> 5), yd + (i >> 5), i & 31);
}

// gate and up columns n apart, n a multiple of 256. grid (n / 256, ncols), 256 threads.
__global__ void __launch_bounds__(256) k_swiglu(const float* gate, const float* up, int8_t* yq, float* yd, int n) {
    const size_t b0 = static_cast<size_t>(blockIdx.y) * n + blockIdx.x * 256;
    swiglu_block(gate + b0, up + b0, yq + b0, yd + b0 / 32);
}

// One block of k_swiglu for the routed experts, which may also run on the CPU: the arithmetic of core/expert_act.h,
// equal bit for bit to torsion::cpu::expert_swiglu_quant (native/cpu). Warp w takes values [32 w, 32 w + 32).
__device__ __forceinline__ void swiglu_expert_block(const float* gate, const float* up, int8_t* yq, float* yd) {
    const int i = threadIdx.x;
    const float v = torsion::expert::expert_swiglu(gate[i], up[i]);
    const float d = torsion::expert::expert_quant_scale(akd::qg_warp_max(fabsf(v)));
    yq[i] = torsion::expert::expert_quantize(v, d);
    if ((i & 31) == 0) yd[i >> 5] = torsion::expert::expert_round_fp16(d);
}

// Same arguments and grid as k_swiglu.
__global__ void __launch_bounds__(256)
    k_swiglu_expert(const float* gate, const float* up, int8_t* yq, float* yd, int n) {
    const size_t b0 = static_cast<size_t>(blockIdx.y) * n + blockIdx.x * 256;
    swiglu_expert_block(gate + b0, up + b0, yq + b0, yd + b0 / 32);
}

// Expert sum and shared expert (moe-weighted-reduction.cu: sum = y_0 w_0, then sum += y_k w_k -> FMA, in selection
// order; then ggml_add(moe, ggml_mul(sh, sigmoid(sg))), two roundings). ybuf [T][8][d]; w [T][8]; sh [T][d]; sg [T]
// (the shared gate logit). One value of a column: y and w by selection order.
__device__ __forceinline__ float moe_sum(const float (&y)[kNUsed], const float* w, float sh, float sg) {
    float sum = __fmul_rn(y[0], w[0]);
#pragma unroll
    for (int k = 1; k < kNUsed; ++k) sum = __fmaf_rn(y[k], w[k], sum);
    return __fadd_rn(sum, __fmul_rn(sh, g_sigmoid(sg)));
}

// grid (d / 256, T), 256 threads.
__global__ void __launch_bounds__(256) k_moe_reduce(const float* ybuf, const float* w, const float* sh,
                                                    const float* sg, float* out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t c = blockIdx.y;
    const float* yc = ybuf + c * kNUsed * kD;
    float y[kNUsed];
#pragma unroll
    for (int k = 0; k < kNUsed; ++k) y[k] = yc[k * kD + i];
    out[c * kD + i] = moe_sum(y, w + c * kNUsed, sh[c * kD + i], sg[c]);
}

// Gathers the q8_1 activation columns cols[0..n) of K values (xd: K / 32 per column) into consecutive columns.
// grid n, 256 threads.
__global__ void __launch_bounds__(256) k_gather_q8(const int8_t* xq, const float* xd, const int* cols, int8_t* oq,
                                                   float* od, int K) {
    const size_t src = cols[blockIdx.x];
    const size_t dst = blockIdx.x;
    for (int i = threadIdx.x * 4; i < K; i += blockDim.x * 4) {
        *reinterpret_cast<int*>(oq + dst * K + i) = *reinterpret_cast<const int*>(xq + src * K + i);
    }
    for (int i = threadIdx.x; i < K / 32; i += blockDim.x) od[dst * (K / 32) + i] = xd[src * (K / 32) + i];
}

// Scatters consecutive d-value columns y[0..n) to ybuf + slot[i] * d. grid n, 256 threads.
__global__ void __launch_bounds__(256) k_scatter(const float* y, const int* slot, float* ybuf) {
    const size_t dst = slot[blockIdx.x];
    for (int i = threadIdx.x; i < kD; i += blockDim.x) ybuf[dst * kD + i] = y[static_cast<size_t>(blockIdx.x) * kD + i];
}

// ---- PLE (facts §3.6, qwen4exp.cpp:1540-1647).
// Dequantizes 16 rows per column (IQ4_NL in Q4_K_M, Q8_0 in Q6_K) into e [T][2048].
// grid (kPleHeads, T), 128 threads.
template <int code>
__global__ void __launch_bounds__(128) k_ple_dequant(const uint8_t* raw, size_t row_bytes, float* e) {
    const size_t c = blockIdx.y;
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const uint8_t* row = raw + (c * kPleHeads + h) * row_bytes;
    float v;
    if constexpr (code == akd::kQtIQ4_NL) {
        v = akd::dequant_at<akd::kQtIQ4_NL>(row, i);
    } else {
        static_assert(code == akd::kQtQ8_0, "k_ple_dequant: IQ4_NL or Q8_0");
        const uint8_t* blk = row + (i >> 5) * 34;
        v = __fmul_rn(akd::qg_half(blk), static_cast<float>(static_cast<int8_t>(blk[2 + (i & 31)])));
    }
    e[c * kPleDim + h * kPleHeadDim + i] = v;
}

// Per-stream grouped RMSNorm of key & R, signed-sqrt sigmoid gate, gv = value * gate, and grouped RMSNorm of gv -> nv.
// grid (kHc, T), 256 threads.
__global__ void __launch_bounds__(256) k_ple_gate_norm(const float* key, const float* value, const float* R,
                                                       const float* norm_key, const float* norm_query,
                                                       const float* norm_conv, float* gv, float* nv, float eps,
                                                       float inv_sqrt_d) {
    __shared__ float sm[8];
    const int s = blockIdx.x;
    const size_t c = blockIdx.y;
    const float* ks = key + c * kDH + s * kD;
    const float* rs = R + c * kDH + s * kD;
    float kv[8], rv[8];
    float ssk = 0.f, ssr = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x + 256 * j;
        kv[j] = ks[i];
        rv[j] = rs[i];
        ssk = __fmaf_rn(kv[j], kv[j], ssk);
        ssr = __fmaf_rn(rv[j], rv[j], ssr);
    }
    ssk = block_sum<8>(ssk, sm);
    ssr = block_sum<8>(ssr, sm);
    const float inv_k = rsqrtf(ssk / static_cast<float>(kD) + eps);
    const float inv_r = rsqrtf(ssr / static_cast<float>(kD) + eps);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x + 256 * j;
        const float kn = __fmul_rn(__fmul_rn(inv_k, kv[j]), norm_key[s * kD + i]);
        const float qn = __fmul_rn(__fmul_rn(inv_r, rv[j]), norm_query[s * kD + i]);
        dot = __fmaf_rn(kn, qn, dot);
    }
    dot = block_sum<8>(dot, sm);
    const float sc = __fmul_rn(dot, inv_sqrt_d);
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sgn = sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f);
    const float gate = g_sigmoid(__fmul_rn(sgn, mag));
    const float* vc = value + c * kD;
    float gvv[8];
    float ssg = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x + 256 * j;
        gvv[j] = __fmul_rn(vc[i], gate);
        gv[c * kDH + s * kD + i] = gvv[j];
        ssg = __fmaf_rn(gvv[j], gvv[j], ssg);
    }
    ssg = block_sum<8>(ssg, sm);
    const float inv_g = rsqrtf(ssg / static_cast<float>(kD) + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x + 256 * j;
        nv[c * kDH + s * kD + i] = __fmul_rn(__fmul_rn(inv_g, gvv[j]), norm_conv[s * kD + i]);
    }
}

// Dilated depthwise causal conv (K = 4, dilation = 3, hist = 9) + silu + residual update R += gv + silu(conv).
// state [kPleHist][kDH] oldest first, advanced; w [kDH][4] F16 (ggml ple_conv1d [4, 8192]). grid kDH / 128, 128.
__global__ void __launch_bounds__(128) k_ple_conv_add(const float* nv, const float* gv, float* state, const __half* w,
                                                      float* R, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kDH) return;
    float h0 = state[0 * kDH + ch], h1 = state[1 * kDH + ch], h2 = state[2 * kDH + ch];
    float h3 = state[3 * kDH + ch], h4 = state[4 * kDH + ch], h5 = state[5 * kDH + ch];
    float h6 = state[6 * kDH + ch], h7 = state[7 * kDH + ch], h8 = state[8 * kDH + ch];
    const float w0 = __half2float(w[4 * ch + 0]);
    const float w1 = __half2float(w[4 * ch + 1]);
    const float w2 = __half2float(w[4 * ch + 2]);
    const float w3 = __half2float(w[4 * ch + 3]);
    for (int c = 0; c < T; ++c) {
        const size_t idx = static_cast<size_t>(c) * kDH + ch;
        const float xn = nv[idx];
        float y = __fmaf_rn(h0, w0, 0.0f);
        y = __fmaf_rn(h3, w1, y);
        y = __fmaf_rn(h6, w2, y);
        y = __fmaf_rn(xn, w3, y);
        const float co = g_silu(y);
        R[idx] = __fadd_rn(R[idx], __fadd_rn(gv[idx], co));
        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = xn;
    }
    state[0 * kDH + ch] = h0;
    state[1 * kDH + ch] = h1;
    state[2 * kDH + ch] = h2;
    state[3 * kDH + ch] = h3;
    state[4 * kDH + ch] = h4;
    state[5 * kDH + ch] = h5;
    state[6 * kDH + ch] = h6;
    state[7 * kDH + ch] = h7;
    state[8 * kDH + ch] = h8;
}

// ---- Argmax over n logits per column (ties to the lower index): grid (ceil(n / 4096), T), then k_argmax_final.
__global__ void k_argmax(const float* logits, int n, unsigned long long* best) {
    const int i0 = blockIdx.x * 4096;
    akd::argmax_part(logits + static_cast<size_t>(blockIdx.y) * n + i0, min(4096, n - i0), i0, best + blockIdx.y);
}

__global__ void k_argmax_final(unsigned long long* best, int* out, int T) {
    for (int c = threadIdx.x; c < T; c += blockDim.x) {
        out[c] = akd::argmax_key_index(best[c]);
        best[c] = 0ull;
    }
}

// ---- The column-batched GEMVs of qgemv.cuh, instantiated here (internal linkage, fast-math TU).
template <int code, int NC>
__global__ void __launch_bounds__(128) k_gemv_ll(const uint8_t* W, const int8_t* xq, const float* xd, float* y,
                                                 int ystride, int rows, int K, int ncols) {
    const int c0 = blockIdx.y * NC;
    const int per_block = (blockDim.x >> 5) * akd::qgemv_ll_rows_per_warp(code);
    const int row0 = blockIdx.x * per_block;
    if (row0 >= rows || c0 >= ncols) return;
    akd::qgemv_ll_rows_mc<code, NC>(W + static_cast<size_t>(row0) * akd::qt_bytes(code, static_cast<size_t>(K)),
                                    xq + static_cast<size_t>(c0) * K, xd + static_cast<size_t>(c0) * (K >> 5),
                                    y + static_cast<size_t>(c0) * ystride + row0, ystride, min(per_block, rows - row0),
                                    K, min(NC, ncols - c0));
}

// Same GEMV reading the expert's base address from the GPU indirection table `ptrs[slot_idx] + mat_off`.
template <int code, int NC>
__global__ void __launch_bounds__(128) k_gemv_ll_ind(const uint8_t* const* ptrs, int slot_idx, size_t mat_off,
                                                     const int8_t* xq, const float* xd, float* y, int ystride, int rows,
                                                     int K, int ncols) {
    const int c0 = blockIdx.y * NC;
    const int per_block = (blockDim.x >> 5) * akd::qgemv_ll_rows_per_warp(code);
    const int row0 = blockIdx.x * per_block;
    if (row0 >= rows || c0 >= ncols) return;
    const uint8_t* W = ptrs[slot_idx] + mat_off;
    akd::qgemv_ll_rows_mc<code, NC>(W + static_cast<size_t>(row0) * akd::qt_bytes(code, static_cast<size_t>(K)),
                                    xq + static_cast<size_t>(c0) * K, xd + static_cast<size_t>(c0) * (K >> 5),
                                    y + static_cast<size_t>(c0) * ystride + row0, ystride, min(per_block, rows - row0),
                                    K, min(NC, ncols - c0));
}

// ---- Grouped expert kernels: one launch for all pairs of a layer, in passes of few columns. Pair p = column * 8 + k
// is the k-th expert of a column. ptrs[p] is that expert's weights, read when the kernel runs: the table may be filled
// after the launches are queued, but must stay as it is until the last of them has finished. Null skips the pair: its
// outputs keep what they held.
constexpr int kExpertGroupThreads = 128;

// Rows of one block. Rows of the down matrix are a quarter as long as those of gate and up: two passes of the warps
// are faster than one there (9 to 17% at 16 columns on an RTX 4060, equal at one).
__host__ __device__ constexpr int expert_group_rows(int code, int n_mats) {
    return (n_mats == 1 ? 2 : 1) * (kExpertGroupThreads / 32) * akd::qgemv_ll_rows_per_warp(code);
}

__host__ inline dim3 expert_group_grid(int code, int n_mats, int rows, int pairs) {
    const int per_block = expert_group_rows(code, n_mats);
    return dim3(n_mats * ((rows + per_block - 1) / per_block), pairs);
}

// Block bx of the N * ceil(rows / expert_group_rows) blocks that compute N matrices of one expert (at its weights, null
// = nothing to do) times one q8_1 column: matrix m, at expert + off_m, gives y_m[0..rows).
template <int code, int N>
__device__ __forceinline__ void expert_group_block(const uint8_t* expert, int bx, size_t off0, size_t off1,
                                                   const int8_t* xq, const float* xd, float* y0, float* y1, int rows,
                                                   int K) {
    static_assert(N == 1 || N == 2, "gate + up, or one matrix");
    if (!expert) return;
    constexpr int per_block = expert_group_rows(code, N);
    const int blocks = (rows + per_block - 1) / per_block;
    const bool second = N == 2 && bx >= blocks;
    const int row0 = (second ? bx - blocks : bx) * per_block;
    akd::qgemv_ll_rows_mc<code, 1>(
        expert + (second ? off1 : off0) + static_cast<size_t>(row0) * akd::qt_bytes(code, static_cast<size_t>(K)), xq,
        xd, (second ? y1 : y0) + row0, 0, min(per_block, rows - row0), K, 1);
}

// N matrices of every pair's expert, matrix m at ptrs[p] + off_m, each times the q8_1 column p / pairs_per_x of xq, xd
// (8: the pair's token column; 1: a column of its own). Writes y_m[p * rows + row], with the row arithmetic of
// k_gemv_ll_ind. off1 and y1 are unused if N is 1. grid expert_group_grid(code, N, rows, pairs).
template <int code, int N>
__global__ void __launch_bounds__(kExpertGroupThreads)
    k_expert_gemv_group(const uint8_t* const* ptrs, size_t off0, size_t off1, int pairs_per_x, const int8_t* xq,
                        const float* xd, float* y0, float* y1, int rows, int K) {
    const size_t p = blockIdx.y;
    const size_t c = p / pairs_per_x;
    expert_group_block<code, N>(ptrs[p], blockIdx.x, off0, off1, xq + c * K, xd + c * (K >> 5), y0 + p * rows,
                                N == 2 ? y1 + p * rows : nullptr, rows, K);
}

// k_swiglu_expert of every pair: columns of kFf values. grid (kFf / 256, pairs), 256 threads.
__global__ void __launch_bounds__(256)
    k_swiglu_expert_group(const uint8_t* const* ptrs, const float* gate, const float* up, int8_t* yq, float* yd) {
    if (!ptrs[blockIdx.y]) return;
    const size_t b0 = static_cast<size_t>(blockIdx.y) * kFf + blockIdx.x * 256;
    swiglu_expert_block(gate + b0, up + b0, yq + b0, yd + b0 / 32);
}

template <int code, int NC>
__global__ void __launch_bounds__(128) k_fgemv(const uint8_t* W, const float* x, float* y, int ystride, int rows,
                                               int K, int ncols) {
    const int c0 = blockIdx.y * NC;
    const int per_block = blockDim.x >> 5;
    const int row0 = blockIdx.x * per_block;
    if (row0 >= rows || c0 >= ncols) return;
    akd::fgemv_rows_mc<code, NC>(W + static_cast<size_t>(row0) * akd::qt_bytes(code, static_cast<size_t>(K)),
                                 x + static_cast<size_t>(c0) * K, y + static_cast<size_t>(c0) * ystride + row0,
                                 ystride, min(per_block, rows - row0), K, min(NC, ncols - c0));
}

// One warp per 32-value block: llama.cpp-exact q8_1 of x[0..n) (n a multiple of 32).
__global__ void k_quant(const float* x, int8_t* xq, float* xd, size_t n) {
    const size_t base = (static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32;
    if (base >= n) return;
    akd::q8_1_ll_lane(x[base + (threadIdx.x & 31)], xq + base, xd + base / 32, threadIdx.x & 31);
}

}  // namespace
}  // namespace q4x
