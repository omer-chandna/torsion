#pragma once

// CUDA device kernels for the qwen4exp engine (facts §3, docs/specs/2026-12-18-qwen4exp-facts.md).
// Shared between native/engines/qwen4exp/qwen4exp_cuda.cu and native/tools/qwen4exp_check/check_ops.cu
// so the parity harness tests the exact production kernels.
//
// Ruling M3-R1: every matrix multiply goes through qgemv.cuh's k_qgemv_ll / k_fgemv, and every
// elementwise / reduction / recurrence / attention kernel here produces column c's result
// independently of batch width T and chunking pf_cols.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "dequant.cuh"
#include "ops.cuh"
#include "qgemv.cuh"
#include "qtypes.h"

namespace akd::q4 {

constexpr int kD = 2048;
constexpr int kHc = 4;
constexpr int kDFlat = kD * kHc;  // 8192
constexpr int kLowRank = 256;

constexpr int kGdnHk = 16;
constexpr int kGdnHv = 32;
constexpr int kGdnDk = 128;
constexpr int kGdnConvC = 2 * kGdnHk * kGdnDk + kGdnHv * kGdnDk;  // 8192
constexpr int kGdnZ = kGdnHv * kGdnDk;                             // 4096

constexpr int kQsaHq = 16;
constexpr int kQsaHkv = 2;
constexpr int kQsaGqa = kQsaHq / kQsaHkv;  // 8
constexpr int kQsaHd = 256;
constexpr int kQsaRot = 64;

constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxRot = 64;
constexpr int kIdxPoolSize = 4;
constexpr int kIdxTopK = 512;

constexpr int kPleHeads = 16;
constexpr int kPleHeadDim = 128;
constexpr int kPleHist = 9;

constexpr int kMoeExperts = 256;
constexpr int kMoeTopK = 8;
constexpr int kMoeFfn = 512;

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }

__device__ __forceinline__ float xor_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float sum8(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

// ---- Row dequant helpers (covers token_embd Q5_K/Q6_K/Q8_0/Q4_K/F32 and PLE IQ4_NL/Q8_0) ----

__device__ __forceinline__ float dequant_any(int code, const uint8_t* row, int i) {
    switch (code) {
        case kQtQ5_K: return akd::dequant_at<kQtQ5_K>(row, i);
        case kQtIQ4_XS: return akd::dequant_at<kQtIQ4_XS>(row, i);
        case kQtIQ4_NL: return akd::dequant_at<kQtIQ4_NL>(row, i);
        case kQtBF16: return akd::dequant_at<kQtBF16>(row, i);
        case kQtF16: return akd::dequant_at<kQtF16>(row, i);
        case kQtQ6_K: return akd::q6k_at(row + (i >> 8) * 210, i & 255);
        case kQtQ8_0: {
            const uint8_t* blk = row + (i >> 5) * 34;
            return __fmul_rn(akd::qg_half(blk), static_cast<float>(reinterpret_cast<const int8_t*>(blk + 2)[i & 31]));
        }
        case kQtQ4_K: {
            const uint8_t* blk = row + (i >> 8) * 144;
            return akd::q4k_at(blk + 4, blk + 16, akd::qg_half(blk), akd::qg_half(blk + 2), i & 255);
        }
        default:  // kQtF32
            return reinterpret_cast<const float*>(row)[i];
    }
}

// §3.1: Dequantize T staged token_embd rows and replicate each across hc = 4 streams into R[T][hc * d].
// Grid (T), 256 threads.
__global__ void __launch_bounds__(256) k_embed_hc_init(const uint8_t* staged_rows, size_t row_bytes, int code, float* R,
                                                       int d, int hc) {
    const int c = blockIdx.x;
    const uint8_t* row = staged_rows + static_cast<size_t>(c) * row_bytes;
    float* dst = R + static_cast<size_t>(c) * hc * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = dequant_any(code, row, i);
        for (int s = 0; s < hc; ++s) {
            dst[s * d + i] = v;
        }
    }
}

// ---- §3.2 / §3.3 / §3.5 Hyper-connections ----

// Step 1 of hc_mix: per-stream RMSNorm(R[c, s]) * norm_w[s*d ..].
// Grid (hc, T), 256 threads.
__global__ void __launch_bounds__(256) k_hc_norm(const float* R, const float* norm_w, float* xn, int d, int hc,
                                                 float eps) {
    const int s = blockIdx.x;
    const int c = blockIdx.y;
    const float* src = R + (static_cast<size_t>(c) * hc + s) * d;
    const float* w = norm_w + static_cast<size_t>(s) * d;
    float* dst = xn + (static_cast<size_t>(c) * hc + s) * d;
    akd::rmsnorm_row(src, w, dst, d, eps);
}

// Step 2 of hc_mix: scale y_raw by 1/hc; lo = silu(y[0..low_rank)); inject = y[low_rank..+hc) if non-null.
// Grid (T), 256 threads (supports low_rank <= 256).
__global__ void __launch_bounds__(256) k_hc_lo_inject(const float* y_raw, int y_stride, float* lo, float* inject,
                                                      int hc, int low_rank) {
    const int c = blockIdx.x;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float* y = y_raw + static_cast<size_t>(c) * y_stride;
    for (int i = threadIdx.x; i < low_rank; i += blockDim.x) {
        lo[static_cast<size_t>(c) * low_rank + i] = siluf(y[i] * inv_hc);
    }
    if (inject && threadIdx.x < hc) {
        inject[static_cast<size_t>(c) * hc + threadIdx.x] = y[low_rank + threadIdx.x] * inv_hc;
    }
}

// Step 3 of hc_mix: cur[c, i] = (1/hc) * sum_{s=0..hc-1} xn[c, s, i] * sigmoid(g[c, s, i]) in exact order s=0..hc-1.
// Grid ((d + 255) / 256, T), 256 threads.
__global__ void __launch_bounds__(256) k_hc_finish(const float* xn, const float* g, float* cur, int d, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (i >= d) return;
    const size_t base = static_cast<size_t>(c) * hc * d;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const size_t idx = base + static_cast<size_t>(s) * d + i;
        acc += xn[idx] * sigmoidf(g[idx]);
    }
    cur[static_cast<size_t>(c) * d + i] = acc / static_cast<float>(hc);
}

// §3.3: R[c, s, i] += block_out[c, i] * (2 * sigmoid(inject[c, s])).
// Grid ((d + 255) / 256, T), 256 threads.
__global__ void __launch_bounds__(256) k_hc_combine(float* R, const float* block_out, const float* inject, int d,
                                                    int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (i >= d) return;
    const float bo = block_out[static_cast<size_t>(c) * d + i];
    const float* inj = inject + static_cast<size_t>(c) * hc;
    float* rcol = R + static_cast<size_t>(c) * hc * d;
    for (int s = 0; s < hc; ++s) {
        rcol[static_cast<size_t>(s) * d + i] += bo * (2.0f * sigmoidf(inj[s]));
    }
}

// ---- §3.6 PLE (layer 1) ----

// Dequantize T * 16 staged n-gram rows (each ple_head_dim=128 values, IQ4_NL or Q8_0) into e[T][2048].
// Grid (16, T), 128 threads.
__global__ void __launch_bounds__(128) k_ple_dequant(const uint8_t* staged, size_t row_bytes, int code, float* e_out,
                                                     int n_heads, int head_dim) {
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    const uint8_t* row = staged + (static_cast<size_t>(c) * n_heads + h) * row_bytes;
    float* dst = e_out + (static_cast<size_t>(c) * n_heads + h) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        dst[i] = dequant_any(code, row, i);
    }
}

// Per-stream PLE gate, gv, and nv:
//   kn = RMSNorm(key[c,s]) * norm_key[s]
//   qn = RMSNorm(R[c,s])   * norm_query[s]
//   sc = dot(kn, qn) / sqrt(d)
//   gate = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6)))
//   gv[c,s,i] = value[c,i] * gate
//   nv[c,s]   = RMSNorm(gv[c,s]) * norm_conv[s]
// Grid (hc, T), 256 threads.
__global__ void __launch_bounds__(256) k_ple_gate_nv(const float* R, const float* key, const float* value,
                                                     const float* norm_key, const float* norm_query,
                                                     const float* norm_conv, float* gv_out, float* nv_out, int d,
                                                     int hc, float eps) {
    const int s = blockIdx.x;
    const int c = blockIdx.y;
    const size_t off = (static_cast<size_t>(c) * hc + s) * d;
    const float* r_s = R + off;
    const float* k_s = key + off;
    const float* v_c = value + static_cast<size_t>(c) * d;
    const float* wk = norm_key + static_cast<size_t>(s) * d;
    const float* wq = norm_query + static_cast<size_t>(s) * d;
    const float* wc = norm_conv + static_cast<size_t>(s) * d;

    float ssk = 0.0f, ssq = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float kv = k_s[i];
        const float qv = r_s[i];
        ssk += kv * kv;
        ssq += qv * qv;
    }
    const float inv_k = rsqrtf(akd::block_sum(ssk) / static_cast<float>(d) + eps);
    const float inv_q = rsqrtf(akd::block_sum(ssq) / static_cast<float>(d) + eps);

    float dot = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float kn = k_s[i] * inv_k * wk[i];
        const float qn = r_s[i] * inv_q * wq[i];
        dot += kn * qn;
    }
    const float sc = akd::block_sum(dot) * rsqrtf(static_cast<float>(d));
    const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    const float gate = sigmoidf(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));

    float ssg = 0.0f;
    float* gv_s = gv_out + off;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float g = v_c[i] * gate;
        gv_s[i] = g;
        ssg += g * g;
    }
    const float inv_g = rsqrtf(akd::block_sum(ssg) / static_cast<float>(d) + eps);
    float* nv_s = nv_out + off;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        nv_s[i] = gv_s[i] * inv_g * wc[i];
    }
}

// Dilation-3 depthwise conv over 9-token history + residual update: R = R + gv + silu(conv).
// Sequential over c = 0..T-1 per channel so chunking never changes a bit.
// Grid ((D + 255) / 256), 256 threads.
__global__ void __launch_bounds__(256) k_ple_conv_add(float* R, const float* gv, const float* nv, const float* conv_w,
                                                      float* conv_hist, int D, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= D) return;
    float h[kPleHist];
#pragma unroll
    for (int j = 0; j < kPleHist; ++j) {
        h[j] = conv_hist[static_cast<size_t>(j) * D + ch];
    }
    const float4 w = reinterpret_cast<const float4*>(conv_w)[ch];
    for (int c = 0; c < T; ++c) {
        const size_t idx = static_cast<size_t>(c) * D + ch;
        const float cur = nv[idx];
        const float conv = w.x * h[0] + w.y * h[3] + w.z * h[6] + w.w * cur;
        R[idx] = R[idx] + gv[idx] + siluf(conv);
#pragma unroll
        for (int j = 0; j < kPleHist - 1; ++j) h[j] = h[j + 1];
        h[kPleHist - 1] = cur;
    }
#pragma unroll
    for (int j = 0; j < kPleHist; ++j) {
        conv_hist[static_cast<size_t>(j) * D + ch] = h[j];
    }
}

// ---- §3.7 Gated DeltaNet ----

// Causal conv1d (k=4) + SiLU over T columns, updating 3-token conv_state[3][C] in place.
// Grid ((C + 255) / 256), 256 threads.
__global__ void __launch_bounds__(256) k_gdn_conv(const float* qkvz, int qkvz_stride, float* conv_state,
                                                  const float* conv_w, float* conv_out, int C, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float s0 = conv_state[ch];
    float s1 = conv_state[C + ch];
    float s2 = conv_state[2 * C + ch];
    const float4 w = reinterpret_cast<const float4*>(conv_w)[ch];
    for (int c = 0; c < T; ++c) {
        const float xn = qkvz[static_cast<size_t>(c) * qkvz_stride + ch];
        const float y = s0 * w.x + s1 * w.y + s2 * w.z + xn * w.w;
        conv_out[static_cast<size_t>(c) * C + ch] = siluf(y);
        s0 = s1;
        s1 = s2;
        s2 = xn;
    }
    conv_state[ch] = s0;
    conv_state[C + ch] = s1;
    conv_state[2 * C + ch] = s2;
}

__device__ __forceinline__ void gdn_step8(float4* m, const float4* kk, float decay, float beta, float vj) {
    float sk = 0.0f;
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
    float o = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) o += m[q].x * qq[q].x + m[q].y * qq[q].y + m[q].z * qq[q].z + m[q].w * qq[q].w;
    return sum8(o);
}

// Gated delta rule over T tokens, matching qwen35's k_gdn state layout and register tiling.
// Note facts §3.7: ba columns (2*Hv apart) are [beta 0..Hv-1 | alpha Hv..2*Hv-1].
// Grid (Hv, kGdnDk / 32), 256 threads.
constexpr int kGdnSub = 8;
constexpr int kGdnRows = 32;
__global__ void __launch_bounds__(256) k_gdn_delta(const float* conv, int C, const float* ba, const float* dt_bias,
                                                   const float* ssm_a, float* state, float* out, int out_stride, int Hk,
                                                   int Hv, float eps, int T) {
    __shared__ __align__(16) float qs[kGdnSub][kGdnDk];
    __shared__ __align__(16) float ks[kGdnSub][kGdnDk];
    __shared__ float vs[kGdnSub][kGdnRows];
    __shared__ float sdecay[kGdnSub], sbeta[kGdnSub];

    const int h = blockIdx.x;
    const int kh = h % Hk;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 3;
    const int sub = lane & 7;
    const int rl = warp * 4 + g;
    const int jb = blockIdx.y * kGdnRows;
    const int j = jb + rl;
    const int d0 = sub * 4;

    float* Srow = state + (static_cast<size_t>(h) * kGdnDk + j) * kGdnDk;
    float4 m[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) m[q] = *reinterpret_cast<const float4*>(Srow + d0 + 32 * q);

    auto load4 = [&](const float* v, float4* dst) {
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[q] = *reinterpret_cast<const float4*>(v + d0 + 32 * q);
    };

    const float scale = rsqrtf(static_cast<float>(kGdnDk));
    for (int c0 = 0; c0 < T; c0 += kGdnSub) {
        const int n = min(kGdnSub, T - c0);
        __syncthreads();
        if (warp < n) {
            const int cc = warp;
            const int c = c0 + cc;
            const float* col = conv + static_cast<size_t>(c) * C;
            float rq[4], rk[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                rq[i] = col[kh * kGdnDk + lane + 32 * i];
                rk[i] = col[Hk * kGdnDk + kh * kGdnDk + lane + 32 * i];
            }
            float tq = 0.0f, tk = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                tq += xor_sum32(rq[i] * rq[i]);
                tk += xor_sum32(rk[i] * rk[i]);
            }
            const float iq = rsqrtf(tq + eps);
            const float ik = rsqrtf(tk + eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qs[cc][lane + 32 * i] = rq[i] * iq;
                ks[cc][lane + 32 * i] = rk[i] * ik;
            }
            vs[cc][lane] = col[2 * Hk * kGdnDk + h * kGdnDk + jb + lane];
            if (lane == 0) {
                const float* bac = ba + static_cast<size_t>(c) * 2 * Hv;
                // beta first (0..Hv-1), alpha second (Hv..2*Hv-1) — facts §3.7!
                sbeta[cc] = sigmoidf(bac[h]);
                const float a = bac[Hv + h] + dt_bias[h];
                const float sp = a > 20.0f ? a : logf(1.0f + expf(a));
                sdecay[cc] = expf(sp * ssm_a[h]);
            }
        }
        __syncthreads();
        for (int cc = 0; cc < n; ++cc) {
            float4 kk[4], qq[4];
            load4(ks[cc], kk);
            load4(qs[cc], qq);
            gdn_step8(m, kk, sdecay[cc], sbeta[cc], vs[cc][rl]);
            const float oj = dot8(m, qq);
            if (sub == 0) out[static_cast<size_t>(c0 + cc) * out_stride + h * kGdnDk + j] = oj * scale;
        }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) *reinterpret_cast<float4*>(Srow + d0 + 32 * q) = m[q];
}

// Per value head: RMSNorm(o) * ssm_norm * sigmoid(z) (SIGMOID, not SiLU — facts §3.7).
// Grid (Hv, T), 128 threads.
__global__ void __launch_bounds__(128) k_gdn_gated_norm(const float* o, const float* qkvz, int qkvz_stride, int z_off,
                                                        const float* w, float* y_out, int n, float eps) {
    __shared__ float red[4];
    const int h = blockIdx.x;
    const size_t c = blockIdx.y;
    const int t = threadIdx.x;
    const float val = o[c * n + h * kGdnDk + t];
    const float ss = xor_sum32(val * val);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float zz = qkvz[c * qkvz_stride + z_off + h * kGdnDk + t];
    y_out[c * n + h * kGdnDk + t] = val * rsqrtf(tot / kGdnDk + eps) * w[t] * sigmoidf(zz);
}

// ---- §3.8 QSA Full Attention + Indexer ----

// q/k RMSNorm per head + partial NeoX RoPE (64 of 256) + fp16 KV cache append at pos + c.
// qg columns (8192 apart): [Hq x (q 256 | gate 256)]; kin/vin columns (512 apart): [Hkv x 256].
// Grid ((Hq + Hkv + 7) / 8, T), 256 threads (1 warp per head).
__global__ void __launch_bounds__(256) k_qsa_prep(const float* qg, const float* kin, const float* vin, const float* qw,
                                                  const float* kw, float* qout, __half* kc, __half* vc, int pos_base,
                                                  int Hq, int Hkv, float eps, float theta, int n_rot, int max_seq) {
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int c = blockIdx.y;
    if (head >= Hq + Hkv) return;
    const bool isk = head >= Hq;
    const int hh = isk ? head - Hq : head;
    const float* src = isk ? (kin + (static_cast<size_t>(c) * Hkv + hh) * kQsaHd)
                           : (qg + static_cast<size_t>(c) * (Hq * 2 * kQsaHd) + hh * 2 * kQsaHd);
    const float* w = isk ? kw : qw;
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        vals[j] = src[lane + 32 * j];
        ss += vals[j] * vals[j];
    }
    ss = xor_sum32(ss);
    const float inv = rsqrtf(ss / kQsaHd + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) vals[j] = vals[j] * inv * w[lane + 32 * j];
    const int pos = pos_base + c;
    const int half_rot = n_rot / 2;  // 32: pair (lane, lane+32) sits in vals[0], vals[1]
    if (lane < half_rot) {
        const float freq = powf(theta, -2.0f * static_cast<float>(lane) / static_cast<float>(n_rot));
        float s, cs;
        sincosf(static_cast<float>(pos) * freq, &s, &cs);
        const float x1 = vals[0], x2 = vals[1];
        vals[0] = x1 * cs - x2 * s;
        vals[1] = x2 * cs + x1 * s;
    }
    if (!isk) {
        float* dst = qout + (static_cast<size_t>(c) * Hq + hh) * kQsaHd;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[lane + 32 * j] = vals[j];
    } else if (pos < max_seq) {
        const size_t off = (static_cast<size_t>(pos) * Hkv + hh) * kQsaHd;
        const float* vsrc = vin + (static_cast<size_t>(c) * Hkv + hh) * kQsaHd;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            kc[off + lane + 32 * j] = __float2half_rn(vals[j]);
            vc[off + lane + 32 * j] = __float2half_rn(vsrc[lane + 32 * j]);
        }
    }
}

// Store raw indexer keys as fp16 at pos_base + c. Grid (T), 128 threads.
__global__ void __launch_bounds__(128) k_idx_store_raw(const float* ik_raw, __half* idx_raw_k, int pos_base,
                                                       int max_seq) {
    const int c = blockIdx.x;
    const int pos = pos_base + c;
    if (pos >= max_seq) return;
    const int i = threadIdx.x;
    idx_raw_k[static_cast<size_t>(pos) * kIdxDim + i] = __float2half_rn(ik_raw[static_cast<size_t>(c) * kIdxDim + i]);
}

// Form pooled keys for completed blocks b in [b_start, b_start + gridDim.x):
//   pk = (((k0 + k1) + k2) + k3) * 0.25 -> RMSNorm * k_norm -> partial NeoX RoPE (64/128) at 4*b -> fp16.
// Grid (n_blocks), 128 threads.
__global__ void __launch_bounds__(128) k_idx_pool_blocks(const __half* idx_raw_k, const float* k_norm_w,
                                                         __half* idx_pool_k, int b_start, float eps, float theta,
                                                         int n_rot) {
    __shared__ float sm[kIdxDim];
    __shared__ float red[4];
    const int b = b_start + blockIdx.x;
    const int i = threadIdx.x;
    const size_t r0 = static_cast<size_t>(b * kIdxPoolSize) * kIdxDim + i;
    const float k0 = __half2float(idx_raw_k[r0]);
    const float k1 = __half2float(idx_raw_k[r0 + kIdxDim]);
    const float k2 = __half2float(idx_raw_k[r0 + 2 * kIdxDim]);
    const float k3 = __half2float(idx_raw_k[r0 + 3 * kIdxDim]);
    const float v = (((k0 + k1) + k2) + k3) * 0.25f;

    const float ss = xor_sum32(v * v);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    sm[i] = v * rsqrtf(tot / kIdxDim + eps) * k_norm_w[i];
    __syncthreads();

    float out = sm[i];
    const int half_rot = n_rot / 2;  // 32
    if (i < half_rot) {
        const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
        float s, cs;
        sincosf(static_cast<float>(b * kIdxPoolSize) * freq, &s, &cs);
        out = sm[i] * cs - sm[i + half_rot] * s;
    } else if (i < n_rot) {
        const int ii = i - half_rot;
        const float freq = powf(theta, -2.0f * static_cast<float>(ii) / static_cast<float>(n_rot));
        float s, cs;
        sincosf(static_cast<float>(b * kIdxPoolSize) * freq, &s, &cs);
        out = sm[i] * cs + sm[ii] * s;
    }
    idx_pool_k[static_cast<size_t>(b) * kIdxDim + i] = __float2half_rn(out);
}

// Prepare indexer queries for sparse columns c in [c_start, c_start + gridDim.y):
//   RMSNorm(iq_raw[c, h]) * q_norm -> partial NeoX RoPE (64/128) at pos_base + c.
// Grid (4, n_sparse), 128 threads.
__global__ void __launch_bounds__(128) k_idx_q_prep(const float* iq_raw, const float* q_norm_w, float* iq_out,
                                                    int c_start, int pos_base, float eps, float theta, int n_rot) {
    __shared__ float sm[kIdxDim];
    __shared__ float red[4];
    const int h = blockIdx.x;
    const int cs_idx = blockIdx.y;
    const int c = c_start + cs_idx;
    const int i = threadIdx.x;
    const float v = iq_raw[(static_cast<size_t>(c) * kIdxHeads + h) * kIdxDim + i];
    const float ss = xor_sum32(v * v);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    sm[i] = v * rsqrtf(tot / kIdxDim + eps) * q_norm_w[i];
    __syncthreads();

    float out = sm[i];
    const int half_rot = n_rot / 2;
    const int pos = pos_base + c;
    if (i < half_rot) {
        const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
        float s, cs;
        sincosf(static_cast<float>(pos) * freq, &s, &cs);
        out = sm[i] * cs - sm[i + half_rot] * s;
    } else if (i < n_rot) {
        const int ii = i - half_rot;
        const float freq = powf(theta, -2.0f * static_cast<float>(ii) / static_cast<float>(n_rot));
        float s, cs;
        sincosf(static_cast<float>(pos) * freq, &s, &cs);
        out = sm[i] * cs + sm[ii] * s;
    }
    iq_out[(static_cast<size_t>(cs_idx) * kIdxHeads + h) * kIdxDim + i] = out;
}

// Indexer block scores for a mini-batch of sparse columns (one warp per pool block b).
// score[b] = (1/sqrt(128)) * sum_{h=0..3} max(dot(iq[h], widen(pk[b])), 0).
// Grid ((max_n_pool + 7) / 8, n_batch), 256 threads.
__global__ void __launch_bounds__(256) k_idx_score(const float* iq, const __half* idx_pool_k, float* scores,
                                                   int score_stride, int pos_first_sparse, int n_batch) {
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int bc = blockIdx.y;
    if (bc >= n_batch) return;
    const int r = pos_first_sparse + bc;
    const int n_pool = (r + 1) / kIdxPoolSize;
    if (b >= n_pool) return;

    const __half* pk = idx_pool_k + static_cast<size_t>(b) * kIdxDim;
    float pkv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) pkv[j] = __half2float(pk[lane + 32 * j]);

    const float* iq_col = iq + static_cast<size_t>(bc) * kIdxHeads * kIdxDim;
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = iq_col + h * kIdxDim;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot += qh[lane + 32 * j] * pkv[j];
        dot = xor_sum32(dot);
        if (dot > 0.0f) sum += dot;
    }
    if (lane == 0) {
        scores[static_cast<size_t>(bc) * score_stride + b] = sum * rsqrtf(static_cast<float>(kIdxDim));
    }
}

// Strict total order for top-k blocks: higher score first; ties go to lower block index.
__device__ __forceinline__ bool idx_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Bitonic sort of 512 elements in shared memory (ascending if ASC, descending otherwise).
template <bool ASC>
__device__ __forceinline__ void bitonic_sort_512(float* sv, int* si) {
    const int t = threadIdx.x;  // 0..255
    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int pos = 2 * t - (t & (stride - 1));
            const int partner = pos ^ stride;
            const bool dir = ((pos & size) == 0);
            const bool want_a_better = ASC ? !dir : dir;
            const float va = sv[pos], vb = sv[partner];
            const int ia = si[pos], ib = si[partner];
            const bool a_better = idx_better(va, ia, vb, ib);
            if (a_better != want_a_better) {
                sv[pos] = vb;
                si[pos] = ib;
                sv[partner] = va;
                si[partner] = ia;
            }
            __syncthreads();
        }
    }
}

// Bitonic merge of a 512-element bitonic sequence into descending order.
__device__ __forceinline__ void bitonic_merge_desc_512(float* sv, int* si) {
    const int t = threadIdx.x;  // 0..255
    for (int stride = 256; stride > 0; stride >>= 1) {
        const int pos = 2 * t - (t & (stride - 1));
        const int partner = pos ^ stride;
        const float va = sv[pos], vb = sv[partner];
        const int ia = si[pos], ib = si[partner];
        if (!idx_better(va, ia, vb, ib)) {
            sv[pos] = vb;
            si[pos] = ib;
            sv[partner] = va;
            si[partner] = ia;
        }
        __syncthreads();
    }
}

// Exact deterministic top-512 block selection per sparse column using tiled Bitonic Half-Cleaner.
// Ties go strictly to the lower block index, matching akd::ref::qsa_top_k_blocks bit-for-bit.
// Grid (n_batch), 256 threads.
__global__ void __launch_bounds__(256) k_idx_topk(const float* scores, int score_stride, int32_t* out_ids,
                                                  int pos_first_sparse) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    const int bc = blockIdx.x;
    const int t = threadIdx.x;
    const int r = pos_first_sparse + bc;
    const int n_pool = (r + 1) / kIdxPoolSize;
    const float* sc = scores + static_cast<size_t>(bc) * score_stride;

    // Load first 512 blocks into [0..511] and sort descending.
    for (int k = 0; k < 2; ++k) {
        const int i = t + k * 256;
        if (i < n_pool) {
            sv[i] = sc[i];
            si[i] = i;
        } else {
            sv[i] = -1.0e30f;
            si[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    bitonic_sort_512<false>(sv, si);

    // Stream remaining tiles of 512 blocks through [512..1023], keeping top 512 in [0..511].
    for (int base = 512; base < n_pool; base += 512) {
        for (int k = 0; k < 2; ++k) {
            const int i = t + k * 256;
            const int b = base + i;
            if (b < n_pool) {
                sv[512 + i] = sc[b];
                si[512 + i] = b;
            } else {
                sv[512 + i] = -1.0e30f;
                si[512 + i] = 0x7fffffff;
            }
        }
        __syncthreads();
        bitonic_sort_512<true>(sv + 512, si + 512);
        // Half-cleaner: compare [i] with [512 + i], keeping better in [i]; [0..511] stays bitonic.
        for (int k = 0; k < 2; ++k) {
            const int i = t + k * 256;
            const float va = sv[i], vb = sv[512 + i];
            const int ia = si[i], ib = si[512 + i];
            if (idx_better(vb, ib, va, ia)) {
                sv[i] = vb;
                si[i] = ib;
            }
        }
        __syncthreads();
        bitonic_merge_desc_512(sv, si);
    }

    int32_t* dst = out_ids + static_cast<size_t>(bc) * kIdxTopK;
    dst[t] = si[t];
    dst[t + 256] = si[t + 256];
}

// Unified dense/sparse GQA-8 attention + sigmoid gate.
// Column c at rank r = pos_base + c:
//   if (r + 1) / 4 <= 512: dense over [0, r]
//   else: sparse over picked_blocks[(c - c_sparse_start) * 512 .. +512] (each 4 cells) + open tail.
// Output y_out[c * Hq * 256 + h * 256 + dd] = o * sigmoid(gate).
// Grid (Hq, T), 256 threads (8 warps per block, ~8.2 KiB shared memory).
__global__ void __launch_bounds__(256) k_qsa_attn(const float* q, const float* qg, const __half* kc, const __half* vc,
                                                  const int32_t* picked_blocks, int c_sparse_start, float* y_out,
                                                  int pos_base, int Hq, int Hkv, int max_seq) {
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][kQsaHd];

    const int h = blockIdx.x;
    const int c = blockIdx.y;
    const int kv = h / (Hq / Hkv);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int seq = min(pos_base + c + 1, max_seq);
    const int n_pool = seq / kIdxPoolSize;
    const bool sparse = (n_pool > kIdxTopK) && (picked_blocks != nullptr);
    const int tail_start = n_pool * kIdxPoolSize;
    const int n_picked_cells = kIdxTopK * kIdxPoolSize;  // 2048
    const int n_cells = sparse ? (n_picked_cells + (seq - tail_start)) : seq;
    const int32_t* blocks = sparse ? (picked_blocks + static_cast<size_t>(c - c_sparse_start) * kIdxTopK) : nullptr;

    const float scale = rsqrtf(static_cast<float>(kQsaHd));
    const float* qh = q + (static_cast<size_t>(c) * Hq + h) * kQsaHd + lane * 8;
    float qr[8], acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        qr[j] = qh[j] * scale;
        acc[j] = 0.0f;
    }
    float m = -1.0e30f;
    float l = 0.0f;

    for (int ci = warp; ci < n_cells; ci += 8) {
        int t;
        if (!sparse) {
            t = ci;
        } else if (ci < n_picked_cells) {
            t = blocks[ci >> 2] * kIdxPoolSize + (ci & 3);
        } else {
            t = tail_start + (ci - n_picked_cells);
        }
        const size_t off = (static_cast<size_t>(t) * Hkv + kv) * kQsaHd + lane * 8;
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
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot += qr[j] * kf[j];
        dot = xor_sum32(dot);
        const float mn = fmaxf(m, dot);
        const float corr = expf(m - mn);
        const float p = expf(dot - mn);
        l = l * corr + p;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * corr + p * vf[j];
        m = mn;
    }

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][lane * 8 + j] = acc[j];
    __syncthreads();

    const int dd = threadIdx.x;  // 0..255
    float M = -1.0e30f;
    for (int w = 0; w < 8; ++w) M = fmaxf(M, sm_m[w]);
    float L = 0.0f, o = 0.0f;
    for (int w = 0; w < 8; ++w) {
        const float e = sm_l[w] > 0.0f ? expf(sm_m[w] - M) : 0.0f;
        L += sm_l[w] * e;
        o += sm_o[w][dd] * e;
    }
    const float gate = qg[static_cast<size_t>(c) * (Hq * 2 * kQsaHd) + h * 2 * kQsaHd + kQsaHd + dd];
    y_out[(static_cast<size_t>(c) * Hq + h) * kQsaHd + dd] = (L > 0.0f ? o / L : 0.0f) * sigmoidf(gate);
}

// ---- §3.9 MoE + Shared Expert ----

// Fused softmax -> iterative top-8 (ties to lower expert index) -> clamped normalize (1/max(sum, 6.103515625e-5)).
// Grid (T), 256 threads (1 thread per expert).
__global__ void __launch_bounds__(256) k_moe_router(const float* logits, int32_t* ids_out, float* weights_out) {
    __shared__ float sm_p[kMoeExperts];
    __shared__ uint8_t sm_used[kMoeExperts];
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    __shared__ float sm_sel_w[kMoeTopK];

    const int c = blockIdx.x;
    const int e = threadIdx.x;  // 0..255
    const int lane = e & 31;
    const int warp = e >> 5;

    const float v = logits[static_cast<size_t>(c) * kMoeExperts + e];
    const float mx = akd::block_max(v);
    const float ep = expf(v - mx);
    const float sum = akd::block_sum(ep);
    sm_p[e] = sum > 0.0f ? ep / sum : 0.0f;
    sm_used[e] = 0;
    __syncthreads();

    float top_sum = 0.0f;
    for (int i = 0; i < kMoeTopK; ++i) {
        float best = sm_used[e] ? -1.0f : sm_p[e];
        int idx = sm_used[e] ? 0x7fffffff : e;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_down_sync(0xffffffff, best, off);
            const int oi = __shfl_down_sync(0xffffffff, idx, off);
            if (ob > best || (ob == best && oi < idx)) {
                best = ob;
                idx = oi;
            }
        }
        if (lane == 0) {
            sm_val[warp] = best;
            sm_idx[warp] = idx;
        }
        __syncthreads();
        if (warp == 0) {
            best = (lane < 8) ? sm_val[lane] : -1.0f;
            idx = (lane < 8) ? sm_idx[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ob = __shfl_down_sync(0xffffffff, best, off);
                const int oi = __shfl_down_sync(0xffffffff, idx, off);
                if (ob > best || (ob == best && oi < idx)) {
                    best = ob;
                    idx = oi;
                }
            }
            if (lane == 0) {
                sm_used[idx] = 1;
                ids_out[static_cast<size_t>(c) * kMoeTopK + i] = idx;
                sm_sel_w[i] = best;
            }
        }
        __syncthreads();
        if (e == 0) top_sum += sm_sel_w[i];
    }
    if (e == 0) {
        const float inv = 1.0f / fmaxf(top_sum, 6.103515625e-5f);
        for (int i = 0; i < kMoeTopK; ++i) {
            weights_out[static_cast<size_t>(c) * kMoeTopK + i] = sm_sel_w[i] * inv;
        }
    }
}

// Elementwise silu(gate) * up over n floats. Grid ((n + 255) / 256), 256 threads.
__global__ void __launch_bounds__(256) k_silu_mul_flat(const float* gate, const float* up, float* out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluf(gate[i]) * up[i];
}

// Gather m columns of q8_1 activations (K int8 + K/32 scales) indexed by col_idx[0..m-1].
// Grid (m), 256 threads.
__global__ void __launch_bounds__(256) k_gather_q8_1(const int8_t* src_q, const float* src_d, const int32_t* col_idx,
                                                     int8_t* dst_q, float* dst_d, int K) {
    const int j = blockIdx.x;
    const int src_c = col_idx[j];
    const int kd = K >> 5;
    const int8_t* sq = src_q + static_cast<size_t>(src_c) * K;
    int8_t* dq = dst_q + static_cast<size_t>(j) * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) dq[i] = sq[i];
    const float* sd = src_d + static_cast<size_t>(src_c) * kd;
    float* dd = dst_d + static_cast<size_t>(j) * kd;
    for (int i = threadIdx.x; i < kd; i += blockDim.x) dd[i] = sd[i];
}

// Scatter m expert outputs [m][d] into slot_out[dst_slot[j]][d] where dst_slot[j] = sub_c * 8 + rank_i.
// Grid (m), 256 threads.
__global__ void __launch_bounds__(256) k_scatter_f32(const float* src, const int32_t* dst_slot, float* slot_out,
                                                     int d) {
    const int j = blockIdx.x;
    const int slot = dst_slot[j];
    const float* s = src + static_cast<size_t>(j) * d;
    float* dst = slot_out + static_cast<size_t>(slot) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) dst[i] = s[i];
}

// Combine routed expert outputs in exact selection order 0..7 + shared_out * sigmoid(shared_gate_logit).
// Grid ((d + 255) / 256, n_sub), 256 threads.
__global__ void __launch_bounds__(256) k_moe_combine_shared(const float* slot_out, const float* weights,
                                                            const float* sh_out, const float* sh_gate_logit,
                                                            float* out, int c_offset, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int sc = blockIdx.y;
    if (i >= d) return;
    const int c = c_offset + sc;
    const float* w = weights + static_cast<size_t>(c) * kMoeTopK;
    const float* base = slot_out + static_cast<size_t>(sc) * kMoeTopK * d + i;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < kMoeTopK; ++r) {
        acc += w[r] * base[static_cast<size_t>(r) * d];
    }
    const float sh_g = sigmoidf(sh_gate_logit[c]);
    out[static_cast<size_t>(c) * d + i] = acc + sh_out[static_cast<size_t>(c) * d + i] * sh_g;
}

// Argmax over T logit rows [T][vocab] -> argmax_out[T] (ties to lower token id).
// Grid (T), 256 threads.
__global__ void __launch_bounds__(256) k_argmax_rows(const float* logits, int vocab, int32_t* argmax_out) {
    const int c = blockIdx.x;
    const int idx = akd::argmax_block(logits + static_cast<size_t>(c) * vocab, vocab);
    if (threadIdx.x == 0) argmax_out[c] = idx;
}

}  // namespace akd::q4
