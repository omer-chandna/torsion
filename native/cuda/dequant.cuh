#pragma once

// Quantized GGUF matrix (Q8_0 / Q4_K / Q6_K, rows x K) expanded to row-major fp16, for cuBLAS prefill GEMMs, and
// row dequantization to f32 for the qwen4exp formats.

#include <cuda_fp16.h>
#include <cstdint>

#include "ops.cuh"
#include "qtypes.h"

namespace akd {

template <int type>
__global__ void pf_dequant_f16(const uint8_t* W, __half* out, int rows, int K) {
    const size_t n = static_cast<size_t>(rows) * K;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x * 2;
    for (size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2; i < n; i += stride) {
        const size_t r = i / K;
        const int col = static_cast<int>(i - r * K);  // even, and K is a multiple of 32, so i + 1 is in the row
        float v0, v1;
        if (type == 0) {
            const uint8_t* blk = W + r * (K / 32) * 34 + (col >> 5) * 34;
            const float d = akd::qg_half(blk);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            v0 = d * static_cast<float>(qs[col & 31]);
            v1 = d * static_cast<float>(qs[(col & 31) + 1]);
        } else if (type == 1) {
            const uint8_t* blk = W + r * (K / 256) * 144 + (col >> 8) * 144;
            const float d = akd::qg_half(blk);
            const float dm = akd::qg_half(blk + 2);
            v0 = akd::q4k_at(blk + 4, blk + 16, d, dm, col & 255);
            v1 = akd::q4k_at(blk + 4, blk + 16, d, dm, (col & 255) + 1);
        } else {
            const uint8_t* blk = W + r * (K / 256) * 210 + (col >> 8) * 210;
            v0 = akd::q6k_at(blk, col & 255);
            v1 = akd::q6k_at(blk, (col & 255) + 1);
        }
        *reinterpret_cast<__half2*>(out + i) = __floats2half2_rn(v0, v1);
    }
}

// ---- qwen4exp row dequantization to f32 (facts §6): Q5_K (token_embd), IQ4_XS, IQ4_NL (n-gram rows), BF16, and F16
// widening. Values equal ggml's dequantize_row_* (ggml-quants.c) bit for bit: llama.cpp runs get_rows of these
// tables on the CPU, and its MSVC build does not contract d1 * q - m1 into an FMA, so neither does this.

// kvalues_iq4nl[i] (ggml-common.h).
__device__ __forceinline__ int iq4nl_value(int i) {
    constexpr int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return kv[i];
}

// Value i of a row of K values (code kQtQ5_K, kQtIQ4_XS, kQtIQ4_NL, kQtBF16 or kQtF16).
template <int code>
__device__ __forceinline__ float dequant_at(const uint8_t* row, int i) {
    if constexpr (code == kQtQ5_K) {
        // {d, dmin, scales[12], qh[32], qs[128]}; 64-value group j: 32 low nibbles, then 32 high nibbles of qs[32j..],
        // fifth bits 2j and 2j + 1 of qh[l].
        const uint8_t* blk = row + (i >> 8) * 176;
        const int r = i & 255;
        const int j = r >> 6;
        const int hi = (r >> 5) & 1;
        const int l = r & 31;
        const int is = 2 * j + hi;
        const uint8_t* s = blk + 4;
        int sc, m;
        if (is < 4) {
            sc = s[is] & 63;
            m = s[is + 4] & 63;
        } else {
            sc = (s[is + 4] & 0xF) | ((s[is - 4] >> 6) << 4);
            m = (s[is + 4] >> 4) | ((s[is] >> 6) << 4);
        }
        const uint8_t ql = blk[48 + 32 * j + l];
        const int q = (hi ? ql >> 4 : ql & 0xF) + ((blk[16 + l] >> is) & 1) * 16;
        const float d1 = __fmul_rn(qg_half(blk), static_cast<float>(sc));
        const float m1 = __fmul_rn(qg_half(blk + 2), static_cast<float>(m));
        return __fsub_rn(__fmul_rn(d1, static_cast<float>(q)), m1);
    } else if constexpr (code == kQtIQ4_XS) {
        // {d, scales_h, scales_l[4], qs[128]}; sub-block ib: 16 low nibbles, then 16 high nibbles of qs[16 ib..].
        const uint8_t* blk = row + (i >> 8) * 136;
        const int r = i & 255;
        const int ib = r >> 5;
        const int jj = r & 31;
        const int scales_h = blk[2] | (blk[3] << 8);
        const int ls = ((blk[4 + ib / 2] >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = __fmul_rn(qg_half(blk), static_cast<float>(ls - 32));
        const uint8_t q = blk[8 + 16 * ib + (jj & 15)];
        return __fmul_rn(dl, static_cast<float>(iq4nl_value(jj < 16 ? q & 0xf : q >> 4)));
    } else if constexpr (code == kQtIQ4_NL) {
        // {d, qs[16]}: 16 low nibbles, then 16 high nibbles.
        const uint8_t* blk = row + (i >> 5) * 18;
        const int jj = i & 31;
        const uint8_t q = blk[2 + (jj & 15)];
        return __fmul_rn(qg_half(blk), static_cast<float>(iq4nl_value(jj < 16 ? q & 0xf : q >> 4)));
    } else if constexpr (code == kQtBF16) {
        return __uint_as_float(static_cast<uint32_t>(row[2 * i] | (row[2 * i + 1] << 8)) << 16);
    } else {
        static_assert(code == kQtF16, "dequant_at: Q5_K, IQ4_XS, IQ4_NL, BF16 or F16");
        return qg_half(row + 2 * i);
    }
}

// Block-wide: out[0..K) = row dequantized.
template <int code>
__device__ __forceinline__ void dequant_row(const uint8_t* row, float* out, int K) {
    for (int i = threadIdx.x; i < K; i += blockDim.x) out[i] = dequant_at<code>(row, i);
}

// One block per row: dst + r * dst_stride = row r of src (rows src_stride bytes apart).
template <int code>
__global__ void k_dequant_rows(const uint8_t* src, size_t src_stride, float* dst, size_t dst_stride, int K) {
    dequant_row<code>(src + blockIdx.x * src_stride, dst + blockIdx.x * dst_stride, K);
}

}  // namespace akd
