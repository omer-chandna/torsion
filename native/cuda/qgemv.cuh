#pragma once

// Bandwidth-oriented quantized GEMV for batch-1 decode.
//
// The activation vector is quantized once to Q8_1-style blocks (32 int8 values plus one float scale).
// Weight blocks are then dotted with __dp4a, four int8 products per instruction, instead of decoding every
// weight to float. Each warp owns one output row, and its lanes split a row's super-blocks so that one warp
// load covers contiguous weight bytes.
//
// Layout of x after quantization:  xq[K] int8, xd[K / 32] float, x[i] ~= xd[i / 32] * xq[i].
// xq must be 16-byte aligned. Q4_K rows must start 16-byte aligned (GGUF tensors are 32-aligned and 144 is a
// multiple of 16). Q6_K and Q8_0 blocks are only 2-byte aligned and use 16-bit loads.

#include <cuda_fp16.h>
#include <cstdint>

#include "qtypes.h"

namespace akd {

__device__ __forceinline__ float qg_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float qg_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

__device__ __forceinline__ float qg_half(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

// Little-endian 32-bit word from a 2-byte-aligned address.
__device__ __forceinline__ int qg_ld_b2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<int>(static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16));
}

// Block-wide: quantize x[0..K) into xq / xd. K must be a multiple of 32.
__device__ __forceinline__ void quantize_q8_1_n(const float* x, int8_t* xq, float* xd, int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int base = warp * 32; base < K; base += nwarps * 32) {
        const float v = x[base + lane];
        const float amax = qg_warp_max(fabsf(v));
        const float d = amax / 127.f;
        const int q = amax > 0.f ? __float2int_rn(v / d) : 0;
        xq[base + lane] = static_cast<int8_t>(q);
        if (lane == 0) xd[base >> 5] = d;
    }
    __syncthreads();
}

// Grid-wide quantize: one warp per 32-value block. Launch with ceil(K / 32 / warps_per_block) blocks.
static __global__ void quantize_q8_1_grid(const float* x, int8_t* xq, float* xd, int K) {
    const int lane = threadIdx.x & 31;
    const int base = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32;
    if (base >= K) return;
    const float v = x[base + lane];
    const float amax = qg_warp_max(fabsf(v));
    const float d = amax / 127.f;
    const int q = amax > 0.f ? __float2int_rn(v / d) : 0;
    xq[base + lane] = static_cast<int8_t>(q);
    if (lane == 0) xd[base >> 5] = d;
}

// ---- Q4_K: 144-byte super-block, 256 weights. 8 lanes per super-block, 16 weight bytes per lane. ----
// q4k_lane decodes what a lane needs from the weights once; q4k_col dots it with one activation column.
struct Q4kLane {
    int4 w;
    int sc0, m0, sc1, m1;
    float2 dm;
    int xoff;  // byte offset of this lane's activations inside the super-block
    int is;    // first of the two 32-value sub-blocks this lane covers
};

__device__ __forceinline__ Q4kLane q4k_lane(const uint8_t* blk, int t) {
    Q4kLane L;
    const int j = t >> 1;           // 64-weight group
    const int off = (t & 1) << 4;   // first or second 16 bytes of the group's 32 bytes
    L.w = *reinterpret_cast<const int4*>(blk + 16 + (t << 4));
    L.xoff = j * 64 + off;
    // 6-bit scales and mins for sub-blocks 2j and 2j+1 (same packing as get_scale_min_k4).
    const uint8_t* s = blk + 4;
    const int is = 2 * j;
    L.is = is;
    if (is < 4) {
        L.sc0 = s[is] & 63;
        L.m0 = s[is + 4] & 63;
        L.sc1 = s[is + 1] & 63;
        L.m1 = s[is + 5] & 63;
    } else {
        L.sc0 = (s[is + 4] & 0xF) | ((s[is - 4] >> 6) << 4);
        L.m0 = (s[is + 4] >> 4) | ((s[is] >> 6) << 4);
        L.sc1 = (s[is + 5] & 0xF) | ((s[is - 3] >> 6) << 4);
        L.m1 = (s[is + 5] >> 4) | ((s[is + 1] >> 6) << 4);
    }
    L.dm = __half22float2(*reinterpret_cast<const __half2*>(blk));
    return L;
}

// What a lane reads from one activation column for one super-block: its 2 x 16 int8 values, their sums (for the
// min term) and the two sub-block scales. It depends only on the lane's position, not on the weight row, so a lane
// that computes several rows loads it once (qgemv_dp4a_rows_mc2).
struct Q4kX {
    int4 xa, xb;
    int sl, sh;
    float x0, x1;
};

// xq, xd point at this super-block's activations (256 int8, 8 scales).
__device__ __forceinline__ Q4kX q4k_x(const Q4kLane& L, const int8_t* xq, const float* xd) {
    Q4kX X;
    X.xa = *reinterpret_cast<const int4*>(xq + L.xoff);
    X.xb = *reinterpret_cast<const int4*>(xq + L.xoff + 32);
    const int ones = 0x01010101;
    int sl = 0, sh = 0;
    sl = __dp4a(ones, X.xa.x, sl);
    sl = __dp4a(ones, X.xa.y, sl);
    sl = __dp4a(ones, X.xa.z, sl);
    sl = __dp4a(ones, X.xa.w, sl);
    sh = __dp4a(ones, X.xb.x, sh);
    sh = __dp4a(ones, X.xb.y, sh);
    sh = __dp4a(ones, X.xb.z, sh);
    sh = __dp4a(ones, X.xb.w, sh);
    X.sl = sl;
    X.sh = sh;
    X.x0 = xd[L.is];
    X.x1 = xd[L.is + 1];
    return X;
}

__device__ __forceinline__ float q4k_dot(const Q4kLane& L, const Q4kX& X) {
    int dl = 0, dh = 0;
    dl = __dp4a(L.w.x & 0x0F0F0F0F, X.xa.x, dl);
    dl = __dp4a(L.w.y & 0x0F0F0F0F, X.xa.y, dl);
    dl = __dp4a(L.w.z & 0x0F0F0F0F, X.xa.z, dl);
    dl = __dp4a(L.w.w & 0x0F0F0F0F, X.xa.w, dl);
    dh = __dp4a((L.w.x >> 4) & 0x0F0F0F0F, X.xb.x, dh);
    dh = __dp4a((L.w.y >> 4) & 0x0F0F0F0F, X.xb.y, dh);
    dh = __dp4a((L.w.z >> 4) & 0x0F0F0F0F, X.xb.z, dh);
    dh = __dp4a((L.w.w >> 4) & 0x0F0F0F0F, X.xb.w, dh);
    return L.dm.x * (X.x0 * static_cast<float>(L.sc0 * dl) + X.x1 * static_cast<float>(L.sc1 * dh)) -
           L.dm.y * (X.x0 * static_cast<float>(L.m0 * X.sl) + X.x1 * static_cast<float>(L.m1 * X.sh));
}

__device__ __forceinline__ float q4k_col(const Q4kLane& L, const int8_t* xq, const float* xd) {
    return q4k_dot(L, q4k_x(L, xq, xd));
}

__device__ __forceinline__ float q4k_dp4a_sb(const uint8_t* blk, const int8_t* xq, const float* xd, int t) {
    const Q4kLane L = q4k_lane(blk, t);
    return q4k_col(L, xq, xd);
}

// K-quant rows use 16 lanes (two super-blocks per pass), two rows per warp. With 32 lanes per row a row of
// 10 super-blocks (Qwen3-4B, K = 2560) left a sixth of the lanes idle on its last pass; 2 divides every
// Qwen3 K (2560, 4096, 9728, 12288). Returns this lane's partial sum; the caller reduces over 16 lanes.
template <int LPR>
__device__ __forceinline__ float q4k_dp4a_part(const uint8_t* rowp, const int8_t* xq, const float* xd, int nb, int sub) {
    const int t = sub & 7;
    float acc = 0.f;
#pragma unroll 4
    for (int b = sub >> 3; b < nb; b += LPR / 8) {
        acc += q4k_dp4a_sb(rowp + b * 144, xq + b * 256, xd + b * 8, t);
    }
    return acc;
}

// ---- Q6_K: 210-byte super-block (ql[128], qh[64], scales[16], d). 8 lanes per super-block. ----
struct Q6kLane {
    int q[2][4];  // 6-bit values (0..63) packed four per int, for the two 4-byte words this lane covers
    float sc[4];
    float d;
    int xoff;     // activation byte offset inside the super-block
    int doff;     // activation scale index inside the super-block
};

__device__ __forceinline__ Q6kLane q6k_lane(const uint8_t* blk, int t) {
    Q6kLane L;
    const int h = t >> 2;            // 128-weight half
    const int l0 = (t & 3) << 3;     // 8 consecutive l values
    const uint8_t* ql = blk + h * 64 + l0;
    const uint8_t* qh = blk + 128 + h * 32 + l0;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + h * 8 + (l0 >> 4);
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const int a = qg_ld_b2(ql + 4 * w);
        const int b = qg_ld_b2(ql + 32 + 4 * w);
        const int c = qg_ld_b2(qh + 4 * w);
        L.q[w][0] = (a & 0x0F0F0F0F) | ((c << 4) & 0x30303030);
        L.q[w][1] = (b & 0x0F0F0F0F) | ((c << 2) & 0x30303030);
        L.q[w][2] = ((a >> 4) & 0x0F0F0F0F) | (c & 0x30303030);
        L.q[w][3] = ((b >> 4) & 0x0F0F0F0F) | ((c >> 2) & 0x30303030);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) L.sc[k] = static_cast<float>(sc[2 * k]);
    L.d = qg_half(blk + 208);
    L.xoff = h * 128 + l0;
    L.doff = h * 4;
    return L;
}

// As Q4kX: one lane's activations of one column for one super-block, row-independent.
struct Q6kX {
    int xv[2][4];
    int sum[4];
    float xd[4];
};

__device__ __forceinline__ Q6kX q6k_x(const Q6kLane& L, const int8_t* xq, const float* xd) {
    Q6kX X;
    const int8_t* xb = xq + L.xoff;
    const int ones = 0x01010101;
#pragma unroll
    for (int k = 0; k < 4; ++k) X.sum[k] = 0;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            X.xv[w][k] = *reinterpret_cast<const int*>(xb + k * 32 + 4 * w);
            X.sum[k] = __dp4a(ones, X.xv[w][k], X.sum[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) X.xd[k] = xd[L.doff + k];
    return X;
}

__device__ __forceinline__ float q6k_dot(const Q6kLane& L, const Q6kX& X) {
    int dot[4] = {0, 0, 0, 0};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
        for (int k = 0; k < 4; ++k) dot[k] = __dp4a(L.q[w][k], X.xv[w][k], dot[k]);
    }
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        acc += X.xd[k] * L.sc[k] * static_cast<float>(dot[k] - 32 * X.sum[k]);
    }
    return L.d * acc;
}

__device__ __forceinline__ float q6k_col(const Q6kLane& L, const int8_t* xq, const float* xd) {
    return q6k_dot(L, q6k_x(L, xq, xd));
}

__device__ __forceinline__ float q6k_dp4a_sb(const uint8_t* blk, const int8_t* xq, const float* xd, int t) {
    const Q6kLane L = q6k_lane(blk, t);
    return q6k_col(L, xq, xd);
}

template <int LPR>
__device__ __forceinline__ float q6k_dp4a_part(const uint8_t* rowp, const int8_t* xq, const float* xd, int nb, int sub) {
    const int t = sub & 7;
    float acc = 0.f;
#pragma unroll 4
    for (int b = sub >> 3; b < nb; b += LPR / 8) {
        acc += q6k_dp4a_sb(rowp + b * 210, xq + b * 256, xd + b * 8, t);
    }
    return acc;
}

// ---- Q8_0: 34-byte block (d, 32 x int8). 4 lanes per block, 8 weights per lane. ----
__device__ __forceinline__ float q8_col(int w0, int w1, float d, const int8_t* xb, float xd) {
    int dot = __dp4a(w0, *reinterpret_cast<const int*>(xb), 0);
    dot = __dp4a(w1, *reinterpret_cast<const int*>(xb + 4), dot);
    return d * xd * static_cast<float>(dot);
}

__device__ __forceinline__ float q8_dp4a_row(const uint8_t* rowp, const int8_t* xq, const float* xd, int nb, int lane) {
    const int t = lane & 3;
    float acc = 0.f;
#pragma unroll 4
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint8_t* blk = rowp + b * 34;
        acc += q8_col(qg_ld_b2(blk + 2 + t * 8), qg_ld_b2(blk + 6 + t * 8), qg_half(blk), xq + b * 32 + t * 8, xd[b]);
    }
    return qg_warp_sum(acc);
}

// Rows one warp produces per pass: Q8_0 uses the whole warp per row, the K-quants a half warp.
// lpr: lanes per row for the K-quants, 32 or 16.
__host__ __device__ constexpr int qgemv_rows_per_warp(int type, int lpr = 16) { return type == 0 ? 1 : 32 / lpr; }

// Block-wide row loop. Usable both as a persistent-scheduler task and inside a grid kernel.
// type: 0 = Q8_0, 1 = Q4_K, 2 = Q6_K.
template <int type, int LPR = 16>
__device__ __forceinline__ void qgemv_dp4a_rows(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int rows,
                                                int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int nb = type == 0 ? (K >> 5) : (K >> 8);
    const int bb = type == 0 ? 34 : (type == 1 ? 144 : 210);
    const size_t row_bytes = static_cast<size_t>(nb) * bb;
    if (type == 0) {
        for (int row = warp; row < rows; row += nwarps) {
            const float v = q8_dp4a_row(W + static_cast<size_t>(row) * row_bytes, xq, xd, nb, lane);
            if (lane == 0) y[row] = v;
        }
    } else {
        constexpr int RPW = 32 / LPR;
        const int half = lane / LPR;
        const int sub = lane % LPR;
        // Every lane runs the same number of passes so the shuffles below see a full warp.
        for (int base = warp * RPW; base < rows; base += nwarps * RPW) {
            const int row = base + half;
            const bool valid = row < rows;
            const uint8_t* rowp = W + static_cast<size_t>(valid ? row : base) * row_bytes;
            float v = 0.f;
            if (valid) {
                v = type == 1 ? q4k_dp4a_part<LPR>(rowp, xq, xd, nb, sub) : q6k_dp4a_part<LPR>(rowp, xq, xd, nb, sub);
            }
#pragma unroll
            for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (valid && sub == 0) y[row] = v;
        }
    }
    __syncthreads();
}

// NC activation columns against the same rows: the weights are read once. Column c reads xq + c * K,
// xd + c * (K / 32) and writes y[c * ystride + row]. Per column the arithmetic and summation order are the
// single-column path's, so a column's result is bit-identical to qgemv_dp4a_rows on that column alone.
template <int type, int NC>
__device__ __forceinline__ void qgemv_dp4a_rows_mc(const uint8_t* W, const int8_t* xq, const float* xd, float* y,
                                                   int ystride, int rows, int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int nb = type == 0 ? (K >> 5) : (K >> 8);
    const int bb = type == 0 ? 34 : (type == 1 ? 144 : 210);
    const size_t row_bytes = static_cast<size_t>(nb) * bb;
    const int kd = K >> 5;
    if (type == 0) {
        const int t = lane & 3;
        for (int row = warp; row < rows; row += nwarps) {
            const uint8_t* rowp = W + static_cast<size_t>(row) * row_bytes;
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.f;
#pragma unroll 4
            for (int b = lane >> 2; b < nb; b += 8) {
                const uint8_t* blk = rowp + b * 34;
                const int w0 = qg_ld_b2(blk + 2 + t * 8);
                const int w1 = qg_ld_b2(blk + 6 + t * 8);
                const float d = qg_half(blk);
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[c] += q8_col(w0, w1, d, xq + c * K + b * 32 + t * 8, xd[c * kd + b]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = qg_warp_sum(acc[c]);
                if (lane == 0) y[c * ystride + row] = v;
            }
        }
    } else {
        constexpr int LPR = 16;
        const int half = lane / LPR;
        const int sub = lane % LPR;
        const int t = sub & 7;
        for (int base = warp * 2; base < rows; base += nwarps * 2) {
            const int row = base + half;
            const bool valid = row < rows;
            const uint8_t* rowp = W + static_cast<size_t>(valid ? row : base) * row_bytes;
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.f;
            if (valid) {
                // One super-block in flight, except 5-7 columns: unrolling there helps now that wide variants get
                // 128 registers (k_gemv_mc launch bounds), but it spills at 8-12 columns. At 64 registers unrolling
                // had pushed Q4_K past 180 registers and cut occupancy (verify time jumped ~60% from T = 5 to 6).
#pragma unroll (NC > 4 && NC < 8 ? 2 : 1)
                for (int b = sub >> 3; b < nb; b += LPR / 8) {
                    if (type == 1) {
                        const Q4kLane L = q4k_lane(rowp + b * 144, t);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[c] += q4k_col(L, xq + c * K + b * 256, xd + c * kd + b * 8);
                    } else {
                        const Q6kLane L = q6k_lane(rowp + b * 210, t);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[c] += q6k_col(L, xq + c * K + b * 256, xd + c * kd + b * 8);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = acc[c];
#pragma unroll
                for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (valid && sub == 0) y[c * ystride + row] = v;
            }
        }
    }
    __syncthreads();
}

// Multi-column passes: as qgemv_dp4a_rows_mc for the K-quants, but each half-warp computes R rows (base + 2 i + half)
// at the same K positions. Activations (and their sums) are loaded once per column
// for both rows, which halves activation traffic per weight; a no-activation-loads experiment had shown loads were
// the largest per-column cost. Each row's arithmetic, accumulation order and 16-lane reduction are those of
// qgemv_dp4a_rows_mc, so results are bit-identical. Rows per warp: 2 R.
// Rows [row0, row_end) of [W; W2] (rows >= rows1 come from W2, chosen per row, so a block may straddle the two).
template <int type, int NC, int R>
__device__ __forceinline__ void qgemv_dp4a_rows_mc2(const uint8_t* W, const uint8_t* W2, int rows1, const int8_t* xq,
                                                    const float* xd, float* y, int ystride, int row0, int row_end,
                                                    int K) {
    static_assert(type == 1 || type == 2, "K-quants only");
    constexpr int LPR = 16;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int nb = K >> 8;
    const int bb = type == 1 ? 144 : 210;
    const size_t row_bytes = static_cast<size_t>(nb) * bb;
    const int kd = K >> 5;
    const int half = lane / LPR;
    const int sub = lane % LPR;
    const int t = sub & 7;
    auto row_ptr = [&](int r) {
        return W2 && r >= rows1 ? W2 + static_cast<size_t>(r - rows1) * row_bytes : W + static_cast<size_t>(r) * row_bytes;
    };
    for (int base = row0 + warp * 2 * R; base < row_end; base += nwarps * 2 * R) {
        int rr[R];
        bool vv[R];
        const uint8_t* pr[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            rr[i] = base + 2 * i + half;
            vv[i] = rr[i] < row_end;
            pr[i] = row_ptr(vv[i] ? rr[i] : base);
        }
        float acc[R][NC];
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[i][c] = 0.f;
        if (vv[0]) {
#pragma unroll 1
            for (int b = sub >> 3; b < nb; b += LPR / 8) {
                if (type == 1) {
                    Q4kLane L[R];
#pragma unroll
                    for (int i = 0; i < R; ++i) L[i] = q4k_lane(pr[i] + b * 144, t);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const Q4kX X = q4k_x(L[0], xq + c * K + b * 256, xd + c * kd + b * 8);
#pragma unroll
                        for (int i = 0; i < R; ++i) acc[i][c] += q4k_dot(L[i], X);
                    }
                } else {
                    Q6kLane L[R];
#pragma unroll
                    for (int i = 0; i < R; ++i) L[i] = q6k_lane(pr[i] + b * 210, t);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const Q6kX X = q6k_x(L[0], xq + c * K + b * 256, xd + c * kd + b * 8);
#pragma unroll
                        for (int i = 0; i < R; ++i) acc[i][c] += q6k_dot(L[i], X);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int i = 0; i < R; ++i) {
                float a = acc[i][c];
#pragma unroll
                for (int o = LPR / 2; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
                if (sub == 0 && vv[i]) y[c * ystride + rr[i]] = a;
            }
        }
    }
    __syncthreads();
}

// ======================================================================================================
// qwen4exp: llama.cpp-exact q8_1 activations and block dots (the *_ll family), and f32-activation GEMVs.
//
// The qwen4exp gate compares greedy tokens with llama.cpp b13259 computing on the GPU (MMVQ, q8_1 activations), so
// these kernels reproduce its arithmetic as far as one call of vecdotq.cuh's vec_dot_*_q8_1 reaches: the q8_1
// quantization of ggml-cuda/quantize.cu, and per call the integer dp4a sums and how the block scales, mins and d8
// combine in float, with the FMAs llama.cpp's -use_fast_math build emits (read from its PTX and SASS) and the way a
// call's result enters the thread's accumulator in mmvq.cu (`tmp += vec_dot(...)`). Explicit __fmaf_rn / __fmul_rn
// keep the compiler from contracting differently per instantiation. Which calls a lane makes, their order and the
// cross-lane reduction are Torsion's (qgemv_dp4a_rows_mc's layout, independent of the column count), so a column's
// result is bit-identical at every batch width. The qwen35 functions above are unchanged.
// Not mirrored: the fast-math build also flushes subnormals in the dot arithmetic, which real scales never reach.
// CPU reference: native/core/ref/quant_ref.cpp.

// `a / b` as -use_fast_math compiles it (div.approx.ftz.f32: a times the hardware's approximate reciprocal of b).
__device__ __forceinline__ float qg_div_approx(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// quantize.cu:128-156 for one 32-value block, value v in this lane: d = amax / 127, q = roundf(v / d). The dots use d
// rounded to fp16 (ds = make_half2(d, d * sum)), which the lane-0 store keeps as a float. ds.y is not kept: no MMVQ
// dot of Q8_0, Q4_K, Q5_K, Q6_K or IQ4_XS reads it (they sum the int8 values with dp4a instead).
__device__ __forceinline__ void q8_1_ll_lane(float v, int8_t* xq, float* xd, int lane) {
    float amax = qg_warp_max(fabsf(v));
    if (amax < 1.17549435e-38f) amax = 0.f;  // the fast-math fabsf / fmaxf flush subnormals
    const float d = qg_div_approx(amax, 127.f);
    const int q = amax == 0.f ? 0 : static_cast<int>(roundf(qg_div_approx(v, d)));
    xq[lane] = static_cast<int8_t>(q);
    if (lane == 0) *xd = __half2float(__float2half_rn(d));
}

// Block-wide: quantize x[0..K) into xq / xd (K a multiple of 32), as quantize_q8_1_n but llama.cpp-exact. Columns of
// a batch are contiguous, so a batch quantizes as one vector of ncols * K values.
__device__ __forceinline__ void quantize_q8_1_ll_n(const float* x, int8_t* xq, float* xd, int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int base = warp * 32; base < K; base += nwarps * 32) {
        q8_1_ll_lane(x[base + lane], xq + base, xd + (base >> 5), lane);
    }
    __syncthreads();
}

// Grid-wide: one warp per 32-value block. Launch with ceil(K / 32 / warps_per_block) blocks.
static __global__ void quantize_q8_1_ll_grid(const float* x, int8_t* xq, float* xd, int K) {
    const int lane = threadIdx.x & 31;
    const int base = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32;
    if (base >= K) return;
    q8_1_ll_lane(x[base + lane], xq + base, xd + (base >> 5), lane);
}

// ---- Q8_0: vec_dot_q8_0_q8_1, VDR 2: 4 calls per 32-value block, call iqs = 2t reads weight ints 2t, 2t + 1. Each of
// a block's 4 lanes (t = lane & 3) makes one. The product folds into the accumulator: fma(d * d8, sumi, acc).
__device__ __forceinline__ float q8_ll_col(float acc, int w0, int w1, float d, const int8_t* xb, float d8) {
    int s = __dp4a(w0, *reinterpret_cast<const int*>(xb), 0);
    s = __dp4a(w1, *reinterpret_cast<const int*>(xb + 4), s);
    return __fmaf_rn(__fmul_rn(d, d8), static_cast<float>(s), acc);
}

// ---- Q4_K / Q5_K: vec_dot_q{4,5}_K_q8_1 (impl_vmmq), VDR 2: 16 calls per super-block. Lane t (8 per super-block)
// makes calls 2t and 2t + 1 (iqs 4t and 4t + 2). Both read sub-blocks 2j and 2j + 1 (j = t / 2, bq8_offset = 2j);
// call c reads int k = 2 (t & 1) + c and k + 4 of the weights' 32-byte group j and of each q8_1 block.
struct Q45kLl {
    int vl[2][2];  // [call][qs int at 32j + 4k, at + 16]
    int vh[2][2];  // [call][qh int at 4k, at + 16], shifted right by 2j; 0 for Q4_K
    int sc[2], m[2];
    float2 dm;
    int xoff;      // activation byte offset inside the super-block: block 2j, int 2 (t & 1)
    int doff;      // 2j
};

template <bool Q5>
__device__ __forceinline__ Q45kLl q45k_ll_lane(const uint8_t* blk, int t) {
    Q45kLl L;
    const int j = t >> 1;
    const int h = t & 1;
    const uint8_t* qs = blk + (Q5 ? 48 : 16) + 32 * j + 8 * h;
    const int2 a = *reinterpret_cast<const int2*>(qs);
    const int2 b = *reinterpret_cast<const int2*>(qs + 16);
    L.vl[0][0] = a.x;
    L.vl[0][1] = b.x;
    L.vl[1][0] = a.y;
    L.vl[1][1] = b.y;
    if (Q5) {
        const int2 c = *reinterpret_cast<const int2*>(blk + 16 + 8 * h);
        const int2 e = *reinterpret_cast<const int2*>(blk + 32 + 8 * h);
        L.vh[0][0] = c.x >> (2 * j);
        L.vh[0][1] = e.x >> (2 * j);
        L.vh[1][0] = c.y >> (2 * j);
        L.vh[1][1] = e.y >> (2 * j);
    } else {
        L.vh[0][0] = L.vh[0][1] = L.vh[1][0] = L.vh[1][1] = 0;
    }
    // 6-bit scales and mins of sub-blocks 2j and 2j + 1 (get_scale_min_k4; vec_dot_q4_K_q8_1's aux words are the same).
    const uint8_t* s = blk + 4;
    const int is = 2 * j;
    if (is < 4) {
        L.sc[0] = s[is] & 63;
        L.m[0] = s[is + 4] & 63;
        L.sc[1] = s[is + 1] & 63;
        L.m[1] = s[is + 5] & 63;
    } else {
        L.sc[0] = (s[is + 4] & 0xF) | ((s[is - 4] >> 6) << 4);
        L.m[0] = (s[is + 4] >> 4) | ((s[is] >> 6) << 4);
        L.sc[1] = (s[is + 5] & 0xF) | ((s[is - 3] >> 6) << 4);
        L.m[1] = (s[is + 5] >> 4) | ((s[is + 1] >> 6) << 4);
    }
    L.dm = __half22float2(*reinterpret_cast<const __half2*>(blk));
    L.xoff = 64 * j + 8 * h;
    L.doff = 2 * j;
    return L;
}

// One call: u = {block 2j int k, int k + 4, block 2j + 1 int k, int k + 4}. Returns the call's value; mmvq.cu adds it
// to the accumulator with a separate add.
__device__ __forceinline__ float q45k_ll_call(const int* vl, const int* vh, const int* u, const int* sc, const int* m,
                                              float2 dm, float d80, float d81) {
    float sumf_d = 0.f, sumf_m = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0 = static_cast<int>(((static_cast<uint32_t>(vl[0]) >> (4 * i)) & 0x0F0F0F0Fu) |
                                        ((static_cast<uint32_t>(vh[0] >> i) << 4) & 0x10101010u));
        const int v1 = static_cast<int>(((static_cast<uint32_t>(vl[1]) >> (4 * i)) & 0x0F0F0F0Fu) |
                                        ((static_cast<uint32_t>(vh[1] >> i) << 4) & 0x10101010u));
        const int dot1 = __dp4a(v1, u[2 * i + 1], __dp4a(v0, u[2 * i], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i + 1], __dp4a(0x01010101, u[2 * i], 0));
        const float d8 = i ? d81 : d80;
        sumf_d = __fmaf_rn(d8, static_cast<float>(dot1 * sc[i]), sumf_d);
        sumf_m = __fmaf_rn(d8, static_cast<float>(dot2 * m[i]), sumf_m);
    }
    return __fmaf_rn(sumf_d, dm.x, -__fmul_rn(sumf_m, dm.y));
}

// xq, xd: this super-block's activations (256 int8, 8 scales). Adds the lane's two calls to acc in call order.
__device__ __forceinline__ float q45k_ll_col(float acc, const Q45kLl& L, const int8_t* xq, const float* xd) {
    const int2 a0 = *reinterpret_cast<const int2*>(xq + L.xoff);
    const int2 a4 = *reinterpret_cast<const int2*>(xq + L.xoff + 16);
    const int2 b0 = *reinterpret_cast<const int2*>(xq + L.xoff + 32);
    const int2 b4 = *reinterpret_cast<const int2*>(xq + L.xoff + 48);
    const float d80 = xd[L.doff], d81 = xd[L.doff + 1];
    const int u0[4] = {a0.x, a4.x, b0.x, b4.x};
    const int u1[4] = {a0.y, a4.y, b0.y, b4.y};
    acc = __fadd_rn(acc, q45k_ll_call(L.vl[0], L.vh[0], u0, L.sc, L.m, L.dm, d80, d81));
    return __fadd_rn(acc, q45k_ll_call(L.vl[1], L.vh[1], u1, L.sc, L.m, L.dm, d80, d81));
}

// ---- Q6_K: vec_dot_q6_K_q8_1 (impl_mmvq), VDR 2: 16 calls per super-block. Lane t makes calls 2t and 2t + 1 (iqs
// 4t and 4t + 2). Both use q8_1 blocks bq8_offset = 4 (t / 4) + g and bq8_offset + 2 (g = (t / 2) & 1), scales
// 8 (t / 4) + (t & 3) and that + 4, and the qh shift 2g; call c reads ql ints 4t + 2c, + 1, qh ints
// 8 (t / 4) + 4 (t & 1) + 2c, + 1, and q8 ints 4 (t & 1) + 2c, + 1 of each block. Blocks are 2-byte aligned.
struct Q6kLl {
    int vl[2][2];  // [call][int]
    int vh[2][2];  // [call][int], shifted right by 2g
    int sc[2];
    float d;
    int xoff;      // activation byte offset of block bq8_offset, int 4 (t & 1)
    int doff;      // bq8_offset
};

__device__ __forceinline__ Q6kLl q6k_ll_lane(const uint8_t* blk, int t) {
    Q6kLl L;
    const int h = t >> 2;
    const int g = (t >> 1) & 1;
    const uint8_t* ql = blk + 16 * t;
    const uint8_t* qh = blk + 128 + 4 * (8 * h + 4 * (t & 1));
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            L.vl[c][j] = qg_ld_b2(ql + 8 * c + 4 * j);
            L.vh[c][j] = qg_ld_b2(qh + 8 * c + 4 * j) >> (2 * g);
        }
    }
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + 8 * h + (t & 3);
    L.sc[0] = sc[0];
    L.sc[1] = sc[4];
    L.d = qg_half(blk + 208);
    L.xoff = 32 * (4 * h + g) + 16 * (t & 1);
    L.doff = 4 * h + g;
    return L;
}

// One call, folded into the accumulator: fma(d, sumf, acc). u = {block int, int + 1, block + 2 int, int + 1}.
__device__ __forceinline__ float q6k_ll_call(float acc, const int* vl, const int* vh, const int* u, const int* sc,
                                             float d, float d80, float d81) {
    float sumf = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int vil = static_cast<int>((static_cast<uint32_t>(vl[j]) >> (4 * i)) & 0x0F0F0F0Fu);
            const int vih = static_cast<int>((static_cast<uint32_t>(vh[j] >> (4 * i)) << 4) & 0x30303030u);
            sumi = __dp4a(vil | vih, u[2 * i + j], sumi);
            sumi = __dp4a(static_cast<int>(0xE0E0E0E0u), u[2 * i + j], sumi);  // - 32 per byte
        }
        sumf = __fmaf_rn(i ? d81 : d80, static_cast<float>(sumi * sc[i]), sumf);
    }
    return __fmaf_rn(d, sumf, acc);
}

__device__ __forceinline__ float q6k_ll_col(float acc, const Q6kLl& L, const int8_t* xq, const float* xd) {
    const int4 a = *reinterpret_cast<const int4*>(xq + L.xoff);
    const int4 b = *reinterpret_cast<const int4*>(xq + L.xoff + 64);
    const float d80 = xd[L.doff], d81 = xd[L.doff + 2];
    const int u0[4] = {a.x, a.y, b.x, b.y};
    const int u1[4] = {a.z, a.w, b.z, b.w};
    acc = q6k_ll_call(acc, L.vl[0], L.vh[0], u0, L.sc, L.d, d80, d81);
    return q6k_ll_call(acc, L.vl[1], L.vh[1], u1, L.sc, L.d, d80, d81);
}

// ---- IQ4_XS: vec_dot_iq4_xs_q8_1, VDR 4: 8 calls per super-block, call iqs = 4t covers 32-value sub-block t. Lane t
// makes it. 4-bit indices look up kvalues_iq4nl {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89,
// 113} (ggml-common.h).

// get_int_from_table_16's CUDA path (vecdotq.cuh) on kvalues_iq4nl: x = the values at the low nibbles of q4's four
// bytes, y = at the high nibbles.
__device__ __forceinline__ int2 iq4nl_lookup(int q4) {
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t q = static_cast<uint32_t>(q4);
    const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(t0, t1, q >> shift);
        const uint32_t high = __byte_perm(t2, t3, q >> shift);
        tmp[i] = __byte_perm(low, high, sel >> shift);
    }
    return make_int2(static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x6420)),
                     static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x7531)));
}

struct Iq4xsLl {
    int2 v[4];  // looked-up int8 values of qs ints 4t .. 4t + 3
    int ls;     // 6-bit sub-block scale
    float d;
};

// Blocks (136 bytes) must be 8-byte aligned.
__device__ __forceinline__ Iq4xsLl iq4xs_ll_lane(const uint8_t* blk, int t) {
    Iq4xsLl L;
    const int2 a = *reinterpret_cast<const int2*>(blk + 8 + 16 * t);
    const int2 b = *reinterpret_cast<const int2*>(blk + 16 + 16 * t);
    L.v[0] = iq4nl_lookup(a.x);
    L.v[1] = iq4nl_lookup(a.y);
    L.v[2] = iq4nl_lookup(b.x);
    L.v[3] = iq4nl_lookup(b.y);
    const int scales_h = *reinterpret_cast<const uint16_t*>(blk + 2);
    L.ls = ((blk[4 + t / 2] >> (4 * (t & 1))) & 0x0F) | (((scales_h >> (2 * t)) & 0x03) << 4);
    L.d = qg_half(blk);
    return L;
}

// xq, xd: this sub-block's 32 activations and scale. The call folds into the accumulator: fma(d * d8, sumi, acc).
__device__ __forceinline__ float iq4xs_ll_col(float acc, const Iq4xsLl& L, const int8_t* xq, float d8) {
    const int4 u0 = *reinterpret_cast<const int4*>(xq);
    const int4 u1 = *reinterpret_cast<const int4*>(xq + 16);
    const int ua[4] = {u0.x, u0.y, u0.z, u0.w};
    const int ub[4] = {u1.x, u1.y, u1.z, u1.w};
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sumi = __dp4a(L.v[j].x, ua[j], sumi);
        sumi = __dp4a(L.v[j].y, ub[j], sumi);
    }
    sumi *= L.ls - 32;
    return __fmaf_rn(__fmul_rn(L.d, d8), static_cast<float>(sumi), acc);
}

// Rows one warp computes per pass: Q8_0 a whole warp per row, the 256-value formats a half warp.
__host__ __device__ constexpr int qgemv_ll_rows_per_warp(int code) { return code == kQtQ8_0 ? 1 : 2; }

// Block-wide row loop, columns [0, nc) of NC (nc <= NC): code kQtQ8_0, kQtQ4_K, kQtQ5_K, kQtQ6_K or kQtIQ4_XS, with
// llama.cpp-exact q8_1 activations (quantize_q8_1_ll_*). Column c reads xq + c * K, xd + c * (K / 32) and writes
// y[c * ystride + row]. Layout of qgemv_dp4a_rows_mc: Q8_0 32 lanes per row, a lane taking blocks lane / 4 + 8 i;
// the rest 16 lanes per row, 8 per super-block, a lane taking super-blocks sub / 8 + 2 i; each lane accumulates its
// calls in order, then an xor-shuffle sum over the row's lanes. Alignment the loads need: Q4_K and Q5_K rows 16 bytes
// (their row sizes are multiples of 16, so a 32-aligned GGUF tensor keeps every row aligned), IQ4_XS rows 8 bytes (a
// row of an odd number of 136-byte blocks is only 8-aligned), Q8_0 and Q6_K 2 bytes (16-bit loads).
template <int code, int NC>
__device__ __forceinline__ void qgemv_ll_rows_mc(const uint8_t* W, const int8_t* xq, const float* xd, float* y,
                                                 int ystride, int rows, int K, int nc) {
    static_assert(code == kQtQ8_0 || code == kQtQ4_K || code == kQtQ5_K || code == kQtQ6_K || code == kQtIQ4_XS,
                  "q8_1-activation formats only");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const size_t row_bytes = qt_bytes(code, static_cast<size_t>(K));
    const int kd = K >> 5;
    if constexpr (code == kQtQ8_0) {
        const int t = lane & 3;
        const int nb = K >> 5;
        for (int row = warp; row < rows; row += nwarps) {
            const uint8_t* rowp = W + static_cast<size_t>(row) * row_bytes;
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.f;
            for (int b = lane >> 2; b < nb; b += 8) {
                const uint8_t* blk = rowp + b * 34;
                const int w0 = qg_ld_b2(blk + 2 + t * 8);
                const int w1 = qg_ld_b2(blk + 6 + t * 8);
                const float d = qg_half(blk);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < nc) acc[c] = q8_ll_col(acc[c], w0, w1, d, xq + c * K + b * 32 + t * 8, xd[c * kd + b]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = qg_warp_sum(acc[c]);
                if (lane == 0 && c < nc) y[c * ystride + row] = v;
            }
        }
    } else {
        constexpr int bb = qt_block_bytes(code);
        const int half = lane >> 4;
        const int sub = lane & 15;
        const int t = sub & 7;
        const int nb = K >> 8;
        for (int base = warp * 2; base < rows; base += nwarps * 2) {
            const int row = base + half;
            const bool valid = row < rows;
            const uint8_t* rowp = W + static_cast<size_t>(valid ? row : base) * row_bytes;
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.f;
            if (valid) {
                for (int b = sub >> 3; b < nb; b += 2) {
                    const uint8_t* blk = rowp + static_cast<size_t>(b) * bb;
                    const int8_t* xb = xq + b * 256;
                    const float* db = xd + b * 8;
                    if constexpr (code == kQtQ4_K || code == kQtQ5_K) {
                        const Q45kLl L = q45k_ll_lane<code == kQtQ5_K>(blk, t);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            if (c < nc) acc[c] = q45k_ll_col(acc[c], L, xb + c * K, db + c * kd);
                        }
                    } else if constexpr (code == kQtQ6_K) {
                        const Q6kLl L = q6k_ll_lane(blk, t);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            if (c < nc) acc[c] = q6k_ll_col(acc[c], L, xb + c * K, db + c * kd);
                        }
                    } else {
                        const Iq4xsLl L = iq4xs_ll_lane(blk, t);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            if (c < nc) acc[c] = iq4xs_ll_col(acc[c], L, xb + c * K + 32 * t, db[c * kd + t]);
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = acc[c];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (valid && sub == 0 && c < nc) y[c * ystride + row] = v;
            }
        }
    }
    __syncthreads();
}

// Column-batched dp4a GEMV over ncols columns: grid (ceil(rows / (4 * qgemv_ll_rows_per_warp(code))),
// ceil(ncols / NC)), 128 threads. Column group blockIdx.y covers columns [NC * blockIdx.y, + NC). Activations from
// quantize_q8_1_ll_*, columns K apart; y[c * ystride + row].
template <int code, int NC>
__global__ void __launch_bounds__(128) k_qgemv_ll(const uint8_t* W, const int8_t* xq, const float* xd, float* y,
                                                  int ystride, int rows, int K, int ncols) {
    const int c0 = blockIdx.y * NC;
    const int per_block = (blockDim.x >> 5) * qgemv_ll_rows_per_warp(code);
    const int row0 = blockIdx.x * per_block;
    if (row0 >= rows || c0 >= ncols) return;
    qgemv_ll_rows_mc<code, NC>(W + static_cast<size_t>(row0) * qt_bytes(code, static_cast<size_t>(K)),
                               xq + static_cast<size_t>(c0) * K, xd + static_cast<size_t>(c0) * (K >> 5),
                               y + static_cast<size_t>(c0) * ystride + row0, ystride, min(per_block, rows - row0), K,
                               min(NC, ncols - c0));
}

// ---- BF16 / F32 weights with f32 activations (facts §6: llama.cpp's mul_mat_vec for float weights does not quantize
// the activations). One warp per row; lane l takes elements 4l .. 4l + 3, then + 128, ..., FMAs in element order,
// then qg_warp_sum. K a multiple of 4; rows 8-byte (BF16) or 16-byte (F32) aligned, activation columns 16-byte
// aligned.

template <int code>
__device__ __forceinline__ float4 fg_w4(const uint8_t* p) {
    if constexpr (code == kQtF32) {
        return *reinterpret_cast<const float4*>(p);
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                           __uint_as_float(u.y & 0xffff0000u));
    }
}

// Block-wide, columns [0, nc) of NC: column c reads x + c * K and writes y[c * ystride + row].
template <int code, int NC>
__device__ __forceinline__ void fgemv_rows_mc(const uint8_t* W, const float* x, float* y, int ystride, int rows, int K,
                                              int nc) {
    static_assert(code == kQtBF16 || code == kQtF32, "float formats only");
    constexpr int es = code == kQtF32 ? 4 : 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int row = warp; row < rows; row += nwarps) {
        const uint8_t* rowp = W + static_cast<size_t>(row) * K * es;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.f;
        for (int i = 4 * lane; i < K; i += 128) {
            const float4 w = fg_w4<code>(rowp + static_cast<size_t>(i) * es);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(c) * K + i);
                    float a = acc[c];
                    a = __fmaf_rn(w.x, v.x, a);
                    a = __fmaf_rn(w.y, v.y, a);
                    a = __fmaf_rn(w.z, v.z, a);
                    acc[c] = __fmaf_rn(w.w, v.w, a);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = qg_warp_sum(acc[c]);
            if (lane == 0 && c < nc) y[c * ystride + row] = v;
        }
    }
    __syncthreads();
}

// Column-batched float GEMV: grid (ceil(rows / 4), ceil(ncols / NC)), 128 threads; as k_qgemv_ll.
template <int code, int NC>
__global__ void __launch_bounds__(128) k_fgemv(const uint8_t* W, const float* x, float* y, int ystride, int rows, int K,
                                               int ncols) {
    const int c0 = blockIdx.y * NC;
    const int per_block = blockDim.x >> 5;
    const int row0 = blockIdx.x * per_block;
    if (row0 >= rows || c0 >= ncols) return;
    fgemv_rows_mc<code, NC>(W + static_cast<size_t>(row0) * qt_bytes(code, static_cast<size_t>(K)),
                            x + static_cast<size_t>(c0) * K, y + static_cast<size_t>(c0) * ystride + row0, ystride,
                            min(per_block, rows - row0), K, min(NC, ncols - c0));
}

}  // namespace akd
