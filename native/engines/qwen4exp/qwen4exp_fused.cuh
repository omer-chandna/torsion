#pragma once

// Kernels that do the work of several launches at once, for passes of one column (decode). Two more, k_router_post and
// k_hand_finish, are in qwen4exp_hybrid.cuh, because they also exchange data with the host. A launch costs the GPU 2 to
// 5 us beside its work and the host about 6 us, and a layer had more than 30 of them.
//
// Each computes what the kernels named at it compute, bit for bit (native/tools/qwen4exp_check compares them): the
// same device functions on the same values, with every sum in the same order.
//
// The trunk's matrices must be Q8_0 (kTrunkCode), as in the published files of the model. The engine launches the
// separate kernels for any other format.

#include <cstdint>

#include "qwen4exp_ops.cuh"

namespace q4x {

constexpr int kTrunkCode = akd::kQtQ8_0;
constexpr int kFusedThreads = 128;  // per block of the kernels made of matrix rows
constexpr int kTrunkRows = kFusedThreads / 32 * akd::qgemv_ll_rows_per_warp(kTrunkCode);  // of such a block
static_assert(kFf % kTrunkRows == 0 && kD % kTrunkRows == 0, "whole blocks make up the trunk's matrices");

// Blocks that compute `rows` rows of all kNUsed experts of a column, n_mats matrices each.
__host__ __device__ constexpr int routed_blocks(int code, int n_mats, int rows) {
    return kNUsed * n_mats * ((rows + expert_group_rows(code, n_mats) - 1) / expert_group_rows(code, n_mats));
}

namespace {

// One block's rows, from row0 on, of the trunk matrix W (rows of K values, their number a multiple of kTrunkRows) times
// the q8_1 column xq, xd: y[0..kTrunkRows).
__device__ __forceinline__ void trunk_rows(const uint8_t* W, int row0, int K, const int8_t* xq, const float* xd,
                                           float* y) {
    akd::qgemv_ll_rows_mc<kTrunkCode, 1>(
        W + static_cast<size_t>(row0) * akd::qt_bytes(kTrunkCode, static_cast<size_t>(K)), xq, xd, y, 0, kTrunkRows, K,
        1);
}

// ---- Hyper-connection mix, from the down_inject product on: k_hc_lo, k_gemv_ll of `up` and k_hc_pre<FUSED>. Every
// block computes lo again, then the 4 x 32 rows of `up` that one q8_1 block of cur needs. y: rows of the down product;
// inj may be null. The up product and the q8_1 form of lo are not written. grid kD / 32, kHcUpThreads threads (faster
// than 256 or 1024 on an RTX 4060).
constexpr int kHcUpThreads = 512;

template <bool FUSED>
__global__ void __launch_bounds__(kHcUpThreads) k_hc_up_pre(const float* y, const uint8_t* up, const float* xn,
                                                            float* cur, int8_t* cq, float* cd, float* inj) {
    __shared__ __align__(16) int8_t loq[kLow];
    __shared__ float lod[kLow / 32];
    __shared__ float g[kHc][32];
    if (threadIdx.x < kLow) hc_lo_block(y, loq, lod);
    if (inj && blockIdx.x == 0 && threadIdx.x < kHc) inj[threadIdx.x] = hc_inject(y, threadIdx.x);
    __syncthreads();
    const int i0 = blockIdx.x * 32;
#pragma unroll
    for (int s = 0; s < kHc; ++s) {
        const size_t row0 = s * kD + i0;
        akd::qgemv_ll_rows_mc<kTrunkCode, 1>(up + row0 * akd::qt_bytes(kTrunkCode, static_cast<size_t>(kLow)), loq,
                                             lod, g[s], 0, 32, kLow, 1);
    }
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x;
    float x[kHc], gate[kHc];
#pragma unroll
    for (int s = 0; s < kHc; ++s) {
        x[s] = xn[s * kD + i0 + lane];
        gate[s] = g[s][lane];
    }
    const float r = hc_mean<FUSED>(x, gate);
    cur[i0 + lane] = r;
    akd::q8_1_ll_lane(r, cq + i0, cd + i0 / 32, lane);
}

// ---- The shared expert together with the routed ones: the first blocks work on the shared expert, the others on the
// 8 pairs, as the grouped expert kernels do. The launches follow wait A, because the pairs need the pointer table.
constexpr int kSharedInBlocks = 1 + 2 * kFf / kTrunkRows;
constexpr int kSharedDownBlocks = kD / kTrunkRows;

// The shared expert's gate logit (k_fgemv, F32), gate and up (k_gemv_ll), and k_expert_gemv_group<code, 2> of the pairs'
// gate and up (off1: where up starts in an expert). grid kSharedInBlocks + routed_blocks(code, 2, kFf), kFusedThreads
// threads.
template <int code>
__global__ void __launch_bounds__(kFusedThreads)
    k_experts_in(const float* cur, const int8_t* xq, const float* xd, const uint8_t* sh_gate_inp,
                 const uint8_t* sh_gate, const uint8_t* sh_up, float* sg, float* gs, float* us,
                 const uint8_t* const* ptrs, size_t off1, float* eg, float* eu) {
    const int b = blockIdx.x;
    if (b == 0) {
        akd::fgemv_rows_mc<akd::kQtF32, 1>(sh_gate_inp, cur, sg, 0, 1, kD, 1);
    } else if (b < kSharedInBlocks) {
        const int row = (b - 1) * kTrunkRows;
        const bool up = row >= kFf;
        const int row0 = up ? row - kFf : row;
        trunk_rows(up ? sh_up : sh_gate, row0, kD, xq, xd, (up ? us : gs) + row0);
    } else {
        constexpr int blocks = routed_blocks(code, 2, kFf) / kNUsed;  // of a pair
        const int p = (b - kSharedInBlocks) / blocks;
        expert_group_block<code, 2>(ptrs[p], (b - kSharedInBlocks) % blocks, 0, off1, xq, xd, eg + p * kFf,
                                    eu + p * kFf, kFf, kD);
    }
}

// k_swiglu of the shared expert (blockIdx.y == kNUsed) and k_swiglu_expert_group of the pairs.
// grid (kFf / 256, kNUsed + 1), 256 threads.
__global__ void __launch_bounds__(256)
    k_experts_act(const float* gs, const float* us, int8_t* swq, float* swd, const uint8_t* const* ptrs,
                  const float* eg, const float* eu, int8_t* esq, float* esd) {
    const size_t b0 = blockIdx.x * 256;
    if (blockIdx.y == kNUsed) {
        swiglu_block(gs + b0, us + b0, swq + b0, swd + b0 / 32);
        return;
    }
    if (!ptrs[blockIdx.y]) return;
    const size_t at = static_cast<size_t>(blockIdx.y) * kFf + b0;
    swiglu_expert_block(eg + at, eu + at, esq + at, esd + at / 32);
}

// The down products: k_gemv_ll of the shared expert's and k_expert_gemv_group<code, 1> of the pairs' (off: where down
// starts in an expert). grid kSharedDownBlocks + routed_blocks(code, 1, kD), kFusedThreads threads.
template <int code>
__global__ void __launch_bounds__(kFusedThreads)
    k_experts_down(const uint8_t* sh_down, const int8_t* swq, const float* swd, float* sh, const uint8_t* const* ptrs,
                   size_t off, const int8_t* esq, const float* esd, float* ybuf) {
    const int b = blockIdx.x;
    if (b < kSharedDownBlocks) {
        trunk_rows(sh_down, b * kTrunkRows, kFf, swq, swd, sh + b * kTrunkRows);
        return;
    }
    constexpr int blocks = routed_blocks(code, 1, kD) / kNUsed;  // of a pair
    const int p = (b - kSharedDownBlocks) / blocks;
    expert_group_block<code, 1>(ptrs[p], (b - kSharedDownBlocks) % blocks, off, 0, esq + p * kFf, esd + p * (kFf / 32),
                                ybuf + p * kD, nullptr, kD, kFf);
}

}  // namespace
}  // namespace q4x
