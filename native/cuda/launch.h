#pragma once

// One-column dp4a GEMV launch. qwen35 reaches it through the source's ak_launch_task (megakernel.cu) with an
// AK_OP_{Q8,Q4K,Q6K}_DP4A task; this is that branch, with its kernel, launch configuration and pair check
// unchanged. The source's persistent-scheduler declarations are not ported (nothing here uses them).

#include <cuda_runtime.h>

#include <cstdint>

#include "error.h"
#include "ops.cuh"

namespace {

// rows1 > 0: rows [rows1, rows) come from W2 (same type and K). The caller keeps rows1 a multiple of the
// per-block row count, so no block straddles the two matrices.
template <int T>
__global__ void dp4a_grid_kernel(const uint8_t* W, const uint8_t* W2, int rows1, const int8_t* xq, const float* xd,
                                 float* y, int rows, int K) {
    constexpr int bb = T == 0 ? 34 : (T == 1 ? 144 : 210);
    const int nb = T == 0 ? (K >> 5) : (K >> 8);
    const int per_block = (blockDim.x >> 5) * akd::qgemv_rows_per_warp(T);
    const int row0 = blockIdx.x * per_block;
    if (row0 >= rows) {
        return;
    }
    int nrows = rows - row0;
    if (nrows > per_block) {
        nrows = per_block;
    }
    const uint8_t* base = W;
    int wrow = row0;
    if (W2 && row0 >= rows1) {
        base = W2;
        wrow = row0 - rows1;
    }
    akd::qgemv_dp4a_rows<T>(base + static_cast<size_t>(wrow) * nb * bb, xq, xd, y + row0, nrows, K);
}

}  // namespace

// y = W x (type 0 Q8_0, 1 Q4_K, 2 Q6_K; rows x K) for one Q8_1 activation column. W2 (or null): rows [rows1, rows)
// come from it.
inline ak_status ak_launch_dp4a(int type, const uint8_t* W, const uint8_t* W2, int rows1, const int8_t* xq,
                                const float* xd, float* y, int rows, int K, cudaStream_t stream) {
    // 128-thread blocks (4 rows each) measured best on the 4060; 72 registers on the Q4_K path.
    const int threads = 128;
    const int per_block = (threads >> 5) * akd::qgemv_rows_per_warp(type);
    const int blocks = (rows + per_block - 1) / per_block;
    if (!W2) rows1 = 0;
    if (W2 && (rows1 % per_block) != 0) {
        ak_set_error("dp4a pair: first matrix rows must be a multiple of the rows per block");
        return AK_ERR_INVALID;
    }
    if (type == 0) {
        dp4a_grid_kernel<0><<<blocks, threads, 0, stream>>>(W, W2, rows1, xq, xd, y, rows, K);
    } else if (type == 1) {
        dp4a_grid_kernel<1><<<blocks, threads, 0, stream>>>(W, W2, rows1, xq, xd, y, rows, K);
    } else {
        dp4a_grid_kernel<2><<<blocks, threads, 0, stream>>>(W, W2, rows1, xq, xd, y, rows, K);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        ak_set_error(cudaGetErrorString(err));
        return AK_ERR_CUDA;
    }
    return AK_OK;
}
