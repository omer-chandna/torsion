#pragma once

// Lookahead: while the CPU computes a layer's missing experts, the GPU predicts which experts the next layers will
// choose, and the host reads those that are only in the files into the RAM tier. Predictions decide what is read and
// when, never what is computed: a wrong one costs time only.
//
// The prediction for a layer is what its router makes of the residual R as it is now: the four streams, normalized with
// that layer's hc_ffn gains and averaged. The gates of the layer's own mix would find more, but computing them takes
// five launches in place of one, which cost what they gain (docs/specs/2026-12-25-hybrid-experts-design.md has the
// numbers). The kernel runs in passes of one column, between the layer's expert kernels and k_hand_finish, where the GPU
// mostly waits for the CPU.
//
// Each distance has one Prediction for all layers. Layer L + 1 writes to it after its wait A, so the host takes the
// prediction made in layer L before it answers layer L + 1. By then it is there: the GPU has posted layer L + 1. After
// an abort later layers may overwrite what the host is reading; it checks each id, and the call fails anyway.

#include "qwen4exp_hybrid.cuh"
#include "qwen4exp_ram_cache.cuh"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace q4x {

constexpr int kMaxLookahead = 2;       // layers
constexpr int kMaxLookaheadExtra = 16;  // experts beyond the kNUsed a layer chooses

struct Prediction {
    HandFlag posted;  // the number of the layer that made it
    alignas(64) int ids[kNUsed + kMaxLookaheadExtra];  // likeliest first
};

namespace {

// What a prediction for a layer needs of it, and where it goes.
struct PredictionTarget {
    const float* norm;    // hc_ffn_norm [kHc * kD]
    const float* router;  // [kNExp][kD]
    Prediction* to;
};

struct PredictionTargets {
    PredictionTarget at[kMaxLookahead];
};

constexpr int kPredictBlocks = 16;

// Predicts the n experts each target layer will choose. Every block computes the router's input, then the logits of
// kNExp / kPredictBlocks experts; the last one to finish ranks them all. logits: scratch [targets][kNExp]. finished:
// blocks that are done, [targets], 0 before and after. grid (kPredictBlocks, targets), 256 threads.
__global__ void __launch_bounds__(256)
    k_predict(const float* R, PredictionTargets targets, int n, float* logits, int* finished,
              unsigned long long layer) {
    __shared__ float sm[8];
    __shared__ float x[kD];
    const PredictionTarget target = targets.at[blockIdx.y];
    const int t = threadIdx.x;
    float mean[8] = {};
#pragma unroll
    for (int s = 0; s < kHc; ++s) {
        float v[8];
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = R[s * kD + t + 256 * j];
            ss += v[j] * v[j];
        }
        const float inv = rsqrtf(block_sum<8>(ss, sm) / static_cast<float>(kD) + 1e-6f);
#pragma unroll
        for (int j = 0; j < 8; ++j) mean[j] += inv * v[j] * target.norm[s * kD + t + 256 * j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) x[t + 256 * j] = mean[j] / kHc;
    __syncthreads();

    // Two experts per warp.
    constexpr int kRows = kNExp / kPredictBlocks / 8;
    volatile float* all = logits + static_cast<size_t>(blockIdx.y) * kNExp;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const int row = (blockIdx.x * 8 + t / 32) * kRows + r;
        float sum = 0.f;
        for (int i = t % 32; i < kD; i += 32) sum += target.router[static_cast<size_t>(row) * kD + i] * x[i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        if (t % 32 == 0) all[row] = sum;
    }

    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(finished + blockIdx.y, 1) == kPredictBlocks - 1;
    __syncthreads();
    if (!last) return;
    if (t < 32) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = all[t + 32 * i];
        for (int k = 0; k < n; ++k) {
            float value;
            const int expert = take_highest(v, &value);
            if (t == 0) static_cast<volatile int*>(target.to->ids)[k] = expert;
        }
        if (t == 0) finished[blockIdx.y] = 0;
    }
    hand_set(target.to->posted, layer);
}

}  // namespace
}  // namespace q4x

namespace {

// The host's part.
struct Lookahead {
    // An expert to read before the layer with the number `by` needs it.
    struct Wanted {
        uint64_t by;
        int layer, x;
    };

    int layers = 0;  // how far ahead, 0 = off
    int experts = 0;  // predicted per layer
    q4x::Prediction* h = nullptr;  // pinned [kMaxLookahead], by distance - 1
    uint64_t taken[q4x::kMaxLookahead] = {};  // the layer whose prediction was taken last
    std::vector<Wanted> wanted;  // the next layer's first, likeliest first
    int under_way = 0;  // reads started for a prediction and not ended
    uint64_t runs = 0;  // layers that predicted
    uint64_t read = 0;  // experts read for a prediction
    uint64_t used = 0;  // of those, chosen by the layer they were read for

    // Forgets what was wanted for layer `by`, in favour of a later prediction. Returns where its experts go.
    size_t replace(uint64_t by) {
        const auto begin = std::find_if(wanted.begin(), wanted.end(), [&](const Wanted& w) { return w.by >= by; });
        const auto end = std::find_if(begin, wanted.end(), [&](const Wanted& w) { return w.by > by; });
        return static_cast<size_t>(wanted.erase(begin, end) - wanted.begin());
    }

    // The reads under way were cancelled.
    void stop() {
        wanted.clear();
        under_way = 0;
    }
};

}  // namespace
