// Qwen4 35B-A3B ("qwen4exp" GGUF architecture) on CUDA: the dense trunk with hyper-connections, Gated DeltaNet,
// gated attention with the QSA sparse attention indexer, PLE n-gram injection at layer 1, MoE with VRAM slot cache /
// RAM tier / file-tier reads, and the output head. Facts: docs/specs/2026-12-18-qwen4exp-facts.md (section
// numbers below are its own).
//
// Per token column (facts §3.4): R = [x0, x0, x0, x0] (four residual streams, §3.1); at layer 1, PLE n-gram
// embedding injection (§3.6); per trunk layer
//   (a, inj) = hc_mix(R) (§3.2) -> GDN (§3.7) or QSA gated attention (§3.8) -> R = combine(R, o, inj) (§3.3)
//   (f, inj) = hc_mix(R) -> MoE + shared expert (§3.9) -> R = combine(R, o, inj)
// and logits = output . hc_mix(R) with the output head's mixer (§3.5).
//
// Every matrix product goes through the column-batched GEMV family (ruling M3-R1): quantized weights take
// llama.cpp-exact q8_1 activations through dp4a (qgemv.cuh *_ll), F32/BF16 weights f32 activations (fgemv). A
// column's arithmetic does not depend on how many columns a launch carries (gemv_cols), on prefill chunking
// (pf_cols), or on which tier an expert starts in. The ops between the products are qwen4exp_ops.cuh, compiled with
// --use_fast_math to reproduce llama.cpp's arithmetic (rulings PF4 / PF5; CMake sets the flag on this file only).
//
// Not yet here: the MTP layer (layer 40 is not loaded; the engine is greedy-only, ruling M3-R4).
//
// Passes of up to kMaxCols columns compute the experts missing in VRAM on the CPU while the kernels of the whole token
// are queued (qwen4exp_hybrid.cuh); wider passes, which read prompts, copy them to VRAM.
//
// Memory: dense trunk weights in VRAM (one allocation), expert VRAM slot cache (LFU with aging, or full preload),
// chunked RAM expert tier (pinned memory, then ordinary memory), token_embd (Q5_K, 1408 B per row) in pinned host
// memory with one row copied per token, an fp16 KV cache and fp16 raw + pooled QSA indexer caches for the ten attention
// layers, f32 GDN states, and a 9-token PLE conv history. Everything is read through torsion_host_io from the shards
// placement->files names, a pass's n-gram rows through its queue and the rest with read_at; the model is never mapped.
//
// This file and the headers of its folder are one translation unit: qwen4exp_model.cuh (GGUF headers, model
// description), qwen4exp_experts.cuh (the experts' memory), qwen4exp_lookahead.cuh (predicting experts),
// qwen4exp_engine.cuh (the engine's state), qwen4exp_hybrid.cuh and qwen4exp_serve.cuh (GPU and host side of the hybrid
// pass), qwen4exp_ops.cuh (kernels), qwen4exp_fused.cuh (kernels that do several of those kernels' work, for decode;
// two more, which also exchange data with the host, are in qwen4exp_hybrid.cuh).

#include "qwen4exp_engine.cuh"
#include "qwen4exp_experts.cuh"
#include "qwen4exp_fused.cuh"
#include "qwen4exp_hybrid.cuh"
#include "qwen4exp_model.cuh"
#include "qwen4exp_ops.cuh"
#include "qwen4exp_serve.cuh"

#include "cpu/expert_pool.h"
#include "error.h"
#include "ple_hash.h"
#include "qtypes.h"

#include "torsion/engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace q4x;

// Groups of experts one layer of such a pass can take: the hits and the misses of each wave. A wave holds at least
// kNUsed experts (init_experts), or all that are left.
constexpr int kMaxGroups = 2 * kMaxCols;
constexpr int kPfColsDefault = 2048;    // ruling M3-R1
constexpr int kGemvColsDefault = 8;
constexpr int kExpertComputeDefault = 1;
constexpr int kPromoteMaxDefault = 64;
constexpr int kRamMarginMibDefault = 1908;  // 2 GB, as the planner's
// Measured on an RTX 4060 with 32 GB of RAM: 2 layers ahead gain no more than 1. Every expert read in vain costs a token
// about 0.08 ms, so predicting more than kNUsed experts for a layer costs more than it finds.
constexpr int kLookaheadDefault = 1;
constexpr int kLookaheadExtraDefault = 0;
constexpr int kCpuThreadsDefault = 4;   // more do not help: they share the RAM's bandwidth
constexpr int kFlushLayers = 4;         // Windows holds launches back until something flushes them
constexpr uint64_t kReserve = 256ull << 20;   // headroom for the CUDA runtime, as qwen35
constexpr size_t kLoadChunk = 32ull << 20;    // pinned staging for loading dense weights

// ------------------------------------------------------------------------------------------------
// Tunables
// ------------------------------------------------------------------------------------------------

enum { kTPfCols, kTGemvCols, kTLfuAge, kTPinLimit, kTExpertCompute, kTCpuThreads, kTPromoteMax, kTRamMargin,
       kTRamAvailable, kTRefuseVram, kTLookahead, kTLookaheadExtra, kTCount };

// pf_cols 1 runs a prefill one column per pass, as token-by-token forward does (tests compare the two bitwise).
// pin_limit_mib is a test hook: the RAM tier behaves as if the driver refused pinned memory past that many MiB
// (0 = no limit), so that a refusal can be tested on any machine. What is called a test hook here can be set like the
// others (`torsion bench --set`), but is no stable interface: it may change or go at any time.
// ram_margin_mib is the RAM the RAM tier leaves available when it is allocated, whatever the placement allows. The host
// sets it to the margin it planned with. ram_available_mib is a test hook: that many MiB were available before the RAM
// tier was allocated (0 = ask the system). refuse_vram is one too: after the n-th VRAM allocation of create (1 the
// weights, 2 the buffers, 3 the experts) the host memory counts as used up, and create fails.
// expert_compute says where passes of up to kMaxCols columns compute experts missing in VRAM: 0 on the GPU, after
// copying them; 1 on the CPU; 2 on the CPU, along with a pseudo-random half of the uses found in VRAM (a test hook).
// cpu_threads 0 is one per physical core, at most kCpuThreadsDefault. promote_max bounds the experts such a pass copies
// to VRAM in the background for later ones. None of them changes a bit of the output.
// lookahead: with expert_compute 1 or 2, how many layers ahead passes of one column predict the experts, to read them
// from the files in time: kNUsed + lookahead_extra experts for each layer. 0 = not at all. It does nothing if every
// expert has a place in RAM, or if there is no RAM tier to read into. Neither changes a bit of the output.
//
// With expert_compute 1 or 2 the GPU waits at most 1 s (kHandWaitNs) for a layer's missing experts, file reads
// included: up to 128 of them at 16 columns. On a drive too slow for that a prefill from position 0 runs again as with
// expert_compute 0, which has no such limit; any other call fails with TORSION_ERR_IO.
const torsion_tunable kTunables[kTCount] = {
    {"pf_cols", 0, 1, 4096, kPfColsDefault, nullptr},
    {"gemv_cols", 0, 1, kMaxCols, kGemvColsDefault, nullptr},
    {"lfu_age", 0, 0, 65536, kLfuAgeDefault, nullptr},
    {"pin_limit_mib", 0, 0, 1 << 20, 0, nullptr},
    {"expert_compute", 0, 0, 2, kExpertComputeDefault, nullptr},
    {"cpu_threads", 0, 0, 64, 0, nullptr},
    {"promote_max", 0, 0, 256, kPromoteMaxDefault, nullptr},
    {"ram_margin_mib", 0, 0, 1 << 20, kRamMarginMibDefault, nullptr},
    {"ram_available_mib", 0, 0, 1 << 20, 0, nullptr},
    {"refuse_vram", 0, 0, 3, 0, nullptr},
    {"lookahead", 0, 0, kMaxLookahead, kLookaheadDefault, nullptr},
    {"lookahead_extra", 0, 0, kMaxLookaheadExtra, kLookaheadExtraDefault, nullptr},
};

torsion_status read_tunables(const int32_t* in, std::array<int32_t, kTCount>* out) {
    for (int i = 0; i < kTCount; ++i) {
        const torsion_tunable& t = kTunables[i];
        const int32_t v = in ? in[i] : t.def;
        if (v < t.min || v > t.max) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: tunable %s = %d is outside %d..%d", t.name, v, t.min,
                                t.max);
        }
        (*out)[i] = v;
    }
    return TORSION_OK;
}

// ------------------------------------------------------------------------------------------------
// Device buffers: carved twice from one layout, once to size them (plan) and once from the allocation
// ------------------------------------------------------------------------------------------------

struct Arena {
    char* base = nullptr;
    uint64_t off = 0;
    template <class T>
    T* take(uint64_t n) {
        off = align256(off);
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        return p;
    }
};

void carve(Arena& a, const Model& m, int tc, int max_seq, Bufs* b, std::vector<Layer>* layers) {
    const uint64_t T = tc;
    b->R = a.take<float>(T * kDH);
    b->xn = a.take<float>(T * kDH);
    b->xq = a.take<int8_t>(T * kDH);
    b->xd = a.take<float>(T * kDH / 32);
    b->y = a.take<float>(T * kInjRows);
    b->loq = a.take<int8_t>(T * kLow);
    b->lod = a.take<float>(T * kLow / 32);
    b->inj = a.take<float>(T * kHc);
    b->g = a.take<float>(T * kDH);
    b->cur = a.take<float>(T * kD);
    b->cq = a.take<int8_t>(T * kD);
    b->cd = a.take<float>(T * kD / 32);
    b->qkvz = a.take<float>(T * kQkvz);
    b->ba = a.take<float>(T * 2 * kHv);
    b->conv = a.take<float>(T * kConvC);
    b->o = a.take<float>(T * kDInner);
    b->oq = a.take<int8_t>(T * kDInner);
    b->od = a.take<float>(T * kDInner / 32);
    b->blk = a.take<float>(T * kD);
    b->rlog = a.take<float>(T * kNExp);
    b->ids = a.take<int>(T * kNUsed);
    b->wts = a.take<float>(T * kNUsed);
    b->sg = a.take<float>(T);
    b->gs = a.take<float>(T * kFf);
    b->us = a.take<float>(T * kFf);
    b->swq = a.take<int8_t>(T * kFf);
    b->swd = a.take<float>(T * kFf / 32);
    b->sh = a.take<float>(T * kD);
    b->ybuf = a.take<float>(T * kNUsed * kD);
    b->idx = a.take<int>(T * kNUsed * 2);
    b->xgq = a.take<int8_t>(T * kD);
    b->xgd = a.take<float>(T * kD / 32);
    // One column per use of an expert: up to T for a single expert, up to kMaxPairs for a group.
    const uint64_t E = std::max<uint64_t>(T, kMaxPairs);
    b->eg = a.take<float>(E * kFf);
    b->eu = a.take<float>(E * kFf);
    b->esq = a.take<int8_t>(E * kFf);
    b->esd = a.take<float>(E * kFf / 32);
    b->edn = a.take<float>(T * kD);
    b->wave_ptrs = a.take<const uint8_t*>(static_cast<uint64_t>(m.cfg.n_layers) * kNExp);
    b->pair_ptrs = a.take<const uint8_t*>(kMaxPairs);
    b->hand_idle = a.take<unsigned long long>(2);
    b->predicted = a.take<int>(kMaxLookahead);
    b->rows = a.take<uint8_t>(T * m.embd_row_bytes);
    b->ple_raw = a.take<uint8_t>(T * kPleHeads * m.ple_row_bytes);
    // PLE scratch runs before layer 1's hc_attn mix; alias onto disjoint scratch buffers to save ~167 MB VRAM.
    static_assert(kDInner >= kPleDim + kD, "b->o holds ple_e and ple_val");
    static_assert(kConvC >= kDH, "b->conv holds ple_nv");
    b->ple_e = b->o;
    b->ple_val = b->o ? b->o + T * kPleDim : nullptr;
    b->ple_gv = b->xn;
    b->ple_nv = b->conv;
    b->ple_conv_state = a.take<float>(static_cast<uint64_t>(kPleHist) * kDH);
    b->idx_scores = a.take<float>(static_cast<uint64_t>(kIdxBatch) * (max_seq / kIdxPool));
    b->idx_sel = a.take<int>(static_cast<uint64_t>(kIdxBatch) * kIdxTopBlocks);
    b->logits = a.take<float>(static_cast<uint64_t>(kMaxCols) * m.cfg.vocab);
    b->best = a.take<unsigned long long>(kMaxCols);
    b->arg = a.take<int>(kMaxCols);
    for (Layer& L : *layers) {
        if (L.linear) {
            L.conv_state = a.take<float>(3 * kConvC);
            L.gdn_state = a.take<float>(static_cast<uint64_t>(kHv) * kDk * kDk);
        } else {
            L.kc = a.take<__half>(static_cast<uint64_t>(max_seq) * kHkv * kHd);
            L.vc = a.take<__half>(static_cast<uint64_t>(max_seq) * kHkv * kHd);
            L.idx_k_raw = a.take<__half>(static_cast<uint64_t>(max_seq) * kIdxHd);
            L.idx_k_pool = a.take<__half>(static_cast<uint64_t>(max_seq / kIdxPool) * kIdxHd);
        }
    }
}

uint64_t buffer_bytes(const Model& m, int tc, int max_seq) {
    Arena a;
    Bufs b{};
    std::vector<Layer> layers = m.layers;
    carve(a, m, tc, max_seq, &b, &layers);
    return align256(a.off);
}

// ------------------------------------------------------------------------------------------------
// GEMV dispatch: weight code x column tile NC (1..16)
// ------------------------------------------------------------------------------------------------

using LlFn = void (*)(const uint8_t*, const int8_t*, const float*, float*, int, int, int, int, cudaStream_t);
using LlIndFn = void (*)(const uint8_t* const*, int, size_t, const int8_t*, const float*, float*, int, int, int, int,
                         cudaStream_t);
using FFn = void (*)(const uint8_t*, const float*, float*, int, int, int, int, cudaStream_t);

// A launch function and the kernel it launches, which load_kernels needs.
template <class Fn>
struct Launcher {
    Fn launch = nullptr;
    const void* kernel = nullptr;
};

template <class... A>
const void* kernel_of(void (*k)(A...)) {
    return reinterpret_cast<const void*>(k);
}

template <int code, int NC>
void ll_launch(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int K, int ncols,
               cudaStream_t s) {
    const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
    const dim3 grid((rows + per_block - 1) / per_block, (ncols + NC - 1) / NC);
    k_gemv_ll<code, NC><<<grid, 128, 0, s>>>(W, xq, xd, y, ystride, rows, K, ncols);
}

template <int code, int NC>
void ll_ind_launch(const uint8_t* const* ptrs, int slot_idx, size_t mat_off, const int8_t* xq, const float* xd,
                   float* y, int ystride, int rows, int K, int ncols, cudaStream_t s) {
    const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
    const dim3 grid((rows + per_block - 1) / per_block, (ncols + NC - 1) / NC);
    k_gemv_ll_ind<code, NC><<<grid, 128, 0, s>>>(ptrs, slot_idx, mat_off, xq, xd, y, ystride, rows, K, ncols);
}

using GroupFn = void (*)(const uint8_t* const*, size_t, size_t, int, const int8_t*, const float*, float*, float*, int,
                         int, int, cudaStream_t);

template <int code, int N>
void group_launch(const uint8_t* const* ptrs, size_t off0, size_t off1, int pairs_per_x, const int8_t* xq,
                  const float* xd, float* y0, float* y1, int rows, int K, int pairs, cudaStream_t s) {
    k_expert_gemv_group<code, N><<<expert_group_grid(code, N, rows, pairs), kExpertGroupThreads, 0, s>>>(
        ptrs, off0, off1, pairs_per_x, xq, xd, y0, y1, rows, K);
}

template <int code, int NC>
void f_launch(const uint8_t* W, const float* x, float* y, int ystride, int rows, int K, int ncols, cudaStream_t s) {
    const dim3 grid((rows + 3) / 4, (ncols + NC - 1) / NC);
    k_fgemv<code, NC><<<grid, 128, 0, s>>>(W, x, y, ystride, rows, K, ncols);
}

template <int code, int... I>
std::array<Launcher<LlFn>, kMaxCols> ll_launchers(std::integer_sequence<int, I...>) {
    return {{{&ll_launch<code, I + 1>, kernel_of(k_gemv_ll<code, I + 1>)}...}};
}

template <int code>
const std::array<Launcher<LlFn>, kMaxCols>& ll_table() {
    static const auto t = ll_launchers<code>(std::make_integer_sequence<int, kMaxCols>());
    return t;
}

template <int code>
const std::array<LlIndFn, kMaxCols>& ll_ind_table() {
    static const std::array<LlIndFn, kMaxCols> t = {
        &ll_ind_launch<code, 1>,  &ll_ind_launch<code, 2>,  &ll_ind_launch<code, 3>,  &ll_ind_launch<code, 4>,
        &ll_ind_launch<code, 5>,  &ll_ind_launch<code, 6>,  &ll_ind_launch<code, 7>,  &ll_ind_launch<code, 8>,
        &ll_ind_launch<code, 9>,  &ll_ind_launch<code, 10>, &ll_ind_launch<code, 11>, &ll_ind_launch<code, 12>,
        &ll_ind_launch<code, 13>, &ll_ind_launch<code, 14>, &ll_ind_launch<code, 15>, &ll_ind_launch<code, 16>,
    };
    return t;
}

template <int code, int... I>
std::array<Launcher<FFn>, kMaxCols> f_launchers(std::integer_sequence<int, I...>) {
    return {{{&f_launch<code, I + 1>, kernel_of(k_fgemv<code, I + 1>)}...}};
}

template <int code>
const std::array<Launcher<FFn>, kMaxCols>& f_table() {
    static const auto t = f_launchers<code>(std::make_integer_sequence<int, kMaxCols>());
    return t;
}

const std::array<Launcher<LlFn>, kMaxCols>* ll_fns(int code) {
    switch (code) {
        case akd::kQtQ8_0: return &ll_table<akd::kQtQ8_0>();
        case akd::kQtQ4_K: return &ll_table<akd::kQtQ4_K>();
        case akd::kQtQ5_K: return &ll_table<akd::kQtQ5_K>();
        case akd::kQtQ6_K: return &ll_table<akd::kQtQ6_K>();
        case akd::kQtIQ4_XS: return &ll_table<akd::kQtIQ4_XS>();
        default: return nullptr;
    }
}

const std::array<Launcher<FFn>, kMaxCols>* f_fns(int code) {
    switch (code) {
        case akd::kQtF32: return &f_table<akd::kQtF32>();
        case akd::kQtBF16: return &f_table<akd::kQtBF16>();
        default: return nullptr;
    }
}

const std::array<LlIndFn, kMaxCols>* ll_ind_fns(int code) {
    switch (code) {
        case akd::kQtQ8_0: return &ll_ind_table<akd::kQtQ8_0>();
        case akd::kQtQ4_K: return &ll_ind_table<akd::kQtQ4_K>();
        case akd::kQtQ5_K: return &ll_ind_table<akd::kQtQ5_K>();
        case akd::kQtQ6_K: return &ll_ind_table<akd::kQtQ6_K>();
        case akd::kQtIQ4_XS: return &ll_ind_table<akd::kQtIQ4_XS>();
        default: return nullptr;
    }
}

template <int code, int N>
Launcher<GroupFn> group_launcher() {
    return {&group_launch<code, N>, kernel_of(k_expert_gemv_group<code, N>)};
}

template <int N>
Launcher<GroupFn> group_fn(int code) {
    switch (code) {
        case akd::kQtQ8_0: return group_launcher<akd::kQtQ8_0, N>();
        case akd::kQtQ4_K: return group_launcher<akd::kQtQ4_K, N>();
        case akd::kQtQ5_K: return group_launcher<akd::kQtQ5_K, N>();
        case akd::kQtQ6_K: return group_launcher<akd::kQtQ6_K, N>();
        case akd::kQtIQ4_XS: return group_launcher<akd::kQtIQ4_XS, N>();
        default: return {};
    }
}

// ------------------------------------------------------------------------------------------------
// Pinned host memory: token_embd in chunks (halving on failure), staging buffers
// ------------------------------------------------------------------------------------------------

// Pins `rows` rows of `row_bytes`: one allocation if the driver grants it, else chunks halving down to 1 MiB, then
// TORSION_ERR_OOM naming the sizes.
ak_status pin_rows(uint64_t rows, uint64_t row_bytes, PinnedRows* p) {
    const uint64_t total = rows * row_bytes;
    uint64_t chunk_rows = rows;
    const uint64_t min_rows = (1ull << 20) / row_bytes;
    while (true) {
        bool ok = true;
        // Filled below without growing: that could throw and lose a chunk.
        p->chunks.reserve((rows + chunk_rows - 1) / chunk_rows);
        for (uint64_t r = 0; r < rows; r += chunk_rows) {
            const uint64_t n = std::min(chunk_rows, rows - r);
            void* q = try_pin(n * row_bytes);
            if (!q) {
                ok = false;
                break;
            }
            p->chunks.push_back(static_cast<uint8_t*>(q));
        }
        if (ok) {
            p->rows_per_chunk = chunk_rows;
            p->row_bytes = row_bytes;
            p->bytes = total;
            return AK_OK;
        }
        p->release();
        if (chunk_rows <= min_rows) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: cannot pin %.1f MiB of host memory for token_embd (refused down to %.1f MiB "
                                "chunks)",
                                total / kMiB, chunk_rows * static_cast<double>(row_bytes) / kMiB);
        }
        chunk_rows = std::max(min_rows, chunk_rows / 2);
    }
}

// ------------------------------------------------------------------------------------------------
// The engine
// ------------------------------------------------------------------------------------------------

std::atomic<bool> g_live{false};  // one instance per process (engine.h)

Q4Engine* E(torsion_engine* e) { return reinterpret_cast<Q4Engine*>(e); }

void destroy_engine(Q4Engine* e) {
    if (!e) return;
    e->reads.cancel();
    cudaSetDevice(e->dev);
    // Also after a call that found the GPU stuck (e->stuck): it may have finished since. If it never does, wait_idle
    // gives up after kHostWait, so this ends either way.
    if ((e->stream && !wait_idle(e->stream)) || (e->copy_stream && !wait_idle(e->copy_stream))) {
        std::fprintf(stderr, "qwen4exp: the GPU does not finish its work; its memory is not freed\n");
        e->hy.stand_in.reset();
        e->hy.pool.reset();
        return;
    }
    e->ex.release();
    if (e->ev_ids) cudaEventDestroy(e->ev_ids);
    if (e->copy_stream) cudaStreamDestroy(e->copy_stream);
    if (e->stream) cudaStreamDestroy(e->stream);
    if (e->wblob) cudaFree(e->wblob);
    if (e->arena) cudaFree(e->arena);
    e->embd.release();
    for (void* p : {static_cast<void*>(e->h_rows), static_cast<void*>(e->h_ple_raw), static_cast<void*>(e->h_ids),
                    static_cast<void*>(e->h_idx), static_cast<void*>(e->h_wave_ptrs),
                    static_cast<void*>(e->h_pair_ptrs), static_cast<void*>(e->hy.h), static_cast<void*>(e->look.h)}) {
        if (p) cudaFreeHost(p);
    }
    delete e;
}

// Dense weights: read through the host I/O into two pinned staging buffers, copied to the blob as they fill.
ak_status load_weights(Q4Engine* e, const WeightPlan& wp) {
    void* stage[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    ak_status st = pin(kLoadChunk, "weight staging", &stage[0]);
    if (st == AK_OK) st = pin(kLoadChunk, "weight staging", &stage[1]);
    for (cudaEvent_t& x : ev) {
        if (st == AK_OK) st = ck(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    }
    int k = 0;
    for (const auto& [t, mat] : wp.list) {
        if (st != AK_OK) break;
        const uint64_t bytes = tensor_bytes(*t);
        for (uint64_t o = 0; o < bytes && st == AK_OK; o += kLoadChunk) {
            const uint64_t n = std::min<uint64_t>(kLoadChunk, bytes - o);
            st = ck(cudaEventSynchronize(ev[k]));
            if (st == AK_OK) st = read_at(e->io, t->file, t->offset + o, n, stage[k]);
            if (st == AK_OK) st = ck(cudaMemcpyAsync(e->wblob + mat->off + o, stage[k], n, cudaMemcpyHostToDevice, e->stream));
            if (st == AK_OK) st = ck(cudaEventRecord(ev[k], e->stream));
            k ^= 1;
        }
    }
    if (st == AK_OK) st = ck(cudaStreamSynchronize(e->stream));
    cudaStreamSynchronize(e->stream);
    for (cudaEvent_t x : ev) {
        if (x) cudaEventDestroy(x);
    }
    for (void* s : stage) {
        if (s) cudaFreeHost(s);
    }
    return st;
}

ak_status load_embd(Q4Engine* e) {
    const uint64_t rows = e->m.cfg.vocab;
    const uint64_t rb = e->m.embd_row_bytes;
    TRY(pin_rows(rows, rb, &e->embd));
    for (uint64_t r = 0; r < rows; r += e->embd.rows_per_chunk) {
        const uint64_t n = std::min(e->embd.rows_per_chunk, rows - r);
        uint8_t* dst = e->embd.chunks[r / e->embd.rows_per_chunk];
        for (uint64_t o = 0; o < n * rb; o += kLoadChunk) {
            const uint64_t len = std::min<uint64_t>(kLoadChunk, n * rb - o);
            TRY(read_at(e->io, e->m.embd_file, e->m.embd_offset + r * rb + o, len, dst + o));
        }
    }
    return AK_OK;
}

// Adds the recorded stall pairs to stall_ms. Only call it once the compute stream has passed every recorded event
// (after an ev_ids sync or a stream sync).
ak_status flush_stall(Q4Engine& e) {
    ExpertManager& ex = e.ex;
    for (const auto& [a, z] : ex.stall_pairs) {
        float ms = 0.f;
        TRY(ck(cudaEventElapsedTime(&ms, ex.ev_stall[a], ex.ev_stall[z])));
        e.stall_ms += static_cast<double>(ms);
    }
    ex.stall_pairs.clear();
    ex.stall_next = 0;
    return AK_OK;
}

// ---- Passes
//
// Every kernel launched from here on in a pass of up to kMaxCols columns must be in load_kernels.

// The column tile a launch of ncols columns uses: one column has kernels of its own, without the others' unused
// accumulators and branches. A column's bits do not depend on the tile.
int gemv_tile(const Q4Engine& e, int ncols) { return ncols == 1 ? 1 : e.gemv_nc; }

ak_status gemv(const Q4Engine& e, const Mat& m, const int8_t* xq, const float* xd, float* y, int ystride, int ncols) {
    const std::array<Launcher<LlFn>, kMaxCols>* t = ll_fns(m.code);
    if (!t) return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: no q8_1 GEMV for weight code %d", m.code);
    (*t)[gemv_tile(e, ncols) - 1].launch(m.w, xq, xd, y, ystride, m.rows, m.K, ncols, e.stream);
    return AK_OK;
}

ak_status gemv_ind(const Q4Engine& e, int code, const uint8_t* const* ptrs, int slot_idx, size_t mat_off,
                   const int8_t* xq, const float* xd, float* y, int ystride, int rows, int K, int ncols) {
    const std::array<LlIndFn, kMaxCols>* t = ll_ind_fns(code);
    if (!t) return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: no indirect q8_1 GEMV for weight code %d", code);
    (*t)[gemv_tile(e, ncols) - 1](ptrs, slot_idx, mat_off, xq, xd, y, ystride, rows, K, ncols, e.stream);
    return AK_OK;
}

ak_status fgemv(const Q4Engine& e, const Mat& m, const float* x, float* y, int ystride, int ncols) {
    const std::array<Launcher<FFn>, kMaxCols>* t = f_fns(m.code);
    if (!t) return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: no f32-activation GEMV for weight code %d", m.code);
    (*t)[gemv_tile(e, ncols) - 1].launch(m.w, x, y, ystride, m.rows, m.K, ncols, e.stream);
    return AK_OK;
}

const float* fp(const Mat& m) { return reinterpret_cast<const float*>(m.w); }

// hc_mix (facts §3.2) on T columns of R: cur (f32 + q8_1) and, for a trunk module, inj.
ak_status hc_mix(const Q4Engine& e, const float* R, const Mat& norm, const Mat& di, const Mat& up, bool head, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    k_hc_norm<<<dim3(kHc, T), 256, 0, s>>>(R, fp(norm), b.xn, b.xq, b.xd, e.m.cfg.eps);
    TRY(gemv(e, di, b.xq, b.xd, b.y, di.rows, T));
    if (T == 1 && up.code == kTrunkCode) {
        if (head) {
            k_hc_up_pre<false><<<kD / 32, kHcUpThreads, 0, s>>>(b.y, up.w, b.xn, b.cur, b.cq, b.cd, nullptr);
        } else {
            k_hc_up_pre<true><<<kD / 32, kHcUpThreads, 0, s>>>(b.y, up.w, b.xn, b.cur, b.cq, b.cd, b.inj);
        }
        return AK_OK;
    }
    k_hc_lo<<<T, 256, 0, s>>>(b.y, di.rows, b.loq, b.lod, head ? nullptr : b.inj);
    TRY(gemv(e, up, b.loq, b.lod, b.g, kDH, T));
    if (head) {
        k_hc_pre<false><<<dim3(kD / 256, T), 256, 0, s>>>(b.xn, b.g, b.cur, b.cq, b.cd);
    } else {
        k_hc_pre<true><<<dim3(kD / 256, T), 256, 0, s>>>(b.xn, b.g, b.cur, b.cq, b.cd);
    }
    return AK_OK;
}

ak_status gdn_block(const Q4Engine& e, const Layer& L, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    TRY(gemv(e, L.qkvz, b.cq, b.cd, b.qkvz, kQkvz, T));
    TRY(gemv(e, L.ba, b.cq, b.cd, b.ba, 2 * kHv, T));
    k_gdn_conv<<<kConvC / 128, 128, 0, s>>>(b.qkvz, kQkvz, L.conv_state, fp(L.conv_w), b.conv, T);
    k_gdn<<<dim3(kHv, kDk / kGdnRows), 256, 0, s>>>(b.conv, b.ba, fp(L.dt_bias), fp(L.ssm_a), L.gdn_state, b.o, T,
                                                     e.m.cfg.eps / static_cast<float>(kDk),
                                                     1.0f / std::sqrt(static_cast<float>(kDk)));
    k_gdn_gated_norm<<<dim3(kHv, T), 128, 0, s>>>(b.o, b.qkvz, fp(L.ssm_norm), b.oq, b.od, e.m.cfg.eps);
    return gemv(e, L.ssm_out, b.oq, b.od, b.blk, kD, T);
}

ak_status attn_block(const Q4Engine& e, const Layer& L, int T, int pos0) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    float* qg = b.g;  // free once the mix is done
    float* kin = b.qkvz;
    float* vin = kin + static_cast<size_t>(T) * kHkv * kHd;
    float* idx_kraw = vin + static_cast<size_t>(T) * kHkv * kHd;
    float* idx_q = idx_kraw + static_cast<size_t>(T) * kIdxHd;
    static_assert(2 * kHkv * kHd + kIdxHd + kIdxHq * kIdxHd <= kQkvz, "b.qkvz holds k, v, idx_kraw, idx_q");
    float* qf = b.o;
    float* ya = b.conv;

    // §3.8 QSA indexer keys: always computed and cached from token 0; completed 4-token blocks are pooled.
    TRY(fgemv(e, L.idx_k_proj, b.cur, idx_kraw, kIdxHd, T));
    const size_t n_kraw = static_cast<size_t>(T) * kIdxHd;
    k_idx_store_raw<<<static_cast<unsigned>((n_kraw + 255) / 256), 256, 0, s>>>(idx_kraw, L.idx_k_raw, pos0, T);
    const int b_start = pos0 / kIdxPool;
    const int b_end = (pos0 + T) / kIdxPool;
    if (b_end > b_start) {
        const int nb = b_end - b_start;
        k_idx_pool<<<(nb + 3) / 4, 128, 0, s>>>(L.idx_k_raw, fp(L.idx_k_norm), L.idx_k_pool, b_start, nb,
                                                e.m.cfg.eps, e.m.cfg.theta_scale);
    }

    TRY(gemv(e, L.q, b.cq, b.cd, qg, kHq * 2 * kHd, T));
    TRY(gemv(e, L.k, b.cq, b.cd, kin, kHkv * kHd, T));
    TRY(gemv(e, L.v, b.cq, b.cd, vin, kHkv * kHd, T));
    k_attn_prep<<<dim3((kHq + kHkv + 7) / 8, T), 256, 0, s>>>(qg, kin, vin, fp(L.q_norm), fp(L.k_norm), qf, L.kc, L.vc,
                                                              pos0, e.m.cfg.eps, e.m.cfg.theta_scale);

    // Ranks <= 2050 see <= 512 completed blocks (mathematically dense); ranks >= 2051 attend sparsely.
    constexpr int kSparseFirstRank = kIdxTopBlocks * kIdxPool + (kIdxPool - 1);  // 2051
    const int c_dense = std::min(T, std::max(0, kSparseFirstRank - pos0));
    if (c_dense > 0) {
        k_attn<<<dim3(kHq / kAttnNr, c_dense), 256, 0, s>>>(qf, L.kc, L.vc, qg, ya, pos0);
    }
    const int n_sparse = T - c_dense;
    if (n_sparse > 0) {
        const int pos_s = pos0 + c_dense;
        TRY(fgemv(e, L.idx_q_proj, b.cur + static_cast<size_t>(c_dense) * kD, idx_q, kIdxHq * kIdxHd, n_sparse));
        k_idx_q_prep<<<dim3(kIdxHq, n_sparse), 32, 0, s>>>(idx_q, fp(L.idx_q_norm), pos_s, e.m.cfg.eps,
                                                           e.m.cfg.theta_scale);
        const int score_stride = e.max_seq / kIdxPool;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(kIdxHd));
        for (int c0 = 0; c0 < n_sparse; c0 += kIdxBatch) {
            const int bn = std::min(kIdxBatch, n_sparse - c0);
            const int bp = pos_s + c0;
            const int max_vis = (bp + bn) / kIdxPool;
            k_idx_score<<<dim3((max_vis + 7) / 8, bn), 256, 0, s>>>(
                idx_q + static_cast<size_t>(c0) * kIdxHq * kIdxHd, L.idx_k_pool, b.idx_scores, score_stride, bp,
                inv_sqrt_hd);
            k_idx_topk<<<bn, kIdxTopBlocks, 0, s>>>(b.idx_scores, score_stride, b.idx_sel, bp);
            k_attn_sparse<<<dim3(kHq / kAttnNr, bn), 256, 0, s>>>(
                qf + static_cast<size_t>(c_dense + c0) * kHq * kHd, L.kc, L.vc,
                qg + static_cast<size_t>(c_dense + c0) * kHq * 2 * kHd, b.idx_sel,
                ya + static_cast<size_t>(c_dense + c0) * kHq * kHd, bp);
        }
    }

    const size_t n = static_cast<size_t>(T) * kHq * kHd;
    k_quant<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(ya, b.oq, b.od, n);
    return gemv(e, L.o, b.oq, b.od, b.blk, kD, T);
}

// The launches of a group of experts in a pass of few columns, straight into ybuf: gate + up, activation and down over
// the layer's pairs, with the weights b.pair_ptrs names when they run (null: the pair is left out).
struct ExpertGroup {
    Launcher<GroupFn> gate_up, up, down;  // without `up`, gate_up computes both matrices
};

ak_status expert_group_of(const Layer& L, ExpertGroup* g) {
    const bool fused = L.e_gate.code == L.e_up.code;
    g->gate_up = fused ? group_fn<2>(L.e_gate.code) : group_fn<1>(L.e_gate.code);
    g->up = fused ? Launcher<GroupFn>{} : group_fn<1>(L.e_up.code);
    g->down = group_fn<1>(L.e_down.code);
    if (!g->gate_up.launch || !(fused || g->up.launch) || !g->down.launch) {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: no grouped q8_1 GEMV for weight codes %d, %d, %d",
                            L.e_gate.code, L.e_up.code, L.e_down.code);
    }
    return AK_OK;
}

void launch_group(const Q4Engine& e, const Layer& L, const ExpertGroup& g, int pairs) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const ExpertLayout at = expert_layout(L);
    g.gate_up.launch(b.pair_ptrs, 0, at.up, kNUsed, b.cq, b.cd, b.eg, b.eu, kFf, kD, pairs, s);
    if (g.up.launch) g.up.launch(b.pair_ptrs, at.up, 0, kNUsed, b.cq, b.cd, b.eu, nullptr, kFf, kD, pairs, s);
    k_swiglu_expert_group<<<dim3(kFf / 256, pairs), 256, 0, s>>>(b.pair_ptrs, b.eg, b.eu, b.esq, b.esd);
    g.down.launch(b.pair_ptrs, at.down, 0, 1, b.esq, b.esd, b.ybuf, nullptr, kD, kFf, pairs, s);
}

// The launches that run the shared expert and one column's routed experts at once (qwen4exp_fused.cuh): in, activation
// and down, in place of launch_shared_expert and launch_group.
using ExpertsFn = void (*)(const Q4Engine&, const Layer&);

struct FusedExperts {
    Launcher<ExpertsFn> in, down;
};

template <int code>
void experts_in_launch(const Q4Engine& e, const Layer& L) {
    const Bufs& b = e.b;
    k_experts_in<code><<<kSharedInBlocks + routed_blocks(code, 2, kFf), kFusedThreads, 0, e.stream>>>(
        b.cur, b.cq, b.cd, L.sh_gate_inp.w, L.sh_gate.w, L.sh_up.w, b.sg, b.gs, b.us, b.pair_ptrs, expert_layout(L).up,
        b.eg, b.eu);
}

template <int code>
void experts_down_launch(const Q4Engine& e, const Layer& L) {
    const Bufs& b = e.b;
    k_experts_down<code><<<kSharedDownBlocks + routed_blocks(code, 1, kD), kFusedThreads, 0, e.stream>>>(
        L.sh_down.w, b.swq, b.swd, b.sh, b.pair_ptrs, expert_layout(L).down, b.esq, b.esd, b.ybuf);
}

template <int code>
FusedExperts fused_experts_launchers() {
    return {{&experts_in_launch<code>, kernel_of(k_experts_in<code>)},
            {&experts_down_launch<code>, kernel_of(k_experts_down<code>)}};
}

FusedExperts fused_experts_fns(int code) {
    switch (code) {
        case akd::kQtQ8_0: return fused_experts_launchers<akd::kQtQ8_0>();
        case akd::kQtQ4_K: return fused_experts_launchers<akd::kQtQ4_K>();
        case akd::kQtQ5_K: return fused_experts_launchers<akd::kQtQ5_K>();
        case akd::kQtQ6_K: return fused_experts_launchers<akd::kQtQ6_K>();
        case akd::kQtIQ4_XS: return fused_experts_launchers<akd::kQtIQ4_XS>();
        default: return {};
    }
}

// False if the layer has formats these kernels are not made for.
bool fused_experts_of(const Layer& L, FusedExperts* f) {
    if (L.sh_gate_inp.code != akd::kQtF32 || L.sh_gate.code != kTrunkCode || L.sh_up.code != kTrunkCode ||
        L.sh_down.code != kTrunkCode || L.e_gate.code != L.e_up.code) {
        return false;
    }
    *f = {fused_experts_fns(L.e_gate.code).in, fused_experts_fns(L.e_down.code).down};
    return f->in.launch && f->down.launch;
}

void launch_fused_experts(const Q4Engine& e, const Layer& L, const FusedExperts& f) {
    const Bufs& b = e.b;
    f.in.launch(e, L);
    k_experts_act<<<dim3(kFf / 256, kNUsed + 1), 256, 0, e.stream>>>(b.gs, b.us, b.swq, b.swd, b.pair_ptrs, b.eg, b.eu,
                                                                     b.esq, b.esd);
    f.down.launch(e, L);
}

// Runs one group of a layer's experts on every column that chose them (T <= kMaxCols). weights[x] is expert x's place
// in VRAM, null if x is not in this group (its pairs are left to another one). group numbers the layer's groups from
// 0: each has a host table of its own, because its copy may still be queued when the next one is filled.
ak_status expert_group(const Q4Engine& e, const Layer& L, int T, int group,
                       const std::array<const uint8_t*, kNExp>& weights) {
    if (group >= kMaxGroups) {
        return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: more than %d groups of experts in a layer", kMaxGroups);
    }
    ExpertGroup g;
    TRY(expert_group_of(L, &g));
    const int pairs = T * kNUsed;
    const uint8_t** h = e.h_pair_ptrs + static_cast<size_t>(group) * kMaxPairs;
    for (int p = 0; p < pairs; ++p) h[p] = weights[e.h_ids[p]];
    TRY(ck(cudaMemcpyAsync(e.b.pair_ptrs, h, sizeof(const uint8_t*) * pairs, cudaMemcpyHostToDevice, e.stream)));
    launch_group(e, L, g, pairs);
    return AK_OK;
}

// Runs one expert on the n columns that chose it, b.idx[start ..], in a pass of many columns (n_sel uses in the
// layer). ptrs[at] is its place in VRAM.
ak_status run_expert(const Q4Engine& e, const Layer& L, const uint8_t* const* ptrs, int at, int start, int n,
                     int n_sel) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const ExpertLayout o = expert_layout(L);
    k_gather_q8<<<n, 256, 0, s>>>(b.cq, b.cd, b.idx + start, b.xgq, b.xgd, kD);
    TRY(gemv_ind(e, L.e_gate.code, ptrs, at, 0, b.xgq, b.xgd, b.eg, kFf, kFf, kD, n));
    TRY(gemv_ind(e, L.e_up.code, ptrs, at, o.up, b.xgq, b.xgd, b.eu, kFf, kFf, kD, n));
    k_swiglu_expert<<<dim3(kFf / 256, n), 256, 0, s>>>(b.eg, b.eu, b.esq, b.esd, kFf);
    TRY(gemv_ind(e, L.e_down.code, ptrs, at, o.down, b.esq, b.esd, b.edn, kD, kD, kFf, n));
    k_scatter<<<n, 256, 0, s>>>(b.edn, b.idx + n_sel + start, b.ybuf);
    return AK_OK;
}

ak_status launch_router(const Q4Engine& e, const Layer& L, int T) {
    TRY(fgemv(e, L.router, e.b.cur, e.b.rlog, kNExp, T));
    k_router<<<T, 32, 0, e.stream>>>(e.b.rlog, e.b.ids, e.b.wts);
    return AK_OK;
}

// The end of a MoE layer: the sum of its experts and the combine (facts §3.3) into R.
void launch_moe_out(const Q4Engine& e, int T) {
    const Bufs& b = e.b;
    k_moe_reduce<<<dim3(kD / 256, T), 256, 0, e.stream>>>(b.ybuf, b.wts, b.sh, b.sg, b.blk);
    k_hc_post<<<dim3(kDH / 256, T), 256, 0, e.stream>>>(b.R, b.blk, b.inj);
}

ak_status launch_shared_expert(const Q4Engine& e, const Layer& L, int T) {
    const Bufs& b = e.b;
    TRY(fgemv(e, L.sh_gate_inp, b.cur, b.sg, 1, T));
    TRY(gemv(e, L.sh_gate, b.cq, b.cd, b.gs, kFf, T));
    TRY(gemv(e, L.sh_up, b.cq, b.cd, b.us, kFf, T));
    k_swiglu<<<dim3(kFf / 256, T), 256, 0, e.stream>>>(b.gs, b.us, b.swq, b.swd, kFf);
    return gemv(e, L.sh_down, b.swq, b.swd, b.sh, kD, T);
}

// MoE + shared expert (facts §3.9) with every expert on the GPU: VRAM slot cache (LFU with aging) + RAM tier +
// file-tier reads, all H2D copies on copy_stream with event sync before the experts' GEMVs. A pass of up to kMaxCols
// columns runs them in groups (expert_group), a prompt chunk one expert at a time through the GPU indirection table.
ak_status moe_block(Q4Engine& e, const Layer& L, int layer, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    cudaStream_t cs = e.copy_stream;
    ExpertManager& ex = e.ex;
    TRY(launch_router(e, L, T));
    TRY(ck(cudaMemcpyAsync(e.h_ids, b.ids, sizeof(int) * T * kNUsed, cudaMemcpyDeviceToHost, s)));
    TRY(ck(cudaEventRecord(e.ev_ids, s)));
    // Shared expert runs on GPU while the CPU groups router ids and schedules H2D expert copies.
    TRY(launch_shared_expert(e, L, T));
    TRY(ck(cudaEventSynchronize(e.ev_ids)));
    // The compute stream has passed the previous layer's stall events (they precede ev_ids on it).
    TRY(flush_stall(e));

    // Columns per expert, experts in ascending id order.
    std::array<int, kNExp> count{};
    for (int i = 0; i < T * kNUsed; ++i) {
        const int ex_id = e.h_ids[i];
        TRY(check_expert_id(ex_id));
        ++count[ex_id];
    }
    std::array<int, kNExp + 1> start{};
    for (int x = 0; x < kNExp; ++x) start[x + 1] = start[x] + count[x];
    const int n_sel = T * kNUsed;
    const bool grouped = T <= kMaxCols;
    if (!grouped) {
        std::array<int, kNExp> fill = {};
        for (int i = 0; i < n_sel; ++i) {
            const int ex_id = e.h_ids[i];
            const int at = start[ex_id] + fill[ex_id]++;
            e.h_idx[at] = i / kNUsed;  // column
            e.h_idx[n_sel + at] = i;   // slot in ybuf: column * 8 + k
        }
        TRY(ck(cudaMemcpyAsync(b.idx, e.h_idx, sizeof(int) * 2 * n_sel, cudaMemcpyHostToDevice, s)));
    }
    std::vector<int> used;
    used.reserve(kNExp);
    for (int x = 0; x < kNExp; ++x) {
        if (count[x]) used.push_back(x);
    }
    const uint64_t eb = layer_expert_bytes(L);
    const uint8_t** h_ptrs = e.h_wave_ptrs + static_cast<size_t>(layer) * kNExp;
    const uint8_t** d_ptrs = b.wave_ptrs + static_cast<size_t>(layer) * kNExp;

    if (ex.full_preload) {
        std::array<const uint8_t*, kNExp> weights{};
        for (size_t j = 0; j < used.size(); ++j) {
            const int x = used[j];
            weights[x] = h_ptrs[j] = ex.preload_ptr[ExpertManager::key(layer, x)];
            ++ex.uses[ExpertManager::key(layer, x)];
            count_uses(e, layer, TORSION_TIER_VRAM, static_cast<uint64_t>(count[x]));
        }
        if (grouped) {
            TRY(expert_group(e, L, T, 0, weights));
        } else {
            TRY(ck(cudaMemcpyAsync(d_ptrs, h_ptrs, sizeof(const uint8_t*) * used.size(), cudaMemcpyHostToDevice, s)));
            for (size_t j = 0; j < used.size(); ++j) {
                const int x = used[j];
                TRY(run_expert(e, L, d_ptrs, static_cast<int>(j), start[x], count[x], n_sel));
            }
        }
        launch_moe_out(e, T);
        return AK_OK;
    }

    const size_t wave_cap = static_cast<size_t>(ex.n_slots);
    std::vector<int> wave_slot;
    std::vector<uint8_t> wave_copied;
    wave_slot.reserve(wave_cap);
    wave_copied.reserve(wave_cap);
    // A slot is named an expert's (owner, slot_of) only once that expert's copy is enqueued, so a failed read or
    // copy leaves the slot empty, never stale. On an early return (an error) the guard also empties the slots this
    // wave filled, whose copies the compute stream never waited for (a later hit would not wait either), and on
    // any return no slot stays pinned.
    struct WaveGuard {
        ExpertManager& ex;
        const std::vector<int>& slots;
        const std::vector<uint8_t>& copied;
        bool done = false;
        ~WaveGuard() {
            for (size_t k = 0; k < slots.size(); ++k) {
                const int sl = slots[k];
                if (sl < 0) continue;
                ex.slot_pinned[sl] = 0;
                if (!done && copied[k]) ex.empty_slot(sl);
            }
        }
    } guard{ex, wave_slot, wave_copied};

    // Records a timing event on the compute stream for the stall measurement; returns its pool index.
    auto stall_mark = [&](int* at) -> ak_status {
        if (ex.stall_next >= static_cast<int>(ex.ev_stall.size())) {
            return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: stall event pool exhausted");
        }
        *at = ex.stall_next++;
        return ck(cudaEventRecord(ex.ev_stall[*at], s));
    };

    // Runs the hits (copied false) or the misses (true) of the wave starting at used[w0] as one group, if there are
    // any. Their slots may be overwritten once it has finished.
    int n_groups = 0;
    auto run_group = [&](size_t w0, bool copied) -> ak_status {
        std::array<const uint8_t*, kNExp> weights{};
        std::vector<int> slots;
        for (size_t k = 0; k < wave_slot.size(); ++k) {
            if (wave_slot[k] < 0 || (wave_copied[k] != 0) != copied) continue;
            weights[used[w0 + k]] = ex.slot_ptr(wave_slot[k]);
            slots.push_back(wave_slot[k]);
        }
        if (slots.empty()) return AK_OK;
        TRY(expert_group(e, L, T, n_groups++, weights));
        for (int sl : slots) TRY(ck(cudaEventRecord(ex.ev_slot_used[sl], s)));
        return AK_OK;
    };

    for (size_t w0 = 0; w0 < used.size(); w0 += wave_cap) {
        const size_t w1 = std::min(used.size(), w0 + wave_cap);
        const size_t wn = w1 - w0;
        wave_slot.assign(wn, -1);
        wave_copied.assign(wn, 0);

        // Pin experts in this wave that are already in VRAM so no miss in this wave evicts them.
        for (size_t k = 0; k < wn; ++k) {
            const int x = used[w0 + k];
            const int sl = ex.slot_of[ExpertManager::key(layer, x)];
            if (sl >= 0) {
                ex.slot_pinned[sl] = 1;
                wave_slot[k] = sl;
            }
        }
        const bool misses = std::find(wave_slot.begin(), wave_slot.end(), -1) != wave_slot.end();
        // In a pass of few columns the hits run now, while the host schedules the misses.
        if (grouped) TRY(run_group(w0, false));
        // Stall, part 1: from here until the wave's work reaches the compute stream, the stream idles once it has
        // finished the shared expert and the hits launched above (the host is scheduling misses and reading files).
        int gap0 = -1;
        if (!grouped || misses) TRY(stall_mark(&gap0));

        // Resolve hits and schedule misses on copy_stream.
        for (size_t k = 0; k < wn; ++k) {
            const int x = used[w0 + k];
            const size_t key = ExpertManager::key(layer, x);
            ex.touch(key, e.lfu_age);

            int sl = wave_slot[k];
            if (sl >= 0) {
                ex.slot_last[sl] = ex.lfu_tick;
                count_uses(e, layer, TORSION_TIER_VRAM, static_cast<uint64_t>(count[x]));
                h_ptrs[w0 + k] = ex.slot_ptr(sl);
                continue;
            }

            sl = ex.coldest_slot(UINT64_MAX);
            if (sl < 0) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: no unpinned VRAM expert slot");
            // The victim's weights are about to be overwritten: it is nobody's slot until the copy is enqueued.
            ex.empty_slot(sl);
            ex.slot_pinned[sl] = 1;
            wave_slot[k] = sl;

            uint8_t* dst = ex.vram_blob + static_cast<uint64_t>(sl) * ex.slot_stride;
            h_ptrs[w0 + k] = dst;
            // Do not overwrite this VRAM slot until the compute stream finishes any earlier read from it.
            TRY(ck(cudaStreamWaitEvent(cs, ex.ev_slot_used[sl], 0)));
            const uint8_t* ram = ex.ram.find(key);
            const int tier = ram ? TORSION_TIER_RAM : TORSION_TIER_FILE;
            if (ram && !ex.ram.ordinary(key)) {
                TRY(ck(cudaMemcpyAsync(dst, ram, eb, cudaMemcpyHostToDevice, cs)));
            } else {
                const int fi = ex.fstage_next;
                ex.fstage_next = (ex.fstage_next + 1) % kFileStage;
                TRY(ck(cudaEventSynchronize(ex.ev_fstage_done[fi])));
                if (ram) {
                    stage_ram(ex, key, eb, fi);
                } else {
                    TRY(read_expert(e.io, L, x, ex.h_fstage[fi]));
                }
                TRY(ck(cudaMemcpyAsync(dst, ex.h_fstage[fi], eb, cudaMemcpyHostToDevice, cs)));
                TRY(ck(cudaEventRecord(ex.ev_fstage_done[fi], cs)));
            }
            TRY(ck(cudaEventRecord(ex.ev_slot_ready[sl], cs)));
            // The copy is enqueued: the slot now holds expert x.
            ex.fill_slot(sl, layer, x);
            wave_copied[k] = 1;
            count_uses(e, layer, tier, static_cast<uint64_t>(count[x]));
            e.bytes_in[tier] += eb;
        }

        if (grouped) {
            if (misses) {  // stall, part 2 follows part 1 directly: the compute stream waits for every miss's copy
                for (size_t k = 0; k < wn; ++k) {
                    if (wave_copied[k]) TRY(ck(cudaStreamWaitEvent(s, ex.ev_slot_ready[wave_slot[k]], 0)));
                }
                int ready = -1;
                TRY(stall_mark(&ready));
                ex.stall_pairs.emplace_back(gap0, ready);
                TRY(run_group(w0, true));
            }
            for (int sl : wave_slot) ex.slot_pinned[sl] = 0;
            continue;
        }

        // Publish this wave's GPU indirection entries and execute expert GEMVs on compute stream.
        TRY(ck(cudaMemcpyAsync(d_ptrs + w0, h_ptrs + w0, sizeof(const uint8_t*) * wn, cudaMemcpyHostToDevice, s)));
        int gap1 = -1;
        TRY(stall_mark(&gap1));
        ex.stall_pairs.emplace_back(gap0, gap1);
        for (size_t k = 0; k < wn; ++k) {
            const int x = used[w0 + k];
            const int sl = wave_slot[k];
            if (wave_copied[k]) {  // stall, part 2: the compute stream waits for this expert's copy
                int w_a = -1, w_z = -1;
                TRY(stall_mark(&w_a));
                TRY(ck(cudaStreamWaitEvent(s, ex.ev_slot_ready[sl], 0)));
                TRY(stall_mark(&w_z));
                ex.stall_pairs.emplace_back(w_a, w_z);
            }
            TRY(run_expert(e, L, d_ptrs, static_cast<int>(w0 + k), start[x], count[x], n_sel));
            TRY(ck(cudaEventRecord(ex.ev_slot_used[sl], s)));
        }
        for (int sl : wave_slot) ex.slot_pinned[sl] = 0;
    }
    guard.done = true;
    launch_moe_out(e, T);
    return AK_OK;
}

// ---- The hybrid pass (qwen4exp_hybrid.cuh): up to kMaxCols columns, experts missing in VRAM computed on the CPU

// Predicts the experts of the layers after `layer` from R as it is now (qwen4exp_lookahead.cuh).
void launch_prediction(Q4Engine& e, const HybridPass& hp, int layer) {
    const int n = std::min(e.look.layers, e.m.cfg.n_layers - 1 - layer);
    if (n <= 0) return;
    PredictionTargets targets{};
    for (int d = 0; d < n; ++d) {
        const Layer& to = e.m.layers[layer + 1 + d];
        targets.at[d] = {fp(to.hc_ffn_norm), fp(to.router), e.look.h + d};
    }
    k_predict<<<dim3(kPredictBlocks, n), 256, 0, e.stream>>>(e.b.R, targets, e.look.experts, e.b.rlog, e.b.predicted,
                                                             hp.first + static_cast<uint64_t>(layer));
}

// The launches of a hybrid MoE layer. Its kernels, like all others of a hybrid pass, are loaded by load_kernels.
ak_status launch_moe_hybrid(Q4Engine& e, const Layer& L, const HybridPass& hp, int layer) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    Handoff* h = e.hy.h;
    const int pairs = hp.T * kNUsed;
    const uint64_t number = hp.first + static_cast<uint64_t>(layer);
    ExpertGroup g;
    TRY(expert_group_of(L, &g));
    const bool one = hp.T == 1;
    if (one) {
        TRY(fgemv(e, L.router, b.cur, b.rlog, kNExp, 1));
        k_router_post<<<1, 256, 0, s>>>(b.rlog, b.ids, b.wts, b.cq, b.cd, h, number);
    } else {
        TRY(launch_router(e, L, hp.T));
        k_hand_post<<<1, 256, 0, s>>>(b.ids, b.cq, b.cd, h, hp.T, number);
    }
    // One column runs the shared expert along with the others, after wait A: 5 launches less.
    FusedExperts f;
    const bool fused = one && fused_experts_of(L, &f);
    if (!fused) TRY(launch_shared_expert(e, L, hp.T));
    k_hand_table<<<1, kMaxPairs, 0, s>>>(h, b.pair_ptrs, pairs, number, hp.first, b.hand_idle);
    if (fused) {
        launch_fused_experts(e, L, f);
    } else {
        launch_group(e, L, g, pairs);
    }
    if (hp.predicts) launch_prediction(e, hp, layer);
    if (one) {
        k_hand_finish<<<kD / 256, 256, 0, s>>>(h, b.pair_ptrs, b.ybuf, b.wts, b.sh, b.sg, b.inj, b.R, number, hp.first,
                                               b.hand_idle);
        return AK_OK;
    }
    k_hand_wait<<<1, 1, 0, s>>>(h, number, hp.first, b.hand_idle);
    k_hand_fetch<<<dim3(kD / 256, pairs), 256, 0, s>>>(h, b.pair_ptrs, b.ybuf);
    launch_moe_out(e, hp.T);
    return AK_OK;
}

// §3.6: Asks the host for the 16 n-gram rows of each token, shard 2's, once per row. The rows of an earlier pass have
// left h_ple_raw: they were uploaded ahead of a layer the host has since heard from.
ak_status submit_ple_rows(Q4Engine& e, const int32_t* tokens, int T, int pos0) {
    auto tok_at = [&](int rank) -> int32_t {
        if (rank < 0) return -1;
        if (rank < pos0) return e.seq_tokens[static_cast<size_t>(rank)];
        return tokens[rank - pos0];
    };
    e.ple_repeats.clear();
    e.rows_under_way = 0;
    std::unordered_map<int32_t, size_t> seen;
    seen.reserve(static_cast<size_t>(T) * kPleHeads);
    const uint64_t rb = e.m.ple_row_bytes;
    for (int c = 0; c < T; ++c) {
        const int rank = pos0 + c;
        int32_t rows[kPleHeads];
        torsion::ple_rows_for(e.m.cfg.ple, tok_at(rank), tok_at(rank - 1), tok_at(rank - 2), rows);
        for (int h = 0; h < kPleHeads; ++h) {
            const size_t to = static_cast<size_t>(c) * kPleHeads + h;
            const auto [it, first] = seen.emplace(rows[h], to);
            if (!first) {
                e.ple_repeats.emplace_back(to, it->second);
                continue;
            }
            const uint64_t row = static_cast<uint64_t>(rows[h]);
            TRY(e.reads.submit(e.m.ple_file, e.m.ple_offset + row * rb, rb, e.h_ple_raw + to * rb, row));
            ++e.rows_under_way;
        }
    }
    return AK_OK;
}

// Waits for the rows and queues their copy to the GPU. The layers launched so far run meanwhile, and are served: their
// waits for the host give up after 1 s, and a read may take longer. That is also why nothing that needs the rows is
// launched before they are here.
ak_status upload_ple_rows(Q4Engine& e, HybridPass& hp, int T) {
    while (e.rows_under_way > 0) {
        TRY(serve(e, hp, kMaxLead));
        TRY(take_reads(e, hp.served < hp.launched ? 0 : 100));
    }
    const uint64_t rb = e.m.ple_row_bytes;
    for (const auto& [to, from] : e.ple_repeats) std::memcpy(e.h_ple_raw + to * rb, e.h_ple_raw + from * rb, rb);
    const Away away(e);
    return ck(cudaMemcpyAsync(e.b.ple_raw, e.h_ple_raw, static_cast<size_t>(T) * kPleHeads * rb, cudaMemcpyHostToDevice,
                              e.stream));
}

// §3.6: Per-layer n-gram embedding injection before layer 1's hc_attn mix.
ak_status ple_block(const Q4Engine& e, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    if (e.m.ple_code == akd::kQtIQ4_NL) {
        k_ple_dequant<akd::kQtIQ4_NL><<<dim3(kPleHeads, T), kPleHeadDim, 0, s>>>(b.ple_raw, e.m.ple_row_bytes, b.ple_e);
    } else {
        k_ple_dequant<akd::kQtQ8_0><<<dim3(kPleHeads, T), kPleHeadDim, 0, s>>>(b.ple_raw, e.m.ple_row_bytes, b.ple_e);
    }
    TRY(fgemv(e, e.m.ple_key, b.ple_e, b.g, kDH, T));
    TRY(fgemv(e, e.m.ple_value, b.ple_e, b.ple_val, kD, T));
    k_ple_gate_norm<<<dim3(kHc, T), 256, 0, s>>>(b.g, b.ple_val, b.R, fp(e.m.ple_norm_key), fp(e.m.ple_norm_query),
                                                 fp(e.m.ple_norm_conv), b.ple_gv, b.ple_nv, e.m.cfg.eps,
                                                 1.0f / std::sqrt(static_cast<float>(kD)));
    k_ple_conv_add<<<kDH / 128, 128, 0, s>>>(b.ple_nv, b.ple_gv, b.ple_conv_state,
                                             reinterpret_cast<const __half*>(e.m.ple_conv1d.w), b.R, T);
    return AK_OK;
}

// TODO(M6): commit/rollback hooks for the PLE state, unused and untested while the engine is greedy-only (ruling
// M3-R4). Not a working rollback yet.
[[maybe_unused]] ak_status ple_snapshot_state(const Q4Engine& e, float* dst_conv) {
    return ck(cudaMemcpyAsync(dst_conv, e.b.ple_conv_state, sizeof(float) * kPleHist * kDH, cudaMemcpyDeviceToDevice,
                              e.stream));
}

[[maybe_unused]] ak_status ple_restore_state(Q4Engine& e, const float* src_conv, int new_p) {
    if (new_p >= 0 && static_cast<size_t>(new_p) <= e.seq_tokens.size()) e.seq_tokens.resize(static_cast<size_t>(new_p));
    return ck(cudaMemcpyAsync(e.b.ple_conv_state, src_conv, sizeof(float) * kPleHist * kDH, cudaMemcpyDeviceToDevice,
                              e.stream));
}

// TODO(M6): rollback/truncate hook for the QSA indexer caches (ruling M3-R4), unused and untested. Raw and pooled
// keys are indexed by position / block id, so truncating to new_p is meant to discard positions >= new_p; for now it
// only moves e.p (a pooled block that new_p splits is not rebuilt). Not a working rollback yet.
[[maybe_unused]] void qsa_truncate_state(Q4Engine& e, int new_p) {
    if (new_p >= 0 && new_p <= e.p) e.p = new_p;
}

// T columns at positions pos0.. through the trunk; the output head on the last `n_out` columns (logits[0..n_out)).
// may_wait: a narrow pass may be a hybrid one, whose waits for the host have a limit.
ak_status pass(Q4Engine& e, const int32_t* tokens, int T, int pos0, int n_out, bool may_wait = true) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const bool hybrid = may_wait && e.hy.on && T <= kMaxCols;
    if (hybrid) {
        e.hy.pool->begin();
    } else {
        // moe_block orders its copies after earlier reads of a slot by ev_slot_used, which hybrid passes do not record.
        // It need not know of theirs: within a call only the last pass can be narrow (or all are), and both a call and
        // a prompt's first try (q_prefill) end with the compute stream empty.
        TRY(finish_promotions(e, true));
    }
    // §3.1: token_embd rows (pinned host) -> four streams.
    const uint64_t erb = e.m.embd_row_bytes;
    for (int c = 0; c < T; ++c) std::memcpy(e.h_rows + static_cast<size_t>(c) * erb, e.embd.row(tokens[c]), erb);
    TRY(ck(cudaMemcpyAsync(b.rows, e.h_rows, static_cast<size_t>(T) * erb, cudaMemcpyHostToDevice, s)));
    TRY(submit_ple_rows(e, tokens, T, pos0));
    if (e.m.embd_code == akd::kQtQ5_K) {
        k_embed<akd::kQtQ5_K><<<T, 256, 0, s>>>(b.rows, erb, b.R);
    } else {
        k_embed<akd::kQtQ6_K><<<T, 256, 0, s>>>(b.rows, erb, b.R);
    }
    HybridPass hp;
    std::optional<Running> running;
    if (hybrid) {
        hp = begin_hybrid(e, T);
        running.emplace(e, hp);
    }
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (l == e.m.cfg.ple_layer) {
            TRY(upload_ple_rows(e, hp, T));
            const Away away(e);
            TRY(ple_block(e, T));
        }
        const Layer& L = e.m.layers[l];
        {
            const Away away(e);
            TRY(hc_mix(e, b.R, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up, false, T));
            if (L.linear) {
                TRY(gdn_block(e, L, T));
            } else {
                TRY(attn_block(e, L, T, pos0));
            }
            k_hc_post<<<dim3(kDH / 256, T), 256, 0, s>>>(b.R, b.blk, b.inj);
            TRY(hc_mix(e, b.R, L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up, false, T));
        }
        if (hybrid) {
            TRY(serve(e, hp, kMaxLead));  // here too, so that a posted layer does not wait for a whole one's launches
            // Before its launches: the GPU may post the layer, and wait, while one of them blocks.
            hp.launched = l + 1;
            if (hp.predicts && l + 1 < e.m.cfg.n_layers) ++e.look.runs;
            {
                const Away away(e);
                TRY(launch_moe_hybrid(e, L, hp, l));
            }
            if (l % kFlushLayers == 0) {
                TRY(flush(e, s));
                hp.flushed = hp.launched;
            }
            TRY(serve(e, hp, kMaxLead));
        } else {
            TRY(moe_block(e, L, l, T));
        }
    }
    TRY(ck(cudaGetLastError()));
    if (n_out > 0) {  // §3.5: output head mixer, LM head, argmax
        const Away away(e);
        const float* Rl = b.R + static_cast<size_t>(T - n_out) * kDH;
        TRY(hc_mix(e, Rl, e.m.out_hc_norm, e.m.out_hc_down, e.m.out_hc_up, true, n_out));
        TRY(gemv(e, e.m.output, b.cq, b.cd, b.logits, e.m.cfg.vocab, n_out));
        k_argmax<<<dim3((e.m.cfg.vocab + 4095) / 4096, n_out), 256, 0, s>>>(b.logits, e.m.cfg.vocab, b.best);
        k_argmax_final<<<1, 32, 0, s>>>(b.best, b.arg, n_out);
    }
    TRY(ck(cudaGetLastError()));
    return hybrid ? serve(e, hp, 0) : AK_OK;
}

// Loads the kernels a hybrid pass can launch; codes: the formats of the dense matrices. CUDA loads a kernel when it is
// first used, and that may wait for the GPU to be idle (NVIDIA's "Lazy Loading" guide). While a kernel waits for the
// host, the GPU never is: the host would sit in the launch until the wait is given up.
ak_status load_kernels(const Q4Engine& e, const std::set<int>& codes) {
    std::vector<const void*> kernels = {
        e.m.embd_code == akd::kQtQ5_K ? kernel_of(k_embed<akd::kQtQ5_K>) : kernel_of(k_embed<akd::kQtQ6_K>),
        // PLE
        e.m.ple_code == akd::kQtIQ4_NL ? kernel_of(k_ple_dequant<akd::kQtIQ4_NL>)
                                       : kernel_of(k_ple_dequant<akd::kQtQ8_0>),
        kernel_of(k_ple_gate_norm), kernel_of(k_ple_conv_add),
        // Hyper-connections
        kernel_of(k_hc_norm), kernel_of(k_hc_lo), kernel_of(k_hc_pre<false>), kernel_of(k_hc_pre<true>),
        kernel_of(k_hc_post), kernel_of(k_hc_up_pre<false>), kernel_of(k_hc_up_pre<true>),
        // GDN
        kernel_of(k_gdn_conv), kernel_of(k_gdn), kernel_of(k_gdn_gated_norm),
        // Attention, dense and sparse
        kernel_of(k_idx_store_raw), kernel_of(k_idx_pool), kernel_of(k_attn_prep), kernel_of(k_attn),
        kernel_of(k_idx_q_prep), kernel_of(k_idx_score), kernel_of(k_idx_topk), kernel_of(k_attn_sparse),
        kernel_of(k_quant),
        // MoE and handoff
        kernel_of(k_router), kernel_of(k_swiglu), kernel_of(k_swiglu_expert_group), kernel_of(k_moe_reduce),
        kernel_of(k_router_post), kernel_of(k_hand_finish),
        kernel_of(k_hand_post), kernel_of(k_hand_table), kernel_of(k_hand_wait), kernel_of(k_hand_fetch),
        kernel_of(k_predict),
        // Output
        kernel_of(k_argmax), kernel_of(k_argmax_final),
    };
    for (const int code : codes) {
        for (const int nc : {1, e.gemv_nc}) {
            if (const auto* t = ll_fns(code)) kernels.push_back((*t)[nc - 1].kernel);
            if (const auto* t = f_fns(code)) kernels.push_back((*t)[nc - 1].kernel);
        }
    }
    for (const Layer& L : e.m.layers) {
        ExpertGroup g;
        TRY(expert_group_of(L, &g));
        for (const Launcher<GroupFn>& f : {g.gate_up, g.up, g.down}) {
            if (f.kernel) kernels.push_back(f.kernel);
        }
        FusedExperts f;
        if (fused_experts_of(L, &f)) {
            kernels.insert(kernels.end(), {f.in.kernel, kernel_of(k_experts_act), f.down.kernel});
        }
    }
    for (const void* k : kernels) {
        cudaFuncAttributes unused;  // asking for them loads the kernel
        TRY(ck(cudaFuncGetAttributes(&unused, k)));
    }
    return AK_OK;
}

// Sets how far the lookahead goes, unless every expert has a place in RAM or there is no RAM tier to read into: then it
// stays off. After load_ram_tier.
void set_lookahead(Q4Engine& e, int layers, int experts) {
    const bool f32 = std::all_of(e.m.layers.begin(), e.m.layers.end(),
                                 [](const Layer& L) { return L.router.code == akd::kQtF32; });
    if (!e.look.h || !f32 || !e.ex.ram.can_read_ahead()) return;
    e.look.layers = layers;
    e.look.experts = experts;
}

// After the last pass of a call: waits for the GPU and checks that it waited for nothing in vain. Background copies may
// go on.
ak_status finish_passes(Q4Engine& e) {
    TRY(ck(cudaStreamSynchronize(e.stream)));
    if (gave_up(e)) return fail_gave_up(e);
    return flush_stall(e);
}

// How often the experts were used, which must not depend on whether a prompt took a second try.
struct UseCounts {
    explicit UseCounts(const Q4Engine& e) : layer_hits(e.layer_hits), uses(e.ex.uses), cpu_uses(e.hy.cpu_uses) {
        std::copy(std::begin(e.hits), std::end(e.hits), hits);
    }
    // Allocates nothing.
    void put_back(Q4Engine& e) const {
        std::copy(std::begin(hits), std::end(hits), e.hits);
        std::copy(layer_hits.begin(), layer_hits.end(), e.layer_hits.begin());
        std::copy(uses.begin(), uses.end(), e.ex.uses.begin());
        e.hy.cpu_uses = cpu_uses;
    }

private:
    uint64_t hits[3];
    std::vector<uint64_t> layer_hits, uses;
    uint64_t cpu_uses;
};

ak_status reset_state(Q4Engine& e) {
    for (const Layer& L : e.m.layers) {
        if (!L.linear) continue;
        TRY(ck(cudaMemsetAsync(L.conv_state, 0, sizeof(float) * 3 * kConvC, e.stream)));
        TRY(ck(cudaMemsetAsync(L.gdn_state, 0, sizeof(float) * kHv * kDk * kDk, e.stream)));
    }
    TRY(ck(cudaMemsetAsync(e.b.ple_conv_state, 0, sizeof(float) * kPleHist * kDH, e.stream)));
    e.seq_tokens.clear();
    return AK_OK;
}

// ------------------------------------------------------------------------------------------------
// Engine ABI
// ------------------------------------------------------------------------------------------------

struct Plan {
    Header h;
    Model m;
    WeightPlan wp;
    uint64_t buffers = 0;
    uint64_t total = 0;
};

torsion_status plan(const char* gguf, int32_t max_seq, const std::array<int32_t, kTCount>& t,
                    const torsion_placement* placement, Plan* pl) {
    if (max_seq < kMaxCols) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: max_seq %d is below %d", max_seq, kMaxCols);
    TRY(parse_all(gguf, placement, &pl->h));
    TRY(describe(pl->h, &pl->m, &pl->wp));
    pl->buffers = buffer_bytes(pl->m, std::max<int>(t[kTPfCols], kMaxCols), max_seq);
    pl->total = pl->wp.bytes + pl->buffers + kReserve;
    return TORSION_OK;
}

torsion_status q_vram_bytes(const char* gguf, int32_t max_seq, const int32_t* tunables,
                            const torsion_placement* placement, uint64_t* out) {
    return torsion_guard([&]() -> torsion_status {
        if (!gguf || !out) return torsion_fail(TORSION_ERR_INVALID, "vram_bytes: NULL argument");
        *out = 0;
        std::array<int32_t, kTCount> t{};
        TRY(read_tunables(tunables, &t));
        Plan pl;
        TRY(plan(gguf, max_seq, t, placement, &pl));
        *out = pl.total;
        return TORSION_OK;
    });
}

torsion_status init_device(int* dev, size_t* free_b, size_t* total_b) {
    int n = 0;
    const cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess || n < 1) {
        cudaGetLastError();
        return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: no CUDA device (%s)",
                            err != cudaSuccess ? cudaGetErrorString(err) : "none found");
    }
    *dev = 0;
    if (ck(cudaSetDevice(*dev)) != AK_OK || ck(cudaFree(nullptr)) != AK_OK) return TORSION_ERR_DEVICE;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, *dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, *dev);
    if (major * 10 + minor < 80) {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: needs compute capability 8.0 or newer; device %d is %d.%d",
                            *dev, major, minor);
    }
    return ck(cudaMemGetInfo(free_b, total_b)) == AK_OK ? TORSION_OK : TORSION_ERR_DEVICE;
}

// Checks that the device code was built with --use_fast_math (CMake's per-source flag); without it the arithmetic is
// not llama.cpp's.
torsion_status check_fast_math(cudaStream_t s) {
    int* d = nullptr;
    int ok = 0;
    if (ck(cudaMalloc(&d, sizeof(int))) != AK_OK) return TORSION_ERR_DEVICE;
    k_fast_math_probe<<<1, 1, 0, s>>>(d);
    ak_status st = ck(cudaGetLastError());
    if (st == AK_OK) st = ck(cudaMemcpyAsync(&ok, d, sizeof(int), cudaMemcpyDeviceToHost, s));
    if (st == AK_OK) st = ck(cudaStreamSynchronize(s));
    cudaFree(d);
    if (st != AK_OK) return st;
    if (!ok) return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: the plugin was built without --use_fast_math");
    return TORSION_OK;
}

// Sets what a live engine can change between calls. Allocates only if the number of CPU threads changes.
void apply_tunables(Q4Engine& e, const std::array<int32_t, kTCount>& t) {
    e.tunables.assign(t.begin(), t.end());
    e.lfu_age = t[kTLfuAge];
    Hybrid& hy = e.hy;
    if (!hy.h) return;
    const int threads = t[kTCpuThreads] > 0 ? t[kTCpuThreads]
                                            : std::min(kCpuThreadsDefault, torsion::cpu::physical_core_count());
    if (threads != hy.threads) {
        hy.pool.reset(new torsion::cpu::ExpertPool(threads));
        hy.threads = threads;
    }
    hy.on = t[kTExpertCompute] != 0;
    hy.scatter = t[kTExpertCompute] == 2;
    hy.promote_max = t[kTPromoteMax];
    set_lookahead(e, t[kTLookahead], kNUsed + t[kTLookaheadExtra]);
}

torsion_status create_impl(const char* gguf, int32_t max_seq, const int32_t* tunables,
                           const torsion_placement* placement, const torsion_host_io* io, torsion_engine** out,
                           torsion_model_info* info) {
    std::array<int32_t, kTCount> t{};
    TRY(read_tunables(tunables, &t));
    if (!io || !io->read_at || !io->submit || !io->poll || !io->cancel) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: create needs the host I/O (it reads the model through it)");
    }
    if (!placement || placement->n_files < 1) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: create needs a placement naming every shard");
    }
    std::unique_ptr<Plan> pl(new Plan());
    TRY(plan(gguf, max_seq, t, placement, pl.get()));
    if (pl->m.ple_file < 0) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: per_layer_token_embd.weight is missing (shard 2 required)");
    }
    TRY(check_inside(pl->h));
    int dev = 0;
    size_t free_b = 0, total_b = 0;
    TRY(check_reserve());
    TRY(init_device(&dev, &free_b, &total_b));
    TRY(check_reserve());
    if (pl->total > free_b) {
        return torsion_fail(TORSION_ERR_OOM,
                            "qwen4exp: needs %.0f MiB of VRAM (dense weights %.0f MiB, buffers and caches %.0f MiB for "
                            "max_seq %d and pf_cols %d), but only %.0f MiB of %.0f MiB are free",
                            pl->total / kMiB, pl->wp.bytes / kMiB, pl->buffers / kMiB, max_seq, t[kTPfCols],
                            free_b / kMiB, total_b / kMiB);
    }
    std::unique_ptr<Q4Engine, void (*)(Q4Engine*)> e(new Q4Engine(), destroy_engine);
    e->m = pl->m;
    e->io = *io;
    e->reads.open(*io, kReadLimit);
    e->dev = dev;
    e->max_seq = max_seq;
    e->pf_cols = t[kTPfCols];
    e->gemv_nc = t[kTGemvCols];
    e->tc = std::max(e->pf_cols, kMaxCols);
    e->vram = pl->total;
    e->layer_hits.assign(static_cast<size_t>(e->m.cfg.n_layers) * 3, 0);
    TRY(ck(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking)));
    TRY(ck(cudaStreamCreateWithFlags(&e->copy_stream, cudaStreamNonBlocking)));
    TRY(ck(cudaEventCreateWithFlags(&e->ev_ids, cudaEventDisableTiming)));
    TRY(check_fast_math(e->stream));
    // Weights: Mats point into the blob (describe fills their offsets directly into e->m).
    TRY(alloc_vram(pl->wp.bytes, &e->wblob, t[kTRefuseVram] == 1));
    WeightPlan wp;
    TRY(describe(pl->h, &e->m, &wp));
    TRY(load_weights(e.get(), wp));
    std::set<int> codes;
    auto bind = [&](Mat& mm) {
        mm.w = e->wblob + mm.off;
        codes.insert(mm.code);
    };
    for (Layer& L : e->m.layers) {
        for (Mat* mm : {&L.hc_attn_norm, &L.hc_attn_di, &L.hc_attn_up, &L.hc_ffn_norm, &L.hc_ffn_di, &L.hc_ffn_up,
                        &L.qkvz, &L.ba, &L.conv_w, &L.dt_bias, &L.ssm_a, &L.ssm_norm, &L.ssm_out, &L.q, &L.k, &L.v,
                        &L.o, &L.q_norm, &L.k_norm, &L.idx_q_proj, &L.idx_k_proj, &L.idx_q_norm, &L.idx_k_norm,
                        &L.router, &L.sh_gate_inp, &L.sh_gate, &L.sh_up, &L.sh_down}) {
            if (mm->code >= 0) bind(*mm);
        }
    }
    for (Mat* mm : {&e->m.ple_key, &e->m.ple_value, &e->m.ple_norm_key, &e->m.ple_norm_query, &e->m.ple_norm_conv,
                    &e->m.ple_conv1d, &e->m.out_hc_norm, &e->m.out_hc_down, &e->m.out_hc_up, &e->m.output}) {
        bind(*mm);
    }
    // Buffers, caches, states.
    const uint64_t bb = buffer_bytes(e->m, e->tc, max_seq);
    TRY(alloc_vram(bb, &e->arena, t[kTRefuseVram] == 2));
    Arena a{e->arena, 0};
    carve(a, e->m, e->tc, max_seq, &e->b, &e->m.layers);
    TRY(ck(cudaMemsetAsync(e->b.best, 0, sizeof(unsigned long long) * kMaxCols, e->stream)));
    // Pinned host memory + expert tiers.
    TRY(load_embd(e.get()));
    e->eset = expert_set_bytes(e->m);
    void* q = nullptr;
    TRY(pin(static_cast<uint64_t>(e->tc) * e->m.embd_row_bytes, "embedding rows", &q));
    e->h_rows = static_cast<uint8_t*>(q);
    TRY(pin(static_cast<uint64_t>(e->tc) * kPleHeads * e->m.ple_row_bytes, "PLE rows", &q));
    e->h_ple_raw = static_cast<uint8_t*>(q);
    TRY(pin(sizeof(int) * e->tc * kNUsed, "router ids", &q));
    e->h_ids = static_cast<int*>(q);
    TRY(pin(sizeof(int) * e->tc * kNUsed * 2, "expert columns", &q));
    e->h_idx = static_cast<int*>(q);
    TRY(pin(sizeof(const uint8_t*) * e->m.cfg.n_layers * kNExp, "expert indirection table", &q));
    e->h_wave_ptrs = static_cast<const uint8_t**>(q);
    TRY(pin(sizeof(const uint8_t*) * kMaxGroups * kMaxPairs, "expert pair tables", &q));
    e->h_pair_ptrs = static_cast<const uint8_t**>(q);
    TRY(init_experts(e->ex, e->m, e->io, placement, e->eset, e->copy_stream, free_b, total_b,
                     t[kTRefuseVram] == 3));
    e->vram = pl->total + e->ex.vram_bytes;
    if (t[kTExpertCompute] != 0 && !e->ex.full_preload) {  // a full preload misses nothing
        TRY(pin(sizeof(Handoff), "the experts' handoff", &q));
        std::memset(q, 0, sizeof(Handoff));
        e->hy.h = static_cast<Handoff*>(q);
        e->hy.stand_in.reset(new torsion::cpu::StandIn(kPatience, [engine = e.get()] { serve_instead(*engine); }));
        TRY(ck(cudaMemsetAsync(e->b.hand_idle, 0, sizeof(unsigned long long) * 2, e->stream)));
        TRY(pin(sizeof(Prediction) * kMaxLookahead, "the lookahead's predictions", &q));
        std::memset(q, 0, sizeof(Prediction) * kMaxLookahead);
        e->look.h = static_cast<Prediction*>(q);
        TRY(ck(cudaMemsetAsync(e->b.predicted, 0, sizeof(int) * kMaxLookahead, e->stream)));
        TRY(load_kernels(*e, codes));
    }
    apply_tunables(*e, t);
    TRY(ck(cudaStreamSynchronize(e->stream)));
    // Last, so that it takes what is left and not what the others need.
    auto mib = [&](int tunable) { return static_cast<uint64_t>(t[tunable]) << 20; };
    TRY(load_ram_tier(e->ex, e->m, e->io, *placement, {mib(kTRamMargin), mib(kTRamAvailable), mib(kTPinLimit)}));
    apply_tunables(*e, t);  // again: the lookahead depends on the RAM tier. Allocates nothing now
    info->vocab = e->m.cfg.vocab;
    info->n_layers = e->m.cfg.n_layers;
    info->d_model = kD;
    info->max_seq = max_seq;
    info->has_mtp = 0;  // ruling M3-R4: greedy only
    info->max_cols = kMaxCols;
    info->n_snapshot_slots = 0;
    info->vram_bytes = e->vram;
    *out = reinterpret_cast<torsion_engine*>(e.release());
    return TORSION_OK;
}

torsion_status q_create(const char* gguf, int32_t max_seq, const int32_t* tunables, const torsion_placement* placement,
                        const torsion_host_io* io, torsion_engine** out, torsion_model_info* info) {
    return torsion_guard([&]() -> torsion_status {
        if (!gguf || !out || !info) return torsion_fail(TORSION_ERR_INVALID, "create: NULL argument");
        *out = nullptr;
        bool expect = false;
        if (!g_live.compare_exchange_strong(expect, true)) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: one instance per process; destroy the live one first");
        }
        // Released unless create succeeds, also when create_impl throws (torsion_guard catches it above us).
        struct Release {
            bool keep = false;
            ~Release() {
                if (!keep) g_live = false;
            }
        } release;
        const torsion_status st = create_impl(gguf, max_seq, tunables, placement, io, out, info);
        release.keep = st == TORSION_OK;
        return st;
    });
}

void q_destroy(torsion_engine* e) {
    if (!e) return;
    destroy_engine(E(e));
    g_live = false;
}

torsion_status use_device(const Q4Engine& e) {
    if (e.stuck) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the GPU did not finish an earlier call");
    const cudaError_t err = cudaSetDevice(e.dev);
    if (err != cudaSuccess) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: cudaSetDevice: %s", cudaGetErrorString(err));
    return TORSION_OK;
}

torsion_status check_tokens(const Q4Engine& e, const int32_t* tokens, int32_t n, const char* fn) {
    for (int32_t i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= e.m.cfg.vocab) {
            return torsion_fail(TORSION_ERR_INVALID, "%s: token %d at %d outside the vocabulary", fn, tokens[i], i);
        }
    }
    return TORSION_OK;
}

torsion_status q_prefill(torsion_engine* eng, const int32_t* tokens, int32_t n, int32_t start, const torsion_snap*,
                         int32_t n_snaps, int32_t* first, float* last_logits) {
    return torsion_guard([&]() -> torsion_status {
        if (!eng || !tokens || !first) return torsion_fail(TORSION_ERR_INVALID, "prefill: NULL argument");
        Q4Engine& e = *E(eng);
        if (n < 1 || n > e.max_seq) return torsion_fail(TORSION_ERR_INVALID, "prefill: n %d outside 1..%d", n, e.max_seq);
        if (start < 0 || start >= n) {
            return torsion_fail(TORSION_ERR_INVALID, "prefill: start %d outside 0..%d", start, n - 1);
        }
        if (n_snaps != 0) return torsion_fail(TORSION_ERR_INVALID, "prefill: qwen4exp has no snapshot slots");
        TRY(check_tokens(e, tokens, n, "prefill"));
        // Without snapshot slots the only position to continue from is the committed end.
        if (start > 0) {
            if (!e.ready) return torsion_fail(TORSION_ERR_INVALID, "prefill: start %d but no sequence is loaded", start);
            if (start != e.p) {
                return torsion_fail(TORSION_ERR_INVALID, "prefill: start %d but the engine holds %d tokens", start, e.p);
            }
            if (!std::equal(tokens, tokens + start, e.seq_tokens.begin())) {
                return torsion_fail(TORSION_ERR_INVALID,
                                    "prefill: tokens [0, %d) differ from the sequence the engine holds", start);
            }
        }
        TRY(use_device(e));
        e.ready = false;
        int32_t f0 = 0;
        const UseCounts before(e);
        Call call(e);
        auto read = [&](bool may_wait) -> ak_status {
            if (start == 0) {
                e.p = 0;
                TRY(reset_state(e));
            } else {
                e.seq_tokens.resize(static_cast<size_t>(start));
            }
            for (int c0 = start; c0 < n; c0 += e.pf_cols) {
                const int T = std::min(e.pf_cols, n - c0);
                TRY(pass(e, tokens + c0, T, c0, c0 + T == n ? 1 : 0, may_wait));
                e.seq_tokens.insert(e.seq_tokens.end(), tokens + c0, tokens + c0 + T);
            }
            TRY(ck(cudaMemcpyAsync(&f0, e.b.arg, sizeof(int32_t), cudaMemcpyDeviceToHost, e.stream)));
            if (last_logits) {
                TRY(ck(cudaMemcpyAsync(last_logits, e.b.logits, sizeof(float) * e.m.cfg.vocab, cudaMemcpyDeviceToHost,
                                       e.stream)));
            }
            return finish_passes(e);
        };
        ak_status st = read(true);
        // The narrow pass that reads a short prompt, or the end of a long one, gave up: most likely the drive needs more
        // than 1 s for the experts of a layer. It would need that every time, so read the whole prompt once more by
        // copying the experts to VRAM, where no wait has a limit. How long the caller waits is then up to the drive. Only
        // from position 0: a prompt that goes on has overwritten the state it began with.
        if (st != AK_OK && start == 0 && call.start_over()) {
            before.put_back(e);
            st = read(false);
        }
        if (st != AK_OK) return st;
        call.ok = true;
        e.p = n;
        e.ready = true;
        *first = f0;
        return TORSION_OK;
    });
}

torsion_status q_forward(torsion_engine* eng, const int32_t* tokens, int32_t n, int32_t pos, int32_t* argmax) {
    return torsion_guard([&]() -> torsion_status {
        if (!eng || !tokens || !argmax) return torsion_fail(TORSION_ERR_INVALID, "forward: NULL argument");
        Q4Engine& e = *E(eng);
        if (!e.ready) return torsion_fail(TORSION_ERR_INVALID, "forward: no sequence (call prefill)");
        if (n < 1 || n > kMaxCols) return torsion_fail(TORSION_ERR_INVALID, "forward: n %d outside 1..%d", n, kMaxCols);
        if (pos != e.p) {
            return torsion_fail(TORSION_ERR_INVALID, "forward: pos %d is not the committed end %d", pos, e.p);
        }
        if (pos + n > e.max_seq) {
            return torsion_fail(TORSION_ERR_INVALID, "forward: pos %d + n %d exceeds max_seq %d", pos, n, e.max_seq);
        }
        TRY(check_tokens(e, tokens, n, "forward"));
        TRY(use_device(e));
        e.ready = false;
        Call call(e);
        e.seq_tokens.resize(static_cast<size_t>(pos));
        ak_status st = pass(e, tokens, n, pos, n);
        if (st == AK_OK) st = ck(cudaMemcpyAsync(argmax, e.b.arg, sizeof(int32_t) * n, cudaMemcpyDeviceToHost, e.stream));
        if (st == AK_OK) st = finish_passes(e);
        if (st != AK_OK) return st;
        call.ok = true;
        e.seq_tokens.insert(e.seq_tokens.end(), tokens, tokens + n);
        e.p += n;
        e.ready = true;
        return TORSION_OK;
    });
}

torsion_status q_set_tunables(torsion_engine* eng, const int32_t* tunables) {
    return torsion_guard([&]() -> torsion_status {
        if (!eng) return torsion_fail(TORSION_ERR_INVALID, "set_tunables: NULL argument");
        Q4Engine& e = *E(eng);
        std::array<int32_t, kTCount> t{};
        TRY(read_tunables(tunables, &t));
        for (int i = 0; i < kTCount; ++i) {
            if (t[i] == e.tunables[i]) continue;
            // About layers that miss an expert: with all of them in VRAM these change nothing.
            const bool hybrid = i == kTExpertCompute || i == kTCpuThreads || i == kTPromoteMax ||
                                i == kTLookahead || i == kTLookaheadExtra;
            if (i == kTLfuAge || (hybrid && (e.hy.h || e.ex.full_preload))) continue;
            return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: this engine cannot change %s after create",
                                kTunables[i].name);
        }
        e.ready = false;
        stop_reads(e);
        TRY(use_device(e));
        TRY(finish_promotions(e, true));
        TRY(reset_experts(e));
        apply_tunables(e, t);
        return TORSION_OK;
    });
}

torsion_status q_round(torsion_engine*, const torsion_round_in*, torsion_round_out*) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "round: qwen4exp is greedy-only (has_mtp = 0)");
}

torsion_status q_commit(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "commit: qwen4exp is greedy-only (has_mtp = 0)");
}

torsion_status q_snapshot(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "snapshot: qwen4exp has no snapshot slots");
}

torsion_status q_restore(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "restore: qwen4exp has no snapshot slots");
}

torsion_status q_drop_slot(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "drop_slot: qwen4exp has no snapshot slots");
}

// TODO(M6): no profile kinds are measured yet; every kind reads 0.
torsion_status q_profile(torsion_engine* e, float* ms, int32_t* count, int32_t n_kinds) {
    if (!e || !ms || !count || n_kinds < 0) return torsion_fail(TORSION_ERR_INVALID, "profile: bad argument");
    for (int32_t i = 0; i < n_kinds; ++i) {
        ms[i] = 0.0f;
        count[i] = 0;
    }
    return TORSION_OK;
}

torsion_status q_expert_stats(torsion_engine* eng, torsion_expert_stats* st) {
    if (!eng || !st) return torsion_fail(TORSION_ERR_INVALID, "expert_stats: NULL argument");
    const Q4Engine& e = *E(eng);
    for (int t = 0; t < 3; ++t) {
        st->hits[t] = e.hits[t];
        st->bytes_in[t] = e.bytes_in[t];
    }
    st->stall_ms = e.stall_ms;
    if (e.hy.h) st->stall_ms += static_cast<double>(e.hy.h->idle_ns[0] + e.hy.h->idle_ns[1]) * 1e-6;
    st->cpu_ms = e.hy.cpu_ms;
    st->cpu_uses = e.hy.cpu_uses;
    st->promoted = e.hy.promoted;
    st->lookahead_runs = e.look.runs;
    st->predicted = e.look.read;
    st->predicted_used = e.look.used;
    st->direct_reads = e.direct_reads;
    st->file_waits = e.file_waits;
    st->file_wait_ms = e.file_wait_ms;
    st->ram_pinned_bytes = e.ex.pinned_bytes;
    st->ram_pageable_bytes = e.ex.ordinary_bytes;
    const int32_t n = std::max(0, std::min(st->n_layers, e.m.cfg.n_layers));
    if (st->layer_hits) std::copy_n(e.layer_hits.begin(), static_cast<size_t>(n) * 3, st->layer_hits);
    if (st->expert_uses && st->n_experts == kNExp) {
        std::copy_n(e.ex.uses.begin(), static_cast<size_t>(n) * kNExp, st->expert_uses);
    }
    st->n_layers = e.m.cfg.n_layers;
    st->n_experts = kNExp;
    return TORSION_OK;
}

const char* const kArchitectures[] = {"qwen4exp"};

}  // namespace

const torsion_engine_desc& torsion_qwen4exp_cuda_desc() {
    static const torsion_engine_desc desc = {
        "qwen4exp",   "cuda",     kArchitectures, 1,          80,        kTunables, kTCount,
        q_vram_bytes, q_create,   q_destroy,      q_prefill,  q_forward, q_round,   q_commit,
        q_snapshot,   q_restore,  q_drop_slot,    q_profile,  q_expert_stats, q_set_tunables,
    };
    return desc;
}
