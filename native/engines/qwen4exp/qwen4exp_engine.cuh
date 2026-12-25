#pragma once

// The state of a qwen4exp engine.

#include "qwen4exp_experts.cuh"
#include "qwen4exp_hybrid.cuh"

#include "cpu/expert_pool.h"
#include "host_reads.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int kLfuAgeDefault = 1024;    // lookups between LFU counter halvings (0 = no aging)
constexpr std::chrono::seconds kHostWait{5};            // for the GPU, before the call fails
constexpr std::chrono::seconds kReadLimit{10};          // for any queued read to end, before the call fails

struct Bufs {
    float *R, *xn, *y, *inj, *g, *cur, *qkvz, *ba, *conv, *o, *blk;
    int8_t *xq, *loq, *cq, *oq;
    float *xd, *lod, *cd, *od;
    // MoE
    float *rlog, *wts, *sg, *gs, *us, *sh, *ybuf, *eg, *eu, *edn;
    int* ids;
    int* idx;  // [cols | slots] of every selected expert of a layer
    int8_t *swq, *xgq, *esq;
    float *swd, *xgd, *esd;
    const uint8_t** wave_ptrs;  // GPU indirection table [n_layers * kNExp]
    const uint8_t** pair_ptrs;  // the current group's weights by pair [kMaxPairs]
    unsigned long long* hand_idle;  // ns spent in the hybrid pass's waits A and B [2]
    // embedding rows, PLE, QSA indexer scratch, output
    uint8_t* rows;
    uint8_t* ple_raw;
    float *ple_e, *ple_val, *ple_gv, *ple_nv, *ple_conv_state;
    float* idx_scores;  // [kIdxBatch][max_seq / kIdxPool]
    int* idx_sel;       // [kIdxBatch][kIdxTopBlocks]
    float* logits;
    unsigned long long* best;
    int* arg;
};

struct PinnedRows {
    std::vector<uint8_t*> chunks;
    uint64_t rows_per_chunk = 0;
    uint64_t row_bytes = 0;
    uint64_t bytes = 0;
    const uint8_t* row(int tok) const {
        return chunks[tok / rows_per_chunk] + (tok % rows_per_chunk) * row_bytes;
    }
    void release() {
        for (uint8_t* c : chunks) cudaFreeHost(c);
        chunks.clear();
    }
};

// What the hybrid pass keeps between layers and calls.
struct Hybrid {
    Handoff* h = nullptr;  // pinned
    std::unique_ptr<torsion::cpu::ExpertPool> pool;  // null: experts are computed on the GPU only
    std::vector<torsion::cpu::ExpertJob> jobs;
    bool scatter = false;   // expert_compute 2
    int promote_max = 0;
    uint64_t draws = 0;     // of scatter
    // Numbers of the handoff, from 1 on: the last layer's, the running or last pass's (its first layer's), and the
    // first one the running call may give.
    uint64_t last_layer = 0;
    uint64_t pass = 0;
    uint64_t call = 1;
    uint64_t cpu_uses = 0;
    uint64_t promoted = 0;
    double cpu_ms = 0;
};

struct Q4Engine {
    Model m;
    torsion_host_io io{};
    torsion::HostReads reads;  // through the queue of `io`
    int dev = 0;
    int max_seq = 0;
    int tc = 0;        // buffer columns: max(pf_cols, kMaxCols)
    int pf_cols = 0;
    int gemv_nc = 0;
    int lfu_age = kLfuAgeDefault;
    uint64_t vram = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_ids = nullptr;
    uint8_t* wblob = nullptr;
    char* arena = nullptr;
    Bufs b{};
    PinnedRows embd;
    uint8_t* h_rows = nullptr;           // pinned [tc][kRowBytes]
    uint8_t* h_ple_raw = nullptr;        // pinned [tc][kPleHeads][ple_row_bytes]
    std::vector<std::pair<size_t, size_t>> ple_repeats;  // rows of h_ple_raw to fill from an earlier one: (to, from)
    int* h_ids = nullptr;                // pinned [tc][8]
    int* h_idx = nullptr;                // pinned [tc * 8 * 2]
    const uint8_t** h_wave_ptrs = nullptr;  // pinned [n_layers * kNExp]
    const uint8_t** h_pair_ptrs = nullptr;  // pinned [kMaxGroups][kMaxPairs], a layer's groups
    uint64_t eset = 0;                   // bytes of largest expert's gate + up + down slot
    ExpertManager ex;
    Hybrid hy;
    bool stuck = false;                  // the GPU did not finish its work in time: nothing may be reused or freed
    int p = 0;                           // committed positions
    std::vector<int32_t> seq_tokens;     // committed token history for PLE n-gram hashing
    bool ready = false;
    // expert statistics by tier (VRAM = 0, RAM = 1, FILE = 2)
    uint64_t hits[3] = {0, 0, 0};
    uint64_t bytes_in[3] = {0, 0, 0};
    double stall_ms = 0;
    std::vector<uint64_t> layer_hits;
};

// Waits until everything queued on a stream has run or failed; false if that takes longer than kHostWait. Leaves the
// last error message alone.
bool wait_idle(cudaStream_t s) {
    const auto t0 = std::chrono::steady_clock::now();
    while (cudaStreamQuery(s) == cudaErrorNotReady) {
        if (std::chrono::steady_clock::now() - t0 > kHostWait) return false;
        std::this_thread::yield();
    }
    return true;
}

}  // namespace
