#pragma once

// The state of a qwen4exp engine.

#include "qwen4exp_experts.cuh"
#include "qwen4exp_hybrid.cuh"
#include "qwen4exp_lookahead.cuh"

#include "cpu/expert_pool.h"
#include "cpu/stand_in.h"
#include "host_reads.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int kLfuAgeDefault = 1024;    // lookups between LFU counter halvings (0 = no aging)
constexpr std::chrono::seconds kHostWait{5};            // for the GPU, before the call fails
constexpr std::chrono::seconds kReadLimit{10};          // for any queued read to end, before the call fails
// How long the caller's thread may sit in the driver before the stand-in serves for it. The GPU gives up after 1 s.
constexpr std::chrono::milliseconds kPatience{10};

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
    int* predicted;  // k_predict's blocks that are done [kMaxLookahead]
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

struct HybridPass;

// What the hybrid pass keeps between layers and calls.
struct Hybrid {
    Handoff* h = nullptr;  // pinned
    std::unique_ptr<torsion::cpu::ExpertPool> pool;
    int threads = 0;        // asked of the pool
    bool on = false;        // expert_compute 1 or 2; needs h and pool
    std::vector<torsion::cpu::ExpertJob> jobs;
    bool scatter = false;   // expert_compute 2
    int promote_max = 0;
    uint64_t draws = 0;     // of scatter
    // Numbers of the handoff, from 1 on: the last layer's, the running or last pass's (its first layer's), and the
    // first one the running call may give.
    uint64_t last_layer = 0;
    uint64_t pass = 0;
    uint64_t call = 1;
    // Why a wait of the running call was given up, if one was: true from when the CPU has nothing left to compute for a
    // layer but experts the files have yet to give, until that layer's outputs are there in time.
    bool awaits_files = false;
    bool timed_out = false;  // the running call failed because a wait was given up, and not for another reason
    uint64_t cpu_uses = 0;
    uint64_t promoted = 0;
    double cpu_ms = 0;
    // Serves layers while the caller's thread is stuck in the driver (qwen4exp_serve.cuh, "Who serves").
    std::unique_ptr<torsion::cpu::StandIn> stand_in;
    HybridPass* running = nullptr;  // the pass under way
    torsion_status failed = TORSION_OK;  // how the stand-in failed in this pass, and its message
    std::string failure;
};

struct Q4Engine {
    Model m;
    torsion_host_io io{};
    torsion::HostReads reads;  // through the queue of `io`: n-gram rows and experts
    size_t rows_under_way = 0;  // of `reads`, the n-gram rows
    int dev = 0;
    int max_seq = 0;
    int tc = 0;        // buffer columns: max(pf_cols, kMaxCols)
    int pf_cols = 0;
    int gemv_nc = 0;
    int lfu_age = kLfuAgeDefault;
    std::vector<int32_t> tunables;       // as set last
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
    Lookahead look;
    bool stuck = false;                  // the GPU did not finish its work in time: nothing may be reused or freed
    int p = 0;                           // committed positions
    std::vector<int32_t> seq_tokens;     // committed token history for PLE n-gram hashing
    bool ready = false;
    // expert statistics by tier (VRAM = 0, RAM = 1, FILE = 2)
    uint64_t hits[3] = {0, 0, 0};
    uint64_t bytes_in[3] = {0, 0, 0};
    double stall_ms = 0;
    // of the hybrid passes
    uint64_t direct_reads = 0;  // experts read because a layer needed them
    uint64_t file_waits = 0;    // experts the host waited for with nothing else to compute
    double file_wait_ms = 0;
    std::vector<uint64_t> layer_hits;
};

// Tags of `reads`: the number of an n-gram row, or this bit and the number of the place in the RAM tier that a part of
// an expert goes to.
constexpr uint64_t kExpertTag = 1ull << 63;

// Asks the host for an expert, into place p of the RAM tier. False if the host refused all of it, or a part: the place
// is empty then, or will be once the other parts have ended.
bool submit_expert(Q4Engine& e, int layer, int x, int p) {
    const Layer& L = e.m.layers[layer];
    const ExpertLayout at = expert_layout(L);
    torsion::RamCache& ram = e.ex.ram;
    uint8_t* to = ram.places[p].at;
    ram.empty(p);
    ram.fill(p, ExpertManager::key(layer, x), e.ex.lfu_tick);
    const std::pair<const ExpertMat*, uint64_t> parts[] = {{&L.e_gate, 0}, {&L.e_up, at.up}, {&L.e_down, at.down}};
    for (const auto& [m, off] : parts) {
        if (e.reads.submit(m->file, m->offset + static_cast<uint64_t>(x) * m->slice, m->slice, to + off,
                           kExpertTag | static_cast<uint64_t>(p)) == TORSION_OK) {
            ram.begin_part(p);
            continue;
        }
        ram.refuse_part(p);
        return false;
    }
    return true;
}

// Takes the reads that have ended, waiting up to wait_ms for the first. An expert is in RAM from then on, or not if its
// read failed: a layer that needs it reads it again. An n-gram row that could not be read is an error.
ak_status take_reads(Q4Engine& e, int wait_ms) {
    ak_status failed = AK_OK;
    TRY(e.reads.poll(wait_ms, [&](uint64_t tag, torsion_status st) {
        if (tag & kExpertTag) {
            const int p = static_cast<int>(tag & ~kExpertTag);
            const torsion::RamPlace& place = e.ex.ram.places[p];
            if (e.ex.ram.end_part(p, st)) e.bytes_in[TORSION_TIER_FILE] += place.bytes;
            if (place.reading == 0 && place.read_for != 0) --e.look.under_way;
            return;
        }
        --e.rows_under_way;
        if (st != TORSION_OK) failed = torsion::HostReads::fail(tag, st);
    }));
    return failed;
}

// Ends the reads under way. An expert that was not there yet is in no memory afterwards.
void stop_reads(Q4Engine& e) {
    e.reads.cancel();
    e.ex.ram.drop_reads();
    e.look.stop();
}

// Puts the experts where they were when the engine was created, and forgets how often they were used. Between calls,
// once every background copy has ended. If it fails, no read is under way, and an expert that could not be read is in
// no memory: a layer that needs it reads it.
ak_status reset_experts(Q4Engine& e) {
    ExpertManager& ex = e.ex;
    if (ex.full_preload) return AK_OK;
    stop_reads(e);
    for (int sl = 0; sl < ex.n_slots; ++sl) ex.empty_slot(sl);
    std::fill(ex.freq.begin(), ex.freq.end(), 0u);
    ex.lfu_lookups = 0;
    TRY(preload_slots(ex, e.m, e.io, e.copy_stream));
    const int places = static_cast<int>(ex.ram_home.size());
    const uint64_t read = e.bytes_in[TORSION_TIER_FILE];  // the statistics count what passes read
    auto away = [&](int p) { return ex.ram.places[p].key != ex.ram_home[p]; };
    auto home = [&](int p) {
        const size_t key = ex.ram_home[p];
        return std::pair(static_cast<int>(key / kNExp), static_cast<int>(key % kNExp));
    };
    for (int p = 0; p < places; ++p) {
        if (away(p)) ex.ram.empty(p);
    }
    for (int p = 0; p < places; ++p) {
        if (away(p)) (void)submit_expert(e, home(p).first, home(p).second, p);
    }
    ak_status st = AK_OK;
    while (e.reads.under_way() && st == AK_OK) st = take_reads(e, 100);
    e.bytes_in[TORSION_TIER_FILE] = read;
    if (st != AK_OK) {
        e.reads.cancel();
        ex.ram.drop_reads();
        return st;
    }
    for (int p = 0; p < places; ++p) {
        if (away(p)) {  // the queue could not read it
            const auto [layer, x] = home(p);
            TRY(read_expert(e.io, e.m.layers[layer], x, ex.ram.places[p].at));
        }
        ex.ram.fill(p, ex.ram_home[p], 0);
    }
    return AK_OK;
}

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
