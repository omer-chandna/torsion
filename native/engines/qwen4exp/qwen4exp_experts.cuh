#pragma once

// The routed experts' memory: the VRAM slot cache, the RAM tier and the pinned staging for experts that do not lie in
// pinned memory, and how they are allocated and filled when an engine is created.

#include "host_ram.h"
#include "qwen4exp_model.cuh"
#include "ram_cache.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace {

constexpr int kExpGroup = 16;           // fallback VRAM slots when placement->vram_expert_bytes == 0
constexpr int kFileStage = 16;          // pinned staging slots (ring)
constexpr uint64_t kRamChunkMax = 256ull << 20;  // the RAM tier is allocated in chunks of at most this size

// Host memory the process must still be able to get after each large allocation. The CUDA driver allocates in most
// calls and does not survive a refusal: cuEventCreate, for one, then writes to a null pointer. The first passes of an
// engine take about 2 MiB (measured); the rest is for the host, whose needs differ, and its other threads.
constexpr uint64_t kHostReserve = 512ull << 20;

ak_status check_reserve(bool refuse = false) {
    if (!refuse && torsion::can_commit(kHostReserve)) return AK_OK;
    return torsion_fail(TORSION_ERR_OOM, "qwen4exp: the system has less than %.0f MiB of memory left for this process",
                        kHostReserve / kMiB);
}

// Pinned memory, or null if the driver refuses it or it would not leave the reserve.
void* try_pin(uint64_t bytes) {
    void* p = nullptr;
    if (!torsion::can_commit(bytes + kHostReserve)) return nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess) return p;
    cudaGetLastError();
    return nullptr;
}

ak_status pin(uint64_t bytes, const char* what, void** out) {
    *out = try_pin(bytes);
    if (!*out) {
        return torsion_fail(TORSION_ERR_OOM, "qwen4exp: cannot pin %.1f MiB of host memory for %s", bytes / kMiB, what);
    }
    return AK_OK;
}

// VRAM. Windows backs it with host memory, so the reserve is checked again. `owner` is the field that release() or
// destroy_engine frees: it has the memory also when the check fails. `refuse` makes it fail (test hook).
template <class T>
ak_status alloc_vram(uint64_t bytes, T** owner, bool refuse) {
    TRY(ck(cudaMalloc(owner, bytes)));
    return check_reserve(refuse);
}

ak_status read_at(const torsion_host_io& io, int file, uint64_t off, uint64_t len, void* dst) {
    const torsion_status st = io.read_at(io.ctx, file, off, len, dst);
    if (st != TORSION_OK) {
        return torsion_fail(st, "qwen4exp: reading %llu bytes at %llu of shard %d failed",
                            static_cast<unsigned long long>(len), static_cast<unsigned long long>(off), file);
    }
    return AK_OK;
}

// ------------------------------------------------------------------------------------------------
// Expert tiers: VRAM slot cache (LFU with aging), chunked RAM tier, staging
// ------------------------------------------------------------------------------------------------

constexpr std::align_val_t kPage{4096};

struct FreeOrdinary {
    void operator()(uint8_t* p) const { ::operator delete(p, kPage); }
};

struct ExpertManager {
    // Starting backing tier per expert [n_layers * kNExp]: VRAM (preloaded), RAM, or FILE.
    std::vector<uint8_t> home_tier;
    // RAM tier: chunks of pinned and of ordinary memory, and the experts in them (native/core/ram_cache.h). The CPU
    // computes from either kind. The GPU copies from pinned memory only: an expert in ordinary memory is copied to a
    // staging slot first, like one from the files (stage_ram).
    std::vector<uint8_t*> pinned_chunks;
    std::vector<std::unique_ptr<uint8_t, FreeOrdinary>> ordinary_chunks;
    torsion::RamCache ram;
    std::vector<size_t> ram_home;  // by place of `ram`, the expert it held when the engine was created
    uint64_t pinned_bytes = 0;
    uint64_t ordinary_bytes = 0;

    // VRAM expert pool: either full-preload (all experts packed tightly) or dynamic LFU slot cache.
    uint8_t* vram_blob = nullptr;
    uint64_t vram_bytes = 0;
    bool full_preload = false;
    uint64_t slot_stride = 0;  // eset in dynamic mode
    int n_slots = 0;
    std::vector<const uint8_t*> preload_ptr;  // [n_layers * kNExp] when full_preload
    std::vector<int> slot_of;                 // [n_layers * kNExp]: current slot index or -1
    std::vector<int> owner_layer;             // [n_slots]
    std::vector<int> owner_exp;               // [n_slots]
    std::vector<uint64_t> slot_last;          // [n_slots], lfu_tick of the last use
    std::vector<uint8_t> slot_pinned;         // [n_slots], pinned for the active wave
    std::vector<uint8_t> slot_copying;        // [n_slots], in `promotions`: neither a hit nor a victim
    std::vector<uint32_t> freq;               // [n_layers * kNExp], an expert's uses, halved now and then
    std::vector<uint64_t> uses;               // [n_layers * kNExp], the passes that used an expert, never halved
    std::vector<cudaEvent_t> ev_slot_ready;   // [n_slots], copy_stream -> compute stream
    std::vector<cudaEvent_t> ev_slot_used;    // [n_slots], compute stream -> copy_stream
    uint64_t lfu_tick = 0;
    uint64_t lfu_lookups = 0;

    // Background copies of the hybrid pass, oldest first. No stream waits for them: the host asks for ev_slot_ready of
    // the slot and only then uses the slot. A pass that copies its misses begins when they are all done.
    struct Promotion {
        int slot;
        int stage;  // the staging slot it copies from, or -1
        int place;  // the place in the RAM tier it copies from, or -1
        // The copy is queued, and ev_slot_ready of the slot tells of its end. Until then that event tells of an older
        // copy, or of none.
        bool started;
    };
    std::deque<Promotion> promotions;

    // Pinned staging ring.
    uint8_t* h_fstage[kFileStage] = {};
    cudaEvent_t ev_fstage_done[kFileStage] = {};
    int fstage_next = 0;
    bool stage_busy[kFileStage] = {};  // a promotion copies from it

    // Compute-stream stall timing where the experts are copied: a pool of timing events recorded on the compute
    // stream, read in pairs (start, end) once the stream has passed them (after the next ev_ids sync, or at the end of
    // a pass); then the pool is reused. A wide pass records one pair per wave around the gap while the host schedules
    // the wave's misses, and one around each cudaStreamWaitEvent(ev_slot_ready). A narrow pass records one pair per
    // wave with misses: from the launch of the hits, over the scheduling, to the end of the wait for all copies.
    std::vector<cudaEvent_t> ev_stall;
    std::vector<std::pair<int, int>> stall_pairs;  // recorded, not yet read
    int stall_next = 0;

    static size_t key(int layer, int x) { return static_cast<size_t>(layer) * kNExp + x; }
    const uint8_t* slot_ptr(int sl) const { return vram_blob + static_cast<uint64_t>(sl) * slot_stride; }

    // Counts one lookup of an expert, one for each pass that uses it; every `age` lookups all counts are halved (0 = never).
    void touch(size_t k, int age) {
        ++lfu_tick;
        ++lfu_lookups;
        if (age > 0 && lfu_lookups % static_cast<uint64_t>(age) == 0) {
            for (uint32_t& f : freq) f >>= 1;
        }
        freq[k] = std::min<uint32_t>(freq[k] + 1, 0x7fffffffu);
        ++uses[k];
    }

    // The slot to overwrite next: an empty one, else the one whose expert has the lowest count, the least recently used
    // among equals. Never a pinned slot, one with a copy in flight, or one used at tick `protect` or later. -1: none.
    int coldest_slot(uint64_t protect) const {
        int best = -1;
        uint32_t best_f = UINT32_MAX;
        uint64_t best_t = UINT64_MAX;
        for (int sl = 0; sl < n_slots; ++sl) {
            if (slot_pinned[sl] || slot_copying[sl]) continue;
            if (owner_layer[sl] < 0) return sl;
            if (slot_last[sl] >= protect) continue;
            const uint32_t f = freq[key(owner_layer[sl], owner_exp[sl])];
            if (f < best_f || (f == best_f && slot_last[sl] < best_t)) {
                best_f = f;
                best_t = slot_last[sl];
                best = sl;
            }
        }
        return best;
    }

    void empty_slot(int sl) {
        if (owner_layer[sl] >= 0) slot_of[key(owner_layer[sl], owner_exp[sl])] = -1;
        owner_layer[sl] = -1;
        owner_exp[sl] = -1;
    }

    void fill_slot(int sl, int layer, int x) {
        owner_layer[sl] = layer;
        owner_exp[sl] = x;
        slot_of[key(layer, x)] = sl;
        slot_last[sl] = lfu_tick;
    }

    // Forgets a background copy that has ended: what it read from may be written to again.
    void end_promotion(const Promotion& c) {
        slot_copying[c.slot] = 0;
        if (c.stage >= 0) stage_busy[c.stage] = false;
        if (c.place >= 0) ram.places[c.place].copying = false;
    }

    void release() {
        for (cudaEvent_t& ev : ev_slot_ready) {
            if (ev) cudaEventDestroy(ev);
        }
        ev_slot_ready.clear();
        for (cudaEvent_t& ev : ev_slot_used) {
            if (ev) cudaEventDestroy(ev);
        }
        ev_slot_used.clear();
        for (cudaEvent_t& ev : ev_fstage_done) {
            if (ev) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        for (cudaEvent_t& ev : ev_stall) {
            if (ev) cudaEventDestroy(ev);
        }
        ev_stall.clear();
        stall_pairs.clear();
        if (vram_blob) {
            cudaFree(vram_blob);
            vram_blob = nullptr;
        }
        for (uint8_t*& p : h_fstage) {
            if (p) {
                cudaFreeHost(p);
                p = nullptr;
            }
        }
        for (uint8_t* c : pinned_chunks) cudaFreeHost(c);
        pinned_chunks.clear();
        ordinary_chunks.clear();
        ram = {};
    }
};

ak_status read_expert(const torsion_host_io& io, const Layer& L, int x, uint8_t* dst) {
    const ExpertLayout at = expert_layout(L);
    TRY(read_at(io, L.e_gate.file, L.e_gate.offset + static_cast<uint64_t>(x) * L.e_gate.slice, L.e_gate.slice, dst));
    TRY(read_at(io, L.e_up.file, L.e_up.offset + static_cast<uint64_t>(x) * L.e_up.slice, L.e_up.slice, dst + at.up));
    TRY(read_at(io, L.e_down.file, L.e_down.offset + static_cast<uint64_t>(x) * L.e_down.slice, L.e_down.slice, dst + at.down));
    return AK_OK;
}

// What the RAM tier must leave alone, in bytes.
struct RamLimits {
    uint64_t margin = 0;     // available RAM that stays available
    uint64_t available = 0;  // test hook: the RAM available before the tier is allocated, 0 = ask the system
    uint64_t pin_limit = 0;  // test hook: pinned memory past this is refused, 0 = no limit
};

// Allocates and fills the RAM tier, after everything else the engine allocates: pinned memory up to
// placement.ram_expert_bytes, then ordinary memory. The order is expert 0 of every layer, expert 1 of every layer, ...:
// the planner's, so that every layer has the same share in pinned memory, and what does not get RAM is spread over the
// layers too.
//
// Memory is taken a chunk at a time, and filled before the next one, after a look at the RAM available now: this
// process's own buffers and other programs may have taken some since the placement was planned. A chunk takes only what
// leaves `margin` available. Ordinary memory counts as used once it is written, hence the filling in between.
//
// A refused chunk is tried again at half the size. A chunk that would not leave kHostReserve counts as refused, before
// the driver is asked. When not even one expert can be pinned, the tier goes on in ordinary memory, up to
// placement.ram_pageable_bytes. The experts that find no place start in the file tier (every expert is readable from
// the files, so this changes no bit). The allocations that are required (token_embd, staging, host buffers) were made
// before and fail with TORSION_ERR_OOM.
ak_status load_ram_tier(ExpertManager& ex, const Model& m, const torsion_host_io& io, const torsion_placement& pl,
                        const RamLimits& limits) {
    struct Item {
        int l, x;
        uint64_t bytes;
    };
    std::vector<Item> items;
    uint64_t needed = 0;
    for (int x = 0; x < kNExp; ++x) {
        for (int l = 0; l < m.cfg.n_layers; ++l) {
            if (ex.home_tier[ExpertManager::key(l, x)] != TORSION_TIER_RAM) continue;
            items.push_back({l, x, layer_expert_bytes(m.layers[l])});
            needed += items.back().bytes;
        }
    }
    // Filled below without growing: that could throw and lose a chunk.
    ex.pinned_chunks.reserve(items.size());
    ex.ordinary_chunks.reserve(items.size());
    ex.ram.places.reserve(items.size());
    ex.ram_home.reserve(items.size());
    // Bytes that may be taken now.
    auto room = [&]() -> uint64_t {
        const uint64_t used = ex.pinned_bytes + ex.ordinary_bytes;
        uint64_t now = torsion::available_ram();
        if (limits.available > 0) {
            now = limits.available - std::min(limits.available, used);
        } else if (now == 0) {
            return UINT64_MAX;  // the system does not say
        }
        return now - std::min(now, limits.margin);
    };

    size_t idx = 0;
    for (const bool ordinary : {false, true}) {
        const uint64_t budget = ordinary ? pl.ram_pageable_bytes : pl.ram_expert_bytes;
        uint64_t& used = ordinary ? ex.ordinary_bytes : ex.pinned_bytes;
        uint64_t chunk_cap = kRamChunkMax;
        while (idx < items.size()) {
            const uint64_t limit = std::min({std::max(chunk_cap, items[idx].bytes), budget - used, room()});
            uint64_t want = 0;
            size_t end = idx;
            while (end < items.size() && want + items[end].bytes <= limit) want += items[end++].bytes;
            if (end == idx) break;
            void* chunk = nullptr;
            if (ordinary) {
                if (torsion::can_commit(want + kHostReserve)) chunk = ::operator new(want, kPage, std::nothrow);
            } else if (limits.pin_limit == 0 || used + want <= limits.pin_limit) {
                chunk = try_pin(want);
            }
            if (!chunk) {
                if (end == idx + 1) break;
                chunk_cap = want / 2;
                continue;
            }
            uint8_t* at = static_cast<uint8_t*>(chunk);
            if (ordinary) {
                ex.ordinary_chunks.emplace_back(at);
            } else {
                ex.pinned_chunks.emplace_back(at);
            }
            used += want;
            for (; idx < end; ++idx) {
                const Item& it = items[idx];
                TRY(read_expert(io, m.layers[it.l], it.x, at));
                torsion::RamPlace place;
                place.at = at;
                place.bytes = it.bytes;
                place.ordinary = ordinary;
                ex.ram.places.push_back(place);
                ex.ram_home.push_back(ExpertManager::key(it.l, it.x));
                ex.ram.fill(static_cast<int>(ex.ram.places.size()) - 1, ex.ram_home.back(), 0);
                at += it.bytes;
            }
        }
    }
    if (idx == items.size()) return AK_OK;
    for (size_t k = idx; k < items.size(); ++k) {
        ex.home_tier[ExpertManager::key(items[k].l, items[k].x)] = TORSION_TIER_FILE;
    }
    std::fprintf(stderr,
                 "qwen4exp: the RAM tier got %.1f of %.1f MiB (%.1f pinned, %.1f ordinary memory): %zu experts start in "
                 "the file tier instead\n",
                 (ex.pinned_bytes + ex.ordinary_bytes) / kMiB, needed / kMiB, ex.pinned_bytes / kMiB,
                 ex.ordinary_bytes / kMiB, items.size() - idx);
    return AK_OK;
}

// Copies an expert that lies in ordinary memory to staging slot `fi`, which no copy may be reading.
void stage_ram(ExpertManager& ex, size_t key, uint64_t bytes, int fi) {
    std::memcpy(ex.h_fstage[fi], ex.ram.find(key), bytes);
}

// Fills the first slots of an empty cache with the experts whose tier is VRAM, as far as they fit. If it fails, the
// slots filled so far hold what they say: their copies have ended.
ak_status preload_slots(ExpertManager& ex, const Model& m, const torsion_host_io& io, cudaStream_t copy_stream) {
    int next_slot = 0;
    auto fill = [&]() -> ak_status {
        for (int l = 0; l < m.cfg.n_layers && next_slot < ex.n_slots; ++l) {
            const Layer& L = m.layers[l];
            const uint64_t eb = layer_expert_bytes(L);
            for (int x = 0; x < kNExp && next_slot < ex.n_slots; ++x) {
                if (ex.home_tier[ExpertManager::key(l, x)] != TORSION_TIER_VRAM) continue;
                const int fi = ex.fstage_next;
                ex.fstage_next = (ex.fstage_next + 1) % kFileStage;
                TRY(ck(cudaEventSynchronize(ex.ev_fstage_done[fi])));
                TRY(read_expert(io, L, x, ex.h_fstage[fi]));
                uint8_t* dst = ex.vram_blob + static_cast<uint64_t>(next_slot) * ex.slot_stride;
                TRY(ck(cudaMemcpyAsync(dst, ex.h_fstage[fi], eb, cudaMemcpyHostToDevice, copy_stream)));
                TRY(ck(cudaEventRecord(ex.ev_fstage_done[fi], copy_stream)));
                ex.fill_slot(next_slot, l, x);
                ex.freq[ExpertManager::key(l, x)] = 1;
                ++next_slot;
            }
        }
        return AK_OK;
    };
    const ak_status st = fill();
    const cudaError_t copied = cudaStreamSynchronize(copy_stream);
    if (copied != cudaSuccess) {
        for (int sl = 0; sl < next_slot; ++sl) ex.empty_slot(sl);
    }
    return st != AK_OK ? st : ck(copied);
}

// Initializes the VRAM slot cache (or full VRAM preload) and the staging ring. The RAM tier is left to load_ram_tier:
// until then its experts read as misses of the file tier.
ak_status init_experts(ExpertManager& ex, const Model& m, const torsion_host_io& io, const torsion_placement* pl,
                       uint64_t eset, cudaStream_t copy_stream, size_t free_b, size_t total_b, bool refuse_vram) {
    const int NL = m.cfg.n_layers;
    const size_t total_ex = static_cast<size_t>(NL) * kNExp;
    ex.home_tier.assign(total_ex, TORSION_TIER_FILE);
    ex.ram.place_of.assign(total_ex, -1);
    ex.slot_of.assign(total_ex, -1);
    ex.freq.assign(total_ex, 0);
    ex.uses.assign(total_ex, 0);

    const uint64_t ram_budget = pl->ram_expert_bytes + pl->ram_pageable_bytes;

    // 1. Validate / build starting tiers (exclusive: VRAM, RAM, or FILE).
    if (pl->expert_tier) {
        if (pl->n_moe_layers != NL || pl->n_experts != kNExp) {
            return torsion_fail(TORSION_ERR_INVALID,
                                "qwen4exp: placement.expert_tier has %d x %d entries, expected %d x %d",
                                pl->n_moe_layers, pl->n_experts, NL, kNExp);
        }
        for (size_t i = 0; i < total_ex; ++i) {
            if (pl->expert_tier[i] > TORSION_TIER_FILE) {
                return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: invalid tier %u at expert %zu", pl->expert_tier[i], i);
            }
            ex.home_tier[i] = pl->expert_tier[i];
        }
    } else if (ram_budget > 0) {
        // M3-R5 fallback when a RAM budget is given without an explicit tier array: fill lowest expert ids per layer.
        uint64_t left = ram_budget;
        for (int x = 0; x < kNExp; ++x) {
            for (int l = 0; l < NL; ++l) {
                const uint64_t eb = layer_expert_bytes(m.layers[l]);
                if (left >= eb) {
                    ex.home_tier[static_cast<size_t>(l) * kNExp + x] = TORSION_TIER_RAM;
                    left -= eb;
                }
            }
        }
    }

    uint64_t needed_ram = 0;
    size_t n_vram_pre = 0;
    for (int l = 0; l < NL; ++l) {
        const uint64_t eb = layer_expert_bytes(m.layers[l]);
        for (int x = 0; x < kNExp; ++x) {
            const uint8_t t = ex.home_tier[static_cast<size_t>(l) * kNExp + x];
            if (t == TORSION_TIER_RAM) needed_ram += eb;
            if (t == TORSION_TIER_VRAM) ++n_vram_pre;
        }
    }
    if (needed_ram > ram_budget) {
        return torsion_fail(TORSION_ERR_OOM,
                            "qwen4exp: RAM-tier experts need %.1f MiB, exceeding placement.ram_expert_bytes + "
                            "ram_pageable_bytes, %.1f MiB",
                            needed_ram / kMiB, ram_budget / kMiB);
    }

    // 2. Size and allocate VRAM expert pool using actual free VRAM after dense weights & arena are allocated.
    size_t now_free = free_b;
    (void)cudaMemGetInfo(&now_free, &total_b);
    const uint64_t driver_headroom = 128ull << 20;
    const uint64_t usable_vram = now_free > driver_headroom ? now_free - driver_headroom : 0;
    const uint64_t all_bytes = total_expert_bytes(m);
    ex.full_preload = (n_vram_pre == total_ex);
    if (ex.full_preload) {
        if (pl->vram_expert_bytes > 0 && pl->vram_expert_bytes < all_bytes) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: preloading all experts needs %.1f MiB, placement.vram_expert_bytes is %.1f MiB",
                                all_bytes / kMiB, pl->vram_expert_bytes / kMiB);
        }
        if (all_bytes > usable_vram) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: preloading all experts needs %.0f MiB of VRAM, but only %.0f MiB are free",
                                all_bytes / kMiB, usable_vram / kMiB);
        }
        ex.vram_bytes = all_bytes;
    } else if (pl->vram_expert_bytes > 0) {
        if (pl->vram_expert_bytes / eset < kNUsed) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: placement.vram_expert_bytes (%.1f MiB) cannot hold %d experts (need at least "
                                "%.1f MiB)",
                                pl->vram_expert_bytes / kMiB, kNUsed, (kNUsed * eset) / kMiB);
        }
        const uint64_t budget = std::min<uint64_t>(pl->vram_expert_bytes, usable_vram);
        const uint64_t slots = budget / eset;
        if (slots < kNUsed) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: expert cache needs at least %.1f MiB (%d experts), only %.1f MiB of %.0f MiB "
                                "VRAM remain after dense weights and caches",
                                (kNUsed * eset) / kMiB, kNUsed, usable_vram / kMiB, total_b / kMiB);
        }
        ex.n_slots = static_cast<int>(std::min<uint64_t>(slots, total_ex));
        ex.slot_stride = eset;
        ex.vram_bytes = static_cast<uint64_t>(ex.n_slots) * ex.slot_stride;
    } else {
        ex.n_slots = kExpGroup;
        ex.slot_stride = eset;
        ex.vram_bytes = static_cast<uint64_t>(ex.n_slots) * ex.slot_stride;
        if (ex.vram_bytes > usable_vram) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: fallback expert staging needs %.1f MiB, only %.1f MiB VRAM remain",
                                ex.vram_bytes / kMiB, usable_vram / kMiB);
        }
    }
    TRY(alloc_vram(ex.vram_bytes, &ex.vram_blob, refuse_vram));

    // 3. Allocate the pinned staging ring + timing events.
    void* q = nullptr;
    for (int i = 0; i < kFileStage; ++i) {
        TRY(pin(eset, "expert staging", &q));
        ex.h_fstage[i] = static_cast<uint8_t*>(q);
        TRY(ck(cudaEventCreateWithFlags(&ex.ev_fstage_done[i], cudaEventDisableTiming)));
    }
    // One layer's worth of stall pairs: a wait per missed expert plus the scheduling gap of each wave (at most
    // kNExp waves of one expert each).
    ex.ev_stall.resize(4 * kNExp, nullptr);
    for (cudaEvent_t& ev : ex.ev_stall) TRY(ck(cudaEventCreate(&ev)));

    // 4. Initialize VRAM slot metadata / preload VRAM-tier experts.
    if (ex.full_preload) {
        ex.preload_ptr.assign(total_ex, nullptr);
        uint64_t off = 0;
        for (int l = 0; l < NL; ++l) {
            const Layer& L = m.layers[l];
            const uint64_t eb = layer_expert_bytes(L);
            for (int x = 0; x < kNExp; ++x) {
                const int fi = ex.fstage_next;
                ex.fstage_next = (ex.fstage_next + 1) % kFileStage;
                TRY(ck(cudaEventSynchronize(ex.ev_fstage_done[fi])));
                TRY(read_expert(io, L, x, ex.h_fstage[fi]));
                uint8_t* dst = ex.vram_blob + off;
                TRY(ck(cudaMemcpyAsync(dst, ex.h_fstage[fi], eb, cudaMemcpyHostToDevice, copy_stream)));
                TRY(ck(cudaEventRecord(ex.ev_fstage_done[fi], copy_stream)));
                ex.preload_ptr[static_cast<size_t>(l) * kNExp + x] = dst;
                off += eb;
            }
        }
        TRY(ck(cudaStreamSynchronize(copy_stream)));
    } else {
        ex.owner_layer.assign(ex.n_slots, -1);
        ex.owner_exp.assign(ex.n_slots, -1);
        ex.slot_last.assign(ex.n_slots, 0);
        ex.slot_pinned.assign(ex.n_slots, 0);
        ex.slot_copying.assign(ex.n_slots, 0);
        ex.ev_slot_ready.resize(ex.n_slots, nullptr);
        ex.ev_slot_used.resize(ex.n_slots, nullptr);
        for (int s = 0; s < ex.n_slots; ++s) {
            TRY(ck(cudaEventCreateWithFlags(&ex.ev_slot_ready[s], cudaEventDisableTiming)));
            TRY(ck(cudaEventCreateWithFlags(&ex.ev_slot_used[s], cudaEventDisableTiming)));
        }
        if (n_vram_pre > static_cast<size_t>(ex.n_slots)) {
            std::fprintf(stderr,
                         "qwen4exp: %zu experts start in VRAM but the cache has %d slots; the other %zu start in the "
                         "file tier\n",
                         n_vram_pre, ex.n_slots, n_vram_pre - static_cast<size_t>(ex.n_slots));
        }
        TRY(preload_slots(ex, m, io, copy_stream));
        for (size_t i = 0; i < total_ex; ++i) {  // the VRAM-tier experts that found no slot
            if (ex.home_tier[i] == TORSION_TIER_VRAM && ex.slot_of[i] < 0) ex.home_tier[i] = TORSION_TIER_FILE;
        }
    }
    return AK_OK;
}

}  // namespace
