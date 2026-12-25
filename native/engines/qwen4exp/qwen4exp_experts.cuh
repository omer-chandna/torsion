#pragma once

// The routed experts' memory: the VRAM slot cache, the pinned RAM tier and the staging for the file tier, and how they
// are allocated and filled when an engine is created.

#include "qwen4exp_model.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <utility>
#include <vector>

namespace {

constexpr int kExpGroup = 16;           // fallback VRAM slots when placement->vram_expert_bytes == 0
constexpr int kFileStage = 16;          // pinned file-tier staging slots (ring)
constexpr uint64_t kRamChunkMax = 256ull << 20;  // initial chunk size for pinned RAM tier

ak_status pin(uint64_t bytes, const char* what, void** out) {
    if (cudaHostAlloc(out, bytes, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        *out = nullptr;
        return torsion_fail(TORSION_ERR_OOM, "qwen4exp: cannot pin %.1f MiB of host memory for %s", bytes / kMiB, what);
    }
    return AK_OK;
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
// Expert tiers: VRAM slot cache (LFU with aging), chunked pinned RAM tier, file-tier staging
// ------------------------------------------------------------------------------------------------

struct ExpertManager {
    // Starting backing tier per expert [n_layers * kNExp]: VRAM (preloaded), RAM, or FILE.
    std::vector<uint8_t> home_tier;
    // Pinned host RAM tier: chunked allocations + per-expert contiguous [gate | up | down] pointer (or nullptr).
    std::vector<uint8_t*> ram_chunks;
    std::vector<uint8_t*> ram_ptr;  // [n_layers * kNExp]
    uint64_t ram_bytes = 0;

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
    std::vector<cudaEvent_t> ev_slot_ready;   // [n_slots], copy_stream -> compute stream
    std::vector<cudaEvent_t> ev_slot_used;    // [n_slots], compute stream -> copy_stream
    uint64_t lfu_tick = 0;
    uint64_t lfu_lookups = 0;

    // Background copies of the hybrid pass, oldest first. No stream waits for them: the host asks for ev_slot_ready of
    // the slot and only then uses the slot. A pass that copies its misses begins when they are all done.
    struct Promotion {
        int slot;
        int stage;  // the staging slot it copies from, -1 if it copies from the RAM tier
    };
    std::deque<Promotion> promotions;

    // Pinned file-tier staging ring.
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
    int n_demoted = 0;  // RAM-tier experts left to the file tier because pinning was refused

    static size_t key(int layer, int x) { return static_cast<size_t>(layer) * kNExp + x; }
    const uint8_t* slot_ptr(int sl) const { return vram_blob + static_cast<uint64_t>(sl) * slot_stride; }

    // Counts one lookup of an expert; every `age` lookups all counts are halved (0 = never).
    void touch(size_t k, int age) {
        ++lfu_tick;
        ++lfu_lookups;
        if (age > 0 && lfu_lookups % static_cast<uint64_t>(age) == 0) {
            for (uint32_t& f : freq) f >>= 1;
        }
        freq[k] = std::min<uint32_t>(freq[k] + 1, 0x7fffffffu);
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
        for (uint8_t* c : ram_chunks) cudaFreeHost(c);
        ram_chunks.clear();
        ram_ptr.clear();
    }
};

ak_status read_expert(const torsion_host_io& io, const Layer& L, int x, uint8_t* dst) {
    const uint64_t og = 0, ou = align256(L.e_gate.slice), od = ou + align256(L.e_up.slice);
    TRY(read_at(io, L.e_gate.file, L.e_gate.offset + static_cast<uint64_t>(x) * L.e_gate.slice, L.e_gate.slice, dst + og));
    TRY(read_at(io, L.e_up.file, L.e_up.offset + static_cast<uint64_t>(x) * L.e_up.slice, L.e_up.slice, dst + ou));
    TRY(read_at(io, L.e_down.file, L.e_down.offset + static_cast<uint64_t>(x) * L.e_down.slice, L.e_down.slice, dst + od));
    return AK_OK;
}

// Initializes the VRAM slot cache (or full VRAM preload), chunked pinned RAM tier, and file staging ring.
ak_status init_experts(ExpertManager& ex, const Model& m, const torsion_host_io& io, const torsion_placement* pl,
                       uint64_t eset, uint64_t pin_limit, cudaStream_t copy_stream, size_t free_b, size_t total_b) {
    const int NL = m.cfg.n_layers;
    const size_t total_ex = static_cast<size_t>(NL) * kNExp;
    ex.home_tier.assign(total_ex, TORSION_TIER_FILE);
    ex.ram_ptr.assign(total_ex, nullptr);
    ex.slot_of.assign(total_ex, -1);
    ex.freq.assign(total_ex, 0);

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
    } else if (pl->ram_expert_bytes > 0) {
        // M3-R5 fallback when a RAM budget is given without an explicit tier array: fill lowest expert ids per layer.
        uint64_t left = pl->ram_expert_bytes;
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
    if (needed_ram > pl->ram_expert_bytes) {
        return torsion_fail(TORSION_ERR_OOM,
                            "qwen4exp: RAM-tier experts need %.1f MiB, exceeding placement.ram_expert_bytes %.1f MiB",
                            needed_ram / kMiB, pl->ram_expert_bytes / kMiB);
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
    TRY(ck(cudaMalloc(&ex.vram_blob, ex.vram_bytes)));

    // 3. Allocate pinned file-tier staging ring + timing events.
    void* q = nullptr;
    for (int i = 0; i < kFileStage; ++i) {
        TRY(pin(eset, "file-tier expert staging", &q));
        ex.h_fstage[i] = static_cast<uint8_t*>(q);
        TRY(ck(cudaEventCreateWithFlags(&ex.ev_fstage_done[i], cudaEventDisableTiming)));
    }
    // One layer's worth of stall pairs: a wait per missed expert plus the scheduling gap of each wave (at most
    // kNExp waves of one expert each).
    ex.ev_stall.resize(4 * kNExp, nullptr);
    for (cudaEvent_t& ev : ex.ev_stall) TRY(ck(cudaEventCreate(&ev)));

    // 4. Allocate the pinned RAM tier in chunks, halving the chunk when the driver refuses one. When it refuses
    //    even a single expert, pinning stops and the remaining RAM-tier experts are demoted to the file tier: they
    //    keep a null ram_ptr, which moe_block reads as a file-tier miss (every expert is readable from the files,
    //    so this changes no bit). The allocations that are required (token_embd, staging, host buffers) were made
    //    before and still fail with TORSION_ERR_OOM.
    if (needed_ram > 0) {
        struct RamItem {
            int l, x;
            uint64_t bytes;
        };
        std::vector<RamItem> items;
        items.reserve(total_ex);
        for (int l = 0; l < NL; ++l) {
            const uint64_t eb = layer_expert_bytes(m.layers[l]);
            for (int x = 0; x < kNExp; ++x) {
                if (ex.home_tier[static_cast<size_t>(l) * kNExp + x] == TORSION_TIER_RAM) items.push_back({l, x, eb});
            }
        }
        uint64_t chunk_cap = kRamChunkMax;
        size_t idx = 0;
        uint64_t pinned_so_far = 0;
        uint64_t refused = 0;
        while (idx < items.size()) {
            uint64_t want = 0;
            size_t end = idx;
            while (end < items.size() && (end == idx || want + items[end].bytes <= chunk_cap)) {
                want += items[end].bytes;
                ++end;
            }
            void* chunk = nullptr;
            const bool injected = pin_limit > 0 && pinned_so_far + want > pin_limit;
            if (injected || cudaHostAlloc(&chunk, want, cudaHostAllocDefault) != cudaSuccess) {
                if (!injected) cudaGetLastError();
                if (end == idx + 1 || chunk_cap <= eset) {
                    refused = want;
                    break;
                }
                chunk_cap = std::max(eset, want / 2);
                continue;
            }
            uint8_t* base = static_cast<uint8_t*>(chunk);
            ex.ram_chunks.push_back(base);
            uint64_t off = 0;
            for (size_t k = idx; k < end; ++k) {
                ex.ram_ptr[static_cast<size_t>(items[k].l) * kNExp + items[k].x] = base + off;
                off += items[k].bytes;
            }
            pinned_so_far += want;
            idx = end;
        }
        ex.ram_bytes = pinned_so_far;
        if (idx < items.size()) {
            for (size_t k = idx; k < items.size(); ++k) {
                ex.home_tier[static_cast<size_t>(items[k].l) * kNExp + items[k].x] = TORSION_TIER_FILE;
            }
            ex.n_demoted = static_cast<int>(items.size() - idx);
            std::fprintf(stderr,
                         "qwen4exp: pinned %.1f of %.1f MiB for the RAM expert tier; %d experts demoted to the file "
                         "tier (%s refused a %.1f MiB pinned chunk)\n",
                         pinned_so_far / kMiB, needed_ram / kMiB, ex.n_demoted,
                         pin_limit > 0 ? "the pin_limit_mib test hook" : "the driver", refused / kMiB);
        }
        // Populate RAM-tier experts in sequential shard/tensor order (gate, then up, then down per layer).
        for (int l = 0; l < NL; ++l) {
            const Layer& L = m.layers[l];
            const uint64_t og = 0, ou = align256(L.e_gate.slice), od = ou + align256(L.e_up.slice);
            for (int x = 0; x < kNExp; ++x) {
                uint8_t* dst = ex.ram_ptr[static_cast<size_t>(l) * kNExp + x];
                if (dst) TRY(read_at(io, L.e_gate.file, L.e_gate.offset + static_cast<uint64_t>(x) * L.e_gate.slice,
                                     L.e_gate.slice, dst + og));
            }
            for (int x = 0; x < kNExp; ++x) {
                uint8_t* dst = ex.ram_ptr[static_cast<size_t>(l) * kNExp + x];
                if (dst) TRY(read_at(io, L.e_up.file, L.e_up.offset + static_cast<uint64_t>(x) * L.e_up.slice,
                                     L.e_up.slice, dst + ou));
            }
            for (int x = 0; x < kNExp; ++x) {
                uint8_t* dst = ex.ram_ptr[static_cast<size_t>(l) * kNExp + x];
                if (dst) TRY(read_at(io, L.e_down.file, L.e_down.offset + static_cast<uint64_t>(x) * L.e_down.slice,
                                     L.e_down.slice, dst + od));
            }
        }
    }

    // 5. Initialize VRAM slot metadata / preload VRAM-tier experts.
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
        int next_slot = 0;
        for (int l = 0; l < NL && next_slot < ex.n_slots; ++l) {
            const Layer& L = m.layers[l];
            const uint64_t eb = layer_expert_bytes(L);
            for (int x = 0; x < kNExp && next_slot < ex.n_slots; ++x) {
                if (ex.home_tier[static_cast<size_t>(l) * kNExp + x] != TORSION_TIER_VRAM) continue;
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
        for (size_t i = 0; i < total_ex; ++i) {  // the VRAM-tier experts that found no slot
            if (ex.home_tier[i] == TORSION_TIER_VRAM && ex.slot_of[i] < 0) ex.home_tier[i] = TORSION_TIER_FILE;
        }
        TRY(ck(cudaStreamSynchronize(copy_stream)));
    }
    return AK_OK;
}

}  // namespace
