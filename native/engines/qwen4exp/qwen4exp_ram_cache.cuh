#pragma once

// The RAM tier as a cache. Its memory is cut into places when an engine is created, each the size of the expert it then
// gets. While decoding, an expert read from the files takes the place of the least used one of its size.
//
// When a place may be reused: nothing may read or write it. Three things can.
//   - The CPU pool computes from it. Only while the layer that uses the expert is served: serve_layer notes the use in
//     `last`, and coldest_place leaves places used since the tick it is given alone.
//   - A background copy to VRAM reads it (`copying`), from its start until the host has seen its end. Only from pinned
//     memory; an expert in ordinary memory is copied to a staging slot first, which does not outlast the call.
//   - A pass that copies its misses reads it on the copy stream. The compute stream waits for each of these copies, and
//     places are only reused by a hybrid pass that has heard from the GPU, whose compute stream is then past them.
// A place gives up its expert before it is written to, and gets the new one only once that is there in full. A read
// that fails leaves it empty.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

struct RamPlace {
    static constexpr size_t kEmpty = SIZE_MAX;
    uint8_t* at = nullptr;
    uint64_t bytes = 0;    // of the experts it can hold: exactly this many
    size_t key = kEmpty;   // the expert it holds
    uint64_t last = 0;     // lfu_tick of its last use on the CPU, or of its read
    bool ordinary = false;
    bool copying = false;
};

struct RamCache {
    std::vector<RamPlace> places;
    std::vector<int> place_of;  // [n_layers * kNExp], -1 = not in RAM

    // The expert's weights [gate | up | down], or null.
    const uint8_t* find(size_t key) const { return place_of[key] < 0 ? nullptr : places[place_of[key]].at; }

    bool ordinary(size_t key) const { return places[place_of[key]].ordinary; }

    void fill(int p, size_t key, uint64_t tick) {
        places[p].key = key;
        places[p].last = tick;
        place_of[key] = p;
    }

    void empty(int p) {
        if (places[p].key != RamPlace::kEmpty) place_of[places[p].key] = -1;
        places[p].key = RamPlace::kEmpty;
    }

    // The place to read an expert of `bytes` into: an empty one, else the one whose expert has the lowest count in
    // `freq`, the least recently used among equals. Never one that is being copied or was used at tick `protect` or
    // later. -1: none.
    int coldest_place(uint64_t bytes, uint64_t protect, const std::vector<uint32_t>& freq) const {
        int best = -1;
        uint32_t best_f = UINT32_MAX;
        for (size_t i = 0; i < places.size(); ++i) {
            const RamPlace& p = places[i];
            if (p.bytes != bytes || p.copying) continue;
            if (p.key == RamPlace::kEmpty) return static_cast<int>(i);
            if (p.last >= protect) continue;
            const uint32_t f = freq[p.key];
            if (best < 0 || f < best_f || (f == best_f && p.last < places[best].last)) {
                best = static_cast<int>(i);
                best_f = f;
            }
        }
        return best;
    }
};

}  // namespace
