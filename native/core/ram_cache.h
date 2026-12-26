// Internal: which experts are in RAM.
#pragma once

// The RAM tier as a cache. Its memory is cut into places when an engine is created, each the size of the expert it then
// gets. While decoding, an expert read from the files, because a layer needs it or is predicted to, takes the place of
// the least used one of its size.
//
// When a place may be reused: nothing may read or write it. Four things can.
//   - The host reads an expert from the files into it (`reading`), until HostReads has returned the end of every part.
//     Such a read may outlast the pass and the call that started it.
//   - The CPU pool computes from it. Only while the layer that uses the expert is served: serve_layer notes the use in
//     `last`, and coldest_place leaves places used since the tick it is given alone.
//   - A background copy to VRAM reads it (`copying`), from its start until the host has seen its end. Only from pinned
//     memory; an expert in ordinary memory is copied to a staging slot first, which does not outlast the call.
//   - A pass that copies its misses reads it on the copy stream. The compute stream waits for each of these copies, and
//     places are only reused by a hybrid pass that has heard from the GPU, whose compute stream is then past them.
// Besides, an expert predicted for a layer keeps its place until that layer has been served (`wanted_by`).
//
// A place gives up its expert before it is written to. The new one is found only once all of it is there; a read that
// fails or is cancelled leaves the place empty.

#include "torsion/engine.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace torsion {

struct RamPlace {
    static constexpr size_t kEmpty = SIZE_MAX;
    uint8_t* at = nullptr;
    uint64_t bytes = 0;    // of the experts it can hold: exactly this many
    size_t key = kEmpty;   // the expert it holds, or that is being read into it
    uint64_t last = 0;     // lfu_tick of its last use on the CPU, or of its read
    bool ordinary = false;
    bool copying = false;
    int reading = 0;       // parts of the expert the host has yet to read
    bool failed = false;   // a part could not be read
    uint64_t wanted_by = 0;  // number of the last layer the expert was predicted for
    uint64_t read_for = 0;   // number of the layer it was read for on a prediction, 0 = read otherwise
};

struct RamCache {
    std::vector<RamPlace> places;
    std::vector<int> place_of;  // [n_layers * kNExp], -1 = neither in RAM nor being read into it

    // Whether reading experts ahead can save anything: there are places to read them to, and not one for every expert.
    bool can_read_ahead() const { return !places.empty() && places.size() < place_of.size(); }

    // The weights [gate | up | down] of an expert that is in RAM, else null.
    const uint8_t* find(size_t key) const {
        const int p = place_of[key];
        return p < 0 || places[p].reading > 0 ? nullptr : places[p].at;
    }

    bool reading(size_t key) const { return place_of[key] >= 0 && places[place_of[key]].reading > 0; }

    bool ordinary(size_t key) const { return places[place_of[key]].ordinary; }

    void fill(int p, size_t key, uint64_t tick) {
        places[p].key = key;
        places[p].last = tick;
        places[p].wanted_by = 0;
        places[p].read_for = 0;
        place_of[key] = p;
    }

    // The expert may be in another place by now: one that the host refused a part of is read directly, and may be there
    // before the other parts have ended here.
    void empty(int p) {
        if (places[p].key != RamPlace::kEmpty && place_of[places[p].key] == p) place_of[places[p].key] = -1;
        places[p].key = RamPlace::kEmpty;
    }

    // The host reads another part of the expert into place p, which that expert fills.
    void begin_part(int p) { ++places[p].reading; }

    // The host refused a part of the expert that fills place p: the place is empty now, or once the parts before it
    // have ended.
    void refuse_part(int p) {
        if (places[p].reading > 0) {
            places[p].failed = true;
        } else {
            empty(p);
        }
    }

    // A part of the expert being read into place p has ended. True if the expert is now in RAM.
    bool end_part(int p, torsion_status status) {
        RamPlace& at = places[p];
        if (status != TORSION_OK) at.failed = true;
        if (--at.reading > 0) return false;
        const bool ok = !at.failed;
        at.failed = false;
        if (!ok) empty(p);
        return ok;
    }

    // Every read has been cancelled.
    void drop_reads() {
        for (size_t p = 0; p < places.size(); ++p) {
            if (places[p].reading == 0) continue;
            places[p].reading = 0;
            places[p].failed = false;
            empty(static_cast<int>(p));
        }
    }

    // The place to read an expert of `bytes` into: an empty one, else the one whose expert has the lowest count in
    // `freq`, the least recently used among equals. Never one that is being copied or read into, was used at tick
    // `protect` or later, or is wanted by a layer after number `layer`. -1: none.
    int coldest_place(uint64_t bytes, uint64_t protect, uint64_t layer, const std::vector<uint32_t>& freq) const {
        int best = -1;
        uint32_t best_f = UINT32_MAX;
        for (size_t i = 0; i < places.size(); ++i) {
            const RamPlace& p = places[i];
            if (p.bytes != bytes || p.copying || p.reading > 0) continue;
            if (p.key == RamPlace::kEmpty) return static_cast<int>(i);
            if (p.last >= protect || p.wanted_by > layer) continue;
            const uint32_t f = freq[p.key];
            if (best < 0 || f < best_f || (f == best_f && p.last < places[best].last)) {
                best = static_cast<int>(i);
                best_f = f;
            }
        }
        return best;
    }
};

}  // namespace torsion
