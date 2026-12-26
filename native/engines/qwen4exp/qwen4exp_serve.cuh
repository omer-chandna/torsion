#pragma once

// The host side of the hybrid pass (qwen4exp_hybrid.cuh has the GPU's): up to kMaxCols columns, experts missing in VRAM
// computed on the CPU. The engine launches the kernels of a layer and calls serve, which answers the layers posted.
//
// Who serves: the caller's thread, which also launches. But a call of the CUDA driver may not return for seconds. When
// another program takes video memory, a thread of the driver (seen on Windows) locks launches out and waits until the
// GPU has done all it was given. If that includes a layer the host has not served, each waits for the other until the
// GPU gives up. So around every driver call it makes while layers may be waiting, the caller's thread lets go of the
// turn (class Away). If it does not come back soon, the stand-in serves the layers launched so far. It does not call
// the driver, so it starts no background copies.
//
// Everything the host keeps (ExpertManager, Lookahead, HybridPass, the counts, `reads`, the CPU pool) belongs to
// whoever has the turn. After an Away, layers may have been served, and what was known of the caches may be wrong.

#include "qwen4exp_engine.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

// By how much more than its victim an expert in RAM must have been used to be copied to VRAM by a hybrid pass, also one
// that was just read into RAM. The kernels that run beside a copy lose about 0.35 ms (RTX 4060, PCIe 3.0 x4), and the
// CPU computes such an expert in 0.04 ms, so only a lasting user pays. One that found no place in RAM would have to be
// read again, which takes 0.9 ms: one more use than its victim is enough.
constexpr uint32_t kRamPromoteMargin = 4;
// Layers whose kernels may be queued beyond the one the host serves. A launch blocks once about 1,020 commands are
// queued (measured on Windows), and a wait at the head of a full queue would then wait for a host that cannot answer.
// A layer has at most about 35 commands.
constexpr int kMaxLead = 16;
constexpr std::chrono::milliseconds kHostCheck{10};     // between looks at the stream's state during such a wait
constexpr int kMaxReadsAhead = 4;  // experts being read for a prediction
constexpr int kReadPollMs = 10;  // between looks at whether the GPU has given up, while the host waits for experts

ak_status check_expert_id(int x) {
    if (x >= 0 && x < kNExp) return AK_OK;
    return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: router chose expert %d", x);
}

void count_uses(Q4Engine& e, int layer, int tier, uint64_t n) {
    e.hits[tier] += n;
    e.layer_hits[static_cast<size_t>(layer) * 3 + tier] += n;
}

// One hybrid pass. Layers are launched first and served by the host in the same order, up to kMaxLead behind.
struct HybridPass {
    int T = 0;
    uint64_t first = 0;  // layer l has the number first + l, the pass the number first
    int launched = 0, served = 0;  // a layer counts as launched from its handoff's first kernel on
    int flushed = 0;     // layers launched at the last flush
    int promoted = 0;    // background copies started by this pass
    bool predicts = false;  // its layers predict the experts of later ones
};

// While one lives, another thread may serve. For calls of the driver, and nothing that uses the host's state.
class Away {
public:
    explicit Away(Q4Engine& e) : stand_in(e.hy.running ? e.hy.stand_in.get() : nullptr) {
        if (stand_in) stand_in->leave();
    }
    ~Away() {
        if (stand_in) stand_in->come_back();
    }
    Away(const Away&) = delete;
    Away& operator=(const Away&) = delete;

private:
    torsion::cpu::StandIn* stand_in;
};

// A hybrid pass is under way as long as one lives.
class Running {
public:
    Running(Q4Engine& engine, HybridPass& hp) : e(engine) {
        e.hy.stand_in->begin();
        e.hy.running = &hp;
    }
    ~Running() {
        e.hy.running = nullptr;
        e.hy.stand_in->end();
        e.hy.failed = TORSION_OK;  // or the next pass would fail as well, if it is a wide one
    }
    Running(const Running&) = delete;
    Running& operator=(const Running&) = delete;

private:
    Q4Engine& e;
};

HybridPass begin_hybrid(Q4Engine& e, int T) {
    Hybrid& hy = e.hy;
    HybridPass hp;
    hp.T = T;
    hp.first = hy.last_layer + 1;
    hp.predicts = e.look.layers > 0 && T == 1;
    hy.last_layer += static_cast<uint64_t>(e.m.cfg.n_layers);
    hy.pass = hp.first;
    return hp;
}

// True if a wait of the running call was given up. Its later results are useless.
bool gave_up(const Q4Engine& e) { return e.hy.h && hand_load(e.hy.h->aborted) >= e.hy.call; }

// The error of a call one of whose waits was given up. A drive that is too slow is no fault of the device: a server
// throws the model away after one, and would load it again from the same drive.
ak_status fail_gave_up(Q4Engine& e) {
    e.hy.timed_out = true;
    constexpr double kSeconds = static_cast<double>(kHandWaitNs) * 1e-9;
    if (e.hy.awaits_files) {
        return torsion_fail(TORSION_ERR_IO,
                            "qwen4exp: reading experts from the model files took longer than %.1f s; is the drive slow "
                            "or asleep?",
                            kSeconds);
    }
    return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the GPU gave up waiting for experts after %.1f s", kSeconds);
}

// Makes the driver start what is queued on a stream.
ak_status flush(Q4Engine& e, cudaStream_t s) {
    const Away away(e);
    const cudaError_t q = cudaStreamQuery(s);
    return q == cudaErrorNotReady ? AK_OK : ck(q);
}

// Takes the predictions that `layer`, served, has made for later ones, if they are there. What of them is in RAM stays
// there until then, what is only in the files is wanted.
void take_predictions(Q4Engine& e, const HybridPass& hp, int layer) {
    Lookahead& la = e.look;
    ExpertManager& ex = e.ex;
    const uint64_t number = hp.first + static_cast<uint64_t>(layer);
    for (int d = 1; d <= la.layers && layer + d < e.m.cfg.n_layers; ++d) {
        const Prediction& made = la.h[d - 1];
        if (la.taken[d - 1] == number || hand_load(made.posted) != number) continue;
        la.taken[d - 1] = number;
        const uint64_t by = number + static_cast<uint64_t>(d);
        size_t at = la.replace(by);
        for (int i = 0; i < la.experts; ++i) {
            const int x = static_cast<const volatile int*>(made.ids)[i];
            if (x < 0 || x >= kNExp) continue;
            const size_t key = ExpertManager::key(layer + d, x);
            if (ex.slot_of[key] >= 0) continue;
            if (ex.ram.place_of[key] >= 0) {
                ex.ram.places[ex.ram.place_of[key]].wanted_by = by;
                continue;
            }
            la.wanted.insert(la.wanted.begin() + static_cast<std::ptrdiff_t>(at++), {by, layer + d, x});
        }
    }
}

// What the host does for later layers while it has none to serve: takes the reads that have ended and starts those of
// wanted experts, a few at a time, because the disk shares its speed among them and what a layer turns out to need.
ak_status look_ahead(Q4Engine& e, const HybridPass& hp) {
    if (!hp.predicts || hp.served == 0) return AK_OK;
    if (e.reads.under_way()) TRY(take_reads(e, 0));
    take_predictions(e, hp, hp.served - 1);
    Lookahead& la = e.look;
    ExpertManager& ex = e.ex;
    const uint64_t number = hp.first + static_cast<uint64_t>(hp.served - 1);
    size_t done = 0;
    for (; done < la.wanted.size() && la.under_way < kMaxReadsAhead; ++done) {
        const Lookahead::Wanted& w = la.wanted[done];
        const size_t key = ExpertManager::key(w.layer, w.x);
        if (w.by <= number || ex.slot_of[key] >= 0 || ex.ram.place_of[key] >= 0) continue;
        const int place = ex.ram.coldest_place(layer_expert_bytes(e.m.layers[w.layer]), UINT64_MAX, number, ex.freq);
        if (place < 0 || !submit_expert(e, w.layer, w.x, place)) continue;
        ex.ram.places[place].wanted_by = w.by;
        ex.ram.places[place].read_for = w.by;
        ++la.under_way;
        ++la.read;
    }
    la.wanted.erase(la.wanted.begin(), la.wanted.begin() + static_cast<std::ptrdiff_t>(done));
    return AK_OK;
}

// Waits until the GPU has posted the next layer to serve, `number`, which must be launched and flushed, or until the
// stand-in has served it or failed.
ak_status await_post(Q4Engine& e, const HybridPass& hp, uint64_t number) {
    auto t0 = std::chrono::steady_clock::now();
    auto check = t0 + kHostCheck;
    for (unsigned round = 1; hand_load(e.hy.h->posted) != number; ++round) {
        torsion::cpu::cpu_pause();
        if (round % 64 == 0) TRY(look_ahead(e, hp));
        if (round % 256 != 0) continue;
        if (gave_up(e)) return fail_gave_up(e);
        const auto now = std::chrono::steady_clock::now();
        if (now < check) continue;
        TRY(flush(e, e.stream));  // also reports a failed kernel
        if (hp.first + static_cast<uint64_t>(hp.served) != number || e.hy.failed != TORSION_OK) return AK_OK;
        if (now - t0 > kHostWait) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the GPU does not respond");
        // The time the driver kept this thread is not the GPU's.
        const auto back = std::chrono::steady_clock::now();
        t0 += back - now;
        check = back + kHostCheck;
    }
    return AK_OK;
}

// Turns the background copies that are done into hits. wait: all of them, waiting for the rest.
ak_status finish_promotions(Q4Engine& e, bool wait) {
    ExpertManager& ex = e.ex;
    while (!ex.promotions.empty()) {
        const ExpertManager::Promotion c = ex.promotions.front();
        const cudaEvent_t done = ex.ev_slot_ready[c.slot];
        cudaError_t q;
        {
            const Away away(e);  // the stand-in neither starts nor ends a copy
            q = wait ? cudaEventSynchronize(done) : cudaEventQuery(done);
        }
        if (q == cudaErrorNotReady) return AK_OK;
        TRY(ck(q));
        ex.end_promotion(c);
        ex.promotions.pop_front();
    }
    return AK_OK;
}

// An expert of the layer being served that is not in VRAM, and the staging slot holding its weights (-1: none).
struct Missed {
    int x;
    int stage;
};

// A layer that has been served.
struct Served {
    int layer = 0;
    uint64_t tick = 0;  // of its first use of an expert
    std::vector<Missed> missed;
};

// Starts background copies of a layer's missed experts to slots of experts used less: those of the file tier first,
// then the most used. Nothing on the GPU reads such a slot: the kernels of earlier layers are done, this layer does not
// use it (it was not used since `tick`), and later layers get their pointers from the cache as it is when they are
// served.
ak_status promote(Q4Engine& e, HybridPass& hp, Served& of) {
    ExpertManager& ex = e.ex;
    const int layer = of.layer;
    std::vector<Missed>& missed = of.missed;
    TRY(finish_promotions(e, false));
    // The stand-in has served since: the staging slots may hold other experts now, and the ticks are old.
    if (hp.served != layer + 1 || e.hy.failed != TORSION_OK) return AK_OK;
    // The budget is spread over the layers, or the first ones would use it up.
    const int NL = e.m.cfg.n_layers;
    const int budget = (e.hy.promote_max * (layer + 1) + NL - 1) / NL;
    if (hp.promoted >= budget || missed.empty()) return AK_OK;
    auto uses = [&](const Missed& m) { return ex.freq[ExpertManager::key(layer, m.x)]; };
    auto in_ram = [&](const Missed& m) { return ex.ram.find(ExpertManager::key(layer, m.x)) != nullptr; };
    auto free_stage = [&] {
        return static_cast<int>(std::find(ex.stage_busy, ex.stage_busy + kFileStage, false) - ex.stage_busy);
    };
    std::stable_sort(missed.begin(), missed.end(), [&](const Missed& a, const Missed& b) {
        return in_ram(a) != in_ram(b) ? in_ram(b) : uses(a) > uses(b);
    });
    // A copy holds on to its staging slot. Leave enough of them for the next reads, which may not wait for a copy.
    int stages = kFileStage - kNUsed;
    for (const bool busy : ex.stage_busy) stages -= busy ? 1 : 0;
    const uint64_t eb = layer_expert_bytes(e.m.layers[layer]);
    struct Copy {
        uint8_t* to;
        const uint8_t* from;
        cudaEvent_t done;
    };
    std::vector<Copy> copies;  // the last ones of ex.promotions
    copies.reserve(missed.size());
    int victim = ex.coldest_slot(of.tick);
    for (const Missed& m : missed) {
        if (victim < 0 || hp.promoted >= budget) break;
        if (ex.promotions.size() >= static_cast<size_t>(e.hy.promote_max)) break;
        const size_t key = ExpertManager::key(layer, m.x);
        if (ex.slot_of[key] >= 0) continue;  // its copy is still under way
        const uint8_t* ram = ex.ram.find(key);
        const bool staged = !ram || ex.ram.ordinary(key);
        if (staged && stages <= 0) continue;
        if (!ram && m.stage < 0) continue;
        if (ex.owner_layer[victim] >= 0) {
            const uint32_t owner = ex.freq[ExpertManager::key(ex.owner_layer[victim], ex.owner_exp[victim])];
            if (ex.freq[key] <= owner + (ram ? kRamPromoteMargin : 0)) continue;
        }
        // An expert in ordinary memory may take any slot no copy is reading, also one this layer read an expert of the
        // files into: the CPU is done with those, and their own copies, if any, came first and marked them busy.
        const int stage = !staged ? -1 : ram ? free_stage() : m.stage;
        if (staged && ram) stage_ram(ex, key, eb, stage);
        uint8_t* dst = ex.vram_blob + static_cast<uint64_t>(victim) * ex.slot_stride;
        const int place = staged ? -1 : ex.ram.place_of[key];
        // First what may throw: whatever is marked below is in `promotions`, where Call::abandon finds it.
        copies.push_back({dst, staged ? ex.h_fstage[stage] : ram, ex.ev_slot_ready[victim]});
        ex.promotions.push_back({victim, stage, place, false});
        ex.empty_slot(victim);
        ex.fill_slot(victim, layer, m.x);
        ex.slot_copying[victim] = 1;
        if (place >= 0) ex.ram.places[place].copying = true;
        if (ram) e.bytes_in[TORSION_TIER_RAM] += eb;
        if (staged) {
            ex.stage_busy[stage] = true;
            --stages;
        }
        ++hp.promoted;
        ++e.hy.promoted;
        victim = ex.coldest_slot(of.tick);
    }
    if (copies.empty()) return AK_OK;
    // Marked as under way, a copy keeps its slot and its source from everyone until finish_promotions has seen its end.
    size_t started = 0;
    ak_status st = AK_OK;
    {
        const Away away(e);
        for (const Copy& c : copies) {
            st = ck(cudaMemcpyAsync(c.to, c.from, eb, cudaMemcpyHostToDevice, e.copy_stream));
            if (st == AK_OK) st = ck(cudaEventRecord(c.done, e.copy_stream));
            if (st != AK_OK) break;
            ++started;
        }
    }
    const auto first = ex.promotions.end() - static_cast<std::ptrdiff_t>(copies.size());
    std::for_each(first, first + static_cast<std::ptrdiff_t>(started),
                  [](ExpertManager::Promotion& c) { c.started = true; });
    return st == AK_OK ? flush(e, e.copy_stream) : st;  // if it fails, so does the call, which empties the other slots
}

// A pseudo-random bit: splitmix64 of n.
bool coin(uint64_t n) {
    uint64_t z = (n + 1) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return ((z ^ (z >> 31)) & 1) != 0;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void run_jobs(Hybrid& hy) {
    if (hy.jobs.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    hy.pool->run(hy.jobs.data(), static_cast<int>(hy.jobs.size()));
    hy.cpu_ms += ms_since(t0);
    hy.jobs.clear();
}

// The host's part of the next layer, which the GPU has posted: tells the GPU which experts it has in VRAM and computes
// the others meanwhile. Does not call the driver.
ak_status serve_layer(Q4Engine& e, HybridPass& hp, Served* out) {
    Hybrid& hy = e.hy;
    ExpertManager& ex = e.ex;
    Handoff& h = *hy.h;
    const int layer = hp.served;
    const Layer& L = e.m.layers[layer];
    const uint64_t number = hp.first + static_cast<uint64_t>(layer);
    const int pairs = hp.T * kNUsed;
    const uint64_t layer_tick = ex.lfu_tick + 1;

    constexpr int kUnseen = -2;
    std::array<int, kNExp> slot;      // of each expert used here, -1 = not in VRAM
    slot.fill(kUnseen);
    std::array<int, kMaxPairs> ids;
    std::array<int, kMaxPairs> reads;  // experts to read from the files
    int n_reads = 0;
    std::array<int, kMaxPairs> waiting;  // the pairs that need them
    int n_waiting = 0;
    std::vector<Missed> missed;

    const ExpertLayout at = expert_layout(L);
    auto add_job = [&](int p, const uint8_t* w) {
        const int c = p / kNUsed;
        hy.jobs.push_back({{w, w + at.up, w + at.down},
                           {L.e_gate.code, L.e_up.code, L.e_down.code},
                           h.xq + static_cast<size_t>(c) * kD,
                           h.xd + static_cast<size_t>(c) * (kD / 32),
                           h.out + static_cast<size_t>(p) * kD});
    };

    // The GPU overwrites them after `table`.
    if (hp.predicts && layer > 0) take_predictions(e, hp, layer - 1);
    hy.jobs.clear();
    for (int p = 0; p < pairs; ++p) {
        const int x = static_cast<const volatile int*>(h.ids)[p];
        ids[p] = x;
        TRY(check_expert_id(x));
        const size_t key = ExpertManager::key(layer, x);
        const int place = ex.ram.place_of[key];  // where it is in RAM, or is being read to
        if (slot[x] == kUnseen) {
            ex.touch(key, e.lfu_age);
            slot[x] = ex.slot_of[key];
            if (slot[x] >= 0 && ex.slot_copying[slot[x]]) slot[x] = -1;
            if (slot[x] >= 0) {
                ex.slot_last[slot[x]] = ex.lfu_tick;
            } else {
                missed.push_back({x, -1});
            }
            if (place >= 0 && slot[x] < 0 && ex.ram.places[place].read_for == number) ++e.look.used;
        }
        const uint8_t* ram = ex.ram.find(key);
        count_uses(e, layer, slot[x] >= 0 ? TORSION_TIER_VRAM : ram ? TORSION_TIER_RAM : TORSION_TIER_FILE, 1);
        const bool scattered = hy.scatter && coin(hy.draws++);
        if (slot[x] >= 0 && !scattered) {
            h.ptrs[p] = ex.slot_ptr(slot[x]);
            continue;
        }
        h.ptrs[p] = nullptr;
        ++hy.cpu_uses;
        if (place >= 0) ex.ram.places[place].last = ex.lfu_tick;
        if (ram) {
            add_job(p, ram);
            continue;
        }
        if (std::find(reads.begin(), reads.begin() + n_reads, x) == reads.begin() + n_reads) reads[n_reads++] = x;
        waiting[n_waiting++] = p;
    }
    hand_store(h.table, number);

    auto add_jobs = [&](int x, const uint8_t* w) {
        for (int i = 0; i < n_waiting; ++i) {
            if (ids[waiting[i]] == x) add_job(waiting[i], w);
        }
    };
    // The experts the files have to give are asked for all at once, into the RAM tier, where they stay. They come while
    // the CPU computes the others. What the queue cannot do, for want of a place or because a read failed, is read
    // directly afterwards.
    const uint64_t eb = layer_expert_bytes(L);
    std::array<int, kMaxPairs> direct;
    int n_direct = 0;
    int n_queued = 0;
    for (int r = 0; r < n_reads; ++r) {
        const int x = reads[r];
        if (ex.ram.reading(ExpertManager::key(layer, x))) {  // predicted, and on its way
            reads[n_queued++] = x;
            continue;
        }
        ++e.direct_reads;
        const int place = ex.ram.coldest_place(eb, layer_tick, number, ex.freq);
        if (place >= 0 && submit_expert(e, layer, x, place)) {
            reads[n_queued++] = x;
        } else {
            direct[n_direct++] = x;
        }
    }
    run_jobs(hy);
    for (bool wait = false; n_queued > 0; wait = true) {
        const auto t0 = std::chrono::steady_clock::now();
        TRY(take_reads(e, wait ? kReadPollMs : 0));
        if (wait) e.file_wait_ms += ms_since(t0);
        int left = 0;
        for (int r = 0; r < n_queued; ++r) {
            const int x = reads[r];
            const size_t key = ExpertManager::key(layer, x);
            if (const uint8_t* w = ex.ram.find(key)) {
                if (wait) ++e.file_waits;
                add_jobs(x, w);
            } else if (ex.ram.reading(key)) {
                reads[left++] = x;
            } else {
                direct[n_direct++] = x;
            }
        }
        n_queued = left;
        // Reads that ended while the CPU computed held nothing up.
        if (n_queued + n_direct > 0) hy.awaits_files = true;
        if (gave_up(e)) return fail_gave_up(e);
        run_jobs(hy);
    }
    // One after the other, which is slower than through the queue. That is rare with a RAM tier; without one it is how
    // every expert that is missing in VRAM is read.
    if (n_direct > 0) hy.awaits_files = true;
    e.file_waits += static_cast<uint64_t>(n_direct);
    int fi = -1;
    for (int r = 0; r < n_direct; ++r) {
        if (gave_up(e)) return fail_gave_up(e);  // the rest would be read in vain
        const int x = direct[r];
        const size_t key = ExpertManager::key(layer, x);
        const int place = ex.ram.coldest_place(eb, layer_tick, number, ex.freq);
        const uint8_t* w = nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        if (place >= 0) {
            ex.ram.empty(place);
            TRY(read_expert(e.io, L, x, ex.ram.places[place].at));
            ex.ram.fill(place, key, ex.lfu_tick);
            w = ex.ram.places[place].at;
        } else {
            // The next free staging slot. If more experts are read than there are, the first ones lose theirs.
            for (int i = 0; i < kFileStage; ++i) {
                fi = (fi + 1) % kFileStage;
                if (!ex.stage_busy[fi]) break;
            }
            if (ex.stage_busy[fi]) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: no free staging");
            for (Missed& m : missed) {
                if (m.stage == fi) m.stage = -1;
                if (m.x == x) m.stage = fi;
            }
            TRY(read_expert(e.io, L, x, ex.h_fstage[fi]));
            w = ex.h_fstage[fi];
        }
        e.file_wait_ms += ms_since(t0);
        e.bytes_in[TORSION_TIER_FILE] += eb;
        add_jobs(x, w);
        run_jobs(hy);
    }
    hand_store(h.outputs, number);
    if (!gave_up(e)) hy.awaits_files = false;
    ++hp.served;
    *out = {layer, layer_tick, std::move(missed)};
    return AK_OK;
}

// What the stand-in does: serves the layers launched so far as the GPU posts them, until the caller's thread is back.
// If the GPU does not post one soon, it is still computing or not launched yet; there is another call then.
void serve_instead(Q4Engine& e) {
    Hybrid& hy = e.hy;
    if (!hy.running || hy.failed != TORSION_OK) return;
    HybridPass& hp = *hy.running;
    torsion::cpu::set_default_float_env();
    const torsion_status st = torsion_guard([&]() -> torsion_status {
        while (hp.served < hp.launched) {
            const uint64_t number = hp.first + static_cast<uint64_t>(hp.served);
            const auto t0 = std::chrono::steady_clock::now();
            while (hand_load(hy.h->posted) != number) {
                if (hy.stand_in->wanted() || std::chrono::steady_clock::now() - t0 > kPatience) return TORSION_OK;
                torsion::cpu::cpu_pause();
            }
            if (hy.stand_in->wanted() || gave_up(e)) return TORSION_OK;
            Served unused;
            TRY(serve_layer(e, hp, &unused));
        }
        return TORSION_OK;
    });
    // A wait that was given up is for the caller's thread to find: it stays given up.
    if (st == TORSION_OK || std::exchange(hy.timed_out, false)) return;
    hy.failed = st;
    hy.failure = torsion_last_error();
    hand_store(hy.h->aborted, hy.pass);  // or the driver, and with it the caller's thread, would wait for the GPU
}

// Serves the launched layers in order: those already posted, and the next ones too until at most `lead` are left.
ak_status serve(Q4Engine& e, HybridPass& hp, int lead) {
    for (;;) {
        if (e.hy.failed != TORSION_OK) return torsion_fail(e.hy.failed, "%s", e.hy.failure.c_str());
        if (hp.served == hp.launched) return AK_OK;
        const int layer = hp.served;
        const uint64_t number = hp.first + static_cast<uint64_t>(layer);
        if (hand_load(e.hy.h->posted) != number) {
            TRY(look_ahead(e, hp));
            if (hp.launched - hp.served <= lead) return AK_OK;
            TRY(ck(cudaGetLastError()));  // a launch that failed: its layer may never be posted
            if (hp.flushed < hp.launched) {
                TRY(flush(e, e.stream));
                hp.flushed = hp.launched;
                continue;
            }
            TRY(await_post(e, hp, number));
            if (hp.served != layer || e.hy.failed != TORSION_OK) continue;
        }
        if (gave_up(e)) return fail_gave_up(e);
        Served done;
        TRY(serve_layer(e, hp, &done));
        TRY(promote(e, hp, done));
    }
}

// One prefill or forward call. However it ends, the pool's workers go to sleep. If it fails, every queued wait is
// released, the reads under way are ended and both streams run empty first, so that the next call finds the buffers
// unused.
class Call {
public:
    explicit Call(Q4Engine& engine) : e(engine) { begin(); }
    ~Call() {
        if (!ok) {
            abandon();
            cudaGetLastError();  // a failed launch would fail the next call as well
        }
        if (e.hy.pool) e.hy.pool->end();
    }
    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;
    bool ok = false;

    // After a failure: true if the call may be begun again, because all that went wrong is that the GPU gave up a wait.
    // Nothing of the first try is under way then. Leaves the error message as it is.
    bool start_over() {
        if (!e.hy.timed_out || cudaPeekAtLastError() != cudaSuccess || !abandon()) return false;
        if (cudaStreamQuery(e.stream) != cudaSuccess || cudaStreamQuery(e.copy_stream) != cudaSuccess) return false;
        if (e.hy.pool) e.hy.pool->end();  // the second try has no work for it, and may take long
        begin();
        return true;
    }

private:
    void begin() {
        e.hy.call = e.hy.last_layer + 1;
        e.hy.awaits_files = false;
        e.hy.timed_out = false;
    }

    // Sets no error message: the caller has the one that matters. False if the GPU does not finish.
    bool abandon() {
        if (e.stuck) return false;
        if (e.hy.h) hand_store(e.hy.h->aborted, e.hy.pass);
        stop_reads(e);
        if (!wait_idle(e.stream) || !wait_idle(e.copy_stream)) {
            e.stuck = true;
            return false;
        }
        ExpertManager& ex = e.ex;
        for (const ExpertManager::Promotion& c : ex.promotions) {
            // The event of a copy that was never started may tell of an older one that is done.
            if (!c.started || cudaEventQuery(ex.ev_slot_ready[c.slot]) != cudaSuccess) ex.empty_slot(c.slot);
            ex.end_promotion(c);
        }
        ex.promotions.clear();
        return true;
    }

    Q4Engine& e;
};

}  // namespace
