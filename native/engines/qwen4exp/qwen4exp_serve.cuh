#pragma once

// The host side of the hybrid pass (qwen4exp_hybrid.cuh has the GPU's): up to kMaxCols columns, experts missing in VRAM
// computed on the CPU. The engine launches the kernels of a layer and calls serve, which answers the layers posted.

#include "qwen4exp_engine.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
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
    int launched = 0, served = 0;
    int flushed = 0;     // layers launched at the last flush
    int promoted = 0;    // background copies started by this pass
    bool predicts = false;  // its layers predict the experts of later ones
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

ak_status fail_gave_up() {
    return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the GPU gave up waiting for experts after %.1f s",
                        static_cast<double>(kHandWaitNs) * 1e-9);
}

// Makes the driver start what is queued on a stream.
ak_status flush(cudaStream_t s) {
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

// Waits until the GPU has posted the next layer to serve, `number`, which must be launched and flushed.
ak_status await_post(Q4Engine& e, const HybridPass& hp, uint64_t number) {
    const auto t0 = std::chrono::steady_clock::now();
    auto check = t0 + kHostCheck;
    for (unsigned round = 1; hand_load(e.hy.h->posted) != number; ++round) {
        torsion::cpu::cpu_pause();
        if (round % 64 == 0) TRY(look_ahead(e, hp));
        if (round % 256 != 0) continue;
        if (gave_up(e)) return fail_gave_up();
        const auto now = std::chrono::steady_clock::now();
        if (now < check) continue;
        TRY(flush(e.stream));  // also reports a failed kernel
        if (now - t0 > kHostWait) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the GPU does not respond");
        check = now + kHostCheck;
    }
    return AK_OK;
}

// Turns the background copies that are done into hits. wait: all of them, waiting for the rest.
ak_status finish_promotions(ExpertManager& ex, bool wait) {
    while (!ex.promotions.empty()) {
        const ExpertManager::Promotion c = ex.promotions.front();
        const cudaEvent_t done = ex.ev_slot_ready[c.slot];
        const cudaError_t q = wait ? cudaEventSynchronize(done) : cudaEventQuery(done);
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

// Starts background copies of a layer's missed experts to slots of experts used less: those of the file tier first,
// then the most used. Nothing on the GPU reads such a slot: the kernels of earlier layers are done, this layer does not
// use it (it was not used since tick `layer_tick`), and later layers get their pointers from the cache as it is when
// they are served.
ak_status promote(Q4Engine& e, HybridPass& hp, int layer, uint64_t layer_tick, std::vector<Missed>& missed) {
    ExpertManager& ex = e.ex;
    TRY(finish_promotions(ex, false));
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
    const int before = hp.promoted;
    int victim = ex.coldest_slot(layer_tick);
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
        ex.empty_slot(victim);
        uint8_t* dst = ex.vram_blob + static_cast<uint64_t>(victim) * ex.slot_stride;
        TRY(ck(cudaMemcpyAsync(dst, staged ? ex.h_fstage[stage] : ram, eb, cudaMemcpyHostToDevice,
                               e.copy_stream)));
        TRY(ck(cudaEventRecord(ex.ev_slot_ready[victim], e.copy_stream)));
        ex.fill_slot(victim, layer, m.x);
        ex.slot_copying[victim] = 1;
        const int place = staged ? -1 : ex.ram.place_of[key];
        if (place >= 0) ex.ram.places[place].copying = true;
        ex.promotions.push_back({victim, stage, place});
        if (ram) e.bytes_in[TORSION_TIER_RAM] += eb;
        if (staged) {
            ex.stage_busy[stage] = true;
            --stages;
        }
        ++hp.promoted;
        ++e.hy.promoted;
        victim = ex.coldest_slot(layer_tick);
    }
    return hp.promoted > before ? flush(e.copy_stream) : AK_OK;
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

// The host's part of the next layer, which the GPU has posted: tells the GPU which experts it has in VRAM, computes
// the others meanwhile, and then starts background copies.
ak_status serve_layer(Q4Engine& e, HybridPass& hp) {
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
        if (gave_up(e)) return fail_gave_up();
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
        run_jobs(hy);
    }
    e.file_waits += static_cast<uint64_t>(n_direct);
    int fi = -1;
    for (int r = 0; r < n_direct; ++r) {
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

    return promote(e, hp, layer, layer_tick, missed);
}

// Serves the launched layers in order: those already posted, and the next ones too until at most `lead` are left.
ak_status serve(Q4Engine& e, HybridPass& hp, int lead) {
    for (; hp.served < hp.launched; ++hp.served) {
        const uint64_t number = hp.first + static_cast<uint64_t>(hp.served);
        if (hand_load(e.hy.h->posted) != number) {
            TRY(look_ahead(e, hp));
            if (hp.launched - hp.served <= lead) break;
            TRY(ck(cudaGetLastError()));  // a launch that failed: its layer may never be posted
            if (hp.flushed < hp.launched) {
                TRY(flush(e.stream));
                hp.flushed = hp.launched;
            }
            TRY(await_post(e, hp, number));
        }
        if (gave_up(e)) return fail_gave_up();
        TRY(serve_layer(e, hp));
    }
    return AK_OK;
}

// One prefill or forward call. However it ends, the pool's workers go to sleep. If it fails, every queued wait is
// released, the reads under way are ended and both streams run empty first, so that the next call finds the buffers
// unused.
class Call {
public:
    explicit Call(Q4Engine& engine) : e(engine) { e.hy.call = e.hy.last_layer + 1; }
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

private:
    // Sets no error message: the caller has the one that matters.
    void abandon() {
        if (e.hy.h) hand_store(e.hy.h->aborted, e.hy.pass);
        e.reads.cancel();
        e.ex.ram.drop_reads();
        e.look.stop();
        if (!wait_idle(e.stream) || !wait_idle(e.copy_stream)) {
            e.stuck = true;
            return;
        }
        ExpertManager& ex = e.ex;
        for (const ExpertManager::Promotion& c : ex.promotions) {
            if (cudaEventQuery(ex.ev_slot_ready[c.slot]) != cudaSuccess) ex.empty_slot(c.slot);
            ex.end_promotion(c);
        }
        ex.promotions.clear();
    }

    Q4Engine& e;
};

}  // namespace
