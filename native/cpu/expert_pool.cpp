// The worker pool of expert_pool.h, and its C entry points of torsion/cpu.h.
//
// A batch is cut into pieces of a few rows, numbered: first the gate and up products of all jobs, then the down products
// of all jobs. Threads claim pieces in this order by counting `unclaimed_` down, and count the finished ones in
// `finished_`. There is no barrier in between: whoever finishes the last gate or up piece of a job computes its
// activation and marks the job `activated`; a down piece waits for that mark. The wait ends, because a down piece is
// claimed only after every gate and up piece has been, and the threads that hold those wait for nothing.
//
// `unclaimed_` is also what publishes a batch, and there is no other sign of a new one:
//   - run fills in the batch, then stores the number of pieces (release). A claim (acquire) that gets a piece reads that
//     store or a claim after it, so the thread sees the batch.
//   - run returns only when all pieces are finished, so the batch stands still for as long as anyone holds a piece.
//     Without a piece no thread may look at it.
//   - A worker that comes late, even one that read a positive count of an earlier batch, claims either nothing or a
//     piece of the current batch. Nobody waits for a worker that holds no piece.

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE  // pthread_setaffinity_np, sched_getcpu, CPU_SET
#endif

#include "cpu/expert_pool.h"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "core/error.h"
#include "cpu/expert_kernels.h"
#include "torsion/cpu.h"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#elif defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>

#include <cstdio>
#endif

namespace torsion::cpu {
namespace {

// ---- Physical cores: none are listed where threads cannot be pinned, and pinning may fail without harm.

#if defined(_WIN32)

using Core = GROUP_AFFINITY;
using Cpu = PROCESSOR_NUMBER;

// The cores this process may use, fastest kind first.
std::vector<Core> physical_cores() {
    DWORD size = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &size);
    std::vector<char> buffer(size);
    auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    if (size == 0 || !GetLogicalProcessorInformationEx(RelationProcessorCore, info, &size)) return {};
    // Both masks are 0 for a process in several processor groups, which then has no mask to respect.
    DWORD_PTR allowed = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system)) allowed = 0;

    std::vector<std::pair<int, Core>> found;
    for (DWORD at = 0; at < size;) {
        info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + at);
        Core core = {};
        core.Group = info->Processor.GroupMask[0].Group;
        core.Mask = info->Processor.GroupMask[0].Mask;
        if (allowed != 0) core.Mask &= allowed;
        if (core.Mask != 0) found.emplace_back(info->Processor.EfficiencyClass, core);
        at += info->Size;
    }
    std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Core> cores;
    for (const auto& f : found) cores.push_back(f.second);
    return cores;
}

Cpu current_cpu() {
    Cpu cpu;
    GetCurrentProcessorNumberEx(&cpu);
    return cpu;
}

bool contains(const Core& core, const Cpu& cpu) {
    return cpu.Group == core.Group && ((core.Mask >> cpu.Number) & 1) != 0;
}

void pin(std::thread& thread, const Core& core) { SetThreadGroupAffinity(thread.native_handle(), &core, nullptr); }

#elif defined(__linux__)

using Core = cpu_set_t;
using Cpu = int;

// The cores this process may use, in the order of their first CPU: where cores differ, the fast ones usually come first.
std::vector<Core> physical_cores() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return {};
    std::vector<std::pair<int, Core>> found;  // with the core's first CPU, which names it
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        int first = cpu;
        if (std::FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%d", &first) != 1) first = cpu;
            std::fclose(f);
        }
        auto core = std::find_if(found.begin(), found.end(), [&](const auto& c) { return c.first == first; });
        if (core == found.end()) {
            cpu_set_t none;
            CPU_ZERO(&none);
            core = found.emplace(found.end(), first, none);
        }
        CPU_SET(cpu, &core->second);
    }
    std::vector<Core> cores;
    for (const auto& f : found) cores.push_back(f.second);
    return cores;
}

Cpu current_cpu() { return sched_getcpu(); }
bool contains(const Core& core, Cpu cpu) { return cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &core); }
void pin(std::thread& thread, const Core& core) { pthread_setaffinity_np(thread.native_handle(), sizeof core, &core); }

#else

struct Core {};
struct Cpu {};
std::vector<Core> physical_cores() { return {}; }
Cpu current_cpu() { return {}; }
bool contains(const Core&, const Cpu&) { return false; }
void pin(std::thread&, const Core&) {}

#endif

// Round to nearest, keep subnormals. A new thread starts so on Windows, but on Linux with the settings of its creator.
void set_default_float_env() {
    std::fesetenv(FE_DFL_ENV);
    // The flush-to-zero bits are no part of the C standard's environment: older C libraries leave them as they are.
#if defined(_M_X64) || defined(__x86_64__)
    _mm_setcsr(0x1F80);
#elif defined(__aarch64__) && !defined(_MSC_VER)
    __asm__ volatile("msr fpcr, %0" : : "r"(uint64_t{0}));
#endif
}

// ---- Waiting

// One round of a spinning wait. Now and then it offers the CPU to other threads: with more threads than free cores, the
// one waited for may need it.
class Spin {
public:
    void wait() {
        cpu_pause();
        if (++rounds_ % 1024 == 0) std::this_thread::yield();
    }

private:
    unsigned rounds_ = 0;
};

// ---- Pieces

constexpr int kDim = 2048, kFfn = 512;
// Rows of a piece, about 2 us of work each: small, because at the end of a batch threads wait for the last one.
constexpr int kProductRows = 32, kDownRows = 128;
constexpr int kProductPieces = 2 * (kFfn / kProductRows), kDownPieces = kDim / kDownRows;  // per job

struct alignas(64) Column {
    ActBlock acts[kDim / 256];
};

struct alignas(64) JobScratch {
    float gate[kFfn], up[kFfn];
    int8_t q[kFfn];
    float d[kFfn / 32];
    ActBlock down_acts[kFfn / 256];
    const ActBlock* acts;            // of the job's column
    std::atomic<int> products_left;  // gate and up pieces not finished
    std::atomic<bool> activated;     // q, d and down_acts are ready
};

}  // namespace

struct ExpertPool::Impl {
    explicit Impl(int threads);
    ~Impl();

    void begin();
    void end();
    void run(const ExpertJob* jobs, int n);
    int threads() const { return static_cast<int>(workers_.size()) + 1; }

private:
    enum class State { Parked, Spinning, Quit };
    static constexpr int kNobody = -1;

    void set_state(State state);
    void worker();
    size_t callers_core() const;
    void leave_callers_core();
    void prepare(const ExpertJob* jobs, int n);
    bool work_on_a_piece();
    void product_piece(int64_t piece);
    void down_piece(int64_t piece);

    const Isa isa_ = best_isa();

    // The batch. Written by run alone, while no piece is claimed.
    const ExpertJob* jobs_ = nullptr;
    int64_t product_pieces_ = 0, pieces_ = 0;
    std::unique_ptr<JobScratch[]> scratch_;
    std::unique_ptr<Column[]> columns_;
    int capacity_ = 0;  // of both, in jobs

    // On cache lines of their own: every thread writes the first two all the time, and the workers poll state_.
    alignas(64) std::atomic<int64_t> unclaimed_{0};  // below 0 when several threads asked for the last piece
    alignas(64) std::atomic<int64_t> finished_{0};
    alignas(64) std::atomic<State> state_{State::Parked};  // changed only with mutex_ held

    alignas(64) std::mutex mutex_;
    std::condition_variable wake_;

    // Used by the caller's thread alone.
    std::vector<std::thread> workers_;
    const std::vector<Core> cores_ = physical_cores();
    std::vector<int> worker_on_;  // per core, its worker or kNobody
    size_t callers_core_;         // when last looked at; cores_.size() if unknown
};

ExpertPool::Impl::Impl(int threads) : worker_on_(cores_.size(), kNobody), callers_core_(callers_core()) {
    const int count = std::max(threads, 1) - 1;
    workers_.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        try {
            workers_.emplace_back([this] { worker(); });
        } catch (const std::exception&) {
            break;  // no more threads to be had
        }
    }
    // The caller's core comes last. Workers beyond the number of cores stay unpinned.
    const size_t n = cores_.size();
    const size_t skip = std::min(callers_core_, n);
    for (size_t i = 0; i < std::min(workers_.size(), n); ++i) {
        size_t core = i < skip ? i : i + 1;
        if (core >= n) core = skip < n ? skip : i;
        pin(workers_[i], cores_[core]);
        worker_on_[core] = static_cast<int>(i);
    }
}

ExpertPool::Impl::~Impl() {
    set_state(State::Quit);
    for (std::thread& t : workers_) t.join();
}

void ExpertPool::Impl::set_state(State state) {
    {
        // With the lock, a worker is either before its check of state_ and sees the new one, or already waiting and gets
        // the notification.
        const std::lock_guard<std::mutex> lock(mutex_);
        state_.store(state, std::memory_order_relaxed);
    }
    if (state != State::Parked) wake_.notify_all();
}

void ExpertPool::Impl::begin() {
    leave_callers_core();
    set_state(State::Spinning);
}

void ExpertPool::Impl::end() { set_state(State::Parked); }

void ExpertPool::Impl::worker() {
    set_default_float_env();
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this] { return state_.load(std::memory_order_relaxed) != State::Parked; });
            if (state_.load(std::memory_order_relaxed) == State::Quit) return;
        }
        Spin spin;
        while (state_.load(std::memory_order_relaxed) == State::Spinning) {
            if (work_on_a_piece()) {
                spin = Spin();
            } else {
                spin.wait();
            }
        }
    }
}

size_t ExpertPool::Impl::callers_core() const {
    const Cpu cpu = current_cpu();
    size_t core = 0;
    while (core < cores_.size() && !contains(cores_[core], cpu)) ++core;
    return core;
}

// The caller is not pinned, and the OS may move it to the core of a worker that spins there. Both would then run at half
// speed until one of them sleeps, so the worker goes to a free core if there is one.
void ExpertPool::Impl::leave_callers_core() {
    if (workers_.empty()) return;
    if (callers_core_ < cores_.size() && contains(cores_[callers_core_], current_cpu())) return;
    callers_core_ = callers_core();
    if (callers_core_ == cores_.size() || worker_on_[callers_core_] == kNobody) return;
    for (size_t core = 0; core < cores_.size(); ++core) {
        if (worker_on_[core] != kNobody) continue;
        std::swap(worker_on_[core], worker_on_[callers_core_]);
        pin(workers_[static_cast<size_t>(worker_on_[core])], cores_[core]);
        return;
    }
}

void ExpertPool::Impl::run(const ExpertJob* jobs, int n) {
    if (n <= 0) return;
    prepare(jobs, n);
    const bool asleep = state_.load(std::memory_order_relaxed) == State::Parked;
    if (asleep) {
        begin();
    } else {
        leave_callers_core();
    }
    unclaimed_.store(pieces_, std::memory_order_release);
    while (work_on_a_piece()) {
    }
    Spin spin;
    // Acquire, so that the outputs are visible to the caller.
    while (finished_.load(std::memory_order_acquire) != pieces_) spin.wait();
    if (asleep) end();
}

void ExpertPool::Impl::prepare(const ExpertJob* jobs, int n) {
    if (n > capacity_) {
        const int capacity = std::max(n, 16);
        std::unique_ptr<JobScratch[]> scratch(new JobScratch[capacity]);
        std::unique_ptr<Column[]> columns(new Column[capacity]);
        scratch_ = std::move(scratch);
        columns_ = std::move(columns);
        capacity_ = capacity;
    }
    jobs_ = jobs;
    product_pieces_ = int64_t{n} * kProductPieces;
    pieces_ = product_pieces_ + int64_t{n} * kDownPieces;
    finished_.store(0, std::memory_order_relaxed);

    int columns = 0;
    for (int i = 0; i < n; ++i) {
        JobScratch& s = scratch_[i];
        s.products_left.store(kProductPieces, std::memory_order_relaxed);
        s.activated.store(false, std::memory_order_relaxed);
        // The jobs of one column usually follow each other.
        int j = i - 1;
        while (j >= 0 && (jobs[j].xq != jobs[i].xq || jobs[j].xd != jobs[i].xd)) --j;
        if (j >= 0) {
            s.acts = scratch_[j].acts;
            continue;
        }
        ActBlock* acts = columns_[columns++].acts;
        prepare_acts(jobs[i].xq, jobs[i].xd, kDim, acts);
        s.acts = acts;
    }
}

// Claims a piece and computes it; false if there is none.
bool ExpertPool::Impl::work_on_a_piece() {
    // Look first: counting down where nothing is left would take the cache line from everyone all the time.
    if (unclaimed_.load(std::memory_order_relaxed) <= 0) return false;
    const int64_t left = unclaimed_.fetch_sub(1, std::memory_order_acquire);
    if (left <= 0) return false;
    const int64_t piece = pieces_ - left;
    if (piece < product_pieces_) {
        product_piece(piece);
    } else {
        down_piece(piece - product_pieces_);
    }
    // The last access: with all pieces finished, run returns and the batch is gone.
    finished_.fetch_add(1, std::memory_order_release);
    return true;
}

void ExpertPool::Impl::product_piece(int64_t piece) {
    const ExpertJob& job = jobs_[piece / kProductPieces];
    JobScratch& s = scratch_[piece / kProductPieces];
    const int at = static_cast<int>(piece % kProductPieces);
    const int matrix = at / (kProductPieces / 2);  // gate, then up
    const int row = at % (kProductPieces / 2) * kProductRows;
    gemv(isa_, job.code[matrix], job.w[matrix], s.acts, job.xq, job.xd, matrix == 0 ? s.gate : s.up, row,
         row + kProductRows, kDim);
    // Release what this piece wrote; acquire, in the last one, what the others did.
    if (s.products_left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    expert_swiglu_quant(isa_, s.gate, s.up, s.q, s.d, kFfn);
    prepare_acts(s.q, s.d, kFfn, s.down_acts);
    s.activated.store(true, std::memory_order_release);
}

void ExpertPool::Impl::down_piece(int64_t piece) {
    const ExpertJob& job = jobs_[piece / kDownPieces];
    const JobScratch& s = scratch_[piece / kDownPieces];
    Spin spin;
    while (!s.activated.load(std::memory_order_acquire)) spin.wait();
    const int row = static_cast<int>(piece % kDownPieces) * kDownRows;
    gemv(isa_, job.code[2], job.w[2], s.down_acts, s.q, s.d, job.out, row, row + kDownRows, kFfn);
}

void cpu_pause() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#elif defined(_MSC_VER)
    __yield();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

int physical_core_count() {
    const size_t cores = physical_cores().size();
    return static_cast<int>(cores > 0 ? cores : std::max(1u, std::thread::hardware_concurrency()));
}

ExpertPool::ExpertPool(int threads) : impl_(new Impl(threads)) {}
ExpertPool::~ExpertPool() = default;
void ExpertPool::begin() { impl_->begin(); }
void ExpertPool::end() { impl_->end(); }
void ExpertPool::run(const ExpertJob* jobs, int n) { impl_->run(jobs, n); }
int ExpertPool::threads() const { return impl_->threads(); }

}  // namespace torsion::cpu

struct torsion_cpu_pool {
    explicit torsion_cpu_pool(int threads) : pool(threads) {}
    torsion::cpu::ExpertPool pool;
};

extern "C" torsion_status torsion_cpu_pool_create(int32_t threads, torsion_cpu_pool** out) {
    return torsion_guard([&]() -> torsion_status {
        if (!out) return torsion_fail(TORSION_ERR_INVALID, "null argument");
        *out = nullptr;
        if (threads < 1 || threads > 1024) return torsion_fail(TORSION_ERR_INVALID, "%d threads", threads);
        *out = new torsion_cpu_pool(threads);
        return TORSION_OK;
    });
}

extern "C" void torsion_cpu_pool_destroy(torsion_cpu_pool* pool) { delete pool; }

extern "C" int32_t torsion_cpu_pool_threads(const torsion_cpu_pool* pool) { return pool ? pool->pool.threads() : 0; }

extern "C" torsion_status torsion_cpu_pool_begin(torsion_cpu_pool* pool) {
    return torsion_guard([&]() -> torsion_status {
        if (!pool) return torsion_fail(TORSION_ERR_INVALID, "null argument");
        pool->pool.begin();
        return TORSION_OK;
    });
}

extern "C" torsion_status torsion_cpu_pool_end(torsion_cpu_pool* pool) {
    return torsion_guard([&]() -> torsion_status {
        if (!pool) return torsion_fail(TORSION_ERR_INVALID, "null argument");
        pool->pool.end();
        return TORSION_OK;
    });
}

extern "C" torsion_status torsion_cpu_pool_run(torsion_cpu_pool* pool, const torsion_cpu_expert_job* jobs, int32_t n) {
    using namespace torsion::cpu;
    return torsion_guard([&]() -> torsion_status {
        if (!pool || (n > 0 && !jobs)) return torsion_fail(TORSION_ERR_INVALID, "null argument");
        if (n < 0) return torsion_fail(TORSION_ERR_INVALID, "%d jobs", n);
        std::vector<ExpertJob> batch;
        batch.reserve(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            const torsion_cpu_expert_job& j = jobs[i];
            if (!j.w[0] || !j.w[1] || !j.w[2] || !j.xq || !j.xd || !j.out) {
                return torsion_fail(TORSION_ERR_INVALID, "job %d has a null pointer", i);
            }
            for (const int32_t code : j.code) {
                if (!is_expert_format(code)) return torsion_fail(TORSION_ERR_INVALID, "weight format code %d", code);
            }
            batch.push_back({{j.w[0], j.w[1], j.w[2]}, {j.code[0], j.code[1], j.code[2]}, j.xq, j.xd, j.out});
        }
        pool->pool.run(batch.data(), n);
        return TORSION_OK;
    });
}
