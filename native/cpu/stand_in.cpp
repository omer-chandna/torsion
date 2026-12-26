// The stand-in of stand_in.h, and its C entry points of torsion/cpu.h.
//
// `turn_` is the turn. `trips_` counts the owner's comings and goings: odd while it is away. The thread looks at it
// every `patience` and steps in when the owner is away on the same trip as at the last look. It checks that again with
// the turn in hand: the owner ends a trip only after it has taken the turn back.

#include "cpu/stand_in.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

#include "core/error.h"
#include "torsion/cpu.h"

namespace torsion::cpu {

struct StandIn::Impl {
    void watch();

    std::chrono::milliseconds patience;
    std::function<void()> work;

    std::mutex turn_;
    std::atomic<uint64_t> trips_{0};
    std::atomic<bool> wanted_{false};

    std::mutex mutex_;  // of what follows
    std::condition_variable wake_;
    bool on_ = false;  // between begin and end
    bool asleep_ = false;  // until the next begin
    bool quit_ = false;
    std::thread thread_;
};

void StandIn::Impl::watch() {
    uint64_t last = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (on_) {
                wake_.wait_for(lock, patience, [this] { return quit_; });
            } else {
                asleep_ = true;
                wake_.wait(lock, [this] { return on_ || quit_; });
                asleep_ = false;
            }
            if (quit_) return;
        }
        const uint64_t trip = trips_.load(std::memory_order_relaxed);
        if (trip != std::exchange(last, trip) || trip % 2 == 0) continue;
        const std::unique_lock<std::mutex> turn(turn_, std::try_to_lock);
        if (turn && trips_.load(std::memory_order_relaxed) == trip) work();
    }
}

StandIn::StandIn(std::chrono::milliseconds patience, std::function<void()> work) : impl_(new Impl) {
    impl_->patience = patience;
    impl_->work = std::move(work);
    try {
        impl_->thread_ = std::thread([impl = impl_.get()] { impl->watch(); });
    } catch (const std::exception&) {
        // No more threads to be had.
    }
}

StandIn::~StandIn() {
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex_);
        impl_->quit_ = true;
    }
    impl_->wake_.notify_all();
    if (impl_->thread_.joinable()) impl_->thread_.join();
}

void StandIn::begin() {
    impl_->turn_.lock();
    bool asleep = false;
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex_);
        impl_->on_ = true;
        asleep = impl_->asleep_;
    }
    if (asleep) impl_->wake_.notify_all();
}

void StandIn::end() {
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex_);
        impl_->on_ = false;
    }
    impl_->turn_.unlock();
}

void StandIn::leave() {
    impl_->trips_.fetch_add(1, std::memory_order_relaxed);
    impl_->turn_.unlock();
}

void StandIn::come_back() {
    if (!impl_->turn_.try_lock()) {
        impl_->wanted_.store(true, std::memory_order_relaxed);
        impl_->turn_.lock();
        impl_->wanted_.store(false, std::memory_order_relaxed);
    }
    impl_->trips_.fetch_add(1, std::memory_order_relaxed);
}

bool StandIn::wanted() const { return impl_->wanted_.load(std::memory_order_relaxed); }

}  // namespace torsion::cpu

struct torsion_cpu_stand_in {
    torsion_cpu_stand_in(int32_t patience_ms, void (*work)(void*, const torsion_cpu_stand_in*), void* ctx)
        : stand_in(std::chrono::milliseconds(patience_ms), [work, ctx, this] { work(ctx, this); }) {}
    torsion::cpu::StandIn stand_in;
};

extern "C" torsion_status torsion_cpu_stand_in_create(int32_t patience_ms,
                                                      void (*work)(void* ctx, const torsion_cpu_stand_in* s), void* ctx,
                                                      torsion_cpu_stand_in** out) {
    return torsion_guard([&]() -> torsion_status {
        if (!work || !out || patience_ms < 1) return torsion_fail(TORSION_ERR_INVALID, "stand-in: bad argument");
        *out = new torsion_cpu_stand_in(patience_ms, work, ctx);
        return TORSION_OK;
    });
}

extern "C" void torsion_cpu_stand_in_destroy(torsion_cpu_stand_in* s) { delete s; }
extern "C" void torsion_cpu_stand_in_begin(torsion_cpu_stand_in* s) { s->stand_in.begin(); }
extern "C" void torsion_cpu_stand_in_end(torsion_cpu_stand_in* s) { s->stand_in.end(); }
extern "C" void torsion_cpu_stand_in_leave(torsion_cpu_stand_in* s) { s->stand_in.leave(); }
extern "C" void torsion_cpu_stand_in_come_back(torsion_cpu_stand_in* s) { s->stand_in.come_back(); }
extern "C" int32_t torsion_cpu_stand_in_wanted(const torsion_cpu_stand_in* s) { return s->stand_in.wanted() ? 1 : 0; }
