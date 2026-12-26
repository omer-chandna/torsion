// Internal: an engine's side of the read queue in torsion_host_io.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

#include "error.h"
#include "torsion/engine.h"

namespace torsion {

// The requests one engine has in the queue of its host. It knows whether any are under way, so that none outlives the
// memory it writes to: before a destination is freed or used for something else, either under_way() is false or cancel()
// has returned. The destructor cancels. For one thread at a time.
class HostReads {
public:
    HostReads() = default;
    ~HostReads() { cancel(); }
    HostReads(const HostReads &) = delete;
    HostReads &operator=(const HostReads &) = delete;

    // limit: how long polls may wait in all, without any request ending, before the host counts as stuck. The time
    // between polls does not count: requests may stay under way while the engine has nothing to do.
    void open(const torsion_host_io &io, std::chrono::seconds limit) {
        io_ = io;
        limit_ = limit;
    }

    bool under_way() const { return under_way_ > 0; }

    torsion_status submit(int32_t file, uint64_t offset, uint64_t len, void *dst, uint64_t tag) {
        if (broken_) return torsion_fail(TORSION_ERR_IO, "the host's read queue has failed");
        const torsion_status st = io_.submit(io_.ctx, file, offset, len, dst, tag);
        if (st != TORSION_OK)
            return torsion_fail(st, "the host refused to read %llu bytes at %llu of shard %d",
                                static_cast<unsigned long long>(len), static_cast<unsigned long long>(offset), file);
        if (under_way_++ == 0) waited_ = {};
        return TORSION_OK;
    }

    // Takes requests that have ended, waiting up to wait_ms for the first, and calls ended(tag, status) for each. What
    // the failure of a request means is for the caller to say. An error if the host is stuck or its queue fails; the
    // caller then cancels.
    template <class Ended>
    torsion_status poll(int32_t wait_ms, Ended &&ended) {
        if (under_way_ == 0) return TORSION_OK;
        torsion_read_done done[kBatch];
        int32_t n = 0;
        const auto t0 = std::chrono::steady_clock::now();
        if (torsion_status st = io_.poll(io_.ctx, wait_ms, done, kBatch, &n))
            return torsion_fail(st, "waiting for reads of the model files failed");
        under_way_ -= std::min<uint64_t>(under_way_, static_cast<uint64_t>(n));
        if (n > 0) {
            waited_ = {};
        } else {
            waited_ += std::chrono::steady_clock::now() - t0;
            if (waited_ > limit_)
                return torsion_fail(TORSION_ERR_IO, "no read of the model files has ended for %lld s",
                                    static_cast<long long>(limit_.count()));
        }
        for (int32_t i = 0; i < n; ++i) ended(done[i].tag, done[i].status);
        return TORSION_OK;
    }

    // Waits until every request has ended. An error if one of them failed, or as poll; the caller then cancels.
    torsion_status finish() {
        torsion_status failed = TORSION_OK;
        while (under_way_ > 0 && failed == TORSION_OK)
            if (torsion_status st = poll(100, [&](uint64_t tag, torsion_status end) {
                    if (end != TORSION_OK) failed = fail(tag, end);
                }))
                return st;
        return failed;
    }

    // The error of a request that ended with `status`.
    static torsion_status fail(uint64_t tag, torsion_status status) {
        return torsion_fail(status, "reading the model files failed (request %llu)", static_cast<unsigned long long>(tag));
    }

    // Ends every request and forgets their results. Leaves the last error message alone.
    void cancel() {
        if (under_way_ == 0) return;
        io_.cancel(io_.ctx);
        torsion_read_done done[kBatch];
        int32_t n = 0;
        do {
            // A completion left behind would later pass for that of another request, whose buffer the host still uses.
            broken_ = io_.poll(io_.ctx, 0, done, kBatch, &n) != TORSION_OK;
        } while (!broken_ && n > 0);
        under_way_ = 0;
    }

private:
    static constexpr int32_t kBatch = 64;
    torsion_host_io io_{};
    std::chrono::seconds limit_{0};
    uint64_t under_way_ = 0;
    bool broken_ = false;  // completions may be left in the queue: it is not used again
    std::chrono::steady_clock::duration waited_{};  // in polls since a request last ended
};

}  // namespace torsion
