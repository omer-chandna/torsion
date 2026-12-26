#pragma once

// A second thread that goes on with the work of the first while that one sits in a call that does not return.
//
// The owner of the work has the turn from begin to end and lets go of it between leave and come_back, around calls that
// may block. If it stays away for longer than `patience`, the stand-in takes the turn and calls `work`, which does what
// cannot wait and returns when it is done or soon after `wanted` has become true. It is called again and again as long
// as the owner is away. Whoever has the turn sees everything the other one did before.
//
// leave and come_back are an atomic operation and an unlock or a lock each. The thread looks after the owner every
// `patience`, or as often as the system's timer allows, and sleeps outside begin and end.

#include <chrono>
#include <functional>
#include <memory>

namespace torsion::cpu {

class StandIn {
public:
    // `work` must not throw. If the OS refuses the thread nobody stands in, and the rest works as it does otherwise.
    StandIn(std::chrono::milliseconds patience, std::function<void()> work);
    // Not between leave and come_back.
    ~StandIn();
    StandIn(const StandIn&) = delete;
    StandIn& operator=(const StandIn&) = delete;

    // For the owner, all on one thread between begin and end.
    void begin();
    void end();
    void leave();
    void come_back();  // waits until `work`, if it is running, has returned

    // For `work`: the owner has come back and waits.
    bool wanted() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace torsion::cpu
