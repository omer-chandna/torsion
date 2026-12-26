#pragma once

// Computes the routed experts that are not in VRAM on several CPU threads, with the kernels of expert_kernels.h.

#include <cstdint>
#include <memory>

namespace torsion::cpu {

// The physical cores this process may use, at least 1. Logical processors where the cores cannot be told apart.
int physical_core_count();

// Tells the CPU that the calling thread spins.
void cpu_pause();

// Gives the calling thread the default floating-point environment: round to nearest, keep subnormals.
void set_default_float_env();

// One expert applied to one column: out = down . (silu(gate . x) * (up . x)), the bits of the GPU's kernels.
struct ExpertJob {
    // gate [512 rows of 2048], up [512 rows of 2048], down [2048 rows of 512], as gemv takes them, and their formats.
    const uint8_t* w[3];
    int code[3];
    // The column in q8_1 form: 2048 values in [-127, 127] and 64 scales. Jobs with the same two pointers share the
    // work of preparing it.
    const int8_t* xq;
    const float* xd;
    float* out;  // [2048], not shared with another job
};

// One thread at a time may use a pool, but not always the same one. A thread that calls run must have the default
// floating-point environment (round to nearest, no flush to zero). The workers set it for themselves, whatever thread
// creates the pool. The outputs then depend neither on the number of threads nor on scheduling.
class ExpertPool {
public:
    // `threads` counts the thread that calls run, so threads - 1 workers are started, or fewer if the OS refuses.
    // Workers are kept on physical cores of their own where the OS supports it; the caller's affinity is left alone.
    explicit ExpertPool(int threads);
    // Allowed whenever run is not running, also after a begin without an end.
    ~ExpertPool();
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;

    // Wakes the workers. Until end they spin, so that run finds them ready.
    void begin();
    // Sends the workers to sleep. A second begin or an end without a begin changes nothing: the two do not nest.
    void end();

    // Computes n jobs, taking part in the work, and returns when all outputs are written. Outside begin and end the
    // workers are woken for this call only. Allocates only if n is larger than ever before; if that fails it throws
    // std::bad_alloc and has done nothing.
    void run(const ExpertJob* jobs, int n);

    // The threads that work, the caller included.
    int threads() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace torsion::cpu
