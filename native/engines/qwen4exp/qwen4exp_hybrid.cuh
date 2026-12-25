#pragma once

// How the GPU and the host hand a layer's routed experts to each other while the kernels of a whole token are queued
// (docs/specs/2026-12-25-hybrid-experts-design.md, "Decode pass"). Everything goes through one Handoff in pinned host
// memory, which the GPU reaches at the same address.
//
// Per MoE layer, on the compute stream:              the host:
//   k_hand_post   ids and activations, posted  ->    looks the experts up, writes the pointer table
//   k_hand_table  waits (A), takes the table   <-    table; then computes the experts missing in VRAM
//   the grouped expert kernels (null = skip); with one column they run the shared expert too
//   k_hand_wait   waits (B)                    <-    outputs
//   k_hand_fetch  takes the CPU's outputs
//
// One Handoff serves all layers. The kernels of a layer are queued behind those of the layer before it on one stream,
// so when the host sees `posted` for layer L, layer L - 1 has read its table and outputs for the last time. And the GPU
// posts layer L + 1 only after wait B of layer L, which ends when the host has read ids and activations of layer L for
// the last time.
//
// After an abort neither holds. The host stops at the next layer, but if a kernel gives up while the host serves a
// layer, later layers may post over the inputs it is reading. That is harmless: the host copies each id once and checks
// its range, the outputs computed from mixed activations are never used, and the call fails because `aborted` is set.
//
// Order: whoever writes data puts a fence between the data and the flag, and whoever sees the flag puts one before
// reading the data. Kernels read and write host memory with volatile accesses, which no cache of the GPU may serve.
//
// Flags hold the number of a layer. Numbers never repeat in an engine's life and waits compare for equality, so a flag
// left by an earlier pass, finished or failed, releases nothing.
//
// Giving up: `aborted` holds the number of the pass that was given up, by the host after an error or by a kernel that
// waited kHandWaitNs. Every wait of that pass then returns at once. A wait A that ends so leaves a table of nulls, and
// the later kernels only read and write the engine's own buffers: the pass runs to its end, with useless results.

#include <atomic>
#include <cstdint>

#include "qwen4exp_ops.cuh"

namespace q4x {

constexpr int kMaxCols = 16;                  // widest forward pass; up to this width the experts run in groups
constexpr int kMaxPairs = kMaxCols * kNUsed;  // (column, expert) pairs of such a pass, per layer
constexpr unsigned long long kHandWaitNs = 1000000000ull;  // Windows resets a GPU that hangs for 2 s

// A flag has a cache line of its own: one side polls it while the other writes elsewhere.
struct alignas(64) HandFlag {
    unsigned long long value;
};

struct Handoff {
    HandFlag posted;   // GPU -> host: ids, xq and xd of this layer are written
    HandFlag table;    // host -> GPU: ptrs of this layer is written
    HandFlag outputs;  // host -> GPU: out of this layer is written
    HandFlag aborted;  // either: this pass is given up
    alignas(64) unsigned long long idle_ns[2];  // GPU -> host: time spent in waits A and B since create

    // GPU -> host.
    alignas(64) int ids[kMaxPairs];        // column * 8 + k
    alignas(64) int8_t xq[kMaxCols * kD];  // the columns' q8_1 activations
    alignas(64) float xd[kMaxCols * kD / 32];
    // Host -> GPU, by pair.
    alignas(64) const uint8_t* ptrs[kMaxPairs];  // the expert's weights in VRAM, null = computed on the CPU
    alignas(64) float out[kMaxPairs * kD];       // the outputs of the null pairs
};

// ---- Host side

// A flag's value. What was written before it was set is visible afterwards.
inline uint64_t hand_load(const HandFlag& f) {
    const uint64_t v = *static_cast<const volatile unsigned long long*>(&f.value);
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
}

// Sets a flag after everything written before. A full fence, because it also orders stores that bypass the caches.
inline void hand_store(HandFlag& f, uint64_t v) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *static_cast<volatile unsigned long long*>(&f.value) = v;
}

// ---- Kernels

namespace {

// Real time in ns, in steps of about 1 us, whatever the clock frequency.
__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Spins until flag holds `layer`; false if the pass was given up. One thread of one block. idle: this wait's running
// total in device memory, copied to idle_out.
__device__ bool hand_wait(const HandFlag& flag, unsigned long long layer, HandFlag& aborted, unsigned long long pass,
                          unsigned long long* idle, unsigned long long* idle_out) {
    const volatile unsigned long long* f = &flag.value;
    volatile unsigned long long* stop = &aborted.value;
    const unsigned long long t0 = global_ns();
    bool ok = true;
    for (unsigned round = 1; *f != layer; ++round) {
        // Each access to host memory takes about 1 us, so look for the flag more often than for the rest.
        if (round % 4 != 1) continue;
        if (*stop == pass) {
            ok = false;
            break;
        }
        if (global_ns() - t0 > kHandWaitNs) {
            *stop = pass;
            ok = false;
            break;
        }
    }
    *idle += global_ns() - t0;
    *static_cast<volatile unsigned long long*>(idle_out) = *idle;
    __threadfence_system();
    return ok;
}

// Posts T columns: the router's choices and the MoE input. One block of 256 threads.
__global__ void __launch_bounds__(256)
    k_hand_post(const int* ids, const int8_t* xq, const float* xd, Handoff* h, int T, unsigned long long layer) {
    const int t = threadIdx.x;
    volatile int* h_ids = h->ids;
    for (int i = t; i < T * kNUsed; i += 256) h_ids[i] = ids[i];
    const int* xq4 = reinterpret_cast<const int*>(xq);
    volatile int* h_xq = reinterpret_cast<volatile int*>(h->xq);
    for (int i = t; i < T * kD / 4; i += 256) h_xq[i] = xq4[i];
    volatile float* h_xd = h->xd;
    for (int i = t; i < T * kD / 32; i += 256) h_xd[i] = xd[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        *static_cast<volatile unsigned long long*>(&h->posted.value) = layer;
        __threadfence_system();
    }
}

// Wait A, then the layer's pointer table into device memory. One block of kMaxPairs threads.
__global__ void __launch_bounds__(kMaxPairs)
    k_hand_table(Handoff* h, const uint8_t** ptrs, int pairs, unsigned long long layer, unsigned long long pass,
                 unsigned long long* idle) {
    __shared__ bool ok;
    if (threadIdx.x == 0) ok = hand_wait(h->table, layer, h->aborted, pass, idle, h->idle_ns);
    __syncthreads();
    const int p = threadIdx.x;
    if (p >= pairs) return;
    ptrs[p] = ok ? static_cast<const uint8_t* const volatile*>(h->ptrs)[p] : nullptr;
}

// Wait B. One thread.
__global__ void k_hand_wait(Handoff* h, unsigned long long layer, unsigned long long pass, unsigned long long* idle) {
    (void)hand_wait(h->outputs, layer, h->aborted, pass, idle + 1, h->idle_ns + 1);
}

// The CPU's outputs into ybuf, for the pairs whose pointer is null. grid (kD / 256, pairs), 256 threads.
__global__ void __launch_bounds__(256) k_hand_fetch(const Handoff* h, const uint8_t* const* ptrs, float* ybuf) {
    if (ptrs[blockIdx.y]) return;
    const size_t i = static_cast<size_t>(blockIdx.y) * kD + blockIdx.x * 256 + threadIdx.x;
    ybuf[i] = static_cast<const volatile float*>(h->out)[i];
}

}  // namespace
}  // namespace q4x
