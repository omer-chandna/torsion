#pragma once

// CPU matrix-vector products and activation for the routed experts, equal bit for bit to the GPU's: the products to
// qgemv_ll_rows_mc (native/cuda/qgemv.cuh) and its scalar reference akd::ref::qgemv_ll_dot
// (native/core/ref/quant_ref.cpp), the activation to k_swiglu_expert (native/engines/qwen4exp/qwen4exp_ops.cuh).
//
// What the products' bits depend on, and every version here keeps (names as in qgemv.cuh):
//   - A row is a set of "calls". A call sums the integer products of a few weights and activations exactly, then
//     combines them with the block's scales in float, with fixed fused and unfused steps.
//   - Q4_K, Q5_K and Q6_K have 16 calls per super-block of 256 values, IQ4_XS 8. A row has 16 accumulators ("lanes").
//     Super-block b feeds lanes 8 (b & 1) + t, t in [0, 8): calls 2t, then 2t + 1 (IQ4_XS: call t), in super-block
//     order.
//   - Q8_0 has 4 calls per block of 32 values and 32 lanes: block b feeds lanes 4 (b % 8) + t.
//   - A row's result is an xor reduction over its lanes: every lane l becomes p[l] + p[l ^ o], for o = 16 (Q8_0 only),
//     8, 4, 2, 1.
//
// Each instruction set has its own file, compiled with its own flags, and its own namespace. A file built for AVX must
// not emit a function that another file could be linked to, so everything shared here is `static` or a constant, and
// the AVX files keep their helpers in anonymous namespaces and call no inline library function.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace torsion::cpu {

enum class Isa { Scalar = 0, Avx2 = 1, Avx512 = 2 };

// The fastest version this CPU and OS can run. Safe to call from any thread.
Isa best_isa();

// Whether gemv takes weights of this format code.
bool is_expert_format(int code);

// One super-block (256 values) of activations, arranged as the kernels read them. Filled by prepare_acts; the same for
// every weight format, so gate and up (and all experts of one column) share it.
struct alignas(64) ActBlock {
    // Q4_K, Q5_K: the weights' low nibbles belong to 32-value blocks 0, 2, 4, 6 and the high nibbles to 1, 3, 5, 7.
    // sum and d hold, per call, the sum of the call's 8 activations in that block and the block's scale.
    int8_t x_even[128], x_odd[128];
    int32_t sum_even[16], sum_odd[16];
    float d_even[16], d_odd[16];
    // Q6_K: per call, the scales of the blocks behind the low (0, 1, 4, 5) and high (2, 3, 6, 7) nibbles.
    float d_q6_low[16], d_q6_high[16];
    // Q6_K, Q8_0: sums of the activations 8i .. 8i + 7.
    int32_t sum8[32];
    // IQ4_XS: activations of the low nibbles of blocks 0-3, the high nibbles of 0-3, then the same for blocks 4-7; and
    // each block's sum.
    int8_t x_iq4[256];
    int32_t sum32[8];
};

// out[0 .. K / 256) from q8_1 activations xq[K] in [-127, 127] with scales xd[K / 32]. K: a multiple of 256.
void prepare_acts(const int8_t* xq, const float* xd, int K, ActBlock* out);

// y[r] = (row r of W) . x for r in [row0, row1); y is indexed by row, so ranges of one matrix can run on different
// threads. code: kQtQ8_0, kQtQ4_K, kQtQ5_K, kQtQ6_K or kQtIQ4_XS (native/cuda/qtypes.h); any other code does nothing.
// W: the whole matrix in GGUF block layout, any alignment, finite scales. xq, xd: the activations `acts` was made from.
// The caller checks that the CPU has `isa`. No allocation, no global state.
void gemv(Isa isa, int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y,
          int row0, int row1, int K);

// up * silu(gate) in q8_1 form, as core/expert_act.h defines it. gate, up: n finite values, n a multiple of 32, any
// alignment. q[n] gets the values, in [-127, 127], and d[n / 32] the scales. A scale of 65,520 or more is beyond fp16
// and stored as infinity; if a product overflows, its block's values are all 0. The caller checks that the CPU has
// `isa`. No allocation, no global state.
void expert_swiglu_quant(Isa isa, const float* gate, const float* up, int8_t* q, float* d, int n);

// One version per instruction set, with the contracts above. avx2 and avx512 exist only where TORSION_CPU_X86 is
// defined.
namespace scalar {
void gemv(int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y, int row0,
          int row1, int K);
void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n);
}
namespace avx2 {
void gemv(int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y, int row0,
          int row1, int K);
void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n);
}
namespace avx512 {
void gemv(int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y, int row0,
          int row1, int K);
void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n);
}

// ggml's kvalues_iq4nl: the weight an IQ4_XS nibble stands for.
static constexpr int8_t kIq4Values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

static inline uint32_t load_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// The 6-bit scales and mins of a Q4_K / Q5_K super-block's eight 32-value blocks (get_scale_min_k4): byte i, counted
// from the lowest, belongs to block i. Integers, not arrays: a vector load of bytes just stored in pieces stalls.
struct ScalesK4 {
    uint64_t scale, min;
};

// `packed` is the super-block's 12-byte scales field; all targets are little-endian.
static inline ScalesK4 unpack_scales_k4(const uint8_t* packed) {
    const uint32_t a = load_u32(packed), b = load_u32(packed + 4), c = load_u32(packed + 8);
    const uint64_t scale_4_7 = (c & 0x0f0f0f0fu) | (((a >> 6) & 0x03030303u) << 4);
    const uint64_t min_4_7 = ((c >> 4) & 0x0f0f0f0fu) | (((b >> 6) & 0x03030303u) << 4);
    return {(a & 0x3f3f3f3fu) | (scale_4_7 << 32), (b & 0x3f3f3f3fu) | (min_4_7 << 32)};
}

}  // namespace torsion::cpu
