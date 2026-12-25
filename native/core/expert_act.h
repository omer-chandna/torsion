#pragma once

// The routed experts' activation: up * silu(gate), quantized to q8_1 for the down projection. One source for the GPU
// (k_swiglu_expert, native/engines/qwen4exp/qwen4exp_ops.cuh) and the CPU (native/cpu/expert_act.cpp), so an expert
// gives the same bits wherever it runs. The AVX versions (native/cpu/expert_avx*.cpp) repeat the same steps.
//
// llama.cpp's own activation, x / (1 + expf(-x)) under -use_fast_math, uses the GPU's approximate instructions, which
// have no closed form. Here every step is a correctly rounded operation, written so that nothing can change its bits:
//   - Device code names the operation (__fmaf_rn, ...), so --use_fast_math neither contracts nor approximates it. Host
//     code uses std::fma and plain operators, and its files are compiled without contraction.
//   - Under --use_fast_math the GPU flushes subnormal inputs and results to zero; a CPU keeps them. So every step where
//     one could change a later bit goes through expert_flush.
// Finite inputs always have a defined result. If up * silu(gate) overflows, the block's scale is infinite and its
// values are all 0. Infinite and NaN inputs have no defined result, but do not trap.

#include <cstdint>

#if !defined(__CUDA_ARCH__)
#include <cmath>
#include <cstring>
#endif

// Internal linkage: files built for AVX include this too, and must not emit a function others could be linked to.
#if defined(__CUDACC__)
#define TORSION_EXPERT_FN static __host__ __device__ __forceinline__
#else
#define TORSION_EXPERT_FN static inline
#endif

namespace torsion::expert {

// exp(y) = 2^n p(r), n = round(y / ln2), r = y - n ln2. p(r) = 1 + r + r^2 (kExp2 + kExp3 r + ... + kExp6 r^4): the
// minimax polynomial for the relative error on |r| <= ln2 / 2 (Remez), coefficients rounded to float; error 3.8e-9,
// 0.06 of a float's rounding unit. expert_silu's own error is at most 2.4 ulp on [-80, 80] (every float measured).
constexpr float kExp6 = 0x1.6a2434p-10f;
constexpr float kExp5 = 0x1.1239e2p-7f;
constexpr float kExp4 = 0x1.5558f2p-5f;
constexpr float kExp3 = 0x1.555492p-3f;
constexpr float kExp2 = 0x1.fffffcp-2f;
constexpr float kInvLn2 = 0x1.715476p+0f;
constexpr float kLn2Hi = 0x1.62e4p-1f;  // 15 bits: n * kLn2Hi is exact
constexpr float kLn2Lo = 0x1.7f7d1cp-20f;
constexpr float kRoundInt = 0x1.8p+23f;  // x + kRoundInt holds round(x) in its low bits
constexpr float kExpMax = 87.0f;         // exp(+-kExpMax) and 2^n are normal floats
constexpr float kBelowHalf = 0x1.fffffep-2f;  // the largest float below 1/2
constexpr float kMinNormal = 0x1p-126f;
constexpr float kMaxFloat = 0x1.fffffep+127f;

TORSION_EXPERT_FN uint32_t float_bits(float x) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
#endif
}

TORSION_EXPERT_FN float bits_float(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float x;
    std::memcpy(&x, &u, 4);
    return x;
#endif
}

// a * b + c, a * b, a + b and a / b, rounded once to nearest even.
TORSION_EXPERT_FN float fma_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

TORSION_EXPERT_FN float mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

TORSION_EXPERT_FN float add_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

TORSION_EXPERT_FN float div_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

// Zero of x's sign if |x| is at most the smallest normal number, else x. That number itself goes too: a result just
// below it rounds up to it on a CPU, while a GPU that flushes may give either.
TORSION_EXPERT_FN float expert_flush(float x) {
    const uint32_t u = float_bits(x);
    return (u & 0x7fffffffu) <= 0x00800000u ? bits_float(u & 0x80000000u) : x;
}

// x / (1 + exp(-x)), flushed. The argument of exp is clamped to [-kExpMax, kExpMax], and x from below: large x give
// themselves, and x below -kExpMax the value at -kExpMax, -1.4e-36.
TORSION_EXPERT_FN float expert_silu(float x) {
    const float c = x > -kExpMax ? x : -kExpMax;
    const float y = -(c < kExpMax ? c : kExpMax);
    // A subnormal y needs no flush: n = 0, and p rounds to 1 with or without it. No later step can meet a subnormal but
    // the division, whose result is flushed.
    const float t = fma_rn(y, kInvLn2, kRoundInt);
    const float n = add_rn(t, -kRoundInt);
    const float r = fma_rn(n, -kLn2Lo, fma_rn(n, -kLn2Hi, y));
    float p = fma_rn(kExp6, r, kExp5);
    p = fma_rn(p, r, kExp4);
    p = fma_rn(p, r, kExp3);
    p = fma_rn(p, r, kExp2);
    p = fma_rn(p, r, 1.0f);
    p = fma_rn(p, r, 1.0f);
    const float pow2 = bits_float((float_bits(t) - float_bits(kRoundInt) + 127u) << 23);
    return expert_flush(div_rn(c, add_rn(1.0f, mul_rn(p, pow2))));
}

// up * silu(gate), flushed.
TORSION_EXPERT_FN float expert_swiglu(float gate, float up) {
    return expert_flush(mul_rn(expert_flush(up), expert_silu(gate)));
}

// q8_1 as llama.cpp's quantize.cu computes it, with IEEE divisions: d = amax / 127 over a block of 32 values, q =
// v / d rounded to the nearest integer, halves away from zero. The dots use d rounded to fp16.

// d of a block whose largest |v| is amax. 0 if the block is zero or too small to have a normal d, infinite if a v is:
// all q are then 0.
TORSION_EXPERT_FN float expert_quant_scale(float amax) { return expert_flush(div_rn(amax, 127.0f)); }

// q of a flushed value v. A subnormal quotient gives 0, flushed or not. So does an infinite d: x is 0, or NaN if v is
// infinite too, which the range check at the end turns into 0.
TORSION_EXPERT_FN int8_t expert_quantize(float v, float d) {
    if (d == 0.0f) return 0;
    const float x = div_rn(v, d);
    // Adding 1/2 itself would round 1/2 - 2^-25 up to 1; the float below it is exact on both sides of every half.
    const float y = add_rn(x, bits_float((float_bits(x) & 0x80000000u) | float_bits(kBelowHalf)));
    return y > -128.0f && y < 128.0f ? static_cast<int8_t>(static_cast<int>(y)) : 0;
}

// A scale (>= 0, flushed) rounded to the nearest fp16, halves to even, as a float; infinity from 65,520 up.
TORSION_EXPERT_FN float expert_round_fp16(float d) {
    // Below 2^-14 an fp16 is a multiple of 2^-24, which is the unit of the floats in [1/2, 1).
    if (d < 0x1p-14f) return add_rn(add_rn(d, 0.5f), -0.5f);
    const uint32_t u = float_bits(d);
    const uint32_t rounded = (u + 0x0fffu + ((u >> 13) & 1u)) & ~0x1fffu;
    return bits_float(rounded >= 0x47800000u ? 0x7f800000u : rounded);
}

// One block of flushed values.
TORSION_EXPERT_FN void expert_quant_block(const float v[32], int8_t q[32], float* d) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = bits_float(float_bits(v[i]) & 0x7fffffffu);
        amax = a > amax ? a : amax;
    }
    const float scale = expert_quant_scale(amax);
    for (int i = 0; i < 32; ++i) q[i] = expert_quantize(v[i], scale);
    *d = expert_round_fp16(scale);
}

}  // namespace torsion::expert
