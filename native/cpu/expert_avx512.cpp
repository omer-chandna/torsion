// The expert kernels for AVX-512 (F, BW, DQ, VL) with VNNI. expert_kernels.h says what the bits depend on; the 16
// accumulator lanes are the lanes of one zmm register (two for Q8_0's 32).
//
// vpdpbusd multiplies unsigned by signed bytes and sums 4 products into 32 bits without saturating. Weights are its
// unsigned operand. Q6_K, Q8_0 and IQ4_XS weights are signed: they get a bias of 32, 128 and 128, and bias * (sum of
// the call's activations) is taken off the 32-bit sum, which is exact.
//
// Everything here has internal linkage and tables are loaded from constants inside the functions: a vector constant at
// namespace scope would be initialized with AVX-512 code at start-up, on any CPU.

// The bits are defined operation by operation. An older MSVC contracts a * b + c into an FMA under /fp:precise.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "cpu/expert_kernels.h"

#include <immintrin.h>

#include "core/expert_act.h"
#include "cuda/qtypes.h"

namespace torsion::cpu::avx512 {
namespace {

alignas(64) constexpr int32_t kEven[16] = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30};
alignas(64) constexpr int32_t kOdd[16] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31};

// Bytes of weights fetched ahead of the ones being multiplied; the hardware prefetcher stops at every 4 KiB page.
constexpr int kPrefetchBytes = 2048;

template <int Bytes>
inline void prefetch(const uint8_t* p) {
    const char* ahead = reinterpret_cast<const char*>(p) + kPrefetchBytes;
    for (int o = 0; o < Bytes; o += 64) _mm_prefetch(ahead + o, _MM_HINT_T0);
}

inline __m512i load(const int8_t* p) { return _mm512_load_si512(p); }
inline __m512i load(const int32_t* p) { return _mm512_load_si512(p); }

inline __m512i low_nibbles(__m512i q) { return _mm512_and_si512(q, _mm512_set1_epi8(15)); }
inline __m512i high_nibbles(__m512i q) { return low_nibbles(_mm512_srli_epi16(q, 4)); }

// The sums of neighbours: a0 + a1, a2 + a3, ..., b0 + b1, ...
inline __m512i add_pairs(__m512i a, __m512i b) {
    return _mm512_add_epi32(_mm512_permutex2var_epi32(a, load(kEven), b), _mm512_permutex2var_epi32(a, load(kOdd), b));
}

// Lane 0 of the xor reduction over 16 lanes.
inline float xor_reduce(__m512 v) {
    v = _mm512_add_ps(v, _mm512_shuffle_f32x4(v, v, 0x4E));
    v = _mm512_add_ps(v, _mm512_shuffle_f32x4(v, v, 0xB1));
    v = _mm512_add_ps(v, _mm512_shuffle_ps(v, v, 0x4E));
    v = _mm512_add_ps(v, _mm512_shuffle_ps(v, v, 0xB1));
    return _mm512_cvtss_f32(v);
}

// ---- Q4_K, Q5_K

// Bit `a` of the first 32 bytes and bit `b` of the last 32, moved to the value 16.
inline __m512i fifth_bits(__m512i qh, int a, int b) {
    const __m512i bits = _mm512_inserti64x4(_mm512_set1_epi8(static_cast<char>(1 << a)),
                                            _mm256_set1_epi8(static_cast<char>(1 << b)), 1);
    return _mm512_maskz_mov_epi8(_mm512_test_epi8_mask(qh, bits), _mm512_set1_epi8(16));
}

// The dots of 16 calls: call 4j + k is ints k and k + 4 of the 32-byte weight group j.
inline __m512i call_dots_q45_k(__m512i w01, __m512i w23, const int8_t* x) {
    const __m512i a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w01, load(x));
    const __m512i b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w23, load(x + 64));
    return _mm512_add_epi32(_mm512_shuffle_i32x4(a, b, 0x88), _mm512_shuffle_i32x4(a, b, 0xDD));
}

// The values of a super-block's 16 calls, in call order.
template <bool Q5>
inline __m512 calls_q45_k(const uint8_t* blk, const ActBlock& a) {
    const uint8_t* qs = blk + (Q5 ? 48 : 16);
    const __m512i q01 = _mm512_loadu_si512(qs), q23 = _mm512_loadu_si512(qs + 64);
    __m512i even01 = low_nibbles(q01), even23 = low_nibbles(q23);
    __m512i odd01 = high_nibbles(q01), odd23 = high_nibbles(q23);
    if constexpr (Q5) {
        const __m512i qh = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16)));
        even01 = _mm512_or_si512(even01, fifth_bits(qh, 0, 2));
        even23 = _mm512_or_si512(even23, fifth_bits(qh, 4, 6));
        odd01 = _mm512_or_si512(odd01, fifth_bits(qh, 1, 3));
        odd23 = _mm512_or_si512(odd23, fifth_bits(qh, 5, 7));
    }
    const __m512i dots_even = call_dots_q45_k(even01, even23, a.x_even);
    const __m512i dots_odd = call_dots_q45_k(odd01, odd23, a.x_odd);

    // Per call, the scale and min of its even (0, 2, 4, 6) and odd (1, 3, 5, 7) block.
    const ScalesK4 k4 = unpack_scales_k4(blk + 4);
    const __m128i scales = _mm_cvtsi64_si128(static_cast<long long>(k4.scale));
    const __m128i mins = _mm_cvtsi64_si128(static_cast<long long>(k4.min));
    const __m128i to_even = _mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
    const __m128i to_odd = _mm_setr_epi8(1, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7);
    const auto scaled = [](__m512i v, __m128i factors) {
        return _mm512_cvtepi32_ps(_mm512_mullo_epi32(v, _mm512_cvtepu8_epi32(factors)));
    };

    const __m512 d_even = _mm512_load_ps(a.d_even), d_odd = _mm512_load_ps(a.d_odd);
    __m512 sum_d = _mm512_fmadd_ps(d_even, scaled(dots_even, _mm_shuffle_epi8(scales, to_even)), _mm512_setzero_ps());
    sum_d = _mm512_fmadd_ps(d_odd, scaled(dots_odd, _mm_shuffle_epi8(scales, to_odd)), sum_d);
    __m512 sum_m =
        _mm512_fmadd_ps(d_even, scaled(load(a.sum_even), _mm_shuffle_epi8(mins, to_even)), _mm512_setzero_ps());
    sum_m = _mm512_fmadd_ps(d_odd, scaled(load(a.sum_odd), _mm_shuffle_epi8(mins, to_odd)), sum_m);

    const __m128 d_dmin = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(load_u32(blk))));
    const __m512 d = _mm512_broadcastss_ps(d_dmin), dmin = _mm512_broadcastss_ps(_mm_movehdup_ps(d_dmin));
    return _mm512_fmsub_ps(sum_d, d, _mm512_mul_ps(sum_m, dmin));
}

// Two super-blocks per step fill the 16 lanes: call 2t (then 2t + 1) of the first goes to lane t, of the second to lane
// 8 + t. An odd last super-block reaches only lanes 0 to 7.
template <bool Q5>
void gemv_q45_k(const uint8_t* W, const ActBlock* acts, float* y, int row0, int row1, int K) {
    constexpr int kBytes = Q5 ? 176 : 144;
    const int blocks = K / 256;
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * blocks * kBytes;
        __m512 acc = _mm512_setzero_ps();
        int b = 0;
        for (; b + 1 < blocks; b += 2, blk += 2 * kBytes) {
            prefetch<2 * kBytes>(blk);
            const __m512 c0 = calls_q45_k<Q5>(blk, acts[b]);
            const __m512 c1 = calls_q45_k<Q5>(blk + kBytes, acts[b + 1]);
            acc = _mm512_add_ps(acc, _mm512_permutex2var_ps(c0, load(kEven), c1));
            acc = _mm512_add_ps(acc, _mm512_permutex2var_ps(c0, load(kOdd), c1));
        }
        if (b < blocks) {
            const __m512 c = calls_q45_k<Q5>(blk, acts[b]);
            acc = _mm512_mask_add_ps(acc, 0x00FF, acc, _mm512_permutexvar_ps(load(kEven), c));
            acc = _mm512_mask_add_ps(acc, 0x00FF, acc, _mm512_permutexvar_ps(load(kOdd), c));
        }
        y[r] = xor_reduce(acc);
    }
}

// ---- Q6_K

// The 6-bit weights (0 to 63) whose low 4 bits are the low and the high nibbles of the 64 bytes at 64h. Their top 2
// bits come from the 32 bytes at 128 + 32h: for the first 32 weights from bit 0 (low) and 4 (high) up, for the rest
// from bit 2 and 6 up.
struct Q6Weights {
    __m512i low, high;
};

inline Q6Weights weights_q6_k(const uint8_t* blk, int h) {
    const __m512i ql = _mm512_loadu_si512(blk + 64 * h);
    __m512i qh = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 128 + 32 * h)));
    qh = _mm512_srlv_epi64(qh, _mm512_setr_epi64(0, 0, 0, 0, 2, 2, 2, 2));
    const __m512i top_low = _mm512_slli_epi16(_mm512_and_si512(qh, _mm512_set1_epi8(3)), 4);
    const __m512i top_high = _mm512_and_si512(qh, _mm512_set1_epi8(0x30));
    return {_mm512_or_si512(low_nibbles(ql), top_low), _mm512_or_si512(high_nibbles(ql), top_high)};
}

// The dots of 16 calls, each two neighbouring ints. x, sum8: the activations and sums for w0; those for w1 are 128
// values on.
inline __m512i call_dots_q6_k(__m512i w0, __m512i w1, const int8_t* x, const int32_t* sum8) {
    const __m512i a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_loadu_si512(x));
    const __m512i b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, _mm512_loadu_si512(x + 128));
    const __m512i sums =
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i*>(sum8))),
                           _mm256_load_si256(reinterpret_cast<const __m256i*>(sum8 + 16)), 1);
    return _mm512_sub_epi32(add_pairs(a, b), _mm512_slli_epi32(sums, 5));
}

// The values of a super-block's 16 calls, in call order, before the block's scale d.
inline __m512 calls_q6_k(const uint8_t* blk, const ActBlock& a, const int8_t* x) {
    const Q6Weights w0 = weights_q6_k(blk, 0), w1 = weights_q6_k(blk, 1);
    const __m512i dots_low = call_dots_q6_k(w0.low, w1.low, x, a.sum8);
    const __m512i dots_high = call_dots_q6_k(w0.high, w1.high, x + 64, a.sum8 + 8);

    const __m128i scales = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192));
    const __m128i to_low = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 8, 8, 9, 9, 10, 10, 11, 11);
    const __m128i to_high = _mm_setr_epi8(4, 4, 5, 5, 6, 6, 7, 7, 12, 12, 13, 13, 14, 14, 15, 15);
    const auto scaled = [](__m512i v, __m128i factors) {
        return _mm512_cvtepi32_ps(_mm512_mullo_epi32(v, _mm512_cvtepi8_epi32(factors)));
    };
    const __m512 sum = _mm512_fmadd_ps(_mm512_load_ps(a.d_q6_low), scaled(dots_low, _mm_shuffle_epi8(scales, to_low)),
                                       _mm512_setzero_ps());
    return _mm512_fmadd_ps(_mm512_load_ps(a.d_q6_high), scaled(dots_high, _mm_shuffle_epi8(scales, to_high)), sum);
}

inline __m128 scale_q6_k(const uint8_t* blk) { return _mm_cvtph_ps(_mm_cvtsi32_si128(load_u16(blk + 208))); }

// Lanes as in gemv_q45_k; a call folds into its lane with d as the multiplier.
void gemv_q6_k(const uint8_t* W, const ActBlock* acts, const int8_t* xq, float* y, int row0, int row1, int K) {
    constexpr int kBytes = 210;
    const int blocks = K / 256;
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * blocks * kBytes;
        __m512 acc = _mm512_setzero_ps();
        int b = 0;
        for (; b + 1 < blocks; b += 2, blk += 2 * kBytes) {
            prefetch<2 * kBytes>(blk);
            const __m512 c0 = calls_q6_k(blk, acts[b], xq + 256 * b);
            const __m512 c1 = calls_q6_k(blk + kBytes, acts[b + 1], xq + 256 * (b + 1));
            const __m512 d =
                _mm512_mask_broadcastss_ps(_mm512_broadcastss_ps(scale_q6_k(blk)), 0xFF00, scale_q6_k(blk + kBytes));
            acc = _mm512_fmadd_ps(d, _mm512_permutex2var_ps(c0, load(kEven), c1), acc);
            acc = _mm512_fmadd_ps(d, _mm512_permutex2var_ps(c0, load(kOdd), c1), acc);
        }
        if (b < blocks) {
            const __m512 c = calls_q6_k(blk, acts[b], xq + 256 * b);
            const __m512 d = _mm512_broadcastss_ps(scale_q6_k(blk));
            acc = _mm512_mask3_fmadd_ps(d, _mm512_permutexvar_ps(load(kEven), c), acc, 0x00FF);
            acc = _mm512_mask3_fmadd_ps(d, _mm512_permutexvar_ps(load(kOdd), c), acc, 0x00FF);
        }
        y[r] = xor_reduce(acc);
    }
}

// ---- IQ4_XS

// One super-block's 8 calls: the scaled integer sums and their float factors d * d8.
struct Iq4Calls {
    __m256i sums;
    __m256 factors;
};

inline Iq4Calls calls_iq4_xs(const uint8_t* blk, const ActBlock& a, const float* d8) {
    // The table's values plus 128, as unsigned bytes.
    const __m128i values = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4Values)),
                                         _mm_set1_epi8(static_cast<char>(0x80)));
    const __m512i table = _mm512_broadcast_i32x4(values);
    // Blocks 0-3 and 4-7: a block's 32 products end up in the 4 ints of one 128-bit lane.
    const auto dots = [&](const uint8_t* q8, const int8_t* x) {
        const __m512i q = _mm512_loadu_si512(q8);
        const __m512i low = _mm512_shuffle_epi8(table, low_nibbles(q));
        const __m512i high = _mm512_shuffle_epi8(table, high_nibbles(q));
        return _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), low, load(x)), high, load(x + 64));
    };
    const __m512i s0 = dots(blk + 8, a.x_iq4), s1 = dots(blk + 72, a.x_iq4 + 128);
    __m512i t = _mm512_add_epi32(_mm512_unpacklo_epi32(s0, s1), _mm512_unpackhi_epi32(s0, s1));
    t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));  // lane q: totals of blocks q and q + 4, twice
    const __m512i in_order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i biased = _mm512_castsi512_si256(_mm512_permutexvar_epi32(in_order, t));
    const __m256i sum32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.sum32));
    const __m256i sums = _mm256_sub_epi32(biased, _mm256_slli_epi32(sum32, 7));

    // 6-bit scales less 32: 4 low bits from the nibbles of bytes 4-7, 2 high bits from the 16 bits at byte 2.
    const __m256i low = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(load_u32(blk + 4))),
                                                           _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                                         _mm256_set1_epi32(15));
    const __m256i high = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_set1_epi32(load_u16(blk + 2)), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
        _mm256_set1_epi32(3));
    const __m256i scale =
        _mm256_sub_epi32(_mm256_or_si256(low, _mm256_slli_epi32(high, 4)), _mm256_set1_epi32(32));

    const __m256 d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(load_u16(blk))));
    return {_mm256_mullo_epi32(sums, scale), _mm256_mul_ps(d, _mm256_loadu_ps(d8))};
}

void gemv_iq4_xs(const uint8_t* W, const ActBlock* acts, const float* xd, float* y, int row0, int row1, int K) {
    constexpr int kBytes = 136;
    const int blocks = K / 256;
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * blocks * kBytes;
        __m512 acc = _mm512_setzero_ps();
        int b = 0;
        for (; b + 1 < blocks; b += 2, blk += 2 * kBytes) {
            prefetch<2 * kBytes>(blk);
            const Iq4Calls c0 = calls_iq4_xs(blk, acts[b], xd + 8 * b);
            const Iq4Calls c1 = calls_iq4_xs(blk + kBytes, acts[b + 1], xd + 8 * (b + 1));
            const __m512i sums = _mm512_inserti64x4(_mm512_castsi256_si512(c0.sums), c1.sums, 1);
            const __m512 factors = _mm512_insertf32x8(_mm512_castps256_ps512(c0.factors), c1.factors, 1);
            acc = _mm512_fmadd_ps(factors, _mm512_cvtepi32_ps(sums), acc);
        }
        if (b < blocks) {
            const Iq4Calls c = calls_iq4_xs(blk, acts[b], xd + 8 * b);
            acc = _mm512_mask3_fmadd_ps(_mm512_castps256_ps512(c.factors),
                                        _mm512_cvtepi32_ps(_mm512_castsi256_si512(c.sums)), acc, 0x00FF);
        }
        y[r] = xor_reduce(acc);
    }
}

// ---- Q8_0

// Blocks b and b + 1 plus 128, as unsigned bytes.
inline __m512i weights_q8_0(const uint8_t* blk) {
    const __m512i w = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2))),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 34 + 2)), 1);
    return _mm512_xor_si512(w, _mm512_set1_epi8(static_cast<char>(0x80)));
}

// The sums of the 16 calls of four blocks, each two neighbouring ints.
inline __m512 call_sums_q8_0(const uint8_t* blk, const int8_t* x, const int32_t* sum8) {
    const __m512i a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), weights_q8_0(blk), _mm512_loadu_si512(x));
    const __m512i b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), weights_q8_0(blk + 68), _mm512_loadu_si512(x + 64));
    return _mm512_cvtepi32_ps(_mm512_sub_epi32(add_pairs(a, b), _mm512_slli_epi32(load(sum8), 7)));
}

// The scales of eight blocks times those of their activations.
inline __m256 factors_q8_0(const uint8_t* blk, const float* d8) {
    const auto half = [blk](int i) { return static_cast<short>(load_u16(blk + 34 * i)); };
    const __m128i d = _mm_setr_epi16(half(0), half(1), half(2), half(3), half(4), half(5), half(6), half(7));
    return _mm256_mul_ps(_mm256_cvtph_ps(d), _mm256_loadu_ps(d8));
}

// Eight blocks per step, one call for each of the 32 lanes.
void gemv_q8_0(const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y, int row0, int row1,
               int K) {
    constexpr int kBytes = 8 * 34;
    const int steps = K / 256;
    const __m512i blocks_0_3 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i blocks_4_7 = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * steps * kBytes;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (int b = 0; b < steps; ++b, blk += kBytes) {
            prefetch<kBytes>(blk);
            const __m512 d = _mm512_castps256_ps512(factors_q8_0(blk, xd + 8 * b));
            const int8_t* x = xq + 256 * b;
            acc0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(blocks_0_3, d), call_sums_q8_0(blk, x, acts[b].sum8), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(blocks_4_7, d),
                                   call_sums_q8_0(blk + 4 * 34, x + 128, acts[b].sum8 + 16), acc1);
        }
        y[r] = xor_reduce(_mm512_add_ps(acc0, acc1));
    }
}

// ---- The activation

// core/expert_act.h, step for step, on 16 values. The sign of a flushed zero is dropped, as no later step reads it.

inline __m512 flush(__m512 x) {
    const __mmask16 keep = _mm512_cmp_ps_mask(_mm512_abs_ps(x), _mm512_set1_ps(expert::kMinNormal), _CMP_GT_OQ);
    return _mm512_maskz_mov_ps(keep, x);
}

inline __m512 swiglu(__m512 gate, __m512 up) {
    const auto k = [](float v) { return _mm512_set1_ps(v); };
    const __m512 c = _mm512_max_ps(gate, k(-expert::kExpMax));
    const __m512 y = _mm512_sub_ps(_mm512_setzero_ps(), _mm512_min_ps(c, k(expert::kExpMax)));
    const __m512 t = _mm512_fmadd_ps(y, k(expert::kInvLn2), k(expert::kRoundInt));
    const __m512 n = _mm512_sub_ps(t, k(expert::kRoundInt));
    const __m512 r = _mm512_fnmadd_ps(n, k(expert::kLn2Lo), _mm512_fnmadd_ps(n, k(expert::kLn2Hi), y));
    __m512 p = _mm512_fmadd_ps(k(expert::kExp6), r, k(expert::kExp5));
    p = _mm512_fmadd_ps(p, r, k(expert::kExp4));
    p = _mm512_fmadd_ps(p, r, k(expert::kExp3));
    p = _mm512_fmadd_ps(p, r, k(expert::kExp2));
    p = _mm512_fmadd_ps(p, r, k(1.0f));
    p = _mm512_fmadd_ps(p, r, k(1.0f));
    // t's low bits hold n; the shift drops the rest of it.
    const __m512i exponent = _mm512_add_epi32(_mm512_castps_si512(t), _mm512_set1_epi32(127));
    const __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(exponent, 23));
    const __m512 silu = flush(_mm512_div_ps(c, _mm512_add_ps(k(1.0f), _mm512_mul_ps(p, pow2))));
    return flush(_mm512_mul_ps(flush(up), silu));
}

inline __m128i quantize(__m512 v, __m512 d) {
    const __m512 x = _mm512_div_ps(v, d);
    const __m512 sign = _mm512_and_ps(x, _mm512_set1_ps(-0.0f));
    const __m512 y = _mm512_add_ps(x, _mm512_or_ps(sign, _mm512_set1_ps(expert::kBelowHalf)));
    return _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(y));
}

}  // namespace

void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n) {
    for (int b = 0; b < n / 32; ++b, gate += 32, up += 32, q += 32) {
        const __m512 v0 = swiglu(_mm512_loadu_ps(gate), _mm512_loadu_ps(up));
        const __m512 v1 = swiglu(_mm512_loadu_ps(gate + 16), _mm512_loadu_ps(up + 16));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
        const float scale = expert::expert_quant_scale(amax);
        d[b] = expert::expert_round_fp16(scale);
        __m128i* out = reinterpret_cast<__m128i*>(q);
        // All 0 for a scale of 0, and for an infinite one, where a quotient is 0 or NaN. d[b] does not tell: it is
        // infinite from 65,520 up, where the quotients are still ordinary numbers.
        if (!(scale > 0.0f && scale <= expert::kMaxFloat)) {
            _mm_storeu_si128(out, _mm_setzero_si128());
            _mm_storeu_si128(out + 1, _mm_setzero_si128());
            continue;
        }
        _mm_storeu_si128(out, quantize(v0, _mm512_set1_ps(scale)));
        _mm_storeu_si128(out + 1, quantize(v1, _mm512_set1_ps(scale)));
    }
}

void gemv(int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y, int row0,
          int row1, int K) {
    switch (code) {
        case akd::kQtQ8_0: return gemv_q8_0(W, acts, xq, xd, y, row0, row1, K);
        case akd::kQtQ4_K: return gemv_q45_k<false>(W, acts, y, row0, row1, K);
        case akd::kQtQ5_K: return gemv_q45_k<true>(W, acts, y, row0, row1, K);
        case akd::kQtQ6_K: return gemv_q6_k(W, acts, xq, y, row0, row1, K);
        case akd::kQtIQ4_XS: return gemv_iq4_xs(W, acts, xd, y, row0, row1, K);
        default: return;
    }
}

}  // namespace torsion::cpu::avx512
