// The expert kernels for AVX2 with FMA3 and F16C. expert_kernels.h says what the bits depend on; the 16 accumulator
// lanes are two ymm registers (four for Q8_0's 32).
//
// AVX2 has no vpdpbusd. vpmaddubsw multiplies unsigned by signed bytes and adds neighbours into 16 bits with signed
// saturation, so each use must stay within +-32767. Activations are in [-127, 127]:
//   Q4_K, Q5_K  weights 0..31: a pair is at most 2 * 31 * 127 = 7,874, and two pairs added in 16 bits 15,748.
//   Q6_K        weights 0..63 before the bias of 32: 2 * 63 * 127 = 16,002. The bias' share, 32 * (x0 + x1), is at most
//               8,128 and the difference is the pair's true value, at most 2 * 32 * 127 = 8,128.
//   Q8_0        signed weights: |w| is the unsigned operand and the activation takes w's sign. |-128| = 128 is right as
//               an unsigned byte, and -x is exact because x is never -128. 2 * 128 * 127 = 32,512.
//   IQ4_XS      signed as well, |w| <= 127: 2 * 127 * 127 = 32,258.
// vpmaddwd then widens to 32 bits, multiplying by a scale or by 1; its sums are far below 2^31.
//
// Everything here has internal linkage and tables are loaded from constants inside the functions: a vector constant at
// namespace scope would be initialized with AVX code at start-up, on any CPU.

// The bits are defined operation by operation. An older MSVC contracts a * b + c into an FMA under /fp:precise.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "cpu/expert_kernels.h"

#include <immintrin.h>

#include "core/expert_act.h"
#include "cuda/qtypes.h"

namespace torsion::cpu::avx2 {
namespace {

// Bytes of weights fetched ahead of the ones being multiplied; the hardware prefetcher stops at every 4 KiB page.
constexpr int kPrefetchBytes = 2048;

template <int Bytes>
inline void prefetch(const uint8_t* p) {
    const char* ahead = reinterpret_cast<const char*>(p) + kPrefetchBytes;
    for (int o = 0; o < Bytes; o += 64) _mm_prefetch(ahead + o, _MM_HINT_T0);
}

inline __m256i loadu(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

inline __m256i low_nibbles(__m256i q) { return _mm256_and_si256(q, _mm256_set1_epi8(15)); }
inline __m256i high_nibbles(__m256i q) { return low_nibbles(_mm256_srli_epi16(q, 4)); }

inline __m256 fp16x8(const uint8_t* p) {
    return _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(load_u16(p))));
}

// The sums of neighbours: a0 + a1, a2 + a3, ..., b0 + b1, ...
inline __m256i add_pairs(__m256i a, __m256i b) {
    return _mm256_permute4x64_epi64(_mm256_hadd_epi32(a, b), _MM_SHUFFLE(3, 1, 2, 0));
}

// Values 0, 2, .. and 1, 3, .. of the 16 in (a, b).
inline __m256 evens(__m256 a, __m256 b) {
    return _mm256_castpd_ps(
        _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0x88)), _MM_SHUFFLE(3, 1, 2, 0)));
}
inline __m256 odds(__m256 a, __m256 b) {
    return _mm256_castpd_ps(
        _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0xDD)), _MM_SHUFFLE(3, 1, 2, 0)));
}

// Lane 0 of the xor reduction over 16 lanes, 0-7 in a and 8-15 in b.
inline float xor_reduce(__m256 a, __m256 b) {
    __m256 v = _mm256_add_ps(a, b);
    v = _mm256_add_ps(v, _mm256_permute2f128_ps(v, v, 0x01));
    v = _mm256_add_ps(v, _mm256_shuffle_ps(v, v, 0x4E));
    v = _mm256_add_ps(v, _mm256_shuffle_ps(v, v, 0xB1));
    return _mm256_cvtss_f32(v);
}

// 16-bit factors: bytes[a] in the first eight, bytes[b] in the last eight.
inline __m256i two_factors(__m128i bytes, int a, int b) {
    const __m128i index =
        _mm_unpacklo_epi64(_mm_set1_epi8(static_cast<char>(a)), _mm_set1_epi8(static_cast<char>(b)));
    return _mm256_cvtepi8_epi16(_mm_shuffle_epi8(bytes, index));
}

// Two registers of 8 calls each.
struct Calls {
    __m256 first, last;
};

// ---- Q4_K, Q5_K

// The scaled dots of 8 calls: call k is ints k and k + 4 of the 32-byte weight group w0, call 4 + k those of w1.
// factors: each group's scale, in its half.
inline __m256 scaled_dots_q45_k(__m256i w0, __m256i w1, const int8_t* x, __m256i factors) {
    const __m256i a = _mm256_maddubs_epi16(w0, loadu(x)), b = _mm256_maddubs_epi16(w1, loadu(x + 32));
    const __m256i sums = _mm256_add_epi16(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(sums, factors));
}

inline __m256 scaled_sums_q45_k(const int32_t* sums, __m256i factors) {
    return _mm256_cvtepi32_ps(_mm256_mullo_epi32(loadu(sums), _mm256_srli_epi32(factors, 16)));
}

// Bit `bit` of every byte, moved to the value 16.
inline __m256i fifth_bits(__m256i qh, int bit) {
    const __m256i mask = _mm256_set1_epi8(static_cast<char>(1 << bit));
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mask), mask), _mm256_set1_epi8(16));
}

// The values of calls 8h .. 8h + 7, which use weight groups 2h and 2h + 1.
template <bool Q5>
inline __m256 half_calls_q45_k(const uint8_t* blk, const ActBlock& a, __m128i scales, __m128i mins, __m256 d,
                               __m256 dmin, int h) {
    const __m256i q0 = loadu(blk + (Q5 ? 48 : 16) + 64 * h), q1 = loadu(blk + (Q5 ? 48 : 16) + 64 * h + 32);
    __m256i even0 = low_nibbles(q0), even1 = low_nibbles(q1), odd0 = high_nibbles(q0), odd1 = high_nibbles(q1);
    if constexpr (Q5) {
        const __m256i qh = loadu(blk + 16);
        even0 = _mm256_or_si256(even0, fifth_bits(qh, 4 * h));
        odd0 = _mm256_or_si256(odd0, fifth_bits(qh, 4 * h + 1));
        even1 = _mm256_or_si256(even1, fifth_bits(qh, 4 * h + 2));
        odd1 = _mm256_or_si256(odd1, fifth_bits(qh, 4 * h + 3));
    }
    const __m256 d_even = _mm256_load_ps(a.d_even + 8 * h), d_odd = _mm256_load_ps(a.d_odd + 8 * h);
    const int even = 4 * h, odd = 4 * h + 1;  // the group 2h blocks; those of group 2h + 1 are 2 on
    __m256 sum_d = _mm256_fmadd_ps(
        d_even, scaled_dots_q45_k(even0, even1, a.x_even + 64 * h, two_factors(scales, even, even + 2)),
        _mm256_setzero_ps());
    sum_d = _mm256_fmadd_ps(
        d_odd, scaled_dots_q45_k(odd0, odd1, a.x_odd + 64 * h, two_factors(scales, odd, odd + 2)), sum_d);
    __m256 sum_m = _mm256_fmadd_ps(
        d_even, scaled_sums_q45_k(a.sum_even + 8 * h, two_factors(mins, even, even + 2)), _mm256_setzero_ps());
    sum_m = _mm256_fmadd_ps(d_odd, scaled_sums_q45_k(a.sum_odd + 8 * h, two_factors(mins, odd, odd + 2)), sum_m);
    return _mm256_fmsub_ps(sum_d, d, _mm256_mul_ps(sum_m, dmin));
}

template <bool Q5>
inline Calls calls_q45_k(const uint8_t* blk, const ActBlock& a) {
    const ScalesK4 k4 = unpack_scales_k4(blk + 4);
    const __m128i scales = _mm_cvtsi64_si128(static_cast<long long>(k4.scale));
    const __m128i mins = _mm_cvtsi64_si128(static_cast<long long>(k4.min));
    const __m256 d = fp16x8(blk), dmin = fp16x8(blk + 2);
    return {half_calls_q45_k<Q5>(blk, a, scales, mins, d, dmin, 0),
            half_calls_q45_k<Q5>(blk, a, scales, mins, d, dmin, 1)};
}

// Super-block b feeds lanes 0-7 if b is even and 8-15 if it is odd: call 2t, then call 2t + 1, to the t-th of them.
template <bool Q5>
void gemv_q45_k(const uint8_t* W, const ActBlock* acts, float* y, int row0, int row1, int K) {
    constexpr int kBytes = Q5 ? 176 : 144;
    const int blocks = K / 256;
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * blocks * kBytes;
        __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int b = 0; b < blocks; ++b, blk += kBytes) {
            prefetch<kBytes>(blk);
            const Calls c = calls_q45_k<Q5>(blk, acts[b]);
            acc[b & 1] = _mm256_add_ps(acc[b & 1], evens(c.first, c.last));
            acc[b & 1] = _mm256_add_ps(acc[b & 1], odds(c.first, c.last));
        }
        y[r] = xor_reduce(acc[0], acc[1]);
    }
}

// ---- Q6_K

// The 16-bit pair sums of (w - 32) * x, w in 0 .. 63.
inline __m256i pair_sums_q6_k(__m256i w, const int8_t* x) {
    const __m256i v = loadu(x);
    return _mm256_sub_epi16(_mm256_maddubs_epi16(w, v), _mm256_maddubs_epi16(_mm256_set1_epi8(32), v));
}

// The values of calls 8h .. 8h + 7 before the block's scale d. Weight group g (32 bytes at 64h + 32g) makes calls
// 8h + 4g + k, each from two neighbouring ints: its low nibbles are block 4h + g, its high nibbles block 4h + g + 2,
// and their top two bits are bits 2g and 2g + 4 of the bytes qh[32h ..].
inline __m256 half_calls_q6_k(const uint8_t* blk, const ActBlock& a, const int8_t* xq, __m128i scales, int h) {
    const __m256i q0 = loadu(blk + 64 * h), q1 = loadu(blk + 64 * h + 32), qh = loadu(blk + 128 + 32 * h);
    const __m256i bits_0_1 = _mm256_set1_epi8(3), bits_4_5 = _mm256_set1_epi8(0x30);
    const __m256i qh1 = _mm256_srli_epi16(qh, 2);
    const __m256i low0 = _mm256_or_si256(low_nibbles(q0), _mm256_slli_epi16(_mm256_and_si256(qh, bits_0_1), 4));
    const __m256i low1 = _mm256_or_si256(low_nibbles(q1), _mm256_slli_epi16(_mm256_and_si256(qh1, bits_0_1), 4));
    const __m256i high0 = _mm256_or_si256(high_nibbles(q0), _mm256_and_si256(qh, bits_4_5));
    const __m256i high1 = _mm256_or_si256(high_nibbles(q1), _mm256_and_si256(qh1, bits_4_5));

    const int8_t* x = xq + 128 * h;
    const int s = 8 * h;  // one scale per pair of calls: s .. s + 3 for the low nibbles, s + 4 .. s + 7 for the high
    const auto scaled = [&](__m256i w0, __m256i w1, const int8_t* x0, int s0) {
        const __m256i dots0 = _mm256_madd_epi16(pair_sums_q6_k(w0, x0), two_factors(scales, s0, s0 + 1));
        const __m256i dots1 = _mm256_madd_epi16(pair_sums_q6_k(w1, x0 + 32), two_factors(scales, s0 + 2, s0 + 3));
        return _mm256_cvtepi32_ps(add_pairs(dots0, dots1));
    };
    const __m256 sum =
        _mm256_fmadd_ps(_mm256_load_ps(a.d_q6_low + 8 * h), scaled(low0, low1, x, s), _mm256_setzero_ps());
    return _mm256_fmadd_ps(_mm256_load_ps(a.d_q6_high + 8 * h), scaled(high0, high1, x + 64, s + 4), sum);
}

// Lanes as in gemv_q45_k; a call folds into its lane with d as the multiplier.
void gemv_q6_k(const uint8_t* W, const ActBlock* acts, const int8_t* xq, float* y, int row0, int row1, int K) {
    constexpr int kBytes = 210;
    const int blocks = K / 256;
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * blocks * kBytes;
        __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int b = 0; b < blocks; ++b, blk += kBytes) {
            prefetch<kBytes>(blk);
            const __m128i scales = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192));
            const __m256 first = half_calls_q6_k(blk, acts[b], xq + 256 * b, scales, 0);
            const __m256 last = half_calls_q6_k(blk, acts[b], xq + 256 * b, scales, 1);
            const __m256 d = fp16x8(blk + 208);
            acc[b & 1] = _mm256_fmadd_ps(d, evens(first, last), acc[b & 1]);
            acc[b & 1] = _mm256_fmadd_ps(d, odds(first, last), acc[b & 1]);
        }
        y[r] = xor_reduce(acc[0], acc[1]);
    }
}

// ---- signed weights (IQ4_XS, Q8_0)

// Sums of 4 neighbouring products w * x, exact for w in [-128, 127] and x in [-127, 127].
inline __m256i dots_signed(__m256i w, __m256i x) {
    const __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

// ---- IQ4_XS

// The unscaled dots of blocks t .. t + 3, one call each.
inline __m128i block_dots_iq4_xs(const uint8_t* blk, const int8_t* x, int t) {
    const __m256i table =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4Values)));
    const auto dots = [&](int i) {
        // 16 bytes: the low nibbles are values 0-15 and the high nibbles 16-31.
        const __m256i q =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 16 * i)));
        const __m256i index = low_nibbles(_mm256_srlv_epi64(q, _mm256_setr_epi64x(0, 0, 4, 4)));
        return dots_signed(_mm256_shuffle_epi8(table, index), loadu(x + 32 * i));
    };
    const __m256i sums =
        _mm256_hadd_epi32(_mm256_hadd_epi32(dots(t), dots(t + 1)), _mm256_hadd_epi32(dots(t + 2), dots(t + 3)));
    return _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
}

// Super-block b feeds lanes 0-7 if b is even and 8-15 if it is odd, one call each.
void gemv_iq4_xs(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int row0, int row1, int K) {
    constexpr int kBytes = 136;
    const int blocks = K / 256;
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * blocks * kBytes;
        __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int b = 0; b < blocks; ++b, blk += kBytes) {
            prefetch<kBytes>(blk);
            const int8_t* x = xq + 256 * b;
            const __m256i dots = _mm256_set_m128i(block_dots_iq4_xs(blk, x, 4), block_dots_iq4_xs(blk, x, 0));
            // 6-bit scales less 32: 4 low bits from the nibbles of bytes 4-7, 2 high bits from the 16 bits at byte 2.
            const __m256i low =
                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(load_u32(blk + 4))),
                                                   _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                                 _mm256_set1_epi32(15));
            const __m256i high = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(load_u16(blk + 2)), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                _mm256_set1_epi32(3));
            const __m256i scale =
                _mm256_sub_epi32(_mm256_or_si256(low, _mm256_slli_epi32(high, 4)), _mm256_set1_epi32(32));
            const __m256 d = _mm256_mul_ps(fp16x8(blk), _mm256_loadu_ps(xd + 8 * b));
            acc[b & 1] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_mullo_epi32(dots, scale)), acc[b & 1]);
        }
        y[r] = xor_reduce(acc[0], acc[1]);
    }
}

// ---- Q8_0

// The scales of eight blocks times those of their activations.
inline __m256 factors_q8_0(const uint8_t* blk, const float* d8) {
    const auto half = [blk](int i) { return static_cast<short>(load_u16(blk + 34 * i)); };
    const __m128i d = _mm_setr_epi16(half(0), half(1), half(2), half(3), half(4), half(5), half(6), half(7));
    return _mm256_mul_ps(_mm256_cvtph_ps(d), _mm256_loadu_ps(d8));
}

// Eight blocks per step, one call (two neighbouring ints) for each of the 32 lanes.
void gemv_q8_0(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int row0, int row1, int K) {
    constexpr int kBytes = 8 * 34;
    const int steps = K / 256;
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * steps * kBytes;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int b = 0; b < steps; ++b, blk += kBytes) {
            prefetch<kBytes>(blk);
            const __m256 d = factors_q8_0(blk, xd + 8 * b);
            __m256i pair = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);  // the blocks behind a register's calls
            for (int i = 0; i < 4; ++i) {
                const uint8_t* q = blk + 68 * i;
                const int8_t* x = xq + 256 * b + 64 * i;
                const __m256i sums =
                    add_pairs(dots_signed(loadu(q + 2), loadu(x)), dots_signed(loadu(q + 34 + 2), loadu(x + 32)));
                acc[i] = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(d, pair), _mm256_cvtepi32_ps(sums), acc[i]);
                pair = _mm256_add_epi32(pair, _mm256_set1_epi32(2));
            }
        }
        // Offset 16 first: lanes 0-15 are acc[0], acc[1] and lanes 16-31 acc[2], acc[3].
        y[r] = xor_reduce(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
    }
}

// ---- The activation

// core/expert_act.h, step for step, on 8 values. The sign of a flushed zero is dropped, as no later step reads it.

inline __m256 absolute(__m256 x) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x); }

inline __m256 flush(__m256 x) {
    return _mm256_and_ps(x, _mm256_cmp_ps(absolute(x), _mm256_set1_ps(expert::kMinNormal), _CMP_GT_OQ));
}

inline __m256 swiglu(__m256 gate, __m256 up) {
    const auto k = [](float v) { return _mm256_set1_ps(v); };
    const __m256 c = _mm256_max_ps(gate, k(-expert::kExpMax));
    const __m256 y = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_min_ps(c, k(expert::kExpMax)));
    const __m256 t = _mm256_fmadd_ps(y, k(expert::kInvLn2), k(expert::kRoundInt));
    const __m256 n = _mm256_sub_ps(t, k(expert::kRoundInt));
    const __m256 r = _mm256_fnmadd_ps(n, k(expert::kLn2Lo), _mm256_fnmadd_ps(n, k(expert::kLn2Hi), y));
    __m256 p = _mm256_fmadd_ps(k(expert::kExp6), r, k(expert::kExp5));
    p = _mm256_fmadd_ps(p, r, k(expert::kExp4));
    p = _mm256_fmadd_ps(p, r, k(expert::kExp3));
    p = _mm256_fmadd_ps(p, r, k(expert::kExp2));
    p = _mm256_fmadd_ps(p, r, k(1.0f));
    p = _mm256_fmadd_ps(p, r, k(1.0f));
    // t's low bits hold n; the shift drops the rest of it.
    const __m256i exponent = _mm256_add_epi32(_mm256_castps_si256(t), _mm256_set1_epi32(127));
    const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23));
    const __m256 silu = flush(_mm256_div_ps(c, _mm256_add_ps(k(1.0f), _mm256_mul_ps(p, pow2))));
    return flush(_mm256_mul_ps(flush(up), silu));
}

inline __m256i quantize(__m256 v, __m256 d) {
    const __m256 x = _mm256_div_ps(v, d);
    const __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0f));
    return _mm256_cvttps_epi32(_mm256_add_ps(x, _mm256_or_ps(sign, _mm256_set1_ps(expert::kBelowHalf))));
}

inline float largest(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ps(m, _mm_movehdup_ps(m)));
}

}  // namespace

void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n) {
    for (int b = 0; b < n / 32; ++b, gate += 32, up += 32, q += 32) {
        __m256 v[4];
        for (int i = 0; i < 4; ++i) v[i] = swiglu(_mm256_loadu_ps(gate + 8 * i), _mm256_loadu_ps(up + 8 * i));
        const float amax = largest(_mm256_max_ps(_mm256_max_ps(absolute(v[0]), absolute(v[1])),
                                                 _mm256_max_ps(absolute(v[2]), absolute(v[3]))));
        const float scale = expert::expert_quant_scale(amax);
        d[b] = expert::expert_round_fp16(scale);
        __m256i* out = reinterpret_cast<__m256i*>(q);
        // All 0 for a scale of 0, and for an infinite one, where a quotient is 0 or NaN. d[b] does not tell: it is
        // infinite from 65,520 up, where the quotients are still ordinary numbers.
        if (!(scale > 0.0f && scale <= expert::kMaxFloat)) {
            _mm256_storeu_si256(out, _mm256_setzero_si256());
            continue;
        }
        const __m256 ds = _mm256_set1_ps(scale);
        const __m256i q01 = _mm256_packs_epi32(quantize(v[0], ds), quantize(v[1], ds));
        const __m256i q23 = _mm256_packs_epi32(quantize(v[2], ds), quantize(v[3], ds));
        // The packs work within 128-bit halves, which leaves the values in groups of 4 in the order below.
        _mm256_storeu_si256(out, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(q01, q23),
                                                             _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
    }
}

void gemv(int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y, int row0,
          int row1, int K) {
    switch (code) {
        case akd::kQtQ8_0: return gemv_q8_0(W, xq, xd, y, row0, row1, K);
        case akd::kQtQ4_K: return gemv_q45_k<false>(W, acts, y, row0, row1, K);
        case akd::kQtQ5_K: return gemv_q45_k<true>(W, acts, y, row0, row1, K);
        case akd::kQtQ6_K: return gemv_q6_k(W, acts, xq, y, row0, row1, K);
        case akd::kQtIQ4_XS: return gemv_iq4_xs(W, xq, xd, y, row0, row1, K);
        default: return;
    }
}

}  // namespace torsion::cpu::avx2
