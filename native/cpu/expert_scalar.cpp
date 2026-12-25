// The portable version of the expert kernels, and prepare_acts. expert_kernels.h says what the bits depend on.
//
// Unlike the reference, which mirrors llama.cpp call by call, this decodes a whole super-block to integers and sums all
// its products in groups of 4 values (one dp4a); the calls then pick their groups.

// The bits are defined operation by operation. An older MSVC contracts a * b + c into an FMA under /fp:precise.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "cpu/expert_kernels.h"

#include <cmath>

#include "cuda/qtypes.h"

namespace torsion::cpu {

void prepare_acts(const int8_t* xq, const float* xd, int K, ActBlock* out) {
    for (int b = 0; b < K / 256; ++b, xq += 256, xd += 8, ++out) {
        for (int i = 0; i < 32; ++i) {
            int s = 0;
            for (int e = 0; e < 8; ++e) s += xq[8 * i + e];
            out->sum8[i] = s;
        }
        for (int t = 0; t < 8; ++t) {
            out->sum32[t] = out->sum8[4 * t] + out->sum8[4 * t + 1] + out->sum8[4 * t + 2] + out->sum8[4 * t + 3];
            std::memcpy(out->x_iq4 + 128 * (t / 4) + 16 * (t % 4), xq + 32 * t, 16);
            std::memcpy(out->x_iq4 + 128 * (t / 4) + 64 + 16 * (t % 4), xq + 32 * t + 16, 16);
        }
        for (int j = 0; j < 4; ++j) {
            std::memcpy(out->x_even + 32 * j, xq + 64 * j, 32);
            std::memcpy(out->x_odd + 32 * j, xq + 64 * j + 32, 32);
        }
        for (int n = 0; n < 16; ++n) {
            // Q4_K, Q5_K: call n reads ints n % 4 and n % 4 + 4 of blocks 2 (n / 4) and 2 (n / 4) + 1.
            const int8_t* even = out->x_even + 32 * (n / 4) + 4 * (n % 4);
            const int8_t* odd = out->x_odd + 32 * (n / 4) + 4 * (n % 4);
            out->sum_even[n] = even[0] + even[1] + even[2] + even[3] + even[16] + even[17] + even[18] + even[19];
            out->sum_odd[n] = odd[0] + odd[1] + odd[2] + odd[3] + odd[16] + odd[17] + odd[18] + odd[19];
            out->d_even[n] = xd[2 * (n / 4)];
            out->d_odd[n] = xd[2 * (n / 4) + 1];
            // Q6_K: call n reads blocks 4 (n / 8) + (n % 8) / 4 and that + 2.
            out->d_q6_low[n] = xd[4 * (n / 8) + (n % 8) / 4];
            out->d_q6_high[n] = xd[4 * (n / 8) + (n % 8) / 4 + 2];
        }
    }
}

namespace scalar {
namespace {

float fp16(const uint8_t* p) {
    const uint32_t h = load_u16(p);
    const uint32_t exponent = (h >> 10) & 31, mantissa = h & 1023;
    float v;
    if (exponent == 0) {
        v = static_cast<float>(mantissa) * (1.0f / 16777216.0f);  // subnormal: units of 2^-24, exact
    } else {
        const uint32_t bits = ((exponent == 31 ? 255 : exponent + 112) << 23) | (mantissa << 13);
        std::memcpy(&v, &bits, 4);
    }
    return h >> 15 ? -v : v;
}

// The weights of a super-block (eight blocks for Q8_0) as integers, in the order of the values.
void decode_q8_0(const uint8_t* blk, int8_t w[256]) {
    for (int b = 0; b < 8; ++b) std::memcpy(w + 32 * b, blk + 34 * b + 2, 32);
}

template <bool Q5>
void decode_q45_k(const uint8_t* blk, int8_t w[256]) {
    const uint8_t* qs = blk + (Q5 ? 48 : 16);
    for (int j = 0; j < 4; ++j) {
        for (int e = 0; e < 32; ++e) {
            const int high = Q5 ? blk[16 + e] >> (2 * j) : 0;
            w[64 * j + e] = static_cast<int8_t>((qs[32 * j + e] & 15) | ((high & 1) << 4));
            w[64 * j + 32 + e] = static_cast<int8_t>((qs[32 * j + e] >> 4) | ((high & 2) << 3));
        }
    }
}

void decode_q6_k(const uint8_t* blk, int8_t w[256]) {
    for (int h = 0; h < 2; ++h) {
        for (int g = 0; g < 2; ++g) {
            for (int e = 0; e < 32; ++e) {
                const int low = blk[64 * h + 32 * g + e];
                const int high = blk[128 + 32 * h + e] >> (2 * g);
                w[128 * h + 32 * g + e] = static_cast<int8_t>(((low & 15) | ((high & 3) << 4)) - 32);
                w[128 * h + 32 * g + 64 + e] = static_cast<int8_t>(((low >> 4) | (high & 0x30)) - 32);
            }
        }
    }
}

void decode_iq4_xs(const uint8_t* blk, int8_t w[256]) {
    for (int t = 0; t < 8; ++t) {
        for (int e = 0; e < 16; ++e) {
            const uint8_t q = blk[8 + 16 * t + e];
            w[32 * t + e] = kIq4Values[q & 15];
            w[32 * t + 16 + e] = kIq4Values[q >> 4];
        }
    }
}

// g[i] = sum of w * x over values 4i .. 4i + 3.
void dot_groups(const int8_t w[256], const int8_t* x, int g[64]) {
    for (int i = 0; i < 64; ++i) {
        g[i] = w[4 * i] * x[4 * i] + w[4 * i + 1] * x[4 * i + 1] + w[4 * i + 2] * x[4 * i + 2] +
               w[4 * i + 3] * x[4 * i + 3];
    }
}

// The calls of one super-block, each folded into its lane of p. g: the super-block's dot_groups; d8: its 8 scales.
void add_q8_0(const uint8_t* blk, const int g[64], const float* d8, float* p) {
    for (int b = 0; b < 8; ++b) {
        const float d = fp16(blk + 34 * b) * d8[b];
        for (int t = 0; t < 4; ++t) {
            const int dot = g[8 * b + 2 * t] + g[8 * b + 2 * t + 1];
            p[4 * b + t] = std::fma(d, static_cast<float>(dot), p[4 * b + t]);
        }
    }
}

void add_q45_k(const uint8_t* blk, const int g[64], const ActBlock& a, float* p) {
    const ScalesK4 k4 = unpack_scales_k4(blk + 4);
    const auto byte = [](uint64_t bytes, int i) { return static_cast<int>((bytes >> (8 * i)) & 0xff); };
    const float d = fp16(blk), dmin = fp16(blk + 2);
    for (int n = 0; n < 16; ++n) {
        const int s = 2 * (n / 4);  // the even 32-value block
        const int* even = g + 8 * s + n % 4;
        const int* odd = even + 8;
        float dots = std::fma(a.d_even[n], static_cast<float>((even[0] + even[4]) * byte(k4.scale, s)), 0.0f);
        dots = std::fma(a.d_odd[n], static_cast<float>((odd[0] + odd[4]) * byte(k4.scale, s + 1)), dots);
        float mins = std::fma(a.d_even[n], static_cast<float>(a.sum_even[n] * byte(k4.min, s)), 0.0f);
        mins = std::fma(a.d_odd[n], static_cast<float>(a.sum_odd[n] * byte(k4.min, s + 1)), mins);
        p[n / 2] += std::fma(dots, d, -(mins * dmin));
    }
}

void add_q6_k(const uint8_t* blk, const int g[64], const ActBlock& a, float* p) {
    const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = fp16(blk + 208);
    for (int n = 0; n < 16; ++n) {
        const int h = n / 8, m = n % 8;
        const int* low = g + 32 * h + 2 * m;
        const int* high = low + 16;
        const int8_t* sc = scales + 8 * h + m / 2;
        float dots = std::fma(a.d_q6_low[n], static_cast<float>((low[0] + low[1]) * sc[0]), 0.0f);
        dots = std::fma(a.d_q6_high[n], static_cast<float>((high[0] + high[1]) * sc[4]), dots);
        p[n / 2] = std::fma(d, dots, p[n / 2]);
    }
}

void add_iq4_xs(const uint8_t* blk, const int g[64], const float* d8, float* p) {
    const float d = fp16(blk);
    const int scales_high = load_u16(blk + 2);
    const uint32_t scales_low = load_u32(blk + 4);
    for (int t = 0; t < 8; ++t) {
        int dot = 0;
        for (int i = 0; i < 8; ++i) dot += g[8 * t + i];
        const int scale = static_cast<int>((scales_low >> (4 * t)) & 15) | (((scales_high >> (2 * t)) & 3) << 4);
        p[t] = std::fma(d * d8[t], static_cast<float>(dot * (scale - 32)), p[t]);
    }
}

float xor_reduce(float* p, int lanes) {
    // After the step with offset o, lanes l and l ^ o are equal, so half of them carry on.
    for (int o = lanes / 2; o > 0; o /= 2) {
        for (int l = 0; l < o; ++l) p[l] += p[l + o];
    }
    return p[0];
}

}  // namespace

void gemv(int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y, int row0,
          int row1, int K) {
    const int blocks = K / 256;
    const size_t block_bytes = akd::qt_bytes(code, 256);
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * blocks * block_bytes;
        float p[32] = {};
        for (int b = 0; b < blocks; ++b, blk += block_bytes) {
            int8_t w[256];
            int g[64];
            float* half = p + 8 * (b & 1);
            switch (code) {
                case akd::kQtQ8_0:
                    decode_q8_0(blk, w);
                    dot_groups(w, xq + 256 * b, g);
                    add_q8_0(blk, g, xd + 8 * b, p);
                    break;
                case akd::kQtQ4_K:
                case akd::kQtQ5_K:
                    code == akd::kQtQ5_K ? decode_q45_k<true>(blk, w) : decode_q45_k<false>(blk, w);
                    dot_groups(w, xq + 256 * b, g);
                    add_q45_k(blk, g, acts[b], half);
                    break;
                case akd::kQtQ6_K:
                    decode_q6_k(blk, w);
                    dot_groups(w, xq + 256 * b, g);
                    add_q6_k(blk, g, acts[b], half);
                    break;
                case akd::kQtIQ4_XS:
                    decode_iq4_xs(blk, w);
                    dot_groups(w, xq + 256 * b, g);
                    add_iq4_xs(blk, g, xd + 8 * b, half);
                    break;
                default: return;
            }
        }
        y[r] = xor_reduce(p, code == akd::kQtQ8_0 ? 32 : 16);
    }
}

}  // namespace scalar
}  // namespace torsion::cpu
