// The bits are defined operation by operation. An older MSVC contracts a * b + c into an FMA under /fp:precise.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "quant_ref.h"

#include <cfloat>
#include <cmath>
#include <cstring>

#include "qtypes.h"

// Written from the sources, not from the kernels: the per-call dots are vecdotq.cuh's vec_dot_*_q8_1 with their own
// iqs indexing (the kernels decode the same calls through per-lane structs), and the table lookup is
// get_int_from_table_16's generic path (the kernels use the __byte_perm path).

namespace akd::ref {
namespace {

float h2f(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(1024 + m), e - 25);
    return s ? -v : v;
}

float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return h2f(h);
}

// float -> fp16, round to nearest even (__float2half_rn).
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000);
    const uint32_t ax = x & 0x7fffffff;
    if (ax >= 0x7f800000) return sign | (ax > 0x7f800000 ? 0x7e00 : 0x7c00);
    if (ax >= 0x477ff000) return sign | 0x7c00;  // >= 65520 rounds to infinity
    if (ax < 0x38800000) {                        // below 2^-14: an fp16 subnormal, unit 2^-24
        const float s = std::fabs(f) * 16777216.0f;  // exact
        return sign | static_cast<uint16_t>(std::nearbyint(s));
    }
    uint32_t h = ((((ax >> 23) - 127 + 15) << 10) | ((ax & 0x7fffff) >> 13));
    const uint32_t rem = ax & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;
    return sign | static_cast<uint16_t>(h);
}

float ftz(float x) { return std::fabs(x) < FLT_MIN ? std::copysign(0.0f, x) : x; }

uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

uint32_t ld32(const int8_t* p) { return ld32(reinterpret_cast<const uint8_t*>(p)); }

int dp4a(uint32_t a, uint32_t b, int c) {
    for (int k = 0; k < 4; ++k) {
        c += static_cast<int>(static_cast<int8_t>(a >> (8 * k))) * static_cast<int>(static_cast<int8_t>(b >> (8 * k)));
    }
    return c;
}

constexpr int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// get_int_from_table_16, generic path: x = table at the low nibbles of q4's bytes, y = at the high nibbles.
void table16(uint32_t q4, uint32_t* x, uint32_t* y) {
    *x = *y = 0;
    for (int k = 0; k < 4; ++k) {
        *x |= static_cast<uint32_t>(static_cast<uint8_t>(kvalues_iq4nl[(q4 >> (8 * k)) & 0xF])) << (8 * k);
        *y |= static_cast<uint32_t>(static_cast<uint8_t>(kvalues_iq4nl[(q4 >> (8 * k + 4)) & 0xF])) << (8 * k);
    }
}

void get_scale_min_k4(int j, const uint8_t* q, int* d, int* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// ---- vec_dot_*_q8_1 (vecdotq.cuh), one call each. q8 / d8: the weight block's activations (32 or 256 int8 and
// their fp16-rounded block scales). The FMAs are those of the -use_fast_math build, including how the call's
// result enters the thread's accumulator in mmvq.cu (`tmp += vec_dot(...)`): fused for Q8_0, Q6_K and IQ4_XS,
// a separate add for Q4_K and Q5_K.

float call_q8_0(float acc, const uint8_t* blk, const int8_t* q8, float d8, int iqs) {
    int sumi = 0;
    for (int i = 0; i < 2; ++i) sumi = dp4a(ld32(blk + 2 + 4 * (iqs + i)), ld32(q8 + 4 * (iqs + i)), sumi);
    const float d = h2f(blk) * d8;
    return std::fma(d, static_cast<float>(sumi), acc);
}

// Q4_K and Q5_K share vec_dot_q4_K_q8_1_impl_vmmq's tail; hi = nullptr for Q4_K.
float call_q45_K(float acc, const uint8_t* blk, const uint8_t* qs, const uint8_t* qh, const int8_t* q8,
                 const float* d8, int iqs) {
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const uint8_t* ql = qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
    const uint32_t vl[2] = {ld32(ql), ld32(ql + 16)};
    uint32_t vh[2] = {0, 0};
    if (qh) {
        const uint8_t* h = qh + 4 * ((iqs / 2) % 4);
        vh[0] = ld32(h) >> bq8_offset;
        vh[1] = ld32(h + 16) >> bq8_offset;
    }
    int sc[2], m[2];
    get_scale_min_k4(bq8_offset, blk + 4, &sc[0], &m[0]);
    get_scale_min_k4(bq8_offset + 1, blk + 4, &sc[1], &m[1]);
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const int8_t* q8i = q8 + 32 * (bq8_offset + i) + 4 * ((iqs / 2) % 4);
        const uint32_t u0 = ld32(q8i), u1 = ld32(q8i + 16);
        const uint32_t v0 = ((vl[0] >> (4 * i)) & 0x0F0F0F0F) | (((vh[0] >> i) << 4) & 0x10101010);
        const uint32_t v1 = ((vl[1] >> (4 * i)) & 0x0F0F0F0F) | (((vh[1] >> i) << 4) & 0x10101010);
        const int dot1 = dp4a(v1, u1, dp4a(v0, u0, 0));
        const int dot2 = dp4a(0x01010101, u1, dp4a(0x01010101, u0, 0));
        const float d8i = d8[bq8_offset + i];
        sumf_d = std::fma(d8i, static_cast<float>(dot1 * sc[i]), sumf_d);
        sumf_m = std::fma(d8i, static_cast<float>(dot2 * m[i]), sumf_m);
    }
    const float dmx = h2f(blk), dmy = h2f(blk + 2);
    const float r = std::fma(sumf_d, dmx, -(sumf_m * dmy));
    return acc + r;
}

float call_q6_K(float acc, const uint8_t* blk, const int8_t* q8, const float* d8, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    uint32_t vl[2], vh[2];
    for (int j = 0; j < 2; ++j) {
        vl[j] = ld32(blk + 4 * (iqs + j));
        vh[j] = ld32(blk + 128 + 4 * (8 * (iqs / 16) + iqs % 8 + j)) >> vh_shift;
    }
    const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192) + scale_offset;
    float sumf = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        int sumi = 0;
        for (int j = 0; j < 2; ++j) {
            const uint32_t u = ld32(q8 + 32 * (bq8_offset + 2 * i) + 4 * (iqs % 8 + j));
            const uint32_t vil = (vl[j] >> (4 * i)) & 0x0F0F0F0F;
            const uint32_t vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
            sumi = dp4a(vil | vih, u, sumi);
            sumi = dp4a(0xE0E0E0E0, u, sumi);
        }
        sumf = std::fma(d8[bq8_offset + 2 * i], static_cast<float>(sumi * sc), sumf);
    }
    return std::fma(h2f(blk + 208), sumf, acc);
}

float call_iq4_xs(float acc, const uint8_t* blk, const int8_t* q8, const float* d8, int iqs) {
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        uint32_t vx, vy;
        table16(ld32(blk + 8 + 4 * (iqs + j)), &vx, &vy);
        sumi = dp4a(vx, ld32(q8 + 32 * (iqs / 4) + 4 * j), sumi);
        sumi = dp4a(vy, ld32(q8 + 32 * (iqs / 4) + 4 * (j + 4)), sumi);
    }
    uint16_t scales_h;
    std::memcpy(&scales_h, blk + 2, 2);
    const int ls = ((blk[4 + iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = h2f(blk) * d8[iqs / 4];
    return std::fma(d, static_cast<float>(sumi), acc);
}

// Lane l ends with p[l] + p[l ^ o] for o = n / 2 .. 1, as `v += __shfl_xor_sync(~0u, v, o)`; returns lane 0's.
float xor_reduce(float* p, int n) {
    for (int o = n / 2; o > 0; o >>= 1) {
        float q[32];
        for (int l = 0; l < n; ++l) q[l] = p[l] + p[l ^ o];
        for (int l = 0; l < n; ++l) p[l] = q[l];
    }
    return p[0];
}

}  // namespace

void dequant_row(int code, const uint8_t* row, float* out, int K) {
    switch (code) {
        case kQtQ5_K:
            for (int b = 0; b < K / 256; ++b) {
                const uint8_t* blk = row + b * 176;
                const uint8_t* ql = blk + 48;
                const uint8_t* qh = blk + 16;
                const float d = h2f(blk), mn = h2f(blk + 2);
                float* y = out + b * 256;
                for (int j = 0, is = 0; j < 4; ++j, is += 2, ql += 32) {
                    int sc, m;
                    get_scale_min_k4(is, blk + 4, &sc, &m);
                    const float d1 = d * static_cast<float>(sc), m1 = mn * static_cast<float>(m);
                    get_scale_min_k4(is + 1, blk + 4, &sc, &m);
                    const float d2 = d * static_cast<float>(sc), m2 = mn * static_cast<float>(m);
                    for (int l = 0; l < 32; ++l) {
                        const float p1 = d1 * static_cast<float>((ql[l] & 0xF) + ((qh[l] >> (2 * j)) & 1) * 16);
                        *y++ = p1 - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        const float p2 = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] >> (2 * j + 1)) & 1) * 16);
                        *y++ = p2 - m2;
                    }
                }
            }
            break;
        case kQtIQ4_XS:
            for (int b = 0; b < K / 256; ++b) {
                const uint8_t* blk = row + b * 136;
                const float d = h2f(blk);
                uint16_t scales_h;
                std::memcpy(&scales_h, blk + 2, 2);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((blk[4 + ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* qs = blk + 8 + 16 * ib;
                    float* y = out + b * 256 + ib * 32;
                    for (int j = 0; j < 16; ++j) {
                        y[j] = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0xf]);
                        y[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
                    }
                }
            }
            break;
        case kQtIQ4_NL:
            for (int b = 0; b < K / 32; ++b) {
                const uint8_t* blk = row + b * 18;
                const float d = h2f(blk);
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j] = d * static_cast<float>(kvalues_iq4nl[blk[2 + j] & 0xf]);
                    out[b * 32 + j + 16] = d * static_cast<float>(kvalues_iq4nl[blk[2 + j] >> 4]);
                }
            }
            break;
        case kQtBF16:
            for (int i = 0; i < K; ++i) {
                const uint32_t bits = static_cast<uint32_t>(row[2 * i] | (row[2 * i + 1] << 8)) << 16;
                std::memcpy(&out[i], &bits, 4);
            }
            break;
        case kQtF16:
            for (int i = 0; i < K; ++i) out[i] = h2f(row + 2 * i);
            break;
        default:
            for (int i = 0; i < K; ++i) out[i] = NAN;
            break;
    }
}

float div_approx_ftz(float a, float b, const float* rcp_mant) {
    a = ftz(a);
    b = ftz(b);
    float r;
    if (b == 0.0f) {
        r = std::copysign(INFINITY, b);
    } else if (std::isinf(b)) {
        r = std::copysign(0.0f, b);
    } else {
        uint32_t bits;
        std::memcpy(&bits, &b, 4);
        const int e = static_cast<int>((bits >> 23) & 0xff);
        r = ftz(std::copysign(std::ldexp(rcp_mant[bits & 0x7fffff], 127 - e), b));
    }
    return ftz(a * r);
}

void quantize_q8_1_ll(const float* x, int8_t* xq, float* xd, int K, const float* rcp_mant) {
    for (int b = 0; b < K / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[b * 32 + i]));
        amax = ftz(amax);  // the -use_fast_math build's fabsf / fmaxf flush subnormals
        const float d = div_approx_ftz(amax, 127.0f, rcp_mant);
        for (int i = 0; i < 32; ++i) {
            const float q = amax == 0.0f ? 0.0f : std::roundf(div_approx_ftz(x[b * 32 + i], d, rcp_mant));
            xq[b * 32 + i] = static_cast<int8_t>(static_cast<int>(q));
        }
        xd[b] = h2f(f2h(d));
    }
}

float qgemv_ll_dot(int code, const uint8_t* row, const int8_t* xq, const float* xd, int K) {
    float p[32] = {};
    if (code == kQtQ8_0) {
        // 32 lanes per row; lane l takes call iqs = 2 (l & 3) of blocks l / 4, l / 4 + 8, ...
        for (int l = 0; l < 32; ++l) {
            for (int b = l >> 2; b < K / 32; b += 8) {
                p[l] = call_q8_0(p[l], row + b * 34, xq + b * 32, xd[b], 2 * (l & 3));
            }
        }
        return xor_reduce(p, 32);
    }
    // 16 lanes per row, 8 per super-block, two super-blocks per pass. Lane t = sub & 7 takes calls 2t and 2t + 1
    // (iqs 4t, 4t + 2) of Q4_K / Q5_K / Q6_K, which have 16 calls per super-block, and call t (iqs 4t) of IQ4_XS,
    // which has 8.
    const int bb = qt_block_bytes(code);
    for (int sub = 0; sub < 16; ++sub) {
        const int t = sub & 7;
        for (int b = sub >> 3; b < K / 256; b += 2) {
            const uint8_t* blk = row + static_cast<size_t>(b) * bb;
            const int8_t* q8 = xq + b * 256;
            const float* d8 = xd + b * 8;
            for (int c = 0; c < (code == kQtIQ4_XS ? 1 : 2); ++c) {
                const int iqs = 4 * t + 2 * c;
                switch (code) {
                    case kQtQ4_K: p[sub] = call_q45_K(p[sub], blk, blk + 16, nullptr, q8, d8, iqs); break;
                    case kQtQ5_K: p[sub] = call_q45_K(p[sub], blk, blk + 48, blk + 16, q8, d8, iqs); break;
                    case kQtQ6_K: p[sub] = call_q6_K(p[sub], blk, q8, d8, iqs); break;
                    case kQtIQ4_XS: p[sub] = call_iq4_xs(p[sub], blk, q8, d8, iqs); break;
                    default: return NAN;
                }
            }
        }
    }
    return xor_reduce(p, 16);
}

float fgemv_dot(int code, const uint8_t* row, const float* x, int K) {
    float p[32] = {};
    for (int l = 0; l < 32; ++l) {
        for (int i = 4 * l; i < K; i += 128) {
            for (int e = 0; e < 4; ++e) {
                float w;
                if (code == kQtBF16) {
                    const uint32_t bits = static_cast<uint32_t>(row[2 * (i + e)] | (row[2 * (i + e) + 1] << 8)) << 16;
                    std::memcpy(&w, &bits, 4);
                } else {
                    std::memcpy(&w, row + 4 * (i + e), 4);
                }
                p[l] = std::fma(w, x[i + e], p[l]);
            }
        }
    }
    return xor_reduce(p, 32);
}

}  // namespace akd::ref
