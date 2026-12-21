#include "qwen4exp_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace akd::ref {

namespace {

inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline float silu_f(float x) { return x * sigmoid_f(x); }

inline float softplus_f(float x) { return x > 20.0f ? x : std::log(1.0f + std::exp(x)); }

inline float matvec_row(const float* row, const float* x, int K) {
    float acc = 0.0f;
    for (int i = 0; i < K; ++i) acc += row[i] * x[i];
    return acc;
}

}  // namespace

uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        uint16_t nan_m = static_cast<uint16_t>(mant >> 13);
        if (nan_m == 0) nan_m = 1;
        return static_cast<uint16_t>(sign | 0x7c00u | nan_m);
    }
    const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x800000u);
        const int shift = 14 - e;
        uint32_t res = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t res = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void rmsnorm(const float* x, const float* w, float* y, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) {
        const float weight = w ? w[i] : 1.0f;
        y[i] = x[i] * inv * weight;
    }
}

void hc_mix_norm(const float* R, const float* norm_w, float* xn_out, int d, int hc, float eps) {
    for (int s = 0; s < hc; ++s) {
        rmsnorm(R + s * d, norm_w + s * d, xn_out + s * d, d, eps);
    }
}

void hc_mix_lo_inject(const float* y_raw, float* lo_out, float* inject_out, int hc, int low_rank, bool has_inject) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int i = 0; i < low_rank; ++i) {
        lo_out[i] = silu_f(y_raw[i] * inv_hc);
    }
    if (has_inject && inject_out) {
        for (int s = 0; s < hc; ++s) {
            inject_out[s] = y_raw[low_rank + s] * inv_hc;
        }
    }
}

void hc_mix_finish(const float* xn, const float* g, float* cur_out, int d, int hc) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int i = 0; i < d; ++i) {
        float acc = 0.0f;
        // Summed in stream order s = 0, 1, ..., hc-1 (facts §3.2).
        for (int s = 0; s < hc; ++s) {
            acc += xn[s * d + i] * sigmoid_f(g[s * d + i]);
        }
        cur_out[i] = acc * inv_hc;
    }
}

void hc_mix_f32(const float* R, const float* norm_w, const float* W_di, const float* W_up, float* cur_out,
                float* inject_out, int d, int hc, int low_rank, bool has_inject, float eps) {
    const int D = hc * d;
    const int n_di = low_rank + (has_inject ? hc : 0);
    std::vector<float> xn(static_cast<size_t>(D));
    std::vector<float> y_raw(static_cast<size_t>(n_di));
    std::vector<float> lo(static_cast<size_t>(low_rank));
    std::vector<float> g(static_cast<size_t>(D));

    hc_mix_norm(R, norm_w, xn.data(), d, hc, eps);
    for (int r = 0; r < n_di; ++r) {
        y_raw[static_cast<size_t>(r)] = matvec_row(W_di + static_cast<size_t>(r) * D, xn.data(), D);
    }
    hc_mix_lo_inject(y_raw.data(), lo.data(), inject_out, hc, low_rank, has_inject);
    for (int r = 0; r < D; ++r) {
        g[static_cast<size_t>(r)] = matvec_row(W_up + static_cast<size_t>(r) * low_rank, lo.data(), low_rank);
    }
    hc_mix_finish(xn.data(), g.data(), cur_out, d, hc);
}

void hc_combine(float* R, const float* block_out, const float* inject, int d, int hc) {
    for (int s = 0; s < hc; ++s) {
        const float scale = 2.0f * sigmoid_f(inject[s]);
        float* stream = R + s * d;
        for (int i = 0; i < d; ++i) {
            stream[i] += block_out[i] * scale;
        }
    }
}

void ple_rows(const int32_t* tokens, int rank, const uint64_t mult[3], const uint64_t head_offsets[16],
              const uint64_t head_vocab_sizes[16], int32_t eos_token_id, int32_t rows_out[16]) {
    int32_t ctx[3];
    ctx[0] = tokens[rank];
    bool cut = false;
    for (int s = 1; s <= 2; ++s) {
        const bool is_null = cut || (rank < s);
        const int32_t t = is_null ? 0 : tokens[rank - s];
        cut = cut || is_null || (t == eos_token_id);
        ctx[s] = cut ? eos_token_id : t;
    }
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = 0;
        for (int i = 0; i < n; ++i) {
            mixed ^= static_cast<uint64_t>(ctx[i]) * mult[i];
        }
        for (int g = 0; g < 8; ++g) {
            const int h = (n - 2) * 8 + g;
            rows_out[h] = static_cast<int32_t>(mixed % head_vocab_sizes[h] + head_offsets[h]);
        }
    }
}

void ple_inject_step(float* R, const float* key, const float* value, const float* norm_key, const float* norm_query,
                     const float* norm_conv, const float* conv_w, float* conv_hist, int d, int hc, float eps) {
    const int D = hc * d;
    std::vector<float> kn(static_cast<size_t>(d));
    std::vector<float> qn(static_cast<size_t>(d));
    std::vector<float> gv(static_cast<size_t>(D));
    std::vector<float> nv(static_cast<size_t>(D));
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));

    for (int s = 0; s < hc; ++s) {
        rmsnorm(key + s * d, norm_key + s * d, kn.data(), d, eps);
        rmsnorm(R + s * d, norm_query + s * d, qn.data(), d, eps);
        float dot = 0.0f;
        for (int i = 0; i < d; ++i) dot += kn[static_cast<size_t>(i)] * qn[static_cast<size_t>(i)];
        const float sc = dot * inv_sqrt_d;
        const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        const float gate = sigmoid_f(sgn * std::sqrt(std::max(std::fabs(sc), 1e-6f)));
        for (int i = 0; i < d; ++i) {
            gv[static_cast<size_t>(s * d + i)] = value[i] * gate;
        }
        rmsnorm(gv.data() + s * d, norm_conv + s * d, nv.data() + s * d, d, eps);
    }

    // Dilation-3 depthwise conv over 9-token history:
    // k = 0 -> t-9 (hist[0]), k = 1 -> t-6 (hist[3]), k = 2 -> t-3 (hist[6]), k = 3 -> t (nv).
    const float* h0 = conv_hist + static_cast<size_t>(0) * D;
    const float* h3 = conv_hist + static_cast<size_t>(3) * D;
    const float* h6 = conv_hist + static_cast<size_t>(6) * D;
    for (int c = 0; c < D; ++c) {
        const float* w = conv_w + static_cast<size_t>(c) * 4;
        const float conv = w[0] * h0[c] + w[1] * h3[c] + w[2] * h6[c] + w[3] * nv[static_cast<size_t>(c)];
        R[c] = R[c] + gv[static_cast<size_t>(c)] + silu_f(conv);
    }

    // Shift history left by 1 frame and append nv at slot 8.
    std::memmove(conv_hist, conv_hist + D, static_cast<size_t>(8) * D * sizeof(float));
    std::memcpy(conv_hist + static_cast<size_t>(8) * D, nv.data(), static_cast<size_t>(D) * sizeof(float));
}

void gdn_step(const float* qkvz, const float* ba, const float* conv_w, float* conv_state, const float* dt_bias,
              const float* ssm_a, const float* ssm_norm, float* ssm_state, float* y_out, int Hk, int Hv, int dk,
              float eps) {
    const int C = 2 * Hk * dk + Hv * dk;
    std::vector<float> conv_out(static_cast<size_t>(C));

    // Causal conv k=4 + SiLU.
    for (int ch = 0; ch < C; ++ch) {
        const float s0 = conv_state[ch];
        const float s1 = conv_state[C + ch];
        const float s2 = conv_state[2 * C + ch];
        const float xn = qkvz[ch];
        const float* w = conv_w + static_cast<size_t>(ch) * 4;
        const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + xn * w[3];
        conv_out[static_cast<size_t>(ch)] = silu_f(y);
        conv_state[ch] = s1;
        conv_state[C + ch] = s2;
        conv_state[2 * C + ch] = xn;
    }

    // L2 norm q and k per head.
    std::vector<float> q(static_cast<size_t>(Hk * dk));
    std::vector<float> k(static_cast<size_t>(Hk * dk));
    for (int h = 0; h < Hk; ++h) {
        float tq = 0.0f, tk = 0.0f;
        for (int i = 0; i < dk; ++i) {
            const float qv = conv_out[static_cast<size_t>(h * dk + i)];
            const float kv = conv_out[static_cast<size_t>(Hk * dk + h * dk + i)];
            tq += qv * qv;
            tk += kv * kv;
        }
        const float iq = 1.0f / std::sqrt(tq + eps);
        const float ik = 1.0f / std::sqrt(tk + eps);
        for (int i = 0; i < dk; ++i) {
            q[static_cast<size_t>(h * dk + i)] = conv_out[static_cast<size_t>(h * dk + i)] * iq;
            k[static_cast<size_t>(h * dk + i)] = conv_out[static_cast<size_t>(Hk * dk + h * dk + i)] * ik;
        }
    }

    // Gated delta rule + sigmoid-gated RMSNorm per value head.
    // Note facts §3.7: ba[0..Hv) = beta, ba[Hv..2*Hv) = alpha; output gate is sigmoid(z) (NOT silu).
    const float* z = qkvz + C;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dk));
    std::vector<float> o_head(static_cast<size_t>(dk));
    std::vector<float> onorm(static_cast<size_t>(dk));

    for (int h = 0; h < Hv; ++h) {
        const int kh = h % Hk;
        const float* qh = q.data() + kh * dk;
        const float* khp = k.data() + kh * dk;
        const float* vh = conv_out.data() + 2 * Hk * dk + h * dk;
        const float beta = sigmoid_f(ba[h]);
        const float decay = std::exp(softplus_f(ba[Hv + h] + dt_bias[h]) * ssm_a[h]);
        float* S = ssm_state + static_cast<size_t>(h) * dk * dk;

        for (int j = 0; j < dk; ++j) {
            float* Srow = S + static_cast<size_t>(j) * dk;
            float sk = 0.0f;
            for (int i = 0; i < dk; ++i) {
                Srow[i] *= decay;
                sk += Srow[i] * khp[i];
            }
            const float delta = (vh[j] - sk) * beta;
            float oj = 0.0f;
            for (int i = 0; i < dk; ++i) {
                Srow[i] += khp[i] * delta;
                oj += Srow[i] * qh[i];
            }
            o_head[static_cast<size_t>(j)] = oj * scale;
        }

        rmsnorm(o_head.data(), ssm_norm, onorm.data(), dk, eps);
        const float* zh = z + h * dk;
        float* yh = y_out + h * dk;
        for (int j = 0; j < dk; ++j) {
            yh[j] = onorm[static_cast<size_t>(j)] * sigmoid_f(zh[j]);
        }
    }
}

void qsa_rope_neox(float* x, int head_dim, int n_rot, int pos, float theta) {
    (void)head_dim;
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
        const float ang = static_cast<float>(pos) * freq;
        const float c = std::cos(ang);
        const float s = std::sin(ang);
        const float x1 = x[i];
        const float x2 = x[i + half];
        x[i] = x1 * c - x2 * s;
        x[i + half] = x2 * c + x1 * s;
    }
}

void qsa_pool_key(const uint16_t* raw_k_f16_4, const float* k_norm_w, int block_idx, int dim, int n_rot, float theta,
                  float eps, uint16_t* pooled_out_f16) {
    std::vector<float> pk(static_cast<size_t>(dim));
    for (int i = 0; i < dim; ++i) {
        const float k0 = f16_bits_to_f32(raw_k_f16_4[0 * dim + i]);
        const float k1 = f16_bits_to_f32(raw_k_f16_4[1 * dim + i]);
        const float k2 = f16_bits_to_f32(raw_k_f16_4[2 * dim + i]);
        const float k3 = f16_bits_to_f32(raw_k_f16_4[3 * dim + i]);
        pk[static_cast<size_t>(i)] = (((k0 + k1) + k2) + k3) * 0.25f;
    }
    rmsnorm(pk.data(), k_norm_w, pk.data(), dim, eps);
    qsa_rope_neox(pk.data(), dim, n_rot, block_idx * 4, theta);
    for (int i = 0; i < dim; ++i) {
        pooled_out_f16[i] = f32_to_f16_bits(pk[static_cast<size_t>(i)]);
    }
}

void qsa_indexer_scores(const float* iq, const uint16_t* pooled_k_f16, int n_pool, int n_heads, int dim,
                        float* scores_out) {
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int b = 0; b < n_pool; ++b) {
        const uint16_t* pk = pooled_k_f16 + static_cast<size_t>(b) * dim;
        float sum = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float* qh = iq + static_cast<size_t>(h) * dim;
            float dot = 0.0f;
            for (int i = 0; i < dim; ++i) {
                dot += qh[i] * f16_bits_to_f32(pk[i]);
            }
            if (dot > 0.0f) sum += dot;
        }
        scores_out[b] = sum * inv_sqrt_d;
    }
}

int qsa_top_k_blocks(const float* scores, int n_pool, int k, int32_t* out_ids) {
    const int n_top = std::min(n_pool, k);
    if (n_top <= 0) return 0;
    std::vector<int32_t> idx(static_cast<size_t>(n_pool));
    for (int i = 0; i < n_pool; ++i) idx[static_cast<size_t>(i)] = i;
    auto cmp = [&](int32_t a, int32_t b) {
        const float sa = scores[a];
        const float sb = scores[b];
        if (sa != sb) return sa > sb;
        return a < b;  // ties go to the lower block index
    };
    std::partial_sort(idx.begin(), idx.begin() + n_top, idx.end(), cmp);
    for (int i = 0; i < n_top; ++i) out_ids[i] = idx[static_cast<size_t>(i)];
    return n_top;
}

void qsa_attn_step(const float* q, const float* gate, const uint16_t* kc_f16, const uint16_t* vc_f16, int rank,
                   int Hq, int Hkv, int hd, int block_size, int top_k_blocks, const int32_t* picked_blocks,
                   int n_picked, float* y_out) {
    const int seq = rank + 1;
    const int n_pool = seq / block_size;
    std::vector<int> cells;
    if (n_pool <= top_k_blocks) {
        cells.resize(static_cast<size_t>(seq));
        for (int t = 0; t < seq; ++t) cells[static_cast<size_t>(t)] = t;
    } else {
        const int tail_start = n_pool * block_size;
        const int tail_len = seq - tail_start;
        cells.reserve(static_cast<size_t>(n_picked * block_size + tail_len));
        for (int i = 0; i < n_picked; ++i) {
            const int b = picked_blocks[i];
            for (int j = 0; j < block_size; ++j) cells.push_back(b * block_size + j);
        }
        for (int t = tail_start; t < seq; ++t) cells.push_back(t);
    }

    const int n_cells = static_cast<int>(cells.size());
    const int gqa = Hq / Hkv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> logits(static_cast<size_t>(n_cells));

    for (int h = 0; h < Hq; ++h) {
        const int kv = h / gqa;
        const float* qh = q + static_cast<size_t>(h) * hd;
        const float* gh = gate + static_cast<size_t>(h) * hd;
        float mx = -std::numeric_limits<float>::infinity();
        for (int ci = 0; ci < n_cells; ++ci) {
            const int t = cells[static_cast<size_t>(ci)];
            const uint16_t* krow = kc_f16 + (static_cast<size_t>(t) * Hkv + kv) * hd;
            float dot = 0.0f;
            for (int d = 0; d < hd; ++d) dot += qh[d] * f16_bits_to_f32(krow[d]);
            const float s = dot * scale;
            logits[static_cast<size_t>(ci)] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int ci = 0; ci < n_cells; ++ci) {
            const float e = std::exp(logits[static_cast<size_t>(ci)] - mx);
            logits[static_cast<size_t>(ci)] = e;
            sum += e;
        }
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        float* yh = y_out + static_cast<size_t>(h) * hd;
        for (int d = 0; d < hd; ++d) {
            float acc = 0.0f;
            for (int ci = 0; ci < n_cells; ++ci) {
                const int t = cells[static_cast<size_t>(ci)];
                const uint16_t* vrow = vc_f16 + (static_cast<size_t>(t) * Hkv + kv) * hd;
                acc += (logits[static_cast<size_t>(ci)] * inv) * f16_bits_to_f32(vrow[d]);
            }
            yh[d] = acc * sigmoid_f(gh[d]);
        }
    }
}

void moe_route(const float* logits, int n_experts, int k, int32_t* ids_out, float* weights_out) {
    std::vector<float> p(static_cast<size_t>(n_experts));
    float mx = -std::numeric_limits<float>::infinity();
    for (int e = 0; e < n_experts; ++e) {
        if (logits[e] > mx) mx = logits[e];
    }
    float sum = 0.0f;
    for (int e = 0; e < n_experts; ++e) {
        p[static_cast<size_t>(e)] = std::exp(logits[e] - mx);
        sum += p[static_cast<size_t>(e)];
    }
    const float inv_s = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int e = 0; e < n_experts; ++e) p[static_cast<size_t>(e)] *= inv_s;

    std::vector<uint8_t> used(static_cast<size_t>(n_experts), 0);
    float top_sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        int best_e = -1;
        float best_p = -1.0f;
        for (int e = 0; e < n_experts; ++e) {
            if (used[static_cast<size_t>(e)]) continue;
            // Strict `>` keeps the lower expert index on ties (facts §3.9).
            if (best_e < 0 || p[static_cast<size_t>(e)] > best_p) {
                best_e = e;
                best_p = p[static_cast<size_t>(e)];
            }
        }
        used[static_cast<size_t>(best_e)] = 1;
        ids_out[i] = best_e;
        weights_out[i] = best_p;
        top_sum += best_p;
    }
    const float inv = 1.0f / std::max(top_sum, 6.103515625e-5f);
    for (int i = 0; i < k; ++i) {
        weights_out[i] *= inv;
    }
}

void moe_combine_with_shared(const float* expert_outs, const float* weights, int k, const float* shared_out,
                             float shared_gate_logit, float* out, int d) {
    const float sh_gate = sigmoid_f(shared_gate_logit);
    for (int j = 0; j < d; ++j) {
        float acc = 0.0f;
        // Selection order 0..k-1 (facts §3.9).
        for (int i = 0; i < k; ++i) {
            acc += weights[i] * expert_outs[static_cast<size_t>(i) * d + j];
        }
        out[j] = acc + shared_out[j] * sh_gate;
    }
}

}  // namespace akd::ref
