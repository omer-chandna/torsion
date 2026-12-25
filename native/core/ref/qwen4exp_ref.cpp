#include "qwen4exp_ref.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace akd::ref::q4x {

float Math::operator()(Fn f, float x) const {
    const double d = x;
    switch (f) {
        case Fn::Exp: return static_cast<float>(std::exp(d));
        case Fn::Sigmoid: return static_cast<float>(1.0 / (1.0 + std::exp(-d)));
        case Fn::Silu: return static_cast<float>(d / (1.0 + std::exp(-d)));
        case Fn::Recip: return static_cast<float>(1.0 / d);
        case Fn::Softplus: return x > 20.0f ? x : static_cast<float>(std::log1p(std::exp(d)));
        case Fn::Exp2: return static_cast<float>(std::exp2(d));
        case Fn::Log2: return static_cast<float>(std::log2(d));
        case Fn::Cos: return static_cast<float>(std::cos(d));
        case Fn::Sin: return static_cast<float>(std::sin(d));
    }
    return 0.f;
}

const Math& libm() {
    static const Math m;
    return m;
}

namespace {

// 1 / sqrt(mean(x^2) + eps) over n values (the sum in double: the GPU's order is its own).
float rms_inv(const float* x, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    return static_cast<float>(1.0 / std::sqrt(ss / n + static_cast<double>(eps)));
}

// The 32-lane xor butterflies of a warp reduction (lane l adds lane l ^ o for o = 16, 8, 4, 2, 1).
void bfly_sum(float* v) {
    for (int o = 16; o > 0; o >>= 1) {
        float n[32];
        for (int l = 0; l < 32; ++l) n[l] = v[l] + v[l ^ o];
        std::copy(n, n + 32, v);
    }
}

void bfly_max(float* v) {
    for (int o = 16; o > 0; o >>= 1) {
        float n[32];
        for (int l = 0; l < 32; ++l) n[l] = std::fmax(v[l], v[l ^ o]);
        std::copy(n, n + 32, v);
    }
}

}  // namespace

void hc_norm(const float* R, const float* gamma, float* xn, float eps) {
    for (int s = 0; s < kHc; ++s) {
        const float* x = R + s * kD;
        const float inv = rms_inv(x, kD, eps);
        for (int i = 0; i < kD; ++i) xn[s * kD + i] = (inv * x[i]) * gamma[s * kD + i];
    }
}

void hc_lo(const float* y, float* lo, float* inj, const Math& m) {
    for (int i = 0; i < kLow; ++i) lo[i] = m(Fn::Silu, 0.25f * y[i]);
    if (inj) {
        for (int s = 0; s < kHc; ++s) inj[s] = 0.25f * y[kLow + s];
    }
}

void hc_pre(const float* xn, const float* g, float* cur, bool fused, const Math& m) {
    for (int i = 0; i < kD; ++i) {
        float r;
        if (fused) {
            float sum = 0.f;
            for (int s = 0; s < kHc; ++s) sum = std::fma(xn[s * kD + i], m(Fn::Sigmoid, g[s * kD + i]), sum);
            r = 0.25f * sum;
        } else {
            float sum = m(Fn::Sigmoid, g[i]) * xn[i];
            for (int s = 1; s < kHc; ++s) sum = sum + m(Fn::Sigmoid, g[s * kD + i]) * xn[s * kD + i];
            r = 0.25f * sum;
        }
        cur[i] = r;
    }
}

void hc_post(float* R, const float* o, const float* inj, const Math& m) {
    for (int s = 0; s < kHc; ++s) {
        const float p = 2.0f * m(Fn::Sigmoid, inj[s]);
        for (int i = 0; i < kD; ++i) R[s * kD + i] = std::fma(o[i], p, R[s * kD + i]);
    }
}

void gdn_conv(const float* in, int in_stride, float* state, const float* w, float* out, int T, const Math& m) {
    for (int ch = 0; ch < kConvC; ++ch) {
        float s0 = state[ch], s1 = state[kConvC + ch], s2 = state[2 * kConvC + ch];
        const float* ww = w + 4 * ch;
        for (int c = 0; c < T; ++c) {
            const float xn = in[static_cast<size_t>(c) * in_stride + ch];
            float y = std::fma(s0, ww[0], 0.0f);
            y = std::fma(s1, ww[1], y);
            y = std::fma(s2, ww[2], y);
            y = std::fma(xn, ww[3], y);
            y = y + 0.0f;
            out[static_cast<size_t>(c) * kConvC + ch] = m(Fn::Silu, y);
            s0 = s1;
            s1 = s2;
            s2 = xn;
        }
        state[ch] = s0;
        state[kConvC + ch] = s1;
        state[2 * kConvC + ch] = s2;
    }
}

void gdn_rule(const float* conv, const float* ba, const float* dt_bias, const float* ssm_a, float* state, float* out,
              int T, float eps, const Math& m) {
    const float eps_n = eps / static_cast<float>(kDk);
    const float qk_scale = 1.0f / std::sqrt(static_cast<float>(kDk));
    for (int c = 0; c < T; ++c) {
        const float* col = conv + static_cast<size_t>(c) * kConvC;
        const float* bac = ba + static_cast<size_t>(c) * 2 * kHv;
        for (int h = 0; h < kHv; ++h) {
            const int kh = h % kHk;
            float q[kDk], k[kDk];
            const float iq = rms_inv(col + kh * kDk, kDk, eps_n);
            const float ik = rms_inv(col + kHk * kDk + kh * kDk, kDk, eps_n);
            for (int i = 0; i < kDk; ++i) {
                q[i] = (iq * col[kh * kDk + i]) * qk_scale;
                k[i] = (ik * col[kHk * kDk + kh * kDk + i]) * qk_scale;
            }
            const float* v = col + 2 * kHk * kDk + h * kDk;
            const float a = bac[kHv + h] + dt_bias[h];
            const float decay = m(Fn::Exp, m(Fn::Softplus, a) * ssm_a[h]);
            const float beta = m(Fn::Sigmoid, bac[h]);
            float* S = state + static_cast<size_t>(h) * kDk * kDk;
            for (int j = 0; j < kDk; ++j) {
                float* row = S + j * kDk;
                double sk = 0;
                for (int i = 0; i < kDk; ++i) {
                    row[i] *= decay;
                    sk += static_cast<double>(row[i]) * k[i];
                }
                const float delta = (v[j] - static_cast<float>(sk)) * beta;
                double o = 0;
                for (int i = 0; i < kDk; ++i) {
                    row[i] += k[i] * delta;
                    o += static_cast<double>(row[i]) * q[i];
                }
                out[static_cast<size_t>(c) * kDInner + h * kDk + j] = static_cast<float>(o) * qk_scale;
            }
        }
    }
}

void gdn_gated_norm(const float* o, const float* z, const float* w, float* y, float eps, const Math& m) {
    for (int h = 0; h < kHv; ++h) {
        const float inv = rms_inv(o + h * kDk, kDk, eps);
        for (int t = 0; t < kDk; ++t) {
            const int i = h * kDk + t;
            y[i] = m(Fn::Sigmoid, z[i]) * ((inv * o[i]) * w[t]);
        }
    }
}

void attn_prep(const float* qg, const float* k, const float* qw, const float* kw, int pos, float eps,
               float theta_scale, float* qout, float* kout, const Math& m) {
    const float lg = m(Fn::Log2, theta_scale);
    for (int head = 0; head < kHq + kHkv; ++head) {
        const bool isk = head >= kHq;
        const int hh = isk ? head - kHq : head;
        const float* src = isk ? k + hh * kHd : qg + hh * 2 * kHd;
        const float* w = isk ? kw : qw;
        float* dst = isk ? kout + hh * kHd : qout + hh * kHd;
        const float inv = rms_inv(src, kHd, eps);
        float v[kHd];
        for (int i = 0; i < kHd; ++i) v[i] = (inv * src[i]) * w[i];
        for (int i = 0; i < kNRot / 2; ++i) {
            const float th = static_cast<float>(pos) * m(Fn::Exp2, static_cast<float>(i) * lg);
            const float cs = m(Fn::Cos, th), sn = m(Fn::Sin, th);
            const float x0 = v[i], x1 = v[i + kNRot / 2];
            const float a = x0 * cs, b = x1 * sn;
            v[i] = a - b;
            v[i + kNRot / 2] = std::fma(x0, sn, cs * x1);
        }
        std::copy(v, v + kHd, dst);
    }
}

void attn(const float* q, const float* kc, const float* vc, const float* qg, int seq, float* y, const Math& m) {
    std::vector<double> sc(seq);
    for (int h = 0; h < kHq; ++h) {
        const int g = h / (kHq / kHkv);
        double mx = -1e300;
        for (int t = 0; t < seq; ++t) {
            double d = 0;
            for (int i = 0; i < kHd; ++i) d += static_cast<double>(q[h * kHd + i]) * kc[(t * kHkv + g) * kHd + i];
            sc[t] = d / 16.0;
            mx = std::max(mx, sc[t]);
        }
        double l = 0;
        for (int t = 0; t < seq; ++t) {
            sc[t] = std::exp(sc[t] - mx);
            l += sc[t];
        }
        for (int i = 0; i < kHd; ++i) {
            double o = 0;
            for (int t = 0; t < seq; ++t) o += sc[t] * vc[(t * kHkv + g) * kHd + i];
            y[h * kHd + i] = m(Fn::Sigmoid, qg[h * 2 * kHd + kHd + i]) * static_cast<float>(o / l);
        }
    }
}

void router(const float* logits, int* ids, float* w, const Math& m) {
    float wt[32][8];
    for (int l = 0; l < 32; ++l) {
        for (int i = 0; i < 8; ++i) wt[l][i] = logits[l + 32 * i];
    }
    // softmax_warp_inplace
    float mx[32], sum[32];
    for (int l = 0; l < 32; ++l) {
        mx[l] = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < 8; ++i) mx[l] = std::fmax(mx[l], wt[l][i]);
    }
    bfly_max(mx);
    for (int l = 0; l < 32; ++l) {
        sum[l] = 0.f;
        for (int i = 0; i < 8; ++i) {
            const float v = m(Fn::Exp, wt[l][i] - mx[l]);
            wt[l][i] = v;
            sum[l] += v;
        }
    }
    bfly_sum(sum);
    for (int l = 0; l < 32; ++l) {
        const float inv = m(Fn::Recip, sum[l]);
        for (int i = 0; i < 8; ++i) {
            wt[l][i] *= inv;
            if (std::isnan(wt[l][i])) wt[l][i] = -std::numeric_limits<float>::max();
        }
    }
    // Eight rounds of argmax; the expert's lane accumulates the selected weights.
    float wsum[32] = {};
    float outw[kNUsed];
    for (int k = 0; k < kNUsed; ++k) {
        float mv[32];
        int me[32];
        for (int l = 0; l < 32; ++l) {
            mv[l] = wt[l][0];
            me[l] = l;
            for (int i = 1; i < 8; ++i) {
                if (wt[l][i] > mv[l]) {
                    mv[l] = wt[l][i];
                    me[l] = l + 32 * i;
                }
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float nv[32];
            int ne[32];
            for (int l = 0; l < 32; ++l) {
                const float val = mv[l ^ o];
                const int ex = me[l ^ o];
                const bool take = val > mv[l] || (val == mv[l] && ex < me[l]);
                nv[l] = take ? val : mv[l];
                ne[l] = take ? ex : me[l];
            }
            std::copy(nv, nv + 32, mv);
            std::copy(ne, ne + 32, me);
        }
        const int e = me[0];
        wt[e & 31][e / 32] = -std::numeric_limits<float>::infinity();
        outw[k] = mv[0];
        ids[k] = e;
        wsum[e & 31] += mv[0];
    }
    bfly_sum(wsum);
    const float s = std::fmax(wsum[0], kMoeClamp) + 0.0f;
    const float inv = m(Fn::Recip, s);
    for (int k = 0; k < kNUsed; ++k) w[k] = (outw[k] * inv) * 1.0f;
}

void swiglu(const float* gate, const float* up, float* y, int n, const Math& m) {
    for (int i = 0; i < n; ++i) y[i] = up[i] * m(Fn::Silu, gate[i]);
}

void moe_reduce(const float* ybuf, const float* w, const float* sh, float sg, float* out, const Math& m) {
    const float sgs = m(Fn::Sigmoid, sg);
    for (int i = 0; i < kD; ++i) {
        float sum = ybuf[i] * w[0];
        for (int k = 1; k < kNUsed; ++k) sum = std::fma(ybuf[k * kD + i], w[k], sum);
        out[i] = sum + sh[i] * sgs;
    }
}

void ple_gate_norm(const float* key, const float* value, const float* R, const float* norm_key, const float* norm_query,
                   const float* norm_conv, float* gv, float* nv, float eps, const Math& m) {
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kD));
    for (int s = 0; s < kHc; ++s) {
        const float* ks = key + s * kD;
        const float* rs = R + s * kD;
        const float inv_k = rms_inv(ks, kD, eps);
        const float inv_r = rms_inv(rs, kD, eps);
        double dot = 0.0;
        for (int i = 0; i < kD; ++i) {
            const float kn = (inv_k * ks[i]) * norm_key[s * kD + i];
            const float qn = (inv_r * rs[i]) * norm_query[s * kD + i];
            dot += static_cast<double>(kn) * qn;
        }
        const float sc = static_cast<float>(dot) * inv_sqrt_d;
        const float mag = std::sqrt(std::fmax(std::fabs(sc), 1e-6f));
        const float sgn = sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f);
        const float gate = m(Fn::Sigmoid, sgn * mag);
        float* gvs = gv + s * kD;
        for (int i = 0; i < kD; ++i) gvs[i] = value[i] * gate;
        const float inv_g = rms_inv(gvs, kD, eps);
        float* nvs = nv + s * kD;
        for (int i = 0; i < kD; ++i) nvs[i] = (inv_g * gvs[i]) * norm_conv[s * kD + i];
    }
}

void ple_conv_add(const float* nv, const float* gv, float* state, const float* w, float* R, int T, const Math& m) {
    for (int ch = 0; ch < kDH; ++ch) {
        float h[kPleHist];
        for (int k = 0; k < kPleHist; ++k) h[k] = state[k * kDH + ch];
        const float* ww = w + 4 * ch;
        for (int c = 0; c < T; ++c) {
            const size_t idx = static_cast<size_t>(c) * kDH + ch;
            const float xn = nv[idx];
            float y = std::fma(h[0], ww[0], 0.0f);
            y = std::fma(h[3], ww[1], y);
            y = std::fma(h[6], ww[2], y);
            y = std::fma(xn, ww[3], y);
            const float co = m(Fn::Silu, y);
            R[idx] = R[idx] + (gv[idx] + co);
            for (int k = 0; k < kPleHist - 1; ++k) h[k] = h[k + 1];
            h[kPleHist - 1] = xn;
        }
        for (int k = 0; k < kPleHist; ++k) state[k * kDH + ch] = h[k];
    }
}

static void rope_head_128(float* x, int pos, float theta_scale, const Math& m) {
    const float lt = m(Fn::Log2, theta_scale);
    for (int i = 0; i < kNRot / 2; ++i) {
        const float theta = static_cast<float>(pos) * m(Fn::Exp2, static_cast<float>(i) * lt);
        const float cs = m(Fn::Cos, theta), sn = m(Fn::Sin, theta);
        const float x0 = x[i], x1 = x[i + kNRot / 2];
        x[i] = x0 * cs - x1 * sn;
        x[i + kNRot / 2] = std::fma(x0, sn, cs * x1);
    }
}

void idx_pool(const float* raw4, const float* k_norm, int block_b, float eps, float theta_scale, float* out,
              const Math& m) {
    float pk[kIdxHd];
    for (int d = 0; d < kIdxHd; ++d) {
        const float k0 = raw4[0 * kIdxHd + d];
        const float k1 = raw4[1 * kIdxHd + d];
        const float k2 = raw4[2 * kIdxHd + d];
        const float k3 = raw4[3 * kIdxHd + d];
        pk[d] = (((k0 + k1) + k2) + k3) * 0.25f;
    }
    const float inv = rms_inv(pk, kIdxHd, eps);
    for (int d = 0; d < kIdxHd; ++d) out[d] = (inv * pk[d]) * k_norm[d];
    rope_head_128(out, block_b * kIdxPool, theta_scale, m);
}

void idx_q_prep(const float* qin, const float* q_norm, int pos, float eps, float theta_scale, float* qout,
                const Math& m) {
    for (int h = 0; h < kIdxHq; ++h) {
        const float* s = qin + h * kIdxHd;
        float* o = qout + h * kIdxHd;
        const float inv = rms_inv(s, kIdxHd, eps);
        for (int d = 0; d < kIdxHd; ++d) o[d] = (inv * s[d]) * q_norm[d];
        rope_head_128(o, pos, theta_scale, m);
    }
}

void idx_score(const float* iq, const float* pk, int n_vis, float* scores) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kIdxHd));
    for (int b = 0; b < n_vis; ++b) {
        const float* kb = pk + static_cast<size_t>(b) * kIdxHd;
        float sc = 0.f;
        for (int h = 0; h < kIdxHq; ++h) {
            const float* qh = iq + h * kIdxHd;
            double dot = 0.0;
            for (int d = 0; d < kIdxHd; ++d) dot += static_cast<double>(qh[d]) * kb[d];
            sc += std::fmax(static_cast<float>(dot), 0.0f) * scale;
        }
        scores[b] = sc;
    }
}

void idx_topk(const float* scores, int n_vis, int* sel) {
    std::vector<int> ord(static_cast<size_t>(n_vis));
    for (int b = 0; b < n_vis; ++b) ord[b] = b;
    auto better = [&](int a, int b) {
        return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    };
    std::partial_sort(ord.begin(), ord.begin() + kIdxTopBlocks, ord.end(), better);
    ord.resize(kIdxTopBlocks);
    std::sort(ord.begin(), ord.end());
    for (int i = 0; i < kIdxTopBlocks; ++i) sel[i] = ord[i];
}

void attn_sparse(const float* q, const float* kc, const float* vc, const float* qg, const int* sel, int rank, float* y,
                 const Math& m) {
    const int tail = (rank + 1) % kIdxPool;
    const int tail_base = (rank + 1) - tail;
    const int n_cells = kIdxTopK + tail;
    std::vector<int> cells(static_cast<size_t>(n_cells));
    for (int i = 0; i < kIdxTopBlocks; ++i) {
        for (int j = 0; j < kIdxPool; ++j) cells[i * kIdxPool + j] = sel[i] * kIdxPool + j;
    }
    for (int j = 0; j < tail; ++j) cells[kIdxTopK + j] = tail_base + j;

    std::vector<float> scores(static_cast<size_t>(n_cells));
    for (int h = 0; h < kHq; ++h) {
        const int g = h / (kHq / kHkv);
        const float* qh = q + h * kHd;
        float mx = -std::numeric_limits<float>::infinity();
        for (int u = 0; u < n_cells; ++u) {
            const float* kt = kc + (static_cast<size_t>(cells[u]) * kHkv + g) * kHd;
            double dot = 0.0;
            for (int i = 0; i < kHd; ++i) dot += static_cast<double>(qh[i]) * kt[i];
            scores[u] = static_cast<float>(dot * 0.0625);
            if (scores[u] > mx) mx = scores[u];
        }
        double sum = 0.0;
        for (int u = 0; u < n_cells; ++u) {
            scores[u] = m(Fn::Exp, scores[u] - mx);
            sum += scores[u];
        }
        const float* gate = qg + h * 2 * kHd + kHd;
        for (int i = 0; i < kHd; ++i) {
            double o = 0.0;
            for (int u = 0; u < n_cells; ++u) {
                o += static_cast<double>(scores[u]) * vc[(static_cast<size_t>(cells[u]) * kHkv + g) * kHd + i];
            }
            y[h * kHd + i] = m(Fn::Sigmoid, gate[i]) * static_cast<float>(o / sum);
        }
    }
}

}  // namespace akd::ref::q4x
