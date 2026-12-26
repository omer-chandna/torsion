// The qwen4exp ops between the matrix products (native/engines/qwen4exp/qwen4exp_ops.cuh) against the scalar CPU
// reference (native/core/ref/qwen4exp_ref.cpp) on random data. Two kinds of check:
//   - bitwise, for every op without a reduction (the embedding rows, the hyper-connection lo / pre / post, the GDN
//     conv, SwiGLU, the router, the expert sum) and for the q8_1 activations every op writes: the reference runs
//     with the approximate functions (expf, sigmoid, SiLU, 1 / x, softplus) taken from the GPU for the same
//     arguments (an oracle: the reference records the arguments, a probe kernel evaluates them with the kernels'
//     own device functions), so everything around them must match bit for bit;
//     The routed experts' activation needs no oracle: native/cpu/expert_act.cpp computes the same bits on the CPU;
//   - within a tolerance against libm, for the approximate functions themselves and for the ops built on a
//     reduction (the grouped RMSNorm, the GDN delta rule and gated norm, attention prep and attention); each line
//     prints the largest error found.
// The kernels that do the work of others (the grouped experts, qwen4exp_fused.cuh, and k_router_post and k_hand_finish
// in qwen4exp_hybrid.cuh) are compared with those, bitwise.
// Exit code 1 on any failure. Build with --use_fast_math (the header refuses otherwise) and run from the repository
// root: see CONTRIBUTING.md ("Kernel bit-equality checks").
#include "qwen4exp_fused.cuh"
#include "qwen4exp_hybrid.cuh"
#include "qwen4exp_lookahead.cuh"
#include "qwen4exp_ops.cuh"
#include "qwen4exp_ref.h"
#include "quant_ref.h"

#include "cpu/expert_kernels.h"
#include "torsion/cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace R = akd::ref::q4x;
using R::Fn;

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

static long g_bad = 0;
static std::vector<float> g_rcp;  // rcp.approx of 1.m, for the reference q8_1 quantizer

template <typename T>
static T* to_dev(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
static T* dev_n(size_t n) {
    T* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(T) + 64));
    CK(cudaMemset(d, 0xff, n * sizeof(T) + 64));
    return d;
}

template <typename T>
static std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

template <typename T>
static void expect_bits(const std::string& what, const T* got, const T* want, size_t n) {
    long bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0) {
            if (bad < 4) {
                std::printf("  %s [%zu]: got %.9g, want %.9g\n", what.c_str(), i, static_cast<double>(got[i]),
                            static_cast<double>(want[i]));
            }
            ++bad;
        }
    }
    std::printf("%-52s %8zu values, bitwise: %ld mismatches\n", what.c_str(), n, bad);
    g_bad += bad;
}

// |got - want| <= rel * max(|want|, floor) for every value; prints the largest relative error (to the same scale).
static void expect_close(const std::string& what, const float* got, const float* want, size_t n, double rel,
                         double floor) {
    long bad = 0;
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        const double scale = std::fmax(std::fabs(static_cast<double>(want[i])), floor);
        const double err = std::fabs(static_cast<double>(got[i]) - want[i]) / scale;
        if (!(err <= rel)) {
            if (bad < 4) std::printf("  %s [%zu]: got %.9g, want %.9g\n", what.c_str(), i, got[i], want[i]);
            ++bad;
        }
        if (err > worst || std::isnan(err)) worst = err;
    }
    std::printf("%-52s %8zu values, max rel err %.3g (tol %.0e): %ld failures\n", what.c_str(), n, worst, rel, bad);
    g_bad += bad;
}

// The q8_1 the GPU wrote for its own f32 values must be what the reference quantizer makes of them.
static void expect_q8(const std::string& what, const std::vector<float>& x, const std::vector<int8_t>& q,
                      const std::vector<float>& d) {
    std::vector<int8_t> rq(x.size());
    std::vector<float> rd(x.size() / 32);
    akd::ref::quantize_q8_1_ll(x.data(), rq.data(), rd.data(), static_cast<int>(x.size()), g_rcp.data());
    expect_bits(what + " q8_1 values", q.data(), rq.data(), x.size());
    expect_bits(what + " q8_1 scales", d.data(), rd.data(), rd.size());
}

static std::vector<float> randn(size_t n, std::mt19937& rng, float sd = 1.f, float mean = 0.f) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

// ---- The oracle: the GPU's values of the approximate functions.

static __global__ void k_probe(int fn, const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    switch (static_cast<Fn>(fn)) {
        case Fn::Exp: y[i] = q4x::g_exp(x[i]); break;
        case Fn::Sigmoid: y[i] = q4x::g_sigmoid(x[i]); break;
        case Fn::Silu: y[i] = q4x::g_silu(x[i]); break;
        case Fn::Recip: y[i] = q4x::g_recip(x[i]); break;
        case Fn::Softplus: y[i] = q4x::g_softplus(x[i]); break;
        case Fn::Exp2: y[i] = exp2f(x[i]); break;
        case Fn::Log2: y[i] = log2f(x[i]); break;
        case Fn::Cos: y[i] = cosf(x[i]); break;
        case Fn::Sin: y[i] = sinf(x[i]); break;
    }
}

static std::vector<float> probe(Fn f, const std::vector<float>& x) {
    if (x.empty()) return {};
    float* dx = to_dev(x);
    float* dy = dev_n<float>(x.size());
    k_probe<<<static_cast<int>((x.size() + 255) / 256), 256>>>(static_cast<int>(f), dx, dy, static_cast<int>(x.size()));
    CK(cudaGetLastError());
    std::vector<float> y = to_host(dy, x.size());
    CK(cudaFree(dx));
    CK(cudaFree(dy));
    return y;
}

// Answers with the GPU's value for every argument it has seen; records the others (answering them with libm).
struct Oracle : R::Math {
    mutable std::map<std::pair<int, uint32_t>, float> vals;
    mutable std::vector<std::pair<int, uint32_t>> fresh;
    float operator()(Fn f, float x) const override {
        uint32_t b;
        std::memcpy(&b, &x, 4);
        const auto key = std::make_pair(static_cast<int>(f), b);
        auto it = vals.find(key);
        if (it != vals.end()) return it->second;
        fresh.push_back(key);
        return R::libm()(f, x);
    }
    // Evaluates the fresh arguments on the GPU.
    void fill() const {
        for (int f = 0; f <= static_cast<int>(Fn::Sin); ++f) {
            std::vector<float> xs;
            for (const auto& k : fresh) {
                if (k.first != f) continue;
                float x;
                std::memcpy(&x, &k.second, 4);
                xs.push_back(x);
            }
            const std::vector<float> ys = probe(static_cast<Fn>(f), xs);
            size_t i = 0;
            for (const auto& k : fresh) {
                if (k.first == f) vals[k] = ys[i++];
            }
        }
        fresh.clear();
    }
};

// Runs `ref(math)` until it asks for no argument the GPU has not answered (an argument can depend on earlier
// answers, as 1 / sum does on the exps), so the last run used the GPU's values throughout.
template <class F>
static void with_oracle(const std::string& what, F ref) {
    Oracle o;
    for (int round = 0; round < 8; ++round) {
        ref(static_cast<const R::Math&>(o));
        if (o.fresh.empty()) return;
        o.fill();
    }
    std::printf("  %s: the oracle did not settle\n", what.c_str());
    ++g_bad;
}

static __global__ void k_rcp_table(float* out) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= (1u << 23)) return;
    const float x = __uint_as_float(0x3f800000u | m);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    out[m] = r;
}

// ---- 1. The approximate functions against libm.

static void check_fns() {
    std::vector<float> x;
    for (int i = -3000; i <= 3000; ++i) x.push_back(i * 0.01f + 0.003f);
    const struct {
        Fn f;
        const char* name;
        double tol;
    } fns[] = {{Fn::Exp, "expf", 1e-5}, {Fn::Sigmoid, "sigmoid", 1e-5}, {Fn::Silu, "silu", 1e-5},
               {Fn::Recip, "1 / x", 1e-6}, {Fn::Softplus, "softplus", 1e-5}};
    for (const auto& f : fns) {
        std::vector<float> want(x.size());
        for (size_t i = 0; i < x.size(); ++i) want[i] = R::libm()(f.f, x[i]);
        const std::vector<float> got = probe(f.f, x);
        expect_close(std::string("fn ") + f.name + " on [-30, 30]", got.data(), want.data(), x.size(), f.tol, 1e-30);
    }
}

// rope.cu's powf(theta_scale, i) under fast-math is exp2f(i * log2f(theta_scale)); the reference relies on it.
static __global__ void k_pow_probe(float ts, float* a, float* b) {
    const int i = threadIdx.x;
    a[i] = powf(ts, static_cast<float>(i));
    b[i] = exp2f(static_cast<float>(i) * log2f(ts));
}

static void check_pow() {
    float *da = dev_n<float>(32), *db = dev_n<float>(32);
    k_pow_probe<<<1, 32>>>(std::pow(1e7f, -2.0f / 64.0f), da, db);
    CK(cudaGetLastError());
    const std::vector<float> a = to_host(da, 32), b = to_host(db, 32);
    expect_bits("powf(theta_scale, i) = exp2f(i log2f(theta_scale))", a.data(), b.data(), 32);
    CK(cudaFree(da));
    CK(cudaFree(db));
}

// ---- 2. Embedding rows (Q5_K, ggml's dequantize_row_q5_K) into the four streams.

static void check_embed(std::mt19937& rng) {
    const int T = 3;
    const size_t rb = akd::qt_bytes(akd::kQtQ5_K, R::kD);
    std::vector<uint8_t> rows(rb * T);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : rows) b = static_cast<uint8_t>(byte(rng));
    for (size_t blk = 0; blk < rows.size() / 176; ++blk) {  // finite fp16 d and dmin
        const __half d = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -10 - byte(rng) % 8));
        const __half dm = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -12 - byte(rng) % 8));
        std::memcpy(&rows[blk * 176], &d, 2);
        std::memcpy(&rows[blk * 176 + 2], &dm, 2);
    }
    uint8_t* dr = to_dev(rows);
    float* dR = dev_n<float>(static_cast<size_t>(T) * R::kDH);
    q4x::k_embed<akd::kQtQ5_K><<<T, 256>>>(dr, rb, dR);
    CK(cudaGetLastError());
    const std::vector<float> got = to_host(dR, static_cast<size_t>(T) * R::kDH);
    std::vector<float> want(static_cast<size_t>(T) * R::kDH);
    for (int c = 0; c < T; ++c) {
        std::vector<float> row(R::kD);
        akd::ref::dequant_row(akd::kQtQ5_K, rows.data() + c * rb, row.data(), R::kD);
        for (int s = 0; s < R::kHc; ++s) std::copy(row.begin(), row.end(), want.begin() + c * R::kDH + s * R::kD);
    }
    expect_bits("embed Q5_K rows x 4 streams", got.data(), want.data(), got.size());
    CK(cudaFree(dr));
    CK(cudaFree(dR));
}

// ---- 3. Hyper-connections (§3.2, §3.3).

static void check_hc(std::mt19937& rng) {
    const int T = 3;
    const float eps = 1e-6f;
    // Grouped RMSNorm: streams of different scales.
    std::vector<float> Rm = randn(static_cast<size_t>(T) * R::kDH, rng);
    for (int c = 0; c < T; ++c) {
        for (int s = 0; s < R::kHc; ++s) {
            for (int i = 0; i < R::kD; ++i) Rm[c * R::kDH + s * R::kD + i] *= std::ldexp(1.f, 3 * s - 4 + c);
        }
    }
    const std::vector<float> gamma = randn(R::kDH, rng, 0.2f, 1.f);
    {
        float *dR = to_dev(Rm), *dg = to_dev(gamma), *dxn = dev_n<float>(Rm.size()), *dxd = dev_n<float>(Rm.size() / 32);
        int8_t* dxq = dev_n<int8_t>(Rm.size());
        q4x::k_hc_norm<<<dim3(R::kHc, T), 256>>>(dR, dg, dxn, dxq, dxd, eps);
        CK(cudaGetLastError());
        const std::vector<float> xn = to_host(dxn, Rm.size());
        std::vector<float> want(Rm.size());
        for (int c = 0; c < T; ++c) R::hc_norm(Rm.data() + c * R::kDH, gamma.data(), want.data() + c * R::kDH, eps);
        expect_close("hc_norm (grouped RMSNorm x gamma)", xn.data(), want.data(), xn.size(), 1e-5, 0);
        expect_q8("hc_norm", xn, to_host(dxq, Rm.size()), to_host(dxd, Rm.size() / 32));
        for (void* p : {static_cast<void*>(dR), static_cast<void*>(dg), static_cast<void*>(dxn),
                        static_cast<void*>(dxd), static_cast<void*>(dxq)}) {
            CK(cudaFree(p));
        }
    }
    // lo / inject from a [D -> 260] product (column stride 260).
    {
        const std::vector<float> y = randn(static_cast<size_t>(T) * R::kLow + T * R::kHc + 0, rng, 6.f);
        float* dy = to_dev(y);
        int8_t* dq = dev_n<int8_t>(T * R::kLow);
        float *dd = dev_n<float>(T * R::kLow / 32), *dinj = dev_n<float>(T * R::kHc);
        q4x::k_hc_lo<<<T, 256>>>(dy, R::kLow + R::kHc, dq, dd, dinj);
        CK(cudaGetLastError());
        std::vector<float> lo(T * R::kLow), inj(T * R::kHc);
        with_oracle("hc_lo", [&](const R::Math& m) {
            for (int c = 0; c < T; ++c) {
                R::hc_lo(y.data() + c * (R::kLow + R::kHc), lo.data() + c * R::kLow, inj.data() + c * R::kHc, m);
            }
        });
        std::vector<int8_t> rq(lo.size());
        std::vector<float> rd(lo.size() / 32);
        akd::ref::quantize_q8_1_ll(lo.data(), rq.data(), rd.data(), static_cast<int>(lo.size()), g_rcp.data());
        const std::vector<int8_t> gq = to_host(dq, lo.size());
        const std::vector<float> gd = to_host(dd, rd.size());
        const std::vector<float> ginj = to_host(dinj, inj.size());
        expect_bits("hc_lo silu(y / 4) q8_1 values", gq.data(), rq.data(), rq.size());
        expect_bits("hc_lo silu(y / 4) q8_1 scales", gd.data(), rd.data(), rd.size());
        expect_bits("hc_lo inject y / 4", ginj.data(), inj.data(), inj.size());
        CK(cudaFree(dy));
        CK(cudaFree(dq));
        CK(cudaFree(dd));
        CK(cudaFree(dinj));
    }
    // Sigmoid-gated stream mean, fused (trunk) and unfused (output head).
    for (int fused = 1; fused >= 0; --fused) {
        const std::vector<float> xn = randn(static_cast<size_t>(T) * R::kDH, rng);
        const std::vector<float> g = randn(static_cast<size_t>(T) * R::kDH, rng, 4.f);
        float *dxn = to_dev(xn), *dg = to_dev(g), *dcur = dev_n<float>(T * R::kD), *dcd = dev_n<float>(T * R::kD / 32);
        int8_t* dcq = dev_n<int8_t>(T * R::kD);
        if (fused) {
            q4x::k_hc_pre<true><<<dim3(R::kD / 256, T), 256>>>(dxn, dg, dcur, dcq, dcd);
        } else {
            q4x::k_hc_pre<false><<<dim3(R::kD / 256, T), 256>>>(dxn, dg, dcur, dcq, dcd);
        }
        CK(cudaGetLastError());
        const std::vector<float> cur = to_host(dcur, T * R::kD);
        std::vector<float> want(T * R::kD);
        const std::string name = fused ? "hc_pre fused (trunk)" : "hc_pre unfused (output head)";
        with_oracle(name, [&](const R::Math& m) {
            for (int c = 0; c < T; ++c) {
                R::hc_pre(xn.data() + c * R::kDH, g.data() + c * R::kDH, want.data() + c * R::kD, fused != 0, m);
            }
        });
        expect_bits(name, cur.data(), want.data(), cur.size());
        expect_q8(name, cur, to_host(dcq, cur.size()), to_host(dcd, cur.size() / 32));
        std::vector<float> lm(T * R::kD);
        for (int c = 0; c < T; ++c) {
            R::hc_pre(xn.data() + c * R::kDH, g.data() + c * R::kDH, lm.data() + c * R::kD, fused != 0, R::libm());
        }
        expect_close(name + " vs libm", cur.data(), lm.data(), cur.size(), 1e-5, 1e-2);
        for (void* p : {static_cast<void*>(dxn), static_cast<void*>(dg), static_cast<void*>(dcur),
                        static_cast<void*>(dcd), static_cast<void*>(dcq)}) {
            CK(cudaFree(p));
        }
    }
    // Combine.
    {
        const std::vector<float> R0 = randn(static_cast<size_t>(T) * R::kDH, rng, 3.f);
        const std::vector<float> o = randn(static_cast<size_t>(T) * R::kD, rng);
        const std::vector<float> inj = randn(static_cast<size_t>(T) * R::kHc, rng, 2.f);
        float *dR = to_dev(R0), *dob = to_dev(o), *dinj = to_dev(inj);
        q4x::k_hc_post<<<dim3(R::kDH / 256, T), 256>>>(dR, dob, dinj);
        CK(cudaGetLastError());
        const std::vector<float> got = to_host(dR, R0.size());
        std::vector<float> want;
        with_oracle("hc_post", [&](const R::Math& m) {
            want = R0;
            for (int c = 0; c < T; ++c) R::hc_post(want.data() + c * R::kDH, o.data() + c * R::kD, inj.data() + c * R::kHc, m);
        });
        expect_bits("hc_post R += o * 2 sigmoid(inj)", got.data(), want.data(), got.size());
        CK(cudaFree(dR));
        CK(cudaFree(dob));
        CK(cudaFree(dinj));
    }
}

// ---- 4. Gated DeltaNet (§3.7).

static void check_gdn(std::mt19937& rng) {
    const int T = 11;  // a full 8-column staging group and a partial one
    const float eps = 1e-6f;
    const int ld = R::kConvC + R::kDInner;  // the qkvz product's column stride
    const std::vector<float> qkvz = randn(static_cast<size_t>(T) * ld, rng, 2.f);
    const std::vector<float> w = randn(static_cast<size_t>(R::kConvC) * 4, rng, 0.5f);
    std::vector<float> state0 = randn(3 * R::kConvC, rng, 2.f);
    // conv
    std::vector<float> conv_gpu;
    {
        float *din = to_dev(qkvz), *ds = to_dev(state0), *dw = to_dev(w), *dout = dev_n<float>(static_cast<size_t>(T) * R::kConvC);
        q4x::k_gdn_conv<<<R::kConvC / 128, 128>>>(din, ld, ds, dw, dout, T);
        CK(cudaGetLastError());
        conv_gpu = to_host(dout, static_cast<size_t>(T) * R::kConvC);
        const std::vector<float> st = to_host(ds, state0.size());
        std::vector<float> want(conv_gpu.size()), wst;
        with_oracle("gdn_conv", [&](const R::Math& m) {
            wst = state0;
            R::gdn_conv(qkvz.data(), ld, wst.data(), w.data(), want.data(), T, m);
        });
        expect_bits("gdn conv (FMA chain + silu), 11 columns", conv_gpu.data(), want.data(), want.size());
        expect_bits("gdn conv state", st.data(), wst.data(), wst.size());
        CK(cudaFree(din));
        CK(cudaFree(ds));
        CK(cudaFree(dw));
        CK(cudaFree(dout));
    }
    // delta rule, on the GPU's conv output
    {
        const std::vector<float> ba = randn(static_cast<size_t>(T) * 2 * R::kHv, rng, 2.f);
        const std::vector<float> dt = randn(R::kHv, rng, 1.f);
        std::vector<float> a(R::kHv);
        std::uniform_real_distribution<float> ua(0.5f, 8.f);
        for (float& x : a) x = -ua(rng);
        const std::vector<float> S0 = randn(static_cast<size_t>(R::kHv) * R::kDk * R::kDk, rng, 0.05f);
        float *dc = to_dev(conv_gpu), *dba = to_dev(ba), *ddt = to_dev(dt), *da = to_dev(a), *dS = to_dev(S0);
        float* dout = dev_n<float>(static_cast<size_t>(T) * R::kDInner);
        q4x::k_gdn<<<dim3(R::kHv, R::kDk / q4x::kGdnRows), 256>>>(dc, dba, ddt, da, dS, dout, T,
                                                                  eps / static_cast<float>(R::kDk),
                                                                  1.0f / std::sqrt(static_cast<float>(R::kDk)));
        CK(cudaGetLastError());
        const std::vector<float> out = to_host(dout, static_cast<size_t>(T) * R::kDInner);
        const std::vector<float> S = to_host(dS, S0.size());
        // With the GPU's expf / softplus / sigmoid (the oracle) the remaining difference is the dot products' order
        // and rsqrtf; with libm the decay's expf error compounds over the 11 columns.
        std::vector<float> wS, want(out.size());
        with_oracle("gdn_rule", [&](const R::Math& m) {
            wS = S0;
            R::gdn_rule(conv_gpu.data(), ba.data(), dt.data(), a.data(), wS.data(), want.data(), T, eps, m);
        });
        expect_close("gdn delta rule output, 11 columns", out.data(), want.data(), out.size(), 1e-5, 1e-3);
        // State entries have an RMS of ~0.05: errors are measured against max(|x|, 1e-2) (cancellation in the updates).
        expect_close("gdn delta rule state", S.data(), wS.data(), S.size(), 1e-5, 1e-2);
        wS = S0;
        R::gdn_rule(conv_gpu.data(), ba.data(), dt.data(), a.data(), wS.data(), want.data(), T, eps, R::libm());
        expect_close("gdn delta rule output vs libm", out.data(), want.data(), out.size(), 1e-4, 1e-3);
        // gated norm on the GPU's delta-rule output
        const std::vector<float> nw = randn(R::kDk, rng, 0.2f, 1.f);
        float *dnw = to_dev(nw), *dz = to_dev(qkvz), *dyd = dev_n<float>(out.size() / 32);
        int8_t* dyq = dev_n<int8_t>(out.size());
        float* dyf = dev_n<float>(out.size());
        q4x::k_gdn_gated_norm<<<dim3(R::kHv, T), 128>>>(dout, dz, dnw, dyq, dyd, eps, dyf);
        CK(cudaGetLastError());
        const std::vector<float> y = to_host(dyf, out.size());
        std::vector<float> wy(out.size());
        for (int c = 0; c < T; ++c) {
            R::gdn_gated_norm(out.data() + c * R::kDInner, qkvz.data() + static_cast<size_t>(c) * ld + R::kConvC,
                              nw.data(), wy.data() + c * R::kDInner, eps, R::libm());
        }
        expect_close("gdn gated norm (RMSNorm x w x sigmoid(z))", y.data(), wy.data(), y.size(), 1e-5, 1e-3);
        expect_q8("gdn gated norm", y, to_host(dyq, y.size()), to_host(dyd, y.size() / 32));
        for (void* p : {static_cast<void*>(dc), static_cast<void*>(dba), static_cast<void*>(ddt),
                        static_cast<void*>(da), static_cast<void*>(dS), static_cast<void*>(dout),
                        static_cast<void*>(dnw), static_cast<void*>(dz), static_cast<void*>(dyd),
                        static_cast<void*>(dyq), static_cast<void*>(dyf)}) {
            CK(cudaFree(p));
        }
    }
}

// ---- 5. Attention (§3.8): q/k norm + RoPE + fp16 cache, then dense GQA-8 attention with the sigmoid gate.

static void check_attn(std::mt19937& rng) {
    const float eps = 1e-6f;
    const float theta_scale = std::pow(1e7f, -2.0f / 64.0f);
    const int max_seq = 640;
    const std::vector<float> qw = randn(R::kHd, rng, 0.2f, 1.f), kw = randn(R::kHd, rng, 0.2f, 1.f);
    float *dqw = to_dev(qw), *dkw = to_dev(kw);
    __half *dkc = dev_n<__half>(static_cast<size_t>(max_seq) * R::kHkv * R::kHd),
           *dvc = dev_n<__half>(static_cast<size_t>(max_seq) * R::kHkv * R::kHd);
    // Fill the cache [0, 600) through the prep kernel in chunks, then run attention for the last chunk.
    const int pos_last = 597, T_last = 3;
    std::vector<float> qg_last, q_last;
    double worst_q = 0, worst_k = 0;
    for (int pos = 0; pos < pos_last + T_last;) {
        const int T = pos >= pos_last ? T_last : std::min(64, pos_last - pos);
        const std::vector<float> qg = randn(static_cast<size_t>(T) * R::kHq * 2 * R::kHd, rng, 2.f);
        const std::vector<float> k = randn(static_cast<size_t>(T) * R::kHkv * R::kHd, rng, 2.f);
        const std::vector<float> v = randn(static_cast<size_t>(T) * R::kHkv * R::kHd, rng, 1.f);
        float *dqg = to_dev(qg), *dk = to_dev(k), *dv = to_dev(v), *dq = dev_n<float>(static_cast<size_t>(T) * R::kHq * R::kHd);
        q4x::k_attn_prep<<<dim3((R::kHq + R::kHkv + 7) / 8, T), 256>>>(dqg, dk, dv, dqw, dkw, dq, dkc, dvc, pos, eps,
                                                                        theta_scale);
        CK(cudaGetLastError());
        const std::vector<float> q = to_host(dq, static_cast<size_t>(T) * R::kHq * R::kHd);
        const std::vector<__half> kh = to_host(dkc + static_cast<size_t>(pos) * R::kHkv * R::kHd,
                                               static_cast<size_t>(T) * R::kHkv * R::kHd);
        for (int c = 0; c < T; ++c) {
            std::vector<float> wq(R::kHq * R::kHd), wk(R::kHkv * R::kHd);
            with_oracle("attn_prep", [&](const R::Math& m) {
                R::attn_prep(qg.data() + c * R::kHq * 2 * R::kHd, k.data() + c * R::kHkv * R::kHd, qw.data(),
                             kw.data(), pos + c, eps, theta_scale, wq.data(), wk.data(), m);
            });
            for (size_t i = 0; i < wq.size(); ++i) {
                const double e = std::fabs(q[c * wq.size() + i] - wq[i]) / std::fmax(std::fabs(wq[i]), 1.0);
                if (!(e <= worst_q)) worst_q = e;  // NaN sticks
            }
            for (size_t i = 0; i < wk.size(); ++i) {
                const float g = __half2float(kh[c * wk.size() + i]);
                const double e = std::fabs(g - wk[i]) / std::fmax(std::fabs(wk[i]), 1.0);
                if (!(e <= worst_k)) worst_k = e;
            }
        }
        if (pos >= pos_last) {
            qg_last = qg;
            q_last = q;
        }
        CK(cudaFree(dqg));
        CK(cudaFree(dk));
        CK(cudaFree(dv));
        CK(cudaFree(dq));
        pos += T;
    }
    // The reference takes the GPU's exp2 / log2 / cos / sin (the oracle: rope.cu's fast-math sin.approx and
    // cos.approx, whose absolute error grows with the angle, ~2e-4 at 600 rad); what remains is the RMSNorm sum's
    // order and rsqrtf, measured against max(|x|, 1) (the heads are RMS-normalized: the rotation's cancellation makes
    // small entries' relative error meaningless). k is stored in fp16: half an fp16 ulp, 4.9e-4, plus that.
    const bool ok_q = worst_q <= 1e-5, ok_k = worst_k <= 1e-3;
    std::printf("%-52s max rel err %.3g (tol 1e-5): %s\n", "attn prep q (RMSNorm x w, RoPE), pos 0..599", worst_q,
                ok_q ? "ok" : "FAIL");
    std::printf("%-52s max rel err %.3g (tol 1e-3, fp16): %s\n", "attn prep k into the fp16 cache", worst_k,
                ok_k ? "ok" : "FAIL");
    g_bad += !ok_q + !ok_k;
    // Attention for the last 3 columns (keys [0, 598..600)).
    {
        const int T = T_last;
        float *dq = to_dev(q_last), *dqg = to_dev(qg_last), *dy = dev_n<float>(static_cast<size_t>(T) * R::kHq * R::kHd);
        q4x::k_attn<<<dim3(R::kHq / q4x::kAttnNr, T), 256>>>(dq, dkc, dvc, dqg, dy, pos_last);
        CK(cudaGetLastError());
        const std::vector<float> y = to_host(dy, static_cast<size_t>(T) * R::kHq * R::kHd);
        const size_t nkv = static_cast<size_t>(pos_last + T) * R::kHkv * R::kHd;
        const std::vector<__half> kh = to_host(dkc, nkv), vh = to_host(dvc, nkv);
        std::vector<float> kf(nkv), vf(nkv);
        for (size_t i = 0; i < nkv; ++i) {
            kf[i] = __half2float(kh[i]);
            vf[i] = __half2float(vh[i]);
        }
        std::vector<float> want(y.size());
        for (int c = 0; c < T; ++c) {
            R::attn(q_last.data() + c * R::kHq * R::kHd, kf.data(), vf.data(), qg_last.data() + c * R::kHq * 2 * R::kHd,
                    pos_last + c + 1, want.data() + c * R::kHq * R::kHd, R::libm());
        }
        expect_close("attention GQA 8 x sigmoid(gate), 598..600 keys", y.data(), want.data(), y.size(), 1e-5, 1e-2);
        CK(cudaFree(dq));
        CK(cudaFree(dqg));
        CK(cudaFree(dy));
    }
    CK(cudaFree(dqw));
    CK(cudaFree(dkw));
    CK(cudaFree(dkc));
    CK(cudaFree(dvc));
}

// ---- 6. MoE (§3.9): router, SwiGLU, expert sum.

// The routed experts' activation (core/expert_act.h): GPU = CPU bitwise.

static __global__ void k_expert_silu_probe(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = torsion::expert::expert_silu(x[i]);
}

static void check_expert_silu() {
    // Every 257th float, infinities and NaN left out.
    std::vector<float> x;
    for (uint32_t b = 0; b < 0x7f800000u; b += 257) {
        for (const uint32_t u : {b, b | 0x80000000u}) {
            float v;
            std::memcpy(&v, &u, 4);
            x.push_back(v);
        }
    }
    float *dx = to_dev(x), *dy = dev_n<float>(x.size());
    k_expert_silu_probe<<<static_cast<int>((x.size() + 255) / 256), 256>>>(dx, dy, static_cast<int>(x.size()));
    CK(cudaGetLastError());
    const std::vector<float> got = to_host(dy, x.size());
    std::vector<float> want(x.size());
    for (size_t i = 0; i < x.size(); ++i) want[i] = torsion_cpu_expert_silu(x[i]);
    expect_bits("expert_silu, every 257th float", got.data(), want.data(), x.size());
    CK(cudaFree(dx));
    CK(cudaFree(dy));
}

// gate, up: whole columns of kFf values.
static void check_expert_swiglu(const std::string& what, const std::vector<float>& gate, const std::vector<float>& up) {
    const int n = q4x::kFf, N = static_cast<int>(gate.size()), cols = N / n;
    float *dg = to_dev(gate), *du = to_dev(up), *dd = dev_n<float>(N / 32);
    int8_t* dq = dev_n<int8_t>(N);
    q4x::k_swiglu_expert<<<dim3(n / 256, cols), 256>>>(dg, du, dq, dd, n);
    CK(cudaGetLastError());
    std::vector<int8_t> q(N);
    std::vector<float> d(N / 32);
    torsion::cpu::expert_swiglu_quant(torsion::cpu::Isa::Scalar, gate.data(), up.data(), q.data(), d.data(), N);
    expect_bits("expert swiglu q8_1 values, " + what, to_host(dq, N).data(), q.data(), q.size());
    expect_bits("expert swiglu q8_1 scales, " + what, to_host(dd, N / 32).data(), d.data(), d.size());
    CK(cudaFree(dg));
    CK(cudaFree(du));
    CK(cudaFree(dd));
    CK(cudaFree(dq));
}

static void check_expert_act(std::mt19937& rng) {
    check_expert_silu();
    const size_t N = static_cast<size_t>(2048) * q4x::kFf;
    const std::vector<float> gate = randn(N, rng, 3.f), up = randn(N, rng);
    check_expert_swiglu("model-like", gate, up);
    // Blocks of every magnitude: the scales leave the fp16 range below, the products and quotients the normal floats.
    std::vector<float> small = randn(N, rng);
    for (size_t i = 0; i < N; ++i) small[i] = std::ldexp(small[i], -static_cast<int>(i / 32 % 150));
    check_expert_swiglu("small up", gate, small);
    check_expert_swiglu("small gate", small, up);
    // Any magnitude below 2; then all finite numbers with an even exponent, where many scales are beyond fp16 and many
    // products overflow.
    for (const uint32_t mask : {0xbfffffffu, 0xff7fffffu}) {
        std::vector<float> a(N), b(N);
        for (std::vector<float>* v : {&a, &b}) {
            for (float& x : *v) {
                const uint32_t u = static_cast<uint32_t>(rng()) & mask;
                std::memcpy(&x, &u, 4);
            }
        }
        check_expert_swiglu(mask == 0xbfffffffu ? "any bits below 2" : "any finite bits", a, b);
    }
    std::vector<float> large = randn(N, rng);
    for (size_t i = 0; i < N; ++i) large[i] = std::ldexp(large[i], static_cast<int>(i / 32 % 125));
    check_expert_swiglu("large up", gate, large);
    // Pairs of special values, each in a block whose other values are zero, small or ordinary.
    const float special[] = {0.f,    87.f,   88.5f,  1e30f,  0x1p-126f, 0x1.fffffcp-127f, 0x1.fffffep-126f, 0x1p-125f,
                             1e-45f, 1e-40f, 1.f,    0.3465736f, 1e-20f, 0x1p-24f, 0x1p-25f, 0x1p-14f, 127.f, 30.f,
                             // d reaches 65,520, the first scale beyond fp16, at 128 * 65008.125.
                             128.f,  65008.125f, 0x1.fbe03ep+15f, 200.f, 3e38f, 0x1.fffffep+127f};
    std::vector<float> sg, su;
    for (const float g : special) {
        for (const float u : special) {
            for (int signs = 0; signs < 4; ++signs) {
                const float gs = signs & 1 ? -g : g, us = signs & 2 ? -u : u;
                for (const float filler : {0.f, 1e-37f, 1e-5f, 1.f}) {
                    const size_t at = sg.size() + rng() % 32;
                    for (const float x : randn(32, rng, 4.f)) sg.push_back(x);
                    for (const float x : randn(32, rng)) su.push_back(x * filler);
                    sg[at] = gs;
                    su[at] = us;
                }
            }
        }
    }
    // Quotients of k + 1/2 and their neighbours: silu(128) = 128, and d = 128.
    for (int k = 0; k < 127; ++k) {
        for (int i = 0; i < 32; ++i) sg.push_back(128.f);
        const float half = k + 0.5f, below = std::nextafter(half, 0.f), above = std::nextafter(half, 128.f);
        for (const float x : {127.f, half, -half, below, -below, above, -above, 0.f}) su.push_back(x);
        su.resize(sg.size(), 0.f);
    }
    while (sg.size() % q4x::kFf != 0) {
        sg.push_back(0.f);
        su.push_back(0.f);
    }
    check_expert_swiglu("special values", sg, su);
}

// rows x K random weights: random bytes with finite scales of a model's size.
static std::vector<uint8_t> random_quant(int code, int rows, int K, std::mt19937& rng) {
    const size_t bb = akd::qt_block_bytes(code);
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * akd::qt_bytes(code, static_cast<size_t>(K)));
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : buf) b = static_cast<uint8_t>(byte(rng));
    for (size_t blk = 0; blk < buf.size() / bb; ++blk) {
        const __half d = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -9 - byte(rng) % 5));
        std::memcpy(&buf[blk * bb + (code == akd::kQtQ6_K ? 208 : 0)], &d, 2);
        if (code == akd::kQtQ5_K || code == akd::kQtQ4_K) {
            const __half dm = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -11 - byte(rng) % 5));
            std::memcpy(&buf[blk * bb + 2], &dm, 2);
        }
    }
    return buf;
}

// The grouped expert kernels against the per-expert ones, bitwise: T columns of 8 random experts out of 16 (columns
// share experts), all of format `code`, a third of the pairs null. A null pair's outputs must keep what they held.
template <int code>
static void check_expert_group(const char* name, std::mt19937& rng) {
    const int n_pool = 16;
    const size_t g_sz = akd::qt_bytes(code, R::kD) * q4x::kFf, d_sz = akd::qt_bytes(code, q4x::kFf) * R::kD;
    const size_t ou = (g_sz + 255) / 256 * 256, od = 2 * ou, stride = od + (d_sz + 255) / 256 * 256;
    std::vector<uint8_t> pool(n_pool * stride);
    for (int x = 0; x < n_pool; ++x) {
        const std::vector<uint8_t> g = random_quant(code, q4x::kFf, R::kD, rng);
        const std::vector<uint8_t> u = random_quant(code, q4x::kFf, R::kD, rng);
        const std::vector<uint8_t> d = random_quant(code, R::kD, q4x::kFf, rng);
        std::memcpy(&pool[x * stride], g.data(), g_sz);
        std::memcpy(&pool[x * stride + ou], u.data(), g_sz);
        std::memcpy(&pool[x * stride + od], d.data(), d_sz);
    }
    uint8_t* dpool = to_dev(pool);
    std::vector<const uint8_t*> bases;
    for (int x = 0; x < n_pool; ++x) bases.push_back(dpool + x * stride);
    const uint8_t** dbases = to_dev(bases);
    for (const int T : {1, 2, 7, 16}) {
        const int P = T * R::kNUsed;
        const std::vector<float> cur = randn(static_cast<size_t>(T) * R::kD, rng);
        float *dcur = to_dev(cur), *dcd = dev_n<float>(cur.size() / 32);
        int8_t* dcq = dev_n<int8_t>(cur.size());
        q4x::k_quant<<<static_cast<unsigned>((cur.size() + 255) / 256), 256>>>(dcur, dcq, dcd, cur.size());

        // Every column's 8 experts are distinct, as the router's are. Pair 0 is null and pair 1 is not.
        std::vector<int> expert(P);
        std::vector<const uint8_t*> ptrs(P);
        for (int c = 0; c < T; ++c) {
            std::vector<int> ids(n_pool);
            for (int x = 0; x < n_pool; ++x) ids[x] = x;
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int k = 0; k < R::kNUsed; ++k) {
                const int p = c * R::kNUsed + k;
                const bool null = p == 0 || (p != 1 && rng() % 3 == 0);
                expert[p] = null ? -1 : ids[k];
                ptrs[p] = null ? nullptr : bases[ids[k]];
            }
        }

        // Per expert, as moe_block runs a prompt chunk. The intermediate columns are kept per pair as well.
        const size_t nf = static_cast<size_t>(P) * q4x::kFf, ny = static_cast<size_t>(P) * R::kD;
        std::vector<uint32_t> want_g(nf, 0xffffffffu), want_u(nf, 0xffffffffu), want_sd(nf / 32, 0xffffffffu);
        std::vector<int8_t> want_sq(nf, -1);
        float *dxgd = dev_n<float>(T * R::kD / 32), *deg = dev_n<float>(T * q4x::kFf),
              *deu = dev_n<float>(T * q4x::kFf), *desd = dev_n<float>(T * q4x::kFf / 32),
              *dedn = dev_n<float>(T * R::kD), *dwant = dev_n<float>(ny);
        int8_t *dxgq = dev_n<int8_t>(T * R::kD), *desq = dev_n<int8_t>(T * q4x::kFf);
        const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
        for (int x = 0; x < n_pool; ++x) {
            std::vector<int> cols, slots;
            for (int p = 0; p < P; ++p) {
                if (expert[p] != x) continue;
                cols.push_back(p / R::kNUsed);
                slots.push_back(p);
            }
            const int n = static_cast<int>(cols.size());
            if (n == 0) continue;
            int *dcols = to_dev(cols), *dslots = to_dev(slots);
            const dim3 ff_grid(q4x::kFf / per_block, (n + 3) / 4), d_grid(R::kD / per_block, (n + 3) / 4);
            q4x::k_gather_q8<<<n, 256>>>(dcq, dcd, dcols, dxgq, dxgd, R::kD);
            q4x::k_gemv_ll_ind<code, 4><<<ff_grid, 128>>>(dbases, x, 0, dxgq, dxgd, deg, q4x::kFf, q4x::kFf, R::kD, n);
            q4x::k_gemv_ll_ind<code, 4><<<ff_grid, 128>>>(dbases, x, ou, dxgq, dxgd, deu, q4x::kFf, q4x::kFf, R::kD, n);
            q4x::k_swiglu_expert<<<dim3(q4x::kFf / 256, n), 256>>>(deg, deu, desq, desd, q4x::kFf);
            q4x::k_gemv_ll_ind<code, 4><<<d_grid, 128>>>(dbases, x, od, desq, desd, dedn, R::kD, R::kD, q4x::kFf, n);
            q4x::k_scatter<<<n, 256>>>(dedn, dslots, dwant);
            CK(cudaGetLastError());
            const std::vector<float> g = to_host(deg, n * q4x::kFf), u = to_host(deu, n * q4x::kFf);
            const std::vector<int8_t> sq = to_host(desq, n * q4x::kFf);
            const std::vector<float> sd = to_host(desd, n * q4x::kFf / 32);
            for (int i = 0; i < n; ++i) {
                const size_t from = static_cast<size_t>(i) * q4x::kFf, to = static_cast<size_t>(slots[i]) * q4x::kFf;
                std::memcpy(&want_g[to], &g[from], q4x::kFf * sizeof(float));
                std::memcpy(&want_u[to], &u[from], q4x::kFf * sizeof(float));
                std::memcpy(&want_sq[to], &sq[from], q4x::kFf);
                std::memcpy(&want_sd[to / 32], &sd[from / 32], q4x::kFf / 32 * sizeof(float));
            }
            CK(cudaFree(dcols));
            CK(cudaFree(dslots));
        }

        // Grouped.
        const uint8_t** dptrs = to_dev(ptrs);
        float *dgg = dev_n<float>(nf), *dgu = dev_n<float>(nf), *dg1 = dev_n<float>(nf), *dgsd = dev_n<float>(nf / 32),
              *dgot = dev_n<float>(ny);
        int8_t* dgsq = dev_n<int8_t>(nf);
        q4x::k_expert_gemv_group<code, 2><<<q4x::expert_group_grid(code, 2, q4x::kFf, P), q4x::kExpertGroupThreads>>>(
            dptrs, 0, ou, R::kNUsed, dcq, dcd, dgg, dgu, q4x::kFf, R::kD);
        q4x::k_expert_gemv_group<code, 1><<<q4x::expert_group_grid(code, 1, q4x::kFf, P), q4x::kExpertGroupThreads>>>(
            dptrs, 0, 0, R::kNUsed, dcq, dcd, dg1, nullptr, q4x::kFf, R::kD);
        q4x::k_swiglu_expert_group<<<dim3(q4x::kFf / 256, P), 256>>>(dptrs, dgg, dgu, dgsq, dgsd);
        q4x::k_expert_gemv_group<code, 1><<<q4x::expert_group_grid(code, 1, R::kD, P), q4x::kExpertGroupThreads>>>(
            dptrs, od, 0, 1, dgsq, dgsd, dgot, nullptr, R::kD, q4x::kFf);
        CK(cudaGetLastError());
        const std::string what = std::string("expert group ") + name + " T " + std::to_string(T);
        const auto bits = [](const float* d) { return reinterpret_cast<const uint32_t*>(d); };
        expect_bits(what + " gate", to_host(bits(dgg), nf).data(), want_g.data(), nf);
        expect_bits(what + " up", to_host(bits(dgu), nf).data(), want_u.data(), nf);
        expect_bits(what + " gate alone", to_host(bits(dg1), nf).data(), want_g.data(), nf);
        expect_bits(what + " activation values", to_host(dgsq, nf).data(), want_sq.data(), nf);
        expect_bits(what + " activation scales", to_host(bits(dgsd), nf / 32).data(), want_sd.data(), nf / 32);
        expect_bits(what + " ybuf", to_host(bits(dgot), ny).data(), to_host(bits(dwant), ny).data(), ny);
        for (void* p : {static_cast<void*>(dcur), static_cast<void*>(dcd), static_cast<void*>(dcq),
                        static_cast<void*>(dxgd), static_cast<void*>(deg), static_cast<void*>(deu),
                        static_cast<void*>(desd), static_cast<void*>(dedn), static_cast<void*>(dwant),
                        static_cast<void*>(dxgq), static_cast<void*>(desq), static_cast<void*>(dptrs),
                        static_cast<void*>(dgg), static_cast<void*>(dgu), static_cast<void*>(dg1),
                        static_cast<void*>(dgsd), static_cast<void*>(dgot), static_cast<void*>(dgsq)}) {
            CK(cudaFree(p));
        }
    }
    CK(cudaFree(dbases));
    CK(cudaFree(dpool));
}

// ---- The fused kernels (qwen4exp_fused.cuh, qwen4exp_hybrid.cuh) against the kernels they replace, bitwise.

// Device buffers of one check, freed together.
struct Pool {
    std::vector<void*> all;
    ~Pool() {
        for (void* p : all) CK(cudaFree(p));
    }
    template <typename T>
    T* to(const std::vector<T>& h) {
        T* p = to_dev(h);
        all.push_back(p);
        return p;
    }
    template <typename T>
    T* n(size_t n) {
        T* p = dev_n<T>(n);
        all.push_back(p);
        return p;
    }
};

// Bit patterns, so that the filling of untouched values (a NaN) compares equal to itself.
static void expect_same(const std::string& what, const float* got, const float* want, size_t n) {
    expect_bits(what, to_host(reinterpret_cast<const uint32_t*>(got), n).data(),
                to_host(reinterpret_cast<const uint32_t*>(want), n).data(), n);
}

static void expect_same(const std::string& what, const int8_t* got, const int8_t* want, size_t n) {
    expect_bits(what, to_host(got, n).data(), to_host(want, n).data(), n);
}

// k_gemv_ll of a trunk matrix on one column.
static void trunk_gemv(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int rows, int K) {
    q4x::k_gemv_ll<q4x::kTrunkCode, 1><<<(rows + q4x::kTrunkRows - 1) / q4x::kTrunkRows, 128>>>(W, xq, xd, y, rows,
                                                                                               rows, K, 1);
}

static void check_fused_hc(std::mt19937& rng) {
    using namespace q4x;
    Pool m;
    const float* y = m.to(randn(kInjRows, rng, 6.f));
    const float* xn = m.to(randn(kDH, rng));
    const uint8_t* up = m.to(random_quant(kTrunkCode, kDH, kLow, rng));
    struct Out {
        float *cur, *cd, *inj;
        int8_t* cq;
    };
    auto out = [&] { return Out{m.n<float>(kD), m.n<float>(kD / 32), m.n<float>(kHc), m.n<int8_t>(kD)}; };
    for (const bool head : {false, true}) {
        const Out a = out(), b = out();
        int8_t* loq = m.n<int8_t>(kLow);
        float *lod = m.n<float>(kLow / 32), *g = m.n<float>(kDH);
        k_hc_lo<<<1, 256>>>(y, kInjRows, loq, lod, head ? nullptr : a.inj);
        trunk_gemv(up, loq, lod, g, kDH, kLow);
        if (head) {
            k_hc_pre<false><<<kD / 256, 256>>>(xn, g, a.cur, a.cq, a.cd);
            k_hc_up_pre<false><<<kD / 32, kHcUpThreads>>>(y, up, xn, b.cur, b.cq, b.cd, nullptr);
        } else {
            k_hc_pre<true><<<kD / 256, 256>>>(xn, g, a.cur, a.cq, a.cd);
            k_hc_up_pre<true><<<kD / 32, kHcUpThreads>>>(y, up, xn, b.cur, b.cq, b.cd, b.inj);
        }
        CK(cudaGetLastError());
        const std::string what = head ? "fused hc_up_pre (output head)" : "fused hc_up_pre (trunk)";
        expect_same(what, b.cur, a.cur, kD);
        expect_same(what + " q8_1 values", b.cq, a.cq, kD);
        expect_same(what + " q8_1 scales", b.cd, a.cd, kD / 32);
        expect_same(what + " inject", b.inj, a.inj, kHc);
    }
}

// k_router_post and k_hand_finish: the kernels at both ends of a layer's handoff, here with a host that has already
// answered (or, given_up, with a pass that was given up).
static void check_fused_handoff(std::mt19937& rng) {
    using namespace q4x;
    Pool m;
    Handoff* h[2];
    for (Handoff*& x : h) {
        CK(cudaHostAlloc(reinterpret_cast<void**>(&x), sizeof(Handoff), cudaHostAllocDefault));
        std::memset(static_cast<void*>(x), 0, sizeof(Handoff));
    }
    const float* logits = m.to(randn(kNExp, rng, 3.f));
    const float* cur = m.to(randn(kD, rng));
    int8_t* cq = m.n<int8_t>(kD);
    float* cd = m.n<float>(kD / 32);
    k_quant<<<kD / 256, 256>>>(cur, cq, cd, kD);
    int* ids[2] = {m.n<int>(kNUsed), m.n<int>(kNUsed)};
    float* w[2] = {m.n<float>(kNUsed), m.n<float>(kNUsed)};
    k_router<<<1, 32>>>(logits, ids[0], w[0]);
    k_hand_post<<<1, 256>>>(ids[0], cq, cd, h[0], 1, 7);
    k_router_post<<<1, 256>>>(logits, ids[1], w[1], cq, cd, h[1], 7);
    CK(cudaDeviceSynchronize());
    expect_bits("fused router_post: ids", to_host(ids[1], kNUsed).data(), to_host(ids[0], kNUsed).data(), kNUsed);
    expect_same("fused router_post: weights", w[1], w[0], kNUsed);
    expect_bits("fused router_post: posted ids", h[1]->ids, h[0]->ids, kMaxPairs);
    expect_bits("fused router_post: posted q8_1 values", h[1]->xq, h[0]->xq, kMaxCols * kD);
    expect_bits("fused router_post: posted q8_1 scales", h[1]->xd, h[0]->xd, kMaxCols * kD / 32);
    expect_bits("fused router_post: posted", &h[1]->posted.value, &h[0]->posted.value, 1);

    const float *y0 = m.to(randn(kNUsed * kD, rng)), *sh = m.to(randn(kD, rng)), *sg = m.to(randn(1, rng)),
                *inj = m.to(randn(kHc, rng, 2.f));
    const std::vector<float> out = randn(kNUsed * kD, rng), R0 = randn(kDH, rng, 3.f);
    std::vector<const uint8_t*> ptrs(kNUsed);  // only null or not matters here
    for (int k = 0; k < kNUsed; ++k) ptrs[k] = k % 3 != 1 ? reinterpret_cast<const uint8_t*>(y0) : nullptr;
    const uint8_t** dptrs = m.to(ptrs);
    for (const bool given_up : {false, true}) {
        const unsigned long long layer = given_up ? 9 : 8, pass = given_up ? 9 : 8;
        float *R[2], *ybuf = m.to(to_host(y0, kNUsed * kD)), *blk = m.n<float>(kD);
        unsigned long long* idle = m.to(std::vector<unsigned long long>(2, 0));
        for (int i = 0; i < 2; ++i) {
            R[i] = m.to(R0);
            std::copy(out.begin(), out.end(), h[i]->out);
            (given_up ? h[i]->aborted : h[i]->outputs).value = given_up ? pass : layer;
        }
        k_hand_wait<<<1, 1>>>(h[0], layer, pass, idle);
        k_hand_fetch<<<dim3(kD / 256, kNUsed), 256>>>(h[0], dptrs, ybuf);
        k_moe_reduce<<<kD / 256, 256>>>(ybuf, w[0], sh, sg, blk);
        k_hc_post<<<kDH / 256, 256>>>(R[0], blk, inj);
        k_hand_finish<<<kD / 256, 256>>>(h[1], dptrs, y0, w[0], sh, sg, inj, R[1], layer, pass, idle);
        CK(cudaDeviceSynchronize());
        expect_same(given_up ? "fused hand_finish: R, pass given up" : "fused hand_finish: R", R[1], R[0], kDH);
    }
    for (Handoff* x : h) CK(cudaFreeHost(x));
}

// k_predict: the experts with the highest logits, likeliest first, for every target layer and however many are asked
// for. Nothing depends on its last bits, so the reference is computed in double.
static void check_prediction(std::mt19937& rng) {
    using namespace q4x;
    Pool m;
    Prediction* p = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&p), sizeof(Prediction) * kMaxLookahead, cudaHostAllocDefault));
    const std::vector<float> R0 = randn(kDH, rng, 3.f);
    PredictionTargets targets{};
    std::vector<int> want[kMaxLookahead];
    for (int d = 0; d < kMaxLookahead; ++d) {
        const std::vector<float> norm = randn(kDH, rng), router = randn(static_cast<size_t>(kNExp) * kD, rng);
        targets.at[d] = {m.to(norm), m.to(router), p + d};
        std::vector<double> x(kD), logits(kNExp);
        for (int s = 0; s < kHc; ++s) {
            double ss = 0;
            for (int i = 0; i < kD; ++i) ss += static_cast<double>(R0[s * kD + i]) * R0[s * kD + i];
            const double inv = 1 / std::sqrt(ss / kD + 1e-6);
            for (int i = 0; i < kD; ++i) x[i] += inv * R0[s * kD + i] * norm[s * kD + i] / kHc;
        }
        for (int e = 0; e < kNExp; ++e) {
            for (int i = 0; i < kD; ++i) logits[e] += x[i] * router[static_cast<size_t>(e) * kD + i];
            want[d].push_back(e);
        }
        std::sort(want[d].begin(), want[d].end(), [&](int a, int b) { return logits[a] > logits[b]; });
    }
    float *R = m.to(R0), *logits = m.n<float>(kMaxLookahead * kNExp);
    int* finished = m.to(std::vector<int>(kMaxLookahead, 0));
    unsigned long long number = 6;
    for (const int n : {kNUsed, kNUsed + kMaxLookaheadExtra}) {
        std::memset(static_cast<void*>(p), 0xff, sizeof(Prediction) * kMaxLookahead);
        ++number;
        k_predict<<<dim3(kPredictBlocks, kMaxLookahead), 256>>>(R, targets, n, logits, finished, number);
        CK(cudaDeviceSynchronize());
        for (int d = 0; d < kMaxLookahead; ++d) {
            expect_bits("prediction: ids", p[d].ids, want[d].data(), n);
            const unsigned long long posted = p[d].posted.value;
            expect_bits("prediction: posted", &posted, &number, 1);
        }
    }
    CK(cudaFreeHost(p));
}

// The shared expert with 8 routed ones of format `code`, some of them null.
template <int code>
static void check_fused_experts(const char* name, std::mt19937& rng) {
    using namespace q4x;
    Pool m;
    const float* cur = m.to(randn(kD, rng));
    int8_t* cq = m.n<int8_t>(kD);
    float* cd = m.n<float>(kD / 32);
    k_quant<<<kD / 256, 256>>>(cur, cq, cd, kD);
    const std::vector<float> inp = randn(kD, rng, 0.05f);
    std::vector<uint8_t> inp_bytes(inp.size() * sizeof(float));
    std::memcpy(inp_bytes.data(), inp.data(), inp_bytes.size());
    const uint8_t* W_inp = m.to(inp_bytes);
    const uint8_t* W_gate = m.to(random_quant(kTrunkCode, kFf, kD, rng));
    const uint8_t* W_up = m.to(random_quant(kTrunkCode, kFf, kD, rng));
    const uint8_t* W_down = m.to(random_quant(kTrunkCode, kD, kFf, rng));
    const size_t up_at = (akd::qt_bytes(code, kD) * kFf + 255) / 256 * 256, down_at = 2 * up_at;
    std::vector<const uint8_t*> ptrs(kNUsed);
    for (int k = 0; k < kNUsed; ++k) {
        std::vector<uint8_t> w(down_at + akd::qt_bytes(code, kFf) * kD);
        const std::vector<uint8_t> g = random_quant(code, kFf, kD, rng), u = random_quant(code, kFf, kD, rng);
        const std::vector<uint8_t> d = random_quant(code, kD, kFf, rng);
        std::copy(g.begin(), g.end(), w.begin());
        std::copy(u.begin(), u.end(), w.begin() + up_at);
        std::copy(d.begin(), d.end(), w.begin() + down_at);
        if (k % 3 != 1) ptrs[k] = m.to(w);
    }
    const uint8_t** dptrs = m.to(ptrs);
    struct Out {
        float *sg, *gs, *us, *swd, *sh, *eg, *eu, *esd, *y;
        int8_t *swq, *esq;
    } o[2];
    for (Out& x : o) {
        x = {m.n<float>(1),            m.n<float>(kFf),          m.n<float>(kFf),
             m.n<float>(kFf / 32),     m.n<float>(kD),           m.n<float>(kNUsed * kFf),
             m.n<float>(kNUsed * kFf), m.n<float>(kNUsed * kFf / 32), m.n<float>(kNUsed * kD),
             m.n<int8_t>(kFf),         m.n<int8_t>(kNUsed * kFf)};
    }
    const Out &a = o[0], &b = o[1];
    k_fgemv<akd::kQtF32, 1><<<1, 128>>>(W_inp, cur, a.sg, 1, 1, kD, 1);
    trunk_gemv(W_gate, cq, cd, a.gs, kFf, kD);
    trunk_gemv(W_up, cq, cd, a.us, kFf, kD);
    k_swiglu<<<kFf / 256, 256>>>(a.gs, a.us, a.swq, a.swd, kFf);
    trunk_gemv(W_down, a.swq, a.swd, a.sh, kD, kFf);
    k_expert_gemv_group<code, 2><<<expert_group_grid(code, 2, kFf, kNUsed), kExpertGroupThreads>>>(
        dptrs, 0, up_at, kNUsed, cq, cd, a.eg, a.eu, kFf, kD);
    k_swiglu_expert_group<<<dim3(kFf / 256, kNUsed), 256>>>(dptrs, a.eg, a.eu, a.esq, a.esd);
    k_expert_gemv_group<code, 1><<<expert_group_grid(code, 1, kD, kNUsed), kExpertGroupThreads>>>(
        dptrs, down_at, 0, 1, a.esq, a.esd, a.y, nullptr, kD, kFf);

    k_experts_in<code><<<kSharedInBlocks + routed_blocks(code, 2, kFf), kFusedThreads>>>(
        cur, cq, cd, W_inp, W_gate, W_up, b.sg, b.gs, b.us, dptrs, up_at, b.eg, b.eu);
    k_experts_act<<<dim3(kFf / 256, kNUsed + 1), 256>>>(b.gs, b.us, b.swq, b.swd, dptrs, b.eg, b.eu, b.esq, b.esd);
    k_experts_down<code><<<kSharedDownBlocks + routed_blocks(code, 1, kD), kFusedThreads>>>(
        W_down, b.swq, b.swd, b.sh, dptrs, down_at, b.esq, b.esd, b.y);
    CK(cudaGetLastError());
    const std::string what = std::string("fused experts ") + name;
    expect_same(what + " shared gate logit", b.sg, a.sg, 1);
    expect_same(what + " shared gate", b.gs, a.gs, kFf);
    expect_same(what + " shared up", b.us, a.us, kFf);
    expect_same(what + " shared activation values", b.swq, a.swq, kFf);
    expect_same(what + " shared activation scales", b.swd, a.swd, kFf / 32);
    expect_same(what + " shared output", b.sh, a.sh, kD);
    expect_same(what + " gate", b.eg, a.eg, kNUsed * kFf);
    expect_same(what + " up", b.eu, a.eu, kNUsed * kFf);
    expect_same(what + " activation values", b.esq, a.esq, kNUsed * kFf);
    expect_same(what + " activation scales", b.esd, a.esd, kNUsed * kFf / 32);
    expect_same(what + " outputs", b.y, a.y, kNUsed * kD);
}

static void check_moe(std::mt19937& rng) {
    const int T = 5;
    // Router: random logits, plus a column with exact ties (lower expert wins) and one with a NaN.
    std::vector<float> logits = randn(static_cast<size_t>(T) * R::kNExp, rng, 2.f);
    for (int e = 0; e < R::kNExp; ++e) logits[3 * R::kNExp + e] = static_cast<float>(e % 7);
    logits[4 * R::kNExp + 17] = NAN;
    {
        float *dl = to_dev(logits), *dw = dev_n<float>(T * R::kNUsed);
        int* di = dev_n<int>(T * R::kNUsed);
        q4x::k_router<<<T, 32>>>(dl, di, dw);
        CK(cudaGetLastError());
        const std::vector<int> ids = to_host(di, T * R::kNUsed);
        const std::vector<float> w = to_host(dw, T * R::kNUsed);
        std::vector<int> wid(ids.size());
        std::vector<float> ww(w.size());
        with_oracle("router", [&](const R::Math& m) {
            for (int c = 0; c < T; ++c) {
                R::router(logits.data() + c * R::kNExp, wid.data() + c * R::kNUsed, ww.data() + c * R::kNUsed, m);
            }
        });
        expect_bits("router ids (top-8, ties to the lower expert)", ids.data(), wid.data(), ids.size());
        expect_bits("router weights", w.data(), ww.data(), w.size());
        std::vector<int> lid(ids.size());
        std::vector<float> lw(w.size());
        for (int c = 0; c < T; ++c) {
            R::router(logits.data() + c * R::kNExp, lid.data() + c * R::kNUsed, lw.data() + c * R::kNUsed, R::libm());
        }
        expect_bits("router ids vs libm", ids.data(), lid.data(), ids.size());
        // Column 4 (a NaN logit) has no meaningful weights; it is checked bitwise above.
        expect_close("router weights vs libm", w.data(), lw.data(), 4 * R::kNUsed, 1e-5, 0);
        CK(cudaFree(dl));
        CK(cudaFree(dw));
        CK(cudaFree(di));
    }
    // SwiGLU.
    {
        const int n = q4x::kFf;
        const std::vector<float> g = randn(static_cast<size_t>(T) * n, rng, 3.f), u = randn(static_cast<size_t>(T) * n, rng);
        float *dg = to_dev(g), *du = to_dev(u), *dd = dev_n<float>(T * n / 32);
        int8_t* dq = dev_n<int8_t>(T * n);
        q4x::k_swiglu<<<dim3(n / 256, T), 256>>>(dg, du, dq, dd, n);
        CK(cudaGetLastError());
        std::vector<float> y(static_cast<size_t>(T) * n);
        with_oracle("swiglu", [&](const R::Math& m) { R::swiglu(g.data(), u.data(), y.data(), T * n, m); });
        std::vector<int8_t> rq(y.size());
        std::vector<float> rd(y.size() / 32);
        akd::ref::quantize_q8_1_ll(y.data(), rq.data(), rd.data(), static_cast<int>(y.size()), g_rcp.data());
        const std::vector<int8_t> gq = to_host(dq, y.size());
        const std::vector<float> gd = to_host(dd, rd.size());
        expect_bits("swiglu up * silu(gate) q8_1 values", gq.data(), rq.data(), rq.size());
        expect_bits("swiglu up * silu(gate) q8_1 scales", gd.data(), rd.data(), rd.size());
        CK(cudaFree(dg));
        CK(cudaFree(du));
        CK(cudaFree(dd));
        CK(cudaFree(dq));
    }
    // Expert sum + gated shared expert.
    {
        const std::vector<float> ybuf = randn(static_cast<size_t>(T) * R::kNUsed * R::kD, rng);
        std::vector<float> w = randn(static_cast<size_t>(T) * R::kNUsed, rng, 0.1f, 0.125f);
        const std::vector<float> sh = randn(static_cast<size_t>(T) * R::kD, rng), sg = randn(T, rng, 2.f);
        float *dy = to_dev(ybuf), *dw = to_dev(w), *dsh = to_dev(sh), *dsg = to_dev(sg), *dout = dev_n<float>(T * R::kD);
        q4x::k_moe_reduce<<<dim3(R::kD / 256, T), 256>>>(dy, dw, dsh, dsg, dout);
        CK(cudaGetLastError());
        const std::vector<float> out = to_host(dout, T * R::kD);
        std::vector<float> want(out.size());
        with_oracle("moe_reduce", [&](const R::Math& m) {
            for (int c = 0; c < T; ++c) {
                R::moe_reduce(ybuf.data() + c * R::kNUsed * R::kD, w.data() + c * R::kNUsed, sh.data() + c * R::kD,
                              sg[c], want.data() + c * R::kD, m);
            }
        });
        expect_bits("moe sum (selection order) + sh * sigmoid(sg)", out.data(), want.data(), out.size());
        for (void* p : {static_cast<void*>(dy), static_cast<void*>(dw), static_cast<void*>(dsh),
                        static_cast<void*>(dsg), static_cast<void*>(dout)}) {
            CK(cudaFree(p));
        }
    }
    // End-to-end MoE layer (router F32 GEMV + k_router + grouped k_gather_q8 + k_gemv_ll_ind through GPU
    // indirection table + k_swiglu_expert + k_scatter + shared expert + k_moe_reduce) vs scalar CPU reference, bitwise.
    {
        const int M = 3;
        const std::vector<float> cur = randn(static_cast<size_t>(M) * R::kD, rng, 1.f);
        const std::vector<float> router_w = randn(static_cast<size_t>(R::kNExp) * R::kD, rng, 0.05f);
        const std::vector<float> sh_gate_w = randn(R::kD, rng, 0.05f);
        const auto make_quant = [&](int code, int rows, int K) { return random_quant(code, rows, K, rng); };
        // Shared expert (Q8_0) + 16 distinct experts (IQ4_XS gate/up, Q5_K down) backing all 256 ids mod 16.
        const std::vector<uint8_t> sh_g = make_quant(akd::kQtQ8_0, q4x::kFf, R::kD);
        const std::vector<uint8_t> sh_u = make_quant(akd::kQtQ8_0, q4x::kFf, R::kD);
        const std::vector<uint8_t> sh_d = make_quant(akd::kQtQ8_0, R::kD, q4x::kFf);
        const size_t sg_sz = akd::qt_bytes(akd::kQtIQ4_XS, R::kD) * q4x::kFf;
        const size_t sd_sz = akd::qt_bytes(akd::kQtQ5_K, q4x::kFf) * R::kD;
        const size_t slot_sz = sg_sz + sg_sz + sd_sz;
        const int n_pool = 16;
        std::vector<uint8_t> pool(static_cast<size_t>(n_pool) * slot_sz);
        for (int s = 0; s < n_pool; ++s) {
            auto eg = make_quant(akd::kQtIQ4_XS, q4x::kFf, R::kD);
            auto eu = make_quant(akd::kQtIQ4_XS, q4x::kFf, R::kD);
            auto ed = make_quant(akd::kQtQ5_K, R::kD, q4x::kFf);
            std::memcpy(pool.data() + s * slot_sz, eg.data(), sg_sz);
            std::memcpy(pool.data() + s * slot_sz + sg_sz, eu.data(), sg_sz);
            std::memcpy(pool.data() + s * slot_sz + 2 * sg_sz, ed.data(), sd_sz);
        }
        // Quantize cur to q8_1 on GPU.
        float *dcur = to_dev(cur), *dcd = dev_n<float>(cur.size() / 32);
        int8_t* dcq = dev_n<int8_t>(cur.size());
        q4x::k_quant<<<static_cast<unsigned>((cur.size() + 255) / 256), 256>>>(dcur, dcq, dcd, cur.size());
        float *drw = to_dev(router_w), *drlog = dev_n<float>(M * R::kNExp), *dwts = dev_n<float>(M * R::kNUsed);
        int* dids = dev_n<int>(M * R::kNUsed);
        q4x::k_fgemv<akd::kQtF32, 4><<<dim3((R::kNExp + 3) / 4, 1), 128>>>(
            reinterpret_cast<const uint8_t*>(drw), dcur, drlog, R::kNExp, R::kNExp, R::kD, M);
        q4x::k_router<<<M, 32>>>(drlog, dids, dwts);
        const std::vector<int> ids = to_host(dids, M * R::kNUsed);
        // Shared expert on GPU.
        float *dsgw = to_dev(sh_gate_w), *dsg = dev_n<float>(M), *dgs = dev_n<float>(M * q4x::kFf),
              *dus = dev_n<float>(M * q4x::kFf), *dswd = dev_n<float>(M * q4x::kFf / 32), *dsh = dev_n<float>(M * R::kD);
        int8_t* dswq = dev_n<int8_t>(M * q4x::kFf);
        uint8_t *dshg = to_dev(sh_g), *dshu = to_dev(sh_u), *dshd = to_dev(sh_d), *dpool = to_dev(pool);
        q4x::k_fgemv<akd::kQtF32, 4><<<dim3(1, 1), 128>>>(reinterpret_cast<const uint8_t*>(dsgw), dcur, dsg, 1, 1, R::kD,
                                                          M);
        q4x::k_gemv_ll<akd::kQtQ8_0, 4><<<dim3(q4x::kFf / 4, 1), 128>>>(dshg, dcq, dcd, dgs, q4x::kFf, q4x::kFf, R::kD,
                                                                        M);
        q4x::k_gemv_ll<akd::kQtQ8_0, 4><<<dim3(q4x::kFf / 4, 1), 128>>>(dshu, dcq, dcd, dus, q4x::kFf, q4x::kFf, R::kD,
                                                                        M);
        q4x::k_swiglu<<<dim3(q4x::kFf / 256, M), 256>>>(dgs, dus, dswq, dswd, q4x::kFf);
        q4x::k_gemv_ll<akd::kQtQ8_0, 4><<<dim3(R::kD / 4, 1), 128>>>(dshd, dswq, dswd, dsh, R::kD, R::kD, q4x::kFf, M);
        // Routed experts via GPU indirection table.
        std::vector<int> used;
        std::vector<int> h_idx(2 * M * R::kNUsed);
        std::vector<int> count(R::kNExp, 0), start(R::kNExp + 1, 0), fill(R::kNExp, 0);
        for (int ex : ids) ++count[ex];
        for (int x = 0; x < R::kNExp; ++x) start[x + 1] = start[x] + count[x];
        for (int i = 0; i < M * R::kNUsed; ++i) {
            const int ex = ids[i];
            const int at = start[ex] + fill[ex]++;
            h_idx[at] = i / R::kNUsed;
            h_idx[M * R::kNUsed + at] = i;
        }
        std::vector<const uint8_t*> h_ptrs;
        for (int x = 0; x < R::kNExp; ++x) {
            if (count[x]) {
                used.push_back(x);
                h_ptrs.push_back(dpool + (x % n_pool) * slot_sz);
            }
        }
        int* didx = to_dev(h_idx);
        const uint8_t** dptrs = to_dev(h_ptrs);
        float *dybuf = dev_n<float>(M * R::kNUsed * R::kD), *dxgd = dev_n<float>(M * R::kD / 32),
              *deg = dev_n<float>(M * q4x::kFf), *deu = dev_n<float>(M * q4x::kFf),
              *desd = dev_n<float>(M * q4x::kFf / 32), *dedn = dev_n<float>(M * R::kD), *dout = dev_n<float>(M * R::kD);
        int8_t *dxgq = dev_n<int8_t>(M * R::kD), *desq = dev_n<int8_t>(M * q4x::kFf);
        for (size_t j = 0; j < used.size(); ++j) {
            const int x = used[j];
            const int n = count[x];
            q4x::k_gather_q8<<<n, 256>>>(dcq, dcd, didx + start[x], dxgq, dxgd, R::kD);
            q4x::k_gemv_ll_ind<akd::kQtIQ4_XS, 4><<<dim3(q4x::kFf / 8, 1), 128>>>(
                dptrs, static_cast<int>(j), 0, dxgq, dxgd, deg, q4x::kFf, q4x::kFf, R::kD, n);
            q4x::k_gemv_ll_ind<akd::kQtIQ4_XS, 4><<<dim3(q4x::kFf / 8, 1), 128>>>(
                dptrs, static_cast<int>(j), sg_sz, dxgq, dxgd, deu, q4x::kFf, q4x::kFf, R::kD, n);
            q4x::k_swiglu_expert<<<dim3(q4x::kFf / 256, n), 256>>>(deg, deu, desq, desd, q4x::kFf);
            q4x::k_gemv_ll_ind<akd::kQtQ5_K, 4><<<dim3(R::kD / 8, 1), 128>>>(
                dptrs, static_cast<int>(j), 2 * sg_sz, desq, desd, dedn, R::kD, R::kD, q4x::kFf, n);
            q4x::k_scatter<<<n, 256>>>(dedn, didx + M * R::kNUsed + start[x], dybuf);
        }
        q4x::k_moe_reduce<<<dim3(R::kD / 256, M), 256>>>(dybuf, dwts, dsh, dsg, dout);
        CK(cudaGetLastError());
        const std::vector<float> got = to_host(dout, M * R::kD);

        // CPU reference of the whole MoE layer.
        std::vector<float> want(M * R::kD);
        with_oracle("moe_layer", [&](const R::Math& m) {
            for (int c = 0; c < M; ++c) {
                const float* xc = cur.data() + c * R::kD;
                std::vector<int8_t> cq(R::kD);
                std::vector<float> cd(R::kD / 32);
                akd::ref::quantize_q8_1_ll(xc, cq.data(), cd.data(), R::kD, g_rcp.data());
                std::vector<float> rlog(R::kNExp);
                for (int r = 0; r < R::kNExp; ++r) {
                    rlog[r] = akd::ref::fgemv_dot(akd::kQtF32, reinterpret_cast<const uint8_t*>(router_w.data() + r * R::kD),
                                                  xc, R::kD);
                }
                int rids[R::kNUsed];
                float rw[R::kNUsed];
                R::router(rlog.data(), rids, rw, m);
                // Shared expert
                const float sg = akd::ref::fgemv_dot(akd::kQtF32, reinterpret_cast<const uint8_t*>(sh_gate_w.data()), xc, R::kD);
                std::vector<float> gs(q4x::kFf), us(q4x::kFf), sw(q4x::kFf), sh(R::kD);
                const size_t q8_rb = akd::qt_bytes(akd::kQtQ8_0, R::kD);
                const size_t q8_ff = akd::qt_bytes(akd::kQtQ8_0, q4x::kFf);
                for (int r = 0; r < q4x::kFf; ++r) {
                    gs[r] = akd::ref::qgemv_ll_dot(akd::kQtQ8_0, sh_g.data() + r * q8_rb, cq.data(), cd.data(), R::kD);
                    us[r] = akd::ref::qgemv_ll_dot(akd::kQtQ8_0, sh_u.data() + r * q8_rb, cq.data(), cd.data(), R::kD);
                }
                R::swiglu(gs.data(), us.data(), sw.data(), q4x::kFf, m);
                std::vector<int8_t> swq(q4x::kFf);
                std::vector<float> swd(q4x::kFf / 32);
                akd::ref::quantize_q8_1_ll(sw.data(), swq.data(), swd.data(), q4x::kFf, g_rcp.data());
                for (int r = 0; r < R::kD; ++r) {
                    sh[r] = akd::ref::qgemv_ll_dot(akd::kQtQ8_0, sh_d.data() + r * q8_ff, swq.data(), swd.data(), q4x::kFf);
                }
                // 8 routed experts
                std::vector<float> ybuf(R::kNUsed * R::kD);
                const size_t iq4_rb = akd::qt_bytes(akd::kQtIQ4_XS, R::kD);
                const size_t q5_rb = akd::qt_bytes(akd::kQtQ5_K, q4x::kFf);
                for (int k = 0; k < R::kNUsed; ++k) {
                    const uint8_t* ep = pool.data() + (rids[k] % n_pool) * slot_sz;
                    for (int r = 0; r < q4x::kFf; ++r) {
                        gs[r] = akd::ref::qgemv_ll_dot(akd::kQtIQ4_XS, ep + r * iq4_rb, cq.data(), cd.data(), R::kD);
                        us[r] = akd::ref::qgemv_ll_dot(akd::kQtIQ4_XS, ep + sg_sz + r * iq4_rb, cq.data(), cd.data(), R::kD);
                    }
                    torsion::cpu::expert_swiglu_quant(torsion::cpu::Isa::Scalar, gs.data(), us.data(), swq.data(),
                                                      swd.data(), q4x::kFf);
                    for (int r = 0; r < R::kD; ++r) {
                        ybuf[k * R::kD + r] = akd::ref::qgemv_ll_dot(akd::kQtQ5_K, ep + 2 * sg_sz + r * q5_rb, swq.data(),
                                                                    swd.data(), q4x::kFf);
                    }
                }
                R::moe_reduce(ybuf.data(), rw, sh.data(), sg, want.data() + c * R::kD, m);
            }
        });
        expect_bits("moe layer end-to-end (indirection table)", got.data(), want.data(), got.size());
        for (void* p : {static_cast<void*>(dcur), static_cast<void*>(dcd), static_cast<void*>(dcq),
                        static_cast<void*>(drw), static_cast<void*>(drlog), static_cast<void*>(dwts),
                        static_cast<void*>(dids), static_cast<void*>(dsgw), static_cast<void*>(dsg),
                        static_cast<void*>(dgs), static_cast<void*>(dus), static_cast<void*>(dswd),
                        static_cast<void*>(dsh), static_cast<void*>(dswq), static_cast<void*>(dshg),
                        static_cast<void*>(dshu), static_cast<void*>(dshd), static_cast<void*>(dpool),
                        static_cast<void*>(didx), static_cast<void*>(dptrs), static_cast<void*>(dybuf),
                        static_cast<void*>(dxgd), static_cast<void*>(deg), static_cast<void*>(deu),
                        static_cast<void*>(desd), static_cast<void*>(dedn), static_cast<void*>(dout),
                        static_cast<void*>(dxgq), static_cast<void*>(desq)}) {
            CK(cudaFree(p));
        }
    }
}

// ---- 7. PLE (§3.6): IQ4_NL & Q8_0 row dequant, gate + grouped norms, dilated conv + residual add.

static void check_ple(std::mt19937& rng) {
    const int T = 11;  // exercises full 9-token dilated history + chunk split
    const float eps = 1e-6f;
    // Row dequant: IQ4_NL (Q4_K_M) and Q8_0 (Q6_K).
    for (int code : {akd::kQtIQ4_NL, akd::kQtQ8_0}) {
        const size_t rb = akd::qt_bytes(code, R::kPleHeadDim);
        const size_t n_rows = static_cast<size_t>(T) * R::kPleHeads;
        std::vector<uint8_t> raw(n_rows * rb);
        std::uniform_int_distribution<int> byte(0, 255);
        for (auto& b : raw) b = static_cast<uint8_t>(byte(rng));
        const size_t bb = akd::qt_block_bytes(code);
        for (size_t blk = 0; blk < raw.size() / bb; ++blk) {
            const __half d = __float2half(std::ldexp(1.f + byte(rng) / 256.f, -8 - byte(rng) % 6));
            std::memcpy(&raw[blk * bb], &d, 2);
        }
        uint8_t* draw = to_dev(raw);
        float* de = dev_n<float>(static_cast<size_t>(T) * R::kPleDim);
        if (code == akd::kQtIQ4_NL) {
            q4x::k_ple_dequant<akd::kQtIQ4_NL><<<dim3(R::kPleHeads, T), R::kPleHeadDim>>>(draw, rb, de);
        } else {
            q4x::k_ple_dequant<akd::kQtQ8_0><<<dim3(R::kPleHeads, T), R::kPleHeadDim>>>(draw, rb, de);
        }
        CK(cudaGetLastError());
        const std::vector<float> got = to_host(de, static_cast<size_t>(T) * R::kPleDim);
        std::vector<float> want(got.size());
        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* row = raw.data() + r * rb;
            if (code == akd::kQtIQ4_NL) {
                akd::ref::dequant_row(akd::kQtIQ4_NL, row, want.data() + r * R::kPleHeadDim, R::kPleHeadDim);
            } else {
                for (int i = 0; i < R::kPleHeadDim; ++i) {
                    const uint8_t* blk = row + (i >> 5) * 34;
                    __half dh;
                    std::memcpy(&dh, blk, 2);
                    want[r * R::kPleHeadDim + i] =
                        __half2float(dh) * static_cast<float>(static_cast<int8_t>(blk[2 + (i & 31)]));
                }
            }
        }
        expect_bits(code == akd::kQtIQ4_NL ? "ple dequant IQ4_NL (16 heads)" : "ple dequant Q8_0 (16 heads)",
                    got.data(), want.data(), got.size());
        CK(cudaFree(draw));
        CK(cudaFree(de));
    }
    // Gate + grouped norms.
    const std::vector<float> key = randn(static_cast<size_t>(T) * R::kDH, rng, 2.f);
    const std::vector<float> val = randn(static_cast<size_t>(T) * R::kD, rng, 1.5f);
    const std::vector<float> R0 = randn(static_cast<size_t>(T) * R::kDH, rng, 2.f);
    const std::vector<float> nk = randn(R::kDH, rng, 0.2f, 1.f);
    const std::vector<float> nq = randn(R::kDH, rng, 0.2f, 1.f);
    const std::vector<float> nc = randn(R::kDH, rng, 0.2f, 1.f);
    std::vector<float> gv_gpu, nv_gpu;
    {
        float *dk = to_dev(key), *dv = to_dev(val), *dR = to_dev(R0);
        float *dnk = to_dev(nk), *dnq = to_dev(nq), *dnc = to_dev(nc);
        float *dgv = dev_n<float>(R0.size()), *dnv = dev_n<float>(R0.size());
        q4x::k_ple_gate_norm<<<dim3(R::kHc, T), 256>>>(dk, dv, dR, dnk, dnq, dnc, dgv, dnv, eps,
                                                       1.0f / std::sqrt(static_cast<float>(R::kD)));
        CK(cudaGetLastError());
        gv_gpu = to_host(dgv, R0.size());
        nv_gpu = to_host(dnv, R0.size());
        std::vector<float> wgv(R0.size()), wnv(R0.size());
        for (int c = 0; c < T; ++c) {
            R::ple_gate_norm(key.data() + c * R::kDH, val.data() + c * R::kD, R0.data() + c * R::kDH, nk.data(),
                             nq.data(), nc.data(), wgv.data() + c * R::kDH, wnv.data() + c * R::kDH, eps, R::libm());
        }
        expect_close("ple gate_norm gv", gv_gpu.data(), wgv.data(), gv_gpu.size(), 1e-5, 1e-3);
        expect_close("ple gate_norm nv", nv_gpu.data(), wnv.data(), nv_gpu.size(), 1e-5, 1e-3);
        for (void* p : {static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dR), static_cast<void*>(dnk),
                        static_cast<void*>(dnq), static_cast<void*>(dnc), static_cast<void*>(dgv),
                        static_cast<void*>(dnv)}) {
            CK(cudaFree(p));
        }
    }
    // Dilated depthwise conv (dilation 3, 9-token history) + silu + residual add, plus chunk-split bit identity.
    {
        const std::vector<float> st0 = randn(static_cast<size_t>(R::kPleHist) * R::kDH, rng, 1.5f);
        const std::vector<float> wf_raw = randn(static_cast<size_t>(R::kDH) * 4, rng, 0.5f);
        std::vector<__half> wh(wf_raw.size());
        std::vector<float> wf(wf_raw.size());
        for (size_t i = 0; i < wf_raw.size(); ++i) {
            wh[i] = __float2half(wf_raw[i]);
            wf[i] = __half2float(wh[i]);
        }
        float *dnv = to_dev(nv_gpu), *dgv = to_dev(gv_gpu), *dst = to_dev(st0), *dR = to_dev(R0);
        __half* dw = to_dev(wh);
        q4x::k_ple_conv_add<<<R::kDH / 128, 128>>>(dnv, dgv, dst, dw, dR, T);
        CK(cudaGetLastError());
        const std::vector<float> got_R = to_host(dR, R0.size());
        const std::vector<float> got_st = to_host(dst, st0.size());
        std::vector<float> want_R, want_st;
        with_oracle("ple_conv_add", [&](const R::Math& m) {
            want_R = R0;
            want_st = st0;
            R::ple_conv_add(nv_gpu.data(), gv_gpu.data(), want_st.data(), wf.data(), want_R.data(), T, m);
        });
        expect_bits("ple dilated conv + silu + residual add", got_R.data(), want_R.data(), got_R.size());
        expect_bits("ple conv state (9 tokens)", got_st.data(), want_st.data(), got_st.size());
        // Split T = 4 + 7: must equal single-shot T = 11 bit for bit.
        float *dst2 = to_dev(st0), *dR2 = to_dev(R0);
        q4x::k_ple_conv_add<<<R::kDH / 128, 128>>>(dnv, dgv, dst2, dw, dR2, 4);
        q4x::k_ple_conv_add<<<R::kDH / 128, 128>>>(dnv + 4 * R::kDH, dgv + 4 * R::kDH, dst2, dw, dR2 + 4 * R::kDH,
                                                   T - 4);
        CK(cudaGetLastError());
        const std::vector<float> got_R2 = to_host(dR2, R0.size());
        const std::vector<float> got_st2 = to_host(dst2, st0.size());
        expect_bits("ple conv chunk split (4 + 7 vs 11)", got_R2.data(), got_R.data(), got_R.size());
        expect_bits("ple conv state chunk split", got_st2.data(), got_st.data(), got_st.size());
        for (void* p : {static_cast<void*>(dnv), static_cast<void*>(dgv), static_cast<void*>(dst),
                        static_cast<void*>(dR), static_cast<void*>(dw), static_cast<void*>(dst2),
                        static_cast<void*>(dR2)}) {
            CK(cudaFree(p));
        }
    }
}

// ---- 8. QSA sparse attention indexer (§3.8): raw store, pooling, q prep, scoring, top-512 with forced ties,
//         and sparse attention at sequence lengths 2050, 2051, 2052, 2053, 2054 and 3000.

static void check_qsa(std::mt19937& rng) {
    const float eps = 1e-6f;
    const float theta_scale = std::pow(1e7f, -2.0f / static_cast<float>(R::kNRot));
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(R::kIdxHd));
    const int max_len = 3000;
    const int max_blocks = max_len / R::kIdxPool;  // 750

    // 1. Raw store + pooling (single-shot vs chunked with boundaries inside blocks) + vs CPU ref.
    const std::vector<float> kraw = randn(static_cast<size_t>(max_len) * R::kIdxHd, rng, 1.f);
    const std::vector<float> k_norm = randn(R::kIdxHd, rng, 0.3f, 1.f);
    const std::vector<float> q_norm = randn(R::kIdxHd, rng, 0.3f, 1.f);
    float *dkraw = to_dev(kraw), *dkn = to_dev(k_norm), *dqn = to_dev(q_norm);
    __half* draw1 = dev_n<__half>(static_cast<size_t>(max_len) * R::kIdxHd);
    __half* dpool1 = dev_n<__half>(static_cast<size_t>(max_blocks) * R::kIdxHd);
    __half* draw2 = dev_n<__half>(static_cast<size_t>(max_len) * R::kIdxHd);
    __half* dpool2 = dev_n<__half>(static_cast<size_t>(max_blocks) * R::kIdxHd);

    q4x::k_idx_store_raw<<<static_cast<unsigned>((kraw.size() + 255) / 256), 256>>>(dkraw, draw1, 0, max_len);
    q4x::k_idx_pool<<<(max_blocks + 3) / 4, 128>>>(draw1, dkn, dpool1, 0, max_blocks, eps, theta_scale);
    // Chunked with size 130 (not a multiple of 4: splits inside blocks!).
    for (int p = 0; p < max_len; p += 130) {
        const int n = std::min(130, max_len - p);
        q4x::k_idx_store_raw<<<static_cast<unsigned>((static_cast<size_t>(n) * R::kIdxHd + 255) / 256), 256>>>(
            dkraw + static_cast<size_t>(p) * R::kIdxHd, draw2, p, n);
        const int b0 = p / R::kIdxPool, b1 = (p + n) / R::kIdxPool;
        if (b1 > b0) {
            q4x::k_idx_pool<<<(b1 - b0 + 3) / 4, 128>>>(draw2, dkn, dpool2, b0, b1 - b0, eps, theta_scale);
        }
    }
    CK(cudaGetLastError());
    const std::vector<__half> pool1_h = to_host(dpool1, static_cast<size_t>(max_blocks) * R::kIdxHd);
    const std::vector<__half> pool2_h = to_host(dpool2, static_cast<size_t>(max_blocks) * R::kIdxHd);
    expect_bits("qsa pool chunked (130) vs single-shot", reinterpret_cast<const uint16_t*>(pool2_h.data()),
                reinterpret_cast<const uint16_t*>(pool1_h.data()), pool1_h.size());

    // Compare pooled keys against CPU ref (first 16 blocks + last 4 blocks).
    const std::vector<__half> raw1_h = to_host(draw1, static_cast<size_t>(max_len) * R::kIdxHd);
    std::vector<float> pool1_f(pool1_h.size());
    for (size_t i = 0; i < pool1_h.size(); ++i) pool1_f[i] = __half2float(pool1_h[i]);
    double worst_pool = 0.0;
    for (int b : {0, 1, 2, 3, 17, 511, 512, 749}) {
        float raw4[4 * R::kIdxHd];
        for (int i = 0; i < 4 * R::kIdxHd; ++i) {
            raw4[i] = __half2float(raw1_h[static_cast<size_t>(b) * 4 * R::kIdxHd + i]);
        }
        float want_p[R::kIdxHd];
        with_oracle("qsa_pool", [&](const R::Math& m) { R::idx_pool(raw4, k_norm.data(), b, eps, theta_scale, want_p, m); });
        for (int d = 0; d < R::kIdxHd; ++d) {
            const double got = pool1_f[static_cast<size_t>(b) * R::kIdxHd + d];
            const double err = std::fabs(got - want_p[d]) / std::max<double>(1.0, std::fabs(want_p[d]));
            if (err > worst_pool) worst_pool = err;
        }
    }
    const bool ok_pool = worst_pool <= 1e-3;
    std::printf("%-52s max rel err %.3g (tol 1e-3, fp16): %s\n", "qsa pool keys (mean -> norm -> RoPE @ 4b)",
                worst_pool, ok_pool ? "ok" : "FAIL");
    g_bad += !ok_pool;

    // 2. Top-k with forced ties (including ties at 0 and ties straddling the 512th slot) at n_vis = 513, 514, 750.
    {
        const int test_vis[] = {513, 514, 750};
        for (int n_vis : test_vis) {
            std::vector<float> sc(static_cast<size_t>(n_vis), 0.0f);
            for (int b = 0; b < n_vis; ++b) {
                if (b % 5 == 0) sc[b] = 1.5f;         // high tie group
                else if (b % 3 == 0) sc[b] = 0.25f;   // mid tie group straddling rank 512
                else sc[b] = 0.0f;                    // zero tie group (from ReLU)
            }
            const int rank = n_vis * R::kIdxPool - 1;
            float* dsc = to_dev(sc);
            int* dsel = dev_n<int>(R::kIdxTopBlocks);
            q4x::k_idx_topk<<<1, q4x::kIdxTopBlocks>>>(dsc, n_vis, dsel, rank);
            CK(cudaGetLastError());
            const std::vector<int> got_sel = to_host(dsel, R::kIdxTopBlocks);
            std::vector<int> want_sel(R::kIdxTopBlocks);
            R::idx_topk(sc.data(), n_vis, want_sel.data());
            char label[64];
            std::snprintf(label, sizeof(label), "qsa top-512 forced ties (n_vis=%d)", n_vis);
            expect_bits(label, got_sel.data(), want_sel.data(), R::kIdxTopBlocks);
            CK(cudaFree(dsc));
            CK(cudaFree(dsel));
        }
    }

    // 3. Full QSA scoring + top-k + sparse attention at sequence lengths 2050, 2051, 2052, 2053, 2054, 3000.
    //    (ranks 2049 [dense], 2050 [dense], 2051 [513 blocks, tail 0], 2052 [tail 1], 2053 [tail 2], 2999 [750 blocks, tail 0]).
    {
        const std::vector<float> kf_src = randn(static_cast<size_t>(max_len) * R::kHkv * R::kHd, rng, 0.5f);
        const std::vector<float> vf_src = randn(static_cast<size_t>(max_len) * R::kHkv * R::kHd, rng, 0.5f);
        std::vector<__half> kh(kf_src.size()), vh(vf_src.size());
        std::vector<float> kf(kf_src.size()), vf(vf_src.size());
        for (size_t i = 0; i < kf_src.size(); ++i) {
            kh[i] = __float2half(kf_src[i]);
            vh[i] = __float2half(vf_src[i]);
            kf[i] = __half2float(kh[i]);
            vf[i] = __half2float(vh[i]);
        }
        __half *dkc = to_dev(kh), *dvc = to_dev(vh);
        const int test_lens[] = {2050, 2051, 2052, 2053, 2054, 3000};
        for (int seq_len : test_lens) {
            const int rank = seq_len - 1;
            const int n_vis = seq_len / R::kIdxPool;
            const std::vector<float> q = randn(R::kHq * R::kHd, rng, 0.5f);
            const std::vector<float> qg = randn(R::kHq * 2 * R::kHd, rng, 1.f);
            float *dq = to_dev(q), *dqg = to_dev(qg), *dy = dev_n<float>(R::kHq * R::kHd);
            std::vector<float> want(R::kHq * R::kHd);
            if (n_vis <= R::kIdxTopBlocks) {
                // Dense boundary (seq_len 2050 -> rank 2049, 512 blocks + tail 2; seq_len 2051 -> rank 2050, 512 blocks + tail 3).
                q4x::k_attn<<<dim3(R::kHq / q4x::kAttnNr, 1), 256>>>(dq, dkc, dvc, dqg, dy, rank);
                CK(cudaGetLastError());
                R::attn(q.data(), kf.data(), vf.data(), qg.data(), seq_len, want.data(), R::libm());
            } else {
                const std::vector<float> iq_in = randn(R::kIdxHq * R::kIdxHd, rng, 1.f);
                float* diq = to_dev(iq_in);
                q4x::k_idx_q_prep<<<dim3(R::kIdxHq, 1), 32>>>(diq, dqn, rank, eps, theta_scale);
                float* dsc = dev_n<float>(n_vis);
                int* dsel = dev_n<int>(R::kIdxTopBlocks);
                q4x::k_idx_score<<<dim3((n_vis + 7) / 8, 1), 256>>>(diq, dpool1, dsc, n_vis, rank, inv_sqrt_hd);
                q4x::k_idx_topk<<<1, q4x::kIdxTopBlocks>>>(dsc, n_vis, dsel, rank);
                q4x::k_attn_sparse<<<dim3(R::kHq / q4x::kAttnNr, 1), 256>>>(dq, dkc, dvc, dqg, dsel, dy, rank);
                CK(cudaGetLastError());

                // Check scoring & top-k against CPU ref.
                const std::vector<float> got_iq = to_host(diq, R::kIdxHq * R::kIdxHd);
                const std::vector<float> got_sc = to_host(dsc, n_vis);
                const std::vector<int> got_sel = to_host(dsel, R::kIdxTopBlocks);
                std::vector<float> ref_iq(R::kIdxHq * R::kIdxHd);
                with_oracle("qsa_q_prep", [&](const R::Math& m) {
                    R::idx_q_prep(iq_in.data(), q_norm.data(), rank, eps, theta_scale, ref_iq.data(), m);
                });
                char lq[64], ls[64], lt[64];
                std::snprintf(lq, sizeof(lq), "qsa q_prep (len=%d)", seq_len);
                expect_close(lq, got_iq.data(), ref_iq.data(), ref_iq.size(), 1e-5, 1.0);
                std::vector<float> ref_sc(n_vis);
                R::idx_score(got_iq.data(), pool1_f.data(), n_vis, ref_sc.data());
                std::snprintf(ls, sizeof(ls), "qsa score (len=%d, n_vis=%d)", seq_len, n_vis);
                expect_close(ls, got_sc.data(), ref_sc.data(), n_vis, 1e-5, 1e-2);
                std::vector<int> ref_sel(R::kIdxTopBlocks);
                R::idx_topk(got_sc.data(), n_vis, ref_sel.data());
                std::snprintf(lt, sizeof(lt), "qsa top-512 (len=%d, n_vis=%d)", seq_len, n_vis);
                expect_bits(lt, got_sel.data(), ref_sel.data(), R::kIdxTopBlocks);

                R::attn_sparse(q.data(), kf.data(), vf.data(), qg.data(), got_sel.data(), rank, want.data(), R::libm());
                CK(cudaFree(diq));
                CK(cudaFree(dsc));
                CK(cudaFree(dsel));
            }
            const std::vector<float> got_y = to_host(dy, R::kHq * R::kHd);
            char la[64];
            std::snprintf(la, sizeof(la), "qsa attn (len=%d, tail=%d)", seq_len, seq_len % R::kIdxPool);
            expect_close(la, got_y.data(), want.data(), want.size(), 1e-5, 1e-2);
            CK(cudaFree(dq));
            CK(cudaFree(dqg));
            CK(cudaFree(dy));
        }
        CK(cudaFree(dkc));
        CK(cudaFree(dvc));
    }

    for (void* p : {static_cast<void*>(dkraw), static_cast<void*>(dkn), static_cast<void*>(dqn),
                    static_cast<void*>(draw1), static_cast<void*>(dpool1), static_cast<void*>(draw2),
                    static_cast<void*>(dpool2)}) {
        CK(cudaFree(p));
    }
}

int main() {
    std::mt19937 rng(4321);
    {
        float* dr = dev_n<float>(1u << 23);
        k_rcp_table<<<(1 << 23) / 256, 256>>>(dr);
        CK(cudaGetLastError());
        g_rcp = to_host(dr, 1u << 23);
        CK(cudaFree(dr));
    }
    check_fns();
    check_pow();
    check_embed(rng);
    check_hc(rng);
    check_gdn(rng);
    check_attn(rng);
    check_moe(rng);
    check_expert_act(rng);
    check_ple(rng);
    check_qsa(rng);
    check_expert_group<akd::kQtQ8_0>("Q8_0", rng);
    check_expert_group<akd::kQtQ4_K>("Q4_K", rng);
    check_expert_group<akd::kQtQ5_K>("Q5_K", rng);
    check_expert_group<akd::kQtQ6_K>("Q6_K", rng);
    check_expert_group<akd::kQtIQ4_XS>("IQ4_XS", rng);
    check_fused_hc(rng);
    check_fused_handoff(rng);
    check_prediction(rng);
    check_fused_experts<akd::kQtQ8_0>("Q8_0", rng);
    check_fused_experts<akd::kQtQ4_K>("Q4_K", rng);
    check_fused_experts<akd::kQtQ5_K>("Q5_K", rng);
    check_fused_experts<akd::kQtQ6_K>("Q6_K", rng);
    check_fused_experts<akd::kQtIQ4_XS>("IQ4_XS", rng);
    if (g_bad == 0) {
        std::printf("OK: 0 failures\n");
        return 0;
    }
    std::printf("FAIL: %ld failures\n", g_bad);
    return 1;
}
