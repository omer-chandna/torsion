// Bit-equality of the qwen4exp weight-format kernels with the CPU reference (native/core/ref/quant_ref.cpp):
//   - row dequantization (dequant.cuh dequant_row) and the CPU reference's, against values frozen from ggml's own
//     dequantize_row_* (data/, see data/README);
//   - llama.cpp-exact q8_1 activation quantization (qgemv.cuh quantize_q8_1_ll_*) against the CPU port of
//     quantize.cu's formula;
//   - the dp4a GEMVs with q8_1 activations (k_qgemv_ll: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) and the f32-activation GEMVs
//     (k_fgemv: BF16, F32), per column, at batch widths 1, 2, 7, 16 and 64, against the CPU reference and against
//     each other.
// Exit code 1 on any mismatch. Build and run: see CONTRIBUTING.md ("Kernel bit-equality checks").
#include "dequant.cuh"
#include "qgemv.cuh"
#include "qtypes.h"
#include "quant_ref.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

static long g_bad = 0;

// Counts elements whose bytes differ and prints the first few; prints the count unless quiet and zero.
template <typename T>
static long expect_bits(const std::string& what, const T* got, const T* want, size_t n, bool quiet = false) {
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
    if (!quiet || bad) std::printf("%-44s %6zu values, %ld mismatches\n", what.c_str(), n, bad);
    g_bad += bad;
    return bad;
}

template <typename T>
static T* to_dev(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T) + 16));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
static std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

static uint16_t f2h(float f) {
    const __half x = __float2half(f);
    uint16_t h;
    std::memcpy(&h, &x, 2);
    return h;
}

// ---- 1. dequantization against ggml's frozen values ----

struct Frozen {
    uint32_t type = 0;
    uint32_t n = 0;
    std::vector<uint8_t> bytes;
    std::vector<float> vals;
};

static Frozen load_frozen(const std::string& path) {
    Frozen f;
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "cannot open %s (pass the data directory as the first argument)\n", path.c_str());
        std::exit(1);
    }
    uint32_t hdr[4];
    bool ok = std::fread(hdr, 4, 4, fp) == 4 && hdr[0] == 0x56475154u;
    if (ok) {
        f.type = hdr[1];
        f.n = hdr[2];
        f.bytes.resize(hdr[3]);
        f.vals.resize(f.n);
        ok = std::fread(f.bytes.data(), 1, f.bytes.size(), fp) == f.bytes.size() &&
             std::fread(f.vals.data(), 4, f.n, fp) == f.n;
    }
    std::fclose(fp);
    if (!ok) {
        std::fprintf(stderr, "%s: bad frozen-data file\n", path.c_str());
        std::exit(1);
    }
    return f;
}

template <int code>
static void gpu_dequant(const uint8_t* src, size_t src_stride, float* dst, int rows, int K) {
    akd::k_dequant_rows<code><<<rows, 128>>>(src, src_stride, dst, static_cast<size_t>(K), K);
    CK(cudaGetLastError());
}

static void check_dequant(const std::string& dir) {
    const struct {
        const char* file;
        int code;
    } cases[] = {{"q5_k.bin", akd::kQtQ5_K},
                 {"iq4_xs.bin", akd::kQtIQ4_XS},
                 {"iq4_nl.bin", akd::kQtIQ4_NL},
                 {"bf16.bin", akd::kQtBF16},
                 {"f16.bin", akd::kQtF16}};
    for (const auto& c : cases) {
        const Frozen f = load_frozen(dir + "/" + c.file);
        if (akd::qt_code(f.type) != c.code || akd::qt_bytes(c.code, f.n) != f.bytes.size()) {
            std::fprintf(stderr, "%s: unexpected type %u or size\n", c.file, f.type);
            std::exit(1);
        }
        std::vector<float> cpu(f.n);
        akd::ref::dequant_row(c.code, f.bytes.data(), cpu.data(), static_cast<int>(f.n));
        expect_bits(std::string("dequant cpu ") + c.file, cpu.data(), f.vals.data(), f.n);

        // GPU: two rows of n / 2 values (n-gram rows are 128 IQ4_NL values).
        const int K = static_cast<int>(f.n / 2);
        const size_t rb = akd::qt_bytes(c.code, K);
        uint8_t* dw = to_dev(f.bytes);
        float* dy = nullptr;
        CK(cudaMalloc(&dy, f.n * 4));
        CK(cudaMemset(dy, 0xff, f.n * 4));
        switch (c.code) {
            case akd::kQtQ5_K: gpu_dequant<akd::kQtQ5_K>(dw, rb, dy, 2, K); break;
            case akd::kQtIQ4_XS: gpu_dequant<akd::kQtIQ4_XS>(dw, rb, dy, 2, K); break;
            case akd::kQtIQ4_NL: gpu_dequant<akd::kQtIQ4_NL>(dw, rb, dy, 2, K); break;
            case akd::kQtBF16: gpu_dequant<akd::kQtBF16>(dw, rb, dy, 2, K); break;
            default: gpu_dequant<akd::kQtF16>(dw, rb, dy, 2, K); break;
        }
        const std::vector<float> gpu = to_host(dy, f.n);
        expect_bits(std::string("dequant gpu ") + c.file, gpu.data(), f.vals.data(), f.n);
        CK(cudaFree(dw));
        CK(cudaFree(dy));
    }
}

// ---- 2. q8_1 activations ----

// rcp.approx.ftz.f32 of 1.m for every mantissa m: the CPU reference's model of the hardware reciprocal.
static __global__ void k_rcp_table(float* out) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= (1u << 23)) return;
    const float x = __uint_as_float(0x3f800000u | m);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    out[m] = r;
}

static __global__ void k_quant_block(const float* x, int8_t* xq, float* xd, int K) {
    akd::quantize_q8_1_ll_n(x, xq, xd, K);
}

// Column c of n_cols columns of K values: normal values times a per-block magnitude from 2^-24 to 2^12, with an
// all-zero block, a block with a single nonzero value, and blocks of values k + 0.5 times the block maximum / 127
// (x / d near .5, where the rounding of the division decides q).
static std::vector<float> make_acts(int n_cols, int K, std::mt19937& rng) {
    std::vector<float> x(static_cast<size_t>(n_cols) * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ex(-24, 12);
    for (size_t b = 0; b < x.size() / 32; ++b) {
        const float s = std::ldexp(1.f, ex(rng));
        for (int i = 0; i < 32; ++i) x[b * 32 + i] = nd(rng) * s;
        if (b % 61 == 7) {
            for (int i = 0; i < 32; ++i) x[b * 32 + i] = 0.f;
        } else if (b % 61 == 19) {
            for (int i = 0; i < 32; ++i) x[b * 32 + i] = i == 5 ? -3.f * s : 0.f;
        } else if (b % 61 == 31) {
            for (int i = 0; i < 32; ++i) x[b * 32 + i] = (i == 0 ? 127.f : static_cast<float>(i % 13) + 0.5f) * s;
        }
    }
    return x;
}

// The fast-math division (div.approx.ftz.f32) that llama.cpp's quantize_q8_1 compiles to, pinned: (amax, x) pairs
// where it and IEEE division give different q, with both q values. Found by a scratch search over near-tie inputs on
// an RTX 4060 (sm_89); on random activations the two divisions disagree in about 4e-7 of values, too rarely for the
// other checks to notice a quantizer that divided exactly.
struct DivCase {
    float amax, x;
    int q_approx, q_ieee;
};
static const DivCase kDivCases[] = {
    {0x1.f11afcp-20f, -0x1.77c3c4p-26f, -1, -2},  {0x1.1a72p-17f, -0x1.99364ap-21f, -12, -11},
    {0x1.65ef5ap+7f, 0x1.3ba8cp+2f, 3, 4},        {0x1.bae2f6p-14f, 0x1.d6c8fp-15f, 68, 67},
    {0x1.039c74p+14f, 0x1.36b738p+10f, 9, 10},    {0x1.f9338ep-16f, 0x1.a7a734p-16f, 106, 107},
    {0x1.ab6868p+9f, 0x1.b5810ap+7f, 33, 32},     {0x1.1e01fp-7f, -0x1.24c37cp-9f, -33, -32},
    {0x1.d2aa6p-10f, -0x1.9f38dap-11f, -56, -57}, {0x1.64c922p-14f, -0x1.4749a2p-14f, -116, -117},
    {0x1.df151cp-4f, 0x1.8851cap-8f, 6, 7},       {0x1.f453aep-11f, 0x1.99b76ap-15f, 7, 6},
    {0x1.f29042p+16f, 0x1.61500ep+14f, 22, 23},   {0x1.8a25d6p-19f, 0x1.a6145ap-23f, 8, 9},
    {0x1.aec104p+0f, -0x1.a49422p-3f, -16, -15},  {0x1.909c5cp-1f, 0x1.2a179ep-1f, 95, 94},
};

// The same quantizer with IEEE division, to prove the cases discriminate.
static __global__ void k_quant_ieee(const float* x, int8_t* xq, float* xd, int K) {
    const int lane = threadIdx.x & 31;
    const int base = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32;
    if (base >= K) return;
    const float v = x[base + lane];
    float amax = akd::qg_warp_max(fabsf(v));
    if (amax < 1.17549435e-38f) amax = 0.f;
    const float d = __fdiv_rn(amax, 127.f);
    xq[base + lane] = static_cast<int8_t>(amax == 0.f ? 0 : static_cast<int>(roundf(__fdiv_rn(v, d))));
    if (lane == 0) xd[base >> 5] = __half2float(__float2half_rn(d));
}

// One block per case: amax in lane 0, x in lane 1, zeros elsewhere; then a block of subnormal values, which runs the
// amax flush (q = 0, d = 0; the division's own ftz would give the same, so this pins the result, not the branch).
// The GPU quantizer and the CPU model must give q_approx, and IEEE division must give q_ieee there.
static void check_quant_division(const std::vector<float>& rcp) {
    const int nc = static_cast<int>(sizeof(kDivCases) / sizeof(kDivCases[0]));
    const int n = 32 * (nc + 1);
    std::vector<float> x(n, 0.f);
    for (int i = 0; i < nc; ++i) {
        x[32 * i] = kDivCases[i].amax;
        x[32 * i + 1] = kDivCases[i].x;
    }
    for (int i = 0; i < 32; ++i) x[32 * nc + i] = (i & 1 ? -1.f : 1.f) * std::ldexp(static_cast<float>(i + 1), -140);
    std::vector<int8_t> cq(n), want_q(n, 0);
    std::vector<float> cd(n / 32);
    akd::ref::quantize_q8_1_ll(x.data(), cq.data(), cd.data(), n, rcp.data());
    for (int i = 0; i < nc; ++i) {
        want_q[32 * i] = 127;
        want_q[32 * i + 1] = static_cast<int8_t>(kDivCases[i].q_approx);
    }
    float* dx = to_dev(x);
    int8_t* dq = nullptr;
    float* dd = nullptr;
    CK(cudaMalloc(&dq, n));
    CK(cudaMalloc(&dd, n / 32 * 4));
    akd::quantize_q8_1_ll_grid<<<(n / 32 + 3) / 4, 128>>>(dx, dq, dd, n);
    CK(cudaGetLastError());
    const std::vector<int8_t> gq = to_host(dq, n);
    const std::vector<float> gd = to_host(dd, n / 32);
    expect_bits("q8_1 division cases: gpu xq vs frozen", gq.data(), want_q.data(), n);
    expect_bits("q8_1 division cases: cpu xq vs frozen", cq.data(), want_q.data(), n);
    expect_bits("q8_1 division cases: gpu xd vs cpu", gd.data(), cd.data(), n / 32);
    const float zero = 0.f;
    expect_bits("q8_1 subnormal block: gpu xd is 0", &gd[nc], &zero, 1);

    k_quant_ieee<<<(n / 32 + 3) / 4, 128>>>(dx, dq, dd, n);
    CK(cudaGetLastError());
    const std::vector<int8_t> iq = to_host(dq, n);
    long same = 0;
    for (int i = 0; i < nc; ++i) {
        if (iq[32 * i + 1] != kDivCases[i].q_ieee || iq[32 * i + 1] == gq[32 * i + 1]) {
            std::printf("  division case %d: ieee q %d, want %d (approx %d)\n", i, iq[32 * i + 1], kDivCases[i].q_ieee,
                        gq[32 * i + 1]);
            ++same;
        }
    }
    std::printf("%-44s %6d cases, %ld not discriminating\n", "q8_1 division cases: ieee differs", nc, same);
    g_bad += same;
    CK(cudaFree(dx));
    CK(cudaFree(dq));
    CK(cudaFree(dd));
}

static void check_quant(const std::vector<float>& rcp, std::mt19937& rng) {
    const int n_cols = 5, K = 4096;
    const std::vector<float> x = make_acts(n_cols, K, rng);
    const size_t n = x.size();
    std::vector<int8_t> cq(n);
    std::vector<float> cd(n / 32);
    akd::ref::quantize_q8_1_ll(x.data(), cq.data(), cd.data(), static_cast<int>(n), rcp.data());

    float* dx = to_dev(x);
    int8_t* dq = nullptr;
    float* dd = nullptr;
    CK(cudaMalloc(&dq, n));
    CK(cudaMalloc(&dd, n / 32 * 4));
    akd::quantize_q8_1_ll_grid<<<static_cast<int>(n / 32 / 4), 128>>>(dx, dq, dd, static_cast<int>(n));
    CK(cudaGetLastError());
    expect_bits("q8_1 grid: xq", to_host(dq, n).data(), cq.data(), n);
    expect_bits("q8_1 grid: xd", to_host(dd, n / 32).data(), cd.data(), n / 32);
    CK(cudaMemset(dq, 0, n));
    CK(cudaMemset(dd, 0, n / 32 * 4));
    k_quant_block<<<1, 128>>>(dx, dq, dd, static_cast<int>(n));
    CK(cudaGetLastError());
    expect_bits("q8_1 block-wide: xq", to_host(dq, n).data(), cq.data(), n);
    expect_bits("q8_1 block-wide: xd", to_host(dd, n / 32).data(), cd.data(), n / 32);
    CK(cudaFree(dx));
    CK(cudaFree(dq));
    CK(cudaFree(dd));
}

// ---- 3. GEMVs ----

// Batch widths and the column-group template width each runs with: one group, masked groups and several groups.
static const int kWidths[][2] = {{1, 1}, {2, 2}, {7, 8}, {16, 4}, {64, 8}};
static const int kMaxW = 64;

template <int code, int NC>
static void launch_ll(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int rows, int K, int ncols) {
    const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
    const dim3 grid((rows + per_block - 1) / per_block, (ncols + NC - 1) / NC);
    akd::k_qgemv_ll<code, NC><<<grid, 128>>>(W, xq, xd, y, rows, rows, K, ncols);
    CK(cudaGetLastError());
}

template <int code>
static void launch_ll_w(int nc_tmpl, const uint8_t* W, const int8_t* xq, const float* xd, float* y, int rows, int K,
                        int ncols) {
    switch (nc_tmpl) {
        case 1: launch_ll<code, 1>(W, xq, xd, y, rows, K, ncols); break;
        case 2: launch_ll<code, 2>(W, xq, xd, y, rows, K, ncols); break;
        case 4: launch_ll<code, 4>(W, xq, xd, y, rows, K, ncols); break;
        default: launch_ll<code, 8>(W, xq, xd, y, rows, K, ncols); break;
    }
}

template <int code, int NC>
static void launch_f(const uint8_t* W, const float* x, float* y, int rows, int K, int ncols) {
    const dim3 grid((rows + 3) / 4, (ncols + NC - 1) / NC);
    akd::k_fgemv<code, NC><<<grid, 128>>>(W, x, y, rows, rows, K, ncols);
    CK(cudaGetLastError());
}

template <int code>
static void launch_f_w(int nc_tmpl, const uint8_t* W, const float* x, float* y, int rows, int K, int ncols) {
    switch (nc_tmpl) {
        case 1: launch_f<code, 1>(W, x, y, rows, K, ncols); break;
        case 2: launch_f<code, 2>(W, x, y, rows, K, ncols); break;
        case 4: launch_f<code, 4>(W, x, y, rows, K, ncols); break;
        default: launch_f<code, 8>(W, x, y, rows, K, ncols); break;
    }
}

// Random weight bytes with finite block scales of either sign.
static std::vector<uint8_t> make_weights(int code, int rows, int K, std::mt19937& rng) {
    std::vector<uint8_t> w(akd::qt_bytes(code, static_cast<size_t>(rows) * K));
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> u(0.5f, 2.f);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto sgn = [&]() { return (rng() & 1) ? 1.f : -1.f; };
    auto put = [&](size_t off, float v) {
        const uint16_t h = f2h(v);
        std::memcpy(&w[off], &h, 2);
    };
    if (code == akd::kQtBF16 || code == akd::kQtF32) {
        for (size_t i = 0; i < static_cast<size_t>(rows) * K; ++i) {
            const float v = nd(rng) * 0.05f;
            if (code == akd::kQtF32) {
                std::memcpy(&w[i * 4], &v, 4);
            } else {
                uint32_t b;
                std::memcpy(&b, &v, 4);
                const uint16_t hb = static_cast<uint16_t>(b >> 16);
                std::memcpy(&w[i * 2], &hb, 2);
            }
        }
        return w;
    }
    for (auto& b : w) b = static_cast<uint8_t>(byte(rng));
    const int bb = akd::qt_block_bytes(code);
    for (size_t b = 0; b < w.size() / bb; ++b) {
        const size_t o = b * bb;
        switch (code) {
            case akd::kQtQ8_0: put(o, sgn() * 0.004f * u(rng)); break;
            case akd::kQtQ6_K: put(o + 208, sgn() * 0.002f * u(rng)); break;
            case akd::kQtIQ4_XS: put(o, sgn() * 0.003f * u(rng)); break;
            default:  // Q4_K, Q5_K: d, dmin
                put(o, sgn() * 0.002f * u(rng));
                put(o + 2, sgn() * 0.004f * u(rng));
                break;
        }
    }
    return w;
}

static const char* code_name(int code) {
    switch (code) {
        case akd::kQtQ8_0: return "Q8_0";
        case akd::kQtQ4_K: return "Q4_K";
        case akd::kQtQ5_K: return "Q5_K";
        case akd::kQtQ6_K: return "Q6_K";
        case akd::kQtIQ4_XS: return "IQ4_XS";
        case akd::kQtBF16: return "BF16";
        default: return "F32";
    }
}

// y_w[c * rows + r] for every width w: each against the CPU reference and against the widest run. One line per
// matrix unless something differs.
static void compare_widths(const std::string& tag, const std::vector<std::vector<float>>& got,
                           const std::vector<float>& ref, int rows) {
    long bad = 0;
    size_t n = 0;
    for (size_t wi = 0; wi < got.size(); ++wi) {
        const int width = kWidths[wi][0];
        const size_t m = static_cast<size_t>(width) * rows;
        bad += expect_bits(tag + " w=" + std::to_string(width) + " vs cpu", got[wi].data(), ref.data(), m, true);
        if (wi + 1 < got.size()) {
            bad += expect_bits(tag + " w=" + std::to_string(width) + " vs w=64", got[wi].data(), got.back().data(), m,
                               true);
        }
        n += m;
    }
    std::printf("%-44s %6zu values at widths 1, 2, 7, 16, 64 vs cpu and vs w=64, %ld mismatches\n", tag.c_str(), n,
                bad);
}

static void check_qgemv(int code, int rows, int K, std::mt19937& rng) {
    const std::vector<uint8_t> w = make_weights(code, rows, K, rng);
    const std::vector<float> x = make_acts(kMaxW, K, rng);
    const size_t n = x.size();
    // Activations through the GPU quantizer, already checked against the CPU port.
    float* dx = to_dev(x);
    int8_t* dq = nullptr;
    float* dd = nullptr;
    CK(cudaMalloc(&dq, n));
    CK(cudaMalloc(&dd, n / 32 * 4));
    akd::quantize_q8_1_ll_grid<<<static_cast<int>(n / 32 / 4), 128>>>(dx, dq, dd, static_cast<int>(n));
    CK(cudaGetLastError());
    const std::vector<int8_t> xq = to_host(dq, n);
    const std::vector<float> xd = to_host(dd, n / 32);

    const size_t rb = akd::qt_bytes(code, K);
    std::vector<float> ref(static_cast<size_t>(kMaxW) * rows);
    for (int c = 0; c < kMaxW; ++c) {
        for (int r = 0; r < rows; ++r) {
            ref[static_cast<size_t>(c) * rows + r] =
                akd::ref::qgemv_ll_dot(code, w.data() + r * rb, xq.data() + static_cast<size_t>(c) * K,
                                       xd.data() + static_cast<size_t>(c) * (K / 32), K);
        }
    }

    uint8_t* dw = to_dev(w);
    float* dy = nullptr;
    CK(cudaMalloc(&dy, ref.size() * 4));
    std::vector<std::vector<float>> got;
    for (const auto& wd : kWidths) {
        CK(cudaMemset(dy, 0xff, ref.size() * 4));
        switch (code) {
            case akd::kQtQ8_0: launch_ll_w<akd::kQtQ8_0>(wd[1], dw, dq, dd, dy, rows, K, wd[0]); break;
            case akd::kQtQ4_K: launch_ll_w<akd::kQtQ4_K>(wd[1], dw, dq, dd, dy, rows, K, wd[0]); break;
            case akd::kQtQ5_K: launch_ll_w<akd::kQtQ5_K>(wd[1], dw, dq, dd, dy, rows, K, wd[0]); break;
            case akd::kQtQ6_K: launch_ll_w<akd::kQtQ6_K>(wd[1], dw, dq, dd, dy, rows, K, wd[0]); break;
            default: launch_ll_w<akd::kQtIQ4_XS>(wd[1], dw, dq, dd, dy, rows, K, wd[0]); break;
        }
        got.push_back(to_host(dy, static_cast<size_t>(wd[0]) * rows));
    }
    compare_widths(std::string("gemv ") + code_name(code) + " K=" + std::to_string(K), got, ref, rows);
    CK(cudaFree(dx));
    CK(cudaFree(dq));
    CK(cudaFree(dd));
    CK(cudaFree(dw));
    CK(cudaFree(dy));
}

static void check_fgemv(int code, int rows, int K, std::mt19937& rng) {
    const std::vector<uint8_t> w = make_weights(code, rows, K, rng);
    const std::vector<float> x = make_acts(kMaxW, K, rng);
    const size_t rb = akd::qt_bytes(code, K);
    std::vector<float> ref(static_cast<size_t>(kMaxW) * rows);
    for (int c = 0; c < kMaxW; ++c) {
        for (int r = 0; r < rows; ++r) {
            ref[static_cast<size_t>(c) * rows + r] =
                akd::ref::fgemv_dot(code, w.data() + r * rb, x.data() + static_cast<size_t>(c) * K, K);
        }
    }
    uint8_t* dw = to_dev(w);
    float* dx = to_dev(x);
    float* dy = nullptr;
    CK(cudaMalloc(&dy, ref.size() * 4));
    std::vector<std::vector<float>> got;
    for (const auto& wd : kWidths) {
        CK(cudaMemset(dy, 0xff, ref.size() * 4));
        if (code == akd::kQtBF16) launch_f_w<akd::kQtBF16>(wd[1], dw, dx, dy, rows, K, wd[0]);
        else launch_f_w<akd::kQtF32>(wd[1], dw, dx, dy, rows, K, wd[0]);
        got.push_back(to_host(dy, static_cast<size_t>(wd[0]) * rows));
    }
    compare_widths(std::string("gemv ") + code_name(code) + " K=" + std::to_string(K), got, ref, rows);
    CK(cudaFree(dw));
    CK(cudaFree(dx));
    CK(cudaFree(dy));
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "native/tools/qgemv_bitcheck/data";
    std::mt19937 rng(1234);

    check_dequant(dir);

    float* dr = nullptr;
    CK(cudaMalloc(&dr, (1u << 23) * 4));
    k_rcp_table<<<(1 << 23) / 256, 256>>>(dr);
    CK(cudaGetLastError());
    const std::vector<float> rcp = to_host(dr, 1u << 23);
    CK(cudaFree(dr));
    check_quant(rcp, rng);
    check_quant_division(rcp);

    // 37 rows: a partial row pair and a partial 128-thread block. K: one block row tail (Q8_0 2080 = 65 blocks),
    // two super-blocks (the expert down projections, K = 512), and an odd super-block count (2304).
    check_qgemv(akd::kQtQ8_0, 37, 2048, rng);
    check_qgemv(akd::kQtQ8_0, 37, 2080, rng);
    for (int code : {akd::kQtQ4_K, akd::kQtQ5_K, akd::kQtQ6_K, akd::kQtIQ4_XS}) {
        for (int K : {512, 2048, 2304}) check_qgemv(code, 37, K, rng);
    }
    for (int code : {akd::kQtBF16, akd::kQtF32}) {
        for (int K : {2048, 132}) check_fgemv(code, 37, K, rng);
    }

    if (g_bad == 0) {
        std::printf("OK: 0 mismatches\n");
        return 0;
    }
    std::printf("FAIL: %ld mismatches\n", g_bad);
    return 1;
}
