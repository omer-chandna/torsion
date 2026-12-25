// Bit-equality of k_mmq4u (unpacked-tile Q4_K int8 GEMM) against k_mmq4 on random Q4_K weights and activations, for
// the tile shapes qwen35 runs, partial tiles, split K and the fused gate+up (GLU) variant. Exit code 1 on any mismatch.
// Build and run: see CONTRIBUTING.md ("Kernel bit-equality checks").
#include "qgemm.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace akd::qgemm;

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

static uint16_t f2h(float f) {
    const __half x = __float2half(f);
    uint16_t h;
    std::memcpy(&h, &x, 2);
    return h;
}

static std::vector<uint8_t> make_q4k(int rows, int K, std::mt19937& rng) {
    std::vector<uint8_t> w(static_cast<size_t>(rows) * (K / 256) * 144);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    for (auto& x : w) x = static_cast<uint8_t>(byte(rng));
    for (size_t b = 0; b < w.size() / 144; ++b) {
        const uint16_t d = f2h(0.002f * ud(rng)), dm = f2h(0.004f * ud(rng));
        std::memcpy(w.data() + b * 144, &d, 2);
        std::memcpy(w.data() + b * 144 + 2, &dm, 2);
    }
    return w;
}

// kind: 0 = old k_mmq4<BN,S>, 1 = new k_mmq4u<BN,S>
template <int KIND, int BN, int S, bool GLU, int WN = 2, int ORD = 0>
void run(const uint8_t* W, const uint8_t* Wu, int rows, int K, int T, const int8_t* xq, const float* xd,
         const float* xsd, float* Y, int ldy, int nsplit) {
    const int bm = GLU ? BM / 2 : BM;
    const dim3 g((T + BN - 1) / BN, (rows + bm - 1) / bm, nsplit);
    if constexpr (KIND == 0) {
        static bool init = false;
        if (!init) {
            CK(cudaFuncSetAttribute(reinterpret_cast<const void*>(k_mmq4<BN, S, 1, 0, GLU>),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)p4_smem_bytes<BN, S>()));
            init = true;
        }
        k_mmq4<BN, S, 1, 0, GLU><<<g, NT, p4_smem_bytes<BN, S>()>>>(W, xq, xd, xsd, Y, rows, K, T, ldy, nsplit, Wu);
    } else {
        static bool init = false;
        if (!init) {
            CK(cudaFuncSetAttribute(reinterpret_cast<const void*>(k_mmq4u<BN, S, GLU, ORD>),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)u4_smem_bytes<BN, S>()));
            init = true;
        }
        k_mmq4u<BN, S, GLU, ORD><<<g, 128 * WN, u4_smem_bytes<BN, S>()>>>(W, xq, xd, xsd, Y, rows, K, T, ldy, nsplit, Wu);
    }
    CK(cudaGetLastError());
}

struct Dev {
    uint8_t *W = nullptr, *Wu = nullptr;
    int8_t* xq = nullptr;
    float *xd = nullptr, *xsd = nullptr, *Y0 = nullptr, *Y1 = nullptr;
    size_t ybytes = 0;
};

static Dev setup(int rows, int K, int T, bool glu, std::mt19937& rng) {
    Dev d;
    auto hw = make_q4k(rows, K, rng);
    CK(cudaMalloc(&d.W, hw.size()));
    CK(cudaMemcpy(d.W, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    if (glu) {
        auto hu = make_q4k(rows, K, rng);
        CK(cudaMalloc(&d.Wu, hu.size()));
        CK(cudaMemcpy(d.Wu, hu.data(), hu.size(), cudaMemcpyHostToDevice));
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> hx(static_cast<size_t>(T) * K);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(((i % K) % 97 == 0 ? 20.f : 1.f) * nd(rng));
    __half* X;
    CK(cudaMalloc(&X, hx.size() * 2));
    CK(cudaMemcpy(X, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d.xq, hx.size()));
    CK(cudaMalloc(&d.xd, hx.size() / 32 * 4));
    CK(cudaMalloc(&d.xsd, hx.size() / 32 * 4));
    k_quant_x8<<<dim3(K / 256, T), 256>>>(X, K, d.xq, d.xd, d.xsd);
    CK(cudaGetLastError());
    CK(cudaFree(X));
    d.ybytes = static_cast<size_t>(4) * T * rows * 4;  // up to 4 split planes
    CK(cudaMalloc(&d.Y0, d.ybytes));
    CK(cudaMalloc(&d.Y1, d.ybytes));
    return d;
}
static void release(Dev& d) {
    cudaFree(d.W);
    if (d.Wu) cudaFree(d.Wu);
    cudaFree(d.xq);
    cudaFree(d.xd);
    cudaFree(d.xsd);
    cudaFree(d.Y0);
    cudaFree(d.Y1);
}

static bool same(const Dev& d, size_t bytes) {
    std::vector<uint8_t> a(bytes), b(bytes);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(a.data(), d.Y0, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d.Y1, bytes, cudaMemcpyDeviceToHost));
    return std::memcmp(a.data(), b.data(), bytes) == 0;
}

template <int BN, int S, int OBN, int OS, int WN = 2, int ORD = 0>
static int check(std::mt19937& rng) {
    int fails = 0;
    const int Ts[] = {1, 7, 31, 63, 64, 65, 127, 128, 129, 200, 300};
    struct Sh {
        int rows, K, nsplit;
    };
    const Sh shapes[] = {{128, 1024, 1}, {200, 1024, 1}, {72, 2048, 2}, {256, 4096, 4}, {136, 1024, 4}};
    for (const Sh& sh : shapes) {
        for (int T : Ts) {
            Dev d = setup(sh.rows, sh.K, T, false, rng);
            CK(cudaMemset(d.Y0, 0x7f, d.ybytes));
            CK(cudaMemset(d.Y1, 0x7f, d.ybytes));
            const int ldy = sh.nsplit > 1 ? sh.rows : sh.rows + 3;
            run<0, OBN, OS, false>(d.W, nullptr, sh.rows, sh.K, T, d.xq, d.xd, d.xsd, d.Y0, ldy, sh.nsplit);
            run<1, BN, S, false, WN, ORD>(d.W, nullptr, sh.rows, sh.K, T, d.xq, d.xd, d.xsd, d.Y1, ldy, sh.nsplit);
            if (!same(d, d.ybytes)) {
                std::printf("MISMATCH BN %d S %d rows %d K %d T %d nsplit %d\n", BN, S, sh.rows, sh.K, T, sh.nsplit);
                ++fails;
            }
            release(d);
        }
    }
    const int grows[] = {64, 160, 256};
    for (int rows : grows) {
        for (int T : Ts) {
            Dev d = setup(rows, 2048, T, true, rng);
            CK(cudaMemset(d.Y0, 0x7f, d.ybytes));
            CK(cudaMemset(d.Y1, 0x7f, d.ybytes));
            run<0, OBN, OS, true>(d.W, d.Wu, rows, 2048, T, d.xq, d.xd, d.xsd, d.Y0, rows, 1);
            run<1, BN, S, true, WN, ORD>(d.W, d.Wu, rows, 2048, T, d.xq, d.xd, d.xsd, d.Y1, rows, 1);
            if (!same(d, d.ybytes)) {
                std::printf("MISMATCH GLU BN %d S %d rows %d T %d\n", BN, S, rows, T);
                ++fails;
            }
            release(d);
        }
    }
    std::printf("check k_mmq4u<%d,%d,WN %d> ORD %d vs k_mmq4<%d,%d>: %d failures\n", BN, S, WN, ORD, OBN, OS, fails);
    return fails;
}

int main() {
    std::mt19937 rng(11);
    int fails = 0;
    // new tile (BN, stages, loop order ORD) against the old kernel at a tile it supports
    fails += check<128, 2, 128, 2>(rng);
    fails += check<64, 3, 64, 3>(rng);
    fails += check<64, 4, 64, 3>(rng);
    fails += check<128, 2, 128, 2, 2, 1>(rng);
    fails += check<64, 3, 64, 3, 2, 1>(rng);
    fails += check<32, 3, 64, 3, 2, 1>(rng);  // the tiles of mmq_pick (tunable 5)
    fails += check<96, 2, 64, 3, 2, 1>(rng);
    std::printf(fails ? "FAILED: %d mismatches\n" : "OK: 0 mismatches\n", fails);
    return fails ? 1 : 0;
}
