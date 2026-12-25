// Bit-equality of k_mmq6u (unpacked-tile Q6_K int8 GEMM) against k_mmq6 on random Q6_K weights and activations, for
// the tile shapes qwen35 runs, partial tiles and split K (up to 16 splits, odd split starts). Exit code 1 on any
// mismatch. Build and run: see CONTRIBUTING.md ("Kernel bit-equality checks").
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

static std::vector<uint8_t> make_q6k(int rows, int K, std::mt19937& rng) {
    std::vector<uint8_t> w(static_cast<size_t>(rows) * (K / 256) * 210);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    for (auto& x : w) x = static_cast<uint8_t>(byte(rng));
    for (size_t b = 0; b < w.size() / 210; ++b) {
        const uint16_t d = f2h(0.0005f * ud(rng));
        std::memcpy(w.data() + b * 210 + 208, &d, 2);
    }
    return w;
}

// KIND 0 = k_mmq6<BN, S>, 1 = k_mmq6u<BN, S>
template <int KIND, int BN, int S>
void run(const uint8_t* W, int rows, int K, int T, const int8_t* xq, const float* xd, const float* xsd, float* Y,
         int ldy, int nsplit) {
    const dim3 g((T + BN - 1) / BN, (rows + BM - 1) / BM, nsplit);
    if constexpr (KIND == 0) {
        static bool init = false;
        if (!init) {
            CK(cudaFuncSetAttribute(reinterpret_cast<const void*>(k_mmq6<BN, S, 1>),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)p6_smem_bytes<BN, S>()));
            init = true;
        }
        k_mmq6<BN, S, 1><<<g, NT, p6_smem_bytes<BN, S>()>>>(W, xq, xd, xsd, Y, rows, K, T, ldy, nsplit);
    } else {
        static bool init = false;
        if (!init) {
            CK(cudaFuncSetAttribute(reinterpret_cast<const void*>(k_mmq6u<BN, S>),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)u6_smem_bytes<BN, S>()));
            init = true;
        }
        k_mmq6u<BN, S><<<g, NT, u6_smem_bytes<BN, S>()>>>(W, xq, xd, xsd, Y, rows, K, T, ldy, nsplit);
    }
    CK(cudaGetLastError());
}

struct Dev {
    uint8_t* W = nullptr;
    int8_t* xq = nullptr;
    float *xd = nullptr, *xsd = nullptr, *Y0 = nullptr, *Y1 = nullptr;
    size_t ybytes = 0;
};

static Dev setup(int rows, int K, int T, std::mt19937& rng, int maxsplit = 16) {
    Dev d;
    auto hw = make_q6k(rows, K, rng);
    CK(cudaMalloc(&d.W, hw.size()));
    CK(cudaMemcpy(d.W, hw.data(), hw.size(), cudaMemcpyHostToDevice));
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
    d.ybytes = static_cast<size_t>(maxsplit) * T * (rows + 3) * 4;
    CK(cudaMalloc(&d.Y0, d.ybytes));
    CK(cudaMalloc(&d.Y1, d.ybytes));
    return d;
}
static void release(Dev& d) {
    cudaFree(d.W);
    cudaFree(d.xq);
    cudaFree(d.xd);
    cudaFree(d.xsd);
    cudaFree(d.Y0);
    cudaFree(d.Y1);
}

static bool same(const Dev& d) {
    std::vector<uint8_t> a(d.ybytes), b(d.ybytes);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(a.data(), d.Y0, d.ybytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d.Y1, d.ybytes, cudaMemcpyDeviceToHost));
    return std::memcmp(a.data(), b.data(), d.ybytes) == 0;
}

template <int BN, int S, int OBN>
static int check(std::mt19937& rng) {
    int fails = 0, n = 0;
    const int Ts[] = {1, 7, 31, 63, 64, 65, 127, 128, 129, 200, 300};
    struct Sh {
        int rows, K, nsplit;
    };
    // nsplit 16 on K 6144: 3 stages per split, so splits start on odd halves and odd super-blocks
    const Sh shapes[] = {{128, 2048, 1}, {200, 2048, 1}, {72, 2048, 2}, {256, 4096, 4},
                         {136, 2048, 4}, {1024, 4096, 1}, {96, 6144, 16}, {130, 12288, 3}};
    for (const Sh& sh : shapes) {
        for (int T : Ts) {
            Dev d = setup(sh.rows, sh.K, T, rng);
            CK(cudaMemset(d.Y0, 0x7f, d.ybytes));
            CK(cudaMemset(d.Y1, 0x7f, d.ybytes));
            const int ldy = sh.nsplit > 1 ? sh.rows : sh.rows + 3;
            run<0, OBN, 2>(d.W, sh.rows, sh.K, T, d.xq, d.xd, d.xsd, d.Y0, ldy, sh.nsplit);
            run<1, BN, S>(d.W, sh.rows, sh.K, T, d.xq, d.xd, d.xsd, d.Y1, ldy, sh.nsplit);
            ++n;
            if (!same(d)) {
                std::printf("MISMATCH BN %d S %d rows %d K %d T %d nsplit %d\n", BN, S, sh.rows, sh.K, T,
                            sh.nsplit);
                ++fails;
            }
            release(d);
        }
    }
    std::printf("check k_mmq6u<%d,%d> vs k_mmq6<%d,2>: %d cases, %d failures\n", BN, S, OBN, n, fails);
    return fails;
}

int main() {
    std::mt19937 rng(11);
    int fails = 0;
    fails += check<128, 2, 128>(rng);
    fails += check<64, 3, 64>(rng);
    fails += check<64, 2, 64>(rng);
    fails += check<64, 4, 64>(rng);
    fails += check<32, 3, 64>(rng);  // the tiles of mmq_pick (tunable 5)
    fails += check<96, 2, 64>(rng);
    std::printf(fails ? "FAILED: %d mismatches\n" : "OK: 0 mismatches\n", fails);
    return fails ? 1 : 0;
}
