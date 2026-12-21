// GPU vs scalar CPU reference parity harness for the qwen4exp CUDA kernels
// (native/engines/qwen4exp/qwen4exp_kernels.cuh vs native/core/ref/qwen4exp_ref.cpp):
//   1. Hyper-connection mix (k_hc_norm, k_hc_lo_inject, k_hc_finish) & combine (k_hc_combine)
//   2. PLE injection (k_ple_gate_nv, k_ple_conv_add) over 12 sequential tokens (dilation 3) + chunk bit-equality
//   3. GDN (k_gdn_conv, k_gdn_delta with [beta|alpha], k_gdn_gated_norm with sigmoid(z)) + chunk bit-equality
//   4. MoE router (k_moe_router with forced ties) & combine + shared gate (k_moe_combine_shared)
//   5. QSA indexer (k_idx_store_raw, k_idx_pool_blocks, k_idx_q_prep, k_idx_score, k_idx_topk with forced ties)
//      and unified dense/sparse GQA-8 attention (k_qsa_attn) at sequence lengths 2050, 2051, 2052, 2053, 3000.
//
// Build & run on a CUDA 12.8+ machine (sm_80+):
//   nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda -I native/core/ref -I native/engines/qwen4exp \
//        -o check_ops native/tools/qwen4exp_check/check_ops.cu native/core/ref/qwen4exp_ref.cpp && ./check_ops

#include "qwen4exp_kernels.cuh"
#include "qwen4exp_ref.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

namespace {

using namespace akd::q4;

long g_fail = 0;

template <typename T>
T* to_dev(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T) + 16));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
T* alloc_dev(size_t n) {
    T* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(T) + 16));
    CK(cudaMemset(d, 0, n * sizeof(T)));
    return d;
}

template <typename T>
std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> rand_vec(std::mt19937& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void check_near(const char* name, const std::vector<float>& got, const std::vector<float>& want, float atol,
                float rtol) {
    if (got.size() != want.size()) {
        std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", name, got.size(), want.size());
        ++g_fail;
        return;
    }
    long bad = 0;
    float max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float err = std::fabs(got[i] - want[i]);
        const float lim = atol + rtol * std::fabs(want[i]);
        if (err > max_err) max_err = err;
        if (std::isnan(got[i]) || err > lim) {
            if (bad < 4) {
                std::fprintf(stderr, "  %s[%zu]: got %.9g want %.9g (err %.3g > %.3g)\n", name, i, got[i], want[i],
                             err, lim);
            }
            ++bad;
        }
    }
    std::printf("%-42s %7zu vals  max_err=%.3e  mismatches=%ld\n", name, got.size(), max_err, bad);
    g_fail += bad;
}

template <typename T>
void check_bits(const char* name, const std::vector<T>& got, const std::vector<T>& want) {
    long bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0) {
            if (bad < 4) {
                std::fprintf(stderr, "  %s[%zu]: got %.9g want %.9g\n", name, i, static_cast<double>(got[i]),
                             static_cast<double>(want[i]));
            }
            ++bad;
        }
    }
    std::printf("%-42s %7zu vals  bit_mismatches=%ld\n", name, got.size(), bad);
    g_fail += bad;
}

void test_hc(std::mt19937& rng) {
    const int T = 7;
    const float eps = 1e-6f;
    auto R = rand_vec(rng, T * kDFlat);
    auto norm_w = rand_vec(rng, kDFlat, 0.5f, 1.5f);
    auto y_raw = rand_vec(rng, T * (kLowRank + kHc));
    auto g = rand_vec(rng, T * kDFlat);
    auto blk_out = rand_vec(rng, T * kD);

    std::vector<float> ref_xn(T * kDFlat), ref_lo(T * kLowRank), ref_inj(T * kHc), ref_cur(T * kD);
    std::vector<float> ref_R = R;
    for (int c = 0; c < T; ++c) {
        akd::ref::hc_mix_norm(R.data() + c * kDFlat, norm_w.data(), ref_xn.data() + c * kDFlat, kD, kHc, eps);
        akd::ref::hc_mix_lo_inject(y_raw.data() + c * (kLowRank + kHc), ref_lo.data() + c * kLowRank,
                                   ref_inj.data() + c * kHc, kHc, kLowRank, true);
        akd::ref::hc_mix_finish(ref_xn.data() + c * kDFlat, g.data() + c * kDFlat, ref_cur.data() + c * kD, kD, kHc);
        akd::ref::hc_combine(ref_R.data() + c * kDFlat, blk_out.data() + c * kD, ref_inj.data() + c * kHc, kD, kHc);
    }

    float* d_R = to_dev(R);
    float* d_nw = to_dev(norm_w);
    float* d_y = to_dev(y_raw);
    float* d_g = to_dev(g);
    float* d_bo = to_dev(blk_out);
    float* d_xn = alloc_dev<float>(T * kDFlat);
    float* d_lo = alloc_dev<float>(T * kLowRank);
    float* d_inj = alloc_dev<float>(T * kHc);
    float* d_cur = alloc_dev<float>(T * kD);

    k_hc_norm<<<dim3(kHc, T), 256>>>(d_R, d_nw, d_xn, kD, kHc, eps);
    k_hc_lo_inject<<<T, 256>>>(d_y, kLowRank + kHc, d_lo, d_inj, kHc, kLowRank);
    k_hc_finish<<<dim3((kD + 255) / 256, T), 256>>>(d_xn, d_g, d_cur, kD, kHc);
    k_hc_combine<<<dim3((kD + 255) / 256, T), 256>>>(d_R, d_bo, d_inj, kD, kHc);
    CK(cudaDeviceSynchronize());

    check_near("hc_norm vs ref", to_host(d_xn, T * kDFlat), ref_xn, 1e-5f, 1e-5f);
    check_near("hc_lo vs ref", to_host(d_lo, T * kLowRank), ref_lo, 1e-6f, 1e-6f);
    check_near("hc_inject vs ref", to_host(d_inj, T * kHc), ref_inj, 1e-6f, 1e-6f);
    check_near("hc_finish vs ref", to_host(d_cur, T * kD), ref_cur, 1e-5f, 1e-5f);
    check_near("hc_combine vs ref", to_host(d_R, T * kDFlat), ref_R, 1e-5f, 1e-5f);

    cudaFree(d_R);
    cudaFree(d_nw);
    cudaFree(d_y);
    cudaFree(d_g);
    cudaFree(d_bo);
    cudaFree(d_xn);
    cudaFree(d_lo);
    cudaFree(d_inj);
    cudaFree(d_cur);
}

void test_ple(std::mt19937& rng) {
    const int T = 12;
    const float eps = 1e-6f;
    auto R0 = rand_vec(rng, T * kDFlat);
    auto key = rand_vec(rng, T * kDFlat);
    auto val = rand_vec(rng, T * kD);
    auto nk = rand_vec(rng, kDFlat, 0.5f, 1.5f);
    auto nq = rand_vec(rng, kDFlat, 0.5f, 1.5f);
    auto nc = rand_vec(rng, kDFlat, 0.5f, 1.5f);
    auto cw = rand_vec(rng, kDFlat * 4, -0.5f, 0.5f);

    // CPU reference across 12 tokens
    std::vector<float> ref_R = R0;
    std::vector<float> ref_hist(kPleHist * kDFlat, 0.0f);
    for (int c = 0; c < T; ++c) {
        akd::ref::ple_inject_step(ref_R.data() + c * kDFlat, key.data() + c * kDFlat, val.data() + c * kD, nk.data(),
                                  nq.data(), nc.data(), cw.data(), ref_hist.data(), kD, kHc, eps);
    }

    // GPU batched T=12
    float* d_R = to_dev(R0);
    float* d_key = to_dev(key);
    float* d_val = to_dev(val);
    float* d_nk = to_dev(nk);
    float* d_nq = to_dev(nq);
    float* d_nc = to_dev(nc);
    float* d_cw = to_dev(cw);
    float* d_gv = alloc_dev<float>(T * kDFlat);
    float* d_nv = alloc_dev<float>(T * kDFlat);
    float* d_hist = alloc_dev<float>(kPleHist * kDFlat);

    k_ple_gate_nv<<<dim3(kHc, T), 256>>>(d_R, d_key, d_val, d_nk, d_nq, d_nc, d_gv, d_nv, kD, kHc, eps);
    k_ple_conv_add<<<(kDFlat + 255) / 256, 256>>>(d_R, d_gv, d_nv, d_cw, d_hist, kDFlat, T);
    CK(cudaDeviceSynchronize());
    auto gpu_batched = to_host(d_R, T * kDFlat);
    check_near("ple_inject (T=12) vs ref", gpu_batched, ref_R, 2e-5f, 2e-5f);

    // GPU step-by-step T=1 must be bit-identical to batched T=12
    CK(cudaMemcpy(d_R, R0.data(), R0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hist, 0, kPleHist * kDFlat * sizeof(float)));
    for (int c = 0; c < T; ++c) {
        k_ple_gate_nv<<<dim3(kHc, 1), 256>>>(d_R + c * kDFlat, d_key + c * kDFlat, d_val + c * kD, d_nk, d_nq, d_nc,
                                             d_gv, d_nv, kD, kHc, eps);
        k_ple_conv_add<<<(kDFlat + 255) / 256, 256>>>(d_R + c * kDFlat, d_gv, d_nv, d_cw, d_hist, kDFlat, 1);
    }
    CK(cudaDeviceSynchronize());
    check_bits("ple_inject T=1 vs T=12 bits", to_host(d_R, T * kDFlat), gpu_batched);

    cudaFree(d_R);
    cudaFree(d_key);
    cudaFree(d_val);
    cudaFree(d_nk);
    cudaFree(d_nq);
    cudaFree(d_nc);
    cudaFree(d_cw);
    cudaFree(d_gv);
    cudaFree(d_nv);
    cudaFree(d_hist);
}

void test_gdn(std::mt19937& rng) {
    const int T = 10;
    const float eps = 1e-6f;
    const int qkvz_stride = kGdnConvC + kGdnZ;
    auto qkvz = rand_vec(rng, T * qkvz_stride, -0.5f, 0.5f);
    auto ba = rand_vec(rng, T * 2 * kGdnHv, -1.0f, 1.0f);
    auto cw = rand_vec(rng, kGdnConvC * 4, -0.5f, 0.5f);
    auto dt_bias = rand_vec(rng, kGdnHv, -0.5f, 0.5f);
    auto ssm_a = rand_vec(rng, kGdnHv, -1.0f, -0.05f);
    auto ssm_norm = rand_vec(rng, kGdnDk, 0.5f, 1.5f);

    std::vector<float> ref_conv_st(3 * kGdnConvC, 0.0f);
    std::vector<float> ref_ssm_st(static_cast<size_t>(kGdnHv) * kGdnDk * kGdnDk, 0.0f);
    std::vector<float> ref_y(T * kGdnZ, 0.0f);
    for (int c = 0; c < T; ++c) {
        akd::ref::gdn_step(qkvz.data() + c * qkvz_stride, ba.data() + c * 2 * kGdnHv, cw.data(), ref_conv_st.data(),
                           dt_bias.data(), ssm_a.data(), ssm_norm.data(), ref_ssm_st.data(), ref_y.data() + c * kGdnZ,
                           kGdnHk, kGdnHv, kGdnDk, eps);
    }

    float* d_qkvz = to_dev(qkvz);
    float* d_ba = to_dev(ba);
    float* d_cw = to_dev(cw);
    float* d_dt = to_dev(dt_bias);
    float* d_sa = to_dev(ssm_a);
    float* d_sn = to_dev(ssm_norm);
    float* d_cst = alloc_dev<float>(3 * kGdnConvC);
    float* d_sst = alloc_dev<float>(static_cast<size_t>(kGdnHv) * kGdnDk * kGdnDk);
    float* d_conv = alloc_dev<float>(T * kGdnConvC);
    float* d_o = alloc_dev<float>(T * kGdnZ);
    float* d_y = alloc_dev<float>(T * kGdnZ);

    k_gdn_conv<<<(kGdnConvC + 255) / 256, 256>>>(d_qkvz, qkvz_stride, d_cst, d_cw, d_conv, kGdnConvC, T);
    k_gdn_delta<<<dim3(kGdnHv, kGdnDk / kGdnRows), 256>>>(d_conv, kGdnConvC, d_ba, d_dt, d_sa, d_sst, d_o, kGdnZ,
                                                          kGdnHk, kGdnHv, eps, T);
    k_gdn_gated_norm<<<dim3(kGdnHv, T), kGdnDk>>>(d_o, d_qkvz, qkvz_stride, kGdnConvC, d_sn, d_y, kGdnZ, eps);
    CK(cudaDeviceSynchronize());
    auto gpu_y = to_host(d_y, T * kGdnZ);
    check_near("gdn_step (T=10) vs ref", gpu_y, ref_y, 2e-5f, 2e-5f);

    // Step-by-step T=1 vs T=10 bit-equality
    CK(cudaMemset(d_cst, 0, 3 * kGdnConvC * sizeof(float)));
    CK(cudaMemset(d_sst, 0, static_cast<size_t>(kGdnHv) * kGdnDk * kGdnDk * sizeof(float)));
    for (int c = 0; c < T; ++c) {
        k_gdn_conv<<<(kGdnConvC + 255) / 256, 256>>>(d_qkvz + c * qkvz_stride, qkvz_stride, d_cst, d_cw, d_conv,
                                                     kGdnConvC, 1);
        k_gdn_delta<<<dim3(kGdnHv, kGdnDk / kGdnRows), 256>>>(d_conv, kGdnConvC, d_ba + c * 2 * kGdnHv, d_dt, d_sa,
                                                              d_sst, d_o, kGdnZ, kGdnHk, kGdnHv, eps, 1);
        k_gdn_gated_norm<<<dim3(kGdnHv, 1), kGdnDk>>>(d_o, d_qkvz + c * qkvz_stride, qkvz_stride, kGdnConvC, d_sn,
                                                      d_y + c * kGdnZ, kGdnZ, eps);
    }
    CK(cudaDeviceSynchronize());
    check_bits("gdn_step T=1 vs T=10 bits", to_host(d_y, T * kGdnZ), gpu_y);

    cudaFree(d_qkvz);
    cudaFree(d_ba);
    cudaFree(d_cw);
    cudaFree(d_dt);
    cudaFree(d_sa);
    cudaFree(d_sn);
    cudaFree(d_cst);
    cudaFree(d_sst);
    cudaFree(d_conv);
    cudaFree(d_o);
    cudaFree(d_y);
}

void test_moe(std::mt19937& rng) {
    const int T = 4;
    auto logits = rand_vec(rng, T * kMoeExperts, -3.0f, 3.0f);
    // Inject forced ties into column 0 and column 1
    for (int e = 0; e < kMoeExperts; ++e) logits[e] = -4.0f;
    logits[200] = 2.5f;
    logits[15] = 2.5f;
    logits[4] = 2.5f;
    logits[180] = 1.0f;
    logits[77] = 1.0f;
    logits[2] = 1.0f;
    logits[99] = 0.25f;
    logits[0] = 0.25f;
    logits[1] = 0.25f;

    std::vector<int32_t> ref_ids(T * kMoeTopK);
    std::vector<float> ref_w(T * kMoeTopK);
    for (int c = 0; c < T; ++c) {
        akd::ref::moe_route(logits.data() + c * kMoeExperts, kMoeExperts, kMoeTopK, ref_ids.data() + c * kMoeTopK,
                            ref_w.data() + c * kMoeTopK);
    }

    float* d_logits = to_dev(logits);
    int32_t* d_ids = alloc_dev<int32_t>(T * kMoeTopK);
    float* d_w = alloc_dev<float>(T * kMoeTopK);
    k_moe_router<<<T, kMoeExperts>>>(d_logits, d_ids, d_w);
    CK(cudaDeviceSynchronize());

    check_bits("moe_router ids (with forced ties)", to_host(d_ids, T * kMoeTopK), ref_ids);
    check_near("moe_router weights vs ref", to_host(d_w, T * kMoeTopK), ref_w, 1e-6f, 1e-6f);

    // Combine + shared gate
    auto slot_out = rand_vec(rng, T * kMoeTopK * kD);
    auto sh_out = rand_vec(rng, T * kD);
    auto sh_logit = rand_vec(rng, T, -2.0f, 2.0f);
    std::vector<float> ref_out(T * kD);
    for (int c = 0; c < T; ++c) {
        akd::ref::moe_combine_with_shared(slot_out.data() + c * kMoeTopK * kD, ref_w.data() + c * kMoeTopK, kMoeTopK,
                                          sh_out.data() + c * kD, sh_logit[c], ref_out.data() + c * kD, kD);
    }
    float* d_so = to_dev(slot_out);
    float* d_sh = to_dev(sh_out);
    float* d_sl = to_dev(sh_logit);
    float* d_out = alloc_dev<float>(T * kD);
    k_moe_combine_shared<<<dim3((kD + 255) / 256, T), 256>>>(d_so, d_w, d_sh, d_sl, d_out, 0, kD);
    CK(cudaDeviceSynchronize());
    check_near("moe_combine_shared vs ref", to_host(d_out, T * kD), ref_out, 1e-5f, 1e-5f);

    cudaFree(d_logits);
    cudaFree(d_ids);
    cudaFree(d_w);
    cudaFree(d_so);
    cudaFree(d_sh);
    cudaFree(d_sl);
    cudaFree(d_out);
}

void test_qsa_indexer_and_attn(std::mt19937& rng) {
    const int max_seq = 3000;
    const int max_pools = max_seq / kIdxPoolSize;
    const float eps = 1e-6f;
    const float theta = 1e7f;

    auto ik_raw_all = rand_vec(rng, max_seq * kIdxDim, -1.0f, 1.0f);
    auto idx_kn = rand_vec(rng, kIdxDim, 0.5f, 1.5f);
    auto idx_qn = rand_vec(rng, kIdxDim, 0.5f, 1.5f);

    // 1. Store raw keys as fp16 + pool all 750 blocks
    float* d_ik_raw = to_dev(ik_raw_all);
    __half* d_raw_k = alloc_dev<__half>(max_seq * kIdxDim);
    __half* d_pool_k = alloc_dev<__half>(max_pools * kIdxDim);
    float* d_ikn = to_dev(idx_kn);
    float* d_iqn = to_dev(idx_qn);

    k_idx_store_raw<<<max_seq, kIdxDim>>>(d_ik_raw, d_raw_k, 0, max_seq);
    k_idx_pool_blocks<<<max_pools, kIdxDim>>>(d_raw_k, d_ikn, d_pool_k, 0, eps, theta, kIdxRot);
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> ref_raw_k(max_seq * kIdxDim);
    for (size_t i = 0; i < ref_raw_k.size(); ++i) ref_raw_k[i] = akd::ref::f32_to_f16_bits(ik_raw_all[i]);
    std::vector<uint16_t> ref_pool_k(max_pools * kIdxDim);
    for (int b = 0; b < max_pools; ++b) {
        akd::ref::qsa_pool_key(ref_raw_k.data() + static_cast<size_t>(b * 4) * kIdxDim, idx_kn.data(), b, kIdxDim,
                               kIdxRot, theta, eps, ref_pool_k.data() + static_cast<size_t>(b) * kIdxDim);
    }
    auto gpu_pool_h = to_host(reinterpret_cast<uint16_t*>(d_pool_k), max_pools * kIdxDim);
    std::vector<float> gpu_pool_f(gpu_pool_h.size()), ref_pool_f(ref_pool_k.size());
    for (size_t i = 0; i < gpu_pool_h.size(); ++i) {
        gpu_pool_f[i] = akd::ref::f16_bits_to_f32(gpu_pool_h[i]);
        ref_pool_f[i] = akd::ref::f16_bits_to_f32(ref_pool_k[i]);
    }
    check_near("qsa_pool_key (750 blocks) vs ref", gpu_pool_f, ref_pool_f, 2e-3f, 2e-3f);

    // 2. Test forced ties in k_idx_topk at n_pool = 750
    std::vector<float> tie_scores(max_pools, 0.0f);
    tie_scores[749] = 3.0f;
    tie_scores[100] = 3.0f;
    tie_scores[12] = 5.0f;
    tie_scores[600] = 1.0f;
    tie_scores[5] = 1.0f;
    std::vector<int32_t> ref_tie_ids(kIdxTopK);
    akd::ref::qsa_top_k_blocks(tie_scores.data(), max_pools, kIdxTopK, ref_tie_ids.data());

    float* d_scores = to_dev(tie_scores);
    int32_t* d_picked = alloc_dev<int32_t>(kIdxTopK);
    k_idx_topk<<<1, 256>>>(d_scores, max_pools, d_picked, max_seq - 1);
    CK(cudaDeviceSynchronize());
    check_bits("qsa_top_k_blocks forced ties vs ref", to_host(d_picked, kIdxTopK), ref_tie_ids);

    // 3. Test scoring + top-k + dense/sparse attention at seq lengths 2050, 2051, 2052, 2053, 3000
    std::vector<uint16_t> kc_h(static_cast<size_t>(max_seq) * kQsaHkv * kQsaHd);
    std::vector<uint16_t> vc_h(static_cast<size_t>(max_seq) * kQsaHkv * kQsaHd);
    {
        auto kf = rand_vec(rng, kc_h.size(), -0.5f, 0.5f);
        auto vf = rand_vec(rng, vc_h.size(), -0.5f, 0.5f);
        for (size_t i = 0; i < kc_h.size(); ++i) {
            kc_h[i] = akd::ref::f32_to_f16_bits(kf[i]);
            vc_h[i] = akd::ref::f32_to_f16_bits(vf[i]);
        }
    }
    __half* d_kc = reinterpret_cast<__half*>(to_dev(kc_h));
    __half* d_vc = reinterpret_cast<__half*>(to_dev(vc_h));
    float* d_iq_raw = alloc_dev<float>(kIdxHeads * kIdxDim);
    float* d_iq_norm = alloc_dev<float>(kIdxHeads * kIdxDim);
    float* d_q = alloc_dev<float>(kQsaHq * kQsaHd);
    float* d_qg = alloc_dev<float>(kQsaHq * 2 * kQsaHd);
    float* d_y = alloc_dev<float>(kQsaHq * kQsaHd);

    for (int seq : {2050, 2051, 2052, 2053, 3000}) {
        const int rank = seq - 1;
        const int n_pool = seq / kIdxPoolSize;
        auto q_h = rand_vec(rng, kQsaHq * kQsaHd, -0.5f, 0.5f);
        auto gate_h = rand_vec(rng, kQsaHq * kQsaHd, -1.0f, 1.0f);
        std::vector<float> qg_h(kQsaHq * 2 * kQsaHd, 0.0f);
        for (int h = 0; h < kQsaHq; ++h) {
            std::memcpy(qg_h.data() + h * 512, q_h.data() + h * 256, 256 * sizeof(float));
            std::memcpy(qg_h.data() + h * 512 + 256, gate_h.data() + h * 256, 256 * sizeof(float));
        }
        auto iq_raw = rand_vec(rng, kIdxHeads * kIdxDim, -0.5f, 0.5f);

        CK(cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qg, qg_h.data(), qg_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_iq_raw, iq_raw.data(), iq_raw.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int32_t> ref_picked(kIdxTopK, 0);
        const int32_t* d_picked_arg = nullptr;
        if (n_pool > kIdxTopK) {
            // GPU indexer query prep + score + top-k
            k_idx_q_prep<<<dim3(kIdxHeads, 1), kIdxDim>>>(d_iq_raw, d_iqn, d_iq_norm, 0, rank, eps, theta, kIdxRot);
            k_idx_score<<<dim3((n_pool + 7) / 8, 1), 256>>>(d_iq_norm, d_pool_k, d_scores, max_pools, rank, 1);
            k_idx_topk<<<1, 256>>>(d_scores, max_pools, d_picked, rank);
            CK(cudaDeviceSynchronize());
            d_picked_arg = d_picked;

            // CPU indexer query prep + score (using GPU's fp16 pool keys to isolate score/topk/attn parity)
            std::vector<float> ref_iq(kIdxHeads * kIdxDim);
            for (int h = 0; h < kIdxHeads; ++h) {
                akd::ref::rmsnorm(iq_raw.data() + h * kIdxDim, idx_qn.data(), ref_iq.data() + h * kIdxDim, kIdxDim,
                                  eps);
                akd::ref::qsa_rope_neox(ref_iq.data() + h * kIdxDim, kIdxDim, kIdxRot, rank, theta);
            }
            std::vector<float> ref_sc(n_pool);
            akd::ref::qsa_indexer_scores(ref_iq.data(), gpu_pool_h.data(), n_pool, kIdxHeads, kIdxDim, ref_sc.data());
            auto gpu_sc = to_host(d_scores, n_pool);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "qsa_indexer_scores seq=%d vs ref", seq);
            check_near(lbl, gpu_sc, ref_sc, 1e-5f, 1e-5f);
            akd::ref::qsa_top_k_blocks(gpu_sc.data(), n_pool, kIdxTopK, ref_picked.data());
            std::snprintf(lbl, sizeof(lbl), "qsa_topk seq=%d vs ref", seq);
            check_bits(lbl, to_host(d_picked, kIdxTopK), ref_picked);
        }

        k_qsa_attn<<<dim3(kQsaHq, 1), 256>>>(d_q, d_qg, d_kc, d_vc, d_picked_arg, 0, d_y, rank, kQsaHq, kQsaHkv,
                                             max_seq);
        CK(cudaDeviceSynchronize());

        std::vector<float> ref_y(kQsaHq * kQsaHd);
        akd::ref::qsa_attn_step(q_h.data(), gate_h.data(), kc_h.data(), vc_h.data(), rank, kQsaHq, kQsaHkv, kQsaHd,
                                kIdxPoolSize, kIdxTopK, ref_picked.data(), kIdxTopK, ref_y.data());
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "qsa_attn seq=%d (%s) vs ref", seq, n_pool > kIdxTopK ? "sparse" : "dense");
        check_near(lbl, to_host(d_y, kQsaHq * kQsaHd), ref_y, 2e-5f, 2e-5f);
    }

    cudaFree(d_ik_raw);
    cudaFree(d_raw_k);
    cudaFree(d_pool_k);
    cudaFree(d_ikn);
    cudaFree(d_iqn);
    cudaFree(d_scores);
    cudaFree(d_picked);
    cudaFree(d_kc);
    cudaFree(d_vc);
    cudaFree(d_iq_raw);
    cudaFree(d_iq_norm);
    cudaFree(d_q);
    cudaFree(d_qg);
    cudaFree(d_y);
}

}  // namespace

int main() {
    std::mt19937 rng(0x51454e34u);
    test_hc(rng);
    test_ple(rng);
    test_gdn(rng);
    test_moe(rng);
    test_qsa_indexer_and_attn(rng);
    if (g_fail) {
        std::fprintf(stderr, "FAILED: %ld mismatches\n", g_fail);
        return 1;
    }
    std::printf("OK: 0 mismatches\n");
    return 0;
}
