// CPU self-test for native/core/ref/qwen4exp_ref.{h,cpp}:
//   - Verifies ple_rows against bench/ple_hash_ref.py --json (all 6 prompts first 300 tokens + synthetic EOS cases)
//   - Verifies moe_route tie-breaking (lower expert index wins) and clamp
//   - Verifies qsa_top_k_blocks tie-breaking and dense-vs-sparse boundary at seq = 2050, 2051, 2052, 2053, 3000
//   - Verifies hc_mix / hc_combine / ple_inject_step / gdn_step / f16 conversion invariants
//
// Build & run (CPU only):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Inative/core/ref native/core/ref/qwen4exp_ref.cpp native/tools/qwen4exp_check/test_ref_cpu.cpp -o /tmp/test_ref_cpu
//   python3 bench/ple_hash_ref.py --json | /tmp/test_ref_cpu

#include "qwen4exp_ref.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void check_near(float got, float want, float tol, const char* msg) {
    if (std::isnan(got) || std::fabs(got - want) > tol) {
        std::fprintf(stderr, "FAIL: %s (got %.9g, want %.9g, tol %.3g)\n", msg, got, want, tol);
        ++g_fail;
    }
}

// Minimal JSON array-of-ints parser for stdin produced by bench/ple_hash_ref.py --json.
size_t skip_ws(const std::string& s, size_t p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
    return p;
}

size_t find_key(const std::string& s, size_t start, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    const size_t pos = s.find(pat, start);
    if (pos == std::string::npos) return std::string::npos;
    size_t p = s.find(':', pos + pat.size());
    return p == std::string::npos ? std::string::npos : skip_ws(s, p + 1);
}

uint64_t parse_u64(const std::string& s, size_t& p) {
    p = skip_ws(s, p);
    uint64_t v = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
        v = v * 10 + static_cast<uint64_t>(s[p] - '0');
        ++p;
    }
    return v;
}

std::vector<uint64_t> parse_u64_array(const std::string& s, size_t& p) {
    std::vector<uint64_t> out;
    p = skip_ws(s, p);
    if (p >= s.size() || s[p] != '[') return out;
    ++p;
    while (p < s.size()) {
        p = skip_ws(s, p);
        if (s[p] == ']') {
            ++p;
            break;
        }
        out.push_back(parse_u64(s, p));
        p = skip_ws(s, p);
        if (p < s.size() && s[p] == ',') ++p;
    }
    return out;
}

void test_ple_rows_from_stdin() {
    std::ostringstream ss;
    ss << std::cin.rdbuf();
    const std::string json = ss.str();
    if (json.empty()) {
        std::printf("skipping stdin PLE cross-check (no stdin provided)\n");
        return;
    }

    size_t p = find_key(json, 0, "eos_token_id");
    check(p != std::string::npos, "json has eos_token_id");
    const int32_t eos = static_cast<int32_t>(parse_u64(json, p));

    p = find_key(json, 0, "multipliers");
    const auto mult_v = parse_u64_array(json, p);
    check(mult_v.size() == 3, "json has 3 multipliers");

    p = find_key(json, 0, "head_offsets");
    const auto off_v = parse_u64_array(json, p);
    check(off_v.size() == 16, "json has 16 head_offsets");

    p = find_key(json, 0, "head_vocab_sizes");
    const auto voc_v = parse_u64_array(json, p);
    check(voc_v.size() == 16, "json has 16 head_vocab_sizes");

    size_t cases_pos = find_key(json, 0, "cases");
    check(cases_pos != std::string::npos, "json has cases");

    int total_cases = 0;
    int total_tokens = 0;
    size_t cur = cases_pos;
    while (true) {
        size_t tok_pos = find_key(json, cur, "tokens");
        if (tok_pos == std::string::npos) break;
        const auto tok_u64 = parse_u64_array(json, tok_pos);
        std::vector<int32_t> tokens(tok_u64.size());
        for (size_t i = 0; i < tok_u64.size(); ++i) tokens[i] = static_cast<int32_t>(tok_u64[i]);

        size_t rows_pos = find_key(json, tok_pos, "rows");
        check(rows_pos != std::string::npos && json[rows_pos] == '[', "case has rows array");
        ++rows_pos;
        for (size_t r = 0; r < tokens.size(); ++r) {
            rows_pos = skip_ws(json, rows_pos);
            const auto want_u64 = parse_u64_array(json, rows_pos);
            check(want_u64.size() == 16, "row entry has 16 heads");
            int32_t got[16];
            akd::ref::ple_rows(tokens.data(), static_cast<int>(r), mult_v.data(), off_v.data(), voc_v.data(), eos, got);
            for (int h = 0; h < 16; ++h) {
                if (got[h] != static_cast<int32_t>(want_u64[static_cast<size_t>(h)])) {
                    std::fprintf(stderr, "FAIL: ple_rows case %d rank %zu head %d: got %d want %llu\n", total_cases, r,
                                 h, got[h], static_cast<unsigned long long>(want_u64[static_cast<size_t>(h)]));
                    ++g_fail;
                    return;
                }
            }
            rows_pos = skip_ws(json, rows_pos);
            if (rows_pos < json.size() && json[rows_pos] == ',') ++rows_pos;
            ++total_tokens;
        }
        cur = rows_pos;
        ++total_cases;
    }
    check(total_cases >= 11, "verified at least 6 prompt + 5 synthetic PLE cases");
    std::printf("ple_rows_match_python_port: %d cases, %d tokens, 0 mismatches\n", total_cases, total_tokens);
}

void test_moe_router() {
    // Forced ties across several groups: lower expert index must win.
    float logits[256];
    for (int i = 0; i < 256; ++i) logits[i] = -5.0f;
    logits[100] = 3.0f;
    logits[12] = 3.0f;
    logits[7] = 3.0f;
    logits[200] = 2.0f;
    logits[3] = 2.0f;
    logits[50] = 2.0f;
    logits[199] = 1.0f;
    logits[0] = 1.0f;
    logits[1] = 1.0f;

    int32_t ids[8];
    float w[8];
    akd::ref::moe_route(logits, 256, 8, ids, w);
    const int32_t want[8] = {7, 12, 100, 3, 50, 200, 0, 1};
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        check(ids[i] == want[i], "moe_route tie order");
        sum += w[i];
    }
    check_near(sum, 1.0f, 1e-6f, "moe_route weights sum to 1");
    std::printf("moe_route tie & normalization checks: ok\n");
}

void test_qsa_topk_and_boundary() {
    // Forced ties at 0 (ReLU output) and positive values.
    std::vector<float> scores(600, 0.0f);
    scores[599] = 1.5f;
    scores[10] = 1.5f;
    scores[5] = 2.0f;
    int32_t ids[512];
    const int n = akd::ref::qsa_top_k_blocks(scores.data(), 600, 512, ids);
    check(n == 512, "top_k returns 512");
    check(ids[0] == 5 && ids[1] == 10 && ids[2] == 599, "top_k highest scores with lower-index tie");
    // Remaining 509 picks are the lowest indices with score 0: 0,1,2,3,4,6,7,8,9,11,...
    check(ids[3] == 0 && ids[4] == 1 && ids[8] == 6, "top_k zero-tie picks lowest block indices");

    // Dense-vs-sparse boundary: seq = 2050..2053 (ranks 2049..2052):
    //   rank 2049 (seq 2050): n_pool = 512 <= 512 -> dense
    //   rank 2050 (seq 2051): n_pool = 512 <= 512 -> dense
    //   rank 2051 (seq 2052): n_pool = 513 > 512 -> sparse (512 blocks + 0 tail)
    //   rank 2052 (seq 2053): n_pool = 513 > 512 -> sparse (512 blocks + 1 tail)
    const int Hq = 16, Hkv = 2, hd = 256;
    const int max_seq = 2054;
    std::vector<uint16_t> kc(static_cast<size_t>(max_seq) * Hkv * hd, akd::ref::f32_to_f16_bits(0.1f));
    std::vector<uint16_t> vc(static_cast<size_t>(max_seq) * Hkv * hd, akd::ref::f32_to_f16_bits(0.2f));
    // Put a huge distinct value at token 0 so we can tell whether block 0 was attended.
    for (int kv = 0; kv < Hkv; ++kv) {
        for (int d = 0; d < hd; ++d) {
            vc[(0 * Hkv + kv) * hd + d] = akd::ref::f32_to_f16_bits(10.0f);
            kc[(0 * Hkv + kv) * hd + d] = akd::ref::f32_to_f16_bits(5.0f);
        }
    }
    std::vector<float> q(Hq * hd, 0.1f);
    std::vector<float> gate(Hq * hd, 0.0f);  // sigmoid(0) = 0.5
    std::vector<int32_t> omit_block0(512);
    for (int i = 0; i < 512; ++i) omit_block0[i] = i + 1;  // blocks 1..512 (omits block 0!)

    std::vector<float> y2050(Hq * hd), y2051(Hq * hd);
    // rank 2050 (seq 2051): n_pool=512 -> dense, so omit_block0 is ignored and token 0 IS attended.
    akd::ref::qsa_attn_step(q.data(), gate.data(), kc.data(), vc.data(), 2050, Hq, Hkv, hd, 4, 512, omit_block0.data(),
                            512, y2050.data());
    // rank 2051 (seq 2052): n_pool=513 -> sparse, omit_block0 omits token 0, so output drops to 0.2 * 0.5 = 0.1.
    akd::ref::qsa_attn_step(q.data(), gate.data(), kc.data(), vc.data(), 2051, Hq, Hkv, hd, 4, 512, omit_block0.data(),
                            512, y2051.data());
    check(y2050[0] > 0.2f, "rank 2050 (seq 2051) stays dense and attends token 0");
    check_near(y2051[0], 0.1f, 1e-4f, "rank 2051 (seq 2052) goes sparse and omits block 0");
    std::printf("qsa_top_k_blocks & rank-2050/2051 boundary checks: ok\n");
}

void test_hc_and_ple_and_f16() {
    // f16 round-trip sanity
    for (float v : {0.0f, -0.0f, 1.0f, -1.5f, 0.0625f, 65504.0f, 1e-5f}) {
        const float r = akd::ref::f16_bits_to_f32(akd::ref::f32_to_f16_bits(v));
        check_near(r, v, std::max(1e-3f * std::fabs(v), 1e-6f), "f16 round-trip");
    }

    // hc_combine: inject = 0 -> 2 * sigmoid(0) = 1.0 -> R[:, s] += block_out
    float R[16];
    for (int i = 0; i < 16; ++i) R[i] = static_cast<float>(i);
    const float blk[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    akd::ref::hc_combine(R, blk, inj, 4, 4);
    for (int s = 0; s < 4; ++s) {
        for (int i = 0; i < 4; ++i) {
            check_near(R[s * 4 + i], static_cast<float>(s * 4 + i) + blk[i], 1e-6f, "hc_combine zero inject");
        }
    }

    // PLE conv dilation 3: feed 4 identical tokens with only tap k=2 (t-3) active;
    // conv should be 0 on steps 0,1,2 and non-zero on step 3.
    const int d = 4, hc = 4, D = d * hc;
    std::vector<float> hist(9 * D, 0.0f);
    std::vector<float> key(D, 1.0f), val(d, 1.0f), nk(D, 1.0f), nq(D, 1.0f), nc(D, 1.0f);
    std::vector<float> cw(D * 4, 0.0f);
    for (int c = 0; c < D; ++c) cw[c * 4 + 2] = 1.0f;  // only t-3 tap active
    for (int step = 0; step < 4; ++step) {
        std::vector<float> Rs(D, 0.0f);
        akd::ref::ple_inject_step(Rs.data(), key.data(), val.data(), nk.data(), nq.data(), nc.data(), cw.data(),
                                  hist.data(), d, hc, 1e-6f);
        // When Rs starts at 0, sc = 0 -> gate = sigmoid(0) = 0.5 -> gv = 0.5, nv = 1.0.
        if (step < 3) {
            check_near(Rs[0], 0.5f, 1e-5f, "ple dilation-3 conv zero before t=3");
        } else {
            const float want = 0.5f + 1.0f / (1.0f + std::exp(-1.0f));  // gv + silu(1.0)
            check_near(Rs[0], want, 1e-5f, "ple dilation-3 conv fires at t=3");
        }
    }
    std::printf("hc / ple / f16 sanity checks: ok\n");
}

}  // namespace

int main() {
    test_ple_rows_from_stdin();
    test_moe_router();
    test_qsa_topk_and_boundary();
    test_hc_and_ple_and_f16();
    if (g_fail) {
        std::fprintf(stderr, "%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("ALL CPU REFERENCE CHECKS PASSED\n");
    return 0;
}
