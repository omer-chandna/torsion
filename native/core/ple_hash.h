#pragma once

// Host-side PLE n-gram row hash (facts §3.6, docs/specs/2026-12-18-qwen4exp-facts.md).
// Shared by the qwen4exp CUDA engine, the CPU reference / harness, and the Rust cross-check test against
// bench/ple_hash_ref.py.

#include <cstdint>

namespace torsion {

struct PleHashParams {
    int32_t eos_token_id = 248044;
    uint64_t multipliers[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    uint64_t head_offsets[16] = {
        0ull,         10000019ull,  20000098ull,  30000201ull, 40000322ull,  50000461ull,
        60000602ull,  70000771ull,  80000960ull,  90001183ull, 100001412ull, 110001659ull,
        120001912ull, 130002173ull, 140002444ull, 150002747ull,
    };
    uint64_t head_vocab_sizes[16] = {
        10000019ull, 10000079ull, 10000103ull, 10000121ull, 10000139ull, 10000141ull,
        10000169ull, 10000189ull, 10000223ull, 10000229ull, 10000247ull, 10000253ull,
        10000261ull, 10000271ull, 10000303ull, 10000339ull,
    };
};

// Computes the 16 row indices for a token c0 with predecessors c1 (one back, or < 0 before sequence start) and
// c2 (two back, or < 0). An eos_token_id in c1/c2 cuts everything at or before it; c0 itself never cuts.
inline void ple_rows_for(const PleHashParams& p, int32_t c0, int32_t c1, int32_t c2, int32_t out[16]) {
    const int64_t eos = p.eos_token_id;
    int64_t ctx[3];
    ctx[0] = c0;
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        const int32_t t = cut ? -1 : (s == 1 ? c1 : c2);
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * p.multipliers[0];
        for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * p.multipliers[j];
        const int base = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            const int h = base + g;
            out[h] = static_cast<int32_t>(mixed % p.head_vocab_sizes[h] + p.head_offsets[h]);
        }
    }
}

inline void ple_rows(const PleHashParams& p, const int32_t* tokens, int32_t rank, int32_t out[16]) {
    const int32_t c0 = tokens[rank];
    const int32_t c1 = rank >= 1 ? tokens[rank - 1] : -1;
    const int32_t c2 = rank >= 2 ? tokens[rank - 2] : -1;
    ple_rows_for(p, c0, c1, c2, out);
}

}  // namespace torsion
