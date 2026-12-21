#include "ple_hash.h"

#include <cstdint>
#include <cstring>

extern "C" void torsion_qwen4exp_ple_rows(const int32_t* tokens, int32_t rank, int32_t eos_token_id,
                                          const uint64_t multipliers[3], const uint64_t head_offsets[16],
                                          const uint64_t head_vocab_sizes[16], int32_t out[16]) {
    torsion::PleHashParams p;
    p.eos_token_id = eos_token_id;
    if (multipliers) std::memcpy(p.multipliers, multipliers, sizeof(p.multipliers));
    if (head_offsets) std::memcpy(p.head_offsets, head_offsets, sizeof(p.head_offsets));
    if (head_vocab_sizes) std::memcpy(p.head_vocab_sizes, head_vocab_sizes, sizeof(p.head_vocab_sizes));
    torsion::ple_rows(p, tokens, rank, out);
}
