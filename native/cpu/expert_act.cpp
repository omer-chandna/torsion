// The routed experts' activation: the portable version, and the choice of a version. native/tools/qwen4exp_check links
// this file alone (without TORSION_CPU_X86) and compares it with the GPU.

// The bits are defined operation by operation. An older MSVC contracts a * b + c into an FMA under /fp:precise.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "core/expert_act.h"

#include "cpu/expert_kernels.h"
#include "torsion/cpu.h"

namespace torsion::cpu {
namespace scalar {

void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n) {
    for (int b = 0; b < n / 32; ++b, gate += 32, up += 32, q += 32) {
        float v[32];
        for (int i = 0; i < 32; ++i) v[i] = expert::expert_swiglu(gate[i], up[i]);
        expert::expert_quant_block(v, q, d + b);
    }
}

}  // namespace scalar

void expert_swiglu_quant(Isa isa, const float* gate, const float* up, int8_t* q, float* d, int n) {
    switch (isa) {
#if defined(TORSION_CPU_X86)
        case Isa::Avx512: return avx512::expert_swiglu_quant(gate, up, q, d, n);
        case Isa::Avx2: return avx2::expert_swiglu_quant(gate, up, q, d, n);
#endif
        default: return scalar::expert_swiglu_quant(gate, up, q, d, n);
    }
}

}  // namespace torsion::cpu

extern "C" float torsion_cpu_expert_silu(float x) { return torsion::expert::expert_silu(x); }
