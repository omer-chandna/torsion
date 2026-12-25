// Picks the version of the expert kernels for this CPU, and the C entry points of torsion/cpu.h
// (torsion_cpu_expert_silu is in expert_act.cpp).

// The bits are defined operation by operation. An older MSVC contracts a * b + c into an FMA under /fp:precise.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include <cstddef>
#include <vector>

#include "core/error.h"
#include "core/ref/quant_ref.h"
#include "cpu/expert_kernels.h"
#include "cuda/qtypes.h"
#include "torsion/cpu.h"

#if defined(TORSION_CPU_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace torsion::cpu {
namespace {

#if defined(TORSION_CPU_X86)

struct CpuidRegs {
    uint32_t eax, ebx, ecx, edx;
};

CpuidRegs cpuid(uint32_t leaf) {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), 0);
    return {static_cast<uint32_t>(r[0]), static_cast<uint32_t>(r[1]), static_cast<uint32_t>(r[2]),
            static_cast<uint32_t>(r[3])};
#else
    CpuidRegs r;
    __cpuid_count(leaf, 0, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

// XCR0: the register states the OS saves on a context switch. Only valid if CPUID reports OSXSAVE.
uint64_t xcr0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#endif
}

constexpr bool has_all(uint64_t value, uint64_t bits) { return (value & bits) == bits; }

Isa detect_isa() {
    if (cpuid(0).eax < 7) return Isa::Scalar;
    const uint32_t ecx1 = cpuid(1).ecx;
    const CpuidRegs leaf7 = cpuid(7);

    constexpr uint32_t kFma = 1u << 12, kOsxsave = 1u << 27, kAvx = 1u << 28, kF16c = 1u << 29;
    // The compilers may use BMI1 and BMI2 in code built for AVX2 (MSVC /arch:AVX2) and CD in code built for AVX-512
    // (/arch:AVX512); every CPU with the rest has them.
    constexpr uint32_t kBmi1 = 1u << 3, kAvx2 = 1u << 5, kBmi2 = 1u << 8;
    constexpr uint32_t k512F = 1u << 16, k512Dq = 1u << 17, k512Cd = 1u << 28, k512Bw = 1u << 30, k512Vl = 1u << 31;
    constexpr uint32_t k512Vnni = 1u << 11;                  // leaf 7 ecx
    constexpr uint64_t kXmmYmm = 0x06, kOpmaskZmm = 0xE0;    // XCR0

    if (!has_all(ecx1, kFma | kOsxsave | kAvx | kF16c)) return Isa::Scalar;
    if (!has_all(leaf7.ebx, kBmi1 | kAvx2 | kBmi2)) return Isa::Scalar;
    const uint64_t saved = xcr0();
    if (!has_all(saved, kXmmYmm)) return Isa::Scalar;
    if (!has_all(leaf7.ebx, k512F | k512Dq | k512Cd | k512Bw | k512Vl)) return Isa::Avx2;
    if (!has_all(leaf7.ecx, k512Vnni) || !has_all(saved, kOpmaskZmm)) return Isa::Avx2;
    return Isa::Avx512;
}

#else

Isa detect_isa() { return Isa::Scalar; }

#endif

}  // namespace

bool is_expert_format(int code) {
    return code == akd::kQtQ8_0 || code == akd::kQtQ4_K || code == akd::kQtQ5_K || code == akd::kQtQ6_K ||
           code == akd::kQtIQ4_XS;
}

Isa best_isa() {
    static const Isa isa = detect_isa();
    return isa;
}

void gemv(Isa isa, int code, const uint8_t* W, const ActBlock* acts, const int8_t* xq, const float* xd, float* y,
          int row0, int row1, int K) {
    switch (isa) {
#if defined(TORSION_CPU_X86)
        case Isa::Avx512: return avx512::gemv(code, W, acts, xq, xd, y, row0, row1, K);
        case Isa::Avx2: return avx2::gemv(code, W, acts, xq, xd, y, row0, row1, K);
#endif
        default: return scalar::gemv(code, W, acts, xq, xd, y, row0, row1, K);
    }
}

}  // namespace torsion::cpu

extern "C" int32_t torsion_cpu_best_isa(void) { return static_cast<int32_t>(torsion::cpu::best_isa()); }

extern "C" torsion_status torsion_cpu_gemv(int32_t isa, int32_t code, const uint8_t* w, const int8_t* xq,
                                           const float* xd, float* y, int32_t row0, int32_t row1, int32_t k) {
    using namespace torsion::cpu;
    return torsion_guard([&]() -> torsion_status {
        if (!w || !xq || !xd || !y) return torsion_fail(TORSION_ERR_INVALID, "null argument");
        if (!is_expert_format(code)) return torsion_fail(TORSION_ERR_INVALID, "weight format code %d", code);
        if (row0 < 0 || row1 < row0) return torsion_fail(TORSION_ERR_INVALID, "rows %d to %d", row0, row1);
        if (k <= 0 || k % 256 != 0) {
            return torsion_fail(TORSION_ERR_INVALID, "rows of %d values: need whole super-blocks of 256", k);
        }
        if (isa < -1 || isa > static_cast<int32_t>(Isa::Avx512)) {
            return torsion_fail(TORSION_ERR_INVALID, "instruction set %d", isa);
        }
        if (isa > static_cast<int32_t>(best_isa())) {
            return torsion_fail(TORSION_ERR_UNSUPPORTED, "this CPU or OS lacks instruction set %d", isa);
        }
        if (isa == -1) {
            const size_t row_bytes = akd::qt_bytes(code, static_cast<size_t>(k));
            for (int32_t r = row0; r < row1; ++r) {
                y[r] = akd::ref::qgemv_ll_dot(code, w + static_cast<size_t>(r) * row_bytes, xq, xd, k);
            }
            return TORSION_OK;
        }
        std::vector<ActBlock> acts(static_cast<size_t>(k) / 256);
        prepare_acts(xq, xd, k, acts.data());
        gemv(static_cast<Isa>(isa), code, w, acts.data(), xq, xd, y, row0, row1, k);
        return TORSION_OK;
    });
}

extern "C" torsion_status torsion_cpu_expert_swiglu_quant(int32_t isa, const float* gate, const float* up, int8_t* q,
                                                          float* d, int32_t n) {
    using namespace torsion::cpu;
    return torsion_guard([&]() -> torsion_status {
        if (!gate || !up || !q || !d) return torsion_fail(TORSION_ERR_INVALID, "null argument");
        if (n < 0 || n % 32 != 0) return torsion_fail(TORSION_ERR_INVALID, "%d values: need whole blocks of 32", n);
        if (isa < 0 || isa > static_cast<int32_t>(Isa::Avx512)) {
            return torsion_fail(TORSION_ERR_INVALID, "instruction set %d", isa);
        }
        if (isa > static_cast<int32_t>(best_isa())) {
            return torsion_fail(TORSION_ERR_UNSUPPORTED, "this CPU or OS lacks instruction set %d", isa);
        }
        expert_swiglu_quant(static_cast<Isa>(isa), gate, up, q, d, n);
        return TORSION_OK;
    });
}
