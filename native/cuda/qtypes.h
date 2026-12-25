#pragma once

// Weight formats of the CUDA kernels: GGML type ids, Torsion's kernel type codes, and block sizes. Host and device,
// and plain C++ so the CPU reference (native/core/ref) shares it. Block layouts: ggml-common.h, facts §6
// (docs/specs/2026-12-18-qwen4exp-facts.md).

#include <cstddef>
#include <cstdint>

namespace akd {

// enum ggml_type (ggml.h).
enum : uint32_t {
    kGgmlF32 = 0,
    kGgmlF16 = 1,
    kGgmlQ8_0 = 8,
    kGgmlQ4_K = 12,
    kGgmlQ5_K = 13,
    kGgmlQ6_K = 14,
    kGgmlIQ4_NL = 20,
    kGgmlIQ4_XS = 23,
    kGgmlBF16 = 30,
};

// Kernel type codes. 0-2 are the codes qwen35's GEMVs and GEMMs have always taken (QMat::type, the `type` template
// argument of qgemv.cuh and qgemm.cuh).
enum : int {
    kQtQ8_0 = 0,
    kQtQ4_K = 1,
    kQtQ6_K = 2,
    kQtQ5_K = 3,
    kQtIQ4_XS = 4,
    kQtIQ4_NL = 5,
    kQtBF16 = 6,
    kQtF32 = 7,
    kQtF16 = 8,
};

#if defined(__CUDACC__)
#define AKD_QT_HD __host__ __device__
#else
#define AKD_QT_HD
#endif

// Kernel type code of a GGML type, or -1.
AKD_QT_HD constexpr int qt_code(uint32_t ggml_type) {
    switch (ggml_type) {
        case kGgmlQ8_0: return kQtQ8_0;
        case kGgmlQ4_K: return kQtQ4_K;
        case kGgmlQ6_K: return kQtQ6_K;
        case kGgmlQ5_K: return kQtQ5_K;
        case kGgmlIQ4_XS: return kQtIQ4_XS;
        case kGgmlIQ4_NL: return kQtIQ4_NL;
        case kGgmlBF16: return kQtBF16;
        case kGgmlF32: return kQtF32;
        case kGgmlF16: return kQtF16;
        default: return -1;
    }
}

// Values per block.
AKD_QT_HD constexpr int qt_block_values(int code) {
    return code == kQtQ8_0 || code == kQtIQ4_NL ? 32
           : (code == kQtBF16 || code == kQtF32 || code == kQtF16) ? 1
                                                                    : 256;
}

// Bytes per block: Q8_0 {d, qs[32]}; Q4_K {d, dmin, scales[12], qs[128]}; Q6_K {ql[128], qh[64], scales[16], d};
// Q5_K {d, dmin, scales[12], qh[32], qs[128]}; IQ4_XS {d, scales_h, scales_l[4], qs[128]}; IQ4_NL {d, qs[16]}.
AKD_QT_HD constexpr int qt_block_bytes(int code) {
    switch (code) {
        case kQtQ8_0: return 34;
        case kQtQ4_K: return 144;
        case kQtQ6_K: return 210;
        case kQtQ5_K: return 176;
        case kQtIQ4_XS: return 136;
        case kQtIQ4_NL: return 18;
        case kQtBF16: return 2;
        case kQtF32: return 4;
        case kQtF16: return 2;
        default: return 0;
    }
}

// Bytes of n values (n a multiple of the block size), or 0 for an unknown code.
AKD_QT_HD constexpr size_t qt_bytes(int code, size_t n) {
    return code < 0 ? 0 : n / static_cast<size_t>(qt_block_values(code)) * static_cast<size_t>(qt_block_bytes(code));
}

#undef AKD_QT_HD

}  // namespace akd
