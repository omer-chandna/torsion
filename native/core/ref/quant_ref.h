#pragma once

// Scalar CPU reference for the qwen4exp weight formats (facts §6, docs/specs/2026-12-18-qwen4exp-facts.md):
// row dequantization, llama.cpp's q8_1 activation quantization, and the dp4a GEMV dots of native/cuda/qgemv.cuh
// (the *_ll family) and its f32-activation GEMVs. Every result is meant to equal the GPU bit for bit: the per-call
// formulas are ports of llama.cpp b13259's vecdotq.cuh with the FMAs its -use_fast_math build emits, and the lane
// partition, lane accumulation and xor-shuffle reduction are the kernels'. Type codes: native/cuda/qtypes.h.
//
// Part of the static library, as the oracle of the CPU expert kernels' tests (native/cpu), but not of the plugin;
// native/tools/qgemv_bitcheck compiles it in.

#include <cstdint>

namespace akd::ref {

// out[0..K) = row dequantized as ggml's dequantize_row_* computes it (ggml-quants.c, MSVC build: no FMA
// contraction). code: kQtQ5_K, kQtIQ4_XS, kQtIQ4_NL, kQtBF16 or kQtF16; K a multiple of the block size.
void dequant_row(int code, const uint8_t* row, float* out, int K);

// llama.cpp's quantize_q8_1 (ggml-cuda/quantize.cu:128-156) over K values (a multiple of 32): per 32-value block
// d = amax / 127 and q = roundf(x / d), both divisions as -use_fast_math compiles them (div.approx.ftz.f32, which
// is a * rcp.approx(b)). xd receives the scale the dots use, d rounded to fp16 (the block's ds.x), as a float.
// rcp_mant[m] is rcp.approx.ftz.f32 of the float 1.m (exponent 0, mantissa bits m), measured on the GPU: the
// hardware reciprocal is not correctly rounded and has no closed form.
void quantize_q8_1_ll(const float* x, int8_t* xq, float* xd, int K, const float* rcp_mant);

// div.approx.ftz.f32 a / b, modelled as ftz(ftz(a) * rcp(ftz(b))) with the measured mantissa table.
float div_approx_ftz(float a, float b, const float* rcp_mant);

// One output of qgemv_ll_rows_mc: row . column for code kQtQ8_0, kQtQ4_K, kQtQ5_K, kQtQ6_K or kQtIQ4_XS, with q8_1
// activations xq[K], xd[K / 32].
float qgemv_ll_dot(int code, const uint8_t* row, const int8_t* xq, const float* xd, int K);

// One output of fgemv_rows_mc: row . x for code kQtBF16 or kQtF32, f32 activations.
float fgemv_dot(int code, const uint8_t* row, const float* x, int K);

}  // namespace akd::ref
