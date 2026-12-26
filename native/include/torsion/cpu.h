#ifndef TORSION_CPU_H
#define TORSION_CPU_H

#include <stdint.h>

#include "torsion/engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Entry points for testing the CPU expert kernels, their thread pool and the stand-in (native/cpu). Engines call those
 * directly. */

/* The fastest instruction set the kernels can use on this CPU under this OS: 0 scalar, 1 AVX2 (with FMA3 and F16C),
 * 2 AVX-512 (F, BW, DQ, VL, CD, VNNI). */
int32_t torsion_cpu_best_isa(void);

/* y[r] = row r of w times the activations, for r in [row0, row1), on the calling thread; the rest of y is untouched.
 *   isa   as above, or -1 for the scalar reference (akd::ref::qgemv_ll_dot, equal to the GPU bit for bit);
 *         TORSION_ERR_UNSUPPORTED if this CPU lacks it.
 *   code  weight format, a kQt* code of native/cuda/qtypes.h: 0 Q8_0, 1 Q4_K, 2 Q6_K, 3 Q5_K, 4 IQ4_XS.
 *   w     the matrix from its row 0 on, k weights a row, in GGUF block layout, any alignment.
 *   xq    k activations in [-127, 127]; xd: k / 32 scales, one per 32 activations.
 *   k     a positive multiple of 256.
 * TORSION_ERR_INVALID for a null pointer or an isa, code, k or rows out of range. */
torsion_status torsion_cpu_gemv(int32_t isa, int32_t code, const uint8_t *w, const int8_t *xq, const float *xd,
                                float *y, int32_t row0, int32_t row1, int32_t k);

/* The routed experts' SiLU, x / (1 + exp(-x)), as native/core/expert_act.h defines it for the CPU and the GPU. */
float torsion_cpu_expert_silu(float x);

/* The routed experts' activation: up[i] * silu(gate[i]) for i in [0, n), quantized to q8_1 on the calling thread.
 *   isa       0, 1 or 2 as above; TORSION_ERR_UNSUPPORTED if this CPU lacks it.
 *   gate, up  n finite values each, any alignment.
 *   q         receives n values in [-127, 127]; all 0 in a block where a product overflows.
 *   d         receives n / 32 scales, one per 32 values; infinity for a scale beyond fp16, from 65,520 up.
 *   n         a multiple of 32, may be 0.
 * TORSION_ERR_INVALID for a null pointer or an isa or n out of range. */
torsion_status torsion_cpu_expert_swiglu_quant(int32_t isa, const float *gate, const float *up, int8_t *q, float *d,
                                               int32_t n);

/* One routed expert applied to one column. Weights and formats as for torsion_cpu_gemv, in the order gate, up, down:
 * gate and up are 512 rows of 2048 weights, down 2048 rows of 512. */
typedef struct torsion_cpu_expert_job {
    const uint8_t *w[3];
    int32_t code[3];
    const int8_t *xq; /* the column: 2048 activations in [-127, 127] */
    const float *xd;  /* and its 64 scales */
    float *out;       /* receives 2048 values */
} torsion_cpu_expert_job;

/* A torsion::cpu::ExpertPool (native/cpu/expert_pool.h). Use one from one thread at a time. */
typedef struct torsion_cpu_pool torsion_cpu_pool;

/* A pool of `threads` threads, 1 to 1024, the calling one included. It gets fewer if the OS refuses to start some. */
torsion_status torsion_cpu_pool_create(int32_t threads, torsion_cpu_pool **out);
/* Allowed in every state between two calls, also after a begin without an end. Null is ignored. */
void torsion_cpu_pool_destroy(torsion_cpu_pool *pool);
int32_t torsion_cpu_pool_threads(const torsion_cpu_pool *pool);
/* Wakes the threads and keeps them spinning until torsion_cpu_pool_end. */
torsion_status torsion_cpu_pool_begin(torsion_cpu_pool *pool);
torsion_status torsion_cpu_pool_end(torsion_cpu_pool *pool);
/* Computes n jobs and returns when all outputs are written. Works outside begin and end too, more slowly. */
torsion_status torsion_cpu_pool_run(torsion_cpu_pool *pool, const torsion_cpu_expert_job *jobs, int32_t n);

/* A torsion::cpu::StandIn (native/cpu/stand_in.h), whose comments say who may call what and when. */
typedef struct torsion_cpu_stand_in torsion_cpu_stand_in;

/* `work` is called on a thread of its own and may call only torsion_cpu_stand_in_wanted. patience_ms from 1. */
torsion_status torsion_cpu_stand_in_create(int32_t patience_ms,
                                           void (*work)(void *ctx, const torsion_cpu_stand_in *s), void *ctx,
                                           torsion_cpu_stand_in **out);
void torsion_cpu_stand_in_destroy(torsion_cpu_stand_in *s);
void torsion_cpu_stand_in_begin(torsion_cpu_stand_in *s);
void torsion_cpu_stand_in_end(torsion_cpu_stand_in *s);
void torsion_cpu_stand_in_leave(torsion_cpu_stand_in *s);
void torsion_cpu_stand_in_come_back(torsion_cpu_stand_in *s);
int32_t torsion_cpu_stand_in_wanted(const torsion_cpu_stand_in *s);

#ifdef __cplusplus
}
#endif

#endif
