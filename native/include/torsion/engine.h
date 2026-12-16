#ifndef TORSION_ENGINE_H
#define TORSION_ENGINE_H

#include <stdint.h>

/* The torsion_cuda plugin is compiled with TORSION_BUILDING_PLUGIN and exports the functions marked
 * TORSION_PLUGIN_EXPORT; everywhere else the macro is empty. */
#ifndef TORSION_PLUGIN_EXPORT
#if defined(TORSION_BUILDING_PLUGIN) && defined(_WIN32)
#define TORSION_PLUGIN_EXPORT __declspec(dllexport)
#elif defined(TORSION_BUILDING_PLUGIN)
#define TORSION_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define TORSION_PLUGIN_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TORSION_ABI_VERSION 2u

/* ABI version of the native library; the host refuses to run on a mismatch. */
uint32_t torsion_abi_version(void);

/* Version of the native library (the version CMake received as TORSION_VERSION). */
const char *torsion_native_version(void);

typedef enum {
    TORSION_OK = 0,
    TORSION_ERR_INVALID,
    TORSION_ERR_OOM,
    TORSION_ERR_DEVICE,
    TORSION_ERR_IO,
    TORSION_ERR_UNSUPPORTED
} torsion_status;

/* Message for the last failed call on this thread; valid until the next call into the library.
 * The plugin exports its own copy, covering calls into the plugin. */
TORSION_PLUGIN_EXPORT const char *torsion_last_error(void);

typedef struct {
    const char *name;
    int32_t kind; /* 0 int, 1 bool, 2 enum */
    int32_t min, max, def;
    const char *const *enum_names; /* kind 2 only: max + 1 names */
} torsion_tunable;

typedef struct {
    int32_t vocab, n_layers, d_model, max_seq, has_mtp, max_cols, n_snapshot_slots;
    uint64_t vram_bytes;
} torsion_model_info;

/* Take a snapshot of the sequence prefix [0, pos) into `slot`. */
typedef struct {
    int32_t pos, slot;
} torsion_snap;

enum { TORSION_ROUND_MTP = 0, TORSION_ROUND_LOOKUP = 1, TORSION_ROUND_LOOKUP_GATED = 2 };

/* Threads: engines have no thread affinity. Every entry point may be called from any thread, one
 * thread at a time per engine instance. Descriptor functions (vram_bytes, create) may be called
 * from any thread. A CUDA engine must make its device current at the start of each call.
 * An engine type may limit how many instances live at once: qwen35 allows one live instance per
 * process at a time (it captures CUDA graphs in global capture mode, which another instance's CUDA
 * calls would break), so destroy one before creating the next. */

/* One speculative round. It runs at the committed end of the sequence (there is no pos: going
 * back means restore).
 *   g       the last token chosen, not yet fed to the engine (column 0).
 *   kind    where the drafts come from:
 *             MTP           k_mtp drafts from the engine's own MTP head (k is ignored);
 *             LOOKUP        k drafts taken from `lookup` (k_mtp is ignored);
 *             LOOKUP_GATED  requires k > 0 and k_mtp > 0 (else TORSION_ERR_INVALID; send LOOKUP).
 *                           The MTP head proposes the first draft; if it equals lookup[0] the
 *                           k lookup drafts are used, otherwise the round falls back to k_mtp
 *                           MTP drafts and sets gate_rejected.
 *   lookup  k tokens (NULL when unused).
 * Each draft count is 0..15, so a round has at most 16 columns. */
typedef struct {
    int32_t g, kind, k, k_mtp;
    const int32_t *lookup;
} torsion_round_in;

/* k is the number of drafts used. first_ms is the time of the MTP fill / first-draft pass, reported
 * on every round kind. gate_rejected is set only by a gate that ran. target[i] is the argmax of column i (0..k); draft[i] is the token
 * fed at column i (draft[0] = g). */
typedef struct {
    int32_t k, gate_rejected;
    int32_t target[16], draft[16];
    float first_ms, chain_ms, verify_ms;
} torsion_round_out;

typedef struct torsion_engine torsion_engine;

typedef struct torsion_engine_desc {
    const char *name;
    const char *backend;
    const char *const *architectures;
    int32_t n_architectures;
    int32_t min_compute;
    const torsion_tunable *tunables;
    int32_t n_tunables;
    /* gguf: the model file's path in UTF-8, on every platform (on Windows an engine opens it as a
     * wide path, never through the ANSI code page).
     * tunables: one value per entry of `tunables` above, or NULL for the defaults. */
    torsion_status (*vram_bytes)(const char *gguf, int32_t max_seq, const int32_t *tunables, uint64_t *out);
    torsion_status (*create)(const char *gguf, int32_t max_seq, const int32_t *tunables,
                             torsion_engine **out, torsion_model_info *info);
    void (*destroy)(torsion_engine *);
    /* tokens[0, n) is the WHOLE sequence; the engine computes columns [start, n).
     * start == 0 resets the engine. start > 0: the caller has just restored a slot holding
     * [0, start), and tokens[0, start) must equal the sequence the engine holds, with no round
     * pending (else TORSION_ERR_INVALID). Snapshot positions lie strictly inside (start, n) and strictly
     * increase (else TORSION_ERR_INVALID); each is taken inside the pass when the pass reaches pos.
     * A snapshot at n is a snapshot() call after prefill. `first` is the argmax after the last column. last_logits (vocab floats)
     * may be NULL. */
    torsion_status (*prefill)(torsion_engine *, const int32_t *tokens, int32_t n, int32_t start,
                              const torsion_snap *snaps, int32_t n_snaps, int32_t *first,
                              float *last_logits);
    /* Runs n columns at pos..pos+n and writes the argmax of each. Plain greedy, reference only.
     * pos must equal the committed end, else TORSION_ERR_INVALID (the message names both
     * positions); going back means restore. */
    torsion_status (*forward)(torsion_engine *, const int32_t *tokens, int32_t n, int32_t pos,
                              int32_t *argmax);
    torsion_status (*round)(torsion_engine *, const torsion_round_in *, torsion_round_out *);
    /* After a round, the caller counts accepted columns and calls commit(n), n = accepted drafts
     * + 1, before the next round or forward. */
    torsion_status (*commit)(torsion_engine *, int32_t n_accepted);
    torsion_status (*snapshot)(torsion_engine *, int32_t slot);
    /* Brings back the state a slot saved, at the slot's position. The next pass must be prefill
     * (start = that position) or forward; a round before either is TORSION_ERR_INVALID, since an
     * engine may need a target pass to rebuild its draft state.
     * A slot need not hold the attention KV cache, so restore fails with TORSION_ERR_INVALID once
     * the KV cache no longer holds the slot's prefix: a later pass (prefill, forward or round) that
     * began before the prefix's end wrote other tokens there or stopped short of it. Passes that
     * begin at or after the prefix's end leave the slot restorable. */
    torsion_status (*restore)(torsion_engine *, int32_t slot);
    torsion_status (*drop_slot)(torsion_engine *, int32_t slot);
    /* Fills ms_by_kind / count_by_kind for the first n_kinds kinds (unused kinds read 0). */
    torsion_status (*profile)(torsion_engine *, float *ms_by_kind, int32_t *count_by_kind,
                              int32_t n_kinds);
} torsion_engine_desc;

/* Engines built into the static library: the CPU toy engine. */
const torsion_engine_desc *torsion_builtin_engines(int32_t *n);
/* Exported by the torsion_cuda plugin. */
TORSION_PLUGIN_EXPORT const torsion_engine_desc *torsion_plugin_engines(int32_t *n);

#ifdef __cplusplus
}
#endif

#endif /* TORSION_ENGINE_H */
