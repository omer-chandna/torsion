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

#define TORSION_ABI_VERSION 4u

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
 * calls would break), and so does qwen4exp, so destroy one before creating the next. */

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
 * on every round kind. gate_rejected is set only by a gate that ran. target[i] is the argmax of
 * column i (0..k); draft[i] is the token fed at column i (draft[0] = g). */
typedef struct {
    int32_t k, gate_rejected;
    int32_t target[16], draft[16];
    float first_ms, chain_ms, verify_ms;
} torsion_round_out;

typedef struct torsion_engine torsion_engine;

/* A request of torsion_host_io.submit that has ended. */
typedef struct {
    uint64_t tag;
    torsion_status status;
} torsion_read_done;

/* Host reads: how an engine reads the parts of the model files it leaves on disk (an expert the RAM
 * budget cannot hold, a large embedding table). The host provides it to create(), with every function
 * set. All of them are thread-safe: the engine may call them from several threads at once, and
 * read_at also while requests of the queue are under way. None of them unwinds or throws across the
 * boundary.
 *   read_at   synchronous read of exactly `len` bytes at `offset` of file `file` (0 = the first
 *             shard, 1 = the second, ...) into `dst`. Any offset and length are accepted (they need
 *             not be sector aligned); a read that reaches past the end of the file fails with
 *             TORSION_ERR_IO and `dst` is then unspecified.
 * The queue, for many reads at once. Its requests run in any order, several at a time, whether or not
 * the engine polls. One queue belongs to one `ctx`: every poll sees the completions of all of its
 * requests, which the engine tells apart by `tag`, a number of its choice.
 *   submit    accepts a read as read_at would do it, and returns without waiting for any I/O;
 *             requests the host cannot start yet wait in the queue. TORSION_OK: accepted, and exactly
 *             one completion with this tag will come. Any other status: refused (TORSION_ERR_INVALID
 *             for a file that does not exist), none will come and `dst` is not used. A range that
 *             reaches past the end of the file is accepted and completes with TORSION_ERR_IO.
 *             `dst` belongs to the host from the call on, until poll has returned the completion or a
 *             later cancel has returned: until then the engine neither reads, writes nor frees it.
 *   poll      writes up to `cap` completions to `done` and their number to `n`. A completion with
 *             TORSION_OK means that all `len` bytes are in `dst`; the only other status is
 *             TORSION_ERR_IO, and `dst` is then unspecified. If there is none yet, it waits up to
 *             `wait_ms` for the first, but never when no request is outstanding; 0 does not wait. If
 *             poll itself fails, `n` is 0 and completions may be lost: the engine then cancels.
 *   cancel    ends every request accepted before the call, read or not. When it returns, the host
 *             writes to none of their `dst` any more, now or later, and their completions (those not
 *             polled yet) are ready: a poll with wait_ms 0 returns them, the requests that were not
 *             read with TORSION_ERR_IO. It may wait for reads the system has already started. The
 *             queue can be used again afterwards. destroy() must not return, nor free any `dst`,
 *             before the requests under way have ended.
 * Lifetime: create() copies this struct; `ctx` and the functions must stay valid until the engine is
 * destroyed (the host keeps them alive for exactly that long). */
typedef struct {
    void *ctx;
    torsion_status (*read_at)(void *ctx, int32_t file, uint64_t offset, uint64_t len, void *dst);
    torsion_status (*submit)(void *ctx, int32_t file, uint64_t offset, uint64_t len, void *dst, uint64_t tag);
    torsion_status (*poll)(void *ctx, int32_t wait_ms, torsion_read_done *done, int32_t cap, int32_t *n);
    void (*cancel)(void *ctx);
} torsion_host_io;

enum { TORSION_TIER_VRAM = 0, TORSION_TIER_RAM = 1, TORSION_TIER_FILE = 2 };

/* Where the experts of an engine live. Engines without experts ignore it.
 * RAM tier: ram_expert_bytes is its pinned part only, ram_pageable_bytes its part in ordinary memory. Their sum bounds
 * the tier; a host that leaves the second at 0 gets a tier of pinned memory alone. The experts that start in RAM must
 * fit the sum. They take the pinned part first, in the order expert 0 of every layer, expert 1 of every layer, ..., and
 * the ordinary part from the first one that no longer fits. The engine may allocate less, if RAM has become short since
 * the placement was made or an allocation is refused: the last experts of that order then start in the file tier, and
 * torsion_expert_stats tells the sizes allocated.
 * Lifetime: valid for the duration of vram_bytes() / create() only; an engine copies what it keeps.
 * (The Rust host keeps the backing arrays alive until the engine is destroyed anyway.) */
typedef struct {
    uint64_t vram_expert_bytes; /* VRAM for the expert slot cache; 0 = engine without experts */
    uint64_t ram_expert_bytes;  /* pinned RAM the engine may allocate for the RAM tier */
    uint64_t ram_pageable_bytes; /* ordinary RAM it may allocate for the RAM tier in addition */
    const uint8_t *expert_tier; /* [n_moe_layers * n_experts] starting tier (VRAM = preload), or NULL */
    int32_t n_moe_layers, n_experts;
    const char *const *files; /* UTF-8 paths of every shard, files[0] = the gguf passed to create */
    int32_t n_files;
} torsion_placement;

/* Expert traffic since create. Per-layer detail: the caller sets `n_layers` to the capacity (in
 * layers) of `layer_hits` and `expert_uses` (NULL = no detail) and `n_experts` to the experts per layer
 * of `expert_uses`. The engine always sets both to its real counts and fills min(capacity, count) layers
 * of the arrays that are not NULL; expert_uses only if `n_experts` was its real count.
 * A prefill may read its prompt a second time if experts took too long to come. The counts of uses (hits, layer_hits,
 * cpu_uses, expert_uses) are then those of the second time alone; all others are of what was really done. */
typedef struct {
    /* By the tier the expert was found in (TORSION_TIER_*), wherever it was then computed. hits counts uses, one per
     * column and chosen expert. bytes_in[RAM] was copied to VRAM, bytes_in[FILE] was read from the files. */
    uint64_t hits[3], bytes_in[3];
    /* Time the GPU's compute stream stood still for experts: waiting for their copies, for the host to find, read or
     * schedule them, or for the CPU to compute them. */
    double stall_ms;
    double cpu_ms;     /* time the CPU spent computing experts, file reads excluded */
    uint64_t cpu_uses; /* uses computed on the CPU, a part of the sum of hits */
    uint64_t promoted; /* experts copied to VRAM in the background, for later tokens */
    /* The experts such passes (those that compute on the CPU) read from the files, counted when their read starts. A
     * read that fails while its layer waits for it is repeated, which is not counted again. An expert under way when
     * its layer is served was found in the files, as hits counts it, although its read had begun. */
    uint64_t lookahead_runs; /* layers in which the GPU predicted the experts of later ones */
    uint64_t predicted;      /* experts read because they were predicted for a layer */
    uint64_t predicted_used; /* of those, chosen by that layer. predicted_used / predicted is how often a predicted
                              * read was right, predicted_used / (predicted_used + direct_reads) the share of the
                              * experts needed from the files that was predicted. */
    uint64_t direct_reads;   /* experts read because a layer had chosen them: not in VRAM, in RAM or under way */
    uint64_t file_waits;     /* experts, predicted or not, that the host still waited for after it had computed all
                              * others of their layer */
    double file_wait_ms;     /* the time it waited for them */
    /* The RAM tier as allocated, at most what the placement allowed: pinned and ordinary memory. */
    uint64_t ram_pinned_bytes, ram_pageable_bytes;
    int32_t n_layers, n_experts;
    uint64_t *layer_hits;  /* [n_layers * 3] */
    uint64_t *expert_uses; /* [n_layers * n_experts] how many passes used the expert, each counted once however many of
                            * its columns chose the expert: what it costs to have it in the wrong place */
} torsion_expert_stats;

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
     * tunables: one value per entry of `tunables` above, or NULL for the defaults.
     * placement, io: NULL for engines without experts (qwen35, toy) and for a plain load. vram_bytes
     * reports the VRAM the engine needs besides placement->vram_expert_bytes.
     * A greedy-only engine reports has_mtp = 0 and n_snapshot_slots = 0; its round, commit, snapshot,
     * restore and drop_slot return TORSION_ERR_UNSUPPORTED and the host decodes with forward. */
    torsion_status (*vram_bytes)(const char *gguf, int32_t max_seq, const int32_t *tunables,
                                 const torsion_placement *placement, uint64_t *out);
    torsion_status (*create)(const char *gguf, int32_t max_seq, const int32_t *tunables,
                             const torsion_placement *placement, const torsion_host_io *io,
                             torsion_engine **out, torsion_model_info *info);
    void (*destroy)(torsion_engine *);
    /* tokens[0, n) is the WHOLE sequence; the engine computes columns [start, n).
     * start == 0 resets the engine. start > 0: the caller has just restored a slot holding
     * [0, start), and tokens[0, start) must equal the sequence the engine holds, with no round
     * pending (else TORSION_ERR_INVALID). Snapshot positions lie strictly inside (start, n) and strictly
     * increase (else TORSION_ERR_INVALID); each is taken inside the pass when the pass reaches pos.
     * A snapshot at n is a snapshot() call after prefill. `first` is the argmax after the last
     * column. last_logits (vocab floats) may be NULL. */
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
    /* Expert statistics. May be NULL, which the host treats as TORSION_ERR_UNSUPPORTED; an engine
     * without experts may also return TORSION_ERR_UNSUPPORTED. */
    torsion_status (*expert_stats)(torsion_engine *, torsion_expert_stats *);
    /* Makes of a live engine what create would have made with these tunables (one value per entry
     * of `tunables`, or NULL for the defaults), without loading the model again: the engine holds no
     * sequence, and its expert caches hold what they held after create, whatever has run since. So
     * measurements that each start with it do not depend on their order. The statistics go on
     * counting.
     * Changes nothing, and keeps the sequence, if it fails with TORSION_ERR_INVALID (the engine is
     * NULL or a value is out of range) or TORSION_ERR_UNSUPPORTED (a tunable that changes can only be
     * set by create; the message names it). May be NULL, which the host treats as the latter.
     * After any other failure the engine holds no sequence, has no read of the host's queue under
     * way, and runs with the old tunables or the new ones. Experts may be missing from its caches:
     * what it computes is right, but slower. It can be used, asked again or destroyed. */
    torsion_status (*set_tunables)(torsion_engine *, const int32_t *tunables);
} torsion_engine_desc;

/* Engines built into the static library: the CPU toy engine. */
const torsion_engine_desc *torsion_builtin_engines(int32_t *n);
/* Exported by the torsion_cuda plugin. */
TORSION_PLUGIN_EXPORT const torsion_engine_desc *torsion_plugin_engines(int32_t *n);

#ifdef __cplusplus
}
#endif

#endif /* TORSION_ENGINE_H */
