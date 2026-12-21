// Qwen4 35B-A3B ("qwen4exp" GGUF architecture) CUDA engine for the Torsion engine ABI v3.
//
// Binding specification: docs/specs/2026-12-18-qwen4exp-facts.md (cited as "facts §x").
// Implementation plan:   docs/plans/2026-12-18-m3-qwen4exp-engine.md (M3 rulings M3-R1..M3-R7).
//
// Architecture (40 trunk layers, layer 40 MTP not loaded in M3 -> has_mtp = 0, n_snapshot_slots = 0):
//   - 4-stream hyper-connection residual R [d=2048, hc=4] (facts §3.1-§3.3, §3.5)
//   - Layer-1 n-gram / PLE injection read 16 rows/token from shard 2 via torsion_host_io (facts §3.6)
//   - 30 GDN linear-attention layers with merged [qkv|z], [beta|alpha] and sigmoid output gate (facts §3.7)
//   - 10 QSA full-attention layers (GQA 16/2 = 8, partial NeoX RoPE 64/256, fp16 KV cache) with exact
//     4-token pooled fp16 indexer keys, ReLU scoring, deterministic top-512 block selection (ties to
//     lower block index) and sparse attention past rank 2050 (facts §3.8)
//   - 256 routed experts (top-8, lower-index ties, clamped normalization) + sigmoid-gated shared expert
//     per layer (facts §3.9), backed by a global VRAM slot cache (LFU with aging), chunked pinned RAM
//     tier, and synchronous read-only file tier via torsion_host_io (ruling M3-R2)
//   - One arithmetic for every column (ruling M3-R1): every matrix multiply runs through qgemv.cuh's
//     k_qgemv_ll (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS with llama.cpp-exact q8_1 activations) or k_fgemv
//     (BF16, F32 with f32 activations), column-batched with per-column arithmetic independent of batch
//     width, pf_cols, gemv_cols, and expert tier placement.

#include "error.h"
#include "qgemv.cuh"
#include "qtypes.h"
#include "qwen4exp_kernels.cuh"

#include "torsion/engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace akd::q4;

// Enforce one live qwen4exp instance per process (M3 Global Constraints).
std::atomic<bool> g_alive{false};

std::filesystem::path utf8_path(const char* path) { return std::filesystem::u8path(path); }

constexpr int kDefaultPfCols = 2048;
constexpr int kMinPfCols = 16;
constexpr int kMaxPfCols = 4096;
constexpr int kDefaultGemvCols = 8;
constexpr int kMinGemvCols = 1;
constexpr int kMaxGemvCols = 16;
constexpr int kDefaultAging = 256;
constexpr int kMinAging = 0;
constexpr int kMaxAging = 65536;

constexpr int kMoeBatch = 256;   // MoE sub-batch columns (bounds slot_out scratch to 16 MiB)
constexpr int kIdxBatch = 64;    // QSA indexer score/topk mini-batch columns
constexpr int kNumStaging = 2;   // Pinned file-tier staging slots for expert reads

const torsion_tunable kTunables[] = {
    {"pf_cols", TORSION_TUNABLE_INT, kMinPfCols, kMaxPfCols, kDefaultPfCols, nullptr},
    {"gemv_cols", TORSION_TUNABLE_INT, kMinGemvCols, kMaxGemvCols, kDefaultGemvCols, nullptr},
    {"cache_aging", TORSION_TUNABLE_INT, kMinAging, kMaxAging, kDefaultAging, nullptr},
};
constexpr int32_t kTCount = static_cast<int32_t>(sizeof(kTunables) / sizeof(kTunables[0]));

struct TunableVals {
    int pf_cols = kDefaultPfCols;
    int gemv_cols = kDefaultGemvCols;
    int cache_aging = kDefaultAging;
};

torsion_status parse_tunables(const int32_t* t, TunableVals* out) {
    *out = TunableVals{};
    if (!t) return TORSION_OK;
    for (int32_t i = 0; i < kTCount; ++i) {
        if (t[i] < kTunables[i].min || t[i] > kTunables[i].max) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: tunable %s=%d outside %d..%d", kTunables[i].name, t[i],
                                kTunables[i].min, kTunables[i].max);
        }
    }
    out->pf_cols = t[0];
    out->gemv_cols = t[1];
    out->cache_aging = t[2];
    return TORSION_OK;
}

torsion_status ck_cuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return TORSION_OK;
    const torsion_status st = (err == cudaErrorMemoryAllocation) ? TORSION_ERR_OOM : TORSION_ERR_DEVICE;
    return torsion_fail(st, "qwen4exp: %s: %s", what, cudaGetErrorString(err));
}

// IEEE-754 f16 -> f32 widening on host (used to widen ple_conv1d.weight F16 -> F32 at load).
float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ======================================================================================================
// GGUF v2/v3 header parser (with scalar & array metadata support)

struct GgufTensor {
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;

    uint64_t nelems() const {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return n;
    }

    size_t bytes() const {
        const int code = akd::qt_code(type);
        return code >= 0 ? akd::qt_bytes(code, static_cast<size_t>(nelems())) : 0;
    }
};

struct GgufFile {
    std::map<std::string, double> num;
    std::map<std::string, uint64_t> u64;
    std::map<std::string, std::string> str;
    std::map<std::string, std::vector<uint64_t>> arr_u64;
    std::map<std::string, GgufTensor> tensors;
    uint64_t data_offset = 0;

    const GgufTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool get_u64(const std::string& k, uint64_t* out) const {
        auto it = u64.find(k);
        if (it != u64.end()) {
            *out = it->second;
            return true;
        }
        auto it2 = num.find(k);
        if (it2 != num.end()) {
            *out = static_cast<uint64_t>(it2->second);
            return true;
        }
        return false;
    }

    double get_num(const std::string& k, double def) const {
        auto it = num.find(k);
        return it == num.end() ? def : it->second;
    }
};

struct GgufRd {
    std::ifstream in;
    int depth = 0;

    template <typename T>
    T get() {
        T v{};
        in.read(reinterpret_cast<char*>(&v), sizeof(T));
        return v;
    }

    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!in || n > (64u << 20)) {
            in.setstate(std::ios::failbit);
            return {};
        }
        std::string s(static_cast<size_t>(n), '\0');
        if (n > 0) in.read(&s[0], static_cast<std::streamsize>(n));
        return s;
    }

    // Returns: 1 = num/u64, 2 = string, 3 = u64/bool/int array, 0 = skipped
    int read_value(uint32_t type, double* d, uint64_t* u, std::string* s, std::vector<uint64_t>* arr) {
        switch (type) {
            case 0: {  // UINT8
                const uint8_t v = get<uint8_t>();
                *d = static_cast<double>(v);
                *u = v;
                return 1;
            }
            case 1: {  // INT8
                const int8_t v = get<int8_t>();
                *d = static_cast<double>(v);
                *u = static_cast<uint64_t>(static_cast<int64_t>(v));
                return 1;
            }
            case 2: {  // UINT16
                const uint16_t v = get<uint16_t>();
                *d = static_cast<double>(v);
                *u = v;
                return 1;
            }
            case 3: {  // INT16
                const int16_t v = get<int16_t>();
                *d = static_cast<double>(v);
                *u = static_cast<uint64_t>(static_cast<int64_t>(v));
                return 1;
            }
            case 4: {  // UINT32
                const uint32_t v = get<uint32_t>();
                *d = static_cast<double>(v);
                *u = v;
                return 1;
            }
            case 5: {  // INT32
                const int32_t v = get<int32_t>();
                *d = static_cast<double>(v);
                *u = static_cast<uint64_t>(static_cast<int64_t>(v));
                return 1;
            }
            case 6: {  // FLOAT32
                const float v = get<float>();
                *d = static_cast<double>(v);
                *u = static_cast<uint64_t>(v);
                return 1;
            }
            case 7: {  // BOOL
                const uint8_t v = get<uint8_t>();
                *d = v ? 1.0 : 0.0;
                *u = v ? 1u : 0u;
                return 1;
            }
            case 8: {  // STRING
                *s = str();
                return 2;
            }
            case 9: {  // ARRAY
                const uint32_t et = get<uint32_t>();
                const uint64_t n = get<uint64_t>();
                if (++depth > 4) {
                    in.setstate(std::ios::failbit);
                    return 0;
                }
                const bool keep = arr && (et <= 7 || et == 10 || et == 11) && n <= 4096;
                if (keep) arr->reserve(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n && in; ++i) {
                    double dd = 0.0;
                    uint64_t uu = 0;
                    std::string ss;
                    const int k = read_value(et, &dd, &uu, &ss, nullptr);
                    if (keep && k == 1) arr->push_back(uu);
                }
                --depth;
                return keep ? 3 : 0;
            }
            case 10: {  // UINT64
                const uint64_t v = get<uint64_t>();
                *d = static_cast<double>(v);
                *u = v;
                return 1;
            }
            case 11: {  // INT64
                const int64_t v = get<int64_t>();
                *d = static_cast<double>(v);
                *u = static_cast<uint64_t>(v);
                return 1;
            }
            case 12: {  // FLOAT64
                const double v = get<double>();
                *d = v;
                *u = static_cast<uint64_t>(v);
                return 1;
            }
            default:
                in.setstate(std::ios::failbit);
                return 0;
        }
    }
};

torsion_status parse_gguf(const char* path, GgufFile* f) {
    GgufRd r;
    r.in.open(utf8_path(path), std::ios::binary);
    if (!r.in) return torsion_fail(TORSION_ERR_IO, "qwen4exp: cannot open %s", path);
    if (r.get<uint32_t>() != 0x46554747u || r.get<uint32_t>() < 2) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: %s is not a GGUF v2+ file", path);
    }
    const uint64_t n_tensors = r.get<uint64_t>();
    const uint64_t n_kv = r.get<uint64_t>();
    for (uint64_t i = 0; i < n_kv && r.in; ++i) {
        const std::string key = r.str();
        const uint32_t vtype = r.get<uint32_t>();
        double d = 0.0;
        uint64_t u = 0;
        std::string s;
        std::vector<uint64_t> arr;
        const int kind = r.read_value(vtype, &d, &u, &s, &arr);
        if (kind == 1) {
            f->num[key] = d;
            f->u64[key] = u;
        } else if (kind == 2) {
            f->str[key] = std::move(s);
        } else if (kind == 3) {
            f->arr_u64[key] = std::move(arr);
        }
    }
    for (uint64_t i = 0; i < n_tensors && r.in; ++i) {
        const std::string name = r.str();
        GgufTensor t;
        const uint32_t nd = r.get<uint32_t>();
        if (nd > 4) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: tensor %s has %u dims", name.c_str(), nd);
        t.dims.resize(nd);
        for (uint32_t k = 0; k < nd; ++k) t.dims[k] = r.get<uint64_t>();
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        f->tensors[name] = std::move(t);
    }
    if (!r.in) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: truncated GGUF header in %s", path);

    uint64_t align = 32;
    auto it = f->num.find("general.alignment");
    if (it != f->num.end()) {
        const double a = it->second;
        if (!(a >= 1.0 && a <= (1 << 20)) || a != static_cast<double>(static_cast<uint64_t>(a))) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: invalid general.alignment %g", a);
        }
        align = static_cast<uint64_t>(a);
    }
    const uint64_t end = static_cast<uint64_t>(r.in.tellg());
    f->data_offset = (end + align - 1) / align * align;
    return TORSION_OK;
}

// ======================================================================================================
// Model hyperparameters & metadata validation (facts §1)

struct HParams {
    int n_layers = 40;
    int vocab = 248320;
    int d_model = kD;
    int hc = kHc;
    int low_rank = kLowRank;
    int gdn_hk = kGdnHk;
    int gdn_hv = kGdnHv;
    int gdn_dk = kGdnDk;
    int qsa_hq = kQsaHq;
    int qsa_hkv = kQsaHkv;
    int qsa_hd = kQsaHd;
    int rope_rot = kQsaRot;
    float rope_theta = 1e7f;
    float eps = 1e-6f;
    int n_experts = kMoeExperts;
    int n_used = kMoeTopK;
    int moe_ffn = kMoeFfn;
    int idx_heads = kIdxHeads;
    int idx_dim = kIdxDim;
    int idx_top_k_blocks = kIdxTopK;
    int ple_layer = 1;
    int32_t ple_eos_id = 248044;
    uint64_t ple_mult[3] = {0, 0, 0};
    uint64_t ple_offsets[16] = {};
    uint64_t ple_vocabs[16] = {};
    std::vector<bool> recurrent;  // [n_layers]
    int n_gdn = 0;
    int n_qsa = 0;
};

torsion_status parse_hparams(const GgufFile& f, HParams* hp) {
    auto arch_it = f.str.find("general.architecture");
    if (arch_it == f.str.end() || arch_it->second != "qwen4exp") {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: expected architecture qwen4exp, got %s",
                            arch_it == f.str.end() ? "<missing>" : arch_it->second.c_str());
    }
    const int block_count = static_cast<int>(f.get_num("qwen4exp.block_count", 0));
    int nextn = static_cast<int>(f.get_num("qwen4exp.nextn_predict_layers", -1));
    if (nextn < 0) {
        nextn = f.find("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight") ? 1 : 0;
    }
    hp->n_layers = block_count - nextn;
    if (hp->n_layers <= 0) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: invalid block_count=%d nextn=%d", block_count, nextn);
    }

    const GgufTensor* embd = f.find("token_embd.weight");
    if (!embd || embd->dims.size() < 2) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: missing token_embd.weight");
    }
    hp->d_model = static_cast<int>(embd->dims[0]);
    hp->vocab = static_cast<int>(embd->dims[1]);
    hp->hc = static_cast<int>(f.get_num("qwen4exp.hyper_connection.count", kHc));
    hp->low_rank = static_cast<int>(f.get_num("qwen4exp.hyper_connection.low_rank", kLowRank));
    hp->gdn_hk = static_cast<int>(f.get_num("qwen4exp.ssm.group_count", kGdnHk));
    hp->gdn_hv = static_cast<int>(f.get_num("qwen4exp.ssm.time_step_rank", kGdnHv));
    hp->gdn_dk = static_cast<int>(f.get_num("qwen4exp.ssm.state_size", kGdnDk));
    hp->qsa_hq = static_cast<int>(f.get_num("qwen4exp.attention.head_count", kQsaHq));
    hp->qsa_hkv = static_cast<int>(f.get_num("qwen4exp.attention.head_count_kv", kQsaHkv));
    hp->qsa_hd = static_cast<int>(f.get_num("qwen4exp.attention.key_length", kQsaHd));
    hp->rope_rot = static_cast<int>(f.get_num("qwen4exp.rope.dimension_count", kQsaRot));
    hp->rope_theta = static_cast<float>(f.get_num("qwen4exp.rope.freq_base", 1e7));
    hp->eps = static_cast<float>(f.get_num("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));
    hp->n_experts = static_cast<int>(f.get_num("qwen4exp.expert_count", kMoeExperts));
    hp->n_used = static_cast<int>(f.get_num("qwen4exp.expert_used_count", kMoeTopK));
    hp->moe_ffn = static_cast<int>(f.get_num("qwen4exp.expert_feed_forward_length", kMoeFfn));
    hp->idx_heads = static_cast<int>(f.get_num("qwen4exp.attention.indexer.head_count", kIdxHeads));
    hp->idx_dim = static_cast<int>(f.get_num("qwen4exp.attention.indexer.key_length", kIdxDim));
    const int idx_top_k_tok = static_cast<int>(f.get_num("qwen4exp.attention.indexer.top_k", 2048));
    hp->idx_top_k_blocks = idx_top_k_tok / kIdxPoolSize;

    // Validate exact shape constants compiled into the kernels.
    if (hp->d_model != kD || hp->hc != kHc || hp->low_rank != kLowRank || hp->gdn_hk != kGdnHk ||
        hp->gdn_hv != kGdnHv || hp->gdn_dk != kGdnDk || hp->qsa_hq != kQsaHq || hp->qsa_hkv != kQsaHkv ||
        hp->qsa_hd != kQsaHd || hp->rope_rot != kQsaRot || hp->n_experts != kMoeExperts || hp->n_used != kMoeTopK ||
        hp->moe_ffn != kMoeFfn || hp->idx_heads != kIdxHeads || hp->idx_dim != kIdxDim ||
        hp->idx_top_k_blocks != kIdxTopK) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: unsupported model shape (d=%d hc=%d Hq=%d Hkv=%d E=%d)",
                            hp->d_model, hp->hc, hp->qsa_hq, hp->qsa_hkv, hp->n_experts);
    }

    // Layer schedule: qwen4exp.attention.recurrent_layers (fallback full_attention_interval).
    hp->recurrent.assign(static_cast<size_t>(hp->n_layers), true);
    auto rec_it = f.arr_u64.find("qwen4exp.attention.recurrent_layers");
    if (rec_it != f.arr_u64.end() && static_cast<int>(rec_it->second.size()) >= hp->n_layers) {
        for (int l = 0; l < hp->n_layers; ++l) hp->recurrent[l] = (rec_it->second[l] != 0);
    } else {
        const int interval = static_cast<int>(f.get_num("qwen4exp.full_attention_interval", 4));
        for (int l = 0; l < hp->n_layers; ++l) hp->recurrent[l] = ((l + 1) % interval != 0);
    }
    hp->n_gdn = 0;
    hp->n_qsa = 0;
    for (int l = 0; l < hp->n_layers; ++l) {
        if (hp->recurrent[l]) ++hp->n_gdn;
        else ++hp->n_qsa;
    }

    // PLE metadata (facts §1, §3.6).
    auto ple_layers_it = f.arr_u64.find("qwen4exp.ple.layers");
    hp->ple_layer = (ple_layers_it != f.arr_u64.end() && !ple_layers_it->second.empty())
                        ? static_cast<int>(ple_layers_it->second[0])
                        : 1;
    uint64_t eos_u = 248044;
    f.get_u64("qwen4exp.ple.eos_token_id", &eos_u);
    hp->ple_eos_id = static_cast<int32_t>(eos_u);

    auto m_it = f.arr_u64.find("qwen4exp.ple.layer_multipliers");
    auto o_it = f.arr_u64.find("qwen4exp.ple.head_offsets");
    auto v_it = f.arr_u64.find("qwen4exp.ple.head_vocab_sizes");
    if (m_it == f.arr_u64.end() || m_it->second.size() != 3 || o_it == f.arr_u64.end() || o_it->second.size() != 16 ||
        v_it == f.arr_u64.end() || v_it->second.size() != 16) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: missing PLE metadata arrays");
    }
    for (int i = 0; i < 3; ++i) hp->ple_mult[i] = m_it->second[i];
    for (int i = 0; i < 16; ++i) {
        hp->ple_offsets[i] = o_it->second[i];
        hp->ple_vocabs[i] = v_it->second[i];
    }
    return TORSION_OK;
}

// Host-side PLE n-gram row selection (facts §3.6), identical to akd::ref::ple_rows.
void ple_rows_host(const int32_t* tokens, int rank, const HParams& hp, int32_t rows_out[16]) {
    int32_t ctx[3];
    ctx[0] = tokens[rank];
    bool cut = false;
    for (int s = 1; s <= 2; ++s) {
        const bool is_null = cut || (rank < s);
        const int32_t t = is_null ? 0 : tokens[rank - s];
        cut = cut || is_null || (t == hp.ple_eos_id);
        ctx[s] = cut ? hp.ple_eos_id : t;
    }
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = 0;
        for (int i = 0; i < n; ++i) {
            mixed ^= static_cast<uint64_t>(ctx[i]) * hp.ple_mult[i];
        }
        for (int g = 0; g < 8; ++g) {
            const int h = (n - 2) * 8 + g;
            rows_out[h] = static_cast<int32_t>(mixed % hp.ple_vocabs[h] + hp.ple_offsets[h]);
        }
    }
}

// ======================================================================================================
// GEMV dispatch helpers (ruling M3-R1: llama.cpp-exact q8_1 / f32 GEMV for every matrix product)

template <int code, int NC>
void launch_qgemv_ll_nc(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int K,
                        int ncols, cudaStream_t stream) {
    constexpr int rpb = 4 * akd::qgemv_ll_rows_per_warp(code);
    const dim3 grid((rows + rpb - 1) / rpb, (ncols + NC - 1) / NC);
    akd::k_qgemv_ll<code, NC><<<grid, 128, 0, stream>>>(W, xq, xd, y, ystride, rows, K, ncols);
}

template <int code>
void launch_qgemv_ll_code(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int K,
                          int ncols, int gemv_cols, cudaStream_t stream) {
    if (ncols <= 0) return;
    if (gemv_cols == 1 || ncols == 1) {
        launch_qgemv_ll_nc<code, 1>(W, xq, xd, y, ystride, rows, K, ncols, stream);
        return;
    }
    if (gemv_cols == 2 || ncols == 2) {
        launch_qgemv_ll_nc<code, 2>(W, xq, xd, y, ystride, rows, K, ncols, stream);
        return;
    }
    if (gemv_cols == 4 || (ncols <= 4 && gemv_cols >= ncols)) {
        launch_qgemv_ll_nc<code, 4>(W, xq, xd, y, ystride, rows, K, ncols, stream);
        return;
    }
    if (gemv_cols == 8 || (ncols <= 8 && gemv_cols >= ncols)) {
        launch_qgemv_ll_nc<code, 8>(W, xq, xd, y, ystride, rows, K, ncols, stream);
        return;
    }
    if (gemv_cols == 16 || (ncols <= 16 && gemv_cols >= ncols)) {
        launch_qgemv_ll_nc<code, 16>(W, xq, xd, y, ystride, rows, K, ncols, stream);
        return;
    }
    // Non-power-of-two gemv_cols (e.g. 3, 5..7, 9..15): tile by exact gemv_cols width.
    for (int c0 = 0; c0 < ncols; c0 += gemv_cols) {
        const int nc = std::min(gemv_cols, ncols - c0);
        const int8_t* xqc = xq + static_cast<size_t>(c0) * K;
        const float* xdc = xd + static_cast<size_t>(c0) * (K >> 5);
        float* yc = y + static_cast<size_t>(c0) * ystride;
        if (nc == 1) launch_qgemv_ll_nc<code, 1>(W, xqc, xdc, yc, ystride, rows, K, nc, stream);
        else if (nc == 2) launch_qgemv_ll_nc<code, 2>(W, xqc, xdc, yc, ystride, rows, K, nc, stream);
        else if (nc <= 4) launch_qgemv_ll_nc<code, 4>(W, xqc, xdc, yc, ystride, rows, K, nc, stream);
        else if (nc <= 8) launch_qgemv_ll_nc<code, 8>(W, xqc, xdc, yc, ystride, rows, K, nc, stream);
        else launch_qgemv_ll_nc<code, 16>(W, xqc, xdc, yc, ystride, rows, K, nc, stream);
    }
}

torsion_status launch_qgemv_ll(int code, const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride,
                               int rows, int K, int ncols, int gemv_cols, cudaStream_t stream) {
    switch (code) {
        case akd::kQtQ8_0: launch_qgemv_ll_code<akd::kQtQ8_0>(W, xq, xd, y, ystride, rows, K, ncols, gemv_cols, stream); break;
        case akd::kQtQ4_K: launch_qgemv_ll_code<akd::kQtQ4_K>(W, xq, xd, y, ystride, rows, K, ncols, gemv_cols, stream); break;
        case akd::kQtQ5_K: launch_qgemv_ll_code<akd::kQtQ5_K>(W, xq, xd, y, ystride, rows, K, ncols, gemv_cols, stream); break;
        case akd::kQtQ6_K: launch_qgemv_ll_code<akd::kQtQ6_K>(W, xq, xd, y, ystride, rows, K, ncols, gemv_cols, stream); break;
        case akd::kQtIQ4_XS: launch_qgemv_ll_code<akd::kQtIQ4_XS>(W, xq, xd, y, ystride, rows, K, ncols, gemv_cols, stream); break;
        default: return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: unsupported qgemv type code %d", code);
    }
    return TORSION_OK;
}

template <int code, int NC>
void launch_fgemv_nc(const uint8_t* W, const float* x, float* y, int ystride, int rows, int K, int ncols,
                     cudaStream_t stream) {
    const dim3 grid((rows + 3) / 4, (ncols + NC - 1) / NC);
    akd::k_fgemv<code, NC><<<grid, 128, 0, stream>>>(W, x, y, ystride, rows, K, ncols);
}

template <int code>
void launch_fgemv_code(const uint8_t* W, const float* x, float* y, int ystride, int rows, int K, int ncols,
                       int gemv_cols, cudaStream_t stream) {
    if (ncols <= 0) return;
    if (gemv_cols == 1 || ncols == 1) {
        launch_fgemv_nc<code, 1>(W, x, y, ystride, rows, K, ncols, stream);
        return;
    }
    if (gemv_cols == 2 || ncols == 2) {
        launch_fgemv_nc<code, 2>(W, x, y, ystride, rows, K, ncols, stream);
        return;
    }
    if (gemv_cols == 4 || (ncols <= 4 && gemv_cols >= ncols)) {
        launch_fgemv_nc<code, 4>(W, x, y, ystride, rows, K, ncols, stream);
        return;
    }
    if (gemv_cols == 8 || (ncols <= 8 && gemv_cols >= ncols)) {
        launch_fgemv_nc<code, 8>(W, x, y, ystride, rows, K, ncols, stream);
        return;
    }
    if (gemv_cols == 16 || (ncols <= 16 && gemv_cols >= ncols)) {
        launch_fgemv_nc<code, 16>(W, x, y, ystride, rows, K, ncols, stream);
        return;
    }
    for (int c0 = 0; c0 < ncols; c0 += gemv_cols) {
        const int nc = std::min(gemv_cols, ncols - c0);
        const float* xc = x + static_cast<size_t>(c0) * K;
        float* yc = y + static_cast<size_t>(c0) * ystride;
        if (nc == 1) launch_fgemv_nc<code, 1>(W, xc, yc, ystride, rows, K, nc, stream);
        else if (nc == 2) launch_fgemv_nc<code, 2>(W, xc, yc, ystride, rows, K, nc, stream);
        else if (nc <= 4) launch_fgemv_nc<code, 4>(W, xc, yc, ystride, rows, K, nc, stream);
        else if (nc <= 8) launch_fgemv_nc<code, 8>(W, xc, yc, ystride, rows, K, nc, stream);
        else launch_fgemv_nc<code, 16>(W, xc, yc, ystride, rows, K, nc, stream);
    }
}

void quantize_q8_1_ll(const float* x, int8_t* xq, float* xd, int total_k, cudaStream_t stream) {
    const int n_blocks32 = total_k / 32;
    const int warps_per_cta = 4;
    const int grid = (n_blocks32 + warps_per_cta - 1) / warps_per_cta;
    akd::quantize_q8_1_ll_grid<<<grid, warps_per_cta * 32, 0, stream>>>(x, xq, xd, total_k);
}

// ======================================================================================================
// Engine data structures

struct Mat {
    const uint8_t* w = nullptr;
    int code = -1;
    int rows = 0;
    int K = 0;
};

struct LayerWeights {
    bool recurrent = true;
    // Hyper-connections (facts §3.2)
    const float* hc_attn_norm = nullptr;
    Mat hc_attn_di;  // [8192 -> 260]
    Mat hc_attn_up;  // [256 -> 8192]
    const float* hc_ffn_norm = nullptr;
    Mat hc_ffn_di;   // [8192 -> 260]
    Mat hc_ffn_up;   // [256 -> 8192]

    // GDN (facts §3.7)
    Mat attn_qkv_gate;   // [2048 -> 12288]
    Mat ssm_beta_alpha;  // [2048 -> 64]
    const float* ssm_conv1d = nullptr;  // [8192 * 4]
    const float* ssm_dt_bias = nullptr; // [32]
    const float* ssm_a = nullptr;       // [32]
    const float* ssm_norm = nullptr;    // [128]
    Mat ssm_out;         // [4096 -> 2048]
    float* gdn_conv_state = nullptr;    // [3 * 8192]
    float* gdn_ssm_state = nullptr;     // [32 * 128 * 128]

    // QSA + Indexer (facts §3.8)
    Mat attn_q;       // [2048 -> 8192]
    Mat attn_k;       // [2048 -> 512]
    Mat attn_v;       // [2048 -> 512]
    Mat attn_output;  // [4096 -> 2048]
    const float* attn_q_norm = nullptr;  // [256]
    const float* attn_k_norm = nullptr;  // [256]
    Mat idx_q_proj;   // BF16 [2048 -> 512]
    Mat idx_k_proj;   // BF16 [2048 -> 128]
    const float* idx_q_norm = nullptr;   // [128]
    const float* idx_k_norm = nullptr;   // [128]
    __half* kc = nullptr;         // [max_seq * 2 * 256]
    __half* vc = nullptr;         // [max_seq * 2 * 256]
    __half* idx_raw_k = nullptr;  // [max_seq * 128]
    __half* idx_pool_k = nullptr; // [(max_seq / 4 + 1) * 128]

    // PLE (layer 1 only, facts §3.6)
    Mat ple_key;      // BF16 [2048 -> 8192]
    Mat ple_value;    // BF16 [2048 -> 2048]
    const float* ple_norm_key = nullptr;   // [8192]
    const float* ple_norm_query = nullptr; // [8192]
    const float* ple_norm_conv = nullptr;  // [8192]
    const float* ple_conv_w = nullptr;     // F32 [8192 * 4] (widened from F16 at load)
    float* ple_conv_hist = nullptr;        // [9 * 8192]

    // MoE + Shared expert (facts §3.9)
    Mat router;        // F32 [2048 -> 256]
    Mat sh_gate_inp;   // F32 [2048 -> 1]
    Mat sh_gate;       // Q8_0 [2048 -> 512]
    Mat sh_up;         // Q8_0 [2048 -> 512]
    Mat sh_down;       // Q8_0 [512 -> 2048]

    // Routed expert file layout (shard 0)
    int exp_gate_code = -1;
    int exp_up_code = -1;
    int exp_down_code = -1;
    size_t exp_gate_bytes = 0;
    size_t exp_up_bytes = 0;
    size_t exp_down_bytes = 0;
    size_t exp_total_bytes = 0;
    uint64_t exp_gate_file_off = 0;
    uint64_t exp_up_file_off = 0;
    uint64_t exp_down_file_off = 0;
};

struct CacheSlot {
    int layer = -1;
    int expert = -1;
    uint32_t freq = 0;
    uint64_t last_use = 0;
    bool pinned = false;
};

struct ExpertCache {
    uint8_t* vram_pool = nullptr;
    size_t slot_stride = 0;
    int n_slots = 0;
    std::vector<CacheSlot> slots;
    std::vector<std::array<int, kMoeExperts>> slot_of;          // [n_layers][256] -> slot idx or -1
    std::vector<std::array<uint8_t*, kMoeExperts>> ram_ptr;     // [n_layers][256] -> pinned RAM ptr or nullptr
    std::vector<void*> ram_chunks;                               // cudaHostAlloc chunks to free on destroy
    uint8_t* h_stage[kNumStaging] = {nullptr, nullptr};          // pinned staging buffers for file-tier reads
    cudaEvent_t stage_ev[kNumStaging] = {nullptr, nullptr};
    int stage_cur = 0;
    uint64_t clock = 0;
    uint64_t accesses = 0;
    int aging_interval = kDefaultAging;

    // Stats (torsion_expert_stats)
    uint64_t hits[3] = {0, 0, 0};
    uint64_t bytes_in[3] = {0, 0, 0};
    double stall_ms = 0.0;
    std::vector<std::array<uint64_t, 3>> layer_hits;

    uint8_t* slot_ptr(int slot) const { return vram_pool + static_cast<size_t>(slot) * slot_stride; }

    void maybe_age() {
        ++accesses;
        if (aging_interval > 0 && (accesses % static_cast<uint64_t>(aging_interval)) == 0) {
            for (auto& s : slots) {
                if (s.layer >= 0 && s.freq > 1) s.freq = (s.freq + 1) >> 1;
            }
        }
    }

    int pick_victim() const {
        int best = -1;
        for (int i = 0; i < n_slots; ++i) {
            if (slots[i].pinned) continue;
            if (slots[i].layer < 0) return i;
            if (best < 0 || slots[i].freq < slots[best].freq ||
                (slots[i].freq == slots[best].freq && slots[i].last_use < slots[best].last_use)) {
                best = i;
            }
        }
        return best;
    }
};

struct DeviceAlloc {
    std::vector<void*> ptrs;
    uint64_t total_bytes = 0;

    template <typename T>
    torsion_status alloc(T** out, size_t count, const char* what) {
        const size_t bytes = count * sizeof(T);
        void* p = nullptr;
        const cudaError_t err = cudaMalloc(&p, bytes > 0 ? bytes : 16);
        if (err != cudaSuccess) {
            return torsion_fail(err == cudaErrorMemoryAllocation ? TORSION_ERR_OOM : TORSION_ERR_DEVICE,
                                "qwen4exp: cudaMalloc(%s, %zu B): %s", what, bytes, cudaGetErrorString(err));
        }
        ptrs.push_back(p);
        total_bytes += bytes;
        *out = static_cast<T*>(p);
        return TORSION_OK;
    }

    void free_all() {
        for (void* p : ptrs) cudaFree(p);
        ptrs.clear();
        total_bytes = 0;
    }
};

struct Qwen4Engine {
    HParams hp;
    TunableVals tun;
    int max_seq = 0;
    int dev_id = 0;
    torsion_host_io io{};

    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t copy_done = nullptr;
    cudaEvent_t compute_done = nullptr;

    DeviceAlloc dev;
    std::vector<LayerWeights> layers;

    // Global weights
    Mat output_hc_down;
    Mat output_hc_up;
    const float* output_hc_norm = nullptr;
    Mat lm_head;

    // Pinned host token_embd table
    uint8_t* h_token_embd = nullptr;
    int token_embd_code = -1;
    size_t token_embd_row_bytes = 0;

    // Shard 2 PLE n-gram table metadata (read on demand via io.read_at(1, ...))
    uint64_t ple_table_file_off = 0;
    int ple_table_code = -1;
    size_t ple_row_bytes = 0;
    uint64_t ple_n_rows = 0;

    // Expert cache & tiers
    ExpertCache exp;

    // Device scratch buffers (sized for pf_cols, kMoeBatch, kIdxBatch)
    uint8_t* d_embd_stage = nullptr;
    uint8_t* d_ple_stage = nullptr;
    float* d_R = nullptr;             // [pf_cols * 8192]
    float* d_xn = nullptr;            // [pf_cols * 8192]
    float* d_work_a = nullptr;        // [pf_cols * 12288] (g / qkvz / qg / ple_key+gv)
    float* d_work_b = nullptr;        // [pf_cols * 8192]  (conv_out / ple_nv / q+attn_y / ple_gv)
    float* d_cur = nullptr;           // [pf_cols * 2048]
    float* d_block_out = nullptr;     // [pf_cols * 2048]
    float* d_hc_lo = nullptr;         // [pf_cols * 260]
    float* d_hc_inj = nullptr;        // [pf_cols * 4]
    float* d_gdn_ba = nullptr;        // [pf_cols * 64]
    float* d_gdn_o = nullptr;         // [pf_cols * 4096]
    float* d_qsa_k = nullptr;         // [pf_cols * 512]
    float* d_qsa_v = nullptr;         // [pf_cols * 512]
    float* d_idx_k = nullptr;         // [pf_cols * 128]
    float* d_idx_q = nullptr;         // [pf_cols * 512]
    float* d_idx_q_norm = nullptr;    // [kIdxBatch * 512]
    float* d_idx_scores = nullptr;    // [kIdxBatch * max_pools]
    int32_t* d_idx_picked = nullptr;  // [pf_cols * 512]
    int max_pools = 0;

    int8_t* d_xq = nullptr;           // [pf_cols * 8192]
    float* d_xd = nullptr;            // [pf_cols * 256]

    // MoE scratch
    float* d_router_logits = nullptr; // [pf_cols * 256]
    int32_t* d_route_ids = nullptr;   // [pf_cols * 8]
    float* d_route_w = nullptr;       // [pf_cols * 8]
    float* d_sh_gate = nullptr;       // [pf_cols * 512]
    float* d_sh_up = nullptr;         // [pf_cols * 512]
    float* d_sh_out = nullptr;        // [pf_cols * 2048]
    float* d_sh_logit = nullptr;      // [pf_cols]
    float* d_moe_slot_out = nullptr;  // [kMoeBatch * 8 * 2048]
    int8_t* d_exp_xq = nullptr;       // [kMoeBatch * 2048]
    float* d_exp_xd = nullptr;        // [kMoeBatch * 64]
    float* d_exp_gate = nullptr;      // [kMoeBatch * 512]
    float* d_exp_up = nullptr;        // [kMoeBatch * 512]
    float* d_exp_mid = nullptr;       // [kMoeBatch * 512]
    int8_t* d_exp_mid_q = nullptr;    // [kMoeBatch * 512]
    float* d_exp_mid_d = nullptr;     // [kMoeBatch * 16]
    float* d_exp_down = nullptr;      // [kMoeBatch * 2048]
    int32_t* d_gather_idx = nullptr;  // [kMoeBatch * 8]
    int32_t* d_scatter_slot = nullptr;// [kMoeBatch * 8]

    // Output scratch
    float* d_logits = nullptr;        // [vocab] (1 col at a time for prefill, or up to gemv_cols)
    int32_t* d_argmax = nullptr;      // [16]

    // Pinned host staging buffers
    uint8_t* h_embd_stage = nullptr;
    uint8_t* h_ple_stage = nullptr;
    int32_t* h_route_ids = nullptr;
    int32_t* h_gather_idx = nullptr;
    int32_t* h_scatter_slot = nullptr;
    int32_t* h_argmax = nullptr;

    // Sequence state
    int p = 0;
    std::vector<int32_t> seq_tokens;

    // Profile buckets (0 = prefill, 1 = forward)
    float prof_ms[2] = {0.0f, 0.0f};
    int32_t prof_n[2] = {0, 0};

    ~Qwen4Engine() {
        if (stream) cudaStreamDestroy(stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (copy_done) cudaEventDestroy(copy_done);
        if (compute_done) cudaEventDestroy(compute_done);
        for (int i = 0; i < kNumStaging; ++i) {
            if (exp.stage_ev[i]) cudaEventDestroy(exp.stage_ev[i]);
            if (exp.h_stage[i]) cudaFreeHost(exp.h_stage[i]);
        }
        for (void* c : exp.ram_chunks) cudaFreeHost(c);
        if (h_token_embd) cudaFreeHost(h_token_embd);
        if (h_embd_stage) cudaFreeHost(h_embd_stage);
        if (h_ple_stage) cudaFreeHost(h_ple_stage);
        if (h_route_ids) cudaFreeHost(h_route_ids);
        if (h_gather_idx) cudaFreeHost(h_gather_idx);
        if (h_scatter_slot) cudaFreeHost(h_scatter_slot);
        if (h_argmax) cudaFreeHost(h_argmax);
        dev.free_all();
    }
};

// ======================================================================================================
// VRAM sizing (shared between vram_bytes() and create())

uint64_t calc_non_expert_vram(const GgufFile& f, const HParams& hp, int max_seq, const TunableVals& tun) {
    uint64_t bytes = 0;
    auto add_tensor = [&](const std::string& name) {
        if (const GgufTensor* t = f.find(name)) bytes += t->bytes();
    };

    // Global dense weights
    add_tensor("output.weight");
    add_tensor("output_hc_norm.weight");
    add_tensor("output_hc_down.weight");
    add_tensor("output_hc_up.weight");

    // Per-layer dense weights
    for (int l = 0; l < hp.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_tensor(p + "hc_attn_norm.weight");
        add_tensor(p + "hc_attn_down_inject.weight");
        add_tensor(p + "hc_attn_up.weight");
        add_tensor(p + "hc_ffn_norm.weight");
        add_tensor(p + "hc_ffn_down_inject.weight");
        add_tensor(p + "hc_ffn_up.weight");
        if (hp.recurrent[l]) {
            add_tensor(p + "attn_qkv_gate.weight");
            add_tensor(p + "ssm_beta_alpha.weight");
            add_tensor(p + "ssm_conv1d.weight");
            add_tensor(p + "ssm_dt.bias");
            add_tensor(p + "ssm_a");
            add_tensor(p + "ssm_norm.weight");
            add_tensor(p + "ssm_out.weight");
        } else {
            add_tensor(p + "attn_q.weight");
            add_tensor(p + "attn_k.weight");
            add_tensor(p + "attn_v.weight");
            add_tensor(p + "attn_output.weight");
            add_tensor(p + "attn_q_norm.weight");
            add_tensor(p + "attn_k_norm.weight");
            add_tensor(p + "indexer.q_proj.weight");
            add_tensor(p + "indexer.k_proj.weight");
            add_tensor(p + "indexer.q_norm.weight");
            add_tensor(p + "indexer.k_norm.weight");
        }
        if (l == hp.ple_layer) {
            add_tensor(p + "ple_key.weight");
            add_tensor(p + "ple_value.weight");
            add_tensor(p + "ple_norm_key.weight");
            add_tensor(p + "ple_norm_query.weight");
            add_tensor(p + "ple_norm_conv.weight");
            bytes += static_cast<uint64_t>(kDFlat) * 4 * sizeof(float);  // ple_conv1d widened F16 -> F32
        }
        add_tensor(p + "ffn_gate_inp.weight");
        add_tensor(p + "ffn_gate_inp_shexp.weight");
        add_tensor(p + "ffn_gate_shexp.weight");
        add_tensor(p + "ffn_up_shexp.weight");
        add_tensor(p + "ffn_down_shexp.weight");
    }

    // Attention KV cache + compact indexer cache (facts §4)
    const uint64_t max_pools = static_cast<uint64_t>(max_seq / kIdxPoolSize + 1);
    const uint64_t kv_per_layer = static_cast<uint64_t>(max_seq) * kQsaHkv * kQsaHd * 2 * sizeof(uint16_t);
    const uint64_t idx_per_layer =
        (static_cast<uint64_t>(max_seq) * kIdxDim + max_pools * kIdxDim) * sizeof(uint16_t);
    bytes += static_cast<uint64_t>(hp.n_qsa) * (kv_per_layer + idx_per_layer);

    // Recurrent state: 30 GDN + 1 PLE conv history (facts §4)
    const uint64_t gdn_state_per_layer =
        (static_cast<uint64_t>(3) * kGdnConvC + static_cast<uint64_t>(kGdnHv) * kGdnDk * kGdnDk) * sizeof(float);
    bytes += static_cast<uint64_t>(hp.n_gdn) * gdn_state_per_layer;
    bytes += static_cast<uint64_t>(kPleHist) * kDFlat * sizeof(float);

    // Scratch buffers sized for pf_cols
    const uint64_t T = static_cast<uint64_t>(tun.pf_cols);
    bytes += T * (kDFlat * 2 + 12288 + kDFlat + kD * 2 + 260 + 4 + 64 + kGdnZ + 512 * 3 + 128 + 256 + 512 * 2 + kD + 1) *
             sizeof(float);
    bytes += T * (kDFlat + kDFlat / 32 * sizeof(float));
    bytes += T * (kIdxTopK + kMoeTopK) * sizeof(int32_t);
    bytes += T * kMoeTopK * sizeof(float);
    bytes += T * (2048 + 16 * 136);  // embd + ple staging
    bytes += static_cast<uint64_t>(kIdxBatch) * (kIdxHeads * kIdxDim + max_pools) * sizeof(float);
    bytes += static_cast<uint64_t>(kMoeBatch) * (kMoeTopK * kD * sizeof(float) + kD + 64 * sizeof(float) +
                                                 3 * kMoeFfn * sizeof(float) + kMoeFfn + 16 * sizeof(float) +
                                                 kD * sizeof(float) + 2 * kMoeTopK * sizeof(int32_t));
    bytes += static_cast<uint64_t>(hp.vocab) * sizeof(float);

    // Small CUDA context / alignment headroom (64 MiB)
    bytes += (64ull << 20);
    return bytes;
}

// ======================================================================================================
// Weight upload helpers

torsion_status read_file_exact(std::ifstream& in, uint64_t off, size_t len, void* dst, const char* what) {
    in.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(len));
    if (!in) return torsion_fail(TORSION_ERR_IO, "qwen4exp: read failed for %s (%zu B at %llu)", what, len,
                                 static_cast<unsigned long long>(off));
    return TORSION_OK;
}

torsion_status load_dev_bytes(Qwen4Engine* e, std::ifstream& in, const GgufFile& f, const std::string& name,
                              std::vector<uint8_t>& host_tmp, uint8_t** out_dev, const GgufTensor** out_meta) {
    const GgufTensor* t = f.find(name);
    if (!t) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: missing tensor %s", name.c_str());
    const size_t nbytes = t->bytes();
    if (nbytes == 0) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: unsupported type %u for tensor %s", t->type, name.c_str());
    }
    if (host_tmp.size() < nbytes) host_tmp.resize(nbytes);
    torsion_status st = read_file_exact(in, f.data_offset + t->offset, nbytes, host_tmp.data(), name.c_str());
    if (st != TORSION_OK) return st;
    uint8_t* dp = nullptr;
    st = e->dev.alloc(&dp, nbytes, name.c_str());
    if (st != TORSION_OK) return st;
    st = ck_cuda(cudaMemcpy(dp, host_tmp.data(), nbytes, cudaMemcpyHostToDevice), name.c_str());
    if (st != TORSION_OK) return st;
    *out_dev = dp;
    if (out_meta) *out_meta = t;
    return TORSION_OK;
}

torsion_status load_mat(Qwen4Engine* e, std::ifstream& in, const GgufFile& f, const std::string& name, int expect_K,
                        int expect_rows, std::vector<uint8_t>& host_tmp, Mat* out) {
    uint8_t* dp = nullptr;
    const GgufTensor* t = nullptr;
    torsion_status st = load_dev_bytes(e, in, f, name, host_tmp, &dp, &t);
    if (st != TORSION_OK) return st;
    if (t->dims.size() == 1) {
        if (static_cast<int>(t->dims[0]) != expect_K || expect_rows != 1) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: %s shape mismatch", name.c_str());
        }
    } else if (t->dims.size() >= 2) {
        if (static_cast<int>(t->dims[0]) != expect_K || static_cast<int>(t->dims[1]) != expect_rows) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: %s shape [%llu,%llu], expected [%d,%d]", name.c_str(),
                                static_cast<unsigned long long>(t->dims[0]),
                                static_cast<unsigned long long>(t->dims[1]), expect_K, expect_rows);
        }
    }
    out->w = dp;
    out->code = akd::qt_code(t->type);
    out->K = expect_K;
    out->rows = expect_rows;
    return TORSION_OK;
}

torsion_status load_f32(Qwen4Engine* e, std::ifstream& in, const GgufFile& f, const std::string& name, size_t expect_n,
                        std::vector<uint8_t>& host_tmp, const float** out) {
    uint8_t* dp = nullptr;
    const GgufTensor* t = nullptr;
    torsion_status st = load_dev_bytes(e, in, f, name, host_tmp, &dp, &t);
    if (st != TORSION_OK) return st;
    if (t->type != akd::kGgmlF32 || t->nelems() != expect_n) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: %s expected F32[%zu], got type=%u n=%llu", name.c_str(),
                            expect_n, t->type, static_cast<unsigned long long>(t->nelems()));
    }
    *out = reinterpret_cast<const float*>(dp);
    return TORSION_OK;
}

// ======================================================================================================
// Expert cache & pinned RAM initialization

torsion_status init_expert_tiers(Qwen4Engine* e, const GgufFile& f, const torsion_placement* pl) {
    const int n_layers = e->hp.n_layers;
    size_t max_exp_bytes = 0;

    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const GgufTensor* tg = f.find(p + "ffn_gate_exps.weight");
        const GgufTensor* tu = f.find(p + "ffn_up_exps.weight");
        const GgufTensor* td = f.find(p + "ffn_down_exps.weight");
        if (!tg || !tu || !td) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: missing expert tensors in layer %d", l);
        }
        auto& lw = e->layers[l];
        lw.exp_gate_code = akd::qt_code(tg->type);
        lw.exp_up_code = akd::qt_code(tu->type);
        lw.exp_down_code = akd::qt_code(td->type);
        if (lw.exp_gate_code < 0 || lw.exp_up_code < 0 || lw.exp_down_code < 0) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: unsupported expert quant type in layer %d", l);
        }
        lw.exp_gate_bytes = akd::qt_bytes(lw.exp_gate_code, static_cast<size_t>(kD) * kMoeFfn);
        lw.exp_up_bytes = akd::qt_bytes(lw.exp_up_code, static_cast<size_t>(kD) * kMoeFfn);
        lw.exp_down_bytes = akd::qt_bytes(lw.exp_down_code, static_cast<size_t>(kMoeFfn) * kD);
        lw.exp_total_bytes = lw.exp_gate_bytes + lw.exp_up_bytes + lw.exp_down_bytes;
        lw.exp_gate_file_off = f.data_offset + tg->offset;
        lw.exp_up_file_off = f.data_offset + tu->offset;
        lw.exp_down_file_off = f.data_offset + td->offset;
        if (lw.exp_total_bytes > max_exp_bytes) max_exp_bytes = lw.exp_total_bytes;
    }

    // Align slot stride to 256 bytes (every real slice is already 4096-byte aligned).
    const size_t slot_stride = (max_exp_bytes + 255) & ~size_t(255);
    const uint64_t vram_budget = pl->vram_expert_bytes;
    const uint64_t n_slots_u64 = vram_budget / slot_stride;
    if (n_slots_u64 < 1) {
        return torsion_fail(TORSION_ERR_OOM,
                            "qwen4exp: vram_expert_bytes (%llu) is smaller than one expert slot (%zu)",
                            static_cast<unsigned long long>(vram_budget), slot_stride);
    }
    const int n_slots = static_cast<int>(std::min<uint64_t>(n_slots_u64, static_cast<uint64_t>(n_layers) * kMoeExperts));

    e->exp.slot_stride = slot_stride;
    e->exp.n_slots = n_slots;
    e->exp.aging_interval = e->tun.cache_aging;
    e->exp.slots.resize(static_cast<size_t>(n_slots));
    e->exp.slot_of.resize(static_cast<size_t>(n_layers));
    e->exp.ram_ptr.resize(static_cast<size_t>(n_layers));
    e->exp.layer_hits.resize(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
        e->exp.slot_of[l].fill(-1);
        e->exp.ram_ptr[l].fill(nullptr);
        e->exp.layer_hits[l] = {0, 0, 0};
    }

    torsion_status st = e->dev.alloc(&e->exp.vram_pool, static_cast<size_t>(n_slots) * slot_stride, "vram_expert_pool");
    if (st != TORSION_OK) return st;

    // Pinned staging buffers for file-tier reads (and preloading).
    for (int i = 0; i < kNumStaging; ++i) {
        cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&e->exp.h_stage[i]), slot_stride, cudaHostAllocDefault);
        if (err != cudaSuccess) {
            return torsion_fail(TORSION_ERR_OOM, "qwen4exp: cannot pin %zu B expert staging buffer: %s", slot_stride,
                                cudaGetErrorString(err));
        }
        st = ck_cuda(cudaEventCreateWithFlags(&e->exp.stage_ev[i], cudaEventDisableTiming), "stage_ev");
        if (st != TORSION_OK) return st;
    }

    // Build starting tier map.
    std::vector<uint8_t> tiers(static_cast<size_t>(n_layers) * kMoeExperts, TORSION_TIER_FILE);
    if (pl->expert_tier != nullptr) {
        if (pl->n_moe_layers != n_layers || pl->n_experts != kMoeExperts) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: placement tiers %dx%d, expected %dx%d",
                                pl->n_moe_layers, pl->n_experts, n_layers, kMoeExperts);
        }
        std::memcpy(tiers.data(), pl->expert_tier, tiers.size());
    } else {
        uint64_t rem = pl->ram_expert_bytes;
        for (int l = 0; l < n_layers; ++l) {
            const uint64_t eb = e->layers[l].exp_total_bytes;
            for (int ex = 0; ex < kMoeExperts; ++ex) {
                if (rem >= eb) {
                    tiers[static_cast<size_t>(l) * kMoeExperts + ex] = TORSION_TIER_RAM;
                    rem -= eb;
                }
            }
        }
    }

    // Check that requested RAM-tier experts fit within ram_expert_bytes.
    uint64_t need_ram = 0;
    std::vector<std::pair<int, int>> ram_list;
    std::vector<std::pair<int, int>> vram_list;
    for (int l = 0; l < n_layers; ++l) {
        for (int ex = 0; ex < kMoeExperts; ++ex) {
            const uint8_t t = tiers[static_cast<size_t>(l) * kMoeExperts + ex];
            if (t == TORSION_TIER_RAM) {
                need_ram += e->layers[l].exp_total_bytes;
                ram_list.emplace_back(l, ex);
            } else if (t == TORSION_TIER_VRAM) {
                vram_list.emplace_back(l, ex);
            }
        }
    }
    if (need_ram > pl->ram_expert_bytes) {
        return torsion_fail(TORSION_ERR_OOM,
                            "qwen4exp: RAM tier requests %llu bytes (%zu experts), but ram_expert_bytes is %llu",
                            static_cast<unsigned long long>(need_ram), ram_list.size(),
                            static_cast<unsigned long long>(pl->ram_expert_bytes));
    }

    // Allocate pinned RAM in chunks with graceful smaller-chunk fallback -> clean TORSION_ERR_OOM.
    uint64_t pinned_so_far = 0;
    size_t idx = 0;
    while (idx < ram_list.size()) {
        // Pack up to ~64 MiB of experts into one chunk, falling back to smaller chunks if OS refuses.
        size_t target_cap = 64u << 20;
        uint8_t* chunk_ptr = nullptr;
        size_t chunk_bytes = 0;
        size_t chunk_count = 0;
        while (true) {
            chunk_bytes = 0;
            chunk_count = 0;
            while (idx + chunk_count < ram_list.size()) {
                const size_t eb = e->layers[ram_list[idx + chunk_count].first].exp_total_bytes;
                if (chunk_count > 0 && chunk_bytes + eb > target_cap) break;
                chunk_bytes += eb;
                ++chunk_count;
            }
            const cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&chunk_ptr), chunk_bytes, cudaHostAllocDefault);
            if (err == cudaSuccess) break;
            if (chunk_count == 1) {
                return torsion_fail(
                    TORSION_ERR_OOM,
                    "qwen4exp: pinned RAM allocation failed at %llu / %llu bytes (chunk %zu B): %s",
                    static_cast<unsigned long long>(pinned_so_far), static_cast<unsigned long long>(need_ram),
                    chunk_bytes, cudaGetErrorString(err));
            }
            target_cap = std::max(e->layers[ram_list[idx].first].exp_total_bytes, target_cap / 2);
        }
        e->exp.ram_chunks.push_back(chunk_ptr);
        pinned_so_far += chunk_bytes;

        size_t off = 0;
        for (size_t k = 0; k < chunk_count; ++k) {
            const int l = ram_list[idx + k].first;
            const int ex = ram_list[idx + k].second;
            const auto& lw = e->layers[l];
            uint8_t* dst = chunk_ptr + off;
            st = e->io.read_at(e->io.ctx, 0, lw.exp_gate_file_off + static_cast<uint64_t>(ex) * lw.exp_gate_bytes,
                               lw.exp_gate_bytes, dst);
            if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: read RAM-tier gate L%d E%d failed", l, ex);
            st = e->io.read_at(e->io.ctx, 0, lw.exp_up_file_off + static_cast<uint64_t>(ex) * lw.exp_up_bytes,
                               lw.exp_up_bytes, dst + lw.exp_gate_bytes);
            if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: read RAM-tier up L%d E%d failed", l, ex);
            st = e->io.read_at(e->io.ctx, 0, lw.exp_down_file_off + static_cast<uint64_t>(ex) * lw.exp_down_bytes,
                               lw.exp_down_bytes, dst + lw.exp_gate_bytes + lw.exp_up_bytes);
            if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: read RAM-tier down L%d E%d failed", l, ex);
            e->exp.ram_ptr[l][ex] = dst;
            off += lw.exp_total_bytes;
        }
        idx += chunk_count;
    }

    // Preload TIER_VRAM experts into the VRAM slot pool (up to n_slots).
    int next_slot = 0;
    for (const auto& [l, ex] : vram_list) {
        if (next_slot >= n_slots) break;
        const auto& lw = e->layers[l];
        uint8_t* stage = e->exp.h_stage[0];
        st = e->io.read_at(e->io.ctx, 0, lw.exp_gate_file_off + static_cast<uint64_t>(ex) * lw.exp_gate_bytes,
                           lw.exp_gate_bytes, stage);
        if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: preload VRAM gate L%d E%d failed", l, ex);
        st = e->io.read_at(e->io.ctx, 0, lw.exp_up_file_off + static_cast<uint64_t>(ex) * lw.exp_up_bytes,
                           lw.exp_up_bytes, stage + lw.exp_gate_bytes);
        if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: preload VRAM up L%d E%d failed", l, ex);
        st = e->io.read_at(e->io.ctx, 0, lw.exp_down_file_off + static_cast<uint64_t>(ex) * lw.exp_down_bytes,
                           lw.exp_down_bytes, stage + lw.exp_gate_bytes + lw.exp_up_bytes);
        if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: preload VRAM down L%d E%d failed", l, ex);
        st = ck_cuda(cudaMemcpy(e->exp.slot_ptr(next_slot), stage, lw.exp_total_bytes, cudaMemcpyHostToDevice),
                     "preload VRAM expert");
        if (st != TORSION_OK) return st;
        e->exp.slots[next_slot] = CacheSlot{l, ex, 1, ++e->exp.clock, false};
        e->exp.slot_of[l][ex] = next_slot;
        ++next_slot;
    }

    return TORSION_OK;
}

// ======================================================================================================
// Forward execution helpers

torsion_status run_hc_mix(Qwen4Engine* e, const float* norm_w, const Mat& W_di, const Mat& W_up, bool has_inject,
                          int T) {
    // 1. Per-stream RMSNorm -> d_xn [T][8192]
    k_hc_norm<<<dim3(kHc, T), 256, 0, e->stream>>>(e->d_R, norm_w, e->d_xn, kD, kHc, e->hp.eps);
    // 2. Quantize d_xn to q8_1_ll -> d_xq, d_xd
    quantize_q8_1_ll(e->d_xn, e->d_xq, e->d_xd, T * kDFlat, e->stream);
    // 3. y_raw = W_di * xn -> d_hc_lo [T][260 or 256]
    const int n_di = has_inject ? (kLowRank + kHc) : kLowRank;
    torsion_status st = launch_qgemv_ll(W_di.code, W_di.w, e->d_xq, e->d_xd, e->d_hc_lo, n_di, n_di, kDFlat, T,
                                        e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    // 4. lo = silu(y / 4), inject = y[256..260] / 4 (d_cur temporarily holds lo [T][256])
    k_hc_lo_inject<<<T, 256, 0, e->stream>>>(e->d_hc_lo, n_di, e->d_cur, has_inject ? e->d_hc_inj : nullptr, kHc,
                                             kLowRank);
    // 5. Quantize lo -> g = W_up * lo -> d_work_a [T][8192]
    quantize_q8_1_ll(e->d_cur, e->d_xq, e->d_xd, T * kLowRank, e->stream);
    st = launch_qgemv_ll(W_up.code, W_up.w, e->d_xq, e->d_xd, e->d_work_a, kDFlat, kDFlat, kLowRank, T,
                         e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    // 6. cur = (1/4) * sum_s xn[:,s] * sigmoid(g[:,s]) -> d_cur [T][2048]
    k_hc_finish<<<dim3((kD + 255) / 256, T), 256, 0, e->stream>>>(e->d_xn, e->d_work_a, e->d_cur, kD, kHc);
    return TORSION_OK;
}

torsion_status run_ple(Qwen4Engine* e, const LayerWeights& lw, int pos_base, int T) {
    // 1. Host-side n-gram hash + 16 synchronous reads per token from shard 2 (facts §3.6, ruling M3-R3).
    for (int c = 0; c < T; ++c) {
        int32_t rows[kPleHeads];
        ple_rows_host(e->seq_tokens.data(), pos_base + c, e->hp, rows);
        for (int h = 0; h < kPleHeads; ++h) {
            const uint64_t r = static_cast<uint64_t>(rows[h]);
            if (r >= e->ple_n_rows) {
                return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: PLE row %llu out of range (%llu)",
                                    static_cast<unsigned long long>(r), static_cast<unsigned long long>(e->ple_n_rows));
            }
            uint8_t* dst = e->h_ple_stage + (static_cast<size_t>(c) * kPleHeads + h) * e->ple_row_bytes;
            const torsion_status st =
                e->io.read_at(e->io.ctx, 1, e->ple_table_file_off + r * e->ple_row_bytes, e->ple_row_bytes, dst);
            if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: PLE read_at failed at row %llu",
                                                      static_cast<unsigned long long>(r));
        }
    }
    const size_t stage_bytes = static_cast<size_t>(T) * kPleHeads * e->ple_row_bytes;
    torsion_status st = ck_cuda(
        cudaMemcpyAsync(e->d_ple_stage, e->h_ple_stage, stage_bytes, cudaMemcpyHostToDevice, e->stream), "PLE H2D");
    if (st != TORSION_OK) return st;

    // 2. Dequantize 16 rows/token into d_cur [T][2048].
    k_ple_dequant<<<dim3(kPleHeads, T), kPleHeadDim, 0, e->stream>>>(e->d_ple_stage, e->ple_row_bytes,
                                                                     e->ple_table_code, e->d_cur, kPleHeads,
                                                                     kPleHeadDim);
    // 3. BF16 projections: key = ple_key * e -> d_work_a [T][8192]; value = ple_value * e -> d_block_out [T][2048].
    launch_fgemv_code<akd::kQtBF16>(lw.ple_key.w, e->d_cur, e->d_work_a, kDFlat, kDFlat, kD, T, e->tun.gemv_cols,
                                    e->stream);
    launch_fgemv_code<akd::kQtBF16>(lw.ple_value.w, e->d_cur, e->d_block_out, kD, kD, kD, T, e->tun.gemv_cols,
                                    e->stream);
    // 4. Per-stream gate, gv -> d_xn [T][8192], nv -> d_work_b [T][8192].
    k_ple_gate_nv<<<dim3(kHc, T), 256, 0, e->stream>>>(e->d_R, e->d_work_a, e->d_block_out, lw.ple_norm_key,
                                                       lw.ple_norm_query, lw.ple_norm_conv, e->d_xn, e->d_work_b, kD,
                                                       kHc, e->hp.eps);
    // 5. Dilation-3 depthwise conv over 9-token history + R = R + gv + silu(conv).
    k_ple_conv_add<<<(kDFlat + 255) / 256, 256, 0, e->stream>>>(e->d_R, e->d_xn, e->d_work_b, lw.ple_conv_w,
                                                                lw.ple_conv_hist, kDFlat, T);
    return TORSION_OK;
}

torsion_status run_gdn(Qwen4Engine* e, const LayerWeights& lw, int T) {
    // Quantize block input d_cur [T][2048] -> q8_1_ll.
    quantize_q8_1_ll(e->d_cur, e->d_xq, e->d_xd, T * kD, e->stream);
    // qkvz = attn_qkv_gate * a -> d_work_a [T][12288]
    torsion_status st = launch_qgemv_ll(lw.attn_qkv_gate.code, lw.attn_qkv_gate.w, e->d_xq, e->d_xd, e->d_work_a,
                                        kGdnConvC + kGdnZ, kGdnConvC + kGdnZ, kD, T, e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    // ba = ssm_beta_alpha * a -> d_gdn_ba [T][64] (beta 0..31, alpha 32..63)
    st = launch_qgemv_ll(lw.ssm_beta_alpha.code, lw.ssm_beta_alpha.w, e->d_xq, e->d_xd, e->d_gdn_ba, 2 * kGdnHv,
                         2 * kGdnHv, kD, T, e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    // Causal conv k=4 + SiLU -> d_work_b [T][8192]
    k_gdn_conv<<<(kGdnConvC + 255) / 256, 256, 0, e->stream>>>(e->d_work_a, kGdnConvC + kGdnZ, lw.gdn_conv_state,
                                                               lw.ssm_conv1d, e->d_work_b, kGdnConvC, T);
    // Gated delta rule -> d_gdn_o [T][4096]
    k_gdn_delta<<<dim3(kGdnHv, kGdnDk / kGdnRows), 256, 0, e->stream>>>(e->d_work_b, kGdnConvC, e->d_gdn_ba,
                                                                       lw.ssm_dt_bias, lw.ssm_a, lw.gdn_ssm_state,
                                                                       e->d_gdn_o, kGdnZ, kGdnHk, kGdnHv, e->hp.eps, T);
    // RMSNorm(o) * ssm_norm * sigmoid(z) -> d_work_b [T][4096]
    k_gdn_gated_norm<<<dim3(kGdnHv, T), kGdnDk, 0, e->stream>>>(e->d_gdn_o, e->d_work_a, kGdnConvC + kGdnZ, kGdnConvC,
                                                                lw.ssm_norm, e->d_work_b, kGdnZ, e->hp.eps);
    // Quantize y -> out = ssm_out * y -> d_block_out [T][2048]
    quantize_q8_1_ll(e->d_work_b, e->d_xq, e->d_xd, T * kGdnZ, e->stream);
    return launch_qgemv_ll(lw.ssm_out.code, lw.ssm_out.w, e->d_xq, e->d_xd, e->d_block_out, kD, kD, kGdnZ, T,
                           e->tun.gemv_cols, e->stream);
}

torsion_status run_qsa(Qwen4Engine* e, const LayerWeights& lw, int pos_base, int T) {
    // 1. Q, K, V projections (Q8_0) + indexer K (BF16 on f32 d_cur).
    quantize_q8_1_ll(e->d_cur, e->d_xq, e->d_xd, T * kD, e->stream);
    torsion_status st = launch_qgemv_ll(lw.attn_q.code, lw.attn_q.w, e->d_xq, e->d_xd, e->d_work_a, kQsaHq * 2 * kQsaHd,
                                        kQsaHq * 2 * kQsaHd, kD, T, e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    st = launch_qgemv_ll(lw.attn_k.code, lw.attn_k.w, e->d_xq, e->d_xd, e->d_qsa_k, kQsaHkv * kQsaHd, kQsaHkv * kQsaHd,
                         kD, T, e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    st = launch_qgemv_ll(lw.attn_v.code, lw.attn_v.w, e->d_xq, e->d_xd, e->d_qsa_v, kQsaHkv * kQsaHd, kQsaHkv * kQsaHd,
                         kD, T, e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    launch_fgemv_code<akd::kQtBF16>(lw.idx_k_proj.w, e->d_cur, e->d_idx_k, kIdxDim, kIdxDim, kD, T, e->tun.gemv_cols,
                                    e->stream);

    // 2. Q/K RMSNorm + partial NeoX RoPE + fp16 KV store (d_work_b[0..T*4096) holds normed/RoPE'd Q).
    float* d_q_out = e->d_work_b;
    float* d_attn_y = e->d_gdn_o;  // [pf_cols * 4096]
    k_qsa_prep<<<dim3((kQsaHq + kQsaHkv + 7) / 8, T), 256, 0, e->stream>>>(
        e->d_work_a, e->d_qsa_k, e->d_qsa_v, lw.attn_q_norm, lw.attn_k_norm, d_q_out, lw.kc, lw.vc, pos_base, kQsaHq,
        kQsaHkv, e->hp.eps, e->hp.rope_theta, e->hp.rope_rot, e->max_seq);

    // 3. Store raw indexer keys as fp16 and form pooled keys for every block completed in [pos_base, pos_base + T).
    k_idx_store_raw<<<T, kIdxDim, 0, e->stream>>>(e->d_idx_k, lw.idx_raw_k, pos_base, e->max_seq);
    const int b_start = pos_base / kIdxPoolSize;
    const int b_end = std::min(pos_base + T, e->max_seq) / kIdxPoolSize;
    if (b_end > b_start) {
        k_idx_pool_blocks<<<b_end - b_start, kIdxDim, 0, e->stream>>>(
            lw.idx_raw_k, lw.idx_k_norm, lw.idx_pool_k, b_start, e->hp.eps, e->hp.rope_theta, e->hp.rope_rot);
    }

    // 4. Sparse indexer scoring + deterministic top-512 block selection for ranks >= 2051 (n_pool > 512).
    const int first_sparse_rank = kIdxTopK * kIdxPoolSize + kIdxPoolSize - 1;  // 2051
    const int c_sparse_start = std::max(0, first_sparse_rank - pos_base);
    const int n_sparse = T - c_sparse_start;
    const int32_t* picked_ptr = nullptr;
    if (n_sparse > 0) {
        // Compute indexer.q_proj only for the sparse columns.
        launch_fgemv_code<akd::kQtBF16>(lw.idx_q_proj.w, e->d_cur + static_cast<size_t>(c_sparse_start) * kD,
                                        e->d_idx_q + static_cast<size_t>(c_sparse_start) * kIdxHeads * kIdxDim,
                                        kIdxHeads * kIdxDim, kIdxHeads * kIdxDim, kD, n_sparse, e->tun.gemv_cols,
                                        e->stream);
        for (int s0 = 0; s0 < n_sparse; s0 += kIdxBatch) {
            const int nb = std::min(kIdxBatch, n_sparse - s0);
            const int c0 = c_sparse_start + s0;
            const int pos0 = pos_base + c0;
            const int max_n_pool = (pos0 + nb) / kIdxPoolSize;
            k_idx_q_prep<<<dim3(kIdxHeads, nb), kIdxDim, 0, e->stream>>>(
                e->d_idx_q, lw.idx_q_norm, e->d_idx_q_norm, c0, pos_base, e->hp.eps, e->hp.rope_theta, e->hp.rope_rot);
            k_idx_score<<<dim3((max_n_pool + 7) / 8, nb), 256, 0, e->stream>>>(
                e->d_idx_q_norm, lw.idx_pool_k, e->d_idx_scores, e->max_pools, pos0, nb);
            k_idx_topk<<<nb, 256, 0, e->stream>>>(e->d_idx_scores, e->max_pools,
                                                  e->d_idx_picked + static_cast<size_t>(s0) * kIdxTopK, pos0);
        }
        picked_ptr = e->d_idx_picked;
    }

    // 5. Dense/sparse GQA-8 attention + sigmoid gate -> d_attn_y [T][4096].
    k_qsa_attn<<<dim3(kQsaHq, T), 256, 0, e->stream>>>(d_q_out, e->d_work_a, lw.kc, lw.vc, picked_ptr, c_sparse_start,
                                                       d_attn_y, pos_base, kQsaHq, kQsaHkv, e->max_seq);

    // 6. Output projection: attn_output * y -> d_block_out [T][2048].
    quantize_q8_1_ll(d_attn_y, e->d_xq, e->d_xd, T * kQsaHq * kQsaHd, e->stream);
    return launch_qgemv_ll(lw.attn_output.code, lw.attn_output.w, e->d_xq, e->d_xd, e->d_block_out, kD, kD,
                           kQsaHq * kQsaHd, T, e->tun.gemv_cols, e->stream);
}

torsion_status run_moe(Qwen4Engine* e, int l, int T) {
    const auto& lw = e->layers[l];

    // 1. Router (F32 GEMV + fused softmax/top-8/normalize) and async copy of routed ids to host.
    launch_fgemv_code<akd::kQtF32>(lw.router.w, e->d_cur, e->d_router_logits, kMoeExperts, kMoeExperts, kD, T,
                                   e->tun.gemv_cols, e->stream);
    k_moe_router<<<T, kMoeExperts, 0, e->stream>>>(e->d_router_logits, e->d_route_ids, e->d_route_w);
    torsion_status st = ck_cuda(cudaMemcpyAsync(e->h_route_ids, e->d_route_ids,
                                                static_cast<size_t>(T) * kMoeTopK * sizeof(int32_t),
                                                cudaMemcpyDeviceToHost, e->stream),
                                "route_ids D2H");
    if (st != TORSION_OK) return st;

    // 2. Shared expert (overlaps with route_ids D2H on compute_stream).
    // Note: keep d_xq / d_xd quantized from d_cur [T][2048] for routed experts too!
    quantize_q8_1_ll(e->d_cur, e->d_xq, e->d_xd, T * kD, e->stream);
    st = launch_qgemv_ll(lw.sh_gate.code, lw.sh_gate.w, e->d_xq, e->d_xd, e->d_sh_gate, kMoeFfn, kMoeFfn, kD, T,
                         e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    st = launch_qgemv_ll(lw.sh_up.code, lw.sh_up.w, e->d_xq, e->d_xd, e->d_sh_up, kMoeFfn, kMoeFfn, kD, T,
                         e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    const size_t sh_n = static_cast<size_t>(T) * kMoeFfn;
    k_silu_mul_flat<<<(sh_n + 255) / 256, 256, 0, e->stream>>>(e->d_sh_gate, e->d_sh_up, e->d_sh_gate, sh_n);
    // Use d_work_b as temporary q8_1 buffer for shared expert down proj so d_xq/d_xd of d_cur stay intact!
    int8_t* sh_mid_q = reinterpret_cast<int8_t*>(e->d_work_b);
    float* sh_mid_d = reinterpret_cast<float*>(sh_mid_q + ((sh_n + 255) & ~size_t(255)));
    quantize_q8_1_ll(e->d_sh_gate, sh_mid_q, sh_mid_d, static_cast<int>(sh_n), e->stream);
    st = launch_qgemv_ll(lw.sh_down.code, lw.sh_down.w, sh_mid_q, sh_mid_d, e->d_sh_out, kD, kD, kMoeFfn, T,
                         e->tun.gemv_cols, e->stream);
    if (st != TORSION_OK) return st;
    launch_fgemv_code<akd::kQtF32>(lw.sh_gate_inp.w, e->d_cur, e->d_sh_logit, 1, 1, kD, T, e->tun.gemv_cols, e->stream);

    // Wait for route_ids on host (also guarantees any prior layer's expert GEMVs finished before slot eviction).
    st = ck_cuda(cudaStreamSynchronize(e->stream), "sync route_ids");
    if (st != TORSION_OK) return st;

    // 3. Process routed experts in sub-batches of kMoeBatch columns (exact selection-order accumulation).
    std::array<std::vector<std::pair<int32_t, int32_t>>, kMoeExperts> groups;
    int h_pair_cursor = 0;  // disjoint slice per wave across the whole chunk (size <= T * kMoeTopK)
    for (int c0 = 0; c0 < T; c0 += kMoeBatch) {
        const int sub_T = std::min(kMoeBatch, T - c0);
        for (auto& g : groups) g.clear();
        for (int sc = 0; sc < sub_T; ++sc) {
            const int c = c0 + sc;
            for (int r = 0; r < kMoeTopK; ++r) {
                const int ex = e->h_route_ids[static_cast<size_t>(c) * kMoeTopK + r];
                groups[ex].emplace_back(c, sc * kMoeTopK + r);
            }
        }

        std::vector<int> active;
        active.reserve(kMoeExperts);
        for (int ex = 0; ex < kMoeExperts; ++ex) {
            if (!groups[ex].empty()) active.push_back(ex);
        }

        const int wave_cap = e->exp.n_slots;
        for (size_t w0 = 0; w0 < active.size(); w0 += static_cast<size_t>(wave_cap)) {
            const size_t w1 = std::min(active.size(), w0 + static_cast<size_t>(wave_cap));
            bool copied_any = false;
            bool need_compute_wait_before_evict = (c0 > 0 || w0 > 0);
            bool waited_compute_for_evict = false;

            const auto stall_t0 = std::chrono::steady_clock::now();
            bool had_stall = false;

            // Pack gather/scatter index lists for every expert in this wave into a disjoint slice of pinned host RAM.
            const int wave_host_base = h_pair_cursor;
            std::vector<int> wave_off(w1 - w0);
            int total_pairs = 0;
            for (size_t wi = w0; wi < w1; ++wi) {
                const int ex = active[wi];
                const auto& g = groups[ex];
                const uint64_t cnt = static_cast<uint64_t>(g.size());
                wave_off[wi - w0] = total_pairs;
                for (const auto& [col, dst_slot] : g) {
                    e->h_gather_idx[wave_host_base + total_pairs] = col;
                    e->h_scatter_slot[wave_host_base + total_pairs] = dst_slot;
                    ++total_pairs;
                }

                int slot = e->exp.slot_of[l][ex];
                if (slot >= 0) {
                    // VRAM cache hit
                    e->exp.hits[TORSION_TIER_VRAM] += cnt;
                    e->exp.layer_hits[l][TORSION_TIER_VRAM] += cnt;
                    e->exp.bytes_in[TORSION_TIER_VRAM] += lw.exp_total_bytes;
                    e->exp.slots[slot].freq += 1;
                    e->exp.slots[slot].last_use = ++e->exp.clock;
                    e->exp.slots[slot].pinned = true;
                    e->exp.maybe_age();
                    continue;
                }

                // Cache miss: ensure compute_stream is done with any slot we might evict in multi-subbatch/wave.
                if (need_compute_wait_before_evict && !waited_compute_for_evict) {
                    st = ck_cuda(cudaEventRecord(e->compute_done, e->stream), "record compute_done");
                    if (st != TORSION_OK) return st;
                    st = ck_cuda(cudaStreamWaitEvent(e->copy_stream, e->compute_done, 0), "copy wait compute");
                    if (st != TORSION_OK) return st;
                    waited_compute_for_evict = true;
                }

                slot = e->exp.pick_victim();
                if (slot < 0) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: no unpinned VRAM expert slot");
                if (e->exp.slots[slot].layer >= 0) {
                    e->exp.slot_of[e->exp.slots[slot].layer][e->exp.slots[slot].expert] = -1;
                }

                uint8_t* dst_vram = e->exp.slot_ptr(slot);
                uint8_t* ram_src = e->exp.ram_ptr[l][ex];
                had_stall = true;
                if (ram_src != nullptr) {
                    // RAM tier hit -> async H2D copy
                    e->exp.hits[TORSION_TIER_RAM] += 1;
                    e->exp.layer_hits[l][TORSION_TIER_RAM] += 1;
                    e->exp.bytes_in[TORSION_TIER_RAM] += lw.exp_total_bytes;
                    if (cnt > 1) {
                        e->exp.hits[TORSION_TIER_VRAM] += cnt - 1;
                        e->exp.layer_hits[l][TORSION_TIER_VRAM] += cnt - 1;
                    }
                    st = ck_cuda(
                        cudaMemcpyAsync(dst_vram, ram_src, lw.exp_total_bytes, cudaMemcpyHostToDevice, e->copy_stream),
                        "RAM->VRAM expert copy");
                    if (st != TORSION_OK) return st;
                } else {
                    // File tier miss -> synchronous read_at into pinned staging buffer -> async H2D copy
                    e->exp.hits[TORSION_TIER_FILE] += 1;
                    e->exp.layer_hits[l][TORSION_TIER_FILE] += 1;
                    e->exp.bytes_in[TORSION_TIER_FILE] += lw.exp_total_bytes;
                    if (cnt > 1) {
                        e->exp.hits[TORSION_TIER_VRAM] += cnt - 1;
                        e->exp.layer_hits[l][TORSION_TIER_VRAM] += cnt - 1;
                    }
                    const int sidx = e->exp.stage_cur;
                    e->exp.stage_cur = (e->exp.stage_cur + 1) % kNumStaging;
                    st = ck_cuda(cudaEventSynchronize(e->exp.stage_ev[sidx]), "wait staging slot");
                    if (st != TORSION_OK) return st;
                    uint8_t* stage = e->exp.h_stage[sidx];
                    st = e->io.read_at(e->io.ctx, 0,
                                       lw.exp_gate_file_off + static_cast<uint64_t>(ex) * lw.exp_gate_bytes,
                                       lw.exp_gate_bytes, stage);
                    if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: file-tier gate read L%d E%d", l, ex);
                    st = e->io.read_at(e->io.ctx, 0, lw.exp_up_file_off + static_cast<uint64_t>(ex) * lw.exp_up_bytes,
                                       lw.exp_up_bytes, stage + lw.exp_gate_bytes);
                    if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: file-tier up read L%d E%d", l, ex);
                    st = e->io.read_at(e->io.ctx, 0,
                                       lw.exp_down_file_off + static_cast<uint64_t>(ex) * lw.exp_down_bytes,
                                       lw.exp_down_bytes, stage + lw.exp_gate_bytes + lw.exp_up_bytes);
                    if (st != TORSION_OK) return torsion_fail(st, "qwen4exp: file-tier down read L%d E%d", l, ex);
                    st = ck_cuda(
                        cudaMemcpyAsync(dst_vram, stage, lw.exp_total_bytes, cudaMemcpyHostToDevice, e->copy_stream),
                        "FILE->VRAM expert copy");
                    if (st != TORSION_OK) return st;
                    st = ck_cuda(cudaEventRecord(e->exp.stage_ev[sidx], e->copy_stream), "record stage_ev");
                    if (st != TORSION_OK) return st;
                }

                e->exp.slots[slot] = CacheSlot{l, ex, 1, ++e->exp.clock, true};
                e->exp.slot_of[l][ex] = slot;
                e->exp.maybe_age();
                copied_any = true;
            }
            h_pair_cursor += total_pairs;

            if (copied_any) {
                st = ck_cuda(cudaEventRecord(e->copy_done, e->copy_stream), "record copy_done");
                if (st != TORSION_OK) return st;
                st = ck_cuda(cudaStreamWaitEvent(e->stream, e->copy_done, 0), "compute wait copy_done");
                if (st != TORSION_OK) return st;
            }
            if (had_stall) {
                st = ck_cuda(cudaEventSynchronize(e->copy_done), "sync copy_done for stall_ms");
                if (st != TORSION_OK) return st;
                const auto stall_t1 = std::chrono::steady_clock::now();
                e->exp.stall_ms += std::chrono::duration<double, std::milli>(stall_t1 - stall_t0).count();
            }

            // Upload gather/scatter indices for the wave.
            st = ck_cuda(cudaMemcpyAsync(e->d_gather_idx, e->h_gather_idx + wave_host_base,
                                         static_cast<size_t>(total_pairs) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                         e->stream),
                         "gather_idx H2D");
            if (st != TORSION_OK) return st;
            st = ck_cuda(cudaMemcpyAsync(e->d_scatter_slot, e->h_scatter_slot + wave_host_base,
                                         static_cast<size_t>(total_pairs) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                         e->stream),
                         "scatter_slot H2D");
            if (st != TORSION_OK) return st;

            // Launch grouped expert GEMVs for every active expert in this wave.
            for (size_t wi = w0; wi < w1; ++wi) {
                const int ex = active[wi];
                const int m = static_cast<int>(groups[ex].size());
                const int off = wave_off[wi - w0];
                const int slot = e->exp.slot_of[l][ex];
                const uint8_t* w_base = e->exp.slot_ptr(slot);
                const uint8_t* w_gate = w_base;
                const uint8_t* w_up = w_base + lw.exp_gate_bytes;
                const uint8_t* w_down = w_base + lw.exp_gate_bytes + lw.exp_up_bytes;

                k_gather_q8_1<<<m, 256, 0, e->stream>>>(e->d_xq, e->d_xd, e->d_gather_idx + off, e->d_exp_xq,
                                                        e->d_exp_xd, kD);
                st = launch_qgemv_ll(lw.exp_gate_code, w_gate, e->d_exp_xq, e->d_exp_xd, e->d_exp_gate, kMoeFfn,
                                     kMoeFfn, kD, m, e->tun.gemv_cols, e->stream);
                if (st != TORSION_OK) return st;
                st = launch_qgemv_ll(lw.exp_up_code, w_up, e->d_exp_xq, e->d_exp_xd, e->d_exp_up, kMoeFfn, kMoeFfn, kD,
                                     m, e->tun.gemv_cols, e->stream);
                if (st != TORSION_OK) return st;
                const size_t mn = static_cast<size_t>(m) * kMoeFfn;
                k_silu_mul_flat<<<(mn + 255) / 256, 256, 0, e->stream>>>(e->d_exp_gate, e->d_exp_up, e->d_exp_mid, mn);
                quantize_q8_1_ll(e->d_exp_mid, e->d_exp_mid_q, e->d_exp_mid_d, static_cast<int>(mn), e->stream);
                st = launch_qgemv_ll(lw.exp_down_code, w_down, e->d_exp_mid_q, e->d_exp_mid_d, e->d_exp_down, kD, kD,
                                     kMoeFfn, m, e->tun.gemv_cols, e->stream);
                if (st != TORSION_OK) return st;
                k_scatter_f32<<<m, 256, 0, e->stream>>>(e->d_exp_down, e->d_scatter_slot + off, e->d_moe_slot_out, kD);
            }

            // Unpin slots from this wave.
            for (size_t wi = w0; wi < w1; ++wi) {
                const int slot = e->exp.slot_of[l][active[wi]];
                if (slot >= 0) e->exp.slots[slot].pinned = false;
            }
        }

        // Exact selection-order weighted sum + shared expert * sigmoid(gate) -> d_block_out[c0..c0+sub_T).
        k_moe_combine_shared<<<dim3((kD + 255) / 256, sub_T), 256, 0, e->stream>>>(
            e->d_moe_slot_out, e->d_route_w, e->d_sh_out, e->d_sh_logit, e->d_block_out, c0, kD);
    }

    return TORSION_OK;
}

// Run one chunk of T tokens at positions [pos_base, pos_base + T).
// If `all_argmax != nullptr`, computes LM head + argmax for all T columns.
// If `last_argmax != nullptr`, computes LM head + argmax for only the final column (T - 1) and optionally
// copies its `vocab` logits to `last_logits`.
torsion_status run_chunk(Qwen4Engine* e, const int32_t* tokens, int T, int pos_base, int32_t* all_argmax,
                         int32_t* last_argmax, float* last_logits) {
    // 1. Stage token_embd rows from pinned host RAM -> device -> init 4-stream residual R.
    for (int c = 0; c < T; ++c) {
        const uint8_t* src = e->h_token_embd + static_cast<size_t>(tokens[c]) * e->token_embd_row_bytes;
        uint8_t* dst = e->h_embd_stage + static_cast<size_t>(c) * e->token_embd_row_bytes;
        std::memcpy(dst, src, e->token_embd_row_bytes);
    }
    torsion_status st = ck_cuda(cudaMemcpyAsync(e->d_embd_stage, e->h_embd_stage,
                                                static_cast<size_t>(T) * e->token_embd_row_bytes,
                                                cudaMemcpyHostToDevice, e->stream),
                                "embd H2D");
    if (st != TORSION_OK) return st;
    k_embed_hc_init<<<T, 256, 0, e->stream>>>(e->d_embd_stage, e->token_embd_row_bytes, e->token_embd_code, e->d_R, kD,
                                              kHc);

    // 2. Run all 40 trunk layers (facts §3.4).
    for (int l = 0; l < e->hp.n_layers; ++l) {
        const auto& lw = e->layers[l];
        if (l == e->hp.ple_layer) {
            st = run_ple(e, lw, pos_base, T);
            if (st != TORSION_OK) return st;
        }
        st = run_hc_mix(e, lw.hc_attn_norm, lw.hc_attn_di, lw.hc_attn_up, true, T);
        if (st != TORSION_OK) return st;
        if (lw.recurrent) {
            st = run_gdn(e, lw, T);
        } else {
            st = run_qsa(e, lw, pos_base, T);
        }
        if (st != TORSION_OK) return st;
        k_hc_combine<<<dim3((kD + 255) / 256, T), 256, 0, e->stream>>>(e->d_R, e->d_block_out, e->d_hc_inj, kD, kHc);

        st = run_hc_mix(e, lw.hc_ffn_norm, lw.hc_ffn_di, lw.hc_ffn_up, true, T);
        if (st != TORSION_OK) return st;
        st = run_moe(e, l, T);
        if (st != TORSION_OK) return st;
        k_hc_combine<<<dim3((kD + 255) / 256, T), 256, 0, e->stream>>>(e->d_R, e->d_block_out, e->d_hc_inj, kD, kHc);
    }

    // 3. Output mixer + LM head (facts §3.5).
    if (all_argmax != nullptr) {
        st = run_hc_mix(e, e->output_hc_norm, e->output_hc_down, e->output_hc_up, false, T);
        if (st != TORSION_OK) return st;
        quantize_q8_1_ll(e->d_cur, e->d_xq, e->d_xd, T * kD, e->stream);
        for (int c = 0; c < T; ++c) {
            st = launch_qgemv_ll(e->lm_head.code, e->lm_head.w, e->d_xq + static_cast<size_t>(c) * kD,
                                 e->d_xd + static_cast<size_t>(c) * (kD >> 5), e->d_logits, e->hp.vocab, e->hp.vocab,
                                 kD, 1, 1, e->stream);
            if (st != TORSION_OK) return st;
            k_argmax_rows<<<1, 256, 0, e->stream>>>(e->d_logits, e->hp.vocab, e->d_argmax);
            st = ck_cuda(cudaMemcpyAsync(e->h_argmax, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream),
                         "argmax D2H");
            if (st != TORSION_OK) return st;
            st = ck_cuda(cudaStreamSynchronize(e->stream), "sync argmax");
            if (st != TORSION_OK) return st;
            all_argmax[c] = e->h_argmax[0];
        }
    } else if (last_argmax != nullptr) {
        // Only run output mixer + LM head on the single final column (T - 1).
        const float* R_last = e->d_R + static_cast<size_t>(T - 1) * kDFlat;
        k_hc_norm<<<dim3(kHc, 1), 256, 0, e->stream>>>(R_last, e->output_hc_norm, e->d_xn, kD, kHc, e->hp.eps);
        quantize_q8_1_ll(e->d_xn, e->d_xq, e->d_xd, kDFlat, e->stream);
        st = launch_qgemv_ll(e->output_hc_down.code, e->output_hc_down.w, e->d_xq, e->d_xd, e->d_hc_lo, kLowRank,
                             kLowRank, kDFlat, 1, 1, e->stream);
        if (st != TORSION_OK) return st;
        k_hc_lo_inject<<<1, 256, 0, e->stream>>>(e->d_hc_lo, kLowRank, e->d_cur, nullptr, kHc, kLowRank);
        quantize_q8_1_ll(e->d_cur, e->d_xq, e->d_xd, kLowRank, e->stream);
        st = launch_qgemv_ll(e->output_hc_up.code, e->output_hc_up.w, e->d_xq, e->d_xd, e->d_work_a, kDFlat, kDFlat,
                             kLowRank, 1, 1, e->stream);
        if (st != TORSION_OK) return st;
        k_hc_finish<<<dim3((kD + 255) / 256, 1), 256, 0, e->stream>>>(e->d_xn, e->d_work_a, e->d_cur, kD, kHc);
        quantize_q8_1_ll(e->d_cur, e->d_xq, e->d_xd, kD, e->stream);
        st = launch_qgemv_ll(e->lm_head.code, e->lm_head.w, e->d_xq, e->d_xd, e->d_logits, e->hp.vocab, e->hp.vocab, kD,
                             1, 1, e->stream);
        if (st != TORSION_OK) return st;
        k_argmax_rows<<<1, 256, 0, e->stream>>>(e->d_logits, e->hp.vocab, e->d_argmax);
        st = ck_cuda(cudaMemcpyAsync(e->h_argmax, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream),
                     "prefill argmax D2H");
        if (st != TORSION_OK) return st;
        if (last_logits != nullptr) {
            st = ck_cuda(cudaMemcpyAsync(last_logits, e->d_logits, static_cast<size_t>(e->hp.vocab) * sizeof(float),
                                         cudaMemcpyDeviceToHost, e->stream),
                         "prefill logits D2H");
            if (st != TORSION_OK) return st;
        }
        st = ck_cuda(cudaStreamSynchronize(e->stream), "sync prefill");
        if (st != TORSION_OK) return st;
        *last_argmax = e->h_argmax[0];
    }

    return ck_cuda(cudaGetLastError(), "run_chunk");
}

torsion_status reset_sequence(Qwen4Engine* e) {
    for (int l = 0; l < e->hp.n_layers; ++l) {
        auto& lw = e->layers[l];
        if (lw.recurrent) {
            torsion_status st = ck_cuda(
                cudaMemsetAsync(lw.gdn_conv_state, 0, static_cast<size_t>(3) * kGdnConvC * sizeof(float), e->stream),
                "zero gdn_conv_state");
            if (st != TORSION_OK) return st;
            st = ck_cuda(cudaMemsetAsync(lw.gdn_ssm_state, 0,
                                         static_cast<size_t>(kGdnHv) * kGdnDk * kGdnDk * sizeof(float), e->stream),
                         "zero gdn_ssm_state");
            if (st != TORSION_OK) return st;
        }
        if (l == e->hp.ple_layer) {
            torsion_status st = ck_cuda(
                cudaMemsetAsync(lw.ple_conv_hist, 0, static_cast<size_t>(kPleHist) * kDFlat * sizeof(float), e->stream),
                "zero ple_conv_hist");
            if (st != TORSION_OK) return st;
        }
    }
    e->p = 0;
    e->seq_tokens.clear();
    return TORSION_OK;
}

// ======================================================================================================
// Engine ABI v3 entry points

torsion_status q4_vram_bytes(const char* gguf, int32_t max_seq, const int32_t* tunables,
                             const torsion_placement* /*placement*/, uint64_t* out) {
    return torsion_guard([&]() -> torsion_status {
        if (!gguf || !out || max_seq < 1) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: vram_bytes invalid arguments");
        }
        TunableVals tun;
        torsion_status st = parse_tunables(tunables, &tun);
        if (st != TORSION_OK) return st;
        GgufFile f;
        st = parse_gguf(gguf, &f);
        if (st != TORSION_OK) return st;
        HParams hp;
        st = parse_hparams(f, &hp);
        if (st != TORSION_OK) return st;
        *out = calc_non_expert_vram(f, hp, max_seq, tun);
        return TORSION_OK;
    });
}

torsion_status q4_create(const char* gguf, int32_t max_seq, const int32_t* tunables, const torsion_placement* placement,
                         const torsion_host_io* io, torsion_engine** out, torsion_model_info* info) {
    return torsion_guard([&]() -> torsion_status {
        if (!gguf || !out || !info || max_seq < 1) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: create invalid arguments");
        }
        if (!placement || !io || !io->read_at || placement->n_files < 2 || !placement->files || !placement->files[0] ||
            !placement->files[1]) {
            return torsion_fail(TORSION_ERR_INVALID,
                                "qwen4exp: create requires a 2-shard placement and torsion_host_io");
        }
        bool expected = false;
        if (!g_alive.compare_exchange_strong(expected, true)) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: only one live instance per process is allowed");
        }
        struct AliveGuard {
            bool release = true;
            ~AliveGuard() {
                if (release) g_alive.store(false);
            }
        } alive_guard;

        TunableVals tun;
        torsion_status st = parse_tunables(tunables, &tun);
        if (st != TORSION_OK) return st;

        int dev = 0;
        cudaDeviceProp prop{};
        st = ck_cuda(cudaGetDevice(&dev), "cudaGetDevice");
        if (st != TORSION_OK) return st;
        st = ck_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
        if (st != TORSION_OK) return st;
        if (prop.major * 10 + prop.minor < 80) {
            return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: requires sm_80+, found sm_%d%d", prop.major,
                                prop.minor);
        }

        GgufFile f1, f2;
        st = parse_gguf(gguf, &f1);
        if (st != TORSION_OK) return st;
        st = parse_gguf(placement->files[1], &f2);
        if (st != TORSION_OK) return st;

        auto e = std::make_unique<Qwen4Engine>();
        e->tun = tun;
        e->max_seq = max_seq;
        e->dev_id = dev;
        e->io = *io;
        st = parse_hparams(f1, &e->hp);
        if (st != TORSION_OK) return st;

        // Shard 2 PLE n-gram table metadata (facts §2.1, §2.3, §3.6).
        const GgufTensor* ple_t = f2.find("per_layer_token_embd.weight");
        if (!ple_t || ple_t->dims.size() < 2 || ple_t->dims[0] != kPleHeadDim) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: shard 2 missing per_layer_token_embd.weight [128, N]");
        }
        e->ple_table_code = akd::qt_code(ple_t->type);
        if (e->ple_table_code < 0) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: unsupported PLE table type %u", ple_t->type);
        }
        e->ple_row_bytes = akd::qt_bytes(e->ple_table_code, kPleHeadDim);
        e->ple_n_rows = ple_t->dims[1];
        e->ple_table_file_off = f2.data_offset + ple_t->offset;

        st = ck_cuda(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking), "create stream");
        if (st != TORSION_OK) return st;
        st = ck_cuda(cudaStreamCreateWithFlags(&e->copy_stream, cudaStreamNonBlocking), "create copy_stream");
        if (st != TORSION_OK) return st;
        st = ck_cuda(cudaEventCreateWithFlags(&e->copy_done, cudaEventDisableTiming), "create copy_done");
        if (st != TORSION_OK) return st;
        st = ck_cuda(cudaEventCreateWithFlags(&e->compute_done, cudaEventDisableTiming), "create compute_done");
        if (st != TORSION_OK) return st;

        // Open shard 1 once to load dense weights & pinned token_embd.
        std::ifstream in1(utf8_path(gguf), std::ios::binary);
        if (!in1) return torsion_fail(TORSION_ERR_IO, "qwen4exp: cannot reopen %s", gguf);

        // Pin token_embd in host RAM (facts §2.3, §4: 350 MB Q5_K or 417 MB Q6_K).
        const GgufTensor* embd_t = f1.find("token_embd.weight");
        e->token_embd_code = akd::qt_code(embd_t->type);
        e->token_embd_row_bytes = akd::qt_bytes(e->token_embd_code, kD);
        const size_t embd_bytes = embd_t->bytes();
        cudaError_t herr = cudaHostAlloc(reinterpret_cast<void**>(&e->h_token_embd), embd_bytes, cudaHostAllocDefault);
        if (herr != cudaSuccess) {
            return torsion_fail(TORSION_ERR_OOM, "qwen4exp: cannot pin token_embd (%zu B): %s", embd_bytes,
                                cudaGetErrorString(herr));
        }
        st = read_file_exact(in1, f1.data_offset + embd_t->offset, embd_bytes, e->h_token_embd, "token_embd.weight");
        if (st != TORSION_OK) return st;

        std::vector<uint8_t> tmp;
        // Global dense weights
        st = load_f32(e.get(), in1, f1, "output_hc_norm.weight", kDFlat, tmp, &e->output_hc_norm);
        if (st != TORSION_OK) return st;
        st = load_mat(e.get(), in1, f1, "output_hc_down.weight", kDFlat, kLowRank, tmp, &e->output_hc_down);
        if (st != TORSION_OK) return st;
        st = load_mat(e.get(), in1, f1, "output_hc_up.weight", kLowRank, kDFlat, tmp, &e->output_hc_up);
        if (st != TORSION_OK) return st;
        st = load_mat(e.get(), in1, f1, "output.weight", kD, e->hp.vocab, tmp, &e->lm_head);
        if (st != TORSION_OK) return st;

        // Trunk layers 0..39
        e->layers.resize(static_cast<size_t>(e->hp.n_layers));
        e->max_pools = max_seq / kIdxPoolSize + 1;

        for (int l = 0; l < e->hp.n_layers; ++l) {
            auto& lw = e->layers[l];
            lw.recurrent = e->hp.recurrent[l];
            const std::string p = "blk." + std::to_string(l) + ".";

            st = load_f32(e.get(), in1, f1, p + "hc_attn_norm.weight", kDFlat, tmp, &lw.hc_attn_norm);
            if (st != TORSION_OK) return st;
            st = load_mat(e.get(), in1, f1, p + "hc_attn_down_inject.weight", kDFlat, kLowRank + kHc, tmp,
                          &lw.hc_attn_di);
            if (st != TORSION_OK) return st;
            st = load_mat(e.get(), in1, f1, p + "hc_attn_up.weight", kLowRank, kDFlat, tmp, &lw.hc_attn_up);
            if (st != TORSION_OK) return st;

            st = load_f32(e.get(), in1, f1, p + "hc_ffn_norm.weight", kDFlat, tmp, &lw.hc_ffn_norm);
            if (st != TORSION_OK) return st;
            st = load_mat(e.get(), in1, f1, p + "hc_ffn_down_inject.weight", kDFlat, kLowRank + kHc, tmp,
                          &lw.hc_ffn_di);
            if (st != TORSION_OK) return st;
            st = load_mat(e.get(), in1, f1, p + "hc_ffn_up.weight", kLowRank, kDFlat, tmp, &lw.hc_ffn_up);
            if (st != TORSION_OK) return st;

            if (lw.recurrent) {
                st = load_mat(e.get(), in1, f1, p + "attn_qkv_gate.weight", kD, kGdnConvC + kGdnZ, tmp,
                              &lw.attn_qkv_gate);
                if (st != TORSION_OK) return st;
                st = load_mat(e.get(), in1, f1, p + "ssm_beta_alpha.weight", kD, 2 * kGdnHv, tmp, &lw.ssm_beta_alpha);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "ssm_conv1d.weight", static_cast<size_t>(4) * kGdnConvC, tmp,
                              &lw.ssm_conv1d);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "ssm_dt.bias", kGdnHv, tmp, &lw.ssm_dt_bias);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "ssm_a", kGdnHv, tmp, &lw.ssm_a);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "ssm_norm.weight", kGdnDk, tmp, &lw.ssm_norm);
                if (st != TORSION_OK) return st;
                st = load_mat(e.get(), in1, f1, p + "ssm_out.weight", kGdnZ, kD, tmp, &lw.ssm_out);
                if (st != TORSION_OK) return st;

                st = e->dev.alloc(&lw.gdn_conv_state, static_cast<size_t>(3) * kGdnConvC, "gdn_conv_state");
                if (st != TORSION_OK) return st;
                st = e->dev.alloc(&lw.gdn_ssm_state, static_cast<size_t>(kGdnHv) * kGdnDk * kGdnDk, "gdn_ssm_state");
                if (st != TORSION_OK) return st;
            } else {
                st = load_mat(e.get(), in1, f1, p + "attn_q.weight", kD, kQsaHq * 2 * kQsaHd, tmp, &lw.attn_q);
                if (st != TORSION_OK) return st;
                st = load_mat(e.get(), in1, f1, p + "attn_k.weight", kD, kQsaHkv * kQsaHd, tmp, &lw.attn_k);
                if (st != TORSION_OK) return st;
                st = load_mat(e.get(), in1, f1, p + "attn_v.weight", kD, kQsaHkv * kQsaHd, tmp, &lw.attn_v);
                if (st != TORSION_OK) return st;
                st = load_mat(e.get(), in1, f1, p + "attn_output.weight", kQsaHq * kQsaHd, kD, tmp, &lw.attn_output);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "attn_q_norm.weight", kQsaHd, tmp, &lw.attn_q_norm);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "attn_k_norm.weight", kQsaHd, tmp, &lw.attn_k_norm);
                if (st != TORSION_OK) return st;

                st = load_mat(e.get(), in1, f1, p + "indexer.q_proj.weight", kD, kIdxHeads * kIdxDim, tmp,
                              &lw.idx_q_proj);
                if (st != TORSION_OK) return st;
                st = load_mat(e.get(), in1, f1, p + "indexer.k_proj.weight", kD, kIdxDim, tmp, &lw.idx_k_proj);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "indexer.q_norm.weight", kIdxDim, tmp, &lw.idx_q_norm);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "indexer.k_norm.weight", kIdxDim, tmp, &lw.idx_k_norm);
                if (st != TORSION_OK) return st;

                st = e->dev.alloc(&lw.kc, static_cast<size_t>(max_seq) * kQsaHkv * kQsaHd, "kv_k");
                if (st != TORSION_OK) return st;
                st = e->dev.alloc(&lw.vc, static_cast<size_t>(max_seq) * kQsaHkv * kQsaHd, "kv_v");
                if (st != TORSION_OK) return st;
                st = e->dev.alloc(&lw.idx_raw_k, static_cast<size_t>(max_seq) * kIdxDim, "idx_raw_k");
                if (st != TORSION_OK) return st;
                st = e->dev.alloc(&lw.idx_pool_k, static_cast<size_t>(e->max_pools) * kIdxDim, "idx_pool_k");
                if (st != TORSION_OK) return st;
            }

            if (l == e->hp.ple_layer) {
                st = load_mat(e.get(), in1, f1, p + "ple_key.weight", kD, kDFlat, tmp, &lw.ple_key);
                if (st != TORSION_OK) return st;
                st = load_mat(e.get(), in1, f1, p + "ple_value.weight", kD, kD, tmp, &lw.ple_value);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "ple_norm_key.weight", kDFlat, tmp, &lw.ple_norm_key);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "ple_norm_query.weight", kDFlat, tmp, &lw.ple_norm_query);
                if (st != TORSION_OK) return st;
                st = load_f32(e.get(), in1, f1, p + "ple_norm_conv.weight", kDFlat, tmp, &lw.ple_norm_conv);
                if (st != TORSION_OK) return st;

                // ple_conv1d.weight is F16 [4, 8192] (facts §2.1): widen to F32 at load.
                const std::string cname = p + "ple_conv1d.weight";
                const GgufTensor* ct = f1.find(cname);
                if (!ct || ct->nelems() != static_cast<uint64_t>(4) * kDFlat) {
                    return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: missing/bad %s", cname.c_str());
                }
                std::vector<float> cw_f32(static_cast<size_t>(4) * kDFlat);
                if (ct->type == akd::kGgmlF16) {
                    std::vector<uint16_t> cw_f16(cw_f32.size());
                    st = read_file_exact(in1, f1.data_offset + ct->offset, cw_f16.size() * 2, cw_f16.data(),
                                         cname.c_str());
                    if (st != TORSION_OK) return st;
                    for (size_t i = 0; i < cw_f32.size(); ++i) cw_f32[i] = host_f16_to_f32(cw_f16[i]);
                } else if (ct->type == akd::kGgmlF32) {
                    st = read_file_exact(in1, f1.data_offset + ct->offset, cw_f32.size() * 4, cw_f32.data(),
                                         cname.c_str());
                    if (st != TORSION_OK) return st;
                } else {
                    return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: unsupported %s type %u", cname.c_str(),
                                        ct->type);
                }
                float* d_cw = nullptr;
                st = e->dev.alloc(&d_cw, cw_f32.size(), "ple_conv_w");
                if (st != TORSION_OK) return st;
                st = ck_cuda(cudaMemcpy(d_cw, cw_f32.data(), cw_f32.size() * sizeof(float), cudaMemcpyHostToDevice),
                             "ple_conv_w H2D");
                if (st != TORSION_OK) return st;
                lw.ple_conv_w = d_cw;
                st = e->dev.alloc(&lw.ple_conv_hist, static_cast<size_t>(kPleHist) * kDFlat, "ple_conv_hist");
                if (st != TORSION_OK) return st;
            }

            // MoE router + shared expert
            st = load_mat(e.get(), in1, f1, p + "ffn_gate_inp.weight", kD, kMoeExperts, tmp, &lw.router);
            if (st != TORSION_OK) return st;
            st = load_mat(e.get(), in1, f1, p + "ffn_gate_inp_shexp.weight", kD, 1, tmp, &lw.sh_gate_inp);
            if (st != TORSION_OK) return st;
            st = load_mat(e.get(), in1, f1, p + "ffn_gate_shexp.weight", kD, kMoeFfn, tmp, &lw.sh_gate);
            if (st != TORSION_OK) return st;
            st = load_mat(e.get(), in1, f1, p + "ffn_up_shexp.weight", kD, kMoeFfn, tmp, &lw.sh_up);
            if (st != TORSION_OK) return st;
            st = load_mat(e.get(), in1, f1, p + "ffn_down_shexp.weight", kMoeFfn, kD, tmp, &lw.sh_down);
            if (st != TORSION_OK) return st;
        }
        in1.close();
        tmp.clear();
        tmp.shrink_to_fit();

        // Scratch buffers sized for pf_cols
        const size_t T = static_cast<size_t>(tun.pf_cols);
        if ((st = e->dev.alloc(&e->d_embd_stage, T * e->token_embd_row_bytes, "d_embd_stage")) ||
            (st = e->dev.alloc(&e->d_ple_stage, T * kPleHeads * e->ple_row_bytes, "d_ple_stage")) ||
            (st = e->dev.alloc(&e->d_R, T * kDFlat, "d_R")) ||
            (st = e->dev.alloc(&e->d_xn, T * kDFlat, "d_xn")) ||
            (st = e->dev.alloc(&e->d_work_a, T * (kGdnConvC + kGdnZ), "d_work_a")) ||
            (st = e->dev.alloc(&e->d_work_b, T * kDFlat, "d_work_b")) ||
            (st = e->dev.alloc(&e->d_cur, T * kD, "d_cur")) ||
            (st = e->dev.alloc(&e->d_block_out, T * kD, "d_block_out")) ||
            (st = e->dev.alloc(&e->d_hc_lo, T * (kLowRank + kHc), "d_hc_lo")) ||
            (st = e->dev.alloc(&e->d_hc_inj, T * kHc, "d_hc_inj")) ||
            (st = e->dev.alloc(&e->d_gdn_ba, T * 2 * kGdnHv, "d_gdn_ba")) ||
            (st = e->dev.alloc(&e->d_gdn_o, T * kGdnZ, "d_gdn_o")) ||
            (st = e->dev.alloc(&e->d_qsa_k, T * kQsaHkv * kQsaHd, "d_qsa_k")) ||
            (st = e->dev.alloc(&e->d_qsa_v, T * kQsaHkv * kQsaHd, "d_qsa_v")) ||
            (st = e->dev.alloc(&e->d_idx_k, T * kIdxDim, "d_idx_k")) ||
            (st = e->dev.alloc(&e->d_idx_q, T * kIdxHeads * kIdxDim, "d_idx_q")) ||
            (st = e->dev.alloc(&e->d_idx_q_norm, static_cast<size_t>(kIdxBatch) * kIdxHeads * kIdxDim, "d_idx_q_norm")) ||
            (st = e->dev.alloc(&e->d_idx_scores, static_cast<size_t>(kIdxBatch) * e->max_pools, "d_idx_scores")) ||
            (st = e->dev.alloc(&e->d_idx_picked, T * kIdxTopK, "d_idx_picked")) ||
            (st = e->dev.alloc(&e->d_xq, T * kDFlat, "d_xq")) ||
            (st = e->dev.alloc(&e->d_xd, T * (kDFlat / 32), "d_xd")) ||
            (st = e->dev.alloc(&e->d_router_logits, T * kMoeExperts, "d_router_logits")) ||
            (st = e->dev.alloc(&e->d_route_ids, T * kMoeTopK, "d_route_ids")) ||
            (st = e->dev.alloc(&e->d_route_w, T * kMoeTopK, "d_route_w")) ||
            (st = e->dev.alloc(&e->d_sh_gate, T * kMoeFfn, "d_sh_gate")) ||
            (st = e->dev.alloc(&e->d_sh_up, T * kMoeFfn, "d_sh_up")) ||
            (st = e->dev.alloc(&e->d_sh_out, T * kD, "d_sh_out")) ||
            (st = e->dev.alloc(&e->d_sh_logit, T, "d_sh_logit")) ||
            (st = e->dev.alloc(&e->d_moe_slot_out, static_cast<size_t>(kMoeBatch) * kMoeTopK * kD, "d_moe_slot_out")) ||
            (st = e->dev.alloc(&e->d_exp_xq, static_cast<size_t>(kMoeBatch) * kD, "d_exp_xq")) ||
            (st = e->dev.alloc(&e->d_exp_xd, static_cast<size_t>(kMoeBatch) * (kD / 32), "d_exp_xd")) ||
            (st = e->dev.alloc(&e->d_exp_gate, static_cast<size_t>(kMoeBatch) * kMoeFfn, "d_exp_gate")) ||
            (st = e->dev.alloc(&e->d_exp_up, static_cast<size_t>(kMoeBatch) * kMoeFfn, "d_exp_up")) ||
            (st = e->dev.alloc(&e->d_exp_mid, static_cast<size_t>(kMoeBatch) * kMoeFfn, "d_exp_mid")) ||
            (st = e->dev.alloc(&e->d_exp_mid_q, static_cast<size_t>(kMoeBatch) * kMoeFfn, "d_exp_mid_q")) ||
            (st = e->dev.alloc(&e->d_exp_mid_d, static_cast<size_t>(kMoeBatch) * (kMoeFfn / 32), "d_exp_mid_d")) ||
            (st = e->dev.alloc(&e->d_exp_down, static_cast<size_t>(kMoeBatch) * kD, "d_exp_down")) ||
            (st = e->dev.alloc(&e->d_gather_idx, static_cast<size_t>(kMoeBatch) * kMoeTopK, "d_gather_idx")) ||
            (st = e->dev.alloc(&e->d_scatter_slot, static_cast<size_t>(kMoeBatch) * kMoeTopK, "d_scatter_slot")) ||
            (st = e->dev.alloc(&e->d_logits, static_cast<size_t>(e->hp.vocab), "d_logits")) ||
            (st = e->dev.alloc(&e->d_argmax, 16, "d_argmax"))) {
            return st;
        }

        // Pinned host staging buffers
        auto pin_host = [](auto** p, size_t count, const char* what) -> torsion_status {
            const size_t nbytes = count * sizeof(**p);
            const cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(p), nbytes, cudaHostAllocDefault);
            if (err != cudaSuccess) {
                return torsion_fail(TORSION_ERR_OOM, "qwen4exp: pin %s (%zu B): %s", what, nbytes,
                                    cudaGetErrorString(err));
            }
            return TORSION_OK;
        };
        if ((st = pin_host(&e->h_embd_stage, T * e->token_embd_row_bytes, "h_embd_stage")) ||
            (st = pin_host(&e->h_ple_stage, T * kPleHeads * e->ple_row_bytes, "h_ple_stage")) ||
            (st = pin_host(&e->h_route_ids, T * kMoeTopK, "h_route_ids")) ||
            (st = pin_host(&e->h_gather_idx, T * kMoeTopK, "h_gather_idx")) ||
            (st = pin_host(&e->h_scatter_slot, T * kMoeTopK, "h_scatter_slot")) ||
            (st = pin_host(&e->h_argmax, 16, "h_argmax"))) {
            return st;
        }

        // Expert VRAM slot cache + chunked pinned RAM tier + preloads
        st = init_expert_tiers(e.get(), f1, placement);
        if (st != TORSION_OK) return st;

        st = reset_sequence(e.get());
        if (st != TORSION_OK) return st;
        st = ck_cuda(cudaStreamSynchronize(e->stream), "create sync");
        if (st != TORSION_OK) return st;

        info->vocab = e->hp.vocab;
        info->n_layers = e->hp.n_layers;
        info->d_model = e->hp.d_model;
        info->max_seq = e->max_seq;
        info->has_mtp = 0;
        info->max_cols = e->tun.pf_cols;
        info->n_snapshot_slots = 0;
        info->vram_bytes = e->dev.total_bytes;

        alive_guard.release = false;
        *out = reinterpret_cast<torsion_engine*>(e.release());
        return TORSION_OK;
    });
}

void q4_destroy(torsion_engine* raw) {
    if (!raw) return;
    auto* e = reinterpret_cast<Qwen4Engine*>(raw);
    cudaSetDevice(e->dev_id);
    delete e;
    g_alive.store(false);
}

torsion_status q4_prefill(torsion_engine* raw, const int32_t* tokens, int32_t n, int32_t start,
                          const torsion_snap* /*snaps*/, int32_t n_snaps, int32_t* first, float* last_logits) {
    return torsion_guard([&]() -> torsion_status {
        if (!raw || !tokens || !first) return torsion_fail(TORSION_ERR_INVALID, "prefill: NULL argument");
        auto* e = reinterpret_cast<Qwen4Engine*>(raw);
        if (start != 0) {
            return torsion_fail(TORSION_ERR_INVALID, "prefill: qwen4exp has no snapshot slots (start=%d != 0)", start);
        }
        if (n_snaps != 0) {
            return torsion_fail(TORSION_ERR_INVALID, "prefill: qwen4exp has no snapshot slots (n_snaps=%d)", n_snaps);
        }
        if (n < 1 || n > e->max_seq) {
            return torsion_fail(TORSION_ERR_INVALID, "prefill: n=%d outside 1..%d", n, e->max_seq);
        }
        for (int32_t i = 0; i < n; ++i) {
            if (tokens[i] < 0 || tokens[i] >= e->hp.vocab) {
                return torsion_fail(TORSION_ERR_INVALID, "prefill: token %d at %d outside 0..%d", tokens[i], i,
                                    e->hp.vocab);
            }
        }
        torsion_status st = ck_cuda(cudaSetDevice(e->dev_id), "cudaSetDevice");
        if (st != TORSION_OK) return st;

        const auto t0 = std::chrono::steady_clock::now();
        st = reset_sequence(e);
        if (st != TORSION_OK) return st;
        e->seq_tokens.assign(tokens, tokens + n);

        for (int32_t off = 0; off < n; off += e->tun.pf_cols) {
            const int T = std::min<int>(e->tun.pf_cols, n - off);
            const bool is_last = (off + T == n);
            st = run_chunk(e, tokens + off, T, off, nullptr, is_last ? first : nullptr,
                           is_last ? last_logits : nullptr);
            if (st != TORSION_OK) return st;
        }
        e->p = n;
        const auto t1 = std::chrono::steady_clock::now();
        e->prof_ms[0] += std::chrono::duration<float, std::milli>(t1 - t0).count();
        e->prof_n[0] += 1;
        return TORSION_OK;
    });
}

torsion_status q4_forward(torsion_engine* raw, const int32_t* tokens, int32_t n, int32_t pos, int32_t* argmax) {
    return torsion_guard([&]() -> torsion_status {
        if (!raw || !tokens || !argmax) return torsion_fail(TORSION_ERR_INVALID, "forward: NULL argument");
        auto* e = reinterpret_cast<Qwen4Engine*>(raw);
        if (n < 1) return torsion_fail(TORSION_ERR_INVALID, "forward: n=%d must be >= 1", n);
        if (pos != e->p) {
            return torsion_fail(TORSION_ERR_INVALID,
                                "forward: pos=%d does not equal committed end %d (prefill at start=0 to reset)", pos,
                                e->p);
        }
        if (pos + n > e->max_seq) {
            return torsion_fail(TORSION_ERR_INVALID, "forward: pos=%d + n=%d exceeds max_seq=%d", pos, n, e->max_seq);
        }
        for (int32_t i = 0; i < n; ++i) {
            if (tokens[i] < 0 || tokens[i] >= e->hp.vocab) {
                return torsion_fail(TORSION_ERR_INVALID, "forward: token %d at %d outside 0..%d", tokens[i], i,
                                    e->hp.vocab);
            }
        }
        torsion_status st = ck_cuda(cudaSetDevice(e->dev_id), "cudaSetDevice");
        if (st != TORSION_OK) return st;

        const auto t0 = std::chrono::steady_clock::now();
        e->seq_tokens.insert(e->seq_tokens.end(), tokens, tokens + n);
        for (int32_t off = 0; off < n; off += e->tun.pf_cols) {
            const int T = std::min<int>(e->tun.pf_cols, n - off);
            st = run_chunk(e, tokens + off, T, pos + off, argmax + off, nullptr, nullptr);
            if (st != TORSION_OK) return st;
        }
        e->p = pos + n;
        const auto t1 = std::chrono::steady_clock::now();
        e->prof_ms[1] += std::chrono::duration<float, std::milli>(t1 - t0).count();
        e->prof_n[1] += 1;
        return TORSION_OK;
    });
}

torsion_status q4_round(torsion_engine*, const torsion_round_in*, torsion_round_out*) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: speculative rounds are not supported in M3 (has_mtp=0)");
}

torsion_status q4_commit(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: commit is not supported in M3 (has_mtp=0)");
}

torsion_status q4_snapshot(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: snapshots are not supported in M3 (n_snapshot_slots=0)");
}

torsion_status q4_restore(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: restore is not supported in M3 (n_snapshot_slots=0)");
}

torsion_status q4_drop_slot(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: drop_slot is not supported in M3 (n_snapshot_slots=0)");
}

torsion_status q4_profile(torsion_engine* raw, float* ms, int32_t* count, int32_t n_kinds) {
    if (!raw || !ms || !count || n_kinds < 0) return torsion_fail(TORSION_ERR_INVALID, "profile: bad argument");
    auto* e = reinterpret_cast<Qwen4Engine*>(raw);
    for (int32_t i = 0; i < n_kinds; ++i) {
        ms[i] = i < 2 ? e->prof_ms[i] : 0.0f;
        count[i] = i < 2 ? e->prof_n[i] : 0;
    }
    return TORSION_OK;
}

torsion_status q4_expert_stats(torsion_engine* raw, torsion_expert_stats* out) {
    if (!raw || !out) return torsion_fail(TORSION_ERR_INVALID, "expert_stats: NULL argument");
    auto* e = reinterpret_cast<Qwen4Engine*>(raw);
    for (int t = 0; t < 3; ++t) {
        out->hits[t] = e->exp.hits[t];
        out->bytes_in[t] = e->exp.bytes_in[t];
    }
    out->stall_ms = e->exp.stall_ms;
    const int32_t cap = out->n_layers;
    out->n_layers = e->hp.n_layers;
    if (out->layer_hits != nullptr && cap > 0) {
        const int32_t n = std::min(cap, e->hp.n_layers);
        for (int32_t l = 0; l < n; ++l) {
            out->layer_hits[l * 3 + 0] = e->exp.layer_hits[l][0];
            out->layer_hits[l * 3 + 1] = e->exp.layer_hits[l][1];
            out->layer_hits[l * 3 + 2] = e->exp.layer_hits[l][2];
        }
    }
    return TORSION_OK;
}

const char* const kArchitectures[] = {"qwen4exp"};

}  // namespace

const torsion_engine_desc& torsion_qwen4exp_cuda_desc() {
    static const torsion_engine_desc desc = {
        "qwen4exp",    "cuda",       kArchitectures, 1,           80,        kTunables,  kTCount,
        q4_vram_bytes, q4_create,    q4_destroy,     q4_prefill,  q4_forward, q4_round,   q4_commit,
        q4_snapshot,   q4_restore,   q4_drop_slot,   q4_profile,  q4_expert_stats,
    };
    return desc;
}
