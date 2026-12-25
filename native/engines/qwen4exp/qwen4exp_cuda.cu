// Qwen4 35B-A3B ("qwen4exp" GGUF architecture) on CUDA: the dense trunk with hyper-connections, Gated DeltaNet,
// gated attention with the QSA sparse attention indexer, PLE n-gram injection at layer 1, MoE with VRAM slot cache /
// pinned RAM tier / file-tier reads, and the output head. Facts: docs/specs/2026-12-18-qwen4exp-facts.md (section
// numbers below are its own).
//
// Per token column (facts §3.4): R = [x0, x0, x0, x0] (four residual streams, §3.1); at layer 1, PLE n-gram
// embedding injection (§3.6); per trunk layer
//   (a, inj) = hc_mix(R) (§3.2) -> GDN (§3.7) or QSA gated attention (§3.8) -> R = combine(R, o, inj) (§3.3)
//   (f, inj) = hc_mix(R) -> MoE + shared expert (§3.9) -> R = combine(R, o, inj)
// and logits = output . hc_mix(R) with the output head's mixer (§3.5).
//
// Every matrix product goes through the column-batched GEMV family (ruling M3-R1): quantized weights take
// llama.cpp-exact q8_1 activations through dp4a (qgemv.cuh *_ll), F32/BF16 weights f32 activations (fgemv). A
// column's arithmetic does not depend on how many columns a launch carries (gemv_cols), on prefill chunking
// (pf_cols), or on which tier an expert starts in. The ops between the products are qwen4exp_ops.cuh, compiled with
// --use_fast_math to reproduce llama.cpp's arithmetic (rulings PF4 / PF5; CMake sets the flag on this file only).
//
// Not yet here: the MTP layer (layer 40 is not loaded; the engine is greedy-only, ruling M3-R4).
//
// Passes of up to kMaxCols columns compute the experts missing in VRAM on the CPU while the kernels of the whole token
// are queued (qwen4exp_hybrid.cuh); wider passes, which read prompts, copy them to VRAM.
//
// Memory: dense trunk weights in VRAM (one allocation), expert VRAM slot cache (LFU with aging, or full preload),
// chunked pinned RAM expert tier, token_embd (Q5_K, 1408 B per row) in pinned host memory with one row copied per
// token, an fp16 KV cache and fp16 raw + pooled QSA indexer caches for the ten attention layers, f32 GDN states, and
// a 9-token PLE conv history. Everything is read through torsion_host_io::read_at from the shards placement->files
// names; the model is never mapped.

#include "qwen4exp_hybrid.cuh"
#include "qwen4exp_ops.cuh"

#include "cpu/expert_pool.h"
#include "error.h"
#include "ple_hash.h"
#include "qtypes.h"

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
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace q4x;

// Groups of experts one layer of such a pass can take: the hits and the misses of each wave. A wave holds at least
// kNUsed experts (init_experts), or all that are left.
constexpr int kMaxGroups = 2 * kMaxCols;
constexpr int kPfColsDefault = 2048;    // ruling M3-R1
constexpr int kGemvColsDefault = 8;
constexpr int kLfuAgeDefault = 1024;    // lookups between LFU counter halvings (0 = no aging)
constexpr int kExpGroup = 16;           // fallback VRAM slots when placement->vram_expert_bytes == 0
constexpr int kFileStage = 16;          // pinned file-tier staging slots (ring)
constexpr int kExpertComputeDefault = 1;
constexpr int kPromoteMaxDefault = 64;
// By how much more than its victim an expert of the RAM tier must have been used to be copied to VRAM by a hybrid pass.
// The kernels that run beside a copy lose about 0.35 ms (RTX 4060, PCIe 3.0 x4), and the CPU computes such an expert in
// 0.04 ms, so only a lasting user pays. An expert of the file tier costs 0.9 ms to read: one more use than its victim
// is enough.
constexpr uint32_t kRamPromoteMargin = 4;
constexpr int kCpuThreadsDefault = 4;   // more do not help: they share the RAM's bandwidth
// Layers whose kernels may be queued beyond the one the host serves. A launch blocks once about 1,020 commands are
// queued (measured on Windows), and a wait at the head of a full queue would then wait for a host that cannot answer.
// A layer has about 35 commands.
constexpr int kMaxLead = 16;
constexpr int kFlushLayers = 4;         // Windows holds launches back until something flushes them
constexpr std::chrono::seconds kHostWait{5};            // for the GPU, before the call fails
constexpr std::chrono::milliseconds kHostCheck{10};     // between looks at the stream's state during such a wait
constexpr uint64_t kReserve = 256ull << 20;   // headroom for the CUDA runtime, as qwen35
constexpr size_t kLoadChunk = 32ull << 20;    // pinned staging for loading dense weights
constexpr uint64_t kRamChunkMax = 256ull << 20;  // initial chunk size for pinned RAM tier
constexpr double kMiB = 1024.0 * 1024.0;

std::filesystem::path utf8_path(const char* path) { return std::filesystem::u8path(path); }

ak_status ck(cudaError_t e) {
    if (e != cudaSuccess) {
        const ak_status st = e == cudaErrorMemoryAllocation ? AK_ERR_OOM : AK_ERR_CUDA;
        (void)torsion_fail(st, "qwen4exp: CUDA: %s", cudaGetErrorString(e));
        return st;
    }
    return AK_OK;
}

#define TRY(x)                               \
    do {                                     \
        const ak_status st_ = (x);           \
        if (st_ != AK_OK) return st_;        \
    } while (0)

// ------------------------------------------------------------------------------------------------
// GGUF headers (every shard)
// ------------------------------------------------------------------------------------------------

struct Tensor {
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    int file = 0;
    uint64_t offset = 0;  // absolute, in its file
};

struct Header {
    std::map<std::string, double> num;
    std::map<std::string, std::string> str;
    std::map<std::string, std::vector<double>> arr;        // numeric arrays of up to 4096 entries
    std::map<std::string, std::vector<uint64_t>> arr_u64;  // exact u64 arrays (PLE hash params)
    std::map<std::string, Tensor> tensors;                 // of every shard
    std::vector<uint64_t> file_size;
};

struct Rd {
    std::ifstream in;
    template <class T>
    T get() {
        T v{};
        in.read(reinterpret_cast<char*>(&v), sizeof(T));
        return v;
    }
    std::string s() {
        const uint64_t n = get<uint64_t>();
        if (n > (1ull << 30)) {
            in.setstate(std::ios::failbit);
            return {};
        }
        std::string r(static_cast<size_t>(n), '\0');
        if (n) in.read(r.data(), static_cast<std::streamsize>(n));
        return r;
    }
    bool scalar(uint32_t t, double* d) {
        switch (t) {
            case 0: *d = get<uint8_t>(); return true;
            case 1: *d = get<int8_t>(); return true;
            case 2: *d = get<uint16_t>(); return true;
            case 3: *d = get<int16_t>(); return true;
            case 4: *d = get<uint32_t>(); return true;
            case 5: *d = get<int32_t>(); return true;
            case 6: *d = get<float>(); return true;
            case 7: *d = get<uint8_t>(); return true;
            case 10: *d = static_cast<double>(get<uint64_t>()); return true;
            case 11: *d = static_cast<double>(get<int64_t>()); return true;
            case 12: *d = get<double>(); return true;
            default: return false;
        }
    }
    // Skips a value of type t (arrays nest at most 4 deep).
    void skip(uint32_t t, int depth) {
        double d;
        if (scalar(t, &d)) return;
        if (t == 8) {
            (void)s();
            return;
        }
        if (t == 9 && depth < 4) {
            const uint32_t et = get<uint32_t>();
            const uint64_t n = get<uint64_t>();
            for (uint64_t i = 0; i < n && in; ++i) skip(et, depth + 1);
            return;
        }
        in.setstate(std::ios::failbit);
    }
};

ak_status parse_one(const char* path, int file, Header* h) {
    Rd r;
    r.in.open(utf8_path(path), std::ios::binary);
    if (!r.in) return torsion_fail(TORSION_ERR_IO, "qwen4exp: cannot open %s", path);
    if (r.get<uint32_t>() != 0x46554747u || r.get<uint32_t>() < 2) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: %s is not a GGUF v2+ file", path);
    }
    const uint64_t n_tensors = r.get<uint64_t>();
    const uint64_t n_kv = r.get<uint64_t>();
    std::map<std::string, double> num;
    for (uint64_t i = 0; i < n_kv && r.in; ++i) {
        const std::string key = r.s();
        const uint32_t t = r.get<uint32_t>();
        double d = 0;
        if (r.scalar(t, &d)) {
            num[key] = d;
        } else if (t == 8) {
            const std::string v = r.s();
            if (file == 0) h->str[key] = v;
        } else if (t == 9) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            std::vector<double> v;
            std::vector<uint64_t> vu;
            const bool keep = n <= 4096 && et != 8 && et != 9;
            for (uint64_t k = 0; k < n && r.in; ++k) {
                if (keep && et == 10) {
                    const uint64_t u = r.get<uint64_t>();
                    vu.push_back(u);
                    v.push_back(static_cast<double>(u));
                } else if (keep && r.scalar(et, &d)) {
                    v.push_back(d);
                } else {
                    r.skip(et, 1);
                }
            }
            if (keep && file == 0) {
                h->arr[key] = std::move(v);
                if (et == 10) h->arr_u64[key] = std::move(vu);
            }
        } else {
            r.in.setstate(std::ios::failbit);
        }
    }
    const auto split = num.find("split.no");
    if (split != num.end() && split->second != file) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: %s is shard %g, expected shard %d (placement.files order)",
                            path, split->second, file);
    }
    if (file == 0) h->num = num;
    std::vector<std::pair<std::string, Tensor>> ts;
    for (uint64_t i = 0; i < n_tensors && r.in; ++i) {
        std::string name = r.s();
        Tensor t;
        const uint32_t nd = r.get<uint32_t>();
        if (nd > 4) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: tensor %s has %u dims", name.c_str(), nd);
        for (uint32_t k = 0; k < nd; ++k) t.dims.push_back(r.get<uint64_t>());
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        t.file = file;
        ts.emplace_back(std::move(name), t);
    }
    if (!r.in) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: %s: truncated header", path);
    uint64_t align = 32;
    const auto a = num.find("general.alignment");
    if (a != num.end()) {
        if (!(a->second >= 1 && a->second <= (1 << 20)) ||
            a->second != static_cast<double>(static_cast<uint64_t>(a->second))) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: general.alignment %g is not an integer in 1..%d",
                                a->second, 1 << 20);
        }
        align = static_cast<uint64_t>(a->second);
    }
    const uint64_t end = static_cast<uint64_t>(r.in.tellg());
    const uint64_t data = (end + align - 1) / align * align;
    for (auto& [name, t] : ts) {
        t.offset += data;
        h->tensors[name] = t;
    }
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(utf8_path(path), ec);
    if (ec) return torsion_fail(TORSION_ERR_IO, "qwen4exp: cannot stat %s", path);
    h->file_size.push_back(size);
    return AK_OK;
}

// The header of gguf (shard 0) and, when a placement names them, of every shard.
ak_status parse_all(const char* gguf, const torsion_placement* pl, Header* h) {
    std::vector<const char*> files{gguf};
    if (pl && pl->n_files > 0) {
        if (!pl->files || !pl->files[0]) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: placement.files is NULL");
        // The header comes from gguf, the data through files[0]: they must be the same file.
        std::error_code ec;
        if (std::strcmp(pl->files[0], gguf) != 0 &&
            !std::filesystem::equivalent(utf8_path(pl->files[0]), utf8_path(gguf), ec)) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: placement.files[0] (%s) is not the gguf passed to create (%s)",
                                pl->files[0], gguf);
        }
        for (int32_t i = 1; i < pl->n_files; ++i) files.push_back(pl->files[i]);
    }
    for (size_t i = 0; i < files.size(); ++i) TRY(parse_one(files[i], static_cast<int>(i), h));
    const auto sc = h->num.find("split.count");
    const size_t want = sc == h->num.end() ? 1 : static_cast<size_t>(sc->second);
    if (pl && files.size() != want) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: the model has %zu shards, placement.files names %zu", want,
                            files.size());
    }
    return AK_OK;
}

// ------------------------------------------------------------------------------------------------
// Model description (facts §1, §2)
// ------------------------------------------------------------------------------------------------

struct Mat {
    const uint8_t* w = nullptr;  // device
    int code = -1;
    int rows = 0, K = 0;
    uint64_t off = 0;  // in the weight blob
};

struct ExpertMat {
    int code = -1;
    int file = 0;
    uint64_t offset = 0;  // expert 0's slice, absolute in its file
    uint64_t slice = 0;   // bytes per expert
    int rows = 0, K = 0;
};

struct Layer {
    bool linear = true;
    Mat hc_attn_norm, hc_attn_di, hc_attn_up, hc_ffn_norm, hc_ffn_di, hc_ffn_up;
    Mat qkvz, ba, conv_w, dt_bias, ssm_a, ssm_norm, ssm_out;  // GDN
    Mat q, k, v, o, q_norm, k_norm;                           // attention
    Mat idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;       // QSA indexer
    Mat router, sh_gate_inp, sh_gate, sh_up, sh_down;         // MoE dense part
    ExpertMat e_gate, e_up, e_down;
    float* conv_state = nullptr;
    float* gdn_state = nullptr;
    __half* kc = nullptr;
    __half* vc = nullptr;
    __half* idx_k_raw = nullptr;   // [max_seq][kIdxHd]
    __half* idx_k_pool = nullptr;  // [max_seq / kIdxPool][kIdxHd]
};

struct Config {
    int vocab = 0;
    int n_layers = 0;
    float eps = 1e-6f;
    float theta_scale = 0.f;
    std::vector<bool> linear;
    int ple_layer = 1;
    torsion::PleHashParams ple;
};

ak_status read_config(const Header& h, Config* c) {
    const auto s = h.str.find("general.architecture");
    const std::string arch = s == h.str.end() ? "" : s->second;
    if (arch != "qwen4exp") {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: architecture '%s' is not qwen4exp", arch.c_str());
    }
    auto num = [&](const char* key, double* out) {
        const auto it = h.num.find(std::string("qwen4exp.") + key);
        if (it == h.num.end()) return false;
        *out = it->second;
        return true;
    };
    // Shapes the kernels are written for (facts §1); a file with other values is refused.
    const struct {
        const char* key;
        double want;
    } fixed[] = {{"embedding_length", kD},
                 {"hyper_connection.count", kHc},
                 {"hyper_connection.low_rank", kLow},
                 {"attention.head_count", kHq},
                 {"attention.head_count_kv", kHkv},
                 {"attention.key_length", kHd},
                 {"attention.value_length", kHd},
                 {"rope.dimension_count", kNRot},
                 {"ssm.conv_kernel", 4},
                 {"ssm.state_size", kDk},
                 {"ssm.group_count", kHk},
                 {"ssm.time_step_rank", kHv},
                 {"ssm.inner_size", kDInner},
                 {"expert_count", kNExp},
                 {"expert_used_count", kNUsed},
                 {"expert_feed_forward_length", kFf},
                 {"expert_shared_feed_forward_length", kFf},
                 {"ple.ngram_size", kPleNgram},
                 {"ple.heads_per_ngram", kPleHeads / 2},
                 {"ple.conv_kernel", kPleConvK},
                 {"embedding_length_per_layer_input", kPleHeadDim},
                 {"attention.indexer.head_count", kIdxHq},
                 {"attention.indexer.key_length", kIdxHd},
                 {"attention.indexer.top_k", kIdxTopK}};
    for (const auto& f : fixed) {
        double v = 0;
        if (!num(f.key, &v) || v != f.want) {
            return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: qwen4exp.%s is %g, this engine supports %g", f.key,
                                v, f.want);
        }
    }
    double blocks = 0, nextn = 0, theta = 0, eps = 0;
    if (!num("block_count", &blocks) || !num("rope.freq_base", &theta) ||
        !num("attention.layer_norm_rms_epsilon", &eps)) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: block_count, rope.freq_base or the rms epsilon is missing");
    }
    num("nextn_predict_layers", &nextn);
    c->n_layers = static_cast<int>(blocks - nextn);
    if (c->n_layers < 1 || c->n_layers > 256) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: %d trunk layers", c->n_layers);
    }
    c->eps = static_cast<float>(eps);
    // rope.cu: theta_scale = powf(freq_base, -2.0f / n_dims), on the host.
    c->theta_scale = std::pow(static_cast<float>(theta), -2.0f / static_cast<float>(kNRot));
    // attention.recurrent_layers first, full_attention_interval as the fallback (facts §1).
    const auto rec = h.arr.find("qwen4exp.attention.recurrent_layers");
    c->linear.assign(c->n_layers, true);
    if (rec != h.arr.end() && static_cast<int>(rec->second.size()) >= c->n_layers) {
        for (int l = 0; l < c->n_layers; ++l) c->linear[l] = rec->second[l] != 0;
    } else {
        double iv = 0;
        if (!num("full_attention_interval", &iv) || iv < 1) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: neither recurrent_layers nor full_attention_interval");
        }
        for (int l = 0; l < c->n_layers; ++l) c->linear[l] = (l + 1) % static_cast<int>(iv) != 0;
    }
    for (int l = 0; l < c->n_layers; ++l) {
        if (!c->linear[l]) {
            const auto cr = h.arr.find("qwen4exp.attention.compress_ratios");
            if (cr == h.arr.end() || static_cast<int>(cr->second.size()) < c->n_layers ||
                cr->second[l] != static_cast<double>(kIdxPool)) {
                return torsion_fail(TORSION_ERR_UNSUPPORTED,
                                    "qwen4exp: attention.compress_ratios[%d] must be %d on attention layers", l,
                                    kIdxPool);
            }
        }
    }
    const auto te = h.tensors.find("token_embd.weight");
    const int te_code = te == h.tensors.end() ? -1 : akd::qt_code(te->second.type);
    if (te == h.tensors.end() || te->second.dims.size() != 2 || te->second.dims[0] != kD ||
        (te_code != akd::kQtQ5_K && te_code != akd::kQtQ6_K)) {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: token_embd.weight must be Q5_K or Q6_K [%d, vocab]",
                            kD);
    }
    c->vocab = static_cast<int>(te->second.dims[1]);
    // §1, §3.6: PLE metadata.
    const auto pl_layers = h.arr.find("qwen4exp.ple.layers");
    if (pl_layers == h.arr.end() || pl_layers->second.size() != 1 || pl_layers->second[0] != 1.0) {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: ple.layers must be [1]");
    }
    c->ple_layer = 1;
    double ple_eos = 0;
    if (!num("ple.eos_token_id", &ple_eos) || ple_eos < 0 || ple_eos >= c->vocab) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: ple.eos_token_id is missing or out of range");
    }
    c->ple.eos_token_id = static_cast<int32_t>(ple_eos);
    const auto mults = h.arr_u64.find("qwen4exp.ple.layer_multipliers");
    const auto offs = h.arr_u64.find("qwen4exp.ple.head_offsets");
    const auto vocs = h.arr_u64.find("qwen4exp.ple.head_vocab_sizes");
    if (mults == h.arr_u64.end() || mults->second.size() != kPleNgram || offs == h.arr_u64.end() ||
        offs->second.size() != kPleHeads || vocs == h.arr_u64.end() || vocs->second.size() != kPleHeads) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: PLE hash metadata arrays are missing or wrong length");
    }
    for (int i = 0; i < kPleNgram; ++i) c->ple.multipliers[i] = mults->second[i];
    for (int i = 0; i < kPleHeads; ++i) {
        if (vocs->second[i] == 0) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: ple.head_vocab_sizes[%d] is 0", i);
        c->ple.head_offsets[i] = offs->second[i];
        c->ple.head_vocab_sizes[i] = vocs->second[i];
    }
    return AK_OK;
}

uint64_t tensor_bytes(const Tensor& t) {
    uint64_t n = 1;
    for (uint64_t d : t.dims) n *= d;
    return akd::qt_bytes(akd::qt_code(t.type), n);
}

uint64_t align256(uint64_t x) { return (x + 255) / 256 * 256; }

// The dense tensors that go to VRAM, in blob order, with each Mat's place in the blob.
struct WeightPlan {
    std::vector<std::pair<const Tensor*, Mat*>> list;
    uint64_t bytes = 0;
};

// Codes the GEMVs accept for a dense matrix: the trunk is Q8_0, BF16 and F32 (facts §2); K-quants allowed too.
bool gemv_code(int code) {
    return code == akd::kQtQ8_0 || code == akd::kQtQ4_K || code == akd::kQtQ5_K || code == akd::kQtQ6_K ||
           code == akd::kQtIQ4_XS || code == akd::kQtBF16 || code == akd::kQtF32;
}

ak_status add_f16_mat(const Header& h, const std::string& name, int d0, int d1, Mat* m, WeightPlan* wp) {
    const auto it = h.tensors.find(name);
    if (it == h.tensors.end()) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: tensor %s is missing", name.c_str());
    const Tensor& t = it->second;
    const int code = akd::qt_code(t.type);
    if (t.dims.size() != 2 || t.dims[0] != static_cast<uint64_t>(d0) || t.dims[1] != static_cast<uint64_t>(d1) ||
        code != akd::kQtF16) {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: %s must be F16 [%d, %d]", name.c_str(), d0, d1);
    }
    m->code = code;
    m->rows = d1;
    m->K = d0;
    m->off = wp->bytes;
    wp->bytes += align256(tensor_bytes(t));
    wp->list.emplace_back(&t, m);
    return AK_OK;
}

ak_status add_mat(const Header& h, const std::string& name, int K, int rows, bool vec, Mat* m, WeightPlan* wp) {
    const auto it = h.tensors.find(name);
    if (it == h.tensors.end()) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: tensor %s is missing", name.c_str());
    const Tensor& t = it->second;
    const int code = akd::qt_code(t.type);
    const bool shape = vec ? (t.dims.size() >= 1 && t.dims[0] == static_cast<uint64_t>(K) &&
                              (t.dims.size() == 1 || t.dims[1] == 1) && code == akd::kQtF32)
                           : (t.dims.size() == 2 && t.dims[0] == static_cast<uint64_t>(K) &&
                              t.dims[1] == static_cast<uint64_t>(rows) && gemv_code(code));
    if (!shape) {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: %s has an unexpected shape or type %u (want [%d, %d])",
                            name.c_str(), t.type, K, rows);
    }
    m->code = code;
    m->rows = rows;
    m->K = K;
    m->off = wp->bytes;
    wp->bytes += align256(tensor_bytes(t));
    wp->list.emplace_back(&t, m);
    return AK_OK;
}

ak_status add_experts(const Header& h, const std::string& name, int K, int rows, ExpertMat* e) {
    const auto it = h.tensors.find(name);
    if (it == h.tensors.end()) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: tensor %s is missing", name.c_str());
    const Tensor& t = it->second;
    const int code = akd::qt_code(t.type);
    if (t.dims.size() != 3 || t.dims[0] != static_cast<uint64_t>(K) || t.dims[1] != static_cast<uint64_t>(rows) ||
        t.dims[2] != kNExp || !gemv_code(code) || code == akd::kQtF32) {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: %s has an unexpected shape or type %u", name.c_str(),
                            t.type);
    }
    e->code = code;
    e->file = t.file;
    e->offset = t.offset;
    e->slice = akd::qt_bytes(code, static_cast<uint64_t>(K)) * rows;
    e->rows = rows;
    e->K = K;
    return AK_OK;
}

// Every tensor's data must lie inside its file (a truncated download fails here, not halfway through a pass).
ak_status check_inside(const Header& h) {
    for (const auto& [name, t] : h.tensors) {
        if (t.file >= static_cast<int>(h.file_size.size())) continue;  // a shard the placement did not name
        const uint64_t size = h.file_size[t.file];
        const uint64_t b = tensor_bytes(t);
        if (t.offset > size || b > size - t.offset) {
            return torsion_fail(TORSION_ERR_IO, "qwen4exp: the data of %s lies past the end of shard %d; is it truncated?",
                                name.c_str(), t.file);
        }
    }
    return AK_OK;
}

struct Model {
    Config cfg;
    std::vector<Layer> layers;
    Mat ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    Mat out_hc_norm, out_hc_down, out_hc_up, output;
    uint64_t embd_offset = 0;
    int embd_file = 0;
    int embd_code = akd::kQtQ5_K;
    uint64_t embd_row_bytes = 1408;
    int ple_file = -1;
    uint64_t ple_offset = 0;
    int ple_code = akd::kQtIQ4_NL;
    uint64_t ple_row_bytes = 136;  // upper bound (Q8_0) until shard 2 is parsed
    uint64_t ple_n_rows = 0;
};

ak_status describe(const Header& h, Model* m, WeightPlan* wp) {
    TRY(read_config(h, &m->cfg));
    m->layers.resize(m->cfg.n_layers);
    for (int l = 0; l < m->cfg.n_layers; ++l) {
        Layer& L = m->layers[l];
        L.linear = m->cfg.linear[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        // §2: hyper-connection mixers of both modules.
        TRY(add_mat(h, p + "hc_attn_norm.weight", kDH, 1, true, &L.hc_attn_norm, wp));
        TRY(add_mat(h, p + "hc_attn_down_inject.weight", kDH, kInjRows, false, &L.hc_attn_di, wp));
        TRY(add_mat(h, p + "hc_attn_up.weight", kLow, kDH, false, &L.hc_attn_up, wp));
        TRY(add_mat(h, p + "hc_ffn_norm.weight", kDH, 1, true, &L.hc_ffn_norm, wp));
        TRY(add_mat(h, p + "hc_ffn_down_inject.weight", kDH, kInjRows, false, &L.hc_ffn_di, wp));
        TRY(add_mat(h, p + "hc_ffn_up.weight", kLow, kDH, false, &L.hc_ffn_up, wp));
        if (L.linear) {  // §3.7: merged [qkv | z] and [beta | alpha]
            TRY(add_mat(h, p + "attn_qkv_gate.weight", kD, kQkvz, false, &L.qkvz, wp));
            TRY(add_mat(h, p + "ssm_beta_alpha.weight", kD, 2 * kHv, false, &L.ba, wp));
            TRY(add_mat(h, p + "ssm_conv1d.weight", 4, kConvC, false, &L.conv_w, wp));
            TRY(add_mat(h, p + "ssm_dt.bias", kHv, 1, true, &L.dt_bias, wp));
            TRY(add_mat(h, p + "ssm_a", kHv, 1, true, &L.ssm_a, wp));
            TRY(add_mat(h, p + "ssm_norm.weight", kDk, 1, true, &L.ssm_norm, wp));
            TRY(add_mat(h, p + "ssm_out.weight", kDInner, kD, false, &L.ssm_out, wp));
        } else {  // §3.8 attention proper + QSA indexer
            TRY(add_mat(h, p + "attn_q.weight", kD, kHq * 2 * kHd, false, &L.q, wp));
            TRY(add_mat(h, p + "attn_k.weight", kD, kHkv * kHd, false, &L.k, wp));
            TRY(add_mat(h, p + "attn_v.weight", kD, kHkv * kHd, false, &L.v, wp));
            TRY(add_mat(h, p + "attn_output.weight", kHq * kHd, kD, false, &L.o, wp));
            TRY(add_mat(h, p + "attn_q_norm.weight", kHd, 1, true, &L.q_norm, wp));
            TRY(add_mat(h, p + "attn_k_norm.weight", kHd, 1, true, &L.k_norm, wp));
            TRY(add_mat(h, p + "indexer.q_proj.weight", kD, kIdxHq * kIdxHd, false, &L.idx_q_proj, wp));
            TRY(add_mat(h, p + "indexer.k_proj.weight", kD, kIdxHd, false, &L.idx_k_proj, wp));
            TRY(add_mat(h, p + "indexer.q_norm.weight", kIdxHd, 1, true, &L.idx_q_norm, wp));
            TRY(add_mat(h, p + "indexer.k_norm.weight", kIdxHd, 1, true, &L.idx_k_norm, wp));
            if (L.idx_q_proj.code != akd::kQtBF16 || L.idx_k_proj.code != akd::kQtBF16) {
                return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: %sindexer.{q,k}_proj.weight must be BF16",
                                    p.c_str());
            }
        }
        // §3.9: router, shared expert and its gate; the routed experts stay in the files.
        TRY(add_mat(h, p + "ffn_gate_inp.weight", kD, kNExp, false, &L.router, wp));
        TRY(add_mat(h, p + "ffn_gate_inp_shexp.weight", kD, 1, true, &L.sh_gate_inp, wp));
        TRY(add_mat(h, p + "ffn_gate_shexp.weight", kD, kFf, false, &L.sh_gate, wp));
        TRY(add_mat(h, p + "ffn_up_shexp.weight", kD, kFf, false, &L.sh_up, wp));
        TRY(add_mat(h, p + "ffn_down_shexp.weight", kFf, kD, false, &L.sh_down, wp));
        TRY(add_experts(h, p + "ffn_gate_exps.weight", kD, kFf, &L.e_gate));
        TRY(add_experts(h, p + "ffn_up_exps.weight", kD, kFf, &L.e_up));
        TRY(add_experts(h, p + "ffn_down_exps.weight", kFf, kD, &L.e_down));
        if (L.router.code != akd::kQtF32) {
            return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: %sffn_gate_inp.weight must be F32", p.c_str());
        }
        if (L.linear && L.conv_w.code != akd::kQtF32) {
            return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: %sssm_conv1d.weight must be F32", p.c_str());
        }
    }
    // §3.6: PLE dense tensors at ple_layer (layer 1) and the n-gram table in shard 2.
    {
        const std::string pp = "blk." + std::to_string(m->cfg.ple_layer) + ".";
        TRY(add_mat(h, pp + "ple_key.weight", kPleDim, kDH, false, &m->ple_key, wp));
        TRY(add_mat(h, pp + "ple_value.weight", kPleDim, kD, false, &m->ple_value, wp));
        TRY(add_mat(h, pp + "ple_norm_key.weight", kDH, 1, true, &m->ple_norm_key, wp));
        TRY(add_mat(h, pp + "ple_norm_query.weight", kDH, 1, true, &m->ple_norm_query, wp));
        TRY(add_mat(h, pp + "ple_norm_conv.weight", kDH, 1, true, &m->ple_norm_conv, wp));
        TRY(add_f16_mat(h, pp + "ple_conv1d.weight", kPleConvK, kDH, &m->ple_conv1d, wp));
        if (m->ple_key.code != akd::kQtBF16 || m->ple_value.code != akd::kQtBF16) {
            return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: ple_key and ple_value must be BF16");
        }
        const auto pt = h.tensors.find("per_layer_token_embd.weight");
        if (pt != h.tensors.end()) {
            const Tensor& t = pt->second;
            const int code = akd::qt_code(t.type);
            if (t.dims.size() != 2 || t.dims[0] != kPleHeadDim ||
                (code != akd::kQtIQ4_NL && code != akd::kQtQ8_0)) {
                return torsion_fail(TORSION_ERR_UNSUPPORTED,
                                    "qwen4exp: per_layer_token_embd.weight must be IQ4_NL or Q8_0 [%d, rows]",
                                    kPleHeadDim);
            }
            m->ple_file = t.file;
            m->ple_offset = t.offset;
            m->ple_code = code;
            m->ple_row_bytes = akd::qt_bytes(code, kPleHeadDim);
            m->ple_n_rows = t.dims[1];
            for (int i = 0; i < kPleHeads; ++i) {
                if (m->cfg.ple.head_offsets[i] + m->cfg.ple.head_vocab_sizes[i] > m->ple_n_rows) {
                    return torsion_fail(TORSION_ERR_INVALID,
                                        "qwen4exp: PLE head %d range exceeds per_layer_token_embd rows", i);
                }
            }
        }
    }
    // §3.5: output head mixer and LM head.
    TRY(add_mat(h, "output_hc_norm.weight", kDH, 1, true, &m->out_hc_norm, wp));
    TRY(add_mat(h, "output_hc_down.weight", kDH, kLow, false, &m->out_hc_down, wp));
    TRY(add_mat(h, "output_hc_up.weight", kLow, kDH, false, &m->out_hc_up, wp));
    TRY(add_mat(h, "output.weight", kD, m->cfg.vocab, false, &m->output, wp));
    for (const Mat* mm : {&m->out_hc_down, &m->out_hc_up, &m->output}) {
        if (mm->code == akd::kQtF32) return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: F32 output head matrices");
    }
    const Tensor& te = h.tensors.at("token_embd.weight");
    m->embd_offset = te.offset;
    m->embd_file = te.file;
    m->embd_code = akd::qt_code(te.type);
    m->embd_row_bytes = akd::qt_bytes(m->embd_code, kD);
    return AK_OK;
}

// ------------------------------------------------------------------------------------------------
// Tunables
// ------------------------------------------------------------------------------------------------

enum { kTPfCols, kTGemvCols, kTLfuAge, kTPinLimit, kTExpertCompute, kTCpuThreads, kTPromoteMax, kTCount };

// pf_cols 1 runs a prefill one column per pass, as token-by-token forward does (tests compare the two bitwise).
// pin_limit_mib is a test hook: the RAM tier behaves as if the driver refused pinned memory past that many MiB
// (0 = no limit), so the demotion of RAM-tier experts to the file tier can be tested on any machine.
// expert_compute says where passes of up to kMaxCols columns compute experts missing in VRAM: 0 on the GPU, after
// copying them; 1 on the CPU; 2 on the CPU, along with a pseudo-random half of the uses found in VRAM (a test hook).
// cpu_threads 0 is one per physical core, at most kCpuThreadsDefault. promote_max bounds the experts such a pass copies
// to VRAM in the background for later ones. None of them changes a bit of the output.
//
// With expert_compute 1 or 2 the GPU waits at most 1 s (kHandWaitNs) for a layer's missing experts, file reads
// included: up to 128 of them at 16 columns. On a disk too slow for that such a pass fails every time with
// TORSION_ERR_DEVICE. expert_compute 0 has no such limit.
const torsion_tunable kTunables[kTCount] = {
    {"pf_cols", 0, 1, 4096, kPfColsDefault, nullptr},
    {"gemv_cols", 0, 1, kMaxCols, kGemvColsDefault, nullptr},
    {"lfu_age", 0, 0, 65536, kLfuAgeDefault, nullptr},
    {"pin_limit_mib", 0, 0, 1 << 20, 0, nullptr},
    {"expert_compute", 0, 0, 2, kExpertComputeDefault, nullptr},
    {"cpu_threads", 0, 0, 64, 0, nullptr},
    {"promote_max", 0, 0, 256, kPromoteMaxDefault, nullptr},
};

torsion_status read_tunables(const int32_t* in, std::array<int32_t, kTCount>* out) {
    for (int i = 0; i < kTCount; ++i) {
        const torsion_tunable& t = kTunables[i];
        const int32_t v = in ? in[i] : t.def;
        if (v < t.min || v > t.max) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: tunable %s = %d is outside %d..%d", t.name, v, t.min,
                                t.max);
        }
        (*out)[i] = v;
    }
    return TORSION_OK;
}

// ------------------------------------------------------------------------------------------------
// Device buffers: carved twice from one layout, once to size them (plan) and once from the allocation
// ------------------------------------------------------------------------------------------------

struct Arena {
    char* base = nullptr;
    uint64_t off = 0;
    template <class T>
    T* take(uint64_t n) {
        off = align256(off);
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        return p;
    }
};

struct Bufs {
    float *R, *xn, *y, *inj, *g, *cur, *qkvz, *ba, *conv, *o, *blk;
    int8_t *xq, *loq, *cq, *oq;
    float *xd, *lod, *cd, *od;
    // MoE
    float *rlog, *wts, *sg, *gs, *us, *sh, *ybuf, *eg, *eu, *edn;
    int* ids;
    int* idx;  // [cols | slots] of every selected expert of a layer
    int8_t *swq, *xgq, *esq;
    float *swd, *xgd, *esd;
    const uint8_t** wave_ptrs;  // GPU indirection table [n_layers * kNExp]
    const uint8_t** pair_ptrs;  // the current group's weights by pair [kMaxPairs]
    unsigned long long* hand_idle;  // ns spent in the hybrid pass's waits A and B [2]
    // embedding rows, PLE, QSA indexer scratch, output
    uint8_t* rows;
    uint8_t* ple_raw;
    float *ple_e, *ple_val, *ple_gv, *ple_nv, *ple_conv_state;
    float* idx_scores;  // [kIdxBatch][max_seq / kIdxPool]
    int* idx_sel;       // [kIdxBatch][kIdxTopBlocks]
    float* logits;
    unsigned long long* best;
    int* arg;
};

uint64_t layer_expert_bytes(const Layer& L) {
    return align256(L.e_gate.slice) + align256(L.e_up.slice) + align256(L.e_down.slice);
}

uint64_t expert_set_bytes(const Model& m) {  // the largest gate + up + down of one expert over the layers
    uint64_t b = 0;
    for (const Layer& L : m.layers) b = std::max(b, layer_expert_bytes(L));
    return b;
}

uint64_t total_expert_bytes(const Model& m) {
    uint64_t b = 0;
    for (const Layer& L : m.layers) b += layer_expert_bytes(L) * kNExp;
    return b;
}

void carve(Arena& a, const Model& m, int tc, int max_seq, Bufs* b, std::vector<Layer>* layers) {
    const uint64_t T = tc;
    b->R = a.take<float>(T * kDH);
    b->xn = a.take<float>(T * kDH);
    b->xq = a.take<int8_t>(T * kDH);
    b->xd = a.take<float>(T * kDH / 32);
    b->y = a.take<float>(T * kInjRows);
    b->loq = a.take<int8_t>(T * kLow);
    b->lod = a.take<float>(T * kLow / 32);
    b->inj = a.take<float>(T * kHc);
    b->g = a.take<float>(T * kDH);
    b->cur = a.take<float>(T * kD);
    b->cq = a.take<int8_t>(T * kD);
    b->cd = a.take<float>(T * kD / 32);
    b->qkvz = a.take<float>(T * kQkvz);
    b->ba = a.take<float>(T * 2 * kHv);
    b->conv = a.take<float>(T * kConvC);
    b->o = a.take<float>(T * kDInner);
    b->oq = a.take<int8_t>(T * kDInner);
    b->od = a.take<float>(T * kDInner / 32);
    b->blk = a.take<float>(T * kD);
    b->rlog = a.take<float>(T * kNExp);
    b->ids = a.take<int>(T * kNUsed);
    b->wts = a.take<float>(T * kNUsed);
    b->sg = a.take<float>(T);
    b->gs = a.take<float>(T * kFf);
    b->us = a.take<float>(T * kFf);
    b->swq = a.take<int8_t>(T * kFf);
    b->swd = a.take<float>(T * kFf / 32);
    b->sh = a.take<float>(T * kD);
    b->ybuf = a.take<float>(T * kNUsed * kD);
    b->idx = a.take<int>(T * kNUsed * 2);
    b->xgq = a.take<int8_t>(T * kD);
    b->xgd = a.take<float>(T * kD / 32);
    // One column per use of an expert: up to T for a single expert, up to kMaxPairs for a group.
    const uint64_t E = std::max<uint64_t>(T, kMaxPairs);
    b->eg = a.take<float>(E * kFf);
    b->eu = a.take<float>(E * kFf);
    b->esq = a.take<int8_t>(E * kFf);
    b->esd = a.take<float>(E * kFf / 32);
    b->edn = a.take<float>(T * kD);
    b->wave_ptrs = a.take<const uint8_t*>(static_cast<uint64_t>(m.cfg.n_layers) * kNExp);
    b->pair_ptrs = a.take<const uint8_t*>(kMaxPairs);
    b->hand_idle = a.take<unsigned long long>(2);
    b->rows = a.take<uint8_t>(T * m.embd_row_bytes);
    b->ple_raw = a.take<uint8_t>(T * kPleHeads * m.ple_row_bytes);
    // PLE scratch runs before layer 1's hc_attn mix; alias onto disjoint scratch buffers to save ~167 MB VRAM.
    static_assert(kDInner >= kPleDim + kD, "b->o holds ple_e and ple_val");
    static_assert(kConvC >= kDH, "b->conv holds ple_nv");
    b->ple_e = b->o;
    b->ple_val = b->o ? b->o + T * kPleDim : nullptr;
    b->ple_gv = b->xn;
    b->ple_nv = b->conv;
    b->ple_conv_state = a.take<float>(static_cast<uint64_t>(kPleHist) * kDH);
    b->idx_scores = a.take<float>(static_cast<uint64_t>(kIdxBatch) * (max_seq / kIdxPool));
    b->idx_sel = a.take<int>(static_cast<uint64_t>(kIdxBatch) * kIdxTopBlocks);
    b->logits = a.take<float>(static_cast<uint64_t>(kMaxCols) * m.cfg.vocab);
    b->best = a.take<unsigned long long>(kMaxCols);
    b->arg = a.take<int>(kMaxCols);
    for (Layer& L : *layers) {
        if (L.linear) {
            L.conv_state = a.take<float>(3 * kConvC);
            L.gdn_state = a.take<float>(static_cast<uint64_t>(kHv) * kDk * kDk);
        } else {
            L.kc = a.take<__half>(static_cast<uint64_t>(max_seq) * kHkv * kHd);
            L.vc = a.take<__half>(static_cast<uint64_t>(max_seq) * kHkv * kHd);
            L.idx_k_raw = a.take<__half>(static_cast<uint64_t>(max_seq) * kIdxHd);
            L.idx_k_pool = a.take<__half>(static_cast<uint64_t>(max_seq / kIdxPool) * kIdxHd);
        }
    }
}

uint64_t buffer_bytes(const Model& m, int tc, int max_seq) {
    Arena a;
    Bufs b{};
    std::vector<Layer> layers = m.layers;
    carve(a, m, tc, max_seq, &b, &layers);
    return align256(a.off);
}

// ------------------------------------------------------------------------------------------------
// GEMV dispatch: weight code x column tile NC (1..16)
// ------------------------------------------------------------------------------------------------

using LlFn = void (*)(const uint8_t*, const int8_t*, const float*, float*, int, int, int, int, cudaStream_t);
using LlIndFn = void (*)(const uint8_t* const*, int, size_t, const int8_t*, const float*, float*, int, int, int, int,
                         cudaStream_t);
using FFn = void (*)(const uint8_t*, const float*, float*, int, int, int, int, cudaStream_t);

// A launch function and the kernel it launches, which load_kernels needs.
template <class Fn>
struct Launcher {
    Fn launch = nullptr;
    const void* kernel = nullptr;
};

template <class... A>
const void* kernel_of(void (*k)(A...)) {
    return reinterpret_cast<const void*>(k);
}

template <int code, int NC>
void ll_launch(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int K, int ncols,
               cudaStream_t s) {
    const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
    const dim3 grid((rows + per_block - 1) / per_block, (ncols + NC - 1) / NC);
    k_gemv_ll<code, NC><<<grid, 128, 0, s>>>(W, xq, xd, y, ystride, rows, K, ncols);
}

template <int code, int NC>
void ll_ind_launch(const uint8_t* const* ptrs, int slot_idx, size_t mat_off, const int8_t* xq, const float* xd,
                   float* y, int ystride, int rows, int K, int ncols, cudaStream_t s) {
    const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
    const dim3 grid((rows + per_block - 1) / per_block, (ncols + NC - 1) / NC);
    k_gemv_ll_ind<code, NC><<<grid, 128, 0, s>>>(ptrs, slot_idx, mat_off, xq, xd, y, ystride, rows, K, ncols);
}

using GroupFn = void (*)(const uint8_t* const*, size_t, size_t, int, const int8_t*, const float*, float*, float*, int,
                         int, int, cudaStream_t);

template <int code, int N>
void group_launch(const uint8_t* const* ptrs, size_t off0, size_t off1, int pairs_per_x, const int8_t* xq,
                  const float* xd, float* y0, float* y1, int rows, int K, int pairs, cudaStream_t s) {
    k_expert_gemv_group<code, N><<<expert_group_grid(code, N, rows, pairs), kExpertGroupThreads, 0, s>>>(
        ptrs, off0, off1, pairs_per_x, xq, xd, y0, y1, rows, K);
}

template <int code, int NC>
void f_launch(const uint8_t* W, const float* x, float* y, int ystride, int rows, int K, int ncols, cudaStream_t s) {
    const dim3 grid((rows + 3) / 4, (ncols + NC - 1) / NC);
    k_fgemv<code, NC><<<grid, 128, 0, s>>>(W, x, y, ystride, rows, K, ncols);
}

template <int code, int... I>
std::array<Launcher<LlFn>, kMaxCols> ll_launchers(std::integer_sequence<int, I...>) {
    return {{{&ll_launch<code, I + 1>, kernel_of(k_gemv_ll<code, I + 1>)}...}};
}

template <int code>
const std::array<Launcher<LlFn>, kMaxCols>& ll_table() {
    static const auto t = ll_launchers<code>(std::make_integer_sequence<int, kMaxCols>());
    return t;
}

template <int code>
const std::array<LlIndFn, kMaxCols>& ll_ind_table() {
    static const std::array<LlIndFn, kMaxCols> t = {
        &ll_ind_launch<code, 1>,  &ll_ind_launch<code, 2>,  &ll_ind_launch<code, 3>,  &ll_ind_launch<code, 4>,
        &ll_ind_launch<code, 5>,  &ll_ind_launch<code, 6>,  &ll_ind_launch<code, 7>,  &ll_ind_launch<code, 8>,
        &ll_ind_launch<code, 9>,  &ll_ind_launch<code, 10>, &ll_ind_launch<code, 11>, &ll_ind_launch<code, 12>,
        &ll_ind_launch<code, 13>, &ll_ind_launch<code, 14>, &ll_ind_launch<code, 15>, &ll_ind_launch<code, 16>,
    };
    return t;
}

template <int code, int... I>
std::array<Launcher<FFn>, kMaxCols> f_launchers(std::integer_sequence<int, I...>) {
    return {{{&f_launch<code, I + 1>, kernel_of(k_fgemv<code, I + 1>)}...}};
}

template <int code>
const std::array<Launcher<FFn>, kMaxCols>& f_table() {
    static const auto t = f_launchers<code>(std::make_integer_sequence<int, kMaxCols>());
    return t;
}

const std::array<Launcher<LlFn>, kMaxCols>* ll_fns(int code) {
    switch (code) {
        case akd::kQtQ8_0: return &ll_table<akd::kQtQ8_0>();
        case akd::kQtQ4_K: return &ll_table<akd::kQtQ4_K>();
        case akd::kQtQ5_K: return &ll_table<akd::kQtQ5_K>();
        case akd::kQtQ6_K: return &ll_table<akd::kQtQ6_K>();
        case akd::kQtIQ4_XS: return &ll_table<akd::kQtIQ4_XS>();
        default: return nullptr;
    }
}

const std::array<Launcher<FFn>, kMaxCols>* f_fns(int code) {
    switch (code) {
        case akd::kQtF32: return &f_table<akd::kQtF32>();
        case akd::kQtBF16: return &f_table<akd::kQtBF16>();
        default: return nullptr;
    }
}

const std::array<LlIndFn, kMaxCols>* ll_ind_fns(int code) {
    switch (code) {
        case akd::kQtQ8_0: return &ll_ind_table<akd::kQtQ8_0>();
        case akd::kQtQ4_K: return &ll_ind_table<akd::kQtQ4_K>();
        case akd::kQtQ5_K: return &ll_ind_table<akd::kQtQ5_K>();
        case akd::kQtQ6_K: return &ll_ind_table<akd::kQtQ6_K>();
        case akd::kQtIQ4_XS: return &ll_ind_table<akd::kQtIQ4_XS>();
        default: return nullptr;
    }
}

template <int code, int N>
Launcher<GroupFn> group_launcher() {
    return {&group_launch<code, N>, kernel_of(k_expert_gemv_group<code, N>)};
}

template <int N>
Launcher<GroupFn> group_fn(int code) {
    switch (code) {
        case akd::kQtQ8_0: return group_launcher<akd::kQtQ8_0, N>();
        case akd::kQtQ4_K: return group_launcher<akd::kQtQ4_K, N>();
        case akd::kQtQ5_K: return group_launcher<akd::kQtQ5_K, N>();
        case akd::kQtQ6_K: return group_launcher<akd::kQtQ6_K, N>();
        case akd::kQtIQ4_XS: return group_launcher<akd::kQtIQ4_XS, N>();
        default: return {};
    }
}

// ------------------------------------------------------------------------------------------------
// Pinned host memory: token_embd in chunks (halving on failure), staging buffers
// ------------------------------------------------------------------------------------------------

struct PinnedRows {
    std::vector<uint8_t*> chunks;
    uint64_t rows_per_chunk = 0;
    uint64_t row_bytes = 0;
    uint64_t bytes = 0;
    const uint8_t* row(int tok) const {
        return chunks[tok / rows_per_chunk] + (tok % rows_per_chunk) * row_bytes;
    }
    void release() {
        for (uint8_t* c : chunks) cudaFreeHost(c);
        chunks.clear();
    }
};

// Pins `rows` rows of `row_bytes`: one allocation if the driver grants it, else chunks halving down to 1 MiB, then
// TORSION_ERR_OOM naming the sizes.
ak_status pin_rows(uint64_t rows, uint64_t row_bytes, PinnedRows* p) {
    const uint64_t total = rows * row_bytes;
    uint64_t chunk_rows = rows;
    const uint64_t min_rows = (1ull << 20) / row_bytes;
    while (true) {
        bool ok = true;
        for (uint64_t r = 0; r < rows; r += chunk_rows) {
            const uint64_t n = std::min(chunk_rows, rows - r);
            void* q = nullptr;
            if (cudaHostAlloc(&q, n * row_bytes, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
            p->chunks.push_back(static_cast<uint8_t*>(q));
        }
        if (ok) {
            p->rows_per_chunk = chunk_rows;
            p->row_bytes = row_bytes;
            p->bytes = total;
            return AK_OK;
        }
        p->release();
        if (chunk_rows <= min_rows) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: cannot pin %.1f MiB of host memory for token_embd (refused down to %.1f MiB "
                                "chunks)",
                                total / kMiB, chunk_rows * static_cast<double>(row_bytes) / kMiB);
        }
        chunk_rows = std::max(min_rows, chunk_rows / 2);
    }
}

ak_status pin(uint64_t bytes, const char* what, void** out) {
    if (cudaHostAlloc(out, bytes, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        *out = nullptr;
        return torsion_fail(TORSION_ERR_OOM, "qwen4exp: cannot pin %.1f MiB of host memory for %s", bytes / kMiB, what);
    }
    return AK_OK;
}

// ------------------------------------------------------------------------------------------------
// Expert tiers: VRAM slot cache (LFU with aging), chunked pinned RAM tier, file-tier staging
// ------------------------------------------------------------------------------------------------

struct ExpertManager {
    // Starting backing tier per expert [n_layers * kNExp]: VRAM (preloaded), RAM, or FILE.
    std::vector<uint8_t> home_tier;
    // Pinned host RAM tier: chunked allocations + per-expert contiguous [gate | up | down] pointer (or nullptr).
    std::vector<uint8_t*> ram_chunks;
    std::vector<uint8_t*> ram_ptr;  // [n_layers * kNExp]
    uint64_t ram_bytes = 0;

    // VRAM expert pool: either full-preload (all experts packed tightly) or dynamic LFU slot cache.
    uint8_t* vram_blob = nullptr;
    uint64_t vram_bytes = 0;
    bool full_preload = false;
    uint64_t slot_stride = 0;  // eset in dynamic mode
    int n_slots = 0;
    std::vector<const uint8_t*> preload_ptr;  // [n_layers * kNExp] when full_preload
    std::vector<int> slot_of;                 // [n_layers * kNExp]: current slot index or -1
    std::vector<int> owner_layer;             // [n_slots]
    std::vector<int> owner_exp;               // [n_slots]
    std::vector<uint64_t> slot_last;          // [n_slots], lfu_tick of the last use
    std::vector<uint8_t> slot_pinned;         // [n_slots], pinned for the active wave
    std::vector<uint8_t> slot_copying;        // [n_slots], in `promotions`: neither a hit nor a victim
    std::vector<uint32_t> freq;               // [n_layers * kNExp], an expert's uses, halved now and then
    std::vector<cudaEvent_t> ev_slot_ready;   // [n_slots], copy_stream -> compute stream
    std::vector<cudaEvent_t> ev_slot_used;    // [n_slots], compute stream -> copy_stream
    uint64_t lfu_tick = 0;
    uint64_t lfu_lookups = 0;

    // Background copies of the hybrid pass, oldest first. No stream waits for them: the host asks for ev_slot_ready of
    // the slot and only then uses the slot. A pass that copies its misses begins when they are all done.
    struct Promotion {
        int slot;
        int stage;  // the staging slot it copies from, -1 if it copies from the RAM tier
    };
    std::deque<Promotion> promotions;

    // Pinned file-tier staging ring.
    uint8_t* h_fstage[kFileStage] = {};
    cudaEvent_t ev_fstage_done[kFileStage] = {};
    int fstage_next = 0;
    bool stage_busy[kFileStage] = {};  // a promotion copies from it

    // Compute-stream stall timing where the experts are copied: a pool of timing events recorded on the compute
    // stream, read in pairs (start, end) once the stream has passed them (after the next ev_ids sync, or at the end of
    // a pass); then the pool is reused. A wide pass records one pair per wave around the gap while the host schedules
    // the wave's misses, and one around each cudaStreamWaitEvent(ev_slot_ready). A narrow pass records one pair per
    // wave with misses: from the launch of the hits, over the scheduling, to the end of the wait for all copies.
    std::vector<cudaEvent_t> ev_stall;
    std::vector<std::pair<int, int>> stall_pairs;  // recorded, not yet read
    int stall_next = 0;
    int n_demoted = 0;  // RAM-tier experts left to the file tier because pinning was refused

    static size_t key(int layer, int x) { return static_cast<size_t>(layer) * kNExp + x; }
    const uint8_t* slot_ptr(int sl) const { return vram_blob + static_cast<uint64_t>(sl) * slot_stride; }

    // Counts one lookup of an expert; every `age` lookups all counts are halved (0 = never).
    void touch(size_t k, int age) {
        ++lfu_tick;
        ++lfu_lookups;
        if (age > 0 && lfu_lookups % static_cast<uint64_t>(age) == 0) {
            for (uint32_t& f : freq) f >>= 1;
        }
        freq[k] = std::min<uint32_t>(freq[k] + 1, 0x7fffffffu);
    }

    // The slot to overwrite next: an empty one, else the one whose expert has the lowest count, the least recently used
    // among equals. Never a pinned slot, one with a copy in flight, or one used at tick `protect` or later. -1: none.
    int coldest_slot(uint64_t protect) const {
        int best = -1;
        uint32_t best_f = UINT32_MAX;
        uint64_t best_t = UINT64_MAX;
        for (int sl = 0; sl < n_slots; ++sl) {
            if (slot_pinned[sl] || slot_copying[sl]) continue;
            if (owner_layer[sl] < 0) return sl;
            if (slot_last[sl] >= protect) continue;
            const uint32_t f = freq[key(owner_layer[sl], owner_exp[sl])];
            if (f < best_f || (f == best_f && slot_last[sl] < best_t)) {
                best_f = f;
                best_t = slot_last[sl];
                best = sl;
            }
        }
        return best;
    }

    void empty_slot(int sl) {
        if (owner_layer[sl] >= 0) slot_of[key(owner_layer[sl], owner_exp[sl])] = -1;
        owner_layer[sl] = -1;
        owner_exp[sl] = -1;
    }

    void fill_slot(int sl, int layer, int x) {
        owner_layer[sl] = layer;
        owner_exp[sl] = x;
        slot_of[key(layer, x)] = sl;
        slot_last[sl] = lfu_tick;
    }

    void release() {
        for (cudaEvent_t& ev : ev_slot_ready) {
            if (ev) cudaEventDestroy(ev);
        }
        ev_slot_ready.clear();
        for (cudaEvent_t& ev : ev_slot_used) {
            if (ev) cudaEventDestroy(ev);
        }
        ev_slot_used.clear();
        for (cudaEvent_t& ev : ev_fstage_done) {
            if (ev) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        for (cudaEvent_t& ev : ev_stall) {
            if (ev) cudaEventDestroy(ev);
        }
        ev_stall.clear();
        stall_pairs.clear();
        if (vram_blob) {
            cudaFree(vram_blob);
            vram_blob = nullptr;
        }
        for (uint8_t*& p : h_fstage) {
            if (p) {
                cudaFreeHost(p);
                p = nullptr;
            }
        }
        for (uint8_t* c : ram_chunks) cudaFreeHost(c);
        ram_chunks.clear();
        ram_ptr.clear();
    }
};

// ------------------------------------------------------------------------------------------------
// The engine
// ------------------------------------------------------------------------------------------------

std::atomic<bool> g_live{false};  // one instance per process (engine.h)

// What the hybrid pass keeps between layers and calls.
struct Hybrid {
    Handoff* h = nullptr;  // pinned
    std::unique_ptr<torsion::cpu::ExpertPool> pool;  // null: experts are computed on the GPU only
    std::vector<torsion::cpu::ExpertJob> jobs;
    bool scatter = false;   // expert_compute 2
    int promote_max = 0;
    uint64_t draws = 0;     // of scatter
    // Numbers of the handoff, from 1 on: the last layer's, the running or last pass's (its first layer's), and the
    // first one the running call may give.
    uint64_t last_layer = 0;
    uint64_t pass = 0;
    uint64_t call = 1;
    uint64_t cpu_uses = 0;
    uint64_t promoted = 0;
    double cpu_ms = 0;
};

struct Q4Engine {
    Model m;
    torsion_host_io io{};
    int dev = 0;
    int max_seq = 0;
    int tc = 0;        // buffer columns: max(pf_cols, kMaxCols)
    int pf_cols = 0;
    int gemv_nc = 0;
    int lfu_age = kLfuAgeDefault;
    uint64_t pin_limit = 0;              // test hook (bytes): the RAM tier's simulated pinning ceiling, 0 = none
    uint64_t vram = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_ids = nullptr;
    uint8_t* wblob = nullptr;
    char* arena = nullptr;
    Bufs b{};
    PinnedRows embd;
    uint8_t* h_rows = nullptr;           // pinned [tc][kRowBytes]
    uint8_t* h_ple_raw = nullptr;        // pinned [tc][kPleHeads][ple_row_bytes]
    int* h_ids = nullptr;                // pinned [tc][8]
    int* h_idx = nullptr;                // pinned [tc * 8 * 2]
    const uint8_t** h_wave_ptrs = nullptr;  // pinned [n_layers * kNExp]
    const uint8_t** h_pair_ptrs = nullptr;  // pinned [kMaxGroups][kMaxPairs], a layer's groups
    uint64_t eset = 0;                   // bytes of largest expert's gate + up + down slot
    ExpertManager ex;
    Hybrid hy;
    bool stuck = false;                  // the GPU did not finish its work in time: nothing may be reused or freed
    int p = 0;                           // committed positions
    std::vector<int32_t> seq_tokens;     // committed token history for PLE n-gram hashing
    bool ready = false;
    // expert statistics by tier (VRAM = 0, RAM = 1, FILE = 2)
    uint64_t hits[3] = {0, 0, 0};
    uint64_t bytes_in[3] = {0, 0, 0};
    double stall_ms = 0;
    std::vector<uint64_t> layer_hits;
};

Q4Engine* E(torsion_engine* e) { return reinterpret_cast<Q4Engine*>(e); }

ak_status read_at(const Q4Engine& e, int file, uint64_t off, uint64_t len, void* dst) {
    const torsion_status st = e.io.read_at(e.io.ctx, file, off, len, dst);
    if (st != TORSION_OK) {
        return torsion_fail(st, "qwen4exp: reading %llu bytes at %llu of shard %d failed",
                            static_cast<unsigned long long>(len), static_cast<unsigned long long>(off), file);
    }
    return AK_OK;
}

// Waits until everything queued on a stream has run or failed; false if that takes longer than kHostWait. Leaves the
// last error message alone.
bool wait_idle(cudaStream_t s) {
    const auto t0 = std::chrono::steady_clock::now();
    while (cudaStreamQuery(s) == cudaErrorNotReady) {
        if (std::chrono::steady_clock::now() - t0 > kHostWait) return false;
        std::this_thread::yield();
    }
    return true;
}

void destroy_engine(Q4Engine* e) {
    if (!e) return;
    cudaSetDevice(e->dev);
    if (e->stuck || (e->stream && !wait_idle(e->stream)) || (e->copy_stream && !wait_idle(e->copy_stream))) {
        std::fprintf(stderr, "qwen4exp: the GPU does not finish its work; its memory is not freed\n");
        e->hy.pool.reset();
        return;
    }
    e->ex.release();
    if (e->ev_ids) cudaEventDestroy(e->ev_ids);
    if (e->copy_stream) cudaStreamDestroy(e->copy_stream);
    if (e->stream) cudaStreamDestroy(e->stream);
    if (e->wblob) cudaFree(e->wblob);
    if (e->arena) cudaFree(e->arena);
    e->embd.release();
    for (void* p : {static_cast<void*>(e->h_rows), static_cast<void*>(e->h_ple_raw), static_cast<void*>(e->h_ids),
                    static_cast<void*>(e->h_idx), static_cast<void*>(e->h_wave_ptrs),
                    static_cast<void*>(e->h_pair_ptrs), static_cast<void*>(e->hy.h)}) {
        if (p) cudaFreeHost(p);
    }
    delete e;
}

// Dense weights: read through the host I/O into two pinned staging buffers, copied to the blob as they fill.
ak_status load_weights(Q4Engine* e, const WeightPlan& wp) {
    void* stage[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    ak_status st = pin(kLoadChunk, "weight staging", &stage[0]);
    if (st == AK_OK) st = pin(kLoadChunk, "weight staging", &stage[1]);
    for (cudaEvent_t& x : ev) {
        if (st == AK_OK) st = ck(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    }
    int k = 0;
    for (const auto& [t, mat] : wp.list) {
        if (st != AK_OK) break;
        const uint64_t bytes = tensor_bytes(*t);
        for (uint64_t o = 0; o < bytes && st == AK_OK; o += kLoadChunk) {
            const uint64_t n = std::min<uint64_t>(kLoadChunk, bytes - o);
            st = ck(cudaEventSynchronize(ev[k]));
            if (st == AK_OK) st = read_at(*e, t->file, t->offset + o, n, stage[k]);
            if (st == AK_OK) st = ck(cudaMemcpyAsync(e->wblob + mat->off + o, stage[k], n, cudaMemcpyHostToDevice, e->stream));
            if (st == AK_OK) st = ck(cudaEventRecord(ev[k], e->stream));
            k ^= 1;
        }
    }
    if (st == AK_OK) st = ck(cudaStreamSynchronize(e->stream));
    cudaStreamSynchronize(e->stream);
    for (cudaEvent_t x : ev) {
        if (x) cudaEventDestroy(x);
    }
    for (void* s : stage) {
        if (s) cudaFreeHost(s);
    }
    return st;
}

ak_status load_embd(Q4Engine* e) {
    const uint64_t rows = e->m.cfg.vocab;
    const uint64_t rb = e->m.embd_row_bytes;
    TRY(pin_rows(rows, rb, &e->embd));
    for (uint64_t r = 0; r < rows; r += e->embd.rows_per_chunk) {
        const uint64_t n = std::min(e->embd.rows_per_chunk, rows - r);
        uint8_t* dst = e->embd.chunks[r / e->embd.rows_per_chunk];
        for (uint64_t o = 0; o < n * rb; o += kLoadChunk) {
            const uint64_t len = std::min<uint64_t>(kLoadChunk, n * rb - o);
            TRY(read_at(*e, e->m.embd_file, e->m.embd_offset + r * rb + o, len, dst + o));
        }
    }
    return AK_OK;
}

ak_status read_expert(const Q4Engine& e, const Layer& L, int x, uint8_t* dst) {
    const uint64_t og = 0, ou = align256(L.e_gate.slice), od = ou + align256(L.e_up.slice);
    TRY(read_at(e, L.e_gate.file, L.e_gate.offset + static_cast<uint64_t>(x) * L.e_gate.slice, L.e_gate.slice, dst + og));
    TRY(read_at(e, L.e_up.file, L.e_up.offset + static_cast<uint64_t>(x) * L.e_up.slice, L.e_up.slice, dst + ou));
    TRY(read_at(e, L.e_down.file, L.e_down.offset + static_cast<uint64_t>(x) * L.e_down.slice, L.e_down.slice, dst + od));
    return AK_OK;
}

// Initializes the VRAM slot cache (or full VRAM preload), chunked pinned RAM tier, and file staging ring.
ak_status init_experts(Q4Engine* e, const torsion_placement* pl, uint64_t engine_vram_need, size_t free_b,
                       size_t total_b) {
    const int NL = e->m.cfg.n_layers;
    const size_t total_ex = static_cast<size_t>(NL) * kNExp;
    ExpertManager& ex = e->ex;
    ex.home_tier.assign(total_ex, TORSION_TIER_FILE);
    ex.ram_ptr.assign(total_ex, nullptr);
    ex.slot_of.assign(total_ex, -1);
    ex.freq.assign(total_ex, 0);

    // 1. Validate / build starting tiers (exclusive: VRAM, RAM, or FILE).
    if (pl->expert_tier) {
        if (pl->n_moe_layers != NL || pl->n_experts != kNExp) {
            return torsion_fail(TORSION_ERR_INVALID,
                                "qwen4exp: placement.expert_tier has %d x %d entries, expected %d x %d",
                                pl->n_moe_layers, pl->n_experts, NL, kNExp);
        }
        for (size_t i = 0; i < total_ex; ++i) {
            if (pl->expert_tier[i] > TORSION_TIER_FILE) {
                return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: invalid tier %u at expert %zu", pl->expert_tier[i], i);
            }
            ex.home_tier[i] = pl->expert_tier[i];
        }
    } else if (pl->ram_expert_bytes > 0) {
        // M3-R5 fallback when a RAM budget is given without an explicit tier array: fill lowest expert ids per layer.
        uint64_t left = pl->ram_expert_bytes;
        for (int x = 0; x < kNExp; ++x) {
            for (int l = 0; l < NL; ++l) {
                const uint64_t eb = layer_expert_bytes(e->m.layers[l]);
                if (left >= eb) {
                    ex.home_tier[static_cast<size_t>(l) * kNExp + x] = TORSION_TIER_RAM;
                    left -= eb;
                }
            }
        }
    }

    uint64_t needed_ram = 0;
    size_t n_vram_pre = 0;
    for (int l = 0; l < NL; ++l) {
        const uint64_t eb = layer_expert_bytes(e->m.layers[l]);
        for (int x = 0; x < kNExp; ++x) {
            const uint8_t t = ex.home_tier[static_cast<size_t>(l) * kNExp + x];
            if (t == TORSION_TIER_RAM) needed_ram += eb;
            if (t == TORSION_TIER_VRAM) ++n_vram_pre;
        }
    }
    if (needed_ram > pl->ram_expert_bytes) {
        return torsion_fail(TORSION_ERR_OOM,
                            "qwen4exp: RAM-tier experts need %.1f MiB, exceeding placement.ram_expert_bytes %.1f MiB",
                            needed_ram / kMiB, pl->ram_expert_bytes / kMiB);
    }

    // 2. Size and allocate VRAM expert pool using actual free VRAM after dense weights & arena are allocated.
    size_t now_free = free_b;
    (void)cudaMemGetInfo(&now_free, &total_b);
    const uint64_t driver_headroom = 128ull << 20;
    const uint64_t usable_vram = now_free > driver_headroom ? now_free - driver_headroom : 0;
    const uint64_t all_bytes = total_expert_bytes(e->m);
    ex.full_preload = (n_vram_pre == total_ex);
    if (ex.full_preload) {
        if (pl->vram_expert_bytes > 0 && pl->vram_expert_bytes < all_bytes) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: preloading all experts needs %.1f MiB, placement.vram_expert_bytes is %.1f MiB",
                                all_bytes / kMiB, pl->vram_expert_bytes / kMiB);
        }
        if (all_bytes > usable_vram) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: preloading all experts needs %.0f MiB of VRAM, but only %.0f MiB are free",
                                all_bytes / kMiB, usable_vram / kMiB);
        }
        ex.vram_bytes = all_bytes;
    } else if (pl->vram_expert_bytes > 0) {
        if (pl->vram_expert_bytes / e->eset < kNUsed) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: placement.vram_expert_bytes (%.1f MiB) cannot hold %d experts (need at least "
                                "%.1f MiB)",
                                pl->vram_expert_bytes / kMiB, kNUsed, (kNUsed * e->eset) / kMiB);
        }
        const uint64_t budget = std::min<uint64_t>(pl->vram_expert_bytes, usable_vram);
        const uint64_t slots = budget / e->eset;
        if (slots < kNUsed) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: expert cache needs at least %.1f MiB (%d experts), only %.1f MiB of %.0f MiB "
                                "VRAM remain after dense weights and caches",
                                (kNUsed * e->eset) / kMiB, kNUsed, usable_vram / kMiB, total_b / kMiB);
        }
        ex.n_slots = static_cast<int>(std::min<uint64_t>(slots, total_ex));
        ex.slot_stride = e->eset;
        ex.vram_bytes = static_cast<uint64_t>(ex.n_slots) * ex.slot_stride;
    } else {
        ex.n_slots = kExpGroup;
        ex.slot_stride = e->eset;
        ex.vram_bytes = static_cast<uint64_t>(ex.n_slots) * ex.slot_stride;
        if (ex.vram_bytes > usable_vram) {
            return torsion_fail(TORSION_ERR_OOM,
                                "qwen4exp: fallback expert staging needs %.1f MiB, only %.1f MiB VRAM remain",
                                ex.vram_bytes / kMiB, usable_vram / kMiB);
        }
    }
    TRY(ck(cudaMalloc(&ex.vram_blob, ex.vram_bytes)));
    e->vram = engine_vram_need + ex.vram_bytes;

    // 3. Allocate pinned file-tier staging ring + timing events.
    void* q = nullptr;
    for (int i = 0; i < kFileStage; ++i) {
        TRY(pin(e->eset, "file-tier expert staging", &q));
        ex.h_fstage[i] = static_cast<uint8_t*>(q);
        TRY(ck(cudaEventCreateWithFlags(&ex.ev_fstage_done[i], cudaEventDisableTiming)));
    }
    // One layer's worth of stall pairs: a wait per missed expert plus the scheduling gap of each wave (at most
    // kNExp waves of one expert each).
    ex.ev_stall.resize(4 * kNExp, nullptr);
    for (cudaEvent_t& ev : ex.ev_stall) TRY(ck(cudaEventCreate(&ev)));

    // 4. Allocate the pinned RAM tier in chunks, halving the chunk when the driver refuses one. When it refuses
    //    even a single expert, pinning stops and the remaining RAM-tier experts are demoted to the file tier: they
    //    keep a null ram_ptr, which moe_block reads as a file-tier miss (every expert is readable from the files,
    //    so this changes no bit). The allocations that are required (token_embd, staging, host buffers) were made
    //    before and still fail with TORSION_ERR_OOM.
    if (needed_ram > 0) {
        struct RamItem {
            int l, x;
            uint64_t bytes;
        };
        std::vector<RamItem> items;
        items.reserve(total_ex);
        for (int l = 0; l < NL; ++l) {
            const uint64_t eb = layer_expert_bytes(e->m.layers[l]);
            for (int x = 0; x < kNExp; ++x) {
                if (ex.home_tier[static_cast<size_t>(l) * kNExp + x] == TORSION_TIER_RAM) items.push_back({l, x, eb});
            }
        }
        uint64_t chunk_cap = kRamChunkMax;
        size_t idx = 0;
        uint64_t pinned_so_far = 0;
        uint64_t refused = 0;
        while (idx < items.size()) {
            uint64_t want = 0;
            size_t end = idx;
            while (end < items.size() && (end == idx || want + items[end].bytes <= chunk_cap)) {
                want += items[end].bytes;
                ++end;
            }
            void* chunk = nullptr;
            const bool injected = e->pin_limit > 0 && pinned_so_far + want > e->pin_limit;
            if (injected || cudaHostAlloc(&chunk, want, cudaHostAllocDefault) != cudaSuccess) {
                if (!injected) cudaGetLastError();
                if (end == idx + 1 || chunk_cap <= e->eset) {
                    refused = want;
                    break;
                }
                chunk_cap = std::max(e->eset, want / 2);
                continue;
            }
            uint8_t* base = static_cast<uint8_t*>(chunk);
            ex.ram_chunks.push_back(base);
            uint64_t off = 0;
            for (size_t k = idx; k < end; ++k) {
                ex.ram_ptr[static_cast<size_t>(items[k].l) * kNExp + items[k].x] = base + off;
                off += items[k].bytes;
            }
            pinned_so_far += want;
            idx = end;
        }
        ex.ram_bytes = pinned_so_far;
        if (idx < items.size()) {
            for (size_t k = idx; k < items.size(); ++k) {
                ex.home_tier[static_cast<size_t>(items[k].l) * kNExp + items[k].x] = TORSION_TIER_FILE;
            }
            ex.n_demoted = static_cast<int>(items.size() - idx);
            std::fprintf(stderr,
                         "qwen4exp: pinned %.1f of %.1f MiB for the RAM expert tier; %d experts demoted to the file "
                         "tier (%s refused a %.1f MiB pinned chunk)\n",
                         pinned_so_far / kMiB, needed_ram / kMiB, ex.n_demoted,
                         e->pin_limit > 0 ? "the pin_limit_mib test hook" : "the driver", refused / kMiB);
        }
        // Populate RAM-tier experts in sequential shard/tensor order (gate, then up, then down per layer).
        for (int l = 0; l < NL; ++l) {
            const Layer& L = e->m.layers[l];
            const uint64_t og = 0, ou = align256(L.e_gate.slice), od = ou + align256(L.e_up.slice);
            for (int x = 0; x < kNExp; ++x) {
                uint8_t* dst = ex.ram_ptr[static_cast<size_t>(l) * kNExp + x];
                if (dst) TRY(read_at(*e, L.e_gate.file, L.e_gate.offset + static_cast<uint64_t>(x) * L.e_gate.slice,
                                     L.e_gate.slice, dst + og));
            }
            for (int x = 0; x < kNExp; ++x) {
                uint8_t* dst = ex.ram_ptr[static_cast<size_t>(l) * kNExp + x];
                if (dst) TRY(read_at(*e, L.e_up.file, L.e_up.offset + static_cast<uint64_t>(x) * L.e_up.slice,
                                     L.e_up.slice, dst + ou));
            }
            for (int x = 0; x < kNExp; ++x) {
                uint8_t* dst = ex.ram_ptr[static_cast<size_t>(l) * kNExp + x];
                if (dst) TRY(read_at(*e, L.e_down.file, L.e_down.offset + static_cast<uint64_t>(x) * L.e_down.slice,
                                     L.e_down.slice, dst + od));
            }
        }
    }

    // 5. Initialize VRAM slot metadata / preload VRAM-tier experts.
    if (ex.full_preload) {
        ex.preload_ptr.assign(total_ex, nullptr);
        uint64_t off = 0;
        for (int l = 0; l < NL; ++l) {
            const Layer& L = e->m.layers[l];
            const uint64_t eb = layer_expert_bytes(L);
            for (int x = 0; x < kNExp; ++x) {
                const int fi = ex.fstage_next;
                ex.fstage_next = (ex.fstage_next + 1) % kFileStage;
                TRY(ck(cudaEventSynchronize(ex.ev_fstage_done[fi])));
                TRY(read_expert(*e, L, x, ex.h_fstage[fi]));
                uint8_t* dst = ex.vram_blob + off;
                TRY(ck(cudaMemcpyAsync(dst, ex.h_fstage[fi], eb, cudaMemcpyHostToDevice, e->copy_stream)));
                TRY(ck(cudaEventRecord(ex.ev_fstage_done[fi], e->copy_stream)));
                ex.preload_ptr[static_cast<size_t>(l) * kNExp + x] = dst;
                off += eb;
            }
        }
        TRY(ck(cudaStreamSynchronize(e->copy_stream)));
    } else {
        ex.owner_layer.assign(ex.n_slots, -1);
        ex.owner_exp.assign(ex.n_slots, -1);
        ex.slot_last.assign(ex.n_slots, 0);
        ex.slot_pinned.assign(ex.n_slots, 0);
        ex.slot_copying.assign(ex.n_slots, 0);
        ex.ev_slot_ready.resize(ex.n_slots, nullptr);
        ex.ev_slot_used.resize(ex.n_slots, nullptr);
        for (int s = 0; s < ex.n_slots; ++s) {
            TRY(ck(cudaEventCreateWithFlags(&ex.ev_slot_ready[s], cudaEventDisableTiming)));
            TRY(ck(cudaEventCreateWithFlags(&ex.ev_slot_used[s], cudaEventDisableTiming)));
        }
        if (n_vram_pre > static_cast<size_t>(ex.n_slots)) {
            std::fprintf(stderr,
                         "qwen4exp: %zu experts start in VRAM but the cache has %d slots; the other %zu start in the "
                         "file tier\n",
                         n_vram_pre, ex.n_slots, n_vram_pre - static_cast<size_t>(ex.n_slots));
        }
        int next_slot = 0;
        for (int l = 0; l < NL && next_slot < ex.n_slots; ++l) {
            const Layer& L = e->m.layers[l];
            const uint64_t eb = layer_expert_bytes(L);
            for (int x = 0; x < kNExp && next_slot < ex.n_slots; ++x) {
                if (ex.home_tier[static_cast<size_t>(l) * kNExp + x] != TORSION_TIER_VRAM) continue;
                const int fi = ex.fstage_next;
                ex.fstage_next = (ex.fstage_next + 1) % kFileStage;
                TRY(ck(cudaEventSynchronize(ex.ev_fstage_done[fi])));
                TRY(read_expert(*e, L, x, ex.h_fstage[fi]));
                uint8_t* dst = ex.vram_blob + static_cast<uint64_t>(next_slot) * ex.slot_stride;
                TRY(ck(cudaMemcpyAsync(dst, ex.h_fstage[fi], eb, cudaMemcpyHostToDevice, e->copy_stream)));
                TRY(ck(cudaEventRecord(ex.ev_fstage_done[fi], e->copy_stream)));
                ex.fill_slot(next_slot, l, x);
                ex.freq[ExpertManager::key(l, x)] = 1;
                ++next_slot;
            }
        }
        for (size_t i = 0; i < total_ex; ++i) {  // the VRAM-tier experts that found no slot
            if (ex.home_tier[i] == TORSION_TIER_VRAM && ex.slot_of[i] < 0) ex.home_tier[i] = TORSION_TIER_FILE;
        }
        TRY(ck(cudaStreamSynchronize(e->copy_stream)));
    }
    return AK_OK;
}

// Adds the recorded stall pairs to stall_ms. Only call it once the compute stream has passed every recorded event
// (after an ev_ids sync or a stream sync).
ak_status flush_stall(Q4Engine& e) {
    ExpertManager& ex = e.ex;
    for (const auto& [a, z] : ex.stall_pairs) {
        float ms = 0.f;
        TRY(ck(cudaEventElapsedTime(&ms, ex.ev_stall[a], ex.ev_stall[z])));
        e.stall_ms += static_cast<double>(ms);
    }
    ex.stall_pairs.clear();
    ex.stall_next = 0;
    return AK_OK;
}

// ---- Passes
//
// Every kernel launched from here on in a pass of up to kMaxCols columns must be in load_kernels.

ak_status gemv(const Q4Engine& e, const Mat& m, const int8_t* xq, const float* xd, float* y, int ystride, int ncols) {
    const std::array<Launcher<LlFn>, kMaxCols>* t = ll_fns(m.code);
    if (!t) return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: no q8_1 GEMV for weight code %d", m.code);
    (*t)[e.gemv_nc - 1].launch(m.w, xq, xd, y, ystride, m.rows, m.K, ncols, e.stream);
    return AK_OK;
}

ak_status gemv_ind(const Q4Engine& e, int code, const uint8_t* const* ptrs, int slot_idx, size_t mat_off,
                   const int8_t* xq, const float* xd, float* y, int ystride, int rows, int K, int ncols) {
    const std::array<LlIndFn, kMaxCols>* t = ll_ind_fns(code);
    if (!t) return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: no indirect q8_1 GEMV for weight code %d", code);
    (*t)[e.gemv_nc - 1](ptrs, slot_idx, mat_off, xq, xd, y, ystride, rows, K, ncols, e.stream);
    return AK_OK;
}

ak_status fgemv(const Q4Engine& e, const Mat& m, const float* x, float* y, int ystride, int ncols) {
    const std::array<Launcher<FFn>, kMaxCols>* t = f_fns(m.code);
    if (!t) return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: no f32-activation GEMV for weight code %d", m.code);
    (*t)[e.gemv_nc - 1].launch(m.w, x, y, ystride, m.rows, m.K, ncols, e.stream);
    return AK_OK;
}

const float* fp(const Mat& m) { return reinterpret_cast<const float*>(m.w); }

// hc_mix (facts §3.2) on T columns of R: cur (f32 + q8_1) and, for a trunk module, inj.
ak_status hc_mix(const Q4Engine& e, const float* R, const Mat& norm, const Mat& di, const Mat& up, bool head, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    k_hc_norm<<<dim3(kHc, T), 256, 0, s>>>(R, fp(norm), b.xn, b.xq, b.xd, e.m.cfg.eps);
    TRY(gemv(e, di, b.xq, b.xd, b.y, di.rows, T));
    k_hc_lo<<<T, 256, 0, s>>>(b.y, di.rows, b.loq, b.lod, head ? nullptr : b.inj);
    TRY(gemv(e, up, b.loq, b.lod, b.g, kDH, T));
    if (head) {
        k_hc_pre<false><<<dim3(kD / 256, T), 256, 0, s>>>(b.xn, b.g, b.cur, b.cq, b.cd);
    } else {
        k_hc_pre<true><<<dim3(kD / 256, T), 256, 0, s>>>(b.xn, b.g, b.cur, b.cq, b.cd);
    }
    return AK_OK;
}

ak_status gdn_block(const Q4Engine& e, const Layer& L, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    TRY(gemv(e, L.qkvz, b.cq, b.cd, b.qkvz, kQkvz, T));
    TRY(gemv(e, L.ba, b.cq, b.cd, b.ba, 2 * kHv, T));
    k_gdn_conv<<<kConvC / 128, 128, 0, s>>>(b.qkvz, kQkvz, L.conv_state, fp(L.conv_w), b.conv, T);
    k_gdn<<<dim3(kHv, kDk / kGdnRows), 256, 0, s>>>(b.conv, b.ba, fp(L.dt_bias), fp(L.ssm_a), L.gdn_state, b.o, T,
                                                     e.m.cfg.eps / static_cast<float>(kDk),
                                                     1.0f / std::sqrt(static_cast<float>(kDk)));
    k_gdn_gated_norm<<<dim3(kHv, T), 128, 0, s>>>(b.o, b.qkvz, fp(L.ssm_norm), b.oq, b.od, e.m.cfg.eps);
    return gemv(e, L.ssm_out, b.oq, b.od, b.blk, kD, T);
}

ak_status attn_block(const Q4Engine& e, const Layer& L, int T, int pos0) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    float* qg = b.g;  // free once the mix is done
    float* kin = b.qkvz;
    float* vin = kin + static_cast<size_t>(T) * kHkv * kHd;
    float* idx_kraw = vin + static_cast<size_t>(T) * kHkv * kHd;
    float* idx_q = idx_kraw + static_cast<size_t>(T) * kIdxHd;
    static_assert(2 * kHkv * kHd + kIdxHd + kIdxHq * kIdxHd <= kQkvz, "b.qkvz holds k, v, idx_kraw, idx_q");
    float* qf = b.o;
    float* ya = b.conv;

    // §3.8 QSA indexer keys: always computed and cached from token 0; completed 4-token blocks are pooled.
    TRY(fgemv(e, L.idx_k_proj, b.cur, idx_kraw, kIdxHd, T));
    const size_t n_kraw = static_cast<size_t>(T) * kIdxHd;
    k_idx_store_raw<<<static_cast<unsigned>((n_kraw + 255) / 256), 256, 0, s>>>(idx_kraw, L.idx_k_raw, pos0, T);
    const int b_start = pos0 / kIdxPool;
    const int b_end = (pos0 + T) / kIdxPool;
    if (b_end > b_start) {
        const int nb = b_end - b_start;
        k_idx_pool<<<(nb + 3) / 4, 128, 0, s>>>(L.idx_k_raw, fp(L.idx_k_norm), L.idx_k_pool, b_start, nb,
                                                e.m.cfg.eps, e.m.cfg.theta_scale);
    }

    TRY(gemv(e, L.q, b.cq, b.cd, qg, kHq * 2 * kHd, T));
    TRY(gemv(e, L.k, b.cq, b.cd, kin, kHkv * kHd, T));
    TRY(gemv(e, L.v, b.cq, b.cd, vin, kHkv * kHd, T));
    k_attn_prep<<<dim3((kHq + kHkv + 7) / 8, T), 256, 0, s>>>(qg, kin, vin, fp(L.q_norm), fp(L.k_norm), qf, L.kc, L.vc,
                                                              pos0, e.m.cfg.eps, e.m.cfg.theta_scale);

    // Ranks <= 2050 see <= 512 completed blocks (mathematically dense); ranks >= 2051 attend sparsely.
    constexpr int kSparseFirstRank = kIdxTopBlocks * kIdxPool + (kIdxPool - 1);  // 2051
    const int c_dense = std::min(T, std::max(0, kSparseFirstRank - pos0));
    if (c_dense > 0) {
        k_attn<<<dim3(kHq / kAttnNr, c_dense), 256, 0, s>>>(qf, L.kc, L.vc, qg, ya, pos0);
    }
    const int n_sparse = T - c_dense;
    if (n_sparse > 0) {
        const int pos_s = pos0 + c_dense;
        TRY(fgemv(e, L.idx_q_proj, b.cur + static_cast<size_t>(c_dense) * kD, idx_q, kIdxHq * kIdxHd, n_sparse));
        k_idx_q_prep<<<dim3(kIdxHq, n_sparse), 32, 0, s>>>(idx_q, fp(L.idx_q_norm), pos_s, e.m.cfg.eps,
                                                           e.m.cfg.theta_scale);
        const int score_stride = e.max_seq / kIdxPool;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(kIdxHd));
        for (int c0 = 0; c0 < n_sparse; c0 += kIdxBatch) {
            const int bn = std::min(kIdxBatch, n_sparse - c0);
            const int bp = pos_s + c0;
            const int max_vis = (bp + bn) / kIdxPool;
            k_idx_score<<<dim3((max_vis + 7) / 8, bn), 256, 0, s>>>(
                idx_q + static_cast<size_t>(c0) * kIdxHq * kIdxHd, L.idx_k_pool, b.idx_scores, score_stride, bp,
                inv_sqrt_hd);
            k_idx_topk<<<bn, kIdxTopBlocks, 0, s>>>(b.idx_scores, score_stride, b.idx_sel, bp);
            k_attn_sparse<<<dim3(kHq / kAttnNr, bn), 256, 0, s>>>(
                qf + static_cast<size_t>(c_dense + c0) * kHq * kHd, L.kc, L.vc,
                qg + static_cast<size_t>(c_dense + c0) * kHq * 2 * kHd, b.idx_sel,
                ya + static_cast<size_t>(c_dense + c0) * kHq * kHd, bp);
        }
    }

    const size_t n = static_cast<size_t>(T) * kHq * kHd;
    k_quant<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(ya, b.oq, b.od, n);
    return gemv(e, L.o, b.oq, b.od, b.blk, kD, T);
}

// The launches of a group of experts in a pass of few columns, straight into ybuf: gate + up, activation and down over
// the layer's pairs, with the weights b.pair_ptrs names when they run (null: the pair is left out).
struct ExpertGroup {
    Launcher<GroupFn> gate_up, up, down;  // without `up`, gate_up computes both matrices
};

ak_status expert_group_of(const Layer& L, ExpertGroup* g) {
    const bool fused = L.e_gate.code == L.e_up.code;
    g->gate_up = fused ? group_fn<2>(L.e_gate.code) : group_fn<1>(L.e_gate.code);
    g->up = fused ? Launcher<GroupFn>{} : group_fn<1>(L.e_up.code);
    g->down = group_fn<1>(L.e_down.code);
    if (!g->gate_up.launch || !(fused || g->up.launch) || !g->down.launch) {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: no grouped q8_1 GEMV for weight codes %d, %d, %d",
                            L.e_gate.code, L.e_up.code, L.e_down.code);
    }
    return AK_OK;
}

void launch_group(const Q4Engine& e, const Layer& L, const ExpertGroup& g, int pairs) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const uint64_t ou = align256(L.e_gate.slice), od = ou + align256(L.e_up.slice);
    g.gate_up.launch(b.pair_ptrs, 0, ou, kNUsed, b.cq, b.cd, b.eg, b.eu, kFf, kD, pairs, s);
    if (g.up.launch) g.up.launch(b.pair_ptrs, ou, 0, kNUsed, b.cq, b.cd, b.eu, nullptr, kFf, kD, pairs, s);
    k_swiglu_expert_group<<<dim3(kFf / 256, pairs), 256, 0, s>>>(b.pair_ptrs, b.eg, b.eu, b.esq, b.esd);
    g.down.launch(b.pair_ptrs, od, 0, 1, b.esq, b.esd, b.ybuf, nullptr, kD, kFf, pairs, s);
}

// Runs one group of a layer's experts on every column that chose them (T <= kMaxCols). weights[x] is expert x's place
// in VRAM, null if x is not in this group (its pairs are left to another one). group numbers the layer's groups from
// 0: each has a host table of its own, because its copy may still be queued when the next one is filled.
ak_status expert_group(const Q4Engine& e, const Layer& L, int T, int group,
                       const std::array<const uint8_t*, kNExp>& weights) {
    if (group >= kMaxGroups) {
        return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: more than %d groups of experts in a layer", kMaxGroups);
    }
    ExpertGroup g;
    TRY(expert_group_of(L, &g));
    const int pairs = T * kNUsed;
    const uint8_t** h = e.h_pair_ptrs + static_cast<size_t>(group) * kMaxPairs;
    for (int p = 0; p < pairs; ++p) h[p] = weights[e.h_ids[p]];
    TRY(ck(cudaMemcpyAsync(e.b.pair_ptrs, h, sizeof(const uint8_t*) * pairs, cudaMemcpyHostToDevice, e.stream)));
    launch_group(e, L, g, pairs);
    return AK_OK;
}

// Runs one expert on the n columns that chose it, b.idx[start ..], in a pass of many columns (n_sel uses in the
// layer). ptrs[at] is its place in VRAM.
ak_status run_expert(const Q4Engine& e, const Layer& L, const uint8_t* const* ptrs, int at, int start, int n,
                     int n_sel) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const uint64_t ou = align256(L.e_gate.slice), od = ou + align256(L.e_up.slice);
    k_gather_q8<<<n, 256, 0, s>>>(b.cq, b.cd, b.idx + start, b.xgq, b.xgd, kD);
    TRY(gemv_ind(e, L.e_gate.code, ptrs, at, 0, b.xgq, b.xgd, b.eg, kFf, kFf, kD, n));
    TRY(gemv_ind(e, L.e_up.code, ptrs, at, ou, b.xgq, b.xgd, b.eu, kFf, kFf, kD, n));
    k_swiglu_expert<<<dim3(kFf / 256, n), 256, 0, s>>>(b.eg, b.eu, b.esq, b.esd, kFf);
    TRY(gemv_ind(e, L.e_down.code, ptrs, at, od, b.esq, b.esd, b.edn, kD, kD, kFf, n));
    k_scatter<<<n, 256, 0, s>>>(b.edn, b.idx + n_sel + start, b.ybuf);
    return AK_OK;
}

ak_status launch_router(const Q4Engine& e, const Layer& L, int T) {
    TRY(fgemv(e, L.router, e.b.cur, e.b.rlog, kNExp, T));
    k_router<<<T, 32, 0, e.stream>>>(e.b.rlog, e.b.ids, e.b.wts);
    return AK_OK;
}

ak_status launch_shared_expert(const Q4Engine& e, const Layer& L, int T) {
    const Bufs& b = e.b;
    TRY(fgemv(e, L.sh_gate_inp, b.cur, b.sg, 1, T));
    TRY(gemv(e, L.sh_gate, b.cq, b.cd, b.gs, kFf, T));
    TRY(gemv(e, L.sh_up, b.cq, b.cd, b.us, kFf, T));
    k_swiglu<<<dim3(kFf / 256, T), 256, 0, e.stream>>>(b.gs, b.us, b.swq, b.swd, kFf);
    return gemv(e, L.sh_down, b.swq, b.swd, b.sh, kD, T);
}

ak_status check_expert_id(int x) {
    if (x >= 0 && x < kNExp) return AK_OK;
    return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: router chose expert %d", x);
}

void count_uses(Q4Engine& e, int layer, int tier, uint64_t n) {
    e.hits[tier] += n;
    e.layer_hits[static_cast<size_t>(layer) * 3 + tier] += n;
}

// MoE + shared expert (facts §3.9) with every expert on the GPU: VRAM slot cache (LFU with aging) + pinned RAM tier +
// file-tier reads, all H2D copies on copy_stream with event sync before the experts' GEMVs. A pass of up to kMaxCols
// columns runs them in groups (expert_group), a prompt chunk one expert at a time through the GPU indirection table.
ak_status moe_block(Q4Engine& e, const Layer& L, int layer, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    cudaStream_t cs = e.copy_stream;
    ExpertManager& ex = e.ex;
    TRY(launch_router(e, L, T));
    TRY(ck(cudaMemcpyAsync(e.h_ids, b.ids, sizeof(int) * T * kNUsed, cudaMemcpyDeviceToHost, s)));
    TRY(ck(cudaEventRecord(e.ev_ids, s)));
    // Shared expert runs on GPU while the CPU groups router ids and schedules H2D expert copies.
    TRY(launch_shared_expert(e, L, T));
    TRY(ck(cudaEventSynchronize(e.ev_ids)));
    // The compute stream has passed the previous layer's stall events (they precede ev_ids on it).
    TRY(flush_stall(e));

    // Columns per expert, experts in ascending id order.
    std::array<int, kNExp> count{};
    for (int i = 0; i < T * kNUsed; ++i) {
        const int ex_id = e.h_ids[i];
        TRY(check_expert_id(ex_id));
        ++count[ex_id];
    }
    std::array<int, kNExp + 1> start{};
    for (int x = 0; x < kNExp; ++x) start[x + 1] = start[x] + count[x];
    const int n_sel = T * kNUsed;
    const bool grouped = T <= kMaxCols;
    if (!grouped) {
        std::array<int, kNExp> fill = {};
        for (int i = 0; i < n_sel; ++i) {
            const int ex_id = e.h_ids[i];
            const int at = start[ex_id] + fill[ex_id]++;
            e.h_idx[at] = i / kNUsed;  // column
            e.h_idx[n_sel + at] = i;   // slot in ybuf: column * 8 + k
        }
        TRY(ck(cudaMemcpyAsync(b.idx, e.h_idx, sizeof(int) * 2 * n_sel, cudaMemcpyHostToDevice, s)));
    }
    std::vector<int> used;
    used.reserve(kNExp);
    for (int x = 0; x < kNExp; ++x) {
        if (count[x]) used.push_back(x);
    }
    const uint64_t eb = layer_expert_bytes(L);
    const uint8_t** h_ptrs = e.h_wave_ptrs + static_cast<size_t>(layer) * kNExp;
    const uint8_t** d_ptrs = b.wave_ptrs + static_cast<size_t>(layer) * kNExp;

    if (ex.full_preload) {
        std::array<const uint8_t*, kNExp> weights{};
        for (size_t j = 0; j < used.size(); ++j) {
            const int x = used[j];
            weights[x] = h_ptrs[j] = ex.preload_ptr[ExpertManager::key(layer, x)];
            count_uses(e, layer, TORSION_TIER_VRAM, static_cast<uint64_t>(count[x]));
        }
        if (grouped) {
            TRY(expert_group(e, L, T, 0, weights));
        } else {
            TRY(ck(cudaMemcpyAsync(d_ptrs, h_ptrs, sizeof(const uint8_t*) * used.size(), cudaMemcpyHostToDevice, s)));
            for (size_t j = 0; j < used.size(); ++j) {
                const int x = used[j];
                TRY(run_expert(e, L, d_ptrs, static_cast<int>(j), start[x], count[x], n_sel));
            }
        }
        k_moe_reduce<<<dim3(kD / 256, T), 256, 0, s>>>(b.ybuf, b.wts, b.sh, b.sg, b.blk);
        return AK_OK;
    }

    const size_t wave_cap = static_cast<size_t>(ex.n_slots);
    std::vector<int> wave_slot;
    std::vector<uint8_t> wave_copied;
    wave_slot.reserve(wave_cap);
    wave_copied.reserve(wave_cap);
    // A slot is named an expert's (owner, slot_of) only once that expert's copy is enqueued, so a failed read or
    // copy leaves the slot empty, never stale. On an early return (an error) the guard also empties the slots this
    // wave filled, whose copies the compute stream never waited for (a later hit would not wait either), and on
    // any return no slot stays pinned.
    struct WaveGuard {
        ExpertManager& ex;
        const std::vector<int>& slots;
        const std::vector<uint8_t>& copied;
        bool done = false;
        ~WaveGuard() {
            for (size_t k = 0; k < slots.size(); ++k) {
                const int sl = slots[k];
                if (sl < 0) continue;
                ex.slot_pinned[sl] = 0;
                if (!done && copied[k]) ex.empty_slot(sl);
            }
        }
    } guard{ex, wave_slot, wave_copied};

    // Records a timing event on the compute stream for the stall measurement; returns its pool index.
    auto stall_mark = [&](int* at) -> ak_status {
        if (ex.stall_next >= static_cast<int>(ex.ev_stall.size())) {
            return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: stall event pool exhausted");
        }
        *at = ex.stall_next++;
        return ck(cudaEventRecord(ex.ev_stall[*at], s));
    };

    // Runs the hits (copied false) or the misses (true) of the wave starting at used[w0] as one group, if there are
    // any. Their slots may be overwritten once it has finished.
    int n_groups = 0;
    auto run_group = [&](size_t w0, bool copied) -> ak_status {
        std::array<const uint8_t*, kNExp> weights{};
        std::vector<int> slots;
        for (size_t k = 0; k < wave_slot.size(); ++k) {
            if (wave_slot[k] < 0 || (wave_copied[k] != 0) != copied) continue;
            weights[used[w0 + k]] = ex.slot_ptr(wave_slot[k]);
            slots.push_back(wave_slot[k]);
        }
        if (slots.empty()) return AK_OK;
        TRY(expert_group(e, L, T, n_groups++, weights));
        for (int sl : slots) TRY(ck(cudaEventRecord(ex.ev_slot_used[sl], s)));
        return AK_OK;
    };

    for (size_t w0 = 0; w0 < used.size(); w0 += wave_cap) {
        const size_t w1 = std::min(used.size(), w0 + wave_cap);
        const size_t wn = w1 - w0;
        wave_slot.assign(wn, -1);
        wave_copied.assign(wn, 0);

        // Pin experts in this wave that are already in VRAM so no miss in this wave evicts them.
        for (size_t k = 0; k < wn; ++k) {
            const int x = used[w0 + k];
            const int sl = ex.slot_of[ExpertManager::key(layer, x)];
            if (sl >= 0) {
                ex.slot_pinned[sl] = 1;
                wave_slot[k] = sl;
            }
        }
        const bool misses = std::find(wave_slot.begin(), wave_slot.end(), -1) != wave_slot.end();
        // In a pass of few columns the hits run now, while the host schedules the misses.
        if (grouped) TRY(run_group(w0, false));
        // Stall, part 1: from here until the wave's work reaches the compute stream, the stream idles once it has
        // finished the shared expert and the hits launched above (the host is scheduling misses and reading files).
        int gap0 = -1;
        if (!grouped || misses) TRY(stall_mark(&gap0));

        // Resolve hits and schedule misses on copy_stream.
        for (size_t k = 0; k < wn; ++k) {
            const int x = used[w0 + k];
            const size_t key = ExpertManager::key(layer, x);
            ex.touch(key, e.lfu_age);

            int sl = wave_slot[k];
            if (sl >= 0) {
                ex.slot_last[sl] = ex.lfu_tick;
                count_uses(e, layer, TORSION_TIER_VRAM, static_cast<uint64_t>(count[x]));
                h_ptrs[w0 + k] = ex.slot_ptr(sl);
                continue;
            }

            sl = ex.coldest_slot(UINT64_MAX);
            if (sl < 0) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: no unpinned VRAM expert slot");
            // The victim's weights are about to be overwritten: it is nobody's slot until the copy is enqueued.
            ex.empty_slot(sl);
            ex.slot_pinned[sl] = 1;
            wave_slot[k] = sl;

            uint8_t* dst = ex.vram_blob + static_cast<uint64_t>(sl) * ex.slot_stride;
            h_ptrs[w0 + k] = dst;
            // Do not overwrite this VRAM slot until the compute stream finishes any earlier read from it.
            TRY(ck(cudaStreamWaitEvent(cs, ex.ev_slot_used[sl], 0)));
            int tier = TORSION_TIER_RAM;
            if (ex.ram_ptr[key]) {
                TRY(ck(cudaMemcpyAsync(dst, ex.ram_ptr[key], eb, cudaMemcpyHostToDevice, cs)));
            } else {
                tier = TORSION_TIER_FILE;
                const int fi = ex.fstage_next;
                ex.fstage_next = (ex.fstage_next + 1) % kFileStage;
                TRY(ck(cudaEventSynchronize(ex.ev_fstage_done[fi])));
                TRY(read_expert(e, L, x, ex.h_fstage[fi]));
                TRY(ck(cudaMemcpyAsync(dst, ex.h_fstage[fi], eb, cudaMemcpyHostToDevice, cs)));
                TRY(ck(cudaEventRecord(ex.ev_fstage_done[fi], cs)));
            }
            TRY(ck(cudaEventRecord(ex.ev_slot_ready[sl], cs)));
            // The copy is enqueued: the slot now holds expert x.
            ex.fill_slot(sl, layer, x);
            wave_copied[k] = 1;
            count_uses(e, layer, tier, static_cast<uint64_t>(count[x]));
            e.bytes_in[tier] += eb;
        }

        if (grouped) {
            if (misses) {  // stall, part 2 follows part 1 directly: the compute stream waits for every miss's copy
                for (size_t k = 0; k < wn; ++k) {
                    if (wave_copied[k]) TRY(ck(cudaStreamWaitEvent(s, ex.ev_slot_ready[wave_slot[k]], 0)));
                }
                int ready = -1;
                TRY(stall_mark(&ready));
                ex.stall_pairs.emplace_back(gap0, ready);
                TRY(run_group(w0, true));
            }
            for (int sl : wave_slot) ex.slot_pinned[sl] = 0;
            continue;
        }

        // Publish this wave's GPU indirection entries and execute expert GEMVs on compute stream.
        TRY(ck(cudaMemcpyAsync(d_ptrs + w0, h_ptrs + w0, sizeof(const uint8_t*) * wn, cudaMemcpyHostToDevice, s)));
        int gap1 = -1;
        TRY(stall_mark(&gap1));
        ex.stall_pairs.emplace_back(gap0, gap1);
        for (size_t k = 0; k < wn; ++k) {
            const int x = used[w0 + k];
            const int sl = wave_slot[k];
            if (wave_copied[k]) {  // stall, part 2: the compute stream waits for this expert's copy
                int w_a = -1, w_z = -1;
                TRY(stall_mark(&w_a));
                TRY(ck(cudaStreamWaitEvent(s, ex.ev_slot_ready[sl], 0)));
                TRY(stall_mark(&w_z));
                ex.stall_pairs.emplace_back(w_a, w_z);
            }
            TRY(run_expert(e, L, d_ptrs, static_cast<int>(w0 + k), start[x], count[x], n_sel));
            TRY(ck(cudaEventRecord(ex.ev_slot_used[sl], s)));
        }
        for (int sl : wave_slot) ex.slot_pinned[sl] = 0;
    }
    guard.done = true;
    k_moe_reduce<<<dim3(kD / 256, T), 256, 0, s>>>(b.ybuf, b.wts, b.sh, b.sg, b.blk);
    return AK_OK;
}

// ---- The hybrid pass (qwen4exp_hybrid.cuh): up to kMaxCols columns, experts missing in VRAM computed on the CPU

// One hybrid pass. Layers are launched first and served by the host in the same order, up to kMaxLead behind.
struct HybridPass {
    int T = 0;
    uint64_t first = 0;  // layer l has the number first + l, the pass the number first
    int launched = 0, served = 0;
    int flushed = 0;     // layers launched at the last flush
    int promoted = 0;    // background copies started by this pass
};

HybridPass begin_hybrid(Q4Engine& e, int T) {
    Hybrid& hy = e.hy;
    HybridPass hp;
    hp.T = T;
    hp.first = hy.last_layer + 1;
    hy.last_layer += static_cast<uint64_t>(e.m.cfg.n_layers);
    hy.pass = hp.first;
    return hp;
}

// True if a wait of the running call was given up. Its later results are useless.
bool gave_up(const Q4Engine& e) { return e.hy.h && hand_load(e.hy.h->aborted) >= e.hy.call; }

ak_status fail_gave_up() {
    return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the GPU gave up waiting for experts after %.1f s",
                        static_cast<double>(kHandWaitNs) * 1e-9);
}

// Makes the driver start what is queued on a stream.
ak_status flush(cudaStream_t s) {
    const cudaError_t q = cudaStreamQuery(s);
    return q == cudaErrorNotReady ? AK_OK : ck(q);
}

// Waits until the GPU has posted the layer `number`, which must be launched and flushed.
ak_status await_post(const Q4Engine& e, uint64_t number) {
    const auto t0 = std::chrono::steady_clock::now();
    auto check = t0 + kHostCheck;
    for (unsigned round = 1; hand_load(e.hy.h->posted) != number; ++round) {
        torsion::cpu::cpu_pause();
        if (round % 256 != 0) continue;
        if (gave_up(e)) return fail_gave_up();
        const auto now = std::chrono::steady_clock::now();
        if (now < check) continue;
        TRY(flush(e.stream));  // also reports a failed kernel
        if (now - t0 > kHostWait) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the GPU does not respond");
        check = now + kHostCheck;
    }
    return AK_OK;
}

// The launches of a hybrid MoE layer. Its kernels, like all others of a hybrid pass, are loaded by load_kernels.
ak_status launch_moe_hybrid(const Q4Engine& e, const Layer& L, const HybridPass& hp, int layer) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    Handoff* h = e.hy.h;
    const int pairs = hp.T * kNUsed;
    const uint64_t number = hp.first + static_cast<uint64_t>(layer);
    ExpertGroup g;
    TRY(expert_group_of(L, &g));
    TRY(launch_router(e, L, hp.T));
    k_hand_post<<<1, 256, 0, s>>>(b.ids, b.cq, b.cd, h, hp.T, number);
    TRY(launch_shared_expert(e, L, hp.T));
    k_hand_table<<<1, kMaxPairs, 0, s>>>(h, b.pair_ptrs, pairs, number, hp.first, b.hand_idle);
    launch_group(e, L, g, pairs);
    k_hand_wait<<<1, 1, 0, s>>>(h, number, hp.first, b.hand_idle);
    k_hand_fetch<<<dim3(kD / 256, pairs), 256, 0, s>>>(h, b.pair_ptrs, b.ybuf);
    k_moe_reduce<<<dim3(kD / 256, hp.T), 256, 0, s>>>(b.ybuf, b.wts, b.sh, b.sg, b.blk);
    return AK_OK;
}

// Turns the background copies that are done into hits. wait: all of them, waiting for the rest.
ak_status finish_promotions(ExpertManager& ex, bool wait) {
    while (!ex.promotions.empty()) {
        const ExpertManager::Promotion c = ex.promotions.front();
        const cudaEvent_t done = ex.ev_slot_ready[c.slot];
        const cudaError_t q = wait ? cudaEventSynchronize(done) : cudaEventQuery(done);
        if (q == cudaErrorNotReady) return AK_OK;
        TRY(ck(q));
        ex.slot_copying[c.slot] = 0;
        if (c.stage >= 0) ex.stage_busy[c.stage] = false;
        ex.promotions.pop_front();
    }
    return AK_OK;
}

// An expert of the layer being served that is not in VRAM, and the staging slot holding its weights (-1: none).
struct Missed {
    int x;
    int stage;
};

// Starts background copies of a layer's missed experts to slots of experts used less: those of the file tier first,
// then the most used. Nothing on the GPU reads such a slot: the kernels of earlier layers are done, this layer does not
// use it (it was not used since tick `layer_tick`), and later layers get their pointers from the cache as it is when
// they are served.
ak_status promote(Q4Engine& e, HybridPass& hp, int layer, uint64_t layer_tick, std::vector<Missed>& missed) {
    ExpertManager& ex = e.ex;
    TRY(finish_promotions(ex, false));
    // The budget is spread over the layers, or the first ones would use it up.
    const int NL = e.m.cfg.n_layers;
    const int budget = (e.hy.promote_max * (layer + 1) + NL - 1) / NL;
    if (hp.promoted >= budget || missed.empty()) return AK_OK;
    auto uses = [&](const Missed& m) { return ex.freq[ExpertManager::key(layer, m.x)]; };
    auto in_ram = [&](const Missed& m) { return ex.ram_ptr[ExpertManager::key(layer, m.x)] != nullptr; };
    std::stable_sort(missed.begin(), missed.end(), [&](const Missed& a, const Missed& b) {
        return in_ram(a) != in_ram(b) ? in_ram(b) : uses(a) > uses(b);
    });
    // A copy holds on to its staging slot. Leave enough of them for the next reads, which may not wait for a copy.
    int stages = kFileStage - kNUsed;
    for (const bool busy : ex.stage_busy) stages -= busy ? 1 : 0;
    const uint64_t eb = layer_expert_bytes(e.m.layers[layer]);
    const int before = hp.promoted;
    int victim = ex.coldest_slot(layer_tick);
    for (const Missed& m : missed) {
        if (victim < 0 || hp.promoted >= budget) break;
        if (ex.promotions.size() >= static_cast<size_t>(e.hy.promote_max)) break;
        const size_t key = ExpertManager::key(layer, m.x);
        if (ex.slot_of[key] >= 0) continue;  // its copy is still under way
        const uint8_t* src = ex.ram_ptr[key];
        if (!src && (m.stage < 0 || stages <= 0)) continue;
        if (ex.owner_layer[victim] >= 0) {
            const uint32_t owner = ex.freq[ExpertManager::key(ex.owner_layer[victim], ex.owner_exp[victim])];
            if (ex.freq[key] <= owner + (src ? kRamPromoteMargin : 0)) continue;
        }
        ex.empty_slot(victim);
        uint8_t* dst = ex.vram_blob + static_cast<uint64_t>(victim) * ex.slot_stride;
        TRY(ck(cudaMemcpyAsync(dst, src ? src : ex.h_fstage[m.stage], eb, cudaMemcpyHostToDevice, e.copy_stream)));
        TRY(ck(cudaEventRecord(ex.ev_slot_ready[victim], e.copy_stream)));
        ex.fill_slot(victim, layer, m.x);
        ex.slot_copying[victim] = 1;
        ex.promotions.push_back({victim, src ? -1 : m.stage});
        if (src) {
            e.bytes_in[TORSION_TIER_RAM] += eb;
        } else {
            ex.stage_busy[m.stage] = true;
            --stages;
        }
        ++hp.promoted;
        ++e.hy.promoted;
        victim = ex.coldest_slot(layer_tick);
    }
    return hp.promoted > before ? flush(e.copy_stream) : AK_OK;
}

// A pseudo-random bit: splitmix64 of n.
bool coin(uint64_t n) {
    uint64_t z = (n + 1) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return ((z ^ (z >> 31)) & 1) != 0;
}

void run_jobs(Hybrid& hy) {
    if (hy.jobs.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    hy.pool->run(hy.jobs.data(), static_cast<int>(hy.jobs.size()));
    hy.cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    hy.jobs.clear();
}

// The host's part of the next layer, which the GPU has posted: tells the GPU which experts it has in VRAM, computes
// the others meanwhile, and then starts background copies.
ak_status serve_layer(Q4Engine& e, HybridPass& hp) {
    Hybrid& hy = e.hy;
    ExpertManager& ex = e.ex;
    Handoff& h = *hy.h;
    const int layer = hp.served;
    const Layer& L = e.m.layers[layer];
    const uint64_t number = hp.first + static_cast<uint64_t>(layer);
    const int pairs = hp.T * kNUsed;
    const uint64_t layer_tick = ex.lfu_tick + 1;

    constexpr int kUnseen = -2;
    std::array<int, kNExp> slot;      // of each expert used here, -1 = not in VRAM
    slot.fill(kUnseen);
    std::array<int, kNExp> stage;     // its staging slot, -1 = none
    stage.fill(-1);
    std::array<int, kMaxPairs> ids;
    std::array<int, kMaxPairs> reads;  // experts to read from the files
    int n_reads = 0;
    std::array<int, kMaxPairs> waiting;  // the pairs that need them
    int n_waiting = 0;
    std::vector<Missed> missed;

    const uint64_t ou = align256(L.e_gate.slice), od = ou + align256(L.e_up.slice);
    auto add_job = [&](int p, const uint8_t* w) {
        const int c = p / kNUsed;
        hy.jobs.push_back({{w, w + ou, w + od},
                           {L.e_gate.code, L.e_up.code, L.e_down.code},
                           h.xq + static_cast<size_t>(c) * kD,
                           h.xd + static_cast<size_t>(c) * (kD / 32),
                           h.out + static_cast<size_t>(p) * kD});
    };

    hy.jobs.clear();
    for (int p = 0; p < pairs; ++p) {
        const int x = static_cast<const volatile int*>(h.ids)[p];
        ids[p] = x;
        TRY(check_expert_id(x));
        const size_t key = ExpertManager::key(layer, x);
        if (slot[x] == kUnseen) {
            ex.touch(key, e.lfu_age);
            slot[x] = ex.slot_of[key];
            if (slot[x] >= 0 && ex.slot_copying[slot[x]]) slot[x] = -1;
            if (slot[x] >= 0) {
                ex.slot_last[slot[x]] = ex.lfu_tick;
            } else {
                missed.push_back({x, -1});
            }
        }
        const uint8_t* ram = ex.ram_ptr[key];
        count_uses(e, layer, slot[x] >= 0 ? TORSION_TIER_VRAM : ram ? TORSION_TIER_RAM : TORSION_TIER_FILE, 1);
        const bool scattered = hy.scatter && coin(hy.draws++);
        if (slot[x] >= 0 && !scattered) {
            h.ptrs[p] = ex.slot_ptr(slot[x]);
            continue;
        }
        h.ptrs[p] = nullptr;
        ++hy.cpu_uses;
        if (ram) {
            add_job(p, ram);
            continue;
        }
        if (std::find(reads.begin(), reads.begin() + n_reads, x) == reads.begin() + n_reads) reads[n_reads++] = x;
        waiting[n_waiting++] = p;
    }
    hand_store(h.table, number);

    run_jobs(hy);
    // Experts from the files, as many at a time as there is staging: at least kNUsed (promote leaves them).
    for (int done = 0; done < n_reads;) {
        stage.fill(-1);
        const int first = done;
        for (int fi = 0; fi < kFileStage && done < n_reads; ++fi) {
            if (ex.stage_busy[fi]) continue;
            const int x = reads[done++];
            TRY(read_expert(e, L, x, ex.h_fstage[fi]));
            e.bytes_in[TORSION_TIER_FILE] += layer_expert_bytes(L);
            stage[x] = fi;
        }
        if (done == first) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: no free staging for file-tier experts");
        for (int i = 0; i < n_waiting; ++i) {
            const int fi = stage[ids[waiting[i]]];
            if (fi >= 0) add_job(waiting[i], ex.h_fstage[fi]);
        }
        run_jobs(hy);
    }
    hand_store(h.outputs, number);

    for (Missed& m : missed) m.stage = stage[m.x];
    return promote(e, hp, layer, layer_tick, missed);
}

// Serves the launched layers in order: those already posted, and the next ones too until at most `lead` are left.
ak_status serve(Q4Engine& e, HybridPass& hp, int lead) {
    for (; hp.served < hp.launched; ++hp.served) {
        const uint64_t number = hp.first + static_cast<uint64_t>(hp.served);
        if (hand_load(e.hy.h->posted) != number) {
            if (hp.launched - hp.served <= lead) break;
            TRY(ck(cudaGetLastError()));  // a launch that failed: its layer may never be posted
            if (hp.flushed < hp.launched) {
                TRY(flush(e.stream));
                hp.flushed = hp.launched;
            }
            TRY(await_post(e, number));
        }
        if (gave_up(e)) return fail_gave_up();
        TRY(serve_layer(e, hp));
    }
    return AK_OK;
}

// One prefill or forward call. However it ends, the pool's workers go to sleep. If it fails, every queued wait is
// released and both streams run empty first, so that the next call finds the buffers unused.
class Call {
public:
    explicit Call(Q4Engine& engine) : e(engine) { e.hy.call = e.hy.last_layer + 1; }
    ~Call() {
        if (!ok) {
            abandon();
            cudaGetLastError();  // a failed launch would fail the next call as well
        }
        if (e.hy.pool) e.hy.pool->end();
    }
    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;
    bool ok = false;

private:
    // Sets no error message: the caller has the one that matters.
    void abandon() {
        if (e.hy.h) hand_store(e.hy.h->aborted, e.hy.pass);
        if (!wait_idle(e.stream) || !wait_idle(e.copy_stream)) {
            e.stuck = true;
            return;
        }
        ExpertManager& ex = e.ex;
        for (const ExpertManager::Promotion& c : ex.promotions) {
            if (cudaEventQuery(ex.ev_slot_ready[c.slot]) != cudaSuccess) ex.empty_slot(c.slot);
            ex.slot_copying[c.slot] = 0;
            if (c.stage >= 0) ex.stage_busy[c.stage] = false;
        }
        ex.promotions.clear();
    }

    Q4Engine& e;
};

// §3.6: Per-layer n-gram embedding injection before layer 1's hc_attn mix.
ak_status ple_block(const Q4Engine& e, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    if (e.m.ple_code == akd::kQtIQ4_NL) {
        k_ple_dequant<akd::kQtIQ4_NL><<<dim3(kPleHeads, T), kPleHeadDim, 0, s>>>(b.ple_raw, e.m.ple_row_bytes, b.ple_e);
    } else {
        k_ple_dequant<akd::kQtQ8_0><<<dim3(kPleHeads, T), kPleHeadDim, 0, s>>>(b.ple_raw, e.m.ple_row_bytes, b.ple_e);
    }
    TRY(fgemv(e, e.m.ple_key, b.ple_e, b.g, kDH, T));
    TRY(fgemv(e, e.m.ple_value, b.ple_e, b.ple_val, kD, T));
    k_ple_gate_norm<<<dim3(kHc, T), 256, 0, s>>>(b.g, b.ple_val, b.R, fp(e.m.ple_norm_key), fp(e.m.ple_norm_query),
                                                 fp(e.m.ple_norm_conv), b.ple_gv, b.ple_nv, e.m.cfg.eps,
                                                 1.0f / std::sqrt(static_cast<float>(kD)));
    k_ple_conv_add<<<kDH / 128, 128, 0, s>>>(b.ple_nv, b.ple_gv, b.ple_conv_state,
                                             reinterpret_cast<const __half*>(e.m.ple_conv1d.w), b.R, T);
    return AK_OK;
}

// TODO(M6): commit/rollback hooks for the PLE state, unused and untested while the engine is greedy-only (ruling
// M3-R4). Not a working rollback yet.
[[maybe_unused]] ak_status ple_snapshot_state(const Q4Engine& e, float* dst_conv) {
    return ck(cudaMemcpyAsync(dst_conv, e.b.ple_conv_state, sizeof(float) * kPleHist * kDH, cudaMemcpyDeviceToDevice,
                              e.stream));
}

[[maybe_unused]] ak_status ple_restore_state(Q4Engine& e, const float* src_conv, int new_p) {
    if (new_p >= 0 && static_cast<size_t>(new_p) <= e.seq_tokens.size()) e.seq_tokens.resize(static_cast<size_t>(new_p));
    return ck(cudaMemcpyAsync(e.b.ple_conv_state, src_conv, sizeof(float) * kPleHist * kDH, cudaMemcpyDeviceToDevice,
                              e.stream));
}

// TODO(M6): rollback/truncate hook for the QSA indexer caches (ruling M3-R4), unused and untested. Raw and pooled
// keys are indexed by position / block id, so truncating to new_p is meant to discard positions >= new_p; for now it
// only moves e.p (a pooled block that new_p splits is not rebuilt). Not a working rollback yet.
[[maybe_unused]] void qsa_truncate_state(Q4Engine& e, int new_p) {
    if (new_p >= 0 && new_p <= e.p) e.p = new_p;
}

// T columns at positions pos0.. through the trunk; the output head on the last `n_out` columns (logits[0..n_out)).
ak_status pass(Q4Engine& e, const int32_t* tokens, int T, int pos0, int n_out) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const bool hybrid = e.hy.pool && T <= kMaxCols;
    if (hybrid) {
        e.hy.pool->begin();
    } else {
        // moe_block orders its copies after earlier reads of a slot by ev_slot_used, which hybrid passes do not record.
        // It need not know of theirs: within a call only the last pass can be narrow (or all are), and a call ends
        // with the compute stream empty.
        TRY(finish_promotions(e.ex, true));
    }
    // §3.1: token_embd rows (pinned host) -> four streams.
    const uint64_t erb = e.m.embd_row_bytes;
    for (int c = 0; c < T; ++c) std::memcpy(e.h_rows + static_cast<size_t>(c) * erb, e.embd.row(tokens[c]), erb);
    TRY(ck(cudaMemcpyAsync(b.rows, e.h_rows, static_cast<size_t>(T) * erb, cudaMemcpyHostToDevice, s)));
    // §3.6: gather 16 PLE n-gram rows per token from shard 2 through host I/O (deduped within this chunk). Before the
    // launches, so that no kernel waits for them.
    {
        auto tok_at = [&](int rank) -> int32_t {
            if (rank < 0) return -1;
            if (rank < pos0) return e.seq_tokens[static_cast<size_t>(rank)];
            return tokens[rank - pos0];
        };
        std::unordered_map<int32_t, const uint8_t*> seen;
        seen.reserve(static_cast<size_t>(T) * kPleHeads);
        const uint64_t rb = e.m.ple_row_bytes;
        for (int c = 0; c < T; ++c) {
            const int rank = pos0 + c;
            int32_t rows[kPleHeads];
            torsion::ple_rows_for(e.m.cfg.ple, tok_at(rank), tok_at(rank - 1), tok_at(rank - 2), rows);
            for (int h = 0; h < kPleHeads; ++h) {
                uint8_t* dst = e.h_ple_raw + (static_cast<size_t>(c) * kPleHeads + h) * rb;
                auto it = seen.find(rows[h]);
                if (it != seen.end()) {
                    std::memcpy(dst, it->second, rb);
                } else {
                    TRY(read_at(e, e.m.ple_file, e.m.ple_offset + static_cast<uint64_t>(rows[h]) * rb, rb, dst));
                    seen.emplace(rows[h], dst);
                }
            }
        }
        TRY(ck(cudaMemcpyAsync(b.ple_raw, e.h_ple_raw, static_cast<size_t>(T) * kPleHeads * rb, cudaMemcpyHostToDevice,
                               s)));
    }
    if (e.m.embd_code == akd::kQtQ5_K) {
        k_embed<akd::kQtQ5_K><<<T, 256, 0, s>>>(b.rows, erb, b.R);
    } else {
        k_embed<akd::kQtQ6_K><<<T, 256, 0, s>>>(b.rows, erb, b.R);
    }
    HybridPass hp;
    if (hybrid) hp = begin_hybrid(e, T);
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (l == e.m.cfg.ple_layer) {
            TRY(ple_block(e, T));
        }
        const Layer& L = e.m.layers[l];
        TRY(hc_mix(e, b.R, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up, false, T));
        if (L.linear) {
            TRY(gdn_block(e, L, T));
        } else {
            TRY(attn_block(e, L, T, pos0));
        }
        k_hc_post<<<dim3(kDH / 256, T), 256, 0, s>>>(b.R, b.blk, b.inj);
        TRY(hc_mix(e, b.R, L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up, false, T));
        if (hybrid) {
            TRY(serve(e, hp, kMaxLead));  // here too, so that a posted layer does not wait for a whole one's launches
            TRY(launch_moe_hybrid(e, L, hp, l));
        } else {
            TRY(moe_block(e, L, l, T));
        }
        k_hc_post<<<dim3(kDH / 256, T), 256, 0, s>>>(b.R, b.blk, b.inj);
        if (hybrid) {
            hp.launched = l + 1;
            if (l % kFlushLayers == 0) {
                TRY(flush(s));
                hp.flushed = hp.launched;
            }
            TRY(serve(e, hp, kMaxLead));
        }
    }
    TRY(ck(cudaGetLastError()));
    if (n_out > 0) {  // §3.5: output head mixer, LM head, argmax
        const float* Rl = b.R + static_cast<size_t>(T - n_out) * kDH;
        TRY(hc_mix(e, Rl, e.m.out_hc_norm, e.m.out_hc_down, e.m.out_hc_up, true, n_out));
        TRY(gemv(e, e.m.output, b.cq, b.cd, b.logits, e.m.cfg.vocab, n_out));
        k_argmax<<<dim3((e.m.cfg.vocab + 4095) / 4096, n_out), 256, 0, s>>>(b.logits, e.m.cfg.vocab, b.best);
        k_argmax_final<<<1, 32, 0, s>>>(b.best, b.arg, n_out);
    }
    TRY(ck(cudaGetLastError()));
    return hybrid ? serve(e, hp, 0) : AK_OK;
}

// Loads the kernels a hybrid pass can launch; codes: the formats of the dense matrices. CUDA loads a kernel when it is
// first used, and that may wait for the GPU to be idle (NVIDIA's "Lazy Loading" guide). While a kernel waits for the
// host, the GPU never is: the host would sit in the launch until the wait is given up.
ak_status load_kernels(const Q4Engine& e, const std::set<int>& codes) {
    std::vector<const void*> kernels = {
        e.m.embd_code == akd::kQtQ5_K ? kernel_of(k_embed<akd::kQtQ5_K>) : kernel_of(k_embed<akd::kQtQ6_K>),
        // PLE
        e.m.ple_code == akd::kQtIQ4_NL ? kernel_of(k_ple_dequant<akd::kQtIQ4_NL>)
                                       : kernel_of(k_ple_dequant<akd::kQtQ8_0>),
        kernel_of(k_ple_gate_norm), kernel_of(k_ple_conv_add),
        // Hyper-connections
        kernel_of(k_hc_norm), kernel_of(k_hc_lo), kernel_of(k_hc_pre<false>), kernel_of(k_hc_pre<true>),
        kernel_of(k_hc_post),
        // GDN
        kernel_of(k_gdn_conv), kernel_of(k_gdn), kernel_of(k_gdn_gated_norm),
        // Attention, dense and sparse
        kernel_of(k_idx_store_raw), kernel_of(k_idx_pool), kernel_of(k_attn_prep), kernel_of(k_attn),
        kernel_of(k_idx_q_prep), kernel_of(k_idx_score), kernel_of(k_idx_topk), kernel_of(k_attn_sparse),
        kernel_of(k_quant),
        // MoE and handoff
        kernel_of(k_router), kernel_of(k_swiglu), kernel_of(k_swiglu_expert_group), kernel_of(k_moe_reduce),
        kernel_of(k_hand_post), kernel_of(k_hand_table), kernel_of(k_hand_wait), kernel_of(k_hand_fetch),
        // Output
        kernel_of(k_argmax), kernel_of(k_argmax_final),
    };
    for (const int code : codes) {
        if (const auto* t = ll_fns(code)) kernels.push_back((*t)[e.gemv_nc - 1].kernel);
        if (const auto* t = f_fns(code)) kernels.push_back((*t)[e.gemv_nc - 1].kernel);
    }
    for (const Layer& L : e.m.layers) {
        ExpertGroup g;
        TRY(expert_group_of(L, &g));
        for (const Launcher<GroupFn>& f : {g.gate_up, g.up, g.down}) {
            if (f.kernel) kernels.push_back(f.kernel);
        }
    }
    for (const void* k : kernels) {
        cudaFuncAttributes unused;  // asking for them loads the kernel
        TRY(ck(cudaFuncGetAttributes(&unused, k)));
    }
    return AK_OK;
}

// After the last pass of a call: waits for the GPU and checks that it waited for nothing in vain. Background copies may
// go on.
ak_status finish_passes(Q4Engine& e) {
    TRY(ck(cudaStreamSynchronize(e.stream)));
    if (gave_up(e)) return fail_gave_up();
    return flush_stall(e);
}

ak_status reset_state(Q4Engine& e) {
    for (const Layer& L : e.m.layers) {
        if (!L.linear) continue;
        TRY(ck(cudaMemsetAsync(L.conv_state, 0, sizeof(float) * 3 * kConvC, e.stream)));
        TRY(ck(cudaMemsetAsync(L.gdn_state, 0, sizeof(float) * kHv * kDk * kDk, e.stream)));
    }
    TRY(ck(cudaMemsetAsync(e.b.ple_conv_state, 0, sizeof(float) * kPleHist * kDH, e.stream)));
    e.seq_tokens.clear();
    return AK_OK;
}

// ------------------------------------------------------------------------------------------------
// Engine ABI
// ------------------------------------------------------------------------------------------------

struct Plan {
    Header h;
    Model m;
    WeightPlan wp;
    uint64_t buffers = 0;
    uint64_t total = 0;
};

torsion_status plan(const char* gguf, int32_t max_seq, const std::array<int32_t, kTCount>& t,
                    const torsion_placement* placement, Plan* pl) {
    if (max_seq < kMaxCols) return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: max_seq %d is below %d", max_seq, kMaxCols);
    TRY(parse_all(gguf, placement, &pl->h));
    TRY(describe(pl->h, &pl->m, &pl->wp));
    pl->buffers = buffer_bytes(pl->m, std::max<int>(t[kTPfCols], kMaxCols), max_seq);
    pl->total = pl->wp.bytes + pl->buffers + kReserve;
    return TORSION_OK;
}

torsion_status q_vram_bytes(const char* gguf, int32_t max_seq, const int32_t* tunables,
                            const torsion_placement* placement, uint64_t* out) {
    return torsion_guard([&]() -> torsion_status {
        if (!gguf || !out) return torsion_fail(TORSION_ERR_INVALID, "vram_bytes: NULL argument");
        *out = 0;
        std::array<int32_t, kTCount> t{};
        TRY(read_tunables(tunables, &t));
        Plan pl;
        TRY(plan(gguf, max_seq, t, placement, &pl));
        *out = pl.total;
        return TORSION_OK;
    });
}

torsion_status init_device(int* dev, size_t* free_b, size_t* total_b) {
    int n = 0;
    const cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess || n < 1) {
        cudaGetLastError();
        return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: no CUDA device (%s)",
                            err != cudaSuccess ? cudaGetErrorString(err) : "none found");
    }
    *dev = 0;
    if (ck(cudaSetDevice(*dev)) != AK_OK || ck(cudaFree(nullptr)) != AK_OK) return TORSION_ERR_DEVICE;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, *dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, *dev);
    if (major * 10 + minor < 80) {
        return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: needs compute capability 8.0 or newer; device %d is %d.%d",
                            *dev, major, minor);
    }
    return ck(cudaMemGetInfo(free_b, total_b)) == AK_OK ? TORSION_OK : TORSION_ERR_DEVICE;
}

// Checks that the device code was built with --use_fast_math (CMake's per-source flag); without it the arithmetic is
// not llama.cpp's.
torsion_status check_fast_math(cudaStream_t s) {
    int* d = nullptr;
    int ok = 0;
    if (ck(cudaMalloc(&d, sizeof(int))) != AK_OK) return TORSION_ERR_DEVICE;
    k_fast_math_probe<<<1, 1, 0, s>>>(d);
    ak_status st = ck(cudaGetLastError());
    if (st == AK_OK) st = ck(cudaMemcpyAsync(&ok, d, sizeof(int), cudaMemcpyDeviceToHost, s));
    if (st == AK_OK) st = ck(cudaStreamSynchronize(s));
    cudaFree(d);
    if (st != AK_OK) return st;
    if (!ok) return torsion_fail(TORSION_ERR_UNSUPPORTED, "qwen4exp: the plugin was built without --use_fast_math");
    return TORSION_OK;
}

torsion_status create_impl(const char* gguf, int32_t max_seq, const int32_t* tunables,
                           const torsion_placement* placement, const torsion_host_io* io, torsion_engine** out,
                           torsion_model_info* info) {
    std::array<int32_t, kTCount> t{};
    TRY(read_tunables(tunables, &t));
    if (!io || !io->read_at) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: create needs the host I/O (it reads the model through it)");
    }
    if (!placement || placement->n_files < 1) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: create needs a placement naming every shard");
    }
    std::unique_ptr<Plan> pl(new Plan());
    TRY(plan(gguf, max_seq, t, placement, pl.get()));
    if (pl->m.ple_file < 0) {
        return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: per_layer_token_embd.weight is missing (shard 2 required)");
    }
    TRY(check_inside(pl->h));
    int dev = 0;
    size_t free_b = 0, total_b = 0;
    TRY(init_device(&dev, &free_b, &total_b));
    if (pl->total > free_b) {
        return torsion_fail(TORSION_ERR_OOM,
                            "qwen4exp: needs %.0f MiB of VRAM (dense weights %.0f MiB, buffers and caches %.0f MiB for "
                            "max_seq %d and pf_cols %d), but only %.0f MiB of %.0f MiB are free",
                            pl->total / kMiB, pl->wp.bytes / kMiB, pl->buffers / kMiB, max_seq, t[kTPfCols],
                            free_b / kMiB, total_b / kMiB);
    }
    std::unique_ptr<Q4Engine, void (*)(Q4Engine*)> e(new Q4Engine(), destroy_engine);
    e->m = pl->m;
    e->io = *io;
    e->dev = dev;
    e->max_seq = max_seq;
    e->pf_cols = t[kTPfCols];
    e->gemv_nc = t[kTGemvCols];
    e->lfu_age = t[kTLfuAge];
    e->pin_limit = static_cast<uint64_t>(t[kTPinLimit]) << 20;
    e->tc = std::max(e->pf_cols, kMaxCols);
    e->vram = pl->total;
    e->layer_hits.assign(static_cast<size_t>(e->m.cfg.n_layers) * 3, 0);
    TRY(ck(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking)));
    TRY(ck(cudaStreamCreateWithFlags(&e->copy_stream, cudaStreamNonBlocking)));
    TRY(ck(cudaEventCreateWithFlags(&e->ev_ids, cudaEventDisableTiming)));
    TRY(check_fast_math(e->stream));
    // Weights: Mats point into the blob (describe fills their offsets directly into e->m).
    TRY(ck(cudaMalloc(&e->wblob, pl->wp.bytes)));
    WeightPlan wp;
    TRY(describe(pl->h, &e->m, &wp));
    TRY(load_weights(e.get(), wp));
    std::set<int> codes;
    auto bind = [&](Mat& mm) {
        mm.w = e->wblob + mm.off;
        codes.insert(mm.code);
    };
    for (Layer& L : e->m.layers) {
        for (Mat* mm : {&L.hc_attn_norm, &L.hc_attn_di, &L.hc_attn_up, &L.hc_ffn_norm, &L.hc_ffn_di, &L.hc_ffn_up,
                        &L.qkvz, &L.ba, &L.conv_w, &L.dt_bias, &L.ssm_a, &L.ssm_norm, &L.ssm_out, &L.q, &L.k, &L.v,
                        &L.o, &L.q_norm, &L.k_norm, &L.idx_q_proj, &L.idx_k_proj, &L.idx_q_norm, &L.idx_k_norm,
                        &L.router, &L.sh_gate_inp, &L.sh_gate, &L.sh_up, &L.sh_down}) {
            if (mm->code >= 0) bind(*mm);
        }
    }
    for (Mat* mm : {&e->m.ple_key, &e->m.ple_value, &e->m.ple_norm_key, &e->m.ple_norm_query, &e->m.ple_norm_conv,
                    &e->m.ple_conv1d, &e->m.out_hc_norm, &e->m.out_hc_down, &e->m.out_hc_up, &e->m.output}) {
        bind(*mm);
    }
    // Buffers, caches, states.
    const uint64_t bb = buffer_bytes(e->m, e->tc, max_seq);
    TRY(ck(cudaMalloc(&e->arena, bb)));
    Arena a{e->arena, 0};
    carve(a, e->m, e->tc, max_seq, &e->b, &e->m.layers);
    TRY(ck(cudaMemsetAsync(e->b.best, 0, sizeof(unsigned long long) * kMaxCols, e->stream)));
    // Pinned host memory + expert tiers.
    TRY(load_embd(e.get()));
    e->eset = expert_set_bytes(e->m);
    void* q = nullptr;
    TRY(pin(static_cast<uint64_t>(e->tc) * e->m.embd_row_bytes, "embedding rows", &q));
    e->h_rows = static_cast<uint8_t*>(q);
    TRY(pin(static_cast<uint64_t>(e->tc) * kPleHeads * e->m.ple_row_bytes, "PLE rows", &q));
    e->h_ple_raw = static_cast<uint8_t*>(q);
    TRY(pin(sizeof(int) * e->tc * kNUsed, "router ids", &q));
    e->h_ids = static_cast<int*>(q);
    TRY(pin(sizeof(int) * e->tc * kNUsed * 2, "expert columns", &q));
    e->h_idx = static_cast<int*>(q);
    TRY(pin(sizeof(const uint8_t*) * e->m.cfg.n_layers * kNExp, "expert indirection table", &q));
    e->h_wave_ptrs = static_cast<const uint8_t**>(q);
    TRY(pin(sizeof(const uint8_t*) * kMaxGroups * kMaxPairs, "expert pair tables", &q));
    e->h_pair_ptrs = static_cast<const uint8_t**>(q);
    TRY(init_experts(e.get(), placement, pl->total, free_b, total_b));
    if (t[kTExpertCompute] != 0 && !e->ex.full_preload) {  // a full preload misses nothing
        TRY(pin(sizeof(Handoff), "the experts' handoff", &q));
        std::memset(q, 0, sizeof(Handoff));
        e->hy.h = static_cast<Handoff*>(q);
        TRY(ck(cudaMemsetAsync(e->b.hand_idle, 0, sizeof(unsigned long long) * 2, e->stream)));
        e->hy.scatter = t[kTExpertCompute] == 2;
        e->hy.promote_max = t[kTPromoteMax];
        const int threads = t[kTCpuThreads] > 0 ? t[kTCpuThreads]
                                                : std::min(kCpuThreadsDefault, torsion::cpu::physical_core_count());
        e->hy.pool.reset(new torsion::cpu::ExpertPool(threads));
        TRY(load_kernels(*e, codes));
    }
    TRY(ck(cudaStreamSynchronize(e->stream)));
    info->vocab = e->m.cfg.vocab;
    info->n_layers = e->m.cfg.n_layers;
    info->d_model = kD;
    info->max_seq = max_seq;
    info->has_mtp = 0;  // ruling M3-R4: greedy only
    info->max_cols = kMaxCols;
    info->n_snapshot_slots = 0;
    info->vram_bytes = e->vram;
    *out = reinterpret_cast<torsion_engine*>(e.release());
    return TORSION_OK;
}

torsion_status q_create(const char* gguf, int32_t max_seq, const int32_t* tunables, const torsion_placement* placement,
                        const torsion_host_io* io, torsion_engine** out, torsion_model_info* info) {
    return torsion_guard([&]() -> torsion_status {
        if (!gguf || !out || !info) return torsion_fail(TORSION_ERR_INVALID, "create: NULL argument");
        *out = nullptr;
        bool expect = false;
        if (!g_live.compare_exchange_strong(expect, true)) {
            return torsion_fail(TORSION_ERR_INVALID, "qwen4exp: one instance per process; destroy the live one first");
        }
        // Released unless create succeeds, also when create_impl throws (torsion_guard catches it above us).
        struct Release {
            bool keep = false;
            ~Release() {
                if (!keep) g_live = false;
            }
        } release;
        const torsion_status st = create_impl(gguf, max_seq, tunables, placement, io, out, info);
        release.keep = st == TORSION_OK;
        return st;
    });
}

void q_destroy(torsion_engine* e) {
    if (!e) return;
    destroy_engine(E(e));
    g_live = false;
}

torsion_status use_device(const Q4Engine& e) {
    if (e.stuck) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the GPU did not finish an earlier call");
    const cudaError_t err = cudaSetDevice(e.dev);
    if (err != cudaSuccess) return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: cudaSetDevice: %s", cudaGetErrorString(err));
    return TORSION_OK;
}

torsion_status check_tokens(const Q4Engine& e, const int32_t* tokens, int32_t n, const char* fn) {
    for (int32_t i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= e.m.cfg.vocab) {
            return torsion_fail(TORSION_ERR_INVALID, "%s: token %d at %d outside the vocabulary", fn, tokens[i], i);
        }
    }
    return TORSION_OK;
}

torsion_status q_prefill(torsion_engine* eng, const int32_t* tokens, int32_t n, int32_t start, const torsion_snap*,
                         int32_t n_snaps, int32_t* first, float* last_logits) {
    return torsion_guard([&]() -> torsion_status {
        if (!eng || !tokens || !first) return torsion_fail(TORSION_ERR_INVALID, "prefill: NULL argument");
        Q4Engine& e = *E(eng);
        if (n < 1 || n > e.max_seq) return torsion_fail(TORSION_ERR_INVALID, "prefill: n %d outside 1..%d", n, e.max_seq);
        if (start < 0 || start >= n) {
            return torsion_fail(TORSION_ERR_INVALID, "prefill: start %d outside 0..%d", start, n - 1);
        }
        if (n_snaps != 0) return torsion_fail(TORSION_ERR_INVALID, "prefill: qwen4exp has no snapshot slots");
        TRY(check_tokens(e, tokens, n, "prefill"));
        // Without snapshot slots the only position to continue from is the committed end.
        if (start > 0) {
            if (!e.ready) return torsion_fail(TORSION_ERR_INVALID, "prefill: start %d but no sequence is loaded", start);
            if (start != e.p) {
                return torsion_fail(TORSION_ERR_INVALID, "prefill: start %d but the engine holds %d tokens", start, e.p);
            }
            if (!std::equal(tokens, tokens + start, e.seq_tokens.begin())) {
                return torsion_fail(TORSION_ERR_INVALID,
                                    "prefill: tokens [0, %d) differ from the sequence the engine holds", start);
            }
        }
        TRY(use_device(e));
        e.ready = false;
        Call call(e);
        ak_status st = AK_OK;
        if (start == 0) {
            e.p = 0;
            st = reset_state(e);
        } else {
            e.seq_tokens.resize(static_cast<size_t>(start));
        }
        for (int c0 = start; c0 < n && st == AK_OK; c0 += e.pf_cols) {
            const int T = std::min(e.pf_cols, n - c0);
            st = pass(e, tokens + c0, T, c0, c0 + T == n ? 1 : 0);
            if (st == AK_OK) e.seq_tokens.insert(e.seq_tokens.end(), tokens + c0, tokens + c0 + T);
        }
        int32_t f0 = 0;
        if (st == AK_OK) st = ck(cudaMemcpyAsync(&f0, e.b.arg, sizeof(int32_t), cudaMemcpyDeviceToHost, e.stream));
        if (st == AK_OK && last_logits) {
            st = ck(cudaMemcpyAsync(last_logits, e.b.logits, sizeof(float) * e.m.cfg.vocab, cudaMemcpyDeviceToHost,
                                    e.stream));
        }
        if (st == AK_OK) st = finish_passes(e);
        if (st != AK_OK) return st;
        call.ok = true;
        e.p = n;
        e.ready = true;
        *first = f0;
        return TORSION_OK;
    });
}

torsion_status q_forward(torsion_engine* eng, const int32_t* tokens, int32_t n, int32_t pos, int32_t* argmax) {
    return torsion_guard([&]() -> torsion_status {
        if (!eng || !tokens || !argmax) return torsion_fail(TORSION_ERR_INVALID, "forward: NULL argument");
        Q4Engine& e = *E(eng);
        if (!e.ready) return torsion_fail(TORSION_ERR_INVALID, "forward: no sequence (call prefill)");
        if (n < 1 || n > kMaxCols) return torsion_fail(TORSION_ERR_INVALID, "forward: n %d outside 1..%d", n, kMaxCols);
        if (pos != e.p) {
            return torsion_fail(TORSION_ERR_INVALID, "forward: pos %d is not the committed end %d", pos, e.p);
        }
        if (pos + n > e.max_seq) {
            return torsion_fail(TORSION_ERR_INVALID, "forward: pos %d + n %d exceeds max_seq %d", pos, n, e.max_seq);
        }
        TRY(check_tokens(e, tokens, n, "forward"));
        TRY(use_device(e));
        e.ready = false;
        Call call(e);
        e.seq_tokens.resize(static_cast<size_t>(pos));
        ak_status st = pass(e, tokens, n, pos, n);
        if (st == AK_OK) st = ck(cudaMemcpyAsync(argmax, e.b.arg, sizeof(int32_t) * n, cudaMemcpyDeviceToHost, e.stream));
        if (st == AK_OK) st = finish_passes(e);
        if (st != AK_OK) return st;
        call.ok = true;
        e.seq_tokens.insert(e.seq_tokens.end(), tokens, tokens + n);
        e.p += n;
        e.ready = true;
        return TORSION_OK;
    });
}

torsion_status q_round(torsion_engine*, const torsion_round_in*, torsion_round_out*) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "round: qwen4exp is greedy-only (has_mtp = 0)");
}

torsion_status q_commit(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "commit: qwen4exp is greedy-only (has_mtp = 0)");
}

torsion_status q_snapshot(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "snapshot: qwen4exp has no snapshot slots");
}

torsion_status q_restore(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "restore: qwen4exp has no snapshot slots");
}

torsion_status q_drop_slot(torsion_engine*, int32_t) {
    return torsion_fail(TORSION_ERR_UNSUPPORTED, "drop_slot: qwen4exp has no snapshot slots");
}

// TODO(M6): no profile kinds are measured yet; every kind reads 0.
torsion_status q_profile(torsion_engine* e, float* ms, int32_t* count, int32_t n_kinds) {
    if (!e || !ms || !count || n_kinds < 0) return torsion_fail(TORSION_ERR_INVALID, "profile: bad argument");
    for (int32_t i = 0; i < n_kinds; ++i) {
        ms[i] = 0.0f;
        count[i] = 0;
    }
    return TORSION_OK;
}

torsion_status q_expert_stats(torsion_engine* eng, torsion_expert_stats* st) {
    if (!eng || !st) return torsion_fail(TORSION_ERR_INVALID, "expert_stats: NULL argument");
    const Q4Engine& e = *E(eng);
    for (int t = 0; t < 3; ++t) {
        st->hits[t] = e.hits[t];
        st->bytes_in[t] = e.bytes_in[t];
    }
    st->stall_ms = e.stall_ms;
    if (e.hy.h) st->stall_ms += static_cast<double>(e.hy.h->idle_ns[0] + e.hy.h->idle_ns[1]) * 1e-6;
    st->cpu_ms = e.hy.cpu_ms;
    st->cpu_uses = e.hy.cpu_uses;
    st->promoted = e.hy.promoted;
    const int32_t cap = st->n_layers;
    st->n_layers = e.m.cfg.n_layers;
    if (st->layer_hits && cap > 0) {
        const int32_t n = std::min(cap, e.m.cfg.n_layers);
        std::copy(e.layer_hits.begin(), e.layer_hits.begin() + static_cast<size_t>(n) * 3, st->layer_hits);
    }
    return TORSION_OK;
}

const char* const kArchitectures[] = {"qwen4exp"};

}  // namespace

const torsion_engine_desc& torsion_qwen4exp_cuda_desc() {
    static const torsion_engine_desc desc = {
        "qwen4exp",   "cuda",     kArchitectures, 1,          80,        kTunables, kTCount,
        q_vram_bytes, q_create,   q_destroy,      q_prefill,  q_forward, q_round,   q_commit,
        q_snapshot,   q_restore,  q_drop_slot,    q_profile,  q_expert_stats,
    };
    return desc;
}
