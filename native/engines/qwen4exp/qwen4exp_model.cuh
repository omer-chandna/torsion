#pragma once

// The GGUF headers of a Qwen4 35B-A3B file and what they say about the model: configuration, where each tensor lies, and
// the sizes that follow. Part of the translation unit qwen4exp_cuda.cu, like the other headers of this folder.

#include "qwen4exp_ops.cuh"

#include "error.h"
#include "ple_hash.h"
#include "qtypes.h"

#include "torsion/engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace q4x;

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

// Where the matrices of one expert of a layer begin in its place in VRAM or RAM (gate at 0), and the bytes it takes.
struct ExpertLayout {
    uint64_t up, down, bytes;
};

ExpertLayout expert_layout(const Layer& L) {
    const uint64_t up = align256(L.e_gate.slice), down = up + align256(L.e_up.slice);
    return {up, down, down + align256(L.e_down.slice)};
}

uint64_t layer_expert_bytes(const Layer& L) { return expert_layout(L).bytes; }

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

}  // namespace
