// Greedy token ids from libllama for the prompts of a reference file, under one configuration of
// llama.cpp's prompt batching, flash attention and expert placement. bench/llama_configs.py builds
// and runs it and records the results in the reference's `llama_configs` (docs/perf/2026-12-18-qwen4exp.md).
//
//   llama_greedy --model <first shard> --reference <json> --out <json> [--ctx 32768]
//                [--split server|chunk] [--batch 2048] [--ubatch 512] [--fa on|off]
//                [--n-cpu-moe 40] [--n-predict 64] [--tasks name,name] [--logits-out <file>]
//
// --split server reproduces llama-server b13259's prompt batches for a hybrid model with context
// checkpoints (tools/server/server-context.cpp): batches of up to --batch tokens that also end 4 +
// --ubatch and 4 tokens before the end of the prompt. --split chunk sends plain --batch-sized pieces.
// llama_decode splits each batch into --ubatch pieces. --n-cpu-moe N keeps the routed experts of
// layers 0..N-1 in host memory as llama-server's --n-cpu-moe does; GGML_OP_OFFLOAD_MIN_BATCH (an
// environment variable read by ggml-cuda) decides whether their products run on the GPU.
// Generation is greedy (the first largest logit), one token per decode, like llama-server at
// temperature 0. No eval callback is installed.
//
// --logits-out FILE feeds the reference's own tokens back instead of the generated ones (teacher
// forcing), so every configuration sees the same context, and writes the raw f32 logits of each
// position to FILE: tasks x n-predict x vocabulary. `greedy_tokens` is then the argmax per position.
//
// Build (MSVC, from a shell with vcvars64 loaded; $LLAMA_CPP is the llama.cpp source tree):
//   cl /nologo /O2 /EHsc /std:c++17 /wd4996 /I %LLAMA_CPP%\include /I %LLAMA_CPP%\ggml\include
//      /I %LLAMA_CPP%\vendor bench\llama_greedy.cpp /Fe:llama_greedy.exe
//      %LLAMA_CPP%\build\src\llama.lib %LLAMA_CPP%\build\ggml\src\ggml-base.lib
// (on Linux: g++ -O2 -std=c++17 with the same include paths and -lllama -lggml-base). Run it with
// llama.cpp's DLLs (and the CUDA runtime's) on PATH.

#include "ggml-backend.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

struct Args {
    std::string model, reference, out, split = "server", fa = "on", tasks, logits_out;
    int ctx = 32768, batch = 2048, ubatch = 512, n_cpu_moe = 40, n_predict = 64;
};

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "llama_greedy: %s\n", m.c_str());
    std::exit(1);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (i + 1 >= argc) die("missing value for " + k);
        const std::string v = argv[++i];
        if (k == "--model") a.model = v;
        else if (k == "--reference") a.reference = v;
        else if (k == "--out") a.out = v;
        else if (k == "--split") a.split = v;
        else if (k == "--fa") a.fa = v;
        else if (k == "--tasks") a.tasks = v;
        else if (k == "--logits-out") a.logits_out = v;
        else if (k == "--ctx") a.ctx = std::stoi(v);
        else if (k == "--batch") a.batch = std::stoi(v);
        else if (k == "--ubatch") a.ubatch = std::stoi(v);
        else if (k == "--n-cpu-moe") a.n_cpu_moe = std::stoi(v);
        else if (k == "--n-predict") a.n_predict = std::stoi(v);
        else die("unknown argument " + k);
    }
    if (a.model.empty() || a.reference.empty() || a.out.empty()) die("--model, --reference and --out are required");
    if (a.split != "server" && a.split != "chunk") die("--split is server or chunk");
    if (a.fa != "on" && a.fa != "off") die("--fa is on or off");
    if (a.ubatch < 1 || a.batch < a.ubatch) die("need 1 <= --ubatch <= --batch");
    return a;
}

// The prompt batches [begin, end) llama-server b13259 submits for a prompt of n tokens.
std::vector<std::pair<int, int>> batches(const Args& a, int n) {
    std::vector<std::pair<int, int>> out;
    int cur = 0;
    while (cur < n) {
        int end = std::min(n, cur + a.batch);
        if (a.split == "server") {
            for (int p = cur + 1; p <= end; ++p) {  // the server breaks after the token that reaches p
                bool stop = false;
                for (int offset : {4 + a.ubatch, 4}) {
                    if (p == n - std::min(a.batch, offset)) stop = true;
                }
                if (stop) {
                    end = p;
                    break;
                }
            }
        }
        out.emplace_back(cur, end);
        cur = end;
    }
    return out;
}

void decode(llama_context* ctx, llama_batch& b, const std::vector<llama_token>& toks, int begin, int end,
            bool want_last) {
    b.n_tokens = 0;
    for (int i = begin; i < end; ++i) {
        const int j = b.n_tokens++;
        b.token[j] = toks[i];
        b.pos[j] = i;
        b.n_seq_id[j] = 1;
        b.seq_id[j][0] = 0;
        b.logits[j] = (want_last && i == end - 1) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, b);
    if (rc != 0) die("llama_decode returned " + std::to_string(rc));
}

llama_token argmax(llama_context* ctx, int n_vocab) {
    const float* l = llama_get_logits_ith(ctx, -1);
    if (!l) die("no logits");
    int best = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (l[i] > l[best]) best = i;
    }
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    std::ifstream rf(a.reference);
    if (!rf) die("cannot read " + a.reference);
    const json ref = json::parse(rf);

    llama_backend_init();
    // --n-cpu-moe N: the regex llama-server's common_params adds for each layer below N.
    std::list<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> ov;
    for (int i = 0; i < a.n_cpu_moe; ++i) {
        patterns.push_back("blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        ov.push_back({patterns.back().c_str(), ggml_backend_cpu_buffer_type()});
    }
    ov.push_back({nullptr, nullptr});

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = ov.size() > 1 ? ov.data() : nullptr;
    llama_model* model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) die("cannot load " + a.model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(a.ctx);
    cp.n_batch = static_cast<uint32_t>(a.batch);
    cp.n_ubatch = static_cast<uint32_t>(a.ubatch);
    cp.n_seq_max = 1;
    cp.flash_attn_type = a.fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) die("cannot create the context");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch b = llama_batch_init(a.batch, 0, 1);

    const char* omb = std::getenv("GGML_OP_OFFLOAD_MIN_BATCH");
    json out;
    out["driver"] = "bench/llama_greedy.cpp";
    out["llama_build"] = ref.value("llama_build", "");
    out["args"] = {{"ctx", a.ctx},       {"split", a.split},         {"batch", a.batch},
                   {"ubatch", a.ubatch}, {"fa", a.fa},               {"n_cpu_moe", a.n_cpu_moe},
                   {"n_predict", a.n_predict}, {"GGML_OP_OFFLOAD_MIN_BATCH", omb ? omb : ""},
                   {"teacher_forced", !a.logits_out.empty()}};
    out["n_vocab"] = n_vocab;
    std::ofstream logits;
    if (!a.logits_out.empty()) {
        logits.open(a.logits_out, std::ios::binary | std::ios::trunc);
        if (!logits) die("cannot write " + a.logits_out);
    }
    out["tasks"] = json::array();
    for (const auto& t : ref["tasks"]) {
        const std::string name = t["name"].get<std::string>();
        if (!a.tasks.empty() && ("," + a.tasks + ",").find("," + name + ",") == std::string::npos) continue;
        std::vector<llama_token> toks = t["prompt_tokens"].get<std::vector<llama_token>>();
        const int n = static_cast<int>(toks.size());
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto t0 = std::chrono::steady_clock::now();
        const auto bs = batches(a, n);
        json split = json::array();
        for (size_t k = 0; k < bs.size(); ++k) {
            decode(ctx, b, toks, bs[k].first, bs[k].second, k + 1 == bs.size());
            split.push_back(bs[k].second - bs[k].first);
        }
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<llama_token> gen, forced;
        if (logits.is_open()) {
            forced = t["greedy_tokens"].get<std::vector<llama_token>>();
            if (static_cast<int>(forced.size()) < a.n_predict) die(name + ": fewer reference tokens than --n-predict");
        }
        for (int k = 0; k < a.n_predict; ++k) {
            const llama_token tok = argmax(ctx, n_vocab);
            gen.push_back(tok);
            if (logits.is_open()) {
                logits.write(reinterpret_cast<const char*>(llama_get_logits_ith(ctx, -1)),
                             static_cast<std::streamsize>(sizeof(float)) * n_vocab);
            }
            if (k + 1 == a.n_predict) break;
            toks.push_back(forced.empty() ? tok : forced[k]);
            decode(ctx, b, toks, n + k, n + k + 1, true);
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double pf = std::chrono::duration<double>(t1 - t0).count();
        const double dc = std::chrono::duration<double>(t2 - t1).count();
        std::fprintf(stderr, "llama_greedy: %-13s prompt %4d tok in %6.1f s, %d tokens in %6.1f s\n", name.c_str(), n, pf,
                     a.n_predict, dc);
        out["tasks"].push_back({{"name", name}, {"prompt_batches", split}, {"greedy_tokens", gen},
                                {"prompt_s", pf}, {"decode_s", dc}});
    }
    if (logits.is_open() && !logits.flush()) die("writing " + a.logits_out + " failed");
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::ofstream of(a.out);
    of << out.dump() << "\n";
    return 0;
}
