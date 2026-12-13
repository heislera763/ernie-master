#include "common/config.h"
#include "model/ernie55_model.h"
#include "server/http_server.h"
#include "tokenizer/tokenizer.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace ernie55;

namespace {

HttpServer* g_server = nullptr;

void handle_signal(int) {
    if (g_server) g_server->stop();
}

void print_usage(const char* prog) {
    std::printf(
        "ernie55-volta: Pure C++20/CUDA SM70 Dual-Quad NVLink2 Engine for ERNIE 5.5 Flash\n"
        "Usage: %s <mode> [options]\n"
        "Modes:\n"
        "  serve   Start OpenAI-compatible HTTP/1.1 + SSE server\n"
        "  bench   Run end-to-end prefill & decode throughput benchmarks (temp=0)\n"
        "  parity  Run greedy generation & top-k logit dump for parity verification\n"
        "  profile Run per-operator GPU timing breakdown & cross-quad cancellation audit\n"
        "Options:\n"
        "  --model <dir>          Checkpoint dir (default: /home/alexander/models/sglang/dealignai-ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4)\n"
        "  --served-model-name <S>Model ID advertised by /v1/models (default: ernie-5.5-flash-nvfp4)\n"
        "  --api-key <key>        Optional Bearer API key required for /v1/* endpoints\n"
        "  --host <ip>            Listen host (default: 0.0.0.0)\n"
        "  --port <port>          Listen port (default: 9000)\n"
        "  --max-context <N>      Max context tokens (default: 262144)\n"
        "  --no-dspark            Disable DSpark speculative decoding\n"
        "  --no-graphs            Disable CUDA Graph capture (debug)\n"
        "  --prompt <text>        Prompt text for parity mode\n"
        "  --max-tokens <N>       Max generated tokens for parity/bench (default: 128)\n"
        "  --reasoning <effort>   low|medium|high|off (default: high)\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string mode = argv[1];
    std::string model_dir =
        "/home/alexander/models/sglang/dealignai-ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4";
    std::string served_model_name = "ernie-5.5-flash-nvfp4";
    std::string api_key;
    std::string host = "0.0.0.0";
    int port = 9000;
    int max_ctx = kDefaultMaxContext;
    bool enable_dspark = true;
    bool capture_graphs = true;
    std::string prompt = "Explain how Volta HMMA.884 tensor cores work in 3 concise sentences.";
    int max_tokens = 128;
    std::string reasoning = "high";

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") model_dir = need_val();
        else if (a == "--served-model-name") served_model_name = need_val();
        else if (a == "--api-key") api_key = need_val();
        else if (a == "--host") host = need_val();
        else if (a == "--port") port = std::stoi(need_val());
        else if (a == "--max-context") max_ctx = std::stoi(need_val());
        else if (a == "--no-dspark") enable_dspark = false;
        else if (a == "--no-graphs") capture_graphs = false;
        else if (a == "--prompt") prompt = need_val();
        else if (a == "--max-tokens") max_tokens = std::stoi(need_val());
        else if (a == "--reasoning") reasoning = need_val();
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
    }

    ErnieTokenizer tok;
    tok.load(model_dir + "/tokenizer.json");

    Ernie55Engine engine;
    engine.init(model_dir, max_ctx, capture_graphs);

    if (mode == "serve") {
        ServerConfig cfg;
        cfg.host = host;
        cfg.port = port;
        cfg.model_id = served_model_name;
        cfg.api_key = api_key;
        cfg.enable_dspark = enable_dspark;
        cfg.default_reasoning_effort = reasoning;
        HttpServer srv(engine, tok, cfg);
        g_server = &srv;
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
        srv.run();
        g_server = nullptr;
        return 0;
    }

    if (mode == "parity") {
        nlohmann::json msgs = nlohmann::json::array({{{"role", "user"}, {"content", prompt}}});
        ChatRenderOptions opts;
        opts.reasoning_effort = reasoning;
        if (reasoning == "off") { opts.has_enable_thinking = true; opts.enable_thinking = false; }
        std::vector<int32_t> pfx;
        auto prompt_ids = tok.apply_chat_template(msgs, nlohmann::json::array(), opts, &pfx);

        // 1. Dump top-10 logits after prefill
        auto logits = engine.prefill_and_get_logits(prompt_ids);
        std::vector<int32_t> idx(logits.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int32_t>(i);
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                          [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        std::printf("\n=== PARITY PREFILL LOGITS (prompt_tokens=%zu) ===\n", prompt_ids.size());
        for (int k = 0; k < 10; ++k) {
            int32_t id = idx[k];
            std::printf("  top%d: id=%6d | logit=%8.4f | tok=%s\n",
                        k, id, logits[id], nlohmann::json(tok.decode_token_bytes(id, false)).dump().c_str());
        }

        // 2. Greedy decode WITH DSpark (and compare against WITHOUT DSpark for exact speculative invariance!)
        SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = max_tokens;
        sp.enable_dspark = enable_dspark;

        engine.reset_cache();
        std::vector<int32_t> gen_ids;
        ErnieStreamParser parser(tok, nlohmann::json::array(), pfx);
        auto st = engine.generate(prompt_ids, sp, [&](int32_t id) {
            gen_ids.push_back(id);
            auto d = parser.feed(id);
            return !d.finished;
        });
        parser.finish(st.finish_reason);

        double pf_tps = (st.prefill_ms > 0.0) ? (st.prefill_tokens / (st.prefill_ms / 1e3)) : 0.0;
        double dec_tps = (st.decode_ms > 0.0 && st.generated_tokens > 1)
                             ? ((st.generated_tokens - 1) / (st.decode_ms / 1e3))
                             : 0.0;
        double acc_len = (st.spec_steps > 0) ? (1.0 + double(st.spec_accepted) / st.spec_steps) : 1.0;

        std::printf("\n=== GREEDY GENERATION (dspark=%s) ===\n", enable_dspark ? "on" : "off");
        std::printf("  prefill: %d tok in %.2f ms (%.1f tok/s)\n", st.prefill_tokens, st.prefill_ms, pf_tps);
        std::printf("  decode:  %d tok in %.2f ms (%.1f tok/s) | DSpark: %.2f tok/step (%d/%d accepted)\n",
                    st.generated_tokens, st.decode_ms, dec_tps, acc_len, st.spec_accepted, st.spec_drafted);
        std::printf("  first_32_ids:");
        for (size_t i = 0; i < std::min<size_t>(32, gen_ids.size()); ++i) std::printf(" %d", gen_ids[i]);
        std::printf("\n  --- REASONING ---\n%s\n  --- CONTENT ---\n%s\n",
                    parser.full_reasoning().c_str(), parser.full_content().c_str());

        // Cross-check DSpark ON vs DSpark OFF exact greedy bit-invariance!
        if (enable_dspark) {
            engine.reset_cache();
            sp.enable_dspark = false;
            sp.max_tokens = std::min(max_tokens, 64);
            std::vector<int32_t> no_spec_ids;
            auto st2 = engine.generate(prompt_ids, sp, [&](int32_t id) {
                no_spec_ids.push_back(id);
                return !tok.is_eos_token(id);
            });
            int matched = 0;
            int cmp_len = static_cast<int>(std::min(gen_ids.size(), no_spec_ids.size()));
            while (matched < cmp_len && gen_ids[matched] == no_spec_ids[matched]) ++matched;
            std::printf("\n=== DSPARK GREEDY INVARIANCE CHECK: %d / %d tokens identical! (no-spec decode=%.1f tok/s) ===\n",
                        matched, cmp_len,
                        (st2.decode_ms > 0.0 && st2.generated_tokens > 1)
                            ? ((st2.generated_tokens - 1) / (st2.decode_ms / 1e3))
                            : 0.0);
        }
        return 0;
    }

    if (mode == "profile") {
        std::string base_para =
            "The NVIDIA Tesla V100-SXM2-32GB GPU is based on the Volta architecture (SM70), featuring 80 Streaming "
            "Multiprocessors, 640 Tensor Cores executing native HMMA.884 FP16 matrix multiply-accumulate with FP32 "
            "accumulation, 32 GB of HBM2 delivering over 877 MHz memory clock, and six NVLink 2.0 links arranged in "
            "a fully connected K4 quad topology within each 4-GPU baseboard. ";
        auto para_ids = tok.encode_text(base_para, false);
        std::vector<int32_t> p_ids;
        p_ids.push_back(kMaskTokenId);
        while (p_ids.size() < 4096) {
            size_t rem = 4096 - p_ids.size();
            size_t n = std::min(rem, para_ids.size());
            p_ids.insert(p_ids.end(), para_ids.begin(), para_ids.begin() + n);
        }
        engine.profile_hotpath(p_ids);
        return 0;
    }

    if (mode == "bench") {
        // Synthetic natural-text prompt pool (realistic routing & DSpark acceptance!)
        std::string base_para =
            "The NVIDIA Tesla V100-SXM2-32GB GPU is based on the Volta architecture (SM70), featuring 80 Streaming "
            "Multiprocessors, 640 Tensor Cores executing native HMMA.884 FP16 matrix multiply-accumulate with FP32 "
            "accumulation, 32 GB of HBM2 delivering over 1026 GB/s of measured sustained bandwidth, and six NVLink 2.0 "
            "links arranged in a fully connected K4 quad topology within each 4-GPU baseboard. ";
        auto para_ids = tok.encode_text(base_para, false);

        std::vector<int> ctx_lens = {4096, 8192, 32768, 65536, 131072};
        if (max_ctx >= 262144) ctx_lens.push_back(260000);

        std::printf("\n=== ERNIE-5.5-VOLTA BENCHMARK SUITE (temp=0, dspark=%s, max_gen=%d) ===\n",
                    enable_dspark ? "on" : "off", max_tokens);
        for (int target_len : ctx_lens) {
            if (target_len + max_tokens + 64 >= max_ctx) continue;
            std::vector<int32_t> p_ids;
            p_ids.reserve(target_len);
            p_ids.push_back(kMaskTokenId);
            while (static_cast<int>(p_ids.size()) < target_len) {
                size_t rem = static_cast<size_t>(target_len) - p_ids.size();
                size_t n = std::min(rem, para_ids.size());
                p_ids.insert(p_ids.end(), para_ids.begin(), para_ids.begin() + n);
            }

            SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens = max_tokens;
            sp.enable_dspark = enable_dspark;
            sp.ignore_eos = true;

            // Cold run (cache reset)
            engine.reset_cache();
            auto st = engine.generate(p_ids, sp, nullptr);
            double pf_tps = st.prefill_tokens / (st.prefill_ms / 1e3);
            double dec_tps = (st.generated_tokens - 1) / (st.decode_ms / 1e3);
            double acc = (st.spec_steps > 0) ? (1.0 + double(st.spec_accepted) / st.spec_steps) : 1.0;
            std::printf("  ctx=%6d | prefill=%7.1f ms (%7.1f tok/s) | decode=%6.1f ms (%6.1f tok/s) | DSpark=%.2f tok/step\n",
                        target_len, st.prefill_ms, pf_tps, st.decode_ms, dec_tps, acc);
            std::fflush(stdout);
        }
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
