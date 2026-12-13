#include "common/config.h"
#include "model/ernie55_model.h"
#include "server/http_server.h"
#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <chrono>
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
        "ernie55-volta: Pure C++20/CUDA SM70 Dual-Quad Continuous-Batching Engine for ERNIE 5.5 Flash\n"
        "Usage: %s <mode> [options]\n"
        "Modes:\n"
        "  serve       Start concurrent OpenAI-compatible HTTP/1.1 keep-alive + SSE server\n"
        "  bench       Single-user chat-template prefill & decode benchmarks (lab T=1.0, top_p=0.95)\n"
        "  bench-batch Multi-user continuous-batching bulk throughput benchmarks (B=1..64, cold + shared-prefix)\n"
        "  parity      Prefill logit dump & lab-sampled stochastic generation sanity check (DSpark on/off)\n"
        "  profile     CUDA-Graph batched decode scaling probe across B=1..64\n"
        "Options:\n"
        "  --model <dir>          Checkpoint dir (default: /home/alexander/models/sglang/dealignai-ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4)\n"
        "  --served-model-name <S>Model ID advertised by /v1/models (default: ernie-5.5-flash-nvfp4)\n"
        "  --api-key <key>        Optional Bearer API key required for /v1/* endpoints\n"
        "  --host <ip>            Listen host (default: 0.0.0.0)\n"
        "  --port <port>          Listen port (default: 9000)\n"
        "  --max-context <N>      Max context tokens (default: %d)\n"
        "  --max-slots <N>        Max concurrent active slots 1..64 (default: %d)\n"
        "  --no-dspark            Disable DSpark speculative decoding\n"
        "  --no-graphs            Disable CUDA Graph capture (debug)\n"
        "  --prompt <text>        Prompt text for parity mode\n"
        "  --max-tokens <N>       Max generated tokens for parity/bench/bench-batch (default: 256)\n"
        "  --temperature <F>      Sampling temperature (default: %.2f; <= 0 is BANNED!)\n"
        "  --top-p <F>            Nucleus top_p (default: %.2f)\n"
        "  --reasoning <effort>   low|medium|high|off (default: high)\n"
        "  --profile-ctx <N>      Context length for profile mode (default: 4096)\n",
        prog, kDefaultMaxContext, kMaxActiveSlots, kLabDefaultTemperature, kLabDefaultTopP);
}

std::vector<int32_t> build_chat_prompt_of_length(const ErnieTokenizer& tok,
                                                 const std::string& sys_text,
                                                 const std::string& user_prefix,
                                                 const std::string& filler_para,
                                                 int target_tokens,
                                                 const std::string& reasoning) {
    ChatRenderOptions opts;
    opts.reasoning_effort = reasoning;
    if (reasoning == "off") {
        opts.has_enable_thinking = true;
        opts.enable_thinking = false;
    }

    auto render = [&](const std::string& u_content) {
        nlohmann::json msgs = nlohmann::json::array();
        if (!sys_text.empty()) msgs.push_back({{"role", "system"}, {"content", sys_text}});
        msgs.push_back({{"role", "user"}, {"content", u_content}});
        return tok.apply_chat_template(msgs, nlohmann::json::array(), opts);
    };

    auto base_ids = render(user_prefix);
    if (static_cast<int>(base_ids.size()) >= target_tokens) return base_ids;

    auto para_ids = tok.encode_text(filler_para, false);
    const int para_len = std::max(1, static_cast<int>(para_ids.size()));
    int need = target_tokens - static_cast<int>(base_ids.size());
    int reps = std::max(1, need / para_len);

    std::string full_user = user_prefix;
    full_user.reserve(user_prefix.size() + static_cast<size_t>(reps) * filler_para.size() + 256);
    for (int r = 0; r < reps; ++r) {
        full_user += filler_para;
    }
    full_user += "\nSummarize the key hardware and architectural points concisely.";
    return render(full_user);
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
    int max_slots = kMaxActiveSlots;
    bool enable_dspark = true;
    bool capture_graphs = true;
    std::string prompt = "Explain how Volta HMMA.884 tensor cores work in 3 concise sentences.";
    int max_tokens = 256;
    float temperature = kLabDefaultTemperature;
    float top_p = kLabDefaultTopP;
    std::string reasoning = "high";
    int profile_ctx = 4096;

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
        else if (a == "--max-slots") max_slots = std::stoi(need_val());
        else if (a == "--no-dspark") enable_dspark = false;
        else if (a == "--no-graphs") capture_graphs = false;
        else if (a == "--prompt") prompt = need_val();
        else if (a == "--max-tokens") max_tokens = std::stoi(need_val());
        else if (a == "--temperature") temperature = std::stof(need_val());
        else if (a == "--top-p") top_p = std::stof(need_val());
        else if (a == "--reasoning") reasoning = need_val();
        else if (a == "--profile-ctx") profile_ctx = std::stoi(need_val());
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
    }

    if (!(temperature >= kMinAllowedTemperature)) {
        std::fprintf(stderr,
                     "ERROR: temperature=%.4f is BANNED! ERNIE 5.5 Flash requires stochastic sampling "
                     "(lab recommended: --temperature %.2f --top-p %.2f).\n",
                     temperature, kLabDefaultTemperature, kLabDefaultTopP);
        return 2;
    }

    ErnieTokenizer tok;
    tok.load(model_dir + "/tokenizer.json");

    Ernie55Engine engine;
    engine.init(model_dir, max_ctx, capture_graphs, max_slots);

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

        // 1. Dump top-10 FP32 logits after prefill (deterministic mathematical parity check!)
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

        // 2. Lab-sampled stochastic generation WITH DSpark (T=1.0, top_p=0.95)
        SamplingParams sp;
        sp.temperature = temperature;
        sp.top_p = top_p;
        sp.max_tokens = max_tokens;
        sp.seed = 42ULL;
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

        std::printf("\n=== LAB-SAMPLED GENERATION (T=%.2f, top_p=%.2f, dspark=%s) ===\n",
                    sp.temperature, sp.top_p, enable_dspark ? "on" : "off");
        std::printf("  prefill: %d tok in %.2f ms (%.1f tok/s)\n", st.prefill_tokens, st.prefill_ms, pf_tps);
        std::printf("  decode:  %d tok in %.2f ms (%.1f tok/s) | DSpark: %.2f tok/step (%d/%d accepted)\n",
                    st.generated_tokens, st.decode_ms, dec_tps, acc_len, st.spec_accepted, st.spec_drafted);
        std::printf("  --- REASONING ---\n%s\n  --- CONTENT ---\n%s\n",
                    parser.full_reasoning().c_str(), parser.full_content().c_str());

        // 3. Also run WITHOUT DSpark (B=1 CUDA-graphed batched decode path) to compare speed & coherence!
        if (enable_dspark) {
            engine.reset_cache();
            sp.enable_dspark = false;
            sp.max_tokens = std::min(max_tokens, 128);
            ErnieStreamParser parser2(tok, nlohmann::json::array(), pfx);
            auto st2 = engine.generate(prompt_ids, sp, [&](int32_t id) {
                auto d = parser2.feed(id);
                return !d.finished;
            });
            parser2.finish(st2.finish_reason);
            double dec2 = (st2.decode_ms > 0.0 && st2.generated_tokens > 1)
                              ? ((st2.generated_tokens - 1) / (st2.decode_ms / 1e3))
                              : 0.0;
            std::printf("\n=== NO-DSPARK B=1 GRAPH CHECK (T=%.2f, top_p=%.2f) ===\n", sp.temperature, sp.top_p);
            std::printf("  decode: %d tok in %.2f ms (%.1f tok/s) | finish=%s\n",
                        st2.generated_tokens, st2.decode_ms, dec2, st2.finish_reason.c_str());
        }
        return 0;
    }

    if (mode == "profile") {
        std::string base_para =
            "The NVIDIA Tesla V100-SXM2-32GB GPU is based on the Volta architecture (SM70), featuring 80 Streaming "
            "Multiprocessors, 640 Tensor Cores executing native HMMA.884 FP16 matrix multiply-accumulate with FP32 "
            "accumulation, 32 GB of HBM2 delivering over 999 MHz memory clock, and six NVLink 2.0 links arranged in "
            "a fully connected K4 quad topology within each 4-GPU baseboard. ";
        auto p_ids = build_chat_prompt_of_length(tok, "", "Analyze the following technical specification:\n",
                                                 base_para, profile_ctx, reasoning);
        engine.profile_hotpath(p_ids);
        return 0;
    }

    if (mode == "bench") {
        std::string base_para =
            "The NVIDIA Tesla V100-SXM2-32GB GPU is based on the Volta architecture (SM70), featuring 80 Streaming "
            "Multiprocessors, 640 Tensor Cores executing native HMMA.884 FP16 matrix multiply-accumulate with FP32 "
            "accumulation, 32 GB of HBM2 delivering over 1026 GB/s of measured sustained bandwidth, and six NVLink 2.0 "
            "links arranged in a fully connected K4 quad topology within each 4-GPU baseboard. ";

        std::vector<int> ctx_lens = {4096, 8192, 32768, 65536, 131072};
        if (max_ctx >= 262144) ctx_lens.push_back(260000);

        std::printf("\n=== ERNIE-5.5-VOLTA SINGLE-USER BENCH (chat-template, T=%.2f, top_p=%.2f, dspark=%s, max_gen=%d) ===\n",
                    temperature, top_p, enable_dspark ? "on" : "off", max_tokens);
        for (int target_len : ctx_lens) {
            if (target_len + max_tokens + 128 >= engine.kv_token_capacity()) continue;
            auto p_ids = build_chat_prompt_of_length(
                tok,
                "You are a concise GPU architecture specialist.",
                "Review the following hardware telemetry dossier:\n",
                base_para, target_len, reasoning);

            SamplingParams sp;
            sp.temperature = temperature;
            sp.top_p = top_p;
            sp.max_tokens = max_tokens;
            sp.seed = 42ULL;
            sp.enable_dspark = enable_dspark;
            sp.ignore_eos = true;

            engine.reset_cache();
            auto st = engine.generate(p_ids, sp, nullptr);
            double pf_tps = (st.prefill_ms > 0.0) ? (st.prefill_tokens / (st.prefill_ms / 1e3)) : 0.0;
            double dec_tps = (st.decode_ms > 0.0 && st.generated_tokens > 1)
                                 ? ((st.generated_tokens - 1) / (st.decode_ms / 1e3))
                                 : 0.0;
            double acc = (st.spec_steps > 0) ? (1.0 + double(st.spec_accepted) / st.spec_steps) : 1.0;
            std::printf("  ctx=%6zu | prefill=%7.1f ms (%7.1f tok/s) | decode=%6.1f ms (%6.1f tok/s) | DSpark=%.2f tok/step\n",
                        p_ids.size(), st.prefill_ms, pf_tps, st.decode_ms, dec_tps, acc);
            std::fflush(stdout);
        }
        return 0;
    }

    if (mode == "bench-batch") {
        std::string filler =
            "The NVIDIA Tesla V100-SXM2-32GB GPU executes native HMMA.884 tensor math across 80 SMs while "
            "Dual-Quad NVLink 2.0 rings sustain 150 GB/s bidirectional bandwidth per GPU for parallel MoE "
            "and attention routing under paged KV continuous batching. ";

        // Realistic long system rubric (~2048 tokens) modeling pi-reviewer / bulk API agent instructions!
        std::string sys_rubric =
            "You are an automated metadata verification reviewer operating in bulk audit mode. "
            "Evaluate every submitted catalog entry strictly against the canonical schema, verifying release "
            "regions, publisher names, developer credits, genre tags, disc serial identifiers, and edition flags. "
            "Emit concise, evidence-backed JSON verdicts without fabricating missing dates or regional releases.\n";
        while (tok.encode_text(sys_rubric, false).size() < 2048) {
            sys_rubric +=
                "Rule check: Verify exact title formatting, cross-check regional release dates against primary "
                "databases, preserve original developer attribution, flag generic marketing blurbs, reject "
                "unverified region-wide date inheritance for European or Japanese editions, and maintain "
                "deterministic JSON field ordering for downstream ingestion pipelines.\n";
        }

        std::vector<int> concurrencies = {1, 4, 8, 16, 32, 64};

        auto run_regime = [&](const char* title, bool shared_sys, int prompt_toks) {
            std::printf("\n=== %s (T=%.2f, top_p=%.2f, max_gen=%d, reasoning=%s) ===\n",
                        title, temperature, top_p, max_tokens, reasoning.c_str());
            for (int B : concurrencies) {
                if (B > engine.max_slots()) continue;
                std::vector<BatchRequest> batch;
                batch.reserve(B);
                for (int i = 0; i < B; ++i) {
                    BatchRequest r;
                    std::string uniq = "Audit Record #" + std::to_string(10000 + i * 73) +
                                       " [Shard " + std::to_string(i) + "]:\n";
                    if (shared_sys) {
                        r.prompt_tokens = build_chat_prompt_of_length(
                            tok, sys_rubric, uniq, filler, prompt_toks, reasoning);
                    } else {
                        std::string uniq_sys = "Unique Analyst Persona #" + std::to_string(5000 + i * 97) +
                                               ": inspect independent batch payload " + std::to_string(i) + ".";
                        r.prompt_tokens = build_chat_prompt_of_length(
                            tok, uniq_sys, uniq, filler, prompt_toks, reasoning);
                    }
                    r.params.temperature = temperature;
                    r.params.top_p = top_p;
                    r.params.max_tokens = max_tokens;
                    r.params.seed = 1000ULL + static_cast<uint64_t>(i);
                    r.params.enable_dspark = enable_dspark;
                    r.params.ignore_eos = true;
                    batch.push_back(std::move(r));
                }

                engine.reset_cache();
                auto t0 = std::chrono::steady_clock::now();
                auto res = engine.generate_batch(std::move(batch));
                double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

                int64_t tot_prompt = 0, tot_cached = 0, tot_prefill = 0, tot_gen = 0;
                std::vector<double> ttfts, dec_speeds;
                for (const auto& s : res) {
                    tot_prompt += s.prompt_tokens;
                    tot_cached += s.cached_prefix_tokens;
                    tot_prefill += s.prefill_tokens;
                    tot_gen += s.generated_tokens;
                    ttfts.push_back(s.ttft_ms);
                    if (s.decode_ms > 0.0 && s.generated_tokens > 1) {
                        dec_speeds.push_back((s.generated_tokens - 1) / (s.decode_ms / 1e3));
                    }
                }
                std::sort(ttfts.begin(), ttfts.end());
                std::sort(dec_speeds.begin(), dec_speeds.end());
                double med_ttft = ttfts.empty() ? 0.0 : ttfts[ttfts.size() / 2];
                double med_dec  = dec_speeds.empty() ? 0.0 : dec_speeds[dec_speeds.size() / 2];
                double cache_pct = (tot_prompt > 0) ? (100.0 * double(tot_cached) / double(tot_prompt)) : 0.0;
                double agg_out_tps = double(tot_gen) / wall_s;
                double eff_in_tps  = double(tot_prompt) / wall_s;
                double agg_tot_tps = double(tot_prompt + tot_gen) / wall_s;

                std::printf(
                    "  B=%2d | wall=%6.2fs | in=%7lld (cached %4.1f%%) | out=%5lld | "
                    "medTTFT=%6.0fms | userDec=%5.1f | OUT=%7.1f tok/s | EFF_IN=%8.1f | TOT=%8.1f tok/s\n",
                    B, wall_s,
                    static_cast<long long>(tot_prompt), cache_pct,
                    static_cast<long long>(tot_gen),
                    med_ttft, med_dec, agg_out_tps, eff_in_tps, agg_tot_tps);
                std::fflush(stdout);
            }
        };

        run_regime("REGIME A: COLD INDEPENDENT BULK PROMPTS (~1024 in / 256 out each)", false, 1024);
        run_regime("REGIME B: SHARED 2K-SYSTEM-PROMPT BULK API (~2560 in / 256 out each)", true, 2560);
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
