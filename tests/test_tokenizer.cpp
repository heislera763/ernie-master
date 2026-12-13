#include "tokenizer/tokenizer.h"

#include <cstdio>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace ernie55;

int main(int argc, char** argv) {
    std::string tok_path =
        "/home/alexander/models/sglang/dealignai-ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4/tokenizer.json";
    if (argc > 1) tok_path = argv[1];

    ErnieTokenizer tok;
    tok.load(tok_path);

    // If --json-stdin is passed, read JSON test cases from stdin and output token IDs JSON for exact Python parity check!
    if (argc > 2 && std::string(argv[2]) == "--json-stdin") {
        std::string all((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        auto req = nlohmann::json::parse(all);
        nlohmann::json resp = nlohmann::json::array();
        for (const auto& tc : req) {
            std::string mode = tc.at("mode").get<std::string>();
            if (mode == "text") {
                auto ids = tok.encode_text(tc.at("text").get<std::string>(), tc.value("allow_special", false));
                std::string dec = tok.decode(ids, false);
                resp.push_back({{"ids", ids}, {"decoded", dec}});
            } else if (mode == "chat") {
                ChatRenderOptions opts;
                opts.add_generation_prompt = tc.value("add_generation_prompt", true);
                opts.continue_final_message = tc.value("continue_final_message", false);
                if (tc.contains("enable_thinking") && !tc["enable_thinking"].is_null()) {
                    opts.has_enable_thinking = true;
                    opts.enable_thinking = tc["enable_thinking"].get<bool>();
                }
                opts.reasoning_effort = tc.value("reasoning_effort", "high");
                opts.parallel_tool_calls = tc.value("parallel_tool_calls", true);
                opts.sort_keys = tc.value("sort_keys", true);
                opts.system_settings = tc.value("system_settings", "");
                nlohmann::json tools = tc.contains("tools") ? tc["tools"] : nlohmann::json::array();
                std::vector<int32_t> pfx;
                auto ids = tok.apply_chat_template(tc.at("messages"), tools, opts, &pfx);
                resp.push_back({{"ids", ids}, {"prefix_ids", pfx}});
            }
        }
        std::cout << resp.dump() << "\n";
        return 0;
    }

    // Standalone self-test for streaming parser (reasoning + literal tag + parallel tool calls + UTF-8 emoji split!)
    nlohmann::json tools = nlohmann::json::parse(R"([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"}
                    }
                }
            }
        }
    ])");

    std::vector<int32_t> stream_ids;
    auto push_text = [&](const std::string& s) {
        auto v = tok.encode_text(s, false);
        stream_ids.insert(stream_ids.end(), v.begin(), v.end());
    };
    push_text("Let me check Tokyo weather 🌤️ first.");
    stream_ids.push_back(kThinkEndTokenId); // </ernie:think>
    push_text("Sure! Note literal <ernie:think> is plain text. ");
    stream_ids.push_back(kToolCallStartTokenId); // <ernie:tool_call>
    push_text("\n<invoke name=\"get_weather\"><parameter name=\"city\">Tokyo</parameter>"
              "<parameter name=\"days\">3</parameter><parameter name=\"metric\">true</parameter></invoke>\n");
    stream_ids.push_back(kToolCallEndTokenId); // </ernie:tool_call>
    stream_ids.push_back(kImEndTokenId);       // <|ernie:im_end|>

    ErnieStreamParser parser(tok, tools, {kThinkStartTokenId});
    std::string r_cat, c_cat;
    std::vector<ParsedToolCall> tcs;
    std::string finish_reason;
    for (int32_t id : stream_ids) {
        auto d = parser.feed(id);
        r_cat += d.reasoning_content;
        c_cat += d.content;
        for (auto& tc : d.tool_calls) tcs.push_back(tc);
        if (d.finished) finish_reason = d.finish_reason;
    }
    if (r_cat != "Let me check Tokyo weather 🌤️ first.") {
        std::fprintf(stderr, "FAIL reasoning: '%s'\n", r_cat.c_str());
        return 1;
    }
    if (c_cat != "Sure! Note literal <ernie:think> is plain text. ") {
        std::fprintf(stderr, "FAIL content: '%s'\n", c_cat.c_str());
        return 1;
    }
    if (tcs.size() != 1 || tcs[0].name != "get_weather" || finish_reason != "tool_calls") {
        std::fprintf(stderr, "FAIL tool_calls: count=%zu finish=%s\n", tcs.size(), finish_reason.c_str());
        return 1;
    }
    auto args = nlohmann::json::parse(tcs[0].arguments_json);
    if (args["city"] != "Tokyo" || !args["days"].is_number_integer() || args["days"] != 3 ||
        !args["metric"].is_boolean() || args["metric"] != true) {
        std::fprintf(stderr, "FAIL coerced args: %s\n", tcs[0].arguments_json.c_str());
        return 1;
    }
    std::printf("[PASS] ErnieStreamParser self-test: reasoning + literal marker + schema-coerced tool call OK!\n");
    return 0;
}
