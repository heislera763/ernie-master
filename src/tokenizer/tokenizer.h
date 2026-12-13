#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>
#include "common/config.h"

namespace ernie55 {

struct EncodeSegment {
    std::string text;
    bool control = false;
};

struct ChatRenderOptions {
    bool add_generation_prompt = true;
    bool continue_final_message = false;
    bool has_enable_thinking = false;
    bool enable_thinking = true;
    std::string reasoning_effort = "high"; // "low" | "medium" | "high" | "off" | ""
    bool parallel_tool_calls = true;
    bool sort_keys = true;
    std::string system_settings;
    std::string agent_storage;
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct StreamDelta {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
    bool finished = false;
    std::string finish_reason; // "", "stop", "tool_calls", "length"
};

class ErnieTokenizer {
public:
    ErnieTokenizer() = default;
    ~ErnieTokenizer();

    ErnieTokenizer(const ErnieTokenizer&) = delete;
    ErnieTokenizer& operator=(const ErnieTokenizer&) = delete;

    // Load tokenizer.json directly (uses libpcre2-8 + nlohmann::json, zero Python!)
    void load(const std::string& tokenizer_json_path);

    // Encode plain text (control=false) or control/protocol text (control=true)
    std::vector<int32_t> encode_text(const std::string& text, bool allow_special = false) const;

    // Encode structured segments from render_chat (exact source-preserving protocol!)
    std::vector<int32_t> encode_segments(const std::vector<EncodeSegment>& segs) const;

    // Decode token IDs to UTF-8 string
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;

    // Decode single token ID to raw bytes (may be partial UTF-8 for multi-byte chars!)
    std::string decode_token_bytes(int32_t id, bool skip_special = false) const;

    bool is_special_token(int32_t id) const;
    bool is_eos_token(int32_t id) const { return id == 2 || id == 8; }
    int vocab_size() const { return static_cast<int>(id_to_token_.size()); }

    // Render OpenAI messages + tools JSON into exact ERNIE 5.5 Flash segments & token IDs
    std::vector<EncodeSegment> render_chat_segments(const nlohmann::json& messages,
                                                    const nlohmann::json& tools,
                                                    const ChatRenderOptions& opts,
                                                    std::vector<EncodeSegment>* out_prefix = nullptr) const;

    std::vector<int32_t> apply_chat_template(const nlohmann::json& messages,
                                             const nlohmann::json& tools,
                                             const ChatRenderOptions& opts,
                                             std::vector<int32_t>* out_prefix_ids = nullptr) const;

private:
    struct Pcre2Regex;
    std::vector<Pcre2Regex*> regexes_;

    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_bytes_;
    std::vector<bool> id_is_special_;

    // Control/added tokens sorted by descending length for exact protocol splitting
    struct AddedTok {
        std::string content;
        int32_t id;
        bool special;
    };
    std::vector<AddedTok> added_tokens_;

    // BPE merge ranks: pair_key(a + '\0' + b) -> rank (lower = merge earlier)
    std::unordered_map<std::string, int32_t> merges_;

    // ByteLevel forward/reverse tables
    std::string byte_to_unicode_[256];
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    void encode_bpe_piece(const std::string& piece_bytes, std::vector<int32_t>& out) const;
    std::vector<std::string> pretokenize(const std::string& text) const;
};

// Token-ID-aware streaming parser for ERNIE 5.5 Flash assistant outputs!
// Matches decoding_ernie.py: separates reasoning (<ernie:think>..), content, and
// <ernie:tool_call><invoke name="..."><parameter name="...">...</parameter></invoke></ernie:tool_call>
class ErnieStreamParser {
public:
    ErnieStreamParser(const ErnieTokenizer& tok,
                      const nlohmann::json& tools,
                      const std::vector<int32_t>& generation_prefix_ids);

    // Feed one newly generated token ID; returns any incremental UTF-8-safe delta to stream!
    StreamDelta feed(int32_t token_id);

    // Call at max_tokens / EOS to flush any pending UTF-8 or final tool calls
    StreamDelta finish(const std::string& reason);

    const std::string& full_reasoning() const { return reasoning_acc_; }
    const std::string& full_content() const { return content_acc_; }
    const std::vector<ParsedToolCall>& tool_calls() const { return tool_calls_; }

private:
    enum class State {
        START,
        IN_THINK,
        IN_CONTENT,
        IN_TOOL_CALL,
        DONE
    };

    const ErnieTokenizer& tok_;
    nlohmann::json tools_;
    State state_ = State::START;
    std::string utf8_pending_;
    std::string reasoning_acc_;
    std::string content_acc_;
    std::string tool_buf_;
    std::vector<ParsedToolCall> tool_calls_;
    int call_counter_ = 0;

    std::string flush_valid_utf8(std::string& buf);
    std::vector<ParsedToolCall> parse_tool_block(const std::string& block);
    nlohmann::json coerce_param_value(const std::string& tool_name,
                                      const std::string& param_name,
                                      const std::string& raw_val) const;
};

} // namespace ernie55
