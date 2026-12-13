#include "tokenizer/tokenizer.h"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>

namespace ernie55 {

namespace {

// UTF-8 encode one Unicode codepoint
std::string utf8_encode_cp(uint32_t cp) {
    std::string out;
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

// Escape regex metacharacters for literal PCRE2 alternation
std::string pcre2_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        if (std::strchr("\\^$.|?*+()[]{}", c) != nullptr) out.push_back('\\');
        out.push_back(static_cast<char>(c));
    }
    return out;
}

// Python json.dumps(..., ensure_ascii=False, sort_keys=...) equivalent!
// Note: Python's default separators are (", ", ": "), whereas nlohmann::json::dump() uses (",", ":").
// Exact space matching is critical for 100% token-for-token chat template parity!
std::string py_json_dumps(const nlohmann::json& val, bool sort_keys) {
    if (val.is_null()) return "null";
    if (val.is_boolean()) return val.get<bool>() ? "true" : "false";
    if (val.is_number_integer()) return std::to_string(val.get<int64_t>());
    if (val.is_number_unsigned()) return std::to_string(val.get<uint64_t>());
    if (val.is_number_float()) {
        double d = val.get<double>();
        if (std::isnan(d)) return "NaN";
        if (std::isinf(d)) return (d > 0) ? "Infinity" : "-Infinity";
        std::string s = val.dump();
        return s;
    }
    if (val.is_string()) {
        return val.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    }
    if (val.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < val.size(); ++i) {
            if (i > 0) out += ", ";
            out += py_json_dumps(val[i], sort_keys);
        }
        out += "]";
        return out;
    }
    if (val.is_object()) {
        // nlohmann::json uses std::map internally -> keys are already lexicographically sorted!
        std::string out = "{";
        bool first = true;
        for (auto it = val.begin(); it != val.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += nlohmann::json(it.key()).dump(-1, ' ', false);
            out += ": ";
            out += py_json_dumps(it.value(), sort_keys);
        }
        out += "}";
        return out;
    }
    return val.dump();
}

std::string segments_to_text(const std::vector<EncodeSegment>& segs) {
    std::string out;
    for (const auto& s : segs) out += s.text;
    return out;
}

std::vector<EncodeSegment> compact_segments(const std::vector<EncodeSegment>& segs) {
    std::vector<EncodeSegment> out;
    for (const auto& s : segs) {
        if (s.text.empty()) continue;
        if (!out.empty() && out.back().control == s.control) {
            out.back().text += s.text;
        } else {
            out.push_back(s);
        }
    }
    return out;
}

std::vector<EncodeSegment> slice_segments(const std::vector<EncodeSegment>& segs,
                                          size_t start, size_t end) {
    std::vector<EncodeSegment> out;
    size_t offset = 0;
    for (const auto& s : segs) {
        size_t stop = offset + s.text.size();
        if (stop > start && offset < end) {
            size_t lo = (start > offset) ? (start - offset) : 0;
            size_t hi = std::min(s.text.size(), end - offset);
            if (hi > lo) {
                out.push_back({s.text.substr(lo, hi - lo), s.control});
            }
        }
        offset = stop;
        if (offset >= end) break;
    }
    return out;
}

std::vector<EncodeSegment> strip_newlines_segments(const std::vector<EncodeSegment>& segs) {
    std::string text = segments_to_text(segs);
    size_t l = 0;
    while (l < text.size() && text[l] == '\n') ++l;
    size_t r = text.size();
    while (r > l && text[r - 1] == '\n') --r;
    return slice_segments(segs, l, r);
}

bool is_whitespace_only(const std::string& s) {
    for (unsigned char c : s) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') {
            return false;
        }
    }
    return true;
}

std::string random_call_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static constexpr char kHex[] = "0123456789abcdef";
    std::string id = "call_";
    id.reserve(5 + 24);
    for (int i = 0; i < 3; ++i) {
        uint64_t v = rng();
        for (int j = 0; j < 8; ++j) {
            id.push_back(kHex[(v >> (j * 4)) & 0xFu]);
        }
    }
    return id;
}

} // namespace

// ============================================================================
// PCRE2 Wrapper (UTF-8 + Unicode UCP + JIT!)
// ============================================================================
struct ErnieTokenizer::Pcre2Regex {
    pcre2_code* code = nullptr;

    explicit Pcre2Regex(const std::string& pattern) {
        int errcode = 0;
        PCRE2_SIZE erroff = 0;
        code = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.c_str()),
                             pattern.size(),
                             PCRE2_UTF | PCRE2_UCP | PCRE2_NO_AUTO_CAPTURE,
                             &errcode, &erroff, nullptr);
        if (!code) {
            PCRE2_UCHAR errbuf[256];
            pcre2_get_error_message(errcode, errbuf, sizeof(errbuf));
            std::fprintf(stderr, "[tokenizer] PCRE2 compile failed at %zu (%s) for pattern: %s\n",
                         static_cast<size_t>(erroff), reinterpret_cast<const char*>(errbuf), pattern.c_str());
            std::abort();
        }
        pcre2_jit_compile(code, PCRE2_JIT_COMPLETE);
    }

    ~Pcre2Regex() {
        if (code) pcre2_code_free(code);
    }

    // Isolated split matching HuggingFace tokenizers Split(behavior=Isolated, invert=false)
    void split_isolated(const std::string& s, std::vector<std::string>& out) const {
        if (s.empty()) return;
        pcre2_match_data* md = pcre2_match_data_create_from_pattern(code, nullptr);
        const size_t len = s.size();
        size_t cursor = 0;
        size_t search_pos = 0;
        while (search_pos <= len) {
            int rc = pcre2_match(code, reinterpret_cast<PCRE2_SPTR>(s.data()), len,
                                 search_pos, 0, md, nullptr);
            if (rc < 0) break;
            PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
            size_t m_start = ov[0];
            size_t m_end = ov[1];
            if (m_start > cursor) {
                out.emplace_back(s.data() + cursor, m_start - cursor);
            }
            if (m_end > m_start) {
                out.emplace_back(s.data() + m_start, m_end - m_start);
                cursor = m_end;
                search_pos = m_end;
            } else {
                // Zero-length match: advance by 1 UTF-8 codepoint to avoid infinite loop
                if (m_end >= len) break;
                size_t next = m_end + 1;
                while (next < len && (static_cast<unsigned char>(s[next]) & 0xC0u) == 0x80u) ++next;
                search_pos = next;
            }
        }
        if (cursor < len) {
            out.emplace_back(s.data() + cursor, len - cursor);
        }
        pcre2_match_data_free(md);
    }
};

ErnieTokenizer::~ErnieTokenizer() {
    for (auto* r : regexes_) delete r;
    regexes_.clear();
}

void ErnieTokenizer::load(const std::string& tokenizer_json_path) {
    // Clean any prior state
    for (auto* r : regexes_) delete r;
    regexes_.clear();
    vocab_.clear();
    id_to_token_.clear();
    id_to_bytes_.clear();
    id_is_special_.clear();
    added_tokens_.clear();
    merges_.clear();
    unicode_to_byte_.clear();

    // 1. Build standard GPT-2 ByteLevel byte <-> Unicode UTF-8 tables
    std::vector<bool> direct(256, false);
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (extra_cp++);
        byte_to_unicode_[b] = utf8_encode_cp(cp);
        unicode_to_byte_[byte_to_unicode_[b]] = static_cast<uint8_t>(b);
    }

    // 2. Parse tokenizer.json
    std::ifstream ifs(tokenizer_json_path);
    if (!ifs) {
        throw std::runtime_error("Failed to open tokenizer.json: " + tokenizer_json_path);
    }
    nlohmann::json tj = nlohmann::json::parse(ifs);

    // 3. Load vocab
    const auto& jvocab = tj.at("model").at("vocab");
    int max_id = -1;
    for (auto it = jvocab.begin(); it != jvocab.end(); ++it) {
        int id = it.value().get<int>();
        if (id > max_id) max_id = id;
    }
    const auto& jadded = tj.at("added_tokens");
    for (const auto& at : jadded) {
        int id = at.at("id").get<int>();
        if (id > max_id) max_id = id;
    }

    const size_t vsz = static_cast<size_t>(max_id + 1);
    id_to_token_.resize(vsz);
    id_to_bytes_.resize(vsz);
    id_is_special_.assign(vsz, false);
    vocab_.reserve(vsz * 2);

    auto bytelevel_decode_token = [&](const std::string& tok) -> std::string {
        std::string raw;
        raw.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = static_cast<unsigned char>(tok[i]);
            size_t clen = 1;
            if ((c & 0xE0u) == 0xC0u) clen = 2;
            else if ((c & 0xF0u) == 0xE0u) clen = 3;
            else if ((c & 0xF8u) == 0xF0u) clen = 4;
            if (i + clen > tok.size()) clen = tok.size() - i;
            std::string ch = tok.substr(i, clen);
            auto it = unicode_to_byte_.find(ch);
            if (it != unicode_to_byte_.end()) {
                raw.push_back(static_cast<char>(it->second));
            } else {
                raw += ch;
            }
            i += clen;
        }
        return raw;
    };

    for (auto it = jvocab.begin(); it != jvocab.end(); ++it) {
        const std::string& tok = it.key();
        int32_t id = it.value().get<int32_t>();
        vocab_[tok] = id;
        id_to_token_[id] = tok;
        id_to_bytes_[id] = bytelevel_decode_token(tok);
    }

    // 4. Added tokens (1,216 literal tokens; override id_to_bytes_ with literal content!)
    added_tokens_.reserve(jadded.size());
    for (const auto& at : jadded) {
        int32_t id = at.at("id").get<int32_t>();
        std::string content = at.at("content").get<std::string>();
        bool special = at.value("special", false);
        added_tokens_.push_back({content, id, special});
        id_to_token_[id] = content;
        id_to_bytes_[id] = content;
        id_is_special_[id] = special;
    }
    // Sort descending by length so leftmost-longest alternation matches Python's pattern!
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedTok& a, const AddedTok& b) {
                  if (a.content.size() != b.content.size()) return a.content.size() > b.content.size();
                  return a.id < b.id;
              });

    // 5. Load BPE merge ranks (supports both ["a", "b"] array and "a b" string format!)
    const auto& jmerges = tj.at("model").at("merges");
    merges_.reserve(jmerges.size() * 2);
    int32_t rank = 0;
    for (const auto& m : jmerges) {
        std::string a, b;
        if (m.is_array() && m.size() == 2) {
            a = m[0].get<std::string>();
            b = m[1].get<std::string>();
        } else if (m.is_string()) {
            const std::string s = m.get<std::string>();
            size_t sp = s.find(' ');
            if (sp == std::string::npos) continue;
            a = s.substr(0, sp);
            b = s.substr(sp + 1);
        }
        std::string key;
        key.reserve(a.size() + 1 + b.size());
        key += a;
        key.push_back('\0');
        key += b;
        merges_.emplace(std::move(key), rank++);
    }

    // 6. Compile pretokenizer sequence regexes + added-token alternation (last entry in regexes_!)
    const auto& pre = tj.at("pre_tokenizer").at("pretokenizers");
    for (const auto& p : pre) {
        std::string type = p.at("type").get<std::string>();
        if (type == "Digits") {
            bool indiv = p.value("individual_digits", false);
            regexes_.push_back(new Pcre2Regex(indiv ? "\\p{Nd}" : "\\p{Nd}+"));
        } else if (type == "Split") {
            std::string pat = p.at("pattern").at("Regex").get<std::string>();
            // Oniguruma/Rust fancy-regex treats `\p{Nd}{3}+` as `(?: \p{Nd}{3})+` (1+ groups of 3),
            // whereas PCRE2 parses `{3}+` as a possessive quantifier for exactly 3!
            const std::string kOnig = "\\p{Nd}{3}+";
            size_t pos = pat.find(kOnig);
            while (pos != std::string::npos) {
                pat.replace(pos, kOnig.size(), "(?:\\p{Nd}{3})+");
                pos = pat.find(kOnig, pos + 14);
            }
            regexes_.push_back(new Pcre2Regex(pat));
        }
        // ByteLevel is handled directly in encode_bpe_piece!
    }

    // Build compiled PCRE2 alternation for all added_tokens (exact match with tokenization_ernie.py:71)
    if (!added_tokens_.empty()) {
        std::string alt;
        alt.reserve(added_tokens_.size() * 24);
        for (size_t i = 0; i < added_tokens_.size(); ++i) {
            if (i > 0) alt.push_back('|');
            alt += pcre2_escape(added_tokens_[i].content);
        }
        regexes_.push_back(new Pcre2Regex(alt));
    } else {
        regexes_.push_back(nullptr);
    }

    std::printf("[tokenizer] Loaded ERNIE 5.5 tokenizer: vocab=%zu | merges=%zu | added=%zu | pre_stages=%zu\n",
                id_to_token_.size(), merges_.size(), added_tokens_.size(), regexes_.size() - 1);
}

bool ErnieTokenizer::is_special_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_is_special_.size()) return false;
    return id_is_special_[id];
}

std::vector<std::string> ErnieTokenizer::pretokenize(const std::string& text) const {
    if (text.empty()) return {};
    std::vector<std::string> cur;
    cur.push_back(text);
    std::vector<std::string> next;
    const size_t num_pre = regexes_.size() - 1; // last entry is added_tokens_ regex!
    for (size_t st = 0; st < num_pre; ++st) {
        next.clear();
        next.reserve(cur.size() * 2);
        for (const auto& piece : cur) {
            regexes_[st]->split_isolated(piece, next);
        }
        cur.swap(next);
    }
    return cur;
}

void ErnieTokenizer::encode_bpe_piece(const std::string& piece_bytes, std::vector<int32_t>& out) const {
    if (piece_bytes.empty()) return;

    // 1. ByteLevel map every raw byte -> initial BPE symbol list
    std::vector<std::string> word;
    word.reserve(piece_bytes.size());
    for (unsigned char b : piece_bytes) {
        word.push_back(byte_to_unicode_[b]);
    }

    // Fast path: single-byte token
    if (word.size() == 1) {
        auto it = vocab_.find(word[0]);
        out.push_back((it != vocab_.end()) ? it->second : kPadTokenId);
        return;
    }

    // 2. Standard BPE greedy lowest-rank pair merge loop
    std::string key;
    while (word.size() > 1) {
        int32_t best_rank = INT_MAX;
        size_t best_pos = 0;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            key.clear();
            key += word[i];
            key.push_back('\0');
            key += word[i + 1];
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }
        if (best_rank == INT_MAX) break;

        // Merge ALL non-overlapping occurrences of the winning pair (a, b) left-to-right!
        const std::string a = word[best_pos];
        const std::string b = word[best_pos + 1];
        const std::string merged = a + b;
        size_t w_dst = 0;
        size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == a && word[i + 1] == b) {
                word[w_dst++] = merged;
                i += 2;
            } else {
                if (w_dst != i) word[w_dst] = std::move(word[i]);
                ++w_dst;
                ++i;
            }
        }
        word.resize(w_dst);
    }

    // 3. Map final BPE symbols to vocab IDs (with single-byte fallback if needed)
    for (const auto& sym : word) {
        auto it = vocab_.find(sym);
        if (it != vocab_.end()) {
            out.push_back(it->second);
        } else {
            // Byte fallback: emit individual byte tokens
            for (unsigned char b : sym) {
                auto bit = vocab_.find(byte_to_unicode_[b]);
                out.push_back((bit != vocab_.end()) ? bit->second : kPadTokenId);
            }
        }
    }
}

std::vector<int32_t> ErnieTokenizer::encode_segments(const std::vector<EncodeSegment>& segs) const {
    // Matches tokenization_ernie.py:encode_segments() bit-for-bit!
    // Adjacent ordinary text is joined across segment boundaries; ONLY matched added_tokens
    // inside `control == true` segments flush the ordinary buffer and emit their control ID.
    std::vector<int32_t> ids;
    std::string ordinary_buf;

    // Fast map for matched added token -> id
    std::unordered_map<std::string, int32_t> added_map;
    added_map.reserve(added_tokens_.size() * 2);
    for (const auto& at : added_tokens_) added_map[at.content] = at.id;

    auto flush_ordinary = [&]() {
        if (ordinary_buf.empty()) return;
        auto pieces = pretokenize(ordinary_buf);
        for (const auto& piece : pieces) {
            encode_bpe_piece(piece, ids);
        }
        ordinary_buf.clear();
    };

    const Pcre2Regex* added_re = regexes_.empty() ? nullptr : regexes_.back();
    pcre2_match_data* md = added_re ? pcre2_match_data_create_from_pattern(added_re->code, nullptr) : nullptr;

    for (const auto& seg : segs) {
        if (seg.text.empty()) continue;
        if (!seg.control || !added_re) {
            ordinary_buf += seg.text;
            continue;
        }
        // Scan control segment for literal added_tokens (leftmost-longest via sorted alternation!)
        const size_t len = seg.text.size();
        size_t cursor = 0;
        while (cursor < len) {
            int rc = pcre2_match(added_re->code, reinterpret_cast<PCRE2_SPTR>(seg.text.data()),
                                 len, cursor, 0, md, nullptr);
            if (rc < 0) {
                ordinary_buf.append(seg.text.data() + cursor, len - cursor);
                break;
            }
            PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
            size_t m_start = ov[0];
            size_t m_end = ov[1];
            if (m_start > cursor) {
                ordinary_buf.append(seg.text.data() + cursor, m_start - cursor);
            }
            flush_ordinary();
            std::string matched(seg.text.data() + m_start, m_end - m_start);
            ids.push_back(added_map.at(matched));
            cursor = m_end;
        }
    }
    flush_ordinary();
    if (md) pcre2_match_data_free(md);
    return ids;
}

std::vector<int32_t> ErnieTokenizer::encode_text(const std::string& text, bool allow_special) const {
    return encode_segments({{text, allow_special}});
}

std::string ErnieTokenizer::decode_token_bytes(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return {};
    if (skip_special && id_is_special_[id]) return {};
    return id_to_bytes_[id];
}

std::string ErnieTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) continue;
        if (skip_special_tokens && id_is_special_[id]) continue;
        out += id_to_bytes_[id];
    }
    return out;
}

// ============================================================================
// Exact ERNIE 5.5 Flash Chat Renderer (matches encoding_ernie.py bit-for-bit!)
// ============================================================================
std::vector<EncodeSegment> ErnieTokenizer::render_chat_segments(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatRenderOptions& opts,
    std::vector<EncodeSegment>* out_prefix) const {

    if (!messages.is_array() || messages.empty()) {
        throw std::runtime_error("messages must be a non-empty array");
    }

    const bool has_tools = tools.is_array() && !tools.empty();
    const bool thinking_off = (opts.has_enable_thinking && !opts.enable_thinking) ||
                              (opts.reasoning_effort == "off") ||
                              (opts.reasoning_effort == "none");
    std::string effort = opts.reasoning_effort.empty() ? "high" : opts.reasoning_effort;
    if (effort != "low" && effort != "medium" && effort != "high") effort = "high";

    auto ctrl = [](const std::string& t) -> EncodeSegment { return {t, true}; };
    auto txt  = [](const std::string& t) -> EncodeSegment { return {t, false}; };

    int img_cnt = 0, vid_cnt = 0, aud_cnt = 0;
    auto render_content = [&](const nlohmann::json& content, const std::string& role,
                              bool has_reasoning) -> std::vector<EncodeSegment> {
        if (content.is_string()) return {txt(content.get<std::string>())};
        if (!content.is_array()) return {};
        std::vector<EncodeSegment> res;
        for (const auto& item : content) {
            if (!item.is_object()) continue;
            std::string kind = item.value("type", "");
            if (kind == "text") {
                if (item.contains("text")) {
                    res.push_back(txt(item["text"].is_null() ? "None" : item["text"].get<std::string>()));
                } else {
                    res.push_back(txt(""));
                }
            } else if (kind == "image_url" || kind == "video_url" || kind == "audio_url") {
                std::string media = kind.substr(0, kind.size() - 4);
                int cnt = (media == "image") ? (++img_cnt) : (media == "video" ? (++vid_cnt) : (++aud_cnt));
                std::string ph = "<" + media + "_start><|" + media + "@placeholder|><" + media + "_end>";
                std::string pfx;
                if (media == "image") {
                    pfx = (role == "assistant" && has_reasoning) ? " " : (" Picture " + std::to_string(cnt) + ":");
                } else if (media == "video") {
                    pfx = " Video " + std::to_string(cnt) + ":";
                } else if (role == "user") {
                    pfx = " Audio " + std::to_string(cnt) + ":";
                } else if (role == "assistant") {
                    pfx = " ";
                } else {
                    continue;
                }
                res.push_back(ctrl(pfx + ph));
            }
        }
        return res;
    };

    auto render_assistant = [&](const nlohmann::json& msg,
                                std::vector<EncodeSegment> content) -> std::vector<EncodeSegment> {
        std::vector<EncodeSegment> reasoning_segs;
        bool explicit_reasoning = false;
        if (msg.contains("thoughts") && msg["thoughts"].is_string()) {
            reasoning_segs.push_back(txt(msg["thoughts"].get<std::string>()));
            explicit_reasoning = true;
        } else if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
            reasoning_segs.push_back(txt(msg["reasoning_content"].get<std::string>()));
            explicit_reasoning = true;
        }
        if (!explicit_reasoning) {
            std::string text = segments_to_text(content);
            const std::string kThink = "<ernie:think>";
            const std::string kThinkEnd = "</ernie:think>";
            size_t first = text.find(kThinkEnd);
            if (first != std::string::npos) {
                size_t start = text.rfind(kThink, first);
                size_t r_beg = (start != std::string::npos) ? (start + kThink.size()) : 0;
                reasoning_segs = slice_segments(content, r_beg, first);
                size_t last_end = text.rfind(kThinkEnd);
                content = slice_segments(content, last_end + kThinkEnd.size(), text.size());
            }
        }
        std::vector<EncodeSegment> out;
        out.push_back(ctrl("<|ernie:im_start|>assistant\n"));
        out.push_back(ctrl("<ernie:think>"));
        if (!thinking_off && !is_whitespace_only(segments_to_text(reasoning_segs))) {
            out.insert(out.end(), reasoning_segs.begin(), reasoning_segs.end());
        }
        out.push_back(ctrl("</ernie:think>"));
        out.insert(out.end(), content.begin(), content.end());

        if (msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty()) {
            out.push_back(ctrl("<ernie:tool_call>\n"));
            for (const auto& call : msg["tool_calls"]) {
                const auto& fn = (call.contains("function") && call["function"].is_object())
                                     ? call["function"]
                                     : call;
                out.push_back(ctrl("<invoke name=\""));
                out.push_back(txt(fn.at("name").get<std::string>()));
                out.push_back(ctrl("\">"));
                nlohmann::json args = fn.contains("arguments") ? fn["arguments"] : nlohmann::json::object();
                if (args.is_string()) {
                    std::string astr = args.get<std::string>();
                    if (is_whitespace_only(astr)) {
                        args = nlohmann::json::object();
                    } else {
                        args = nlohmann::json::parse(astr);
                    }
                }
                if (args.is_object()) {
                    for (auto it = args.begin(); it != args.end(); ++it) {
                        out.push_back(ctrl("<parameter name=\""));
                        out.push_back(txt(it.key()));
                        out.push_back(ctrl("\">"));
                        if (it.value().is_string()) {
                            out.push_back(txt(it.value().get<std::string>()));
                        } else {
                            out.push_back(txt(py_json_dumps(it.value(), opts.sort_keys)));
                        }
                        out.push_back(ctrl("</parameter>"));
                    }
                }
                out.push_back(ctrl("</invoke>\n"));
            }
            out.push_back(ctrl("</ernie:tool_call>"));
        }
        out.push_back(ctrl("<|ernie:im_end|>\n"));
        return out;
    };

    auto render_messages = [&](const nlohmann::json& msgs) -> std::vector<EncodeSegment> {
        std::vector<EncodeSegment> out;
        for (size_t i = 0; i < msgs.size(); ++i) {
            const auto& msg = msgs[i];
            std::string role = msg.at("role").get<std::string>();
            auto content = render_content(msg.contains("content") ? msg["content"] : nlohmann::json(),
                                          role, msg.contains("reasoning_content"));
            if (role == "user" || (role == "system" && i > 0)) {
                out.push_back(ctrl("<|ernie:im_start|>" + role + "\n"));
                out.insert(out.end(), content.begin(), content.end());
                out.push_back(ctrl("<|ernie:im_end|>\n"));
            } else if (role == "assistant") {
                auto a = render_assistant(msg, std::move(content));
                out.insert(out.end(), a.begin(), a.end());
            } else if (role == "tool") {
                if (i == 0 || msgs[i - 1].at("role").get<std::string>() != "tool") {
                    out.push_back(ctrl("<|ernie:im_start|>tool"));
                }
                out.push_back(ctrl("\n<ernie:tool_output>"));
                out.insert(out.end(), content.begin(), content.end());
                out.push_back(ctrl("</ernie:tool_output>"));
                if (i + 1 == msgs.size() || msgs[i + 1].at("role").get<std::string>() != "tool") {
                    out.push_back(ctrl("<|ernie:im_end|>\n"));
                }
            }
        }
        return out;
    };

    // Build full conversation (normalize OpenAI "developer" role -> "system"!)
    nlohmann::json work_msgs = messages;
    for (auto& wm : work_msgs) {
        if (wm.is_object() && wm.contains("role") && wm["role"].is_string() &&
            wm["role"].get<std::string>() == "developer") {
            wm["role"] = "system";
        }
    }
    std::string continue_marker;
    if (opts.continue_final_message) {
        continue_marker = "__ERNIE_CONTINUE_MARKER_7F3A9C__";
        auto& last = work_msgs.back();
        if (last.contains("content") && last["content"].is_string()) {
            last["content"] = last["content"].get<std::string>() + continue_marker;
        }
    }

    std::vector<EncodeSegment> out;
    out.push_back(ctrl("<|ERNIE_MASK|><|ernie:im_start|>system\n"));
    const bool lead_sys = (work_msgs[0].at("role").get<std::string>() == "system");
    if (lead_sys || !opts.system_settings.empty() || !opts.agent_storage.empty()) {
        out.push_back(ctrl("<ernie:system_setting>"));
        if (!opts.system_settings.empty()) {
            out.push_back(ctrl("\n"));
            out.push_back(txt(opts.system_settings));
        }
        if (lead_sys && work_msgs[0].contains("content") &&
            (work_msgs[0]["content"].is_string() || work_msgs[0]["content"].is_array())) {
            out.push_back(ctrl("\n"));
            auto sc = render_content(work_msgs[0]["content"], "user", false);
            out.insert(out.end(), sc.begin(), sc.end());
        }
        if (!opts.agent_storage.empty()) {
            out.push_back(ctrl("\n【agent storage】记录额外的信息，包含但不限于用户画像、长期记忆内容等。\n"));
            out.push_back(txt(opts.agent_storage));
        }
        out.push_back(ctrl("\n</ernie:system_setting>\n"));
    }

    out.push_back(ctrl("<ernie:global_setting>"));
    if (!thinking_off) {
        out.push_back(ctrl("\nreasoning_effort="));
        out.push_back(txt(effort));
    }
    if (opts.parallel_tool_calls && has_tools) {
        out.push_back(ctrl("\nparallel_tool_calls=True"));
    }
    out.push_back(ctrl("\n</ernie:global_setting>"));

    if (has_tools) {
        out.push_back(ctrl("\n<ernie:tool_list>\n["));
        std::string tool_str;
        for (size_t i = 0; i < tools.size(); ++i) {
            if (i > 0) tool_str += ", ";
            tool_str += py_json_dumps(tools[i], opts.sort_keys);
        }
        out.push_back(txt(tool_str));
        out.push_back(ctrl("]\n</ernie:tool_list>"));
    }
    out.push_back(ctrl("<|ernie:im_end|>\n"));

    auto msg_segs = strip_newlines_segments(render_messages(work_msgs));
    out.insert(out.end(), msg_segs.begin(), msg_segs.end());

    std::vector<EncodeSegment> prefix;
    if (opts.add_generation_prompt && !opts.continue_final_message) {
        prefix.push_back(ctrl(thinking_off ? "<ernie:think></ernie:think>" : "<ernie:think>"));
        out.push_back(ctrl("\n<|ernie:im_start|>assistant\n"));
        out.insert(out.end(), prefix.begin(), prefix.end());
    }

    out = compact_segments(out);
    if (!continue_marker.empty()) {
        std::string full = segments_to_text(out);
        size_t pos = full.find(continue_marker);
        if (pos != std::string::npos) {
            out = compact_segments(slice_segments(out, 0, pos));
        }
    }
    if (out_prefix) *out_prefix = compact_segments(prefix);
    return out;
}

std::vector<int32_t> ErnieTokenizer::apply_chat_template(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatRenderOptions& opts,
    std::vector<int32_t>* out_prefix_ids) const {
    std::vector<EncodeSegment> prefix_segs;
    auto segs = render_chat_segments(messages, tools, opts, out_prefix_ids ? &prefix_segs : nullptr);
    if (out_prefix_ids) {
        *out_prefix_ids = encode_segments(prefix_segs);
    }
    return encode_segments(segs);
}

// ============================================================================
// Token-ID-Aware Streaming ERNIE Assistant Parser (matches decoding_ernie.py!)
// ============================================================================
ErnieStreamParser::ErnieStreamParser(const ErnieTokenizer& tok,
                                     const nlohmann::json& tools,
                                     const std::vector<int32_t>& generation_prefix_ids)
    : tok_(tok), tools_(tools) {
    // Determine initial state from generation_prefix_ids (e.g. [19] -> IN_THINK, [19,20] -> IN_CONTENT)
    state_ = State::START;
    for (int32_t id : generation_prefix_ids) {
        if (id == kThinkStartTokenId) state_ = State::IN_THINK;
        else if (id == kThinkEndTokenId) state_ = State::IN_CONTENT;
    }
    if (state_ == State::START) state_ = State::IN_CONTENT;
}

std::string ErnieStreamParser::flush_valid_utf8(std::string& buf) {
    if (buf.empty()) return {};
    // Find longest prefix of complete UTF-8 sequences
    size_t i = 0;
    const size_t n = buf.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(buf[i]);
        size_t need = 1;
        if (c < 0x80u) need = 1;
        else if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else {
            // Invalid leading byte: emit as-is so stream never stalls
            ++i;
            continue;
        }
        if (i + need > n) break; // incomplete multi-byte char at end -> wait for next token!
        i += need;
    }
    if (i == 0) return {};
    std::string out = buf.substr(0, i);
    buf.erase(0, i);
    return out;
}

nlohmann::json ErnieStreamParser::coerce_param_value(const std::string& tool_name,
                                                     const std::string& param_name,
                                                     const std::string& raw_val) const {
    // Check declared JSON schema type for (tool_name, param_name) if available
    std::string declared_type;
    if (tools_.is_array()) {
        for (const auto& t : tools_) {
            const auto& fn = (t.contains("function") && t["function"].is_object()) ? t["function"] : t;
            if (fn.value("name", "") == tool_name) {
                if (fn.contains("parameters") && fn["parameters"].is_object()) {
                    const auto& props = fn["parameters"].value("properties", nlohmann::json::object());
                    if (props.contains(param_name) && props[param_name].is_object()) {
                        if (props[param_name].contains("type") && props[param_name]["type"].is_string()) {
                            declared_type = props[param_name]["type"].get<std::string>();
                        }
                    }
                }
                break;
            }
        }
    }

    if (declared_type == "string") {
        return raw_val;
    }

    // Try JSON parse for non-string values (integer, number, boolean, array, object, null)
    try {
        auto parsed = nlohmann::json::parse(raw_val);
        if (!parsed.is_string()) {
            if (declared_type.empty() ||
                (declared_type == "integer" && parsed.is_number_integer()) ||
                (declared_type == "number" && parsed.is_number()) ||
                (declared_type == "boolean" && parsed.is_boolean()) ||
                (declared_type == "array" && parsed.is_array()) ||
                (declared_type == "object" && parsed.is_object()) ||
                (declared_type == "null" && parsed.is_null())) {
                return parsed;
            }
        }
    } catch (...) {
        // Fall through to raw string
    }
    return raw_val;
}

std::vector<ParsedToolCall> ErnieStreamParser::parse_tool_block(const std::string& block) {
    std::vector<ParsedToolCall> calls;
    size_t i = 0;
    const size_t n = block.size();

    auto skip_ws = [&]() {
        while (i < n && (block[i] == ' ' || block[i] == '\t' || block[i] == '\n' || block[i] == '\r')) ++i;
    };

    while (true) {
        skip_ws();
        if (i >= n) break;
        size_t inv = block.find("<invoke", i);
        if (inv == std::string::npos) break;
        size_t name_k = block.find("name=\"", inv);
        if (name_k == std::string::npos) break;
        size_t name_beg = name_k + 6;
        size_t name_end = block.find('"', name_beg);
        if (name_end == std::string::npos) break;
        std::string tool_name = block.substr(name_beg, name_end - name_beg);
        size_t tag_close = block.find('>', name_end);
        if (tag_close == std::string::npos) break;
        i = tag_close + 1;

        nlohmann::json args = nlohmann::json::object();
        while (true) {
            skip_ws();
            if (i >= n) break;
            if (block.compare(i, 9, "</invoke>") == 0) {
                i += 9;
                break;
            }
            if (block.compare(i, 10, "<parameter") != 0) {
                size_t close_inv = block.find("</invoke>", i);
                i = (close_inv == std::string::npos) ? n : (close_inv + 9);
                break;
            }
            size_t pk = block.find("name=\"", i);
            if (pk == std::string::npos) break;
            size_t pbeg = pk + 6;
            size_t pend = block.find('"', pbeg);
            if (pend == std::string::npos) break;
            std::string pname = block.substr(pbeg, pend - pbeg);
            size_t pclose = block.find('>', pend);
            if (pclose == std::string::npos) break;
            size_t val_beg = pclose + 1;
            size_t val_end = block.find("</parameter>", val_beg);
            if (val_end == std::string::npos) {
                args[pname] = coerce_param_value(tool_name, pname, block.substr(val_beg));
                i = n;
                break;
            }
            std::string raw_val = block.substr(val_beg, val_end - val_beg);
            args[pname] = coerce_param_value(tool_name, pname, raw_val);
            i = val_end + 12;
        }

        ParsedToolCall tc;
        tc.id = random_call_id();
        tc.name = tool_name;
        tc.arguments_json = args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        calls.push_back(std::move(tc));
    }
    return calls;
}

StreamDelta ErnieStreamParser::feed(int32_t token_id) {
    StreamDelta delta;
    if (state_ == State::DONE) return delta;

    // Real protocol control token IDs (never confused with ordinary text!)
    if (token_id == kImEndTokenId || token_id == kMaskTokenId) {
        return finish("stop");
    }
    if (token_id == kThinkStartTokenId && state_ == State::START) {
        state_ = State::IN_THINK;
        return delta;
    }
    if (token_id == kThinkEndTokenId && state_ == State::IN_THINK) {
        if (!utf8_pending_.empty()) {
            delta.reasoning_content = std::move(utf8_pending_);
            utf8_pending_.clear();
            reasoning_acc_ += delta.reasoning_content;
        }
        state_ = State::IN_CONTENT;
        return delta;
    }
    if (token_id == kToolCallStartTokenId && (state_ == State::IN_CONTENT || state_ == State::IN_THINK)) {
        if (!utf8_pending_.empty()) {
            if (state_ == State::IN_THINK) {
                delta.reasoning_content = std::move(utf8_pending_);
                reasoning_acc_ += delta.reasoning_content;
            } else {
                delta.content = std::move(utf8_pending_);
                content_acc_ += delta.content;
            }
            utf8_pending_.clear();
        }
        tool_buf_.clear();
        state_ = State::IN_TOOL_CALL;
        return delta;
    }
    if (token_id == kToolCallEndTokenId && state_ == State::IN_TOOL_CALL) {
        auto parsed = parse_tool_block(tool_buf_);
        tool_buf_.clear();
        for (auto& tc : parsed) {
            tool_calls_.push_back(tc);
            delta.tool_calls.push_back(std::move(tc));
        }
        state_ = State::IN_CONTENT;
        return delta;
    }

    // Ordinary token bytes
    std::string bytes = tok_.decode_token_bytes(token_id, /*skip_special=*/true);
    if (bytes.empty()) return delta;

    if (state_ == State::IN_TOOL_CALL) {
        tool_buf_ += bytes;
        return delta;
    }

    utf8_pending_ += bytes;
    std::string ready = flush_valid_utf8(utf8_pending_);
    if (!ready.empty()) {
        if (state_ == State::IN_THINK) {
            reasoning_acc_ += ready;
            delta.reasoning_content = std::move(ready);
        } else {
            content_acc_ += ready;
            delta.content = std::move(ready);
        }
    }
    return delta;
}

StreamDelta ErnieStreamParser::finish(const std::string& reason) {
    StreamDelta delta;
    if (state_ == State::DONE) return delta;
    if (!utf8_pending_.empty()) {
        if (state_ == State::IN_THINK) {
            reasoning_acc_ += utf8_pending_;
            delta.reasoning_content = std::move(utf8_pending_);
        } else {
            content_acc_ += utf8_pending_;
            delta.content = std::move(utf8_pending_);
        }
        utf8_pending_.clear();
    }
    if (state_ == State::IN_TOOL_CALL && !tool_buf_.empty()) {
        auto parsed = parse_tool_block(tool_buf_);
        tool_buf_.clear();
        for (auto& tc : parsed) {
            tool_calls_.push_back(tc);
            delta.tool_calls.push_back(std::move(tc));
        }
    }
    state_ = State::DONE;
    delta.finished = true;
    delta.finish_reason = (reason == "stop" && !tool_calls_.empty()) ? "tool_calls" : reason;
    return delta;
}

} // namespace ernie55
