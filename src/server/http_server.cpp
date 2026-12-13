#include "server/http_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

namespace ernie55 {

namespace {

std::string make_request_id(const char* prefix) {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out = prefix;
    for (int i = 0; i < 3; ++i) {
        uint64_t v = rng();
        for (int j = 0; j < 8; ++j) out.push_back(kHex[(v >> (j * 4)) & 0xFu]);
    }
    return out;
}

int64_t unix_now_sec() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_json(int fd, int status, const char* status_text, const nlohmann::json& j) {
    std::string body = j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

void send_text(int fd, int status, const char* status_text, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: text/plain; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

bool send_sse_headers(int fd) {
    static const std::string kHdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return send_str(fd, kHdr);
}

bool send_sse_json(int fd, const nlohmann::json& j) {
    std::string msg = "data: " + j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
    return send_str(fd, msg);
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

// Parse HTTP/1.1 request (supports Content-Length and Transfer-Encoding: chunked up to 64 MiB)
bool read_http_request(int fd, std::string& method, std::string& path,
                       std::string& auth_header, std::string& body) {
    auth_header.clear();
    std::string raw;
    raw.reserve(8192);
    char buf[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 256 * 1024 && hdr_end == std::string::npos) return false;
    }

    std::string hdrs = raw.substr(0, hdr_end);
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        std::string ver;
        iss >> method >> path >> ver;
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path.resize(qpos);
    }

    size_t content_length = 0;
    bool chunked = false;
    bool expect_continue = false;
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        std::string line = hdrs.substr(pos, (next == std::string::npos) ? std::string::npos : (next - pos));
        pos = (next == std::string::npos) ? hdrs.size() : (next + 2);
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = to_lower_ascii(line.substr(0, colon));
        std::string val = line.substr(colon + 1);
        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
        while (!val.empty() && (val.back() == ' ' || val.back() == '\t' || val.back() == '\r')) val.pop_back();
        if (key == "content-length") {
            content_length = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
        } else if (key == "transfer-encoding" && to_lower_ascii(val).find("chunked") != std::string::npos) {
            chunked = true;
        } else if (key == "expect" && to_lower_ascii(val).find("100-continue") != std::string::npos) {
            expect_continue = true;
        } else if (key == "authorization") {
            auth_header = val;
        }
    }

    if (expect_continue) {
        send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    std::string rest = raw.substr(hdr_end + 4);
    constexpr size_t kMaxBody = 64ULL << 20;
    if (chunked) {
        std::string acc = std::move(rest);
        body.clear();
        while (true) {
            size_t crlf = acc.find("\r\n");
            while (crlf == std::string::npos) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                acc.append(buf, static_cast<size_t>(n));
                crlf = acc.find("\r\n");
            }
            size_t chunk_sz = std::strtoull(acc.substr(0, crlf).c_str(), nullptr, 16);
            acc.erase(0, crlf + 2);
            if (chunk_sz == 0) break;
            if (body.size() + chunk_sz > kMaxBody) return false;
            while (acc.size() < chunk_sz + 2) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                acc.append(buf, static_cast<size_t>(n));
            }
            body.append(acc.data(), chunk_sz);
            acc.erase(0, chunk_sz + 2);
        }
    } else {
        if (content_length > kMaxBody) return false;
        body = std::move(rest);
        body.reserve(content_length);
        while (body.size() < content_length) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            body.append(buf, static_cast<size_t>(n));
        }
        if (body.size() > content_length) body.resize(content_length);
    }
    return true;
}

float json_float(const nlohmann::json& j, const char* key, float def) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null() || !it->is_number()) return def;
    return it->get<float>();
}

int json_int(const nlohmann::json& j, const char* key, int def) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null() || !it->is_number_integer()) return def;
    return it->get<int>();
}

bool json_bool(const nlohmann::json& j, const char* key, bool def) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null() || !it->is_boolean()) return def;
    return it->get<bool>();
}

std::string json_str(const nlohmann::json& j, const char* key, const std::string& def) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null() || !it->is_string()) return def;
    return it->get<std::string>();
}

bool check_bearer_auth(const std::string& auth_header, const std::string& expected_key) {
    if (expected_key.empty()) return true;
    if (auth_header.size() < 7) return false;
    std::string prefix = to_lower_ascii(auth_header.substr(0, 7));
    if (prefix != "bearer ") return false;
    std::string token = auth_header.substr(7);
    while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.erase(token.begin());
    return token == expected_key;
}

struct ActiveSpinGuard {
    Ernie55Engine& eng;
    explicit ActiveSpinGuard(Ernie55Engine& e) : eng(e) { eng.set_active_spin(true); }
    ~ActiveSpinGuard() { eng.set_active_spin(false); }
};

SamplingParams parse_sampling_params(const nlohmann::json& j, bool default_dspark) {
    SamplingParams p;
    p.enable_dspark = json_bool(j, "enable_dspark", default_dspark);
    // Match ERNIE 5.5 generation_config.json / SGLang defaults when omitted (temp=1.0, top_p=0.95)
    p.temperature = json_float(j, "temperature", 1.0f);
    p.top_p = json_float(j, "top_p", 0.95f);
    p.top_k = json_int(j, "top_k", -1);
    p.min_p = json_float(j, "min_p", 0.0f);
    p.repetition_penalty = json_float(j, "repetition_penalty", 1.0f);
    p.presence_penalty = json_float(j, "presence_penalty", 0.0f);
    p.frequency_penalty = json_float(j, "frequency_penalty", 0.0f);
    p.ignore_eos = json_bool(j, "ignore_eos", false);
    if (j.contains("max_completion_tokens") && j["max_completion_tokens"].is_number_integer()) {
        p.max_tokens = j["max_completion_tokens"].get<int>();
    } else if (j.contains("max_tokens") && j["max_tokens"].is_number_integer()) {
        p.max_tokens = j["max_tokens"].get<int>();
    } else {
        p.max_tokens = 8192;
    }
    if (p.max_tokens <= 0) p.max_tokens = 1;
    if (j.contains("seed") && j["seed"].is_number_integer()) {
        p.seed = static_cast<uint64_t>(j["seed"].get<int64_t>());
    }
    if (j.contains("stop_token_ids") && j["stop_token_ids"].is_array()) {
        for (const auto& s : j["stop_token_ids"]) {
            if (s.is_number_integer()) p.stop_token_ids.push_back(s.get<int32_t>());
        }
    }
    return p;
}

std::vector<std::string> parse_stop_strings(const nlohmann::json& j) {
    std::vector<std::string> stops;
    if (!j.contains("stop") || j["stop"].is_null()) return stops;
    if (j["stop"].is_string()) {
        std::string s = j["stop"].get<std::string>();
        if (!s.empty()) stops.push_back(std::move(s));
    } else if (j["stop"].is_array()) {
        for (const auto& el : j["stop"]) {
            if (el.is_string()) {
                std::string s = el.get<std::string>();
                if (!s.empty()) stops.push_back(std::move(s));
            }
        }
    }
    return stops;
}

} // namespace

HttpServer::HttpServer(Ernie55Engine& engine, const ErnieTokenizer& tokenizer, const ServerConfig& cfg)
    : engine_(engine), tok_(tokenizer), cfg_(cfg) {}

HttpServer::~HttpServer() { stop(); }

void HttpServer::stop() {
    running_.store(false);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

void HttpServer::run() {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        std::perror("[http] socket");
        return;
    }
    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (cfg_.host.empty() || cfg_.host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        ::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("[http] bind");
        ::close(listen_fd_);
        listen_fd_ = -1;
        return;
    }
    if (::listen(listen_fd_, 32) < 0) {
        std::perror("[http] listen");
        ::close(listen_fd_);
        listen_fd_ = -1;
        return;
    }

    running_.store(true);
    engine_.set_active_spin(false); // 0% idle CPU while waiting for HTTP requests!
    std::printf("[ernie55-volta] HTTP/1.1 + SSE server listening on http://%s:%d (model=%s, max_ctx=%d, dspark=%s, auth=%s)\n",
                cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str(),
                engine_.max_context(), cfg_.enable_dspark ? "on" : "off",
                cfg_.api_key.empty() ? "none" : "bearer");
    std::fflush(stdout);

    while (running_.load()) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cfd < 0) {
            if (!running_.load()) break;
            continue;
        }
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        std::thread([this, cfd]() {
            handle_client(cfd);
            ::close(cfd);
        }).detach();
    }
}

void HttpServer::handle_client(int client_fd) {
    std::string method, path, auth_header, body;
    if (!read_http_request(client_fd, method, path, auth_header, body)) return;

    if (method == "OPTIONS") {
        send_str(client_fd,
                 "HTTP/1.1 204 No Content\r\n"
                 "Access-Control-Allow-Origin: *\r\n"
                 "Access-Control-Allow-Headers: *\r\n"
                 "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                 "Connection: close\r\n\r\n");
        return;
    }

    if (path.rfind("/v1/", 0) == 0 && !check_bearer_auth(auth_header, cfg_.api_key)) {
        send_json(client_fd, 401, "Unauthorized",
                  {{"error", {{"message", "Invalid API key"}, {"type", "authentication_error"}}}});
        return;
    }

    if (method == "GET" && (path == "/health" || path == "/healthz")) {
        handle_health(client_fd);
    } else if (method == "GET" && path == "/v1/models") {
        handle_models(client_fd);
    } else if (method == "GET" && path == "/metrics") {
        handle_metrics(client_fd);
    } else if (method == "POST" && path == "/v1/reset_cache") {
        handle_reset_cache(client_fd);
    } else if (method == "POST" && path == "/v1/chat/completions") {
        try {
            handle_chat_completions(client_fd, body);
        } catch (const std::exception& e) {
            send_json(client_fd, 400, "Bad Request", {{"error", {{"message", e.what()}}}});
        }
    } else if (method == "POST" && path == "/v1/completions") {
        try {
            handle_completions(client_fd, body);
        } catch (const std::exception& e) {
            send_json(client_fd, 400, "Bad Request", {{"error", {{"message", e.what()}}}});
        }
    } else {
        send_json(client_fd, 404, "Not Found", {{"error", {{"message", "Unknown endpoint: " + path}}}});
    }
}

void HttpServer::handle_health(int client_fd) {
    send_json(client_fd, 200, "OK", {{"status", "ok"}, {"max_context", engine_.max_context()}});
}

void HttpServer::handle_models(int client_fd) {
    nlohmann::json resp = {
        {"object", "list"},
        {"data", nlohmann::json::array({
            {
                {"id", cfg_.model_id},
                {"object", "model"},
                {"created", unix_now_sec()},
                {"owned_by", "ernie55-volta"},
                {"root", cfg_.model_id},
                {"max_model_len", engine_.max_context()}
            }
        })}
    };
    send_json(client_fd, 200, "OK", resp);
}

void HttpServer::handle_metrics(int client_fd) {
    uint64_t steps = total_spec_steps_.load();
    uint64_t acc = total_spec_accepted_.load();
    double accept_len = steps ? (1.0 + double(acc) / double(steps)) : 0.0;
    std::ostringstream oss;
    oss << "ernie55_requests_total " << total_requests_.load() << "\n"
        << "ernie55_prompt_tokens_total " << total_prompt_tokens_.load() << "\n"
        << "ernie55_cached_prefix_tokens_total " << total_cached_tokens_.load() << "\n"
        << "ernie55_generated_tokens_total " << total_gen_tokens_.load() << "\n"
        << "ernie55_dspark_spec_steps_total " << steps << "\n"
        << "ernie55_dspark_accepted_tokens_total " << acc << "\n"
        << "ernie55_dspark_mean_tokens_per_step " << accept_len << "\n";
    send_text(client_fd, 200, "OK", oss.str());
}

void HttpServer::handle_reset_cache(int client_fd) {
    std::lock_guard<std::mutex> lk(infer_mu_);
    engine_.reset_cache();
    send_json(client_fd, 200, "OK", {{"status", "cache_cleared"}});
}

void HttpServer::handle_chat_completions(int client_fd, const std::string& body) {
    nlohmann::json req;
    try {
        req = nlohmann::json::parse(body);
    } catch (const std::exception& e) {
        send_json(client_fd, 400, "Bad Request", {{"error", {{"message", std::string("Invalid JSON: ") + e.what()}}}});
        return;
    }

    if (!req.contains("messages") || !req["messages"].is_array() || req["messages"].empty()) {
        send_json(client_fd, 400, "Bad Request", {{"error", {{"message", "Missing non-empty 'messages' array"}}}});
        return;
    }

    // Parse ERNIE chat template options (null-safe for all OpenAI / Open-WebUI clients!)
    ChatRenderOptions r_opts;
    r_opts.reasoning_effort = cfg_.default_reasoning_effort;
    r_opts.parallel_tool_calls = json_bool(req, "parallel_tool_calls", true);
    if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
        r_opts.reasoning_effort = req["reasoning_effort"].get<std::string>();
    }
    if (req.contains("enable_thinking") && req["enable_thinking"].is_boolean()) {
        r_opts.has_enable_thinking = true;
        r_opts.enable_thinking = req["enable_thinking"].get<bool>();
    }
    if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
        const auto& c = req["chat_template_kwargs"];
        if (c.contains("enable_thinking") && c["enable_thinking"].is_boolean()) {
            r_opts.has_enable_thinking = true;
            r_opts.enable_thinking = c["enable_thinking"].get<bool>();
        }
        if (c.contains("reasoning_effort") && c["reasoning_effort"].is_string()) {
            r_opts.reasoning_effort = c["reasoning_effort"].get<std::string>();
        }
        if (c.contains("system_settings") && c["system_settings"].is_string()) {
            r_opts.system_settings = c["system_settings"].get<std::string>();
        }
    }

    nlohmann::json tools = (req.contains("tools") && req["tools"].is_array())
                               ? req["tools"]
                               : nlohmann::json::array();
    std::vector<int32_t> prefix_ids;
    std::vector<int32_t> prompt_ids;
    try {
        prompt_ids = tok_.apply_chat_template(req["messages"], tools, r_opts, &prefix_ids);
    } catch (const std::exception& e) {
        send_json(client_fd, 400, "Bad Request", {{"error", {{"message", std::string("Chat template error: ") + e.what()}}}});
        return;
    }

    const bool stream = json_bool(req, "stream", false);
    const bool include_usage = req.contains("stream_options") && req["stream_options"].is_object() &&
                               json_bool(req["stream_options"], "include_usage", false);
    const std::string model_name = json_str(req, "model", cfg_.model_id);
    const SamplingParams sp = parse_sampling_params(req, cfg_.enable_dspark);
    const auto stop_strings = parse_stop_strings(req);
    const std::string req_id = make_request_id("chatcmpl-");
    const int64_t created = unix_now_sec();

    std::lock_guard<std::mutex> lk(infer_mu_);
    ActiveSpinGuard spin_guard(engine_);
    total_requests_.fetch_add(1);

    ErnieStreamParser parser(tok_, tools, prefix_ids);
    std::string final_finish_reason;
    bool client_alive = true;
    int streamed_tool_idx = 0;

    if (stream) {
        if (!send_sse_headers(client_fd)) return;
        // Initial role chunk
        nlohmann::json init_chunk = {
            {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_name},
            {"choices", nlohmann::json::array({{
                {"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}
            }})}
        };
        if (!send_sse_json(client_fd, init_chunk)) return;
    }

    auto emit_delta = [&](const StreamDelta& d) -> bool {
        if (!stream) return true;
        nlohmann::json delta_obj = nlohmann::json::object();
        if (!d.reasoning_content.empty()) delta_obj["reasoning_content"] = d.reasoning_content;
        if (!d.content.empty()) delta_obj["content"] = d.content;
        if (!d.tool_calls.empty()) {
            nlohmann::json tarr = nlohmann::json::array();
            for (const auto& tc : d.tool_calls) {
                tarr.push_back({
                    {"index", streamed_tool_idx++},
                    {"id", tc.id},
                    {"type", "function"},
                    {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}}
                });
            }
            delta_obj["tool_calls"] = std::move(tarr);
        }
        if (!delta_obj.empty()) {
            nlohmann::json chunk = {
                {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_name},
                {"choices", nlohmann::json::array({{
                    {"index", 0}, {"delta", std::move(delta_obj)}, {"finish_reason", nullptr}
                }})}
            };
            if (!send_sse_json(client_fd, chunk)) {
                client_alive = false;
                return false;
            }
        }
        return true;
    };

    GenerationStats stats = engine_.generate(prompt_ids, sp, [&](int32_t tok_id) -> bool {
        StreamDelta d = parser.feed(tok_id);
        if (!emit_delta(d)) return false;
        if (d.finished) {
            final_finish_reason = d.finish_reason;
            return false;
        }
        // Check stop strings against accumulated content
        if (!stop_strings.empty() && !d.content.empty()) {
            const std::string& cur = parser.full_content();
            for (const auto& ss : stop_strings) {
                if (cur.size() >= ss.size() &&
                    cur.compare(cur.size() - ss.size(), ss.size(), ss) == 0) {
                    final_finish_reason = "stop";
                    return false;
                }
            }
        }
        return true;
    });

    if (final_finish_reason.empty()) {
        StreamDelta end_d = parser.finish(stats.finish_reason);
        if (client_alive) emit_delta(end_d);
        final_finish_reason = end_d.finish_reason;
    }

    total_prompt_tokens_.fetch_add(stats.prompt_tokens);
    total_cached_tokens_.fetch_add(stats.cached_prefix_tokens);
    total_gen_tokens_.fetch_add(stats.generated_tokens);
    total_spec_steps_.fetch_add(stats.spec_steps);
    total_spec_accepted_.fetch_add(stats.spec_accepted);
    total_spec_drafted_.fetch_add(stats.spec_drafted);

    nlohmann::json usage = {
        {"prompt_tokens", stats.prompt_tokens},
        {"completion_tokens", stats.generated_tokens},
        {"total_tokens", stats.prompt_tokens + stats.generated_tokens},
        {"prompt_tokens_details", {{"cached_tokens", stats.cached_prefix_tokens}}}
    };

    if (stream) {
        if (client_alive) {
            nlohmann::json fin_chunk = {
                {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_name},
                {"choices", nlohmann::json::array({{
                    {"index", 0}, {"delta", nlohmann::json::object()}, {"finish_reason", final_finish_reason}
                }})}
            };
            send_sse_json(client_fd, fin_chunk);
            if (include_usage) {
                nlohmann::json u_chunk = {
                    {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_name},
                    {"choices", nlohmann::json::array()},
                    {"usage", usage}
                };
                send_sse_json(client_fd, u_chunk);
            }
            send_str(client_fd, "data: [DONE]\n\n");
        }
        return;
    }

    // Non-streaming JSON response
    nlohmann::json msg = {
        {"role", "assistant"},
        {"content", parser.full_content()}
    };
    if (!parser.full_reasoning().empty()) {
        msg["reasoning_content"] = parser.full_reasoning();
    }
    if (!parser.tool_calls().empty()) {
        nlohmann::json tarr = nlohmann::json::array();
        for (const auto& tc : parser.tool_calls()) {
            tarr.push_back({
                {"id", tc.id},
                {"type", "function"},
                {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}}
            });
        }
        msg["tool_calls"] = std::move(tarr);
    }

    double pf_tps = (stats.prefill_ms > 0.0) ? (stats.prefill_tokens / (stats.prefill_ms / 1e3)) : 0.0;
    double dec_tps = (stats.decode_ms > 0.0 && stats.generated_tokens > 1)
                         ? ((stats.generated_tokens - 1) / (stats.decode_ms / 1e3))
                         : 0.0;
    double acc_tps = (stats.spec_steps > 0) ? (1.0 + double(stats.spec_accepted) / stats.spec_steps) : 1.0;

    nlohmann::json resp = {
        {"id", req_id},
        {"object", "chat.completion"},
        {"created", created},
        {"model", model_name},
        {"choices", nlohmann::json::array({{
            {"index", 0},
            {"message", std::move(msg)},
            {"finish_reason", final_finish_reason}
        }})},
        {"usage", usage},
        {"timings", {
            {"prefill_ms", stats.prefill_ms},
            {"decode_ms", stats.decode_ms},
            {"prefill_tok_per_s", pf_tps},
            {"decode_tok_per_s", dec_tps},
            {"dspark_tokens_per_step", acc_tps},
            {"cached_prefix_tokens", stats.cached_prefix_tokens}
        }}
    };
    send_json(client_fd, 200, "OK", resp);
}

void HttpServer::handle_completions(int client_fd, const std::string& body) {
    nlohmann::json req;
    try {
        req = nlohmann::json::parse(body);
    } catch (const std::exception& e) {
        send_json(client_fd, 400, "Bad Request", {{"error", {{"message", std::string("Invalid JSON: ") + e.what()}}}});
        return;
    }

    std::vector<int32_t> prompt_ids;
    if (req.contains("prompt") && req["prompt"].is_string()) {
        prompt_ids = tok_.encode_text(req["prompt"].get<std::string>(), false);
        prompt_ids.insert(prompt_ids.begin(), kMaskTokenId);
    } else if (req.contains("prompt") && req["prompt"].is_array()) {
        for (const auto& x : req["prompt"]) prompt_ids.push_back(x.get<int32_t>());
    } else {
        send_json(client_fd, 400, "Bad Request", {{"error", {{"message", "Missing 'prompt' string or token-ID array"}}}});
        return;
    }

    const bool stream = json_bool(req, "stream", false);
    const std::string model_name = json_str(req, "model", cfg_.model_id);
    const SamplingParams sp = parse_sampling_params(req, cfg_.enable_dspark);
    const auto stop_strings = parse_stop_strings(req);
    const std::string req_id = make_request_id("cmpl-");
    const int64_t created = unix_now_sec();

    std::lock_guard<std::mutex> lk(infer_mu_);
    ActiveSpinGuard spin_guard(engine_);
    total_requests_.fetch_add(1);

    std::string out_text;
    std::string pending_utf8;
    std::string finish_reason;
    bool client_alive = true;

    if (stream) {
        if (!send_sse_headers(client_fd)) return;
    }

    auto flush_utf8 = [&]() -> std::string {
        size_t i = 0, n = pending_utf8.size();
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(pending_utf8[i]);
            size_t need = (c < 0x80u) ? 1 : ((c & 0xE0u) == 0xC0u ? 2 : ((c & 0xF0u) == 0xE0u ? 3 : 4));
            if (i + need > n) break;
            i += need;
        }
        std::string s = pending_utf8.substr(0, i);
        pending_utf8.erase(0, i);
        return s;
    };

    GenerationStats stats = engine_.generate(prompt_ids, sp, [&](int32_t tok_id) -> bool {
        if (!sp.ignore_eos && tok_.is_eos_token(tok_id)) {
            finish_reason = "stop";
            return false;
        }
        pending_utf8 += tok_.decode_token_bytes(tok_id, false);
        std::string ready = flush_utf8();
        if (!ready.empty()) {
            out_text += ready;
            if (stream) {
                nlohmann::json chunk = {
                    {"id", req_id}, {"object", "text_completion"}, {"created", created}, {"model", model_name},
                    {"choices", nlohmann::json::array({{
                        {"index", 0}, {"text", ready}, {"finish_reason", nullptr}
                    }})}
                };
                if (!send_sse_json(client_fd, chunk)) {
                    client_alive = false;
                    return false;
                }
            }
            for (const auto& ss : stop_strings) {
                if (out_text.size() >= ss.size() &&
                    out_text.compare(out_text.size() - ss.size(), ss.size(), ss) == 0) {
                    finish_reason = "stop";
                    return false;
                }
            }
        }
        return true;
    });

    if (finish_reason.empty()) finish_reason = stats.finish_reason;
    if (!pending_utf8.empty()) out_text += pending_utf8;

    total_prompt_tokens_.fetch_add(stats.prompt_tokens);
    total_cached_tokens_.fetch_add(stats.cached_prefix_tokens);
    total_gen_tokens_.fetch_add(stats.generated_tokens);
    total_spec_steps_.fetch_add(stats.spec_steps);
    total_spec_accepted_.fetch_add(stats.spec_accepted);
    total_spec_drafted_.fetch_add(stats.spec_drafted);

    if (stream) {
        if (client_alive) {
            nlohmann::json fin = {
                {"id", req_id}, {"object", "text_completion"}, {"created", created}, {"model", model_name},
                {"choices", nlohmann::json::array({{
                    {"index", 0}, {"text", ""}, {"finish_reason", finish_reason}
                }})}
            };
            send_sse_json(client_fd, fin);
            send_str(client_fd, "data: [DONE]\n\n");
        }
        return;
    }

    double pf_tps = (stats.prefill_ms > 0.0) ? (stats.prefill_tokens / (stats.prefill_ms / 1e3)) : 0.0;
    double dec_tps = (stats.decode_ms > 0.0 && stats.generated_tokens > 1)
                         ? ((stats.generated_tokens - 1) / (stats.decode_ms / 1e3))
                         : 0.0;
    double acc_tps = (stats.spec_steps > 0) ? (1.0 + double(stats.spec_accepted) / stats.spec_steps) : 1.0;

    nlohmann::json resp = {
        {"id", req_id},
        {"object", "text_completion"},
        {"created", created},
        {"model", model_name},
        {"choices", nlohmann::json::array({{
            {"index", 0}, {"text", out_text}, {"finish_reason", finish_reason}
        }})},
        {"usage", {
            {"prompt_tokens", stats.prompt_tokens},
            {"completion_tokens", stats.generated_tokens},
            {"total_tokens", stats.prompt_tokens + stats.generated_tokens},
            {"prompt_tokens_details", {{"cached_tokens", stats.cached_prefix_tokens}}}
        }},
        {"timings", {
            {"prefill_ms", stats.prefill_ms},
            {"decode_ms", stats.decode_ms},
            {"prefill_tok_per_s", pf_tps},
            {"decode_tok_per_s", dec_tps},
            {"dspark_tokens_per_step", acc_tps},
            {"cached_prefix_tokens", stats.cached_prefix_tokens}
        }}
    };
    send_json(client_fd, 200, "OK", resp);
}

} // namespace ernie55
