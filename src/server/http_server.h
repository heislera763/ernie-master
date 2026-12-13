#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include "model/ernie55_model.h"
#include "tokenizer/tokenizer.h"

namespace ernie55 {

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 9000;
    std::string model_id = "ernie-5.5-flash-nvfp4";
    std::string api_key; // empty => no auth required; non-empty => require Authorization: Bearer <api_key> on /v1/*
    bool enable_dspark = true;
    std::string default_reasoning_effort = "high";
};

class HttpServer {
public:
    HttpServer(Ernie55Engine& engine, const ErnieTokenizer& tokenizer, const ServerConfig& cfg);
    ~HttpServer();

    // Blocking serve loop until stop() is called (e.g. from SIGINT/SIGTERM handler)
    void run();
    void stop();

private:
    Ernie55Engine& engine_;
    const ErnieTokenizer& tok_;
    ServerConfig cfg_;

    int listen_fd_ = -1;
    std::atomic<bool> running_{false};

    // Cumulative metrics (lock-free; concurrent batching has ZERO serialization mutex!)
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_cached_tokens_{0};
    std::atomic<uint64_t> total_gen_tokens_{0};
    std::atomic<uint64_t> total_spec_steps_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
    std::atomic<uint64_t> total_spec_drafted_{0};

    void handle_client(int client_fd);
    bool handle_chat_completions(int client_fd, const std::string& body, bool keep_alive);
    bool handle_completions(int client_fd, const std::string& body, bool keep_alive);
    bool handle_models(int client_fd, bool keep_alive);
    bool handle_health(int client_fd, bool keep_alive);
    bool handle_metrics(int client_fd, bool keep_alive);
    bool handle_reset_cache(int client_fd, bool keep_alive);
};

} // namespace ernie55
