#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/config.h"
#include "kernels/hca_attn.cuh"
#include "kernels/mla_dsa_attn.cuh"
#include "kernels/moe_nvfp4.cuh"
#include "kernels/sampler_gpu.cuh"
#include "model/kv_cache.h"
#include "runtime/runtime.h"
#include "weights/model_weights.h"

namespace ernie55 {

// Captured CUDA Graph bucket sizes for continuous batched decode (zero CPU launch overhead!)
constexpr int kNumDecodeBuckets = 9;
constexpr int kDecodeBuckets[kNumDecodeBuckets] = {1, 2, 4, 8, 16, 24, 32, 48, 64};

struct SamplingParams {
    float temperature = kLabDefaultTemperature; // 1.0 (lab recommended; <= 0 is BANNED!)
    float top_p = kLabDefaultTopP;              // 0.95 (lab recommended)
    int   top_k = -1;                           // <= 0 => disabled
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int   max_tokens = 2048;
    uint64_t seed = 0;                          // 0 => random seed
    bool  enable_dspark = true;                 // Stochastic DSpark speculative decoding (auto at B=1)
    bool  ignore_eos = false;                   // For fixed-length throughput benchmarks
    std::vector<int32_t> stop_token_ids;
};

// Enforce lab-recommended non-zero temperature everywhere (bans temperature <= 0!)
// Returns true if a banned temperature <= 0 was overridden to lab defaults.
inline bool sanitize_sampling_params(SamplingParams& p) {
    bool overridden = false;
    if (!(p.temperature >= kMinAllowedTemperature)) {
        p.temperature = kLabDefaultTemperature;
        if (p.top_p >= 1.0f || p.top_p <= 0.0f) p.top_p = kLabDefaultTopP;
        overridden = true;
    }
    if (p.top_p <= 0.0f || p.top_p > 1.0f) p.top_p = kLabDefaultTopP;
    if (p.max_tokens <= 0) p.max_tokens = 1;
    return overridden;
}

struct GenerationStats {
    int prompt_tokens = 0;
    int cached_prefix_tokens = 0;
    int prefill_tokens = 0;
    int generated_tokens = 0;
    int spec_steps = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    int decode_steps = 0;
    double queue_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double ttft_ms = 0.0;
    float effective_temperature = kLabDefaultTemperature;
    float effective_top_p = kLabDefaultTopP;
    std::string finish_reason; // "stop", "length"
};

struct BatchRequest {
    std::vector<int32_t> prompt_tokens;
    SamplingParams params;
    std::function<bool(int32_t)> on_token;
    std::function<void()> on_done; // invoked on scheduler thread right before promise fulfillment (for async SSE)
    int system_end_pos = -1; // optional hint; auto-detected from first <|ernie:im_end|> if < 0
};

// Per-GPU scratch & static CUDA-Graph buffers (allocated inside 640 MiB GpuArena)
struct EngineScratch {
    GpuArena arena;

    // Ping-pong microbatch buffers (slot 0 & slot 1 for 2x1024 overlapped prefill; slot 0 for decode)
    struct MbBufs {
        int32_t* token_ids = nullptr;     // [max_T]
        int32_t* positions = nullptr;     // [max_T]
        int32_t* slot_ids  = nullptr;     // [max_T] (-1 for padded dummy rows in decode buckets)
        __half*  residual  = nullptr;     // [max_T, 4, 4096]
        __half*  tmp_embed = nullptr;     // [max_T, 4096]
        __half*  x_norm    = nullptr;     // [max_T, 4096]
        float*   hc_post   = nullptr;     // [max_T, 4]
        float*   hc_comb   = nullptr;     // [max_T, 4, 4]
        float*   hc_mix    = nullptr;     // [max_T, 24]
        float*   hc_sq     = nullptr;     // [max_T]
        float*   hc_part   = nullptr;     // [max_T, 16, 25]

        // Shared attn / FFN workspace
        __half*  qkv_a     = nullptr;     // [max_T, 1600]
        __half*  q_a_norm  = nullptr;     // [max_T, 1024]
        __half*  wq_b_out  = nullptr;     // [max_T, 5120]
        __half*  mla_gate  = nullptr;     // [max_T, 2048]
        __half*  q_attn    = nullptr;     // [max_T, 8, 576]
        __half*  attn_o    = nullptr;     // [max_T, 8, 512]
        __half*  o_v_mla   = nullptr;     // [max_T, 8, 256]
        __half*  vha_lat   = nullptr;     // [max_T, 16, 512]
        __half*  o_lora    = nullptr;     // [max_T, 1024]
        __half*  sub_out   = nullptr;     // [max_T, 4096]
        float*   comp_buf  = nullptr;     // [max_T, 1024]

        // FFN / MoE workspace
        __half*  dense_gu  = nullptr;     // [max_T, 3584]
        __half*  dense_mid = nullptr;     // [max_T, 1792]
        __half*  fc1_sh    = nullptr;     // [max_T, 1536]
        __half*  fc1_local = nullptr;     // [max_T, 512]
        __half*  latent    = nullptr;     // [max_T, 2048]
        __half*  sh_inter  = nullptr;     // [max_T, 512]
        __half*  routed    = nullptr;     // [max_T, 2048]
        __half*  fc2_in    = nullptr;     // [max_T, 512]

        // Batched decode fast-path (T <= 64) race-free overlap & fused mHC/VHA scratch
        __half*  sub_out_global = nullptr; // [64, 4096]
        __half*  vha_lat_global = nullptr; // [64, 16, 512]
        __half*  res_base       = nullptr; // [64, 4, 4096] (ping-pong partner for m.residual!)
        float*   hc_part32      = nullptr; // [64, 8, 25]
        __half*  sh_gu          = nullptr; // [64, 1024]

        // Aux capture [aux40 | aux41 | aux42] for DSpark target KV injection
        __half*  aux_concat = nullptr;    // [max_T, 12288]
    };
    MbBufs mb[kNumPingPongSlots];

    // Kernel-family workspaces
    HcaScratch hca_sc;
    MlaScratch mla_sc;
    MoeScratch moe_sc;
    SamplerScratch samp_sc;

    // Final lm_head + DSpark Draft + Markov Refine static buffers
    __half*  final_h           = nullptr; // [64, 4096]
    __half*  gather_res        = nullptr; // [64, 4, 4096] (gathered final-token residuals for batched prefill!)
    __half*  local_logits_fp16 = nullptr; // [64, 25152]
    float*   local_logits_fp32 = nullptr; // [8, 25152]
    int32_t* argmax_out        = nullptr; // [8]

    // DSpark Draft & KV-injection static buffers
    __half*  main_proj_local   = nullptr; // [max_T, 1024]
    __half*  main_proj_out     = nullptr; // [max_T, 4096]
    __half*  main_norm_out     = nullptr; // [max_T, 4096]
    __half*  commit_kv_tmp     = nullptr; // [max_T, 512]
    __half*  draft_block_kv    = nullptr; // [7, 512]
    int32_t* draft_ctx_len     = nullptr; // [1]
    int32_t* draft_anchor_tok  = nullptr; // [1]
    int32_t* draft_out_tokens  = nullptr; // [7]
    __half*  draft_base_logits = nullptr; // [7, 25152]
    __half*  markov_prev_emb   = nullptr; // [256]
    float*   markov_step_log   = nullptr; // [7, 25152]

    // Full vocab logits buffer (parity/debug logits dump only!)
    float*   full_logits_fp32  = nullptr; // [kVocabSize]

    // Pinned host staging per GPU (2x max_T so ping-pong microbatches s=0 & s=1 NEVER race on H2D DMA!)
    int32_t*        h_tokens     = nullptr; // [kNumPingPongSlots * max_T]
    int32_t*        h_pos        = nullptr; // [kNumPingPongSlots * max_T]
    int32_t*        h_slots      = nullptr; // [kNumPingPongSlots * max_T]
    int32_t*        h_out_ids    = nullptr; // [kMaxDecodeBatch + 16]
    RowSampleParam* h_row_params = nullptr; // [kMaxDecodeBatch]

    // Captured CUDA Graphs (per GPU, replayed in lockstep across all 8 GPUs!)
    cudaGraphExec_t target_verify_graph           = nullptr; // B=1 DSpark M=8 fast non-boundary verify
    cudaGraphExec_t target_verify_graph_bnd       = nullptr; // B=1 DSpark M=8 exact c128-boundary verify
    cudaGraphExec_t dspark_draft_stochastic_graph = nullptr; // B=1 M=7 draft + 7-step Gumbel-Max Markov!
    cudaGraphExec_t dspark_kv_inject_graph        = nullptr; // B=1 M=8 GPU-driven Quad-TP4 aux KV inject
    cudaGraphExec_t batch_decode_graphs[kNumDecodeBuckets] = {}; // Continuous batched decode + sampling!

    void destroy() {
        if (target_verify_graph)           { cudaGraphExecDestroy(target_verify_graph);           target_verify_graph = nullptr; }
        if (target_verify_graph_bnd)       { cudaGraphExecDestroy(target_verify_graph_bnd);       target_verify_graph_bnd = nullptr; }
        if (dspark_draft_stochastic_graph) { cudaGraphExecDestroy(dspark_draft_stochastic_graph); dspark_draft_stochastic_graph = nullptr; }
        if (dspark_kv_inject_graph)        { cudaGraphExecDestroy(dspark_kv_inject_graph);        dspark_kv_inject_graph = nullptr; }
        for (int i = 0; i < kNumDecodeBuckets; ++i) {
            if (batch_decode_graphs[i]) {
                cudaGraphExecDestroy(batch_decode_graphs[i]);
                batch_decode_graphs[i] = nullptr;
            }
        }
        if (h_tokens)     { cudaFreeHost(h_tokens);     h_tokens = nullptr; }
        if (h_pos)        { cudaFreeHost(h_pos);        h_pos = nullptr; }
        if (h_slots)      { cudaFreeHost(h_slots);      h_slots = nullptr; }
        if (h_out_ids)    { cudaFreeHost(h_out_ids);    h_out_ids = nullptr; }
        if (h_row_params) { cudaFreeHost(h_row_params); h_row_params = nullptr; }
        arena.destroy();
    }
};

// Complete 8-GPU Dual-Quad Continuous-Batching ERNIE 5.5 Flash + DSpark Engine
class Ernie55Engine {
public:
    Ernie55Engine() = default;
    ~Ernie55Engine();

    Ernie55Engine(const Ernie55Engine&) = delete;
    Ernie55Engine& operator=(const Ernie55Engine&) = delete;

    // Initialize 8-GPU Dual-Quad runtime, load checkpoint, allocate paged KV pool & scratch, capture CUDA graphs!
    void init(const std::string& model_dir,
              int max_context = kDefaultMaxContext,
              bool capture_graphs = true,
              int max_slots = kMaxActiveSlots);

    void destroy();

    // Clear unpinned radix prefix KV cache (blocks briefly until scheduler is idle)
    void reset_cache();

    // Thread-safe concurrent request submission into the continuous batching scheduler!
    // Automatically starts the scheduler thread if not already running.
    std::future<GenerationStats> submit(BatchRequest req);

    // Synchronous convenience wrapper (routes through submit() so single-user & concurrent share one engine!)
    GenerationStats generate(const std::vector<int32_t>& prompt_tokens,
                             const SamplingParams& params,
                             const std::function<bool(int32_t)>& on_token);

    // Run a batch of N concurrent requests through the continuous batching engine and return all stats!
    std::vector<GenerationStats> generate_batch(std::vector<BatchRequest> requests);

    // Diagnostic / parity API: run prefill on prompt_tokens and return full FP32 logits [kVocabSize]
    std::vector<float> prefill_and_get_logits(const std::vector<int32_t>& prompt_tokens);

    // Fine-grained per-operator GPU timing + batched decode scaling probe
    void profile_hotpath(const std::vector<int32_t>& prompt_tokens);

    int max_context() const { return max_context_; }
    int max_slots() const { return max_slots_; }
    int num_kv_pages() const { return num_kv_pages_; }
    int kv_token_capacity() const { return num_kv_pages_ * kPageSize; }
    int kv_tokens_active() const { return kv_active_pages_metric_.load(std::memory_order_relaxed) * kPageSize; }
    int kv_tokens_cached() const { return kv_cached_pages_metric_.load(std::memory_order_relaxed) * kPageSize; }
    int kv_tokens_available() const {
        return (kv_free_pages_metric_.load(std::memory_order_relaxed) +
                kv_cached_pages_metric_.load(std::memory_order_relaxed)) * kPageSize;
    }
    double kv_utilization() const {
        return (num_kv_pages_ > 0)
                   ? (static_cast<double>(kv_active_pages_metric_.load(std::memory_order_relaxed)) /
                      static_cast<double>(num_kv_pages_))
                   : 0.0;
    }
    int prefix_snapshots_used() const { return snaps_used_metric_.load(std::memory_order_relaxed); }
    int prefix_snapshots_max() const { return kMaxPrefixSnapshots; }
    int active_requests() const { return active_reqs_metric_.load(std::memory_order_relaxed); }
    int queued_requests() const { return queued_reqs_metric_.load(std::memory_order_relaxed); }
    void set_active_spin(bool active) { rt_.set_active_spin(active); }
    double load_time_sec() const { return load_time_sec_; }
    size_t weight_bytes_per_gpu() const { return weights_[0].arena.used(); }
    size_t kv_bytes_per_gpu() const { return kv_[0].arena.used(); }
    size_t scratch_bytes_per_gpu() const { return scratch_[0].arena.used(); }

private:
    struct ActiveSeq;

    DualQuadRuntime rt_;
    ModelWeights weights_[kWorldSize];
    ModelKvCache kv_[kWorldSize];
    EngineScratch scratch_[kWorldSize];
    PagedKvManager kv_mgr_;

    int max_context_ = 0;
    int max_slots_ = kMaxActiveSlots;
    int num_kv_pages_ = 0;
    double load_time_sec_ = 0.0;
    bool initialized_ = false;
    bool graphs_captured_ = false;
    int proto_mask_ = 31;

    // Continuous Batching Scheduler thread & queue
    std::thread sched_thread_;
    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::condition_variable idle_cv_;
    bool sched_stop_ = false;
    bool sched_running_ = false;
    bool reset_cache_requested_ = false;
    std::deque<std::shared_ptr<ActiveSeq>> pending_q_;
    std::atomic<int> active_reqs_metric_{0};
    std::atomic<int> queued_reqs_metric_{0};
    std::atomic<int> kv_active_pages_metric_{0};
    std::atomic<int> kv_cached_pages_metric_{0};
    std::atomic<int> kv_free_pages_metric_{0};
    std::atomic<int> snaps_used_metric_{0};

    void start_scheduler_locked();
    void stop_scheduler();
    void scheduler_loop();

    // Helper: construct paged KV views for layer hi / mi
    HcaPagedKv hca_paged_view(int rank, int hi) const;
    MlaPagedKv mla_paged_view(int rank, int mi) const;

    // Sync a single slot's page table row to all 8 GPUs (tiny async H2D)
    void sync_slot_page_table(int slot_id);

    // Internal per-rank GPU execution primitives (called inside rt_.run_all)
    void run_target_layer(int rank, int layer_id, int T, int mb_slot,
                          const PrefillSeqSpan* spans, int num_spans, int max_pos_host,
                          bool capture_aux, bool skip_pre_mhc = false, bool defer_comp = false);
    void run_target_forward_decode(int rank, int T, bool run_lm_head_all_rows,
                                   bool run_batch_sampler, bool capture_aux, bool defer_comp);
    void run_dspark_kv_inject(int rank, const __half* aux_concat,
                              const int32_t* d_slot_ids, const int32_t* d_pos, int count,
                              const int32_t* d_accepted_ptr = nullptr);
    void run_dspark_draft_base(int rank);
    void run_dspark_markov_stochastic(int rank);

    // Packed multi-sequence 2-microbatch ping-pong prefill!
    // Populates final-token residuals into sc.gather_res[0..finish_count-1] for each sequence finishing in this chunk.
    void run_packed_prefill_chunk(const std::vector<int32_t>& packed_tokens,
                                  const std::vector<int32_t>& packed_pos,
                                  const std::vector<int32_t>& packed_slots,
                                  const std::vector<PrefillSeqSpan>& spans,
                                  const std::vector<int>& finish_tok_indices,
                                  const std::vector<int>& finish_slot_ids,
                                  bool inject_dspark_for_single);

    // Warm up kernels & capture all persistent CUDA Graphs (DSpark + 9 batched decode buckets!)
    void capture_decode_graphs();

    // Helper: gather full vocab FP32 logits [kVocabSize] for a single row from rank shards to host
    void gather_row_logits_to_host(int row, bool from_fp32, const float* src_fp32_override,
                                   std::vector<float>& out_host);
};

} // namespace ernie55
