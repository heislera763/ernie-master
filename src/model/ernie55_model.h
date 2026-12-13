#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <string>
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

struct SamplingParams {
    float temperature = 0.0f;         // 0.0 => deterministic greedy argmax
    float top_p = 1.0f;
    int   top_k = -1;                 // <= 0 => disabled
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int   max_tokens = 2048;
    uint64_t seed = 0;                // 0 => random seed when temperature > 0
    bool  enable_dspark = true;       // Full 3-stage DSpark speculative decoding (gamma=7)
    bool  ignore_eos = false;         // For fixed-length throughput benchmarks
    std::vector<int32_t> stop_token_ids;
};

struct GenerationStats {
    int prompt_tokens = 0;
    int cached_prefix_tokens = 0;
    int prefill_tokens = 0;
    int generated_tokens = 0;
    int spec_steps = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double ttft_ms = 0.0;
    std::string finish_reason; // "stop", "length"
};

// Per-GPU scratch & static CUDA-Graph buffers (allocated inside 1 GiB GpuArena)
struct EngineScratch {
    GpuArena arena;

    // Ping-pong microbatch buffers (slot 0 & slot 1 for 2x1024 overlapped prefill; slot 0 for decode)
    struct MbBufs {
        int32_t* token_ids = nullptr;     // [max_T]
        int32_t* positions = nullptr;     // [max_T]
        __half*  residual  = nullptr;     // [max_T, 4, 4096]
        __half*  tmp_embed = nullptr;     // [max_T, 4096]
        __half*  x_norm    = nullptr;     // [max_T, 4096]
        float*   hc_post   = nullptr;     // [max_T, 4]
        float*   hc_comb   = nullptr;     // [max_T, 4, 4]
        float*   hc_mix    = nullptr;     // [max_T, 24]
        float*   hc_sq     = nullptr;     // [max_T]
        float*   hc_part   = nullptr;     // [max_T, 16, 25]

        // Shared attn / FFN workspace
        __half*  qkv_a     = nullptr;     // [max_T, 1600] (HCA 1536 or MLA 1600)
        __half*  q_a_norm  = nullptr;     // [max_T, 1024]
        __half*  wq_b_out  = nullptr;     // [max_T, 5120] (HCA [4096|1024] or MLA q_b[2048])
        __half*  mla_gate  = nullptr;     // [max_T, 2048]
        __half*  q_attn    = nullptr;     // [max_T, 8, 576] (HCA [8,512] or MLA [8,576])
        __half*  attn_o    = nullptr;     // [max_T, 8, 512]
        __half*  o_v_mla   = nullptr;     // [max_T, 8, 256]
        __half*  vha_lat   = nullptr;     // [max_T, 16, 512]
        __half*  o_lora    = nullptr;     // [max_T, 1024]
        __half*  sub_out   = nullptr;     // [max_T, 4096]
        float*   comp_buf  = nullptr;     // [max_T, 1024] (HCA c128 kv+score)

        // FFN / MoE workspace
        __half*  dense_gu  = nullptr;     // [max_T, 3584] (Layer 0 dense MLP)
        __half*  dense_mid = nullptr;     // [max_T, 1792]
        __half*  fc1_sh    = nullptr;     // [max_T, 1536]
        __half*  fc1_local = nullptr;     // [max_T, 512]
        __half*  latent    = nullptr;     // [max_T, 2048]
        __half*  sh_inter  = nullptr;     // [max_T, 512]
        __half*  routed    = nullptr;     // [max_T, 2048]
        __half*  fc2_in    = nullptr;     // [max_T, 512]

        // Prototype decode-only (T <= 8) race-free overlap & fused mHC/VHA scratch (< 512 KB)
        __half*  sub_out_global = nullptr; // [8, 4096]
        __half*  vha_lat_global = nullptr; // [8, 16, 512]
        __half*  res_base       = nullptr; // [8, 4, 4096] (ping-pong partner for m.residual!)
        float*   hc_part32      = nullptr; // [64, 8, 25]
        __half*  sh_gu          = nullptr; // [8, 1024]

        // Aux capture [aux40 | aux41 | aux42] for DSpark target KV injection
        __half*  aux_concat = nullptr;    // [max_T, 12288]
    };
    MbBufs mb[kNumPingPongSlots];

    // Kernel-family workspaces (shared across microbatches sequentially on compute_stream)
    HcaScratch hca_sc;
    MlaScratch mla_sc;
    MoeScratch moe_sc;
    SamplerScratch samp_sc;

    // Final lm_head + DSpark Draft + Markov Refine static buffers (for CUDA Graph capture!)
    __half*  final_h           = nullptr; // [8, 4096]
    __half*  local_logits_fp16 = nullptr; // [8, 25152]
    float*   local_logits_fp32 = nullptr; // [8, 25152]
    int32_t* argmax_out        = nullptr; // [8]

    // DSpark Draft & KV-injection static buffers
    __half*  main_proj_local   = nullptr; // [max_T, 1024] (Quad-TP4 shard before AG4!)
    __half*  main_proj_out     = nullptr; // [max_T, 4096]
    __half*  main_norm_out     = nullptr; // [max_T, 4096]
    __half*  commit_kv_tmp     = nullptr; // [max_T, 512]
    __half*  draft_block_kv    = nullptr; // [7, 512]
    int32_t* draft_ctx_len     = nullptr; // [1]
    int32_t* draft_anchor_tok  = nullptr; // [1]
    int32_t* draft_out_tokens  = nullptr; // [7]
    __half*  draft_base_logits = nullptr; // [7, 25152]
    __half*  markov_prev_emb   = nullptr; // [256]
    float*   markov_step_log   = nullptr; // [7, 25152] (stochastic path keeps all 7 steps!)

    // Full vocab logits buffer (on GPU, only used when temperature > 0 or parity/debug logits dump!)
    float*   full_logits_fp32  = nullptr; // [kVocabSize] (804 KB)
    __half*  full_logits_fp16  = nullptr; // [8, kVocabSize] (3.2 MB)

    // Pinned host staging per GPU (rank 0 uses for tiny H2D/D2H transfers)
    int32_t* h_tokens  = nullptr;
    int32_t* h_pos     = nullptr;
    int32_t* h_out_ids = nullptr;

    // Captured CUDA Graphs (per GPU, replayed in lockstep across all 8 GPUs!)
    cudaGraphExec_t target_verify_graph           = nullptr; // M = 8 fast non-boundary verify (hides comp_wkv_gate behind VHA!)
    cudaGraphExec_t target_verify_graph_bnd       = nullptr; // M = 8 exact c128-boundary verify ((cur_pos & 127) >= 120)
    cudaGraphExec_t target_single_graph           = nullptr; // M = 1 target decode (when DSpark disabled)
    cudaGraphExec_t dspark_draft_greedy_graph     = nullptr; // M = 7 draft + lm_head + 7-step Markov greedy
    cudaGraphExec_t dspark_draft_stochastic_graph = nullptr; // M = 7 draft + lm_head + 7-step Markov Gumbel-Max!
    cudaGraphExec_t dspark_kv_inject_graph        = nullptr; // M = 8 GPU-driven Quad-TP4 aux KV inject (gated by accepted!)

    void destroy() {
        if (target_verify_graph)           { cudaGraphExecDestroy(target_verify_graph);           target_verify_graph = nullptr; }
        if (target_verify_graph_bnd)       { cudaGraphExecDestroy(target_verify_graph_bnd);       target_verify_graph_bnd = nullptr; }
        if (target_single_graph)           { cudaGraphExecDestroy(target_single_graph);           target_single_graph = nullptr; }
        if (dspark_draft_greedy_graph)     { cudaGraphExecDestroy(dspark_draft_greedy_graph);     dspark_draft_greedy_graph = nullptr; }
        if (dspark_draft_stochastic_graph) { cudaGraphExecDestroy(dspark_draft_stochastic_graph); dspark_draft_stochastic_graph = nullptr; }
        if (dspark_kv_inject_graph)        { cudaGraphExecDestroy(dspark_kv_inject_graph);        dspark_kv_inject_graph = nullptr; }
        if (h_tokens)  { cudaFreeHost(h_tokens);  h_tokens = nullptr; }
        if (h_pos)     { cudaFreeHost(h_pos);     h_pos = nullptr; }
        if (h_out_ids) { cudaFreeHost(h_out_ids); h_out_ids = nullptr; }
        arena.destroy();
    }
};

// Complete 8-GPU Dual-Quad ERNIE 5.5 Flash + DSpark Inference Engine
class Ernie55Engine {
public:
    Ernie55Engine() = default;
    ~Ernie55Engine();

    Ernie55Engine(const Ernie55Engine&) = delete;
    Ernie55Engine& operator=(const Ernie55Engine&) = delete;

    // Initialize 8-GPU Dual-Quad runtime, load checkpoint, allocate KV cache & scratch, capture CUDA graphs!
    void init(const std::string& model_dir,
              int max_context = kDefaultMaxContext,
              bool capture_graphs = true);

    void destroy();

    // Clear prefix KV cache (e.g. for cold benchmarks)
    void reset_cache();

    // Generate tokens from prompt_tokens; invokes on_token(token_id) immediately on every committed token!
    // If on_token returns false, generation stops early (e.g. client disconnected or stop-string matched).
    GenerationStats generate(const std::vector<int32_t>& prompt_tokens,
                             const SamplingParams& params,
                             const std::function<bool(int32_t)>& on_token);

    // Diagnostic / parity API: run prefill on prompt_tokens and return full FP32 logits [kVocabSize]
    // of the final prompt token (exact post-multimax logits on CPU!).
    std::vector<float> prefill_and_get_logits(const std::vector<int32_t>& prompt_tokens);

    // Fine-grained per-operator GPU timing + Paper 2 cross-quad cancellation probe
    void profile_hotpath(const std::vector<int32_t>& prompt_tokens);

    int max_context() const { return max_context_; }
    void set_active_spin(bool active) { rt_.set_active_spin(active); }
    double load_time_sec() const { return load_time_sec_; }
    size_t weight_bytes_per_gpu() const { return weights_[0].arena.used(); }
    size_t kv_bytes_per_gpu() const { return kv_[0].arena.used(); }
    size_t scratch_bytes_per_gpu() const { return scratch_[0].arena.used(); }

private:
    DualQuadRuntime rt_;
    ModelWeights weights_[kWorldSize];
    ModelKvCache kv_[kWorldSize];
    EngineScratch scratch_[kWorldSize];
    PrefixCacheState prefix_cache_;
    int max_context_ = 0;
    double load_time_sec_ = 0.0;
    bool initialized_ = false;
    bool graphs_captured_ = false;
    int proto_mask_ = 31; // bit0=P1(mHC-split), bit1=P2(VHA-fused), bit2=P3(branch-overlap), bit3=P4(routed-f32), bit4=P5(gated-wo_a)

    // Internal per-rank GPU execution primitives (called inside rt_.run_all)
    void run_target_layer(int rank, int layer_id, int T, int pos0_host, int mb_slot, bool capture_aux,
                          bool skip_pre_mhc = false, bool defer_comp = false);
    void run_target_forward(int rank, int T, int pos0_host, int mb_slot,
                            bool run_lm_head_all_rows, bool run_lm_head_last_row, bool capture_aux,
                            bool defer_comp = false);
    void run_dspark_kv_inject(int rank, const __half* aux_concat, const int32_t* d_pos, int count,
                              const int32_t* d_accepted_ptr = nullptr);
    void run_dspark_draft_base(int rank);
    void run_dspark_markov_greedy(int rank);
    void run_dspark_markov_stochastic(int rank);

    // 2-microbatch ping-pong prefill for long chunks (overlaps QPI cross-quad CE-DMA behind compute!)
    void run_prefill_chunk(const std::vector<int32_t>& tokens, int start_pos, int count,
                           bool need_final_logits);

    // Warm up kernels & capture persistent CUDA graphs across all 8 GPUs
    void capture_decode_graphs();

    // Helper: gather full vocab FP32 logits [kVocabSize] for a single row from local FP16/FP32 shards to host
    void gather_row_logits_to_host(int row, bool from_fp32, const float* src_fp32_override,
                                   std::vector<float>& out_host);
};

} // namespace ernie55
