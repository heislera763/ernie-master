#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "comm/collectives.cuh"
#include "common/config.h"
#include "runtime/runtime.h"

namespace ernie55 {

struct GpuSamplingConfig {
    float inv_temp     = 1.0f;
    float top_p        = 1.0f;
    int   top_k        = -1;
    float min_p        = 0.0f;
    float rep_penalty  = 1.0f;
    float pres_penalty = 0.0f;
    float freq_penalty = 0.0f;
    bool  has_penalties = false;
    bool  do_topk       = false;
    bool  do_topp       = false;
};

// Per-GPU static scratch for 100% GPU-resident distributed stochastic sampling & DSpark verification (~220 KB/GPU)
struct SamplerScratch {
    int32_t*   d_token_freq    = nullptr; // [kVocabPerRank] (100 KB)
    float*     d_inv_temp      = nullptr; // [1] (read inside dspark_draft_stochastic_graph)
    uint64_t*  d_rng_seed      = nullptr; // [1] (read inside dspark_draft_stochastic_graph)
    float*     d_row_max_in    = nullptr; // [16]
    float*     d_row_max_out   = nullptr; // [16]
    float*     d_row_sum_in    = nullptr; // [16]
    float*     d_row_sum_out   = nullptr; // [16]
    float*     d_shard_sums_8x = nullptr; // [8]
    float*     d_pq_in         = nullptr; // [16]
    float*     d_pq_out        = nullptr; // [16]
    float*     d_residual_prob = nullptr; // [kVocabPerRank] (100 KB)
    int32_t*   d_tok_in        = nullptr; // [4]
    int32_t*   d_tok_out       = nullptr; // [4]
    int32_t*   d_verify_meta   = nullptr; // [2] ([0]=accepted, [1]=rejected)
    int32_t*   d_verify_pack   = nullptr; // [16] ([0]=accepted, [1]=bonus_tok, [2..8]=draft_toks[0..6])
    uint32_t*  d_radix_prefix  = nullptr; // [8]
    float*     d_radix_sum_abv = nullptr; // [8]
    uint32_t*  d_radix_cnt_abv = nullptr; // [8]
    uint32_t*  d_radix_done    = nullptr; // [8]
    BinSumCnt* d_radix_hist    = nullptr; // [8 * 128] (8 KB)
};

SamplerScratch alloc_sampler_scratch(GpuArena& arena);

// Reset per-GPU frequency counters for penalties
void gpu_sampler_reset_freq(SamplerScratch& sc, cudaStream_t stream);

// Record `count` device token IDs into this GPU's local shard frequency table
void gpu_sampler_record_tokens(SamplerScratch& sc, int rank,
                               const int32_t* d_tokens, int count,
                               cudaStream_t stream);

// 100% GPU-resident distributed exact sampling for 1 vocab-sharded row (prefill anchor OR M=1 decode).
// Supply EITHER `src_fp16` OR `src_fp32` (the other nullptr); `probs_buf` is [kVocabPerRank] FP32 scratch.
// Writes sampled global token ID to `d_out_tok[0]` on all 8 GPUs and records it in `d_token_freq` if penalties active.
void gpu_sample_single_row(const DualQuadRuntime& rt, int rank,
                           SamplerScratch& sc,
                           const __half* src_fp16,
                           const float* src_fp32,
                           float* probs_buf,
                           const GpuSamplingConfig& cfg,
                           uint64_t seed, uint64_t step_ctr,
                           const int32_t* d_fallback_tok,
                           int32_t* d_out_tok,
                           cudaStream_t stream);

// 100% GPU-resident exact DSpark M=8 Target Verification + Lossless Speculative Rejection + Bonus Sampling!
//   - target_logits_fp16:      [8, kVocabPerRank] FP16 target logits from target_verify_graph
//   - draft_scaled_logits_fp32:[7, kVocabPerRank] FP32 scaled draft logits z = logit/T (converted in-place to q)
//   - draft_toks:              [7] int32 draft token IDs on GPU
//   - target_probs_buf:        [8, kVocabPerRank] FP32 scratch for normalized target probs p
//   - d_out_pack:              [9] int32 output on GPU: [accepted, bonus_tok, draft_toks[0..6]]
// Automatically updates `d_token_freq` with accepted draft tokens + bonus_tok if penalties are active!
void gpu_dspark_verify_and_sample(const DualQuadRuntime& rt, int rank,
                                  SamplerScratch& sc,
                                  const __half* target_logits_fp16,
                                  float* draft_scaled_logits_fp32,
                                  const int32_t* draft_toks,
                                  float* target_probs_buf,
                                  const GpuSamplingConfig& cfg,
                                  uint64_t seed, uint64_t step_ctr,
                                  int32_t* d_out_pack,
                                  cudaStream_t stream);

} // namespace ernie55
