#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "comm/collectives.cuh"
#include "common/config.h"
#include "runtime/runtime.h"

namespace ernie55 {

// Top-64 per GPU shard x 8 GPUs = 512 exact global top candidates per row!
constexpr int kSamplerShardTopK = 64;
constexpr int kSamplerGlobalTopK = kSamplerShardTopK * kWorldSize; // 512

struct GpuSamplingConfig {
    float inv_temp      = 1.0f;
    float top_p         = 1.0f;
    int   top_k         = -1;
    float min_p         = 0.0f;
    float rep_penalty   = 1.0f;
    float pres_penalty  = 0.0f;
    float freq_penalty  = 0.0f;
    bool  has_penalties = false;
    bool  do_topk       = false;
    bool  do_topp       = false;
};

// Per-row heterogeneous sampling parameters for batched decode (up to kMaxDecodeBatch rows!)
struct alignas(16) RowSampleParam {
    float    inv_temp;
    float    top_p;
    float    min_p;
    float    rep_penalty;
    float    pres_penalty;
    float    freq_penalty;
    int32_t  top_k;
    int32_t  slot_id;      // 0..kMaxActiveSlots-1, or -1 for padded dummy row
    uint64_t seed;
    uint64_t step_ctr;
    uint32_t flags;        // bit0=has_penalties, bit1=do_topk, bit2=do_topp
    uint32_t _pad;
};

constexpr uint32_t kSampFlagPenalties = 1u << 0;
constexpr uint32_t kSampFlagTopK      = 1u << 1;
constexpr uint32_t kSampFlagTopP      = 1u << 2;

// 528-byte (exact 16B-aligned!) per-row shard candidate payload for single-AllGather distributed sampling
struct alignas(16) ShardRowCandidates {
    float   m_local;
    float   sum_exp;
    int32_t count;
    int32_t _pad;
    float   vals[kSamplerShardTopK];
    int32_t gids[kSamplerShardTopK];
};
static_assert(sizeof(ShardRowCandidates) % 16 == 0, "ShardRowCandidates must be 16-byte aligned");

// Per-row global softmax & filter cutoff metadata (computed deterministically on all 8 ranks!)
struct alignas(16) GlobalRowCutoff {
    float   m_global;
    float   z_global;      // full-vocab sum exp(z - m_global)
    float   z_thresh;      // minimum scaled logit kept after min_p/top_k/top_p
    int32_t gid_thresh;    // max gid kept at exact tie z == z_thresh
    float   kept_z_unnorm; // sum_{kept} exp(z - m_global)
    int32_t top1_gid;      // global argmax fallback token
    int32_t _pad0;
    int32_t _pad1;
};

// Per-GPU static scratch for 100% GPU-resident fast batched stochastic sampling & DSpark verification
struct SamplerScratch {
    int32_t*            d_token_freq    = nullptr; // [max_slots, kVocabPerRank] (6.4 MB @ 64 slots)
    int                 max_slots       = 0;
    float*              d_inv_temp      = nullptr; // [1] (read inside dspark_draft_stochastic_graph)
    uint64_t*           d_rng_seed      = nullptr; // [1] (read inside dspark_draft_stochastic_graph)
    RowSampleParam*     d_row_params    = nullptr; // [kMaxDecodeBatch]
    ShardRowCandidates* d_cand_local    = nullptr; // [kMaxDecodeBatch] (33 KB @ 64)
    ShardRowCandidates* d_cand_all      = nullptr; // [kWorldSize * kMaxDecodeBatch] (264 KB @ 64)
    GlobalRowCutoff*    d_cutoffs       = nullptr; // [kMaxDecodeBatch]
    float*              d_row_sum_in    = nullptr; // [16]
    float*              d_shard_sums_8x = nullptr; // [8]
    float*              d_pq_in         = nullptr; // [16]
    float*              d_pq_out        = nullptr; // [16]
    float*              d_residual_prob = nullptr; // [kVocabPerRank] (100 KB)
    int32_t*            d_tok_in        = nullptr; // [4]
    int32_t*            d_tok_out       = nullptr; // [kMaxDecodeBatch]
    int32_t*            d_verify_meta   = nullptr; // [2] ([0]=accepted, [1]=rejected)
    int32_t*            d_verify_pack   = nullptr; // [16] ([0]=accepted, [1]=bonus_tok, [2..8]=draft_toks[0..6])
};

SamplerScratch alloc_sampler_scratch(GpuArena& arena, int max_slots = kMaxActiveSlots);

// Reset per-slot frequency counters for penalties
void gpu_sampler_reset_freq(SamplerScratch& sc, int slot_id, cudaStream_t stream);

// Record `count` device token IDs into a slot's local shard frequency table
void gpu_sampler_record_tokens(SamplerScratch& sc, int rank, int slot_id,
                               const int32_t* d_tokens, int count,
                               cudaStream_t stream);

// Fast 1-AllGather batched stochastic sampling for B = 1..kMaxDecodeBatch rows simultaneously!
//   - Heterogeneous sampling params per row in `d_params[0..B-1]`
//   - Supply EITHER `src_fp16` OR `src_fp32` (the other nullptr), shape [B, kVocabPerRank]
//   - Writes bit-identical sampled global token IDs `d_out_toks[0..B-1]` on ALL 8 GPUs (zero broadcast!)
//   - Automatically updates each active slot's frequency table when penalties are enabled!
void gpu_sample_batch(const DualQuadRuntime& rt, int rank,
                      SamplerScratch& sc,
                      const __half* src_fp16,
                      const float* src_fp32,
                      const RowSampleParam* d_params,
                      int B,
                      int32_t* d_out_toks,
                      cudaStream_t stream);

// Convenience single-row stochastic sampler (wraps fast 1-AllGather path for slot_id, ~40 us!)
void gpu_sample_single_row(const DualQuadRuntime& rt, int rank,
                           SamplerScratch& sc,
                           const __half* src_fp16,
                           const float* src_fp32,
                           float* probs_buf,
                           const GpuSamplingConfig& cfg,
                           uint64_t seed, uint64_t step_ctr,
                           const int32_t* d_fallback_tok,
                           int32_t* d_out_tok,
                           cudaStream_t stream,
                           int slot_id = 0);

// Fast 100% GPU-resident Lossless DSpark M=8 Target Verification + Rejection + Bonus Sampling (~115 us!)
// Uses single-AllGather top-64 shard gather for exact top_p/top_k/min_p cutoffs (replaces 4-pass radix!).
void gpu_dspark_verify_and_sample(const DualQuadRuntime& rt, int rank,
                                  SamplerScratch& sc,
                                  const __half* target_logits_fp16,
                                  float* draft_scaled_logits_fp32,
                                  const int32_t* draft_toks,
                                  float* target_scaled_buf,
                                  const GpuSamplingConfig& cfg,
                                  uint64_t seed, uint64_t step_ctr,
                                  int32_t* d_out_pack,
                                  cudaStream_t stream,
                                  int slot_id = 0);

} // namespace ernie55
