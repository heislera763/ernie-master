#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "common/config.h"
#include "weights/model_weights.h"

namespace ernie55 {

// Scratch workspace for routed NVFP4 MoE (allocated from static GpuArena, zero runtime cudaMalloc)
struct MoeScratch {
    // Router outputs
    float*   router_logits = nullptr;   // [max_T, 1024] FP32
    float*   topk_weights  = nullptr;   // [max_T, 10] FP32
    int32_t* topk_ids      = nullptr;   // [max_T, 10] int32

    // Decode plan (fixed-size, 100% CUDA-graph capturable, max_decode_M = 8 -> max 80 unique experts)
    int32_t* d_num_unique  = nullptr;   // [1]
    int32_t* active_exp    = nullptr;   // [80]
    uint8_t* active_mask   = nullptr;   // [80] bitmask of tokens 0..7 routed to this expert
    float*   active_w      = nullptr;   // [80, 8] routing weight per token
    __half*  decode_inter  = nullptr;   // [80, 8, 256] FP16 (320 KB, L2 resident!)

    // Prefill sort & grouped tiles (for max_T = 1024 -> 10,240 pairs, <= 1024 tiles)
    int32_t* exp_counts    = nullptr;   // [512]
    int32_t* exp_offsets   = nullptr;   // [513]
    int32_t* exp_cursor    = nullptr;   // [512]
    int32_t* sorted_tok    = nullptr;   // [max_T * 10]
    float*   sorted_w      = nullptr;   // [max_T * 10]
    int32_t* tile_exp      = nullptr;   // [max_T * 2]
    int32_t* tile_start    = nullptr;   // [max_T * 2]
    int32_t* tile_count    = nullptr;   // [max_T * 2]
    int32_t* d_num_tiles   = nullptr;   // [1]
    __half*  prefill_inter = nullptr;   // [max_T * 10, 256] FP16 (5 MB @ T=1024)

    // FP32 accumulation buffer for W2 scatter-reduce -> cast to FP16
    float*   routed_f32    = nullptr;   // [max_T, 2048] FP32 (8 MB @ T=1024)
};

// Allocate MoeScratch from a GpuArena for up to `max_T` tokens.
MoeScratch alloc_moe_scratch(GpuArena& arena, int max_T);

// Split-feature 2-router Top-10 selection (matches multi_router.py bit-for-bit!)
//   logits: [T, 1024] FP32 ([router0 (512) | router1 (512)])
//   outputs: topk_weights [T, 10] FP32, topk_ids [T, 10] int32
void multi_router_topk(const float* logits,
                       const float* e_score_bias,
                       const float* per_expert_scale,
                       float* topk_weights,
                       int32_t* topk_ids,
                       int T,
                       cudaStream_t stream);

// Routed NVFP4 MoE forward (dispatches Decode M<=8 vs Prefill M>8 automatically!)
//   latent: [T, 2048] FP16
//   output: routed_out [T, 2048] FP16 (partial sum on this TP8 rank — caller runs AR8!)
void moe_nvfp4_forward(const __half* latent,
                       const float* topk_weights,
                       const int32_t* topk_ids,
                       const MoeWeights& w,
                       MoeScratch& sc,
                       __half* routed_out,
                       int T,
                       cudaStream_t stream);

} // namespace ernie55
