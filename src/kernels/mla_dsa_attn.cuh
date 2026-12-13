#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "common/config.h"
#include "runtime/runtime.h"
#include "weights/model_weights.h"

namespace ernie55 {

// Per-layer MLA + DSA KV cache (allocated once for max_context)
struct MlaLayerKvCache {
    __half* kv_cache    = nullptr; // [max_context, 576] FP16 ([kv_c(512) | k_pe(64)])
    __half* idx_k_cache = nullptr; // [max_context, 128] FP16 (Hadamard-rotated, NeoX-RoPE'd index K)
};

// Multi-slot 128-token Paged MLA + DSA KV view (passed by value!)
struct MlaPagedKv {
    __half*        kv_pool    = nullptr; // [num_pages * 128, 576] FP16
    __half*        idx_k_pool = nullptr; // [num_pages * 128, 128] FP16
    const int32_t* page_table = nullptr; // [max_slots, pt_stride] int32
    int            pt_stride  = 0;
};

// Scratch workspace for MLA + DSA attention (allocated once from static GpuArena)
struct MlaScratch {
    // Split-K decode partials (max T = 16, splits = 16, H = 8, D = 512)
    float* part_o   = nullptr; // [16, 16, 8, 512] FP32 (4 MB)
    float* part_lse = nullptr; // [16, 16, 8] FP32

    // DSA indexer scratch
    __half*  idx_q       = nullptr; // [max_T, 64, 128] FP16 (16 MB @ T=1024)
    float*   idx_kw      = nullptr; // [max_T, 192] FP32 ([wk(128) | weights(64)])
    float*   idx_w       = nullptr; // [max_T, 64] FP32 (scaled head gates)
    float*   idx_scores  = nullptr; // [score_chunk_rows, max_ctx] FP32 (e.g. 16 * 262144 * 4B = 16 MB!)
    int32_t* sel_ids     = nullptr; // [max_T, kMlaMaxSelected (2176)] int32 (8.9 MB @ T=1024)
    int32_t* sel_lens    = nullptr; // [max_T] int32
    int32_t* local_sel   = nullptr; // [max_T / 8, kMlaMaxSelected] int32 (for 8-GPU query-sharded prefill)
    int      score_chunk_rows = 0;
    int      max_ctx = 0;
};

MlaScratch alloc_mla_scratch(GpuArena& arena, int max_T, int max_ctx);

// Fused MLA KV + Q_a prepare:
//   fused_qkv_a [T, 1600] = [q_a(1024) | kv_c(512) | k_pe(64)]
//   -> q_a_normed [T, 1024] FP16
//   -> kv_cache[pos, 0..511] = RMSNorm(kv_c, kv_a_norm), kv_cache[pos, 512..575] = InterleavedRoPE(k_pe)
void mla_prepare_q_kv_store(const __half* fused_qkv_a,
                            const __half* q_a_norm_w,
                            const __half* kv_a_norm_w,
                            const float* rope_mla_cs,
                            const int32_t* d_positions,
                            __half* q_a_normed,
                            __half* mla_kv_cache,
                            int T,
                            cudaStream_t stream);

// Apply forward interleaved plain RoPE to q_pe (last 64 of q_b_out [T, 8, 256]) and store into
// q_all [T, 8, 576] at offset [512..575].
void mla_q_pe_rope_store(const __half* q_b_out,
                         const float* rope_mla_cs,
                         const int32_t* d_positions,
                         __half* q_all,
                         int T, int H,
                         cudaStream_t stream);

// DSA Indexer full forward:
//   1. Prepare & store idx_k (LayerNorm eps=1e-6 + NeoX RoPE [:64] + Hadamard 128^-0.5 -> idx_k_cache[pos])
//   2. Prepare idx_q (NeoX RoPE [:64] + Hadamard 128^-0.5) & idx_w (weights_proj * 64^-0.5 * 128^-0.5)
//   3. Score prefix [0 .. pos-128], select exact Top-2048, append trailing SWA window [max(0,pos-127)..pos]
//      -> fills sc.sel_ids [T, 2176] & sc.sel_lens [T]!
//   For long-context prefill (T >= 64 and max_pos >= 2176), shards queries 8-way across GPUs + AllGathers!
void dsa_indexer_forward(DualQuadRuntime& rt, int rank,
                         const __half* x,
                         const __half* q_a_normed,
                         const MlaAttnWeights& w,
                         const float* rope_idx_cs,
                         const int32_t* d_positions,
                         MlaLayerKvCache& kv_cache,
                         MlaScratch& sc,
                         int T,
                         int max_pos_host, // negative => CUDA Graph decode mode (no host sync/branch)
                         int mb_slot,
                         cublasHandle_t cublas,
                         cudaStream_t stream);

// Absorbed Sparse MLA Attention:
//   Q [T, 8, 576] attends to mla_kv_cache[sel_ids[t, 0..sel_lens[t]-1], 576] (V = first 512)
//   with learnable_sink_param[8] and scale = 0.0625 -> O [T, 8, 512] FP16!
void mla_sparse_attention_forward(const __half* q_all,
                                  const __half* mla_kv_cache,
                                  const int32_t* sel_ids,
                                  const int32_t* sel_lens,
                                  const float* sink,
                                  __half* o_lat,
                                  MlaScratch& sc,
                                  int T,
                                  cudaStream_t stream);

// ============================================================================
// Multi-Slot Paged MLA + DSA Kernels (arbitrary per-token d_slot_ids[T] + d_positions[T]!)
// ============================================================================
void mla_prepare_q_kv_store_paged(const __half* fused_qkv_a,
                                  const __half* q_a_norm_w,
                                  const __half* kv_a_norm_w,
                                  const float* rope_mla_cs,
                                  const int32_t* d_slot_ids,
                                  const int32_t* d_positions,
                                  __half* q_a_normed,
                                  const MlaPagedKv& kv,
                                  int T,
                                  cudaStream_t stream);

// Paged DSA Indexer: emits PHYSICAL token indices ((phys_page << 7) | (idx & 127)) directly into sc.sel_ids!
// Because sc.sel_ids holds physical token indices, mla_sparse_attention_forward works directly on kv.kv_pool!
void dsa_indexer_forward_paged(DualQuadRuntime& rt, int rank,
                               const __half* x,
                               const __half* q_a_normed,
                               const MlaAttnWeights& w,
                               const float* rope_idx_cs,
                               const int32_t* d_slot_ids,
                               const int32_t* d_positions,
                               const MlaPagedKv& kv,
                               MlaScratch& sc,
                               int T,
                               int max_pos_host, // negative => CUDA Graph batched decode mode
                               int mb_slot,
                               cublasHandle_t cublas,
                               cudaStream_t stream);

} // namespace ernie55
