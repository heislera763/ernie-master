#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "common/config.h"
#include "runtime/runtime.h"

namespace ernie55 {

// Per-layer HCA KV cache state (allocated once for full max_context)
struct HcaLayerKvCache {
    __half* swa_ring = nullptr;  // [kHcaSwaRingSlots (2048), 512] FP16
    __half* comp_kv  = nullptr;  // [max_context / 128, 512] FP16
    float*  comp_ring = nullptr; // [kHcaCompRingSlots (256), 1024] FP32 ([kv(512) | score(512)])
};

// Per-stage DSpark Draft KV cache state
struct DraftLayerKvCache {
    __half* swa_ring = nullptr;  // [kDraftSwaRingSlots (256), 512] FP16 (committed target-injected KV)
};

// Multi-slot 128-token Paged HCA KV view (passed by value to paged HCA kernels!)
struct HcaPagedKv {
    __half*        swa_ring   = nullptr; // [max_slots, kSlotHcaSwaRingSlots (256), 512] FP16
    __half*        comp_kv    = nullptr; // [num_pages, 512] FP16 (1 vector per 128-tok physical page!)
    __half*        comp_ring  = nullptr; // [max_slots, kHcaCompRingSlots (256), 1024] FP16
    const int32_t* page_table = nullptr; // [max_slots, pt_stride] int32
    int            pt_stride  = 0;
};

struct DraftPagedKv {
    __half* swa_ring = nullptr; // [kDsparkMaxSlots, kDraftSwaRingSlots (256), 512] FP16
};

// Contiguous sequence span inside a packed multi-request prefill chunk
struct PrefillSeqSpan {
    int slot_id = 0;
    int tok_off = 0;  // offset into packed batch [0..T-1]
    int len     = 0;  // number of contiguous tokens for this sequence
    int pos0    = 0;  // starting logical position of tok_off
};

// Scratch workspace for HCA attention (split-K decode + grouped-32 prefill)
struct HcaScratch {
    // Split-K decode partials (max M = 32, splits = 16, H = 8, D = 512)
    float* part_o   = nullptr; // [32, 16, 8, 512] FP32 (8 MB)
    float* part_lse = nullptr; // [32, 16, 8] FP32

    // Grouped-32 prefill scratch (up to chunk_groups groups at a time, capped to ~48 MB)
    __half* bank       = nullptr; // [max_chunk_groups, max_bank_w, 512] FP16
    float*  logits     = nullptr; // [max_chunk_groups, 32 * 8, max_bank_w] FP32
    __half* probs      = nullptr; // [max_chunk_groups, 32 * 8, max_bank_w] FP16
    __half* prefill_kv = nullptr; // [kPrefillMicrobatch, 512] FP16 contiguous prefill KV (prevents 256-slot SWA wrap!)
    size_t  bank_cap_bytes   = 0;
    size_t  logits_cap_bytes = 0;
    size_t  probs_cap_bytes  = 0;
};

HcaScratch alloc_hca_scratch(GpuArena& arena);

// Fused unit-weight RMSNorm (512, eps=1e-6) + FP16 round + forward interleaved YaRN RoPE on [448..511].
// Reads q_up from strided wq_b_out [T, 5120] (first 4096 = 8 * 512), writes contiguous q_out [T, 8, 512].
void fused_q_norm_rope_hca(const __half* wq_b_out,
                           __half* q_out,
                           const float* rope_hca_cs,
                           const int32_t* d_positions,
                           int T, int wq_b_stride,
                           cudaStream_t stream);

// Fused kv_norm (RMSNorm 512, eps=1e-6) + FP16 round + forward interleaved YaRN RoPE on [448..511]
// + store into ring buffer dst[(pos & ring_mask), 512] (or linear dst[t, 512] when ring_mask < 0).
void fused_kv_norm_rope_store_hca(const __half* kv_in,
                                  const __half* kv_norm_w,
                                  const float* rope_hca_cs,
                                  const int32_t* d_positions,
                                  __half* dst,
                                  int T, int kv_in_stride, int ring_mask,
                                  cudaStream_t stream,
                                  const int32_t* d_accepted_ptr = nullptr);

// In-place INVERSE interleaved YaRN RoPE on o [T, 8, 512] last 64 dims [448..511].
void inv_rope_hca_inplace(__half* o,
                          const float* rope_hca_cs,
                          const int32_t* d_positions,
                          int T, int H,
                          cudaStream_t stream);

// HCA c128 compressor: writes kv_score [T, 1024] FP32 into 256-slot ring and compresses
// any completed 128-token blocks ((pos + 1) % 128 == 0) -> RMSNorm + RoPE(pos-127) -> comp_kv[block_id].
void hca_c128_compress_and_store(const float* kv_score,
                                 const float* comp_ape,
                                 const float* comp_norm_w,
                                 const float* rope_hca_cs,
                                 const int32_t* d_positions,
                                 HcaLayerKvCache& kv_cache,
                                 int T,
                                 cudaStream_t stream);

// Fast non-boundary path: writes kv_score [T, 1024] into comp_ring without launching reducer!
void hca_c128_write_ring_only(const float* kv_score,
                              const int32_t* d_positions,
                              HcaLayerKvCache& kv_cache,
                              int T,
                              cudaStream_t stream);

// Target HCA dual-bank attention (SWA=128 + c128 compressed history + attn_sink):
//   q: [T, 8, 512] FP16 -> o: [T, 8, 512] FP16
//   d_positions: [T] int32 (contiguous sequential positions pos0 .. pos0+T-1 for single-user stream)
//   max_pos_host: upper bound on positions[T-1] (used only to size prefill bank / split-K)
void hca_attention_forward(const __half* q,
                           const HcaLayerKvCache& kv_cache,
                           const float* attn_sink,
                           const int32_t* d_positions,
                           int T,
                           int pos0_host, // starting position of this batch (negative => read device pos only, for CUDA Graph!)
                           __half* o,
                           HcaScratch& sc,
                           cublasHandle_t cublas,
                           cudaStream_t stream);

// DSpark Draft attention (M = 7 bidirectional block queries attending to committed ctx_swa (<=128)
// + all 7 self-projected block KVs, with attn_sink). 100% CUDA-Graph capturable!
void dspark_draft_attention_forward(const __half* q,               // [7, 8, 512] FP16
                                    const DraftLayerKvCache& kv,   // committed swa_ring [256, 512]
                                    const __half* block_kv,        // [7, 512] FP16
                                    const float* attn_sink,        // [8] FP32
                                    const int32_t* d_ctx_len,      // [1] int32 (committed length L)
                                    int block_size,                // 7
                                    __half* o,                     // [7, 8, 512] FP16
                                    cudaStream_t stream);

void dspark_draft_attention_forward_paged(const __half* q,               // [7, 8, 512] FP16
                                          const __half* swa_ring_all,    // [kDsparkMaxSlots, 256, 512] FP16
                                          const int32_t* d_slot_id,      // [1] int32 (slot in 0..7)
                                          const __half* block_kv,        // [7, 512] FP16
                                          const float* attn_sink,        // [8] FP32
                                          const int32_t* d_ctx_len,      // [1] int32
                                          int block_size,                // 7
                                          __half* o,                     // [7, 8, 512] FP16
                                          cudaStream_t stream);

// ============================================================================
// Multi-Slot Paged HCA Kernels (arbitrary per-token d_slot_ids[T] + d_positions[T]!)
// ============================================================================
void fused_kv_norm_rope_store_hca_paged(const __half* kv_in,
                                        const __half* kv_norm_w,
                                        const float* rope_hca_cs,
                                        const int32_t* d_slot_ids,
                                        const int32_t* d_positions,
                                        __half* swa_ring_all,
                                        int T, int kv_in_stride, int ring_slots,
                                        cudaStream_t stream,
                                        const int32_t* d_accepted_ptr = nullptr);

void hca_c128_compress_and_store_paged(const float* kv_score,
                                       const float* comp_ape,
                                       const float* comp_norm_w,
                                       const float* rope_hca_cs,
                                       const int32_t* d_slot_ids,
                                       const int32_t* d_positions,
                                       const HcaPagedKv& kv,
                                       int T,
                                       const PrefillSeqSpan* spans, int num_spans,
                                       cudaStream_t stream);

void hca_c128_write_ring_only_paged(const float* kv_score,
                                    const int32_t* d_slot_ids,
                                    const int32_t* d_positions,
                                    const HcaPagedKv& kv,
                                    int T,
                                    cudaStream_t stream);

void hca_attention_forward_paged(const __half* q,
                                 const HcaPagedKv& kv,
                                 const float* attn_sink,
                                 const int32_t* d_slot_ids,
                                 const int32_t* d_positions,
                                 int T,
                                 const PrefillSeqSpan* spans, int num_spans, // nullptr => batched decode (CUDA-Graph safe!)
                                 __half* o,
                                 HcaScratch& sc,
                                 cublasHandle_t cublas,
                                 cudaStream_t stream);

// Fast 128-token SWA Prefix Snapshot Save / Restore (< 6 us across all 37 HCA + 3 Draft layers!)
void kv_save_prefix_snapshot(__half* const hca_swa_rings[kNumHcaLayers],
                             __half* const draft_swa_rings[kDsparkNumStages],
                             __half* prefix_hca_snap,
                             __half* prefix_draft_snap,
                             int slot_id, int snap_id, int end_pos_exclusive,
                             bool save_draft, cudaStream_t stream);

void kv_restore_prefix_snapshot(__half* const hca_swa_rings[kNumHcaLayers],
                                __half* const draft_swa_rings[kDsparkNumStages],
                                const __half* prefix_hca_snap,
                                const __half* prefix_draft_snap,
                                int slot_id, int snap_id, int end_pos_exclusive,
                                bool restore_draft, cudaStream_t stream);

} // namespace ernie55
