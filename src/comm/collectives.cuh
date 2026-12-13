#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "common/config.h"
#include "runtime/runtime.h"

namespace ernie55 {

// Fixed block count for small CUDA-graph-capturable collectives (<= 512 KB)
constexpr int kSmallCommBlocks = 4;

struct SmallPeerTable {
    void*     stage0[kNumPingPongSlots][kQuadSize];
    void*     stage1[kNumPingPongSlots][kQuadSize];
    uint32_t* flag0[kQuadSize];
    uint32_t* flag1[kQuadSize];
    void*     tiny_stage[kNumPingPongSlots][kQuadSize];
};

struct P2pQuadPtrs {
    void* ptr[kQuadSize];
};

SmallPeerTable make_small_peer_table(const DualQuadRuntime& rt, int rank);

// ============================================================================
// Small CUDA-Graph-Capturable Collectives (<= 512 KB, single kernel launch!)
// ============================================================================

// Intra-Quad 4-GPU AllReduce FP16 (in-place on buf, count must be multiple of 8).
// Uses NVLink2 only (ZERO QPI traffic). ~9.6 - 23.7 us.
void quad_allreduce_fp16_small(const DualQuadRuntime& rt, int rank,
                               __half* buf, size_t count, cudaStream_t stream);

// Intra-Quad 4-GPU AllGather FP16: gathers [rows, local_cols] -> [rows, 4*local_cols].
// Works for contiguous 2D row-strided concat (e.g. fc1 [T, 512] -> [T, 2048])!
// Uses NVLink2 only (ZERO QPI traffic). ~9.5 us for M=8.
void quad_allgather_2d_fp16_small(const DualQuadRuntime& rt, int rank,
                                  const __half* local_in, __half* full_out,
                                  int rows, int local_cols, cudaStream_t stream);

// Dual-Quad 8-GPU Fused AllReduce FP16 (in-place on buf, count must be multiple of 32).
// Single kernel launch: Quad RS -> POSTED Remote-NUMA write -> Local-NUMA read -> Quad AG.
// 100% CUDA-graph capturable! ~29 us @ 32 KB, ~32 us @ 64 KB.
void dual_quad_allreduce_fp16_small(const DualQuadRuntime& rt, int rank,
                                    __half* buf, size_t count, cudaStream_t stream);

// Dual-Quad 8-GPU Small AllGather of arbitrary 16-byte-aligned slices (slice_bytes <= 128 KB).
// Single kernel launch, 100% CUDA-graph capturable! Used for 8-GPU query-sharded decode DSA (8.5 KB/rank).
void dual_quad_allgather_small_bytes(const DualQuadRuntime& rt, int rank,
                                     const void* local_in, void* full_out,
                                     size_t slice_bytes, cudaStream_t stream);

// 8-GPU Vocab-Sharded Global Argmax (M <= 16 rows, local_vocab = 25152).
// Computes exact global token ID on all 8 GPUs in ~15 us without gathering logits!
// 100% CUDA-graph capturable!
void dual_quad_argmax_fp16(const DualQuadRuntime& rt, int rank,
                           const __half* local_logits, int rows, int local_vocab,
                           int32_t* global_ids_out, cudaStream_t stream);

void dual_quad_argmax_fp32(const DualQuadRuntime& rt, int rank,
                           const float* local_logits, int rows, int local_vocab,
                           int32_t* global_ids_out, cudaStream_t stream);

// Fused DSpark Markov Greedy Step (embed lookup + base + dot(w2, emb) + 8-GPU exact argmax!)
// Eliminates global 100 KB FP32 logit write+read and cuts 4 launches -> 2 launches per step.
void dual_quad_markov_greedy_step(const DualQuadRuntime& rt, int rank,
                                  const __half* base_logits,
                                  const __half* markov_w1,
                                  const __half* markov_w2,
                                  const int32_t* d_prev_tok,
                                  int local_vocab,
                                  int32_t* d_out_tok,
                                  cudaStream_t stream);

// Fused DSpark Markov Stochastic Step (1-pass exact Gumbel-Max + saves scaled logits z = logit / T!)
// 100% CUDA-Graph capturable! Zero host syncs across all 7 Markov steps!
void dual_quad_markov_stochastic_step(const DualQuadRuntime& rt, int rank,
                                      const __half* base_logits,
                                      const __half* markov_w1,
                                      const __half* markov_w2,
                                      const int32_t* d_prev_tok,
                                      const float* d_inv_temp,
                                      const uint64_t* d_seed,
                                      int step_idx,
                                      int local_vocab,
                                      float* out_scaled_logits,
                                      int32_t* d_out_tok,
                                      cudaStream_t stream);

// Tiny 8-GPU scalar collectives (<= 32 elements, single-launch, healthy-PCIe-leader routed, Graph-safe!)
void dual_quad_tiny_allreduce_fp32_max(const DualQuadRuntime& rt, int rank,
                                       const float* d_in, float* d_out, int count,
                                       cudaStream_t stream);

void dual_quad_tiny_allreduce_fp32_sum(const DualQuadRuntime& rt, int rank,
                                       const float* d_in, float* d_out, int count,
                                       cudaStream_t stream);

void dual_quad_tiny_allreduce_int32_sum(const DualQuadRuntime& rt, int rank,
                                        const int32_t* d_in, int32_t* d_out, int count,
                                        cudaStream_t stream);

// Tiny 8-GPU AllGather of per-rank FP32 scalars (count_per_rank <= 8 -> 8 * count_per_rank ordered by rank 0..7)
void dual_quad_tiny_allgather_fp32(const DualQuadRuntime& rt, int rank,
                                   const float* d_in, float* d_out_8x, int count_per_rank,
                                   cudaStream_t stream);

// Radix histogram bin pair (8 bytes; 2 bins = 1 uint4) for bit-exact distributed top_k / top_p
struct alignas(8) BinSumCnt {
    float sum;
    uint32_t cnt;
};

// Small Dual-Quad 8-GPU AllReduce of BinSumCnt pairs (num_bins must be even, <= 65536 bins)
void dual_quad_allreduce_bins_small(const DualQuadRuntime& rt, int rank,
                                    BinSumCnt* buf, size_t num_bins,
                                    cudaStream_t stream);

// ============================================================================
// Large Prefill Collectives (> 512 KB, up to 32 MB, 2-shot NVLink + CE-DMA)
// ============================================================================

// Intra-Quad 4-GPU AllReduce FP16 (any size; dispatches small vs 2-shot 3-peer RS+AG).
void quad_allreduce_fp16(DualQuadRuntime& rt, int rank,
                         __half* buf, size_t count, int mb_slot, cudaStream_t stream);

// Intra-Quad 4-GPU 2D AllGather FP16 (any size; [rows, local_cols] -> [rows, 4*local_cols]).
void quad_allgather_2d_fp16(DualQuadRuntime& rt, int rank,
                            const __half* local_in, __half* full_out,
                            int rows, int local_cols, int mb_slot, cudaStream_t stream);

// Split 3-stage Full-Duplex 8-Chunk Pipelined Dual-Quad 8-GPU Large AllReduce FP16:
//   1. dual_quad_ar8_large_rs_d2h(rt, rank, buf, count, mb_slot)
//      (compute_stream runs Quad RS -> d2h_stream queues 8-chunk D2H)
//   2. rt.host_barrier()
//   3. dual_quad_ar8_large_enqueue_h2d(rt, rank, count, mb_slot)
//      (h2d_stream queues 8-chunk H2D waiting per-chunk on peer's D2H -> FULL-DUPLEX TX+RX!)
//   4. [Run other microbatch's compute on compute_stream -> hides BOTH D2H AND H2D!]
//   5. dual_quad_ar8_large_ag(rt, rank, buf, count, mb_slot)
//      (compute_stream waits on own H2D + D2H completion -> Add + 3-peer NVLink2 AG)
void dual_quad_ar8_large_rs_d2h(DualQuadRuntime& rt, int rank,
                                const __half* buf, size_t count, int mb_slot);

void dual_quad_ar8_large_enqueue_h2d(DualQuadRuntime& rt, int rank,
                                     size_t count, int mb_slot);

void dual_quad_ar8_large_ag(DualQuadRuntime& rt, int rank,
                            __half* buf, size_t count, int mb_slot);

void dual_quad_ar8_large_h2d_ag(DualQuadRuntime& rt, int rank,
                                __half* buf, size_t count, int mb_slot);

// Convenience unified Dual-Quad AR8 (dispatches small fused vs large 3-stage; must be called inside run_all).
void dual_quad_allreduce_fp16(DualQuadRuntime& rt, int rank,
                              __half* buf, size_t count, int mb_slot);

// 8-GPU AllGather of arbitrary contiguous per-rank slices (e.g., int32 DSA top-k indices or fp16 logits).
// Each rank supplies `slice_bytes` at `local_in`; writes `8 * slice_bytes` to `full_out` on all 8 GPUs.
// Must be called inside rt.run_all (uses host_barrier for cross-quad CE-DMA handoff).
void dual_quad_allgather_bytes(DualQuadRuntime& rt, int rank,
                               const void* local_in, void* full_out,
                               size_t slice_bytes, int mb_slot);

// ============================================================================
// Research-Prototype Fused Representation & Topology Collectives (Graph-safe!)
// ============================================================================

// Pillar 4 Decode (Paper 1 Prop 1 + Paper 2 Sec 5):
// Fused Direct-P2P routed_f32 Dual-Quad Reduce (exact FP32 cross-quad wire!) +
// 32-Byte Scalar sum_sq Quad AR4 + Local-Quarter RMSNorm -> fc2_in [T, 512] FP16!
// Replaces f32_to_fp16 + AR8(routed 32KB) + rmsnorm_slice_quad!
void dual_quad_routed_f32_rmsnorm_slice(const DualQuadRuntime& rt, int rank,
                                        P2pQuadPtrs routed_f32_peers,
                                        const __half* latent_norm_w,
                                        __half* fc2_in_out,
                                        int T, cudaStream_t stream);

// Pillar 4 Prefill (T > 8): Replaces dual_quad_ar8_large_ag + rmsnorm_slice_quad!
// Normalizes each rank's T/4 full 2048-dim rows in registers after H2D add,
// then pulls ONLY each rank's 512-col quarter directly into fc2_in [T, 512] (4x less NVLink2!).
void dual_quad_ar8_large_routed_rmsnorm_slice(DualQuadRuntime& rt, int rank,
                                              const __half* latent_norm_w,
                                              __half* fc2_in_out,
                                              int T, int mb_slot);

// Direct-P2P Zero-Stage0-Copy uint4 AR8 / AR4 with separate output buffer (keeps input read-only!)
void dual_quad_ar8_p2p_fp16(const DualQuadRuntime& rt, int rank,
                            P2pQuadPtrs in_peers, __half* dst_out,
                            size_t count, cudaStream_t stream);

void quad_ar4_p2p_fp16(const DualQuadRuntime& rt, int rank,
                       P2pQuadPtrs in_peers, __half* dst_out,
                       size_t count, cudaStream_t stream);

} // namespace ernie55
