#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ernie55 {

// General linear projection: Y [M, N] = X [M, K] * W [N, K]^T (+ beta * Y)
// Dispatches to custom Volta HBM-saturated kernel for M <= 8 (or cuBLAS TensorOp for M > 8).
void linear_fp16_out_fp16(const __half* X, const __half* W, __half* Y,
                          int M, int N, int K,
                          cublasHandle_t cublas, cudaStream_t stream,
                          bool accumulate = false);

// Fused linear projection + round_sigmoid gate multiply (M <= 8 fast path; falls back for M > 8):
//   Y [M, N] = fp16(X * W^T) * fp16(sigmoid(fp32(gate[m, n])))
void linear_fp16_gated_out_fp16(const __half* X, const __half* W,
                                const __half* gate, __half* Y,
                                int M, int N, int K, int gate_row_stride,
                                cublasHandle_t cublas, cudaStream_t stream);

// General linear projection with FP32 output (e.g. router gate_weight, compressor wkv_gate, markov_w2)
void linear_fp16_out_fp32(const __half* X, const __half* W, float* Y,
                          int M, int N, int K,
                          cublasHandle_t cublas, cudaStream_t stream);

// Packed Volta HMMA.884 FP16 GEMM for lm_head [N/8, K/8, 8, 8] (M = 1..8) with optional fused multimax!
// Hits ~985-999 GB/s (97.4% HBM2 peak).
void lm_head_packed_fp16(const __half* X,          // [M, K] FP16 (M <= 8)
                         const __half* W_packed,   // [N/8, K/8, 8, 8] FP16
                         const float* mm_ranges,   // [4] FP32 (nullptr to skip multimax)
                         const float* mm_ts,       // [4] FP32
                         __half* out_fp16,         // [M, N] FP16 (if non-null)
                         float* out_fp32,          // [M, N] FP32 (if non-null)
                         int M, int N, int K,
                         cudaStream_t stream);

// Fused DSpark Markov refine step (M = 1):
//   step_logits[n] = base_logits[n] + dot(markov_w2[n, :], prev_embed[:])  (n = 0..local_vocab-1)
// Writes FP32 step_logits (and optionally finds local argmax in same pass).
void markov_add_bias_fp32(const __half* base_logits, // [local_vocab] FP16
                          const __half* prev_embed,  // [256] FP16
                          const __half* markov_w2,   // [local_vocab, 256] FP16
                          float* out_logits_fp32,    // [local_vocab] FP32
                          int local_vocab,
                          cudaStream_t stream);

// Batched per-head GEMM for MLA absorb:
//   q_nope [T, H, 192] * w_kc [H, 192, 512] -> q_abs [T, H, 512] (written directly into [T, H, 576] strided!)
void mla_absorb_q_nope(const __half* q_b_out, // [T, H, 256] (first 192 = q_nope)
                       const __half* w_kc,    // [H, 192, 512]
                       __half* q_all,         // [T, H, 576] (writes first 512)
                       int T, int H,
                       cublasHandle_t cublas, cudaStream_t stream);

// Batched per-head GEMM for MLA value un-absorb:
//   o_lat [T, H, 512] * w_vc [H, 256, 512]^T -> o_v [T, H, 256]
void mla_unabsorb_v(const __half* o_lat, // [T, H, 512]
                    const __half* w_vc,  // [H, 256, 512]
                    __half* o_v,         // [T, H, 256]
                    int T, int H,
                    cublasHandle_t cublas, cudaStream_t stream);

} // namespace ernie55
