#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "common/config.h"
#include "runtime/runtime.h"
#include "weights/model_weights.h"

namespace ernie55 {

// Embedding lookup on TP8 vocab-sharded table + AR8 + expand x4 mHC streams -> [T, 4, 4096]
void embed_tokens_expand_hc(DualQuadRuntime& rt, int rank,
                            const int32_t* d_token_ids, int T,
                            const __half* embed_local,
                            __half* out_hc, // [T, 4, 4096]
                            __half* tmp_embed, // [T, 4096] scratch
                            int mb_slot);

// Exact RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w (FP32 internal accumulation)
void rmsnorm_fp16(const __half* x, const __half* w, __half* y,
                  int rows, int cols, float eps, cudaStream_t stream);

// mHC Pre + Combine + RMSNorm:
//   residual: [T, 4, 4096] FP16
//   outputs:
//     normed_out: [T, 4096] FP16
//     post_out:   [T, 4] FP32
//     comb_out:   [T, 4, 4] FP32
//   scratch_mix:  [T, 24] FP32 (+ [T, 16384] FP32 when using small-batch FP32 path? No, fused!)
void mhc_pre_and_norm(const __half* residual,
                      const HcWeights& hc,
                      const __half* norm_w,
                      __half* normed_out,
                      float* post_out,
                      float* comb_out,
                      float* scratch_mix,   // [T, 24] FP32
                      float* scratch_sq,    // [T] FP32
                      float* scratch_part,  // [T, 16, 25] FP32 (only needed for T <= 64)
                      int T,
                      cublasHandle_t cublas,
                      cudaStream_t stream);

// mHC Post: R_out[t, i, d] = post[t, i] * x[t, d] + sum_j comb[t, j, i] * R[t, j, d]
void mhc_post(const __half* x,
              const __half* residual,
              const float* post,
              const float* comb,
              __half* out,
              int T,
              cudaStream_t stream);

// mHC Contract Head (eps_outside_sqrt=true) + Final RMSNorm: [T, 4, 4096] -> [T, 4096]
void mhc_contract_head_and_norm(const __half* residual,
                                const HcHeadWeights& head,
                                const __half* final_norm_w,
                                __half* out,
                                int T,
                                cudaStream_t stream);

// Mean across the 4 mHC streams for DSpark aux capture: [T, 4, 4096] -> [T, 4096]
void hc_mean_streams(const __half* residual, __half* out, int T, cudaStream_t stream);

// SiTU activation + multiply: input [T, 2*D] ([gate | up]) -> output [T, D]
//   beta = 4.0, linear_beta = 25.0
void situ_and_mul_fp16(const __half* gate_up, __half* out,
                       int rows, int D, cudaStream_t stream);

// Fused sigmoid gate multiply: out = x * fp16(sigmoid(fp32(gate))) (round_sigmoid=true)
// Supports strided gate (e.g., HCA [q_up | gate] where gate_stride = 5120, D = 1024).
void fused_sigmoid_mul_fp16(const __half* x, const __half* gate, __half* out,
                            int rows, int D, int gate_row_stride, cudaStream_t stream);

// Exact ERNIE 5.5 multimax activation (BF16-rounded intermediates, matches multimax.py!)
void multimax_fp16(const __half* x, const float* ranges, const float* ts,
                   __half* out, size_t n, cudaStream_t stream);

void multimax_fp32(const float* x, const float* ranges, const float* ts,
                   float* out, size_t n, cudaStream_t stream);

// VhaPostMix: heads [T, 8, D] FP16 -> latent [T, 16, D] FP16 (FP32 acc) -> AR8 -> out [T, 8, D]
void vha_proj_u_fp16(const __half* heads, const float* u_f32, __half* latent,
                     int T, int local_heads, int rank, int D, cudaStream_t stream);

void vha_apply_v_fp16(const __half* heads, const __half* latent, const float* v_f32,
                      __half* out, int T, int local_heads, int rank, int D, cudaStream_t stream);

// Refined Pillar 2: Fused VHA apply_v + optional Inverse YaRN RoPE on dims [448..511] in registers!
void vha_apply_v_inv_rope_fp16(const __half* heads, const __half* latent, const float* v_f32,
                               const float* rope_hca_cs, const int32_t* d_positions,
                               __half* out, int T, int local_heads, int rank, int D,
                               cudaStream_t stream);

// Elementwise add: dst[i] = a[i] + b[i]
void add_fp16(const __half* a, const __half* b, __half* dst, size_t n, cudaStream_t stream);

// Pillar 1 (1-Wave 64-CTA Zero-Comm Register Fusion + Paper 2 Sec 5 FP16 Weight Compression):
// Fuses mhc_post + optional DSpark aux mean + mhc_pre_project_rms + Sinkhorn + Combine + RMSNorm!
// Eliminates mhc_post_kernel (85 launches/step), eliminates R_new re-read, and halves hc.fn HBM read!
void mhc_post_and_pre_norm(const __half* x_global,       // [T, 4096] FP16
                           const __half* res_in,         // [T, 4, 4096] FP16 (R_old, read-only across CTAs!)
                           __half* res_out,              // [T, 4, 4096] FP16 (R_new, distinct from res_in!)
                           float* hc_post,               // [T, 4] FP32 (in: prev, out: next!)
                           float* hc_comb,               // [T, 16] FP32 (in: prev, out: next!)
                           const HcWeights& hc_next,     // next mHC weights
                           const __half* norm_w_next,    // [4096] FP16
                           __half* x_norm_out,           // [T, 4096] FP16
                           float* part64_scratch,        // [T, 64, 25] FP32
                           __half* aux_concat_base,      // optional [T, 12288] FP16
                           int aux_stage_idx,            // 0, 1, or 2
                           int T,
                           bool use_fp16_fn,
                           cudaStream_t stream,
                           float* scratch_mix = nullptr,
                           float* scratch_sq = nullptr,
                           cublasHandle_t cublas = nullptr);

} // namespace ernie55
