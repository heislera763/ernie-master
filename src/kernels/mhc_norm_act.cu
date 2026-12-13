#include "kernels/mhc_norm_act.cuh"
#include "comm/collectives.cuh"
#include "common/cuda_utils.h"

#include <cmath>

namespace ernie55 {

namespace {

// ============================================================================
// 1. Vocab-Parallel Embedding Lookup & Expand x4 mHC Streams
// ============================================================================
__global__ void embed_local_lookup_kernel(const int32_t* __restrict__ token_ids,
                                          const __half* __restrict__ embed_local,
                                          __half* __restrict__ out,
                                          int T, int vocab_start, int vocab_end) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tok = token_ids[t];
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * kHiddenSize);
    constexpr int kVecs = kHiddenSize / 8; // 512
    if (tok >= vocab_start && tok < vocab_end) {
        const uint4* src = reinterpret_cast<const uint4*>(
            embed_local + static_cast<size_t>(tok - vocab_start) * kHiddenSize);
        for (int i = threadIdx.x; i < kVecs; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        uint4 zero{0, 0, 0, 0};
        for (int i = threadIdx.x; i < kVecs; i += blockDim.x) {
            dst[i] = zero;
        }
    }
}

__global__ void expand_hc4_kernel(const __half* __restrict__ in,
                                  __half* __restrict__ out,
                                  int T) {
    int t = blockIdx.x;
    if (t >= T) return;
    constexpr int kVecs = kHiddenSize / 8;
    const uint4* src = reinterpret_cast<const uint4*>(in + static_cast<size_t>(t) * kHiddenSize);
    uint4* dst_base = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * kHcFlatDim);
    for (int i = threadIdx.x; i < kVecs; i += blockDim.x) {
        uint4 v = src[i];
        dst_base[0 * kVecs + i] = v;
        dst_base[1 * kVecs + i] = v;
        dst_base[2 * kVecs + i] = v;
        dst_base[3 * kVecs + i] = v;
    }
}

// ============================================================================
// 2. Exact RMSNorm (FP32 accumulation, vectorized half2/uint4)
// ============================================================================
__global__ void rmsnorm_fp16_kernel(const __half* __restrict__ x,
                                    const __half* __restrict__ w,
                                    __half* __restrict__ y,
                                    int rows, int cols, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int vecs = cols / 8;
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * cols);
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    uint4* yr = reinterpret_cast<uint4*>(y + static_cast<size_t>(r) * cols);

    float sum_sq = 0.0f;
    for (int i = tid; i < vecs; i += nthreads) {
        uint4 v = xr[i];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h[j]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }

    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(mask, sum_sq, off);
    __shared__ float s_sum[32];
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_sum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (nthreads >> 5)) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    for (int i = tid; i < vecs; i += nthreads) {
        uint4 xv = xr[i];
        uint4 wv = wr[i];
        uint4 ov;
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 wf = __half22float2(wh[j]);
            oh[j] = __floats2half2_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        yr[i] = ov;
    }
}

// ============================================================================
// 3. mHC Pre (FP32 projection + eps_outside_sqrt + 20-iter Sinkhorn + Combine + RMSNorm)
// ============================================================================

// Small-batch (T <= 8): Shared-Weight Multi-Token FP32 projection + squared norm partials!
// Loads hc.fn [24, 16384] (1.57 MB) EXACTLY ONCE across all T <= 8 tokens (8x less HBM traffic!).
// Grid: (16 splits, 12 N-groups of 2 channels = 192 CTAs), Block: 256 threads (1024 K/split)
template <int T_MAX>
__global__ void mhc_project_rms_multi_kernel(
    const __half* __restrict__ residual, // [T, 16384]
    const float* __restrict__ fn,        // [24, 16384]
    float* __restrict__ partials,        // [T, 16, 25]
    int T) {
    const int split = blockIdx.x; // 0..15 (each split = 1024 K elements)
    const int grp   = blockIdx.y; // 0..11 (each grp = 2 output channels of 24)
    const int tid   = threadIdx.x; // 0..255
    const int k_base = split * 1024 + tid * 4;

    // Load 2 rows of hc.fn ONCE (8x reuse for M=8!)
    const float4 w0 = *reinterpret_cast<const float4*>(
        fn + static_cast<size_t>(grp * 2 + 0) * kHcFlatDim + k_base);
    const float4 w1 = *reinterpret_cast<const float4*>(
        fn + static_cast<size_t>(grp * 2 + 1) * kHcFlatDim + k_base);

    float acc0[T_MAX];
    float acc1[T_MAX];
    float sq[T_MAX];
#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(
                residual + static_cast<size_t>(t) * kHcFlatDim + k_base));
            const __half2* xh2 = reinterpret_cast<const __half2*>(&xv);
            float2 f0 = __half22float2(xh2[0]);
            float2 f1 = __half22float2(xh2[1]);
            acc0[t] = fmaf(w0.w, f1.y, fmaf(w0.z, f1.x, fmaf(w0.y, f0.y, w0.x * f0.x)));
            acc1[t] = fmaf(w1.w, f1.y, fmaf(w1.z, f1.x, fmaf(w1.y, f0.y, w1.x * f0.x)));
            sq[t] = (grp == 0) ? (f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y) : 0.0f;
        } else {
            acc0[t] = 0.0f;
            acc1[t] = 0.0f;
            sq[t]   = 0.0f;
        }
    }

    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            acc0[t] += __shfl_down_sync(mask, acc0[t], off);
            acc1[t] += __shfl_down_sync(mask, acc1[t], off);
            if (grp == 0) sq[t] += __shfl_down_sync(mask, sq[t], off);
        }
    }

    __shared__ float s_acc[8][T_MAX][3];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            s_acc[warp][t][0] = acc0[t];
            s_acc[warp][t][1] = acc1[t];
            if (grp == 0) s_acc[warp][t][2] = sq[t];
        }
    }
    __syncthreads();

    // Parallel store across warp 0: lane = t * 3 + c (up to 8 * 3 = 24 lanes!)
    if (warp == 0 && lane < T * 3) {
        const int t = lane / 3;
        const int c = lane % 3;
        if (c < 2 || grp == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_acc[w][t][c];
            float* out = partials + (static_cast<size_t>(t) * 16 + split) * 25;
            if (c < 2) out[grp * 2 + c] = sum;
            else       out[24] = sum;
        }
    }
}

// Large-batch (T > 64): mean square over flattened 16384 dims
__global__ void mhc_sq_mean_kernel(const __half* __restrict__ residual,
                                   float* __restrict__ sq_mean,
                                   int T) {
    int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    constexpr int kVecs = kHcFlatDim / 8; // 2048
    const uint4* xr = reinterpret_cast<const uint4*>(
        residual + static_cast<size_t>(tok) * kHcFlatDim);
    float sum_sq = 0.0f;
    for (int i = tid; i < kVecs; i += nthreads) {
        uint4 v = xr[i];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h[j]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(mask, sum_sq, off);
    __shared__ float s_sum[32];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (nthreads >> 5)) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) sq_mean[tok] = v / static_cast<float>(kHcFlatDim);
    }
}

// Fused Sinkhorn (20 iters) + mHC Combine + Exact RMSNorm!
// One CTA (256 threads) per token!
// Matches mhc_sm70.py + exact_rms_norm bit-for-bit (including eps_outside_sqrt=true)!
template <bool FromSplitK>
__global__ void mhc_finalize_combine_norm_kernel(
    const __half* __restrict__ residual, // [T, 4, 4096]
    const float* __restrict__ mix_or_part, // [T, 24] or [T, 16, 25]
    const float* __restrict__ sq_mean,     // [T] (only when !FromSplitK)
    const float* __restrict__ hc_scale,    // [3]
    const float* __restrict__ hc_base,     // [24]
    const __half* __restrict__ norm_w,     // [4096]
    __half* __restrict__ normed_out,       // [T, 4096]
    float* __restrict__ post_out,          // [T, 4]
    float* __restrict__ comb_out,          // [T, 16]
    int T) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x;

    __shared__ float s_mix[25];
    __shared__ float s_pre[4];

    // Warp 0 (lanes 0..24) reduces all 25 split-K channels in PARALLEL,
    // then lanes 0..15 run 20-iter 4x4 Sinkhorn in PARALLEL via warp shuffles,
    // while lanes 16..19 compute s_pre[0..3] and post_out[0..3] in PARALLEL!
    if (tid < 32) {
        if constexpr (FromSplitK) {
            if (tid < 25) {
                const float* p = mix_or_part + static_cast<size_t>(tok) * 16 * 25 + tid;
                float sum = 0.0f;
#pragma unroll
                for (int s = 0; s < 16; ++s) sum += p[s * 25];
                s_mix[tid] = sum;
            }
        } else {
            if (tid < 24) {
                s_mix[tid] = mix_or_part[static_cast<size_t>(tok) * 24 + tid];
            } else if (tid == 24) {
                s_mix[24] = sq_mean[tok];
            }
        }
        __syncwarp();

        const float sq_val = FromSplitK ? (s_mix[24] * (1.0f / static_cast<float>(kHcFlatDim))) : s_mix[24];
        // eps_outside_sqrt = true!
        const float rms_inv = 1.0f / (sqrtf(sq_val) + kRmsNormEps);

        if (tid < 16) {
            // 16-lane parallel 4x4 Sinkhorn (lane = j * 4 + k, row = lane >> 2, col = lane & 3)
            constexpr unsigned kMask16 = 0x0000ffffu;
            float v = s_mix[8 + tid] * rms_inv * hc_scale[2] + hc_base[8 + tid];
            float rmax = fmaxf(v, __shfl_xor_sync(kMask16, v, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(kMask16, rmax, 2));
            float c = __expf(v - rmax);
            float rsum = c + __shfl_xor_sync(kMask16, c, 1);
            rsum += __shfl_xor_sync(kMask16, rsum, 2);
            c = __fdividef(c, rsum) + kHcEps;

            // First col norm
            float csum = c + __shfl_xor_sync(kMask16, c, 4);
            csum += __shfl_xor_sync(kMask16, csum, 8);
            c = __fdividef(c, csum + kHcEps);

            // Remaining 19 Sinkhorn iterations
#pragma unroll
            for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
                float rs = c + __shfl_xor_sync(kMask16, c, 1);
                rs += __shfl_xor_sync(kMask16, rs, 2);
                c = __fdividef(c, rs + kHcEps);
                float cs = c + __shfl_xor_sync(kMask16, c, 4);
                cs += __shfl_xor_sync(kMask16, cs, 8);
                c = __fdividef(c, cs + kHcEps);
            }
            comb_out[static_cast<size_t>(tok) * 16 + tid] = c;
        } else if (tid < 20) {
            const int j = tid - 16;
            float v_pre = s_mix[j] * rms_inv * hc_scale[0] + hc_base[j];
            s_pre[j] = __fdividef(1.0f, 1.0f + __expf(-v_pre)) + kHcEps;
            float v_post = s_mix[4 + j] * rms_inv * hc_scale[1] + hc_base[4 + j];
            post_out[static_cast<size_t>(tok) * 4 + j] = __fdividef(kHcPostMult, 1.0f + __expf(-v_post));
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];

    // Combine 4 streams into registers + compute exact FP16-rounded layer_input sq sum -> RMSNorm!
    // Each of 256 threads owns 2 uint4 vectors = 16 elements of hidden_size=4096!
    const uint4* r0 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 0) * kHiddenSize);
    const uint4* r1 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 1) * kHiddenSize);
    const uint4* r2 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 2) * kHiddenSize);
    const uint4* r3 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 3) * kHiddenSize);
    const uint4* wr = reinterpret_cast<const uint4*>(norm_w);
    uint4* yr = reinterpret_cast<uint4*>(normed_out + static_cast<size_t>(tok) * kHiddenSize);

    // 256 threads * 2 vecs = 512 vecs = 4096 exact!
    uint4 comb_reg[2];
    float sum_sq = 0.0f;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int i = tid + u * 256;
        uint4 v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
        const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
        const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
        __half2* ho = reinterpret_cast<__half2*>(&comb_reg[u]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a0 = __half22float2(h0[j]);
            float2 a1 = __half22float2(h1[j]);
            float2 a2 = __half22float2(h2[j]);
            float2 a3 = __half22float2(h3[j]);
            float cx = p0 * a0.x + p1 * a1.x + p2 * a2.x + p3 * a3.x;
            float cy = p0 * a0.y + p1 * a1.y + p2 * a2.y + p3 * a3.y;
            // Match exact FP16 boundary between mhc_combine and exact_rms_norm!
            __half2 ch = __floats2half2_rn(cx, cy);
            ho[j] = ch;
            float2 cf = __half22float2(ch);
            sum_sq += cf.x * cf.x + cf.y * cf.y;
        }
    }

    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(mask, sum_sq, off);
    __shared__ float s_sum[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(kHiddenSize) + kRmsNormEps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int i = tid + u * 256;
        uint4 wv = wr[i];
        uint4 ov;
        const __half2* ch = reinterpret_cast<const __half2*>(&comb_reg[u]);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cf = __half22float2(ch[j]);
            float2 wf = __half22float2(wh[j]);
            oh[j] = __floats2half2_rn(cf.x * inv_rms * wf.x, cf.y * inv_rms * wf.y);
        }
        yr[i] = ov;
    }
}

// ============================================================================
// 4. mHC Post: R_out[t, i, d] = post[t, i] * x[t, d] + sum_j comb[t, j*4 + i] * R[t, j, d]
// ============================================================================
__global__ void mhc_post_kernel(const __half* __restrict__ x,
                                const __half* __restrict__ residual,
                                const float* __restrict__ post,
                                const float* __restrict__ comb,
                                __half* __restrict__ out,
                                int T) {
    // Grid: (T, 4) -> each CTA handles 1024 hidden dims (128 uint4 vecs) with 128 threads!
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int vec_idx = blockIdx.y * 128 + threadIdx.x; // 0..511 (x8 = 0..4095)

    float p[4];
    float C[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = post[tok * 4 + i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            C[j][i] = comb[tok * 16 + j * 4 + i];
        }
    }

    uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * kHiddenSize)[vec_idx];
    uint4 rv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        rv[j] = reinterpret_cast<const uint4*>(
            residual + (static_cast<size_t>(tok) * 4 + j) * kHiddenSize)[vec_idx];
    }

    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
    float2 xf[4], rf[4][4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        xf[u] = __half22float2(xh[u]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rf[j][u] = __half22float2(reinterpret_cast<const __half2*>(&rv[j])[u]);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 ov;
        __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float ax = fmaf(p[i], xf[u].x, C[0][i] * rf[0][u].x);
            float ay = fmaf(p[i], xf[u].y, C[0][i] * rf[0][u].y);
            ax = fmaf(C[1][i], rf[1][u].x, ax);
            ay = fmaf(C[1][i], rf[1][u].y, ay);
            ax = fmaf(C[2][i], rf[2][u].x, ax);
            ay = fmaf(C[2][i], rf[2][u].y, ay);
            ax = fmaf(C[3][i], rf[3][u].x, ax);
            ay = fmaf(C[3][i], rf[3][u].y, ay);
            oh[u] = __floats2half2_rn(ax, ay);
        }
        reinterpret_cast<uint4*>(
            out + (static_cast<size_t>(tok) * 4 + i) * kHiddenSize)[vec_idx] = ov;
    }
}

// ============================================================================
// 5. mHC Contract Head (eps_outside_sqrt=true) + Final RMSNorm
// ============================================================================
__global__ void mhc_contract_head_norm_kernel(
    const __half* __restrict__ residual, // [T, 4, 4096]
    const float* __restrict__ fn,        // [4, 16384]
    const float* __restrict__ base,      // [4]
    const float* __restrict__ scale,     // [1]
    const __half* __restrict__ norm_w,   // [4096]
    __half* __restrict__ out,            // [T, 4096]
    int T) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x; // 256 threads
    const __half* x_row = residual + static_cast<size_t>(tok) * kHcFlatDim;

    float sum_sq = 0.0f;
    float mix[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // 16384 / 4 = 4096 float4s -> 16 iterations per thread
    for (int k = tid * 4; k < kHcFlatDim; k += 256 * 4) {
        const __half2* h2 = reinterpret_cast<const __half2*>(x_row + k);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        sum_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float4 w = *reinterpret_cast<const float4*>(fn + static_cast<size_t>(m) * kHcFlatDim + k);
            mix[m] += w.x * f0.x + w.y * f0.y + w.z * f1.x + w.w * f1.y;
        }
    }

    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(mask, sum_sq, off);
#pragma unroll
        for (int m = 0; m < 4; ++m) mix[m] += __shfl_down_sync(mask, mix[m], off);
    }
    __shared__ float s_red[8][5];
    __shared__ float s_pre[4];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        for (int m = 0; m < 4; ++m) s_red[warp][m] = mix[m];
        s_red[warp][4] = sum_sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_sq = 0.0f;
        float tot_m[4] = {0, 0, 0, 0};
        for (int w = 0; w < 8; ++w) {
            tot_sq += s_red[w][4];
            for (int m = 0; m < 4; ++m) tot_m[m] += s_red[w][m];
        }
        float rms_inv = 1.0f / (sqrtf(tot_sq / static_cast<float>(kHcFlatDim)) + kRmsNormEps);
        float sc = scale[0];
        for (int m = 0; m < 4; ++m) {
            float v = tot_m[m] * rms_inv * sc + base[m];
            s_pre[m] = 1.0f / (1.0f + expf(-v)) + kHcEps;
        }
    }
    __syncthreads();

    // Combine + final RMSNorm (256 threads x 2 uint4s = 4096)
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const uint4* r0 = reinterpret_cast<const uint4*>(x_row + 0 * kHiddenSize);
    const uint4* r1 = reinterpret_cast<const uint4*>(x_row + 1 * kHiddenSize);
    const uint4* r2 = reinterpret_cast<const uint4*>(x_row + 2 * kHiddenSize);
    const uint4* r3 = reinterpret_cast<const uint4*>(x_row + 3 * kHiddenSize);
    const uint4* wr = reinterpret_cast<const uint4*>(norm_w);
    uint4* yr = reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * kHiddenSize);

    uint4 comb_reg[2];
    float y_sq = 0.0f;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int i = tid + u * 256;
        uint4 v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
        const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
        const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
        __half2* ho = reinterpret_cast<__half2*>(&comb_reg[u]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a0 = __half22float2(h0[j]);
            float2 a1 = __half22float2(h1[j]);
            float2 a2 = __half22float2(h2[j]);
            float2 a3 = __half22float2(h3[j]);
            __half2 ch = __floats2half2_rn(
                p0 * a0.x + p1 * a1.x + p2 * a2.x + p3 * a3.x,
                p0 * a0.y + p1 * a1.y + p2 * a2.y + p3 * a3.y);
            ho[j] = ch;
            float2 cf = __half22float2(ch);
            y_sq += cf.x * cf.x + cf.y * cf.y;
        }
    }
    for (int off = 16; off > 0; off >>= 1) y_sq += __shfl_down_sync(mask, y_sq, off);
    if (lane == 0) s_red[warp][0] = y_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane][0] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_red[0][0] = rsqrtf(v / static_cast<float>(kHiddenSize) + kRmsNormEps);
    }
    __syncthreads();
    const float inv_rms = s_red[0][0];

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int i = tid + u * 256;
        uint4 wv = wr[i];
        uint4 ov;
        const __half2* ch = reinterpret_cast<const __half2*>(&comb_reg[u]);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cf = __half22float2(ch[j]);
            float2 wf = __half22float2(wh[j]);
            oh[j] = __floats2half2_rn(cf.x * inv_rms * wf.x, cf.y * inv_rms * wf.y);
        }
        yr[i] = ov;
    }
}

// ============================================================================
// 6. Mean of 4 mHC streams (for DSpark target aux capture at layers 40,41,42)
// ============================================================================
__global__ void hc_mean_streams_kernel(const __half* __restrict__ residual,
                                       __half* __restrict__ out,
                                       int T) {
    int tok = blockIdx.x;
    if (tok >= T) return;
    constexpr int kVecs = kHiddenSize / 8;
    const uint4* r0 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 0) * kHiddenSize);
    const uint4* r1 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 1) * kHiddenSize);
    const uint4* r2 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 2) * kHiddenSize);
    const uint4* r3 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 3) * kHiddenSize);
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * kHiddenSize);
    for (int i = threadIdx.x; i < kVecs; i += blockDim.x) {
        uint4 v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
        uint4 ov;
        const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
        const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
        __half2* ho = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a0 = __half22float2(h0[j]);
            float2 a1 = __half22float2(h1[j]);
            float2 a2 = __half22float2(h2[j]);
            float2 a3 = __half22float2(h3[j]);
            ho[j] = __floats2half2_rn(0.25f * (a0.x + a1.x + a2.x + a3.x),
                                      0.25f * (a0.y + a1.y + a2.y + a3.y));
        }
        dst[i] = ov;
    }
}

// ============================================================================
// 7. SiTU + Mul, Fused Sigmoid Mul, Multimax, VhaPostMix, Add
// ============================================================================
__device__ __forceinline__ float situ_elem(float gate, float up) {
    float g = kSituBeta * tanhf(gate * (1.0f / kSituBeta)) * (1.0f / (1.0f + expf(-gate)));
    float u = kSituLinearBeta * tanhf(up * (1.0f / kSituLinearBeta));
    return g * u;
}

__global__ void situ_and_mul_fp16_kernel(const __half* __restrict__ gate_up,
                                         __half* __restrict__ out,
                                         int rows, int D) {
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    int r = static_cast<int>(idx / D);
    int c = static_cast<int>(idx % D);
    const __half* row_ptr = gate_up + static_cast<size_t>(r) * (2 * D);
    float g = __half2float(row_ptr[c]);
    float u = __half2float(row_ptr[D + c]);
    out[idx] = __float2half_rn(situ_elem(g, u));
}

__global__ void fused_sigmoid_mul_fp16_kernel(const __half* __restrict__ x,
                                              const __half* __restrict__ gate,
                                              __half* __restrict__ out,
                                              int rows, int D, int gate_row_stride) {
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    int r = static_cast<int>(idx / D);
    int c = static_cast<int>(idx % D);
    float xv = __half2float(x[idx]);
    float gv = __half2float(gate[static_cast<size_t>(r) * gate_row_stride + c]);
    // round_sigmoid=true: match exact FP16 rounding of sigmoid before multiply!
    float sig = __half2float(__float2half_rn(1.0f / (1.0f + expf(-gv))));
    out[idx] = __float2half_rn(xv * sig);
}

__device__ __forceinline__ float round_bf16_f32(float v) {
    if (v != v) return v; // preserve NaN
    uint32_t bits = __float_as_uint(v);
    bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float relu_f32(float v) {
    return (v != v) ? v : fmaxf(v, 0.0f);
}

__device__ __forceinline__ float apply_multimax_f32(float x,
                                                    float r0, float r1, float r2, float r3,
                                                    float t0, float t1, float t2, float t3) {
    float lo  = round_bf16_f32(relu_f32(r0 - x));
    float hi  = round_bf16_f32(relu_f32(x - r1));
    float lo2 = round_bf16_f32(relu_f32(r2 - x));
    float hi2 = round_bf16_f32(relu_f32(x - r3));
    float out = round_bf16_f32(x + round_bf16_f32(t0 * lo));
    out = round_bf16_f32(out + round_bf16_f32(t1 * hi));
    out = round_bf16_f32(out + round_bf16_f32(t2 * round_bf16_f32(lo2 * lo2)));
    out = round_bf16_f32(out + round_bf16_f32(t3 * round_bf16_f32(hi2 * hi2)));
    return out;
}

template <typename T>
__global__ void multimax_kernel(const T* __restrict__ x,
                                const float* __restrict__ ranges,
                                const float* __restrict__ ts,
                                T* __restrict__ out,
                                size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    float r0 = ranges[0], r1 = ranges[1], r2 = ranges[2], r3 = ranges[3];
    float t0 = ts[0], t1 = ts[1], t2 = ts[2], t3 = ts[3];
    float v;
    if constexpr (std::is_same_v<T, __half>) v = __half2float(x[i]);
    else v = x[i];
    float res = apply_multimax_f32(v, r0, r1, r2, r3, t0, t1, t2, t3);
    if constexpr (std::is_same_v<T, __half>) out[i] = __float2half_rn(res);
    else out[i] = res;
}

// VhaPostMix: proj U -> [T, R=16, D] FP16 (FP32 accumulation, half2 vectorized!)
// Grid: (T, (D/2) / 128), Block: 128 threads (each thread handles 2 contiguous columns -> 4B coalesced!)
__global__ void vha_proj_u_kernel(const __half* __restrict__ heads, // [T, 8, D]
                                  const float* __restrict__ u_f32,  // [8, 16]
                                  __half* __restrict__ latent,      // [T, 16, D]
                                  int T, int D) {
    const int t = blockIdx.x;
    const int d2 = blockIdx.y * blockDim.x + threadIdx.x; // 0 .. D/2 - 1
    const int D2 = D >> 1;
    if (t >= T || d2 >= D2) return;

    __shared__ float s_u[8][16];
    if (threadIdx.x < 128) s_u[threadIdx.x >> 4][threadIdx.x & 15] = u_f32[threadIdx.x];
    __syncthreads();

    float2 h_val[8];
    const __half2* h_base = reinterpret_cast<const __half2*>(heads + static_cast<size_t>(t) * 8 * D) + d2;
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        h_val[hh] = __half22float2(__ldg(h_base + hh * D2));
    }
    __half2* l_base = reinterpret_cast<__half2*>(latent + static_cast<size_t>(t) * 16 * D) + d2;
#pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
        float ax = 0.0f, ay = 0.0f;
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            float u = s_u[hh][rr];
            ax = fmaf(u, h_val[hh].x, ax);
            ay = fmaf(u, h_val[hh].y, ay);
        }
        l_base[rr * D2] = __floats2half2_rn(ax, ay);
    }
}

// VhaPostMix: out = heads + V @ latent (FP32 accumulation -> FP16, half2 vectorized!)
__global__ void vha_apply_v_kernel(const __half* __restrict__ heads,  // [T, 8, D]
                                   const __half* __restrict__ latent, // [T, 16, D]
                                   const float* __restrict__ v_f32,   // [8, 16]
                                   __half* __restrict__ out,          // [T, 8, D]
                                   int T, int D) {
    const int t = blockIdx.x;
    const int d2 = blockIdx.y * blockDim.x + threadIdx.x;
    const int D2 = D >> 1;
    if (t >= T || d2 >= D2) return;

    __shared__ float s_v[8][16];
    if (threadIdx.x < 128) s_v[threadIdx.x >> 4][threadIdx.x & 15] = v_f32[threadIdx.x];
    __syncthreads();

    float2 l_val[16];
    const __half2* l_base = reinterpret_cast<const __half2*>(latent + static_cast<size_t>(t) * 16 * D) + d2;
#pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
        l_val[rr] = __half22float2(__ldg(l_base + rr * D2));
    }
    const __half2* h_base = reinterpret_cast<const __half2*>(heads + static_cast<size_t>(t) * 8 * D) + d2;
    __half2* o_base = reinterpret_cast<__half2*>(out + static_cast<size_t>(t) * 8 * D) + d2;
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        float2 acc = __half22float2(__ldg(h_base + hh * D2));
#pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            float v = s_v[hh][rr];
            acc.x = fmaf(v, l_val[rr].x, acc.x);
            acc.y = fmaf(v, l_val[rr].y, acc.y);
        }
        o_base[hh * D2] = __floats2half2_rn(acc.x, acc.y);
    }
}

// Fused VHA apply_v + Inverse YaRN RoPE on dims [448..511] in registers (eliminates inv_rope kernel + HBM pass!)
__global__ void vha_apply_v_inv_rope_kernel(const __half* __restrict__ heads,    // [T, 8, 512]
                                            const __half* __restrict__ latent,   // [T, 16, 512]
                                            const float* __restrict__ v_f32,     // [8, 16]
                                            const float* __restrict__ rope_cs,   // [max_pos, 64]
                                            const int32_t* __restrict__ d_positions,
                                            __half* __restrict__ out,            // [T, 8, 512]
                                            int T) {
    constexpr int D = kHcaHeadDim; // 512
    constexpr int D2 = D >> 1;     // 256
    const int t = blockIdx.x;
    const int d2 = blockIdx.y * blockDim.x + threadIdx.x; // 0..255
    if (t >= T || d2 >= D2) return;

    __shared__ float s_v[8][16];
    if (threadIdx.x < 128) s_v[threadIdx.x >> 4][threadIdx.x & 15] = v_f32[threadIdx.x];
    __syncthreads();

    float2 l_val[16];
    const __half2* l_base = reinterpret_cast<const __half2*>(latent + static_cast<size_t>(t) * 16 * D) + d2;
#pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
        l_val[rr] = __half22float2(__ldg(l_base + rr * D2));
    }

    const bool is_rope = (d2 >= (kHcaQkNopeDim >> 1)); // d2 >= 224 => dims [448..511]
    float cos_v = 1.0f, sin_v = 0.0f;
    if (is_rope) {
        const int pos = d_positions[t];
        const int pair = d2 - (kHcaQkNopeDim >> 1); // 0..31
        const float* f = rope_cs + static_cast<size_t>(pos) * 64;
        cos_v = f[pair * 2];
        sin_v = f[pair * 2 + 1];
    }

    const __half2* h_base = reinterpret_cast<const __half2*>(heads + static_cast<size_t>(t) * 8 * D) + d2;
    __half2* o_base = reinterpret_cast<__half2*>(out + static_cast<size_t>(t) * 8 * D) + d2;
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        float2 acc = __half22float2(__ldg(h_base + hh * D2));
#pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            float v = s_v[hh][rr];
            acc.x = fmaf(v, l_val[rr].x, acc.x);
            acc.y = fmaf(v, l_val[rr].y, acc.y);
        }
        __half2 hsum = __floats2half2_rn(acc.x, acc.y);
        if (is_rope) {
            float2 s = __half22float2(hsum);
            o_base[hh * D2] = __floats2half2_rn(s.x * cos_v + s.y * sin_v,
                                                s.y * cos_v - s.x * sin_v);
        } else {
            o_base[hh * D2] = hsum;
        }
    }
}

__global__ void add_fp16_kernel(const __half* __restrict__ a,
                                const __half* __restrict__ b,
                                __half* __restrict__ dst,
                                size_t n_vec) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= n_vec) return;
    uint4 va = reinterpret_cast<const uint4*>(a)[i];
    uint4 vb = reinterpret_cast<const uint4*>(b)[i];
    uint4 vo;
    const __half2* ha = reinterpret_cast<const __half2*>(&va);
    const __half2* hb = reinterpret_cast<const __half2*>(&vb);
    __half2* ho = reinterpret_cast<__half2*>(&vo);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fa = __half22float2(ha[j]);
        float2 fb = __half22float2(hb[j]);
        ho[j] = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
    }
    reinterpret_cast<uint4*>(dst)[i] = vo;
}

} // namespace

void embed_tokens_expand_hc(DualQuadRuntime& rt, int rank,
                            const int32_t* d_token_ids, int T,
                            const __half* embed_local,
                            __half* out_hc,
                            __half* tmp_embed,
                            int mb_slot) {
    if (T <= 0) return;
    cudaStream_t stream = rt.gpu(rank).compute_stream;
    int vstart = rank * kVocabPerRank;
    int vend = vstart + kVocabPerRank;
    embed_local_lookup_kernel<<<T, 256, 0, stream>>>(
        d_token_ids, embed_local, tmp_embed, T, vstart, vend);
    dual_quad_allreduce_fp16(rt, rank, tmp_embed, static_cast<size_t>(T) * kHiddenSize, mb_slot);
    expand_hc4_kernel<<<T, 256, 0, stream>>>(tmp_embed, out_hc, T);
}

void rmsnorm_fp16(const __half* x, const __half* w, __half* y,
                  int rows, int cols, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (cols >= 2048) ? 256 : 128;
    rmsnorm_fp16_kernel<<<rows, threads, 0, stream>>>(x, w, y, rows, cols, eps);
}

void mhc_pre_and_norm(const __half* residual,
                      const HcWeights& hc,
                      const __half* norm_w,
                      __half* normed_out,
                      float* post_out,
                      float* comb_out,
                      float* scratch_mix,
                      float* scratch_sq,
                      float* scratch_part,
                      int T,
                      cublasHandle_t cublas,
                      cudaStream_t stream) {
    if (T <= 0) return;
    if (T == 1) {
        dim3 grid(16, 12);
        mhc_project_rms_multi_kernel<1><<<grid, 256, 0, stream>>>(
            residual, hc.fn, scratch_part, 1);
        mhc_finalize_combine_norm_kernel<true><<<1, 256, 0, stream>>>(
            residual, scratch_part, nullptr, hc.scale, hc.base, norm_w,
            normed_out, post_out, comb_out, 1);
    } else if (T <= 8) {
        // Shared-weight multi-token FP32 projection: reads hc.fn ONCE across all T<=8 tokens!
        dim3 grid(16, 12);
        mhc_project_rms_multi_kernel<8><<<grid, 256, 0, stream>>>(
            residual, hc.fn, scratch_part, T);
        mhc_finalize_combine_norm_kernel<true><<<T, 256, 0, stream>>>(
            residual, scratch_part, nullptr, hc.scale, hc.base, norm_w,
            normed_out, post_out, comb_out, T);
    } else {
        // Batched & Prefill (T > 8): exact sq_mean + TensorOp FP16->FP32 GEMM (reads hc.fn_fp16 ONCE!)
        mhc_sq_mean_kernel<<<T, 256, 0, stream>>>(residual, scratch_sq, T);
        const float alpha = 1.0f, beta = 0.0f;
        // Row-major: scratch_mix [T, 24] = residual [T, 16384] * hc.fn_fp16^T [16384, 24]
        // Col-major: [24, T] = [24, 16384] * [16384, T]
        CHECK_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            kHcMixDim, T, kHcFlatDim,
            &alpha,
            hc.fn_fp16, CUDA_R_16F, kHcFlatDim,
            residual,   CUDA_R_16F, kHcFlatDim,
            &beta,
            scratch_mix, CUDA_R_32F, kHcMixDim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        mhc_finalize_combine_norm_kernel<false><<<T, 256, 0, stream>>>(
            residual, scratch_mix, scratch_sq, hc.scale, hc.base, norm_w,
            normed_out, post_out, comb_out, T);
    }
}

void mhc_post(const __half* x,
              const __half* residual,
              const float* post,
              const float* comb,
              __half* out,
              int T,
              cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(T, 4);
    mhc_post_kernel<<<grid, 128, 0, stream>>>(x, residual, post, comb, out, T);
}

void mhc_contract_head_and_norm(const __half* residual,
                                const HcHeadWeights& head,
                                const __half* final_norm_w,
                                __half* out,
                                int T,
                                cudaStream_t stream) {
    if (T <= 0) return;
    mhc_contract_head_norm_kernel<<<T, 256, 0, stream>>>(
        residual, head.fn, head.base, head.scale, final_norm_w, out, T);
}

void hc_mean_streams(const __half* residual, __half* out, int T, cudaStream_t stream) {
    if (T <= 0) return;
    hc_mean_streams_kernel<<<T, 256, 0, stream>>>(residual, out, T);
}

void situ_and_mul_fp16(const __half* gate_up, __half* out,
                       int rows, int D, cudaStream_t stream) {
    size_t tot = static_cast<size_t>(rows) * D;
    if (tot == 0) return;
    situ_and_mul_fp16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(gate_up, out, rows, D);
}

void fused_sigmoid_mul_fp16(const __half* x, const __half* gate, __half* out,
                            int rows, int D, int gate_row_stride, cudaStream_t stream) {
    size_t tot = static_cast<size_t>(rows) * D;
    if (tot == 0) return;
    fused_sigmoid_mul_fp16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        x, gate, out, rows, D, gate_row_stride);
}

void multimax_fp16(const __half* x, const float* ranges, const float* ts,
                   __half* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    multimax_kernel<__half><<<(n + 255) / 256, 256, 0, stream>>>(x, ranges, ts, out, n);
}

void multimax_fp32(const float* x, const float* ranges, const float* ts,
                   float* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    multimax_kernel<float><<<(n + 255) / 256, 256, 0, stream>>>(x, ranges, ts, out, n);
}

void vha_proj_u_fp16(const __half* heads, const float* u_f32, __half* latent,
                     int T, int /*local_heads*/, int /*rank*/, int D, cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(T, (D / 2) / 128);
    vha_proj_u_kernel<<<grid, 128, 0, stream>>>(heads, u_f32, latent, T, D);
}

void vha_apply_v_fp16(const __half* heads, const __half* latent, const float* v_f32,
                      __half* out, int T, int /*local_heads*/, int /*rank*/, int D, cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(T, (D / 2) / 128);
    vha_apply_v_kernel<<<grid, 128, 0, stream>>>(heads, latent, v_f32, out, T, D);
}

void vha_apply_v_inv_rope_fp16(const __half* heads, const __half* latent, const float* v_f32,
                               const float* rope_hca_cs, const int32_t* d_positions,
                               __half* out, int T, int /*local_heads*/, int /*rank*/, int D,
                               cudaStream_t stream) {
    if (T <= 0) return;
    if (D == kHcaHeadDim && rope_hca_cs != nullptr) {
        dim3 grid(T, (D / 2) / 128);
        vha_apply_v_inv_rope_kernel<<<grid, 128, 0, stream>>>(
            heads, latent, v_f32, rope_hca_cs, d_positions, out, T);
    } else {
        dim3 grid(T, (D / 2) / 128);
        vha_apply_v_kernel<<<grid, 128, 0, stream>>>(heads, latent, v_f32, out, T, D);
    }
}

void add_fp16(const __half* a, const __half* b, __half* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    size_t n_vec = n / 8;
    add_fp16_kernel<<<(n_vec + 255) / 256, 256, 0, stream>>>(a, b, dst, n_vec);
}

// ============================================================================
// Refined Pillar 1: 1-Wave 64-CTA Zero-Comm Fused mhc_post + Aux + mhc_project_rms
//   Grid: 64 CTAs (1 single wave on 80-SM V100!) x 256 threads (8 warps x 3 ch = 24 ch!)
//   Computes R_new ONCE (zero 6x redundancy!), 4 KB smem, halves hc.fn HBM read (-67 MB/step)!
// ============================================================================
namespace {

template <int T_MAX, bool USE_FP16_FN>
__global__ void mhc_post_and_project_rms_64cta_kernel(
    const __half* __restrict__ x_global,      // [T, 4096] FP16
    const __half* __restrict__ res_in,        // [T, 4, 4096] FP16 (R_old, read-only!)
    __half* __restrict__ res_out,             // [T, 4, 4096] FP16 (R_new, distinct!)
    const float* __restrict__ hc_post_prev,   // [T, 4] FP32
    const float* __restrict__ hc_comb_prev,   // [T, 16] FP32
    const void* __restrict__ fn_next,         // [24, 16384] FP16 or FP32
    float* __restrict__ part64_out,           // [T, 64, 25] FP32
    __half* __restrict__ aux_concat_base,     // optional [T, 12288] FP16
    int aux_stage_idx,
    int T) {
    const int split_d = blockIdx.x;  // 0..63 -> 64 cols each = 4096 exact!
    const int tid     = threadIdx.x; // 0..255 (8 warps)
    const int wid     = tid >> 5;    // 0..7 -> 3 channels/warp = 24 exact!
    const int lane    = tid & 31;    // 0..31 -> 2 cols/lane = 64 cols exact!
    const int d_base  = split_d * 64;

    __shared__ __half sR[T_MAX][4][64]; // only 4 KB for T_MAX=8!
    __shared__ float  sPost[T_MAX][4];
    __shared__ float  sComb[T_MAX][16];
    __shared__ float  sSqWarp[8][T_MAX];

    if (tid < T * 4)  sPost[tid >> 2][tid & 3]  = hc_post_prev[tid];
    if (tid < T * 16) sComb[tid >> 4][tid & 15] = hc_comb_prev[tid];
    __syncthreads();

    // 1. Compute R_new[t, 0..3, d_base..d_base+63] ONCE across all 256 threads!
    float my_sq[T_MAX];
#pragma unroll
    for (int t = 0; t < T_MAX; ++t) my_sq[t] = 0.0f;

    const int total_td = T * 64;
    for (int idx = tid; idx < total_td; idx += 256) {
        const int t = idx >> 6;
        const int d_loc = idx & 63;
        const int d = d_base + d_loc;

        float xv = __half2float(__ldg(x_global + static_cast<size_t>(t) * kHiddenSize + d));
        const __half* r_in_row = res_in + static_cast<size_t>(t) * kHcFlatDim + d;
        float r0 = __half2float(__ldg(r_in_row + 0 * kHiddenSize));
        float r1 = __half2float(__ldg(r_in_row + 1 * kHiddenSize));
        float r2 = __half2float(__ldg(r_in_row + 2 * kHiddenSize));
        float r3 = __half2float(__ldg(r_in_row + 3 * kHiddenSize));

        const float* P = sPost[t];
        const float* C = sComb[t];
        float n0 = fmaf(P[0], xv, fmaf(C[0], r0, fmaf(C[4], r1, fmaf(C[8],  r2, C[12] * r3))));
        float n1 = fmaf(P[1], xv, fmaf(C[1], r0, fmaf(C[5], r1, fmaf(C[9],  r2, C[13] * r3))));
        float n2 = fmaf(P[2], xv, fmaf(C[2], r0, fmaf(C[6], r1, fmaf(C[10], r2, C[14] * r3))));
        float n3 = fmaf(P[3], xv, fmaf(C[3], r0, fmaf(C[7], r1, fmaf(C[11], r2, C[15] * r3))));

        __half h0 = __float2half_rn(n0), h1 = __float2half_rn(n1);
        __half h2 = __float2half_rn(n2), h3 = __float2half_rn(n3);
        sR[t][0][d_loc] = h0;
        sR[t][1][d_loc] = h1;
        sR[t][2][d_loc] = h2;
        sR[t][3][d_loc] = h3;

        __half* r_out_row = res_out + static_cast<size_t>(t) * kHcFlatDim + d;
        r_out_row[0 * kHiddenSize] = h0;
        r_out_row[1 * kHiddenSize] = h1;
        r_out_row[2 * kHiddenSize] = h2;
        r_out_row[3 * kHiddenSize] = h3;

        float f0 = __half2float(h0), f1 = __half2float(h1);
        float f2 = __half2float(h2), f3 = __half2float(h3);
        my_sq[t] += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
        if (aux_concat_base != nullptr) {
            aux_concat_base[(static_cast<size_t>(t) * kDsparkNumStages + aux_stage_idx) * kHiddenSize + d] =
                __float2half_rn(0.25f * (f0 + f1 + f2 + f3));
        }
    }

    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float s = my_sq[t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(mask, s, off);
            if (lane == 0) sSqWarp[wid][t] = s;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < T) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += sSqWarp[w][lane];
        part64_out[(static_cast<size_t>(lane) * 64 + split_d) * 25 + 24] = tot;
    }

    // 2. Dot <R_new, fn_next[ch]>: 8 warps x 3 channels = 24 channels, 32 lanes x 2 cols = 64 cols!
    const int d_loc2 = lane * 2;
    const int d2 = d_base + d_loc2;

    // Preload sR[t][i][d_loc2..d_loc2+1] into registers ONCE across all 3 channels!
    float2 rf[T_MAX][4];
#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __half2 rh = *reinterpret_cast<const __half2*>(&sR[t][i][d_loc2]);
                rf[t][i] = __half22float2(rh);
            }
        }
    }

#pragma unroll
    for (int rc = 0; rc < 3; ++rc) {
        const int ch = wid * 3 + rc;
        float acc[T_MAX];
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf;
            if constexpr (USE_FP16_FN) {
                const __half* fnp = static_cast<const __half*>(fn_next) +
                                    static_cast<size_t>(ch) * kHcFlatDim + i * kHiddenSize + d2;
                wf = __half22float2(__ldg(reinterpret_cast<const __half2*>(fnp)));
            } else {
                const float* fnp = static_cast<const float*>(fn_next) +
                                   static_cast<size_t>(ch) * kHcFlatDim + i * kHiddenSize + d2;
                wf = __ldg(reinterpret_cast<const float2*>(fnp));
            }
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (t < T) {
                    acc[t] = fmaf(wf.x, rf[t][i].x, fmaf(wf.y, rf[t][i].y, acc[t]));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                float s = acc[t];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(mask, s, off);
                if (lane == 0) {
                    part64_out[(static_cast<size_t>(t) * 64 + split_d) * 25 + ch] = s;
                }
            }
        }
    }
}

__global__ void mhc_finalize_combine_norm_64splits_kernel(
    const __half* __restrict__ residual,   // [T, 4, 4096]
    const float* __restrict__ part64,      // [T, 64, 25]
    const float* __restrict__ hc_scale,    // [3]
    const float* __restrict__ hc_base,     // [24]
    const __half* __restrict__ norm_w,     // [4096]
    __half* __restrict__ normed_out,       // [T, 4096]
    float* __restrict__ post_out,          // [T, 4]
    float* __restrict__ comb_out,          // [T, 16]
    int T) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x;

    __shared__ float s_mix[25];
    __shared__ float s_pre[4];

    if (tid < 32) {
        if (tid < 25) {
            const float* p = part64 + static_cast<size_t>(tok) * 64 * 25 + tid;
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 64; ++s) sum += p[s * 25];
            s_mix[tid] = sum;
        }
        __syncwarp();

        const float rms_inv = 1.0f / (sqrtf(s_mix[24] * (1.0f / static_cast<float>(kHcFlatDim))) + kRmsNormEps);
        if (tid < 16) {
            constexpr unsigned kMask16 = 0x0000ffffu;
            float v = s_mix[8 + tid] * rms_inv * hc_scale[2] + hc_base[8 + tid];
            float rmax = fmaxf(v, __shfl_xor_sync(kMask16, v, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(kMask16, rmax, 2));
            float c = __expf(v - rmax);
            float rsum = c + __shfl_xor_sync(kMask16, c, 1);
            rsum += __shfl_xor_sync(kMask16, rsum, 2);
            c = __fdividef(c, rsum) + kHcEps;

            float csum = c + __shfl_xor_sync(kMask16, c, 4);
            csum += __shfl_xor_sync(kMask16, csum, 8);
            c = __fdividef(c, csum + kHcEps);

#pragma unroll
            for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
                float rs = c + __shfl_xor_sync(kMask16, c, 1);
                rs += __shfl_xor_sync(kMask16, rs, 2);
                c = __fdividef(c, rs + kHcEps);
                float cs = c + __shfl_xor_sync(kMask16, c, 4);
                cs += __shfl_xor_sync(kMask16, cs, 8);
                c = __fdividef(c, cs + kHcEps);
            }
            comb_out[static_cast<size_t>(tok) * 16 + tid] = c;
        } else if (tid < 20) {
            const int j = tid - 16;
            float v_pre = s_mix[j] * rms_inv * hc_scale[0] + hc_base[j];
            s_pre[j] = __fdividef(1.0f, 1.0f + __expf(-v_pre)) + kHcEps;
            float v_post = s_mix[4 + j] * rms_inv * hc_scale[1] + hc_base[4 + j];
            post_out[static_cast<size_t>(tok) * 4 + j] = __fdividef(kHcPostMult, 1.0f + __expf(-v_post));
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const uint4* r0 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 0) * kHiddenSize);
    const uint4* r1 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 1) * kHiddenSize);
    const uint4* r2 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 2) * kHiddenSize);
    const uint4* r3 = reinterpret_cast<const uint4*>(residual + (static_cast<size_t>(tok) * 4 + 3) * kHiddenSize);
    const uint4* wr = reinterpret_cast<const uint4*>(norm_w);
    uint4* yr = reinterpret_cast<uint4*>(normed_out + static_cast<size_t>(tok) * kHiddenSize);

    uint4 comb_reg[2];
    float sum_sq = 0.0f;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int i = tid + u * 256;
        uint4 v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
        const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
        const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
        __half2* ho = reinterpret_cast<__half2*>(&comb_reg[u]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a0 = __half22float2(h0[j]);
            float2 a1 = __half22float2(h1[j]);
            float2 a2 = __half22float2(h2[j]);
            float2 a3 = __half22float2(h3[j]);
            __half2 ch = __floats2half2_rn(
                p0 * a0.x + p1 * a1.x + p2 * a2.x + p3 * a3.x,
                p0 * a0.y + p1 * a1.y + p2 * a2.y + p3 * a3.y);
            ho[j] = ch;
            float2 cf = __half22float2(ch);
            sum_sq += cf.x * cf.x + cf.y * cf.y;
        }
    }

    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(mask, sum_sq, off);
    __shared__ float s_sum[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_sum[0] = rsqrtf(v * (1.0f / static_cast<float>(kHiddenSize)) + kRmsNormEps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int i = tid + u * 256;
        uint4 wv = __ldg(wr + i);
        uint4 ov;
        const __half2* ch = reinterpret_cast<const __half2*>(&comb_reg[u]);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cf = __half22float2(ch[j]);
            float2 wf = __half22float2(wh[j]);
            oh[j] = __floats2half2_rn(cf.x * inv_rms * wf.x, cf.y * inv_rms * wf.y);
        }
        yr[i] = ov;
    }
}

// Fused mhc_post + sq_mean + optional aux capture for batched T > 8 (zero re-read of R_new!)
__global__ void mhc_post_and_sq_mean_kernel(
    const __half* __restrict__ x_global,      // [T, 4096]
    const __half* res_in,                     // [T, 4, 4096] (may alias res_out!)
    __half* res_out,                          // [T, 4, 4096] (may alias res_in!)
    const float* __restrict__ hc_post_prev,   // [T, 4]
    const float* __restrict__ hc_comb_prev,   // [T, 16]
    float* __restrict__ sq_mean_out,          // [T]
    __half* __restrict__ aux_concat_base,     // optional [T, 12288]
    int aux_stage_idx,
    int T) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x; // 0..255 -> 256 * 16 = 4096 cols (2 uint4 per thread!)

    __shared__ float sP[4];
    __shared__ float sC[16];
    if (tid < 4) sP[tid] = hc_post_prev[tok * 4 + tid];
    if (tid < 16) sC[tid] = hc_comb_prev[tok * 16 + tid];
    __syncthreads();

    const float p0 = sP[0], p1 = sP[1], p2 = sP[2], p3 = sP[3];
    const uint4* xr  = reinterpret_cast<const uint4*>(x_global + static_cast<size_t>(tok) * kHiddenSize);
    const uint4* ri0 = reinterpret_cast<const uint4*>(res_in  + (static_cast<size_t>(tok) * 4 + 0) * kHiddenSize);
    const uint4* ri1 = reinterpret_cast<const uint4*>(res_in  + (static_cast<size_t>(tok) * 4 + 1) * kHiddenSize);
    const uint4* ri2 = reinterpret_cast<const uint4*>(res_in  + (static_cast<size_t>(tok) * 4 + 2) * kHiddenSize);
    const uint4* ri3 = reinterpret_cast<const uint4*>(res_in  + (static_cast<size_t>(tok) * 4 + 3) * kHiddenSize);
    uint4* ro0 = reinterpret_cast<uint4*>(res_out + (static_cast<size_t>(tok) * 4 + 0) * kHiddenSize);
    uint4* ro1 = reinterpret_cast<uint4*>(res_out + (static_cast<size_t>(tok) * 4 + 1) * kHiddenSize);
    uint4* ro2 = reinterpret_cast<uint4*>(res_out + (static_cast<size_t>(tok) * 4 + 2) * kHiddenSize);
    uint4* ro3 = reinterpret_cast<uint4*>(res_out + (static_cast<size_t>(tok) * 4 + 3) * kHiddenSize);
    uint4* aux_dst = aux_concat_base
                         ? reinterpret_cast<uint4*>(
                               aux_concat_base + (static_cast<size_t>(tok) * kDsparkNumStages + aux_stage_idx) * kHiddenSize)
                         : nullptr;

    float sq = 0.0f;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int i = tid + u * 256;
        uint4 vx = xr[i];
        uint4 v0 = ri0[i], v1 = ri1[i], v2 = ri2[i], v3 = ri3[i];
        const __half2* hx = reinterpret_cast<const __half2*>(&vx);
        const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
        const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
        uint4 o0, o1, o2, o3, oa;
        __half2* ho0 = reinterpret_cast<__half2*>(&o0);
        __half2* ho1 = reinterpret_cast<__half2*>(&o1);
        __half2* ho2 = reinterpret_cast<__half2*>(&o2);
        __half2* ho3 = reinterpret_cast<__half2*>(&o3);
        __half2* hoa = reinterpret_cast<__half2*>(&oa);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __half22float2(hx[j]);
            float2 f0 = __half22float2(h0[j]);
            float2 f1 = __half22float2(h1[j]);
            float2 f2 = __half22float2(h2[j]);
            float2 f3 = __half22float2(h3[j]);
            auto calc = [&](int k, float xv, float r0, float r1, float r2, float r3) -> float {
                return fmaf(sP[k], xv, fmaf(sC[k], r0, fmaf(sC[4 + k], r1, fmaf(sC[8 + k], r2, sC[12 + k] * r3))));
            };
            (void)p0; (void)p1; (void)p2; (void)p3;
            __half2 n0 = __floats2half2_rn(calc(0, fx.x, f0.x, f1.x, f2.x, f3.x), calc(0, fx.y, f0.y, f1.y, f2.y, f3.y));
            __half2 n1 = __floats2half2_rn(calc(1, fx.x, f0.x, f1.x, f2.x, f3.x), calc(1, fx.y, f0.y, f1.y, f2.y, f3.y));
            __half2 n2 = __floats2half2_rn(calc(2, fx.x, f0.x, f1.x, f2.x, f3.x), calc(2, fx.y, f0.y, f1.y, f2.y, f3.y));
            __half2 n3 = __floats2half2_rn(calc(3, fx.x, f0.x, f1.x, f2.x, f3.x), calc(3, fx.y, f0.y, f1.y, f2.y, f3.y));
            ho0[j] = n0; ho1[j] = n1; ho2[j] = n2; ho3[j] = n3;
            float2 q0 = __half22float2(n0), q1 = __half22float2(n1);
            float2 q2 = __half22float2(n2), q3 = __half22float2(n3);
            sq += q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y
                + q2.x * q2.x + q2.y * q2.y + q3.x * q3.x + q3.y * q3.y;
            if (aux_dst != nullptr) {
                hoa[j] = __floats2half2_rn(0.25f * (q0.x + q1.x + q2.x + q3.x),
                                           0.25f * (q0.y + q1.y + q2.y + q3.y));
            }
        }
        ro0[i] = o0; ro1[i] = o1; ro2[i] = o2; ro3[i] = o3;
        if (aux_dst != nullptr) aux_dst[i] = oa;
    }

    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_w[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) sq_mean_out[tok] = v * (1.0f / static_cast<float>(kHcFlatDim));
    }
}

// Batched 64-CTA 1-Wave Fused mhc_post + sq + <R_new, fn_next_fp16> for T = 9..64!
// Preloads fn_next_fp16 ONCE into registers (wf[3][4] = 24 floats), loops over T in 8-tok slices:
//   - ZERO cublasGemmEx 1-SM launch!
//   - ZERO re-read of R_new from HBM!
//   - fn_next_fp16 read ONCE across ALL 64 tokens across 64 SMs!
__global__ void mhc_post_and_project_rms_64cta_batched_kernel(
    const __half* __restrict__ x_global,      // [T, 4096]
    const __half* res_in,                     // [T, 4, 4096]
    __half* res_out,                          // [T, 4, 4096]
    const float* __restrict__ hc_post_prev,   // [T, 4]
    const float* __restrict__ hc_comb_prev,   // [T, 16]
    const __half* __restrict__ fn_next_fp16,  // [24, 16384]
    float* __restrict__ part64_out,           // [T, 64, 25]
    __half* __restrict__ aux_concat_base,     // optional [T, 12288]
    int aux_stage_idx,
    int T) {
    const int split_d = blockIdx.x; // 0..63 (64 cols/CTA)
    const int d_base  = split_d * 64;
    const int tid     = threadIdx.x; // 0..255
    const int wid     = tid >> 5;    // 0..7 -> 3 channels/warp
    const int lane    = tid & 31;
    const int d_loc2  = lane * 2;
    const int d2      = d_base + d_loc2;

    // Preload this warp's 3 channels x 4 streams of fn_next_fp16 ONCE across ALL tokens!
    float2 wf[3][4];
#pragma unroll
    for (int rc = 0; rc < 3; ++rc) {
        const int ch = wid * 3 + rc;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half* fnp = fn_next_fp16 + static_cast<size_t>(ch) * kHcFlatDim + i * kHiddenSize + d2;
            wf[rc][i] = __half22float2(__ldg(reinterpret_cast<const __half2*>(fnp)));
        }
    }

    __shared__ __half sR[8][4][64];
    __shared__ float  sPost[8][4];
    __shared__ float  sComb[8][16];
    __shared__ float  sSqWarp[8][8];

    unsigned mask = 0xffffffffu;
    for (int t_base = 0; t_base < T; t_base += 8) {
        const int t_cnt = min(8, T - t_base);
        if (tid < t_cnt * 4)  sPost[tid >> 2][tid & 3]  = hc_post_prev[t_base * 4 + tid];
        if (tid < t_cnt * 16) sComb[tid >> 4][tid & 15] = hc_comb_prev[t_base * 16 + tid];
        __syncthreads();

        float my_sq[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int total_td = t_cnt * 64;
        for (int idx = tid; idx < total_td; idx += 256) {
            const int lt = idx >> 6;
            const int t  = t_base + lt;
            const int d_loc = idx & 63;
            const int d = d_base + d_loc;

            float xv = __half2float(__ldg(x_global + static_cast<size_t>(t) * kHiddenSize + d));
            const __half* r_in_row = res_in + static_cast<size_t>(t) * kHcFlatDim + d;
            float r0 = __half2float(__ldg(r_in_row + 0 * kHiddenSize));
            float r1 = __half2float(__ldg(r_in_row + 1 * kHiddenSize));
            float r2 = __half2float(__ldg(r_in_row + 2 * kHiddenSize));
            float r3 = __half2float(__ldg(r_in_row + 3 * kHiddenSize));

            const float* P = sPost[lt];
            const float* C = sComb[lt];
            __half h0 = __float2half_rn(fmaf(P[0], xv, fmaf(C[0], r0, fmaf(C[4], r1, fmaf(C[8],  r2, C[12] * r3)))));
            __half h1 = __float2half_rn(fmaf(P[1], xv, fmaf(C[1], r0, fmaf(C[5], r1, fmaf(C[9],  r2, C[13] * r3)))));
            __half h2 = __float2half_rn(fmaf(P[2], xv, fmaf(C[2], r0, fmaf(C[6], r1, fmaf(C[10], r2, C[14] * r3)))));
            __half h3 = __float2half_rn(fmaf(P[3], xv, fmaf(C[3], r0, fmaf(C[7], r1, fmaf(C[11], r2, C[15] * r3)))));
            sR[lt][0][d_loc] = h0;
            sR[lt][1][d_loc] = h1;
            sR[lt][2][d_loc] = h2;
            sR[lt][3][d_loc] = h3;

            __half* r_out_row = res_out + static_cast<size_t>(t) * kHcFlatDim + d;
            r_out_row[0 * kHiddenSize] = h0;
            r_out_row[1 * kHiddenSize] = h1;
            r_out_row[2 * kHiddenSize] = h2;
            r_out_row[3 * kHiddenSize] = h3;

            float f0 = __half2float(h0), f1 = __half2float(h1);
            float f2 = __half2float(h2), f3 = __half2float(h3);
            my_sq[lt] += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
            if (aux_concat_base != nullptr) {
                aux_concat_base[(static_cast<size_t>(t) * kDsparkNumStages + aux_stage_idx) * kHiddenSize + d] =
                    __float2half_rn(0.25f * (f0 + f1 + f2 + f3));
            }
        }

#pragma unroll
        for (int lt = 0; lt < 8; ++lt) {
            if (lt < t_cnt) {
                float s = my_sq[lt];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(mask, s, off);
                if (lane == 0) sSqWarp[wid][lt] = s;
            }
        }
        __syncthreads();

        if (wid == 0 && lane < t_cnt) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += sSqWarp[w][lane];
            part64_out[(static_cast<size_t>(t_base + lane) * 64 + split_d) * 25 + 24] = tot;
        }

        float2 rf[8][4];
#pragma unroll
        for (int lt = 0; lt < 8; ++lt) {
            if (lt < t_cnt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    rf[lt][i] = __half22float2(*reinterpret_cast<const __half2*>(&sR[lt][i][d_loc2]));
                }
            }
        }

#pragma unroll
        for (int rc = 0; rc < 3; ++rc) {
            const int ch = wid * 3 + rc;
#pragma unroll
            for (int lt = 0; lt < 8; ++lt) {
                if (lt < t_cnt) {
                    float s = fmaf(wf[rc][0].x, rf[lt][0].x, fmaf(wf[rc][0].y, rf[lt][0].y,
                              fmaf(wf[rc][1].x, rf[lt][1].x, fmaf(wf[rc][1].y, rf[lt][1].y,
                              fmaf(wf[rc][2].x, rf[lt][2].x, fmaf(wf[rc][2].y, rf[lt][2].y,
                              fmaf(wf[rc][3].x, rf[lt][3].x,      wf[rc][3].y * rf[lt][3].y)))))));
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(mask, s, off);
                    if (lane == 0) {
                        part64_out[(static_cast<size_t>(t_base + lt) * 64 + split_d) * 25 + ch] = s;
                    }
                }
            }
        }
        __syncthreads();
    }
}

} // namespace

void mhc_post_and_pre_norm(const __half* x_global,
                           const __half* res_in,
                           __half* res_out,
                           float* hc_post,
                           float* hc_comb,
                           const HcWeights& hc_next,
                           const __half* norm_w_next,
                           __half* x_norm_out,
                           float* part64_scratch,
                           __half* aux_concat_base,
                           int aux_stage_idx,
                           int T,
                           bool use_fp16_fn,
                           cudaStream_t stream,
                           float* scratch_mix,
                           float* scratch_sq,
                           cublasHandle_t cublas) {
    if (T <= 0) return;
    if (T > 24 || (T > 8 && part64_scratch == nullptr)) {
        // Large/medium batch (T >= 32): Fused mhc_post+sq_mean + cuBLAS TensorOp GEMM (beats scalar FMA at T>=32!)
        mhc_post_and_sq_mean_kernel<<<T, 256, 0, stream>>>(
            x_global, res_in, res_out, hc_post, hc_comb, scratch_sq,
            aux_concat_base, aux_stage_idx, T);
        const float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            kHcMixDim, T, kHcFlatDim,
            &alpha,
            hc_next.fn_fp16, CUDA_R_16F, kHcFlatDim,
            res_out,         CUDA_R_16F, kHcFlatDim,
            &beta,
            scratch_mix, CUDA_R_32F, kHcMixDim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        mhc_finalize_combine_norm_kernel<false><<<T, 256, 0, stream>>>(
            res_out, scratch_mix, scratch_sq, hc_next.scale, hc_next.base, norm_w_next,
            x_norm_out, hc_post, hc_comb, T);
        return;
    }
    if (T > 8) {
        // Batched decode (T = 9..64): 64-CTA 1-pass kernel (reads fn_fp16 ONCE, zero R_new re-read!)
        mhc_post_and_project_rms_64cta_batched_kernel<<<64, 256, 0, stream>>>(
            x_global, res_in, res_out, hc_post, hc_comb, hc_next.fn_fp16,
            part64_scratch, aux_concat_base, aux_stage_idx, T);
        mhc_finalize_combine_norm_64splits_kernel<<<T, 256, 0, stream>>>(
            res_out, part64_scratch, hc_next.scale, hc_next.base, norm_w_next,
            x_norm_out, hc_post, hc_comb, T);
        return;
    }
    if (T == 1) {
        if (use_fp16_fn) {
            mhc_post_and_project_rms_64cta_kernel<1, true><<<64, 256, 0, stream>>>(
                x_global, res_in, res_out, hc_post, hc_comb, hc_next.fn_fp16,
                part64_scratch, aux_concat_base, aux_stage_idx, 1);
        } else {
            mhc_post_and_project_rms_64cta_kernel<1, false><<<64, 256, 0, stream>>>(
                x_global, res_in, res_out, hc_post, hc_comb, hc_next.fn,
                part64_scratch, aux_concat_base, aux_stage_idx, 1);
        }
    } else {
        if (use_fp16_fn) {
            mhc_post_and_project_rms_64cta_kernel<8, true><<<64, 256, 0, stream>>>(
                x_global, res_in, res_out, hc_post, hc_comb, hc_next.fn_fp16,
                part64_scratch, aux_concat_base, aux_stage_idx, T);
        } else {
            mhc_post_and_project_rms_64cta_kernel<8, false><<<64, 256, 0, stream>>>(
                x_global, res_in, res_out, hc_post, hc_comb, hc_next.fn,
                part64_scratch, aux_concat_base, aux_stage_idx, T);
        }
    }
    mhc_finalize_combine_norm_64splits_kernel<<<T, 256, 0, stream>>>(
        res_out, part64_scratch, hc_next.scale, hc_next.base, norm_w_next,
        x_norm_out, hc_post, hc_comb, T);
}

} // namespace ernie55
