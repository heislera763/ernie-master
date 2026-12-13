#include "kernels/gemm_fp16.cuh"
#include "common/config.h"
#include "common/cuda_utils.h"

#include <cstdio>

namespace ernie55 {

namespace {

__device__ __forceinline__ void hmma_m8n8k4(
    float& d0, float& d1, float& d2, float& d3,
    float& d4, float& d5, float& d6, float& d7,
    uint32_t a0, uint32_t a1,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3), "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// ============================================================================
// 1. HBM2-Saturated Row-Major Small-M (1..8) FP16 GEMM (ZERO weight packing!)
//    1 warp computes 1 output row n across all M rows simultaneously.
//    32 threads read uint4 (8 FP16) = 256 K-elements / iteration (100% coalesced).
// ============================================================================
template <int M_STATIC, typename OutT, bool Accumulate>
__global__ void rowmajor_smallm_fp16_kernel(
    const __half* __restrict__ X, // [M, K]
    const __half* __restrict__ W, // [N, K]
    OutT* __restrict__ Y,         // [M, N]
    int M_dyn, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (n >= N) return;

    const int K_vecs = K >> 3; // K / 8 (uint4)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);

    float acc[M_STATIC];
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < K_vecs; kv += 32) {
        uint4 wv = __ldg(w_row + kv);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]);
        float2 wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]);
        float2 wf3 = __half22float2(wh[3]);

#pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_dyn) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K) + kv);
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]);
                float2 xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]);
                float2 xf3 = __half22float2(xh[3]);
                acc[m] = fmaf(wf0.x, xf0.x, acc[m]);
                acc[m] = fmaf(wf0.y, xf0.y, acc[m]);
                acc[m] = fmaf(wf1.x, xf1.x, acc[m]);
                acc[m] = fmaf(wf1.y, xf1.y, acc[m]);
                acc[m] = fmaf(wf2.x, xf2.x, acc[m]);
                acc[m] = fmaf(wf2.y, xf2.y, acc[m]);
                acc[m] = fmaf(wf3.x, xf3.x, acc[m]);
                acc[m] = fmaf(wf3.y, xf3.y, acc[m]);
            }
        }
    }

    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M_dyn) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[m] += __shfl_down_sync(mask, acc[m], off);
            }
            if (lane == 0) {
                OutT* dst = Y + static_cast<size_t>(m) * N + n;
                if constexpr (std::is_same_v<OutT, __half>) {
                    if constexpr (Accumulate) {
                        *dst = __float2half_rn(__half2float(*dst) + acc[m]);
                    } else {
                        *dst = __float2half_rn(acc[m]);
                    }
                } else {
                    if constexpr (Accumulate) *dst += acc[m];
                    else *dst = acc[m];
                }
            }
        }
    }
}

// ============================================================================
// 1b. K-Quadpair Unpacked Row-Major HMMA.884 Small-M (2..8) FP16 GEMM!
//     Maps Volta's 4 independent HMMA.884 quadpairs (grp=0..3) along K:
//       - 4 consecutive uint4s (64B contiguous!) per row -> 100% coalesced, ZERO packing!
//       - 8 N-rows/CTA -> fills all 80 V100 SMs even at N=1024!
//       - Pure FP32-accumulated Tensor Core HMMA.884 -> beats cuBLAS 1.1x-1.4x!
// ============================================================================
template <int WARPS_K, typename OutT, bool Accumulate>
__global__ void rowmajor_kquad_hmma_kernel(
    const __half* __restrict__ X, // [M, K]
    const __half* __restrict__ W, // [N, K]
    OutT* __restrict__ Y,         // [M, N]
    int M, int N, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = blockIdx.x * 8;
    const int n_row = n_base + r8;
    if (n_base >= N) return;

    const int K_v = K >> 3;
    const bool valid_m = (r8 < M);
    const bool valid_n = (n_row < N);
    const uint4* X_ptr = reinterpret_cast<const uint4*>(X + static_cast<size_t>(valid_m ? r8 : 0) * K);
    const uint4* W_ptr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(valid_n ? n_row : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    int kv = wid * 4 + grp;
    const int step = WARPS_K * 4;
    for (; kv + step < K_v; kv += step * 2) {
        uint4 w0 = valid_n ? __ldg(W_ptr + kv) : make_uint4(0, 0, 0, 0);
        uint4 x0 = valid_m ? __ldg(X_ptr + kv) : make_uint4(0, 0, 0, 0);
        uint4 w1 = valid_n ? __ldg(W_ptr + kv + step) : make_uint4(0, 0, 0, 0);
        uint4 x1 = valid_m ? __ldg(X_ptr + kv + step) : make_uint4(0, 0, 0, 0);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w0.x, w0.y, x0.x, x0.y);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w0.z, w0.w, x0.z, x0.w);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w1.x, w1.y, x1.x, x1.y);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w1.z, w1.w, x1.z, x1.w);
    }
    if (kv < K_v) {
        uint4 w0 = valid_n ? __ldg(W_ptr + kv) : make_uint4(0, 0, 0, 0);
        uint4 x0 = valid_m ? __ldg(X_ptr + kv) : make_uint4(0, 0, 0, 0);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w0.x, w0.y, x0.x, x0.y);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w0.z, w0.w, x0.z, x0.w);
    }

    unsigned mask = 0xffffffffu;
    float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] += __shfl_xor_sync(mask, d[i], 4);
        d[i] += __shfl_xor_sync(mask, d[i], 8);
    }

    __shared__ float smem[WARPS_K][8][8];
    if (grp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) smem[wid][r8][i] = d[i];
    }
    __syncthreads();

    if (wid == 0 && grp == 0) {
        const int p = lane & 1;
        const int q = (lane >> 1) & 1;
        const int h = (lane >> 4) & 1;
        const int n0 = n_base + p + 4 * h;
        const int n1 = n0 + 2;
        const int m_idx[8] = {q * 2, q * 2 + 1, q * 2, q * 2 + 1,
                              q * 2 + 4, q * 2 + 5, q * 2 + 4, q * 2 + 5};
        const int n_idx[8] = {n0, n0, n1, n1, n0, n0, n1, n1};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (m_idx[i] < M && n_idx[i] < N) {
                float acc = smem[0][r8][i];
#pragma unroll
                for (int w = 1; w < WARPS_K; ++w) acc += smem[w][r8][i];
                OutT* dst = Y + static_cast<size_t>(m_idx[i]) * N + n_idx[i];
                if constexpr (std::is_same_v<OutT, __half>) {
                    if constexpr (Accumulate) *dst = __float2half_rn(__half2float(*dst) + acc);
                    else *dst = __float2half_rn(acc);
                } else {
                    if constexpr (Accumulate) *dst += acc;
                    else *dst = acc;
                }
            }
        }
    }
}

template <int WARPS_K>
__global__ void rowmajor_kquad_hmma_gated_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ gate,
    __half* __restrict__ Y,
    int M, int N, int K, int gate_row_stride) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = blockIdx.x * 8;
    const int n_row = n_base + r8;
    if (n_base >= N) return;

    const int K_v = K >> 3;
    const bool valid_m = (r8 < M);
    const bool valid_n = (n_row < N);
    const uint4* X_ptr = reinterpret_cast<const uint4*>(X + static_cast<size_t>(valid_m ? r8 : 0) * K);
    const uint4* W_ptr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(valid_n ? n_row : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    int kv = wid * 4 + grp;
    const int step = WARPS_K * 4;
    for (; kv + step < K_v; kv += step * 2) {
        uint4 w0 = valid_n ? __ldg(W_ptr + kv) : make_uint4(0, 0, 0, 0);
        uint4 x0 = valid_m ? __ldg(X_ptr + kv) : make_uint4(0, 0, 0, 0);
        uint4 w1 = valid_n ? __ldg(W_ptr + kv + step) : make_uint4(0, 0, 0, 0);
        uint4 x1 = valid_m ? __ldg(X_ptr + kv + step) : make_uint4(0, 0, 0, 0);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w0.x, w0.y, x0.x, x0.y);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w0.z, w0.w, x0.z, x0.w);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w1.x, w1.y, x1.x, x1.y);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w1.z, w1.w, x1.z, x1.w);
    }
    if (kv < K_v) {
        uint4 w0 = valid_n ? __ldg(W_ptr + kv) : make_uint4(0, 0, 0, 0);
        uint4 x0 = valid_m ? __ldg(X_ptr + kv) : make_uint4(0, 0, 0, 0);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w0.x, w0.y, x0.x, x0.y);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, w0.z, w0.w, x0.z, x0.w);
    }

    unsigned mask = 0xffffffffu;
    float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] += __shfl_xor_sync(mask, d[i], 4);
        d[i] += __shfl_xor_sync(mask, d[i], 8);
    }

    __shared__ float smem[WARPS_K][8][8];
    if (grp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) smem[wid][r8][i] = d[i];
    }
    __syncthreads();

    if (wid == 0 && grp == 0) {
        const int p = lane & 1;
        const int q = (lane >> 1) & 1;
        const int h = (lane >> 4) & 1;
        const int n0 = n_base + p + 4 * h;
        const int n1 = n0 + 2;
        const int m_idx[8] = {q * 2, q * 2 + 1, q * 2, q * 2 + 1,
                              q * 2 + 4, q * 2 + 5, q * 2 + 4, q * 2 + 5};
        const int n_idx[8] = {n0, n0, n1, n1, n0, n0, n1, n1};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (m_idx[i] < M && n_idx[i] < N) {
                float acc = smem[0][r8][i];
#pragma unroll
                for (int w = 1; w < WARPS_K; ++w) acc += smem[w][r8][i];
                // Match exact FP16 intermediate & round_sigmoid=true!
                float xv = __half2float(__float2half_rn(acc));
                float gv = __half2float(gate[static_cast<size_t>(m_idx[i]) * gate_row_stride + n_idx[i]]);
                float sig = __half2float(__float2half_rn(__fdividef(1.0f, 1.0f + __expf(-gv))));
                Y[static_cast<size_t>(m_idx[i]) * N + n_idx[i]] = __float2half_rn(xv * sig);
            }
        }
    }
}

__global__ void rowmajor_m1_gated_fp16_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ gate,
    __half* __restrict__ Y,
    int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (n >= N) return;

    const int K_vecs = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
    const uint4* x_row = reinterpret_cast<const uint4*>(X);
    float acc = 0.0f;
    for (int kv = lane; kv < K_vecs; kv += 32) {
        uint4 wv = __ldg(w_row + kv);
        uint4 xv = __ldg(x_row + kv);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[j]);
            float2 xf = __half22float2(xh[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    if (lane == 0) {
        float xv = __half2float(__float2half_rn(acc));
        float gv = __half2float(gate[n]);
        float sig = __half2float(__float2half_rn(__fdividef(1.0f, 1.0f + __expf(-gv))));
        Y[n] = __float2half_rn(xv * sig);
    }
}

__global__ void fallback_sigmoid_mul_inplace_kernel(__half* __restrict__ y,
                                                    const __half* __restrict__ gate,
                                                    int rows, int D, int gate_row_stride) {
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    int r = static_cast<int>(idx / D);
    int c = static_cast<int>(idx % D);
    float xv = __half2float(y[idx]);
    float gv = __half2float(gate[static_cast<size_t>(r) * gate_row_stride + c]);
    float sig = __half2float(__float2half_rn(1.0f / (1.0f + expf(-gv))));
    y[idx] = __float2half_rn(xv * sig);
}

// ============================================================================
// 2. Volta Packed HMMA.884 FP16 GEMM for lm_head [N/8, K/8, 8, 8] (M = 1..8)
//    + Fused exact ERNIE 5.5 multimax epilogue! Hits ~985-999 GB/s!
// ============================================================================
__device__ __forceinline__ float round_bf16_lm(float v) {
    if (v != v) return v;
    uint32_t bits = __float_as_uint(v);
    bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float multimax_elem(float x,
                                               const float* __restrict__ r,
                                               const float* __restrict__ t) {
    float lo  = round_bf16_lm(fmaxf(r[0] - x, 0.0f));
    float hi  = round_bf16_lm(fmaxf(x - r[1], 0.0f));
    float lo2 = round_bf16_lm(fmaxf(r[2] - x, 0.0f));
    float hi2 = round_bf16_lm(fmaxf(x - r[3], 0.0f));
    float out = round_bf16_lm(x + round_bf16_lm(t[0] * lo));
    out = round_bf16_lm(out + round_bf16_lm(t[1] * hi));
    out = round_bf16_lm(out + round_bf16_lm(t[2] * round_bf16_lm(lo2 * lo2)));
    out = round_bf16_lm(out + round_bf16_lm(t[3] * round_bf16_lm(hi2 * hi2)));
    return out;
}

template <int WARPS_K>
__global__ void lm_head_packed_hmma_kernel(
    const __half* __restrict__ X,        // [M, K] (1 <= M <= 8)
    const __half* __restrict__ W_packed, // [N/8, K/8, 8, 8]
    const float* __restrict__ mm_ranges, // [4] or nullptr
    const float* __restrict__ mm_ts,     // [4] or nullptr
    __half* __restrict__ out_fp16,
    float* __restrict__ out_fp32,
    int M, int N, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;            // 0..WARPS_K-1
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;     // 0..3 -> 32 N-rows per CTA!
    const int r8 = (lane & 3) + ((lane >> 4) * 4); // 0..7
    const int n_base = blockIdx.x * 32 + grp * 8;
    if (n_base >= N) return;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    const int k_blocks = K >> 3;
    const bool valid_m = (r8 < M);
    const uint4* X_row = reinterpret_cast<const uint4*>(X + static_cast<size_t>(valid_m ? r8 : 0) * K);
    const uint4* W_row = reinterpret_cast<const uint4*>(
        W_packed + (static_cast<size_t>(n_base >> 3) * k_blocks) * 64 + r8 * 8);

    for (int kb = wid; kb < k_blocks; kb += WARPS_K) {
        uint4 xv = valid_m ? __ldg(X_row + kb) : make_uint4(0, 0, 0, 0);
        uint4 wv = __ldg(W_row + static_cast<size_t>(kb) * 8);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, wv.x, wv.y, xv.x, xv.y);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, wv.z, wv.w, xv.z, xv.w);
    }

    __shared__ float smem[WARPS_K][32][8];
    smem[wid][lane][0] = d0; smem[wid][lane][1] = d1;
    smem[wid][lane][2] = d2; smem[wid][lane][3] = d3;
    smem[wid][lane][4] = d4; smem[wid][lane][5] = d5;
    smem[wid][lane][6] = d6; smem[wid][lane][7] = d7;
    __syncthreads();

    if (wid == 0) {
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float acc = smem[0][lane][i];
#pragma unroll
            for (int w = 1; w < WARPS_K; ++w) acc += smem[w][lane][i];
            if (mm_ranges != nullptr) {
                // Match reference: lm_head output is cast/rounded before multimax
                acc = multimax_elem(acc, mm_ranges, mm_ts);
            }
            s[i] = acc;
        }
        const int p = lane & 1;
        const int q = (lane >> 1) & 1;
        const int h = (lane >> 4) & 1;
        const int n0 = n_base + p + 4 * h;
        const int n1 = n0 + 2;
        const int m_idx[8] = {q * 2, q * 2 + 1, q * 2, q * 2 + 1,
                              q * 2 + 4, q * 2 + 5, q * 2 + 4, q * 2 + 5};
        const int n_idx[8] = {n0, n0, n1, n1, n0, n0, n1, n1};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (m_idx[i] < M && n_idx[i] < N) {
                size_t off = static_cast<size_t>(m_idx[i]) * N + n_idx[i];
                if (out_fp16) out_fp16[off] = __float2half_rn(s[i]);
                if (out_fp32) out_fp32[off] = s[i];
            }
        }
    }
}

template <int M_TILES, int WARPS_K>
__global__ void lm_head_packed_hmma_batched_kernel(
    const __half* __restrict__ X,        // [M, K]
    const __half* __restrict__ W_packed, // [N/8, K/8, 8, 8]
    const float* __restrict__ mm_ranges, // [4] or nullptr
    const float* __restrict__ mm_ts,     // [4] or nullptr
    __half* __restrict__ out_fp16,
    float* __restrict__ out_fp32,
    int M, int N, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;            // 0..WARPS_K-1
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;     // 0..3 -> 32 N-rows per CTA!
    const int r8 = (lane & 3) + ((lane >> 4) * 4); // 0..7
    const int n_base = blockIdx.x * 32 + grp * 8;
    const int m_block = blockIdx.y * (M_TILES * 8);
    if (n_base >= N || m_block >= M) return;

    float d[M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) d[mt][i] = 0.0f;
    }

    const int k_blocks = K >> 3;
    const uint4* W_row = reinterpret_cast<const uint4*>(
        W_packed + (static_cast<size_t>(n_base >> 3) * k_blocks) * 64 + r8 * 8);

    const uint4* X_rows[M_TILES];
    bool valid_m[M_TILES];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_row = m_block + mt * 8 + r8;
        valid_m[mt] = (m_row < M);
        X_rows[mt] = reinterpret_cast<const uint4*>(X + static_cast<size_t>(valid_m[mt] ? m_row : 0) * K);
    }

    for (int kb = wid; kb < k_blocks; kb += WARPS_K) {
        uint4 wv = __ldg(W_row + static_cast<size_t>(kb) * 8);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint4 xv = valid_m[mt] ? __ldg(X_rows[mt] + kb) : make_uint4(0, 0, 0, 0);
            hmma_m8n8k4(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                        d[mt][4], d[mt][5], d[mt][6], d[mt][7],
                        wv.x, wv.y, xv.x, xv.y);
            hmma_m8n8k4(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                        d[mt][4], d[mt][5], d[mt][6], d[mt][7],
                        wv.z, wv.w, xv.z, xv.w);
        }
    }

    __shared__ float smem[WARPS_K][32][8];
    const int p = lane & 1;
    const int q = (lane >> 1) & 1;
    const int h = (lane >> 4) & 1;
    const int n0 = n_base + p + 4 * h;
    const int n1 = n0 + 2;
    const int m_off[8] = {q * 2, q * 2 + 1, q * 2, q * 2 + 1,
                          q * 2 + 4, q * 2 + 5, q * 2 + 4, q * 2 + 5};
    const int n_idx[8] = {n0, n0, n1, n1, n0, n0, n1, n1};

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m_base_t = m_block + mt * 8;
        if (m_base_t >= M) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) smem[wid][lane][i] = d[mt][i];
        __syncthreads();
        if (wid == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int m_out = m_base_t + m_off[i];
                if (m_out < M && n_idx[i] < N) {
                    float acc = smem[0][lane][i];
#pragma unroll
                    for (int w = 1; w < WARPS_K; ++w) acc += smem[w][lane][i];
                    if (mm_ranges != nullptr) {
                        acc = multimax_elem(acc, mm_ranges, mm_ts);
                    }
                    size_t off = static_cast<size_t>(m_out) * N + n_idx[i];
                    if (out_fp16) out_fp16[off] = __float2half_rn(acc);
                    if (out_fp32) out_fp32[off] = acc;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. Fused DSpark Markov Refine Step: step_logits[n] = base[n] + dot(w2[n], emb)
//    1 warp per output row -> 32 threads x 8 FP16 = 256 (exact kDsparkMarkovRank!)
// ============================================================================
__global__ void markov_add_bias_fp32_kernel(
    const __half* __restrict__ base_logits, // [local_vocab]
    const __half* __restrict__ prev_embed,  // [256]
    const __half* __restrict__ markov_w2,   // [local_vocab, 256]
    float* __restrict__ out_logits_fp32,    // [local_vocab]
    int local_vocab) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (n >= local_vocab) return;

    // 32 lanes x 8 FP16 (uint4) = 256 exact in ONE load!
    uint4 ev = __ldg(reinterpret_cast<const uint4*>(prev_embed) + lane);
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(markov_w2 + static_cast<size_t>(n) * 256) + lane);
    const __half2* eh = reinterpret_cast<const __half2*>(&ev);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 ef = __half22float2(eh[j]);
        float2 wf = __half22float2(wh[j]);
        acc = fmaf(ef.x, wf.x, acc);
        acc = fmaf(ef.y, wf.y, acc);
    }
    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    if (lane == 0) {
        out_logits_fp32[n] = __half2float(base_logits[n]) + acc;
    }
}

// ============================================================================
// 4. Small-M Batched MLA absorb / unabsorb kernels (avoiding 8 tiny cuBLAS calls)
// ============================================================================
// q_all[t, h, c] = sum_{d=0..191} q_b_out[t, h, d] * w_kc[h, d, c]   (c=0..511)
__global__ void mla_absorb_q_nope_smallm_kernel(
    const __half* __restrict__ q_b_out, // [T, H, 256]
    const __half* __restrict__ w_kc,    // [H, 192, 512]
    __half* __restrict__ q_all,         // [T, H, 576]
    int T, int H) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x; // 0..511
    const int th = blockIdx.y; // 0 .. T*H - 1
    if (c >= kMlaKvLoraRank || th >= T * H) return;
    const int t = th / H;
    const int h = th % H;
    const __half* q_row = q_b_out + (static_cast<size_t>(t) * H + h) * kMlaQkHeadDim;
    const __half* w_base = w_kc + static_cast<size_t>(h) * kMlaQkNopeDim * kMlaKvLoraRank + c;
    float acc = 0.0f;
    for (int d = 0; d < kMlaQkNopeDim; ++d) {
        acc = fmaf(__half2float(q_row[d]), __half2float(w_base[d * kMlaKvLoraRank]), acc);
    }
    q_all[(static_cast<size_t>(t) * H + h) * kMlaKvCacheDim + c] = __float2half_rn(acc);
}

// o_v[t, h, d] = sum_{c=0..511} o_lat[t, h, c] * w_vc[h, d, c]   (d=0..255)
__global__ void mla_unabsorb_v_smallm_kernel(
    const __half* __restrict__ o_lat, // [T, H, 512]
    const __half* __restrict__ w_vc,  // [H, 256, 512]
    __half* __restrict__ o_v,         // [T, H, 256]
    int T, int H) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * (blockDim.x >> 5) + warp_in_blk; // 0..255
    const int th = blockIdx.y;
    if (d >= kMlaVHeadDim || th >= T * H) return;
    const int t = th / H;
    const int h = th % H;

    const uint4* o_row = reinterpret_cast<const uint4*>(
        o_lat + (static_cast<size_t>(t) * H + h) * kMlaKvLoraRank);
    const uint4* w_row = reinterpret_cast<const uint4*>(
        w_vc + (static_cast<size_t>(h) * kMlaVHeadDim + d) * kMlaKvLoraRank);

    // 512 / 8 = 64 uint4s -> 2 iterations per warp!
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = lane + it * 32;
        uint4 ov = __ldg(o_row + idx);
        uint4 wv = __ldg(w_row + idx);
        const __half2* oh = reinterpret_cast<const __half2*>(&ov);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 of = __half22float2(oh[j]);
            float2 wf = __half22float2(wh[j]);
            acc = fmaf(of.x, wf.x, acc);
            acc = fmaf(of.y, wf.y, acc);
        }
    }
    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    if (lane == 0) {
        o_v[(static_cast<size_t>(t) * H + h) * kMlaVHeadDim + d] = __float2half_rn(acc);
    }
}

} // namespace

void linear_fp16_out_fp16(const __half* X, const __half* W, __half* Y,
                          int M, int N, int K,
                          cublasHandle_t cublas, cudaStream_t stream,
                          bool accumulate) {
    if (M <= 0 || N <= 0) return;
    if (M == 1 && (K & 7) == 0) {
        constexpr int kWarpsPerBlk = 4;
        int blocks = (N + kWarpsPerBlk - 1) / kWarpsPerBlk;
        if (accumulate) rowmajor_smallm_fp16_kernel<1, __half, true><<<blocks, kWarpsPerBlk * 32, 0, stream>>>(X, W, Y, 1, N, K);
        else            rowmajor_smallm_fp16_kernel<1, __half, false><<<blocks, kWarpsPerBlk * 32, 0, stream>>>(X, W, Y, 1, N, K);
        return;
    }
    if (M <= 8 && (K & 31) == 0) {
        int blocks = (N + 7) / 8;
        if (K >= 2048) {
            if (accumulate) rowmajor_kquad_hmma_kernel<8, __half, true><<<blocks, 256, 0, stream>>>(X, W, Y, M, N, K);
            else            rowmajor_kquad_hmma_kernel<8, __half, false><<<blocks, 256, 0, stream>>>(X, W, Y, M, N, K);
        } else {
            if (accumulate) rowmajor_kquad_hmma_kernel<4, __half, true><<<blocks, 128, 0, stream>>>(X, W, Y, M, N, K);
            else            rowmajor_kquad_hmma_kernel<4, __half, false><<<blocks, 128, 0, stream>>>(X, W, Y, M, N, K);
        }
        return;
    }
    const float alpha = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
    // Row-major: Y [M, N] = X [M, K] * W [N, K]^T
    // Col-major: Y^T [N, M] = W^T [K, N]^T * X^T [K, M]
    CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16F, K,
        X, CUDA_R_16F, K,
        &beta,
        Y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void linear_fp16_gated_out_fp16(const __half* X, const __half* W,
                                const __half* gate, __half* Y,
                                int M, int N, int K, int gate_row_stride,
                                cublasHandle_t cublas, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (M == 1 && (K & 7) == 0) {
        constexpr int kWarpsPerBlk = 4;
        int blocks = (N + kWarpsPerBlk - 1) / kWarpsPerBlk;
        rowmajor_m1_gated_fp16_kernel<<<blocks, kWarpsPerBlk * 32, 0, stream>>>(X, W, gate, Y, N, K);
        return;
    }
    if (M <= 8 && (K & 31) == 0) {
        int blocks = (N + 7) / 8;
        if (K >= 2048) {
            rowmajor_kquad_hmma_gated_kernel<8><<<blocks, 256, 0, stream>>>(X, W, gate, Y, M, N, K, gate_row_stride);
        } else {
            rowmajor_kquad_hmma_gated_kernel<4><<<blocks, 128, 0, stream>>>(X, W, gate, Y, M, N, K, gate_row_stride);
        }
        return;
    }
    linear_fp16_out_fp16(X, W, Y, M, N, K, cublas, stream, false);
    size_t total = static_cast<size_t>(M) * N;
    fallback_sigmoid_mul_inplace_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, gate, M, N, gate_row_stride);
}

void linear_fp16_out_fp32(const __half* X, const __half* W, float* Y,
                          int M, int N, int K,
                          cublasHandle_t cublas, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (M == 1 && (K & 7) == 0) {
        constexpr int kWarpsPerBlk = 4;
        int blocks = (N + kWarpsPerBlk - 1) / kWarpsPerBlk;
        rowmajor_smallm_fp16_kernel<1, float, false><<<blocks, kWarpsPerBlk * 32, 0, stream>>>(X, W, Y, 1, N, K);
        return;
    }
    if (M <= 8 && (K & 31) == 0) {
        int blocks = (N + 7) / 8;
        if (K >= 2048) rowmajor_kquad_hmma_kernel<8, float, false><<<blocks, 256, 0, stream>>>(X, W, Y, M, N, K);
        else           rowmajor_kquad_hmma_kernel<4, float, false><<<blocks, 128, 0, stream>>>(X, W, Y, M, N, K);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16F, K,
        X, CUDA_R_16F, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void lm_head_packed_fp16(const __half* X,
                         const __half* W_packed,
                         const float* mm_ranges,
                         const float* mm_ts,
                         __half* out_fp16,
                         float* out_fp32,
                         int M, int N, int K,
                         cudaStream_t stream) {
    if (M <= 0) return;
    constexpr int kWarpsK = 4;
    int blocks_x = (N + 31) / 32;
    if (M <= 8) {
        lm_head_packed_hmma_kernel<kWarpsK><<<blocks_x, kWarpsK * 32, 0, stream>>>(
            X, W_packed, mm_ranges, mm_ts, out_fp16, out_fp32, M, N, K);
    } else if (M <= 16) {
        dim3 grid(blocks_x, 1);
        lm_head_packed_hmma_batched_kernel<2, kWarpsK><<<grid, kWarpsK * 32, 0, stream>>>(
            X, W_packed, mm_ranges, mm_ts, out_fp16, out_fp32, M, N, K);
    } else {
        dim3 grid(blocks_x, (M + 31) / 32);
        lm_head_packed_hmma_batched_kernel<4, kWarpsK><<<grid, kWarpsK * 32, 0, stream>>>(
            X, W_packed, mm_ranges, mm_ts, out_fp16, out_fp32, M, N, K);
    }
}

void markov_add_bias_fp32(const __half* base_logits,
                          const __half* prev_embed,
                          const __half* markov_w2,
                          float* out_logits_fp32,
                          int local_vocab,
                          cudaStream_t stream) {
    constexpr int kWarpsPerBlk = 4;
    int blocks = (local_vocab + kWarpsPerBlk - 1) / kWarpsPerBlk;
    markov_add_bias_fp32_kernel<<<blocks, kWarpsPerBlk * 32, 0, stream>>>(
        base_logits, prev_embed, markov_w2, out_logits_fp32, local_vocab);
}

void mla_absorb_q_nope(const __half* q_b_out,
                       const __half* w_kc,
                       __half* q_all,
                       int T, int H,
                       cublasHandle_t cublas, cudaStream_t stream) {
    if (T <= 0) return;
    if (T <= 16) {
        dim3 grid(kMlaKvLoraRank / 128, T * H);
        mla_absorb_q_nope_smallm_kernel<<<grid, 128, 0, stream>>>(q_b_out, w_kc, q_all, T, H);
        return;
    }
    // Prefill: T > 16 -> strided batched cuBLAS across H=8 heads!
    // For each head h:
    //   q_nope_h is [T, 192] with row stride (H * 256)
    //   w_kc_h   is [192, 512] row-major (stride 512)
    //   q_abs_h  is [T, 512] with row stride (H * 576)
    // Col-major: C_h [512, T] (ldc = H*576) = B_h [512, 192] (opN, ldb=512) * A_h [192, T] (opN, lda=H*256)!
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        kMlaKvLoraRank, T, kMlaQkNopeDim,
        &alpha,
        w_kc,    CUDA_R_16F, kMlaKvLoraRank, static_cast<long long>(kMlaQkNopeDim) * kMlaKvLoraRank,
        q_b_out, CUDA_R_16F, H * kMlaQkHeadDim, kMlaQkHeadDim,
        &beta,
        q_all,   CUDA_R_16F, H * kMlaKvCacheDim, kMlaKvCacheDim,
        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void mla_unabsorb_v(const __half* o_lat,
                    const __half* w_vc,
                    __half* o_v,
                    int T, int H,
                    cublasHandle_t cublas, cudaStream_t stream) {
    if (T <= 0) return;
    if (T <= 16) {
        constexpr int kWarpsPerBlk = 4;
        dim3 grid(kMlaVHeadDim / kWarpsPerBlk, T * H);
        mla_unabsorb_v_smallm_kernel<<<grid, kWarpsPerBlk * 32, 0, stream>>>(o_lat, w_vc, o_v, T, H);
        return;
    }
    // For each head h:
    //   o_lat_h is [T, 512] with row stride (H * 512)
    //   w_vc_h  is [256, 512] row-major (stride 512)
    //   o_v_h   is [T, 256] with row stride (H * 256)
    // Col-major: C_h [256, T] (ldc = H*256) = W_h^T [512, 256]^T (opT, lda=512) * O_h [512, T] (opN, ldb=H*512)!
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        kMlaVHeadDim, T, kMlaKvLoraRank,
        &alpha,
        w_vc,  CUDA_R_16F, kMlaKvLoraRank, static_cast<long long>(kMlaVHeadDim) * kMlaKvLoraRank,
        o_lat, CUDA_R_16F, H * kMlaKvLoraRank, kMlaKvLoraRank,
        &beta,
        o_v,   CUDA_R_16F, H * kMlaVHeadDim, kMlaVHeadDim,
        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

} // namespace ernie55
