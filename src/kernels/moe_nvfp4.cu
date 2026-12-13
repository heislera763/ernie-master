#include "kernels/moe_nvfp4.cuh"
#include "common/cuda_utils.h"

#include <cfloat>
#include <cstdio>

namespace ernie55 {

namespace {

constexpr int kMaxDecodeM = 8;
constexpr int kMaxUniqueDecodeExperts = kMaxDecodeM * kTopK; // 80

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

__device__ __forceinline__ float situ_f32(float gate, float up) {
    float g = kSituBeta * tanhf(gate * (1.0f / kSituBeta)) * (1.0f / (1.0f + expf(-gate)));
    float u = kSituLinearBeta * tanhf(up * (1.0f / kSituLinearBeta));
    return g * u;
}

__device__ __forceinline__ uint32_t unpack_nvfp4_scaled(uint32_t byte_val, __half2 sc2) {
    uint32_t u = unpack_nvfp4_pair_subnorm(byte_val);
    __half2 h;
    memcpy(&h, &u, sizeof(h));
    h = __hmul2(h, sc2);
    uint32_t out;
    memcpy(&out, &h, sizeof(out));
    return out;
}

// ============================================================================
// 1. Multi-Router Top-10 (2 routers, 512 experts, sigmoid sum + bias + renorm)
//    1 CTA (256 threads) per token -> 2 experts/thread -> < 2 us for M=8!
// ============================================================================
__global__ void multi_router_topk_kernel(
    const float* __restrict__ logits,           // [T, 1024]
    const float* __restrict__ e_score_bias,     // [512]
    const float* __restrict__ per_expert_scale, // [512]
    float* __restrict__ topk_weights,           // [T, 10]
    int32_t* __restrict__ topk_ids,             // [T, 10]
    int T) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x; // 0..255

    const float* row = logits + static_cast<size_t>(tok) * (2 * kNumExperts);
    __shared__ float s_scores[kNumExperts];
    __shared__ float s_biased[kNumExperts];

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int e = tid + u * 256;
        float s0 = 1.0f / (1.0f + expf(-row[e]));
        float s1 = 1.0f / (1.0f + expf(-row[kNumExperts + e]));
        float sc = s0 + s1;
        s_scores[e] = sc;
        s_biased[e] = sc + e_score_bias[e];
    }
    __syncthreads();

    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ float s_top_scores[kTopK];
    __shared__ int32_t s_top_ids[kTopK];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    unsigned mask = 0xffffffffu;

    for (int k = 0; k < kTopK; ++k) {
        float v0 = s_biased[tid];
        float v1 = s_biased[tid + 256];
        float bv = (v1 > v0) ? v1 : v0;
        int32_t bi = (v1 > v0) ? (tid + 256) : tid;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(mask, bv, off);
            int32_t oi = __shfl_down_sync(mask, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wval[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_wval[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_widx[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(mask, wv, off);
                int32_t oi = __shfl_down_sync(mask, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                s_top_ids[k] = wi;
                s_top_scores[k] = s_scores[wi];
                s_biased[wi] = -FLT_MAX;
            }
        }
        __syncthreads();
    }

    if (tid < kTopK) {
        float denom = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) denom += s_top_scores[k];
        if (denom == 0.0f) denom = 1.0f;
        int32_t eid = s_top_ids[tid];
        topk_ids[tok * kTopK + tid] = eid;
        topk_weights[tok * kTopK + tid] = (s_top_scores[tid] / denom) * per_expert_scale[eid];
    }
}

// ============================================================================
// 2. DECODE (M <= 8) Routed NVFP4 MoE — 100% CUDA-Graph Capturable!
//    Parallel 256-thread shared-memory planner (~2.9 us) +
//    K-Quadpair HMMA.884 W13/W2 (100% 256B coalesced w_q + 32B coalesced w_scale!)
// ============================================================================
__global__ void moe_decode_plan_kernel(
    const float* __restrict__ topk_weights, // [M, 10]
    const int32_t* __restrict__ topk_ids,   // [M, 10]
    int M,
    int32_t* __restrict__ d_num_unique,
    int32_t* __restrict__ active_exp,
    uint8_t* __restrict__ active_mask,
    float* __restrict__ active_w) {
    __shared__ uint32_t s_mask[kNumExperts];
    __shared__ float    s_w[kNumExperts][kMaxDecodeM];
    __shared__ int32_t  s_count;

    const int tid = threadIdx.x; // 0..255
    s_mask[tid] = 0;
    s_mask[tid + 256] = 0;
    if (tid == 0) s_count = 0;

    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* sw4 = reinterpret_cast<float4*>(&s_w[0][0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) sw4[tid + i * 256] = z;
    __syncthreads();

    if (tid < M * kTopK) {
        int m = tid / kTopK;
        int e = topk_ids[tid];
        atomicOr(&s_mask[e], 1u << m);
        atomicAdd(&s_w[e][m], topk_weights[tid]);
    }
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int e = tid + u * 256;
        uint32_t msk = s_mask[e];
        if (msk) {
            int slot = atomicAdd(&s_count, 1);
            active_exp[slot] = e;
            active_mask[slot] = static_cast<uint8_t>(msk);
            *reinterpret_cast<float4*>(&active_w[slot * kMaxDecodeM + 0]) =
                *reinterpret_cast<float4*>(&s_w[e][0]);
            *reinterpret_cast<float4*>(&active_w[slot * kMaxDecodeM + 4]) =
                *reinterpret_cast<float4*>(&s_w[e][4]);
        }
    }
    __syncthreads();
    if (tid == 0) *d_num_unique = s_count;
}

// K-Quadpair Decode W1 + W3 + SiTU:
//   - 1 warp processes 8 N-rows with grp=0..3 reading 4 CONSECUTIVE K-groups
//     -> 256B contiguous w13_q + 32B contiguous w13_scale (ZERO sector waste!)
//   - Block: 128 threads = 2 W1 warps + 2 W3 warps for the same 8 N-rows (tiny 256B smem!)
//   - Grid: (80, 32) -> 256 / 8 = 32 N-blocks -> fills all 80 V100 SMs!
template <int WARPS_K_HALF>
__global__ void moe_decode_w13_situ_kernel(
    const __half* __restrict__ latent,     // [M, 2048]
    const uint64_t* __restrict__ w13_q,    // [512, 64, 128, 8]
    const uint8_t* __restrict__ w13_scale, // [512, 64, 128, 8]
    const float* __restrict__ w13_scale2,  // [512, 2]
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ active_exp,
    const uint8_t* __restrict__ active_mask,
    __half* __restrict__ inter_out,        // [80, 8, 256]
    int M) {
    const int u = blockIdx.y;
    if (u >= *d_num_unique) return;

    const int e = active_exp[u];
    const uint8_t tmask = active_mask[u];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int is_w3 = (wid >= WARPS_K_HALF) ? 1 : 0;
    const int kwid = is_w3 ? (wid - WARPS_K_HALF) : wid;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_local = blockIdx.x * 8;
    const int n_full = is_w3 ? (kMoeInterPerRank + n_local) : n_local;

    constexpr int kNFull = 2 * kMoeInterPerRank; // 512
    constexpr int kKG = kMoeLatentSize / 16;     // 128
    const size_t exp_stride = static_cast<size_t>(kNFull) * kKG;
    const uint64_t* e_q = w13_q + static_cast<size_t>(e) * exp_stride
                        + static_cast<size_t>(n_full >> 3) * kKG * 8;
    const uint8_t*  e_s = w13_scale + static_cast<size_t>(e) * exp_stride
                        + static_cast<size_t>(n_full >> 3) * kKG * 8;

    const bool active_row = (r8 < M) && ((tmask >> r8) & 1u);
    const uint4* X_row = reinterpret_cast<const uint4*>(
        latent + static_cast<size_t>(active_row ? r8 : 0) * kMoeLatentSize);

    float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;

    for (int kg = kwid * 4 + grp; kg < kKG; kg += WARPS_K_HALF * 4) {
        size_t off = static_cast<size_t>(kg) * 8 + r8;
        uint64_t w64 = __ldg(e_q + off);
        uint32_t sc_u8 = __ldg(e_s + off);
        uint4 x0 = active_row ? __ldg(X_row + kg * 2)     : make_uint4(0, 0, 0, 0);
        uint4 x1 = active_row ? __ldg(X_row + kg * 2 + 1) : make_uint4(0, 0, 0, 0);
        __half2 sc2 = __half2half2(decode_e4m3_scale_x128(sc_u8));
        uint32_t wlo = static_cast<uint32_t>(w64);
        uint32_t whi = static_cast<uint32_t>(w64 >> 32);

        uint32_t a0 = unpack_nvfp4_scaled(wlo & 0xFFu, sc2);
        uint32_t a1 = unpack_nvfp4_scaled((wlo >> 8) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a0, a1, x0.x, x0.y);
        uint32_t a2 = unpack_nvfp4_scaled((wlo >> 16) & 0xFFu, sc2);
        uint32_t a3 = unpack_nvfp4_scaled((wlo >> 24) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a2, a3, x0.z, x0.w);

        uint32_t a4 = unpack_nvfp4_scaled(whi & 0xFFu, sc2);
        uint32_t a5 = unpack_nvfp4_scaled((whi >> 8) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a4, a5, x1.x, x1.y);
        uint32_t a6 = unpack_nvfp4_scaled((whi >> 16) & 0xFFu, sc2);
        uint32_t a7 = unpack_nvfp4_scaled((whi >> 24) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a6, a7, x1.z, x1.w);
    }

    unsigned mask = 0xffffffffu;
    float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] += __shfl_xor_sync(mask, d[i], 4);
        d[i] += __shfl_xor_sync(mask, d[i], 8);
    }

    __shared__ float smem[2][WARPS_K_HALF][8][8];
    if (grp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) smem[is_w3][kwid][r8][i] = d[i];
    }
    __syncthreads();

    if (wid == 0 && grp == 0) {
        const float s2_w1 = w13_scale2[e * 2 + 0];
        const float s2_w3 = w13_scale2[e * 2 + 1];
        const int p = lane & 1;
        const int q = (lane >> 1) & 1;
        const int h = (lane >> 4) & 1;
        const int n0 = n_local + p + 4 * h;
        const int n1 = n0 + 2;
        const int m_idx[8] = {q * 2, q * 2 + 1, q * 2, q * 2 + 1,
                              q * 2 + 4, q * 2 + 5, q * 2 + 4, q * 2 + 5};
        const int n_idx[8] = {n0, n0, n1, n1, n0, n0, n1, n1};

        __half* dst_base = inter_out + static_cast<size_t>(u) * kMaxDecodeM * kMoeInterPerRank;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int m = m_idx[i];
            if (m < M && ((tmask >> m) & 1u)) {
                float gv = smem[0][0][r8][i];
                float uv = smem[1][0][r8][i];
#pragma unroll
                for (int w = 1; w < WARPS_K_HALF; ++w) {
                    gv += smem[0][w][r8][i];
                    uv += smem[1][w][r8][i];
                }
                dst_base[m * kMoeInterPerRank + n_idx[i]] =
                    __float2half_rn(situ_f32(gv * s2_w1, uv * s2_w3));
            }
        }
    }
}

// K-Quadpair Decode W2 + Weighted Combine (ZERO shared memory, ZERO barriers!)
//   - 1 warp computes 8 N-rows across all 16 K-groups in 4 unrolled iterations
//     (256B contiguous w2_q + 32B contiguous w2_scale!)
//   - Block: 128 threads (4 independent warps = 32 N-rows/CTA) -> Grid: (80, 64)
__global__ void moe_decode_w2_combine_kernel(
    const __half* __restrict__ inter_in,   // [80, 8, 256]
    const uint64_t* __restrict__ w2_q,     // [512, 256, 16, 8]
    const uint8_t* __restrict__ w2_scale,  // [512, 256, 16, 8]
    const float* __restrict__ w2_scale2,   // [512]
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ active_exp,
    const uint8_t* __restrict__ active_mask,
    const float* __restrict__ active_w,    // [80, 8]
    float* __restrict__ routed_f32,        // [M, 2048]
    int M) {
    const int u = blockIdx.y;
    if (u >= *d_num_unique) return;

    const int e = active_exp[u];
    const uint8_t tmask = active_mask[u];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = blockIdx.x * 32 + wid * 8;
    if (n_base >= kMoeLatentSize) return;

    constexpr int kKG = kMoeInterPerRank / 16; // 16 -> 4 iterations of 4 K-groups
    const size_t exp_stride = static_cast<size_t>(kMoeLatentSize) * kKG;
    const uint64_t* e_q = w2_q + static_cast<size_t>(e) * exp_stride
                        + static_cast<size_t>(n_base >> 3) * kKG * 8;
    const uint8_t*  e_s = w2_scale + static_cast<size_t>(e) * exp_stride
                        + static_cast<size_t>(n_base >> 3) * kKG * 8;

    const bool active_row = (r8 < M) && ((tmask >> r8) & 1u);
    const uint4* X_row = reinterpret_cast<const uint4*>(
        inter_in + (static_cast<size_t>(u) * kMaxDecodeM + (active_row ? r8 : 0)) * kMoeInterPerRank);

    float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int kg = it * 4 + grp;
        size_t off = static_cast<size_t>(kg) * 8 + r8;
        uint64_t w64 = __ldg(e_q + off);
        uint32_t sc_u8 = __ldg(e_s + off);
        uint4 x0 = active_row ? __ldg(X_row + kg * 2)     : make_uint4(0, 0, 0, 0);
        uint4 x1 = active_row ? __ldg(X_row + kg * 2 + 1) : make_uint4(0, 0, 0, 0);
        __half2 sc2 = __half2half2(decode_e4m3_scale_x128(sc_u8));
        uint32_t wlo = static_cast<uint32_t>(w64);
        uint32_t whi = static_cast<uint32_t>(w64 >> 32);

        uint32_t a0 = unpack_nvfp4_scaled(wlo & 0xFFu, sc2);
        uint32_t a1 = unpack_nvfp4_scaled((wlo >> 8) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a0, a1, x0.x, x0.y);
        uint32_t a2 = unpack_nvfp4_scaled((wlo >> 16) & 0xFFu, sc2);
        uint32_t a3 = unpack_nvfp4_scaled((wlo >> 24) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a2, a3, x0.z, x0.w);

        uint32_t a4 = unpack_nvfp4_scaled(whi & 0xFFu, sc2);
        uint32_t a5 = unpack_nvfp4_scaled((whi >> 8) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a4, a5, x1.x, x1.y);
        uint32_t a6 = unpack_nvfp4_scaled((whi >> 16) & 0xFFu, sc2);
        uint32_t a7 = unpack_nvfp4_scaled((whi >> 24) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a6, a7, x1.z, x1.w);
    }

    unsigned mask = 0xffffffffu;
    float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] += __shfl_xor_sync(mask, d[i], 4);
        d[i] += __shfl_xor_sync(mask, d[i], 8);
    }

    if (grp == 0) {
        const float s2 = w2_scale2[e];
        const int p = lane & 1;
        const int q = (lane >> 1) & 1;
        const int h = (lane >> 4) & 1;
        const int n0 = n_base + p + 4 * h;
        const int n1 = n0 + 2;
        const int m_idx[8] = {q * 2, q * 2 + 1, q * 2, q * 2 + 1,
                              q * 2 + 4, q * 2 + 5, q * 2 + 4, q * 2 + 5};
        const int n_idx[8] = {n0, n0, n1, n1, n0, n0, n1, n1};
        const float* uw = active_w + u * kMaxDecodeM;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int m = m_idx[i];
            if (m < M && ((tmask >> m) & 1u)) {
                atomicAdd(&routed_f32[m * kMoeLatentSize + n_idx[i]], d[i] * s2 * uw[m]);
            }
        }
    }
}

__global__ void f32_to_fp16_vec_kernel(const float* __restrict__ src,
                                       __half* __restrict__ dst,
                                       size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

// ============================================================================
// 3. PREFILL (M > 8) Grouped NVFP4 MoE — TILE_M=32, 1 M-warp (ZERO weight redundancy!)
// ============================================================================
__global__ void moe_prefill_count_kernel(const int32_t* __restrict__ topk_ids,
                                         int32_t* __restrict__ exp_counts,
                                         int total_pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_pairs) {
        atomicAdd(&exp_counts[topk_ids[i]], 1);
    }
}

// Parallel 256-thread prefix sum + TILE_M tile descriptor builder (< 10 us!)
template <int TILE_M>
__global__ void moe_prefill_prefix_and_tiles_kernel(
    const int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_cursor,
    int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ d_num_tiles) {
    __shared__ int32_t s_c[kNumExperts];
    __shared__ int32_t s_off[kNumExperts];
    __shared__ int32_t s_nt[kNumExperts];
    __shared__ int32_t s_toff[kNumExperts];

    const int tid = threadIdx.x; // 0..255
    int c0 = exp_counts[tid];
    int c1 = exp_counts[tid + 256];
    s_c[tid] = c0;
    s_c[tid + 256] = c1;
    s_nt[tid] = (c0 + (TILE_M - 1)) / TILE_M;
    s_nt[tid + 256] = (c1 + (TILE_M - 1)) / TILE_M;
    __syncthreads();

    if (tid < 32) {
        int sum_c = 0, sum_t = 0;
        int base = tid * 16;
        for (int i = 0; i < 16; ++i) {
            s_off[base + i] = sum_c;
            s_toff[base + i] = sum_t;
            sum_c += s_c[base + i];
            sum_t += s_nt[base + i];
        }
        unsigned mask = 0xffffffffu;
        int scan_c = sum_c, scan_t = sum_t;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int vc = __shfl_up_sync(mask, scan_c, off);
            int vt = __shfl_up_sync(mask, scan_t, off);
            if (tid >= off) {
                scan_c += vc;
                scan_t += vt;
            }
        }
        int excl_c = scan_c - sum_c;
        int excl_t = scan_t - sum_t;
        for (int i = 0; i < 16; ++i) {
            s_off[base + i] += excl_c;
            s_toff[base + i] += excl_t;
        }
        if (tid == 31) {
            exp_offsets[kNumExperts] = scan_c;
            *d_num_tiles = scan_t;
        }
    }
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int e = tid + u * 256;
        int c = s_c[e];
        int off = s_off[e];
        int toff = s_toff[e];
        exp_offsets[e] = off;
        exp_cursor[e] = off;
        for (int s = 0, k = 0; s < c; s += TILE_M, ++k) {
            tile_exp[toff + k] = e;
            tile_start[toff + k] = off + s;
            tile_count[toff + k] = min(TILE_M, c - s);
        }
    }
}

// ============================================================================
// 2b. BATCHED DECODE (M = 9..64) K-Quadpair TILE_M=8 NVFP4 MoE!
//     - Grid: (N-blocks, max_tiles) -> expert-major streaming, ZERO atomicAdd column contention!
//     - W13: WARPS_K_HALF=2 (4 warps = 128 threads, 16 K-iters, max SM occupancy)
//     - W2:  4 warps = 128 threads (32 N-rows/CTA) + 4-pair preloaded tok4/rw4 scatter
// ============================================================================
template <int WARPS_K_HALF>
__global__ void moe_batched8_w13_situ_kernel(
    const __half* __restrict__ latent,     // [T, 2048]
    const uint64_t* __restrict__ w13_q,    // [512, 64, 128, 8]
    const uint8_t* __restrict__ w13_scale, // [512, 64, 128, 8]
    const float* __restrict__ w13_scale2,  // [512, 2]
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_tok,
    __half* __restrict__ inter_out) {      // [T*10, 256]
    const int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    const int e = tile_exp[tile_id];
    const int t_start = tile_start[tile_id];
    const int t_cnt = tile_count[tile_id];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int is_w3 = (wid >= WARPS_K_HALF) ? 1 : 0;
    const int kwid = is_w3 ? (wid - WARPS_K_HALF) : wid;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_local = blockIdx.x * 8;
    const int n_full = is_w3 ? (kMoeInterPerRank + n_local) : n_local;

    constexpr int kNFull = 2 * kMoeInterPerRank;
    constexpr int kKG = kMoeLatentSize / 16;
    const size_t exp_stride = static_cast<size_t>(kNFull) * kKG;
    const uint64_t* e_q = w13_q + static_cast<size_t>(e) * exp_stride
                        + static_cast<size_t>(n_full >> 3) * kKG * 8;
    const uint8_t*  e_s = w13_scale + static_cast<size_t>(e) * exp_stride
                        + static_cast<size_t>(n_full >> 3) * kKG * 8;

    const bool active_row = (r8 < t_cnt);
    const int tok_r8 = active_row ? __ldg(sorted_tok + t_start + r8) : 0;
    const uint4* X_row = reinterpret_cast<const uint4*>(
        latent + static_cast<size_t>(tok_r8) * kMoeLatentSize);

    float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;

    for (int kg = kwid * 4 + grp; kg < kKG; kg += WARPS_K_HALF * 4) {
        size_t off = static_cast<size_t>(kg) * 8 + r8;
        uint64_t w64 = __ldg(e_q + off);
        uint32_t sc_u8 = __ldg(e_s + off);
        uint4 x0 = active_row ? __ldg(X_row + kg * 2)     : make_uint4(0, 0, 0, 0);
        uint4 x1 = active_row ? __ldg(X_row + kg * 2 + 1) : make_uint4(0, 0, 0, 0);
        __half2 sc2 = __half2half2(decode_e4m3_scale_x128(sc_u8));
        uint32_t wlo = static_cast<uint32_t>(w64);
        uint32_t whi = static_cast<uint32_t>(w64 >> 32);

        uint32_t a0 = unpack_nvfp4_scaled(wlo & 0xFFu, sc2);
        uint32_t a1 = unpack_nvfp4_scaled((wlo >> 8) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a0, a1, x0.x, x0.y);
        uint32_t a2 = unpack_nvfp4_scaled((wlo >> 16) & 0xFFu, sc2);
        uint32_t a3 = unpack_nvfp4_scaled((wlo >> 24) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a2, a3, x0.z, x0.w);

        uint32_t a4 = unpack_nvfp4_scaled(whi & 0xFFu, sc2);
        uint32_t a5 = unpack_nvfp4_scaled((whi >> 8) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a4, a5, x1.x, x1.y);
        uint32_t a6 = unpack_nvfp4_scaled((whi >> 16) & 0xFFu, sc2);
        uint32_t a7 = unpack_nvfp4_scaled((whi >> 24) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a6, a7, x1.z, x1.w);
    }

    unsigned mask = 0xffffffffu;
    float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] += __shfl_xor_sync(mask, d[i], 4);
        d[i] += __shfl_xor_sync(mask, d[i], 8);
    }

    __shared__ float smem[2][WARPS_K_HALF][8][8];
    if (grp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) smem[is_w3][kwid][r8][i] = d[i];
    }
    __syncthreads();

    if (wid == 0 && grp == 0) {
        const float s2_w1 = w13_scale2[e * 2 + 0];
        const float s2_w3 = w13_scale2[e * 2 + 1];
        const int p = lane & 1;
        const int q = (lane >> 1) & 1;
        const int h = (lane >> 4) & 1;
        const int n0 = n_local + p + 4 * h;
        const int n1 = n0 + 2;
        const int m_idx[8] = {q * 2, q * 2 + 1, q * 2, q * 2 + 1,
                              q * 2 + 4, q * 2 + 5, q * 2 + 4, q * 2 + 5};
        const int n_idx[8] = {n0, n0, n1, n1, n0, n0, n1, n1};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int m = m_idx[i];
            if (m < t_cnt) {
                float gv = smem[0][0][r8][i];
                float uv = smem[1][0][r8][i];
#pragma unroll
                for (int w = 1; w < WARPS_K_HALF; ++w) {
                    gv += smem[0][w][r8][i];
                    uv += smem[1][w][r8][i];
                }
                inter_out[static_cast<size_t>(t_start + m) * kMoeInterPerRank + n_idx[i]] =
                    __float2half_rn(situ_f32(gv * s2_w1, uv * s2_w3));
            }
        }
    }
}

__global__ void moe_batched8_w2_scatter_kernel(
    const __half* __restrict__ inter_in,   // [T*10, 256]
    const uint64_t* __restrict__ w2_q,     // [512, 256, 16, 8]
    const uint8_t* __restrict__ w2_scale,  // [512, 256, 16, 8]
    const float* __restrict__ w2_scale2,   // [512]
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    float* __restrict__ routed_f32) {      // [T, 2048]
    const int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    const int e = tile_exp[tile_id];
    const int t_start = tile_start[tile_id];
    const int t_cnt = tile_count[tile_id];
    const int tid = threadIdx.x; // 0..127 (4 warps = 32 N-rows/CTA!)
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = blockIdx.x * 32 + wid * 8;
    if (n_base >= kMoeLatentSize) return;

    constexpr int kKG = kMoeInterPerRank / 16; // 16
    const size_t exp_stride = static_cast<size_t>(kMoeLatentSize) * kKG;
    const uint64_t* e_q = w2_q + static_cast<size_t>(e) * exp_stride
                        + static_cast<size_t>(n_base >> 3) * kKG * 8;
    const uint8_t*  e_s = w2_scale + static_cast<size_t>(e) * exp_stride
                        + static_cast<size_t>(n_base >> 3) * kKG * 8;

    const bool active_row = (r8 < t_cnt);
    const uint4* X_row = reinterpret_cast<const uint4*>(
        inter_in + static_cast<size_t>(t_start + (active_row ? r8 : 0)) * kMoeInterPerRank);

    float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int kg = it * 4 + grp;
        size_t off = static_cast<size_t>(kg) * 8 + r8;
        uint64_t w64 = __ldg(e_q + off);
        uint32_t sc_u8 = __ldg(e_s + off);
        uint4 x0 = active_row ? __ldg(X_row + kg * 2)     : make_uint4(0, 0, 0, 0);
        uint4 x1 = active_row ? __ldg(X_row + kg * 2 + 1) : make_uint4(0, 0, 0, 0);
        __half2 sc2 = __half2half2(decode_e4m3_scale_x128(sc_u8));
        uint32_t wlo = static_cast<uint32_t>(w64);
        uint32_t whi = static_cast<uint32_t>(w64 >> 32);

        uint32_t a0 = unpack_nvfp4_scaled(wlo & 0xFFu, sc2);
        uint32_t a1 = unpack_nvfp4_scaled((wlo >> 8) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a0, a1, x0.x, x0.y);
        uint32_t a2 = unpack_nvfp4_scaled((wlo >> 16) & 0xFFu, sc2);
        uint32_t a3 = unpack_nvfp4_scaled((wlo >> 24) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a2, a3, x0.z, x0.w);

        uint32_t a4 = unpack_nvfp4_scaled(whi & 0xFFu, sc2);
        uint32_t a5 = unpack_nvfp4_scaled((whi >> 8) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a4, a5, x1.x, x1.y);
        uint32_t a6 = unpack_nvfp4_scaled((whi >> 16) & 0xFFu, sc2);
        uint32_t a7 = unpack_nvfp4_scaled((whi >> 24) & 0xFFu, sc2);
        hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, a6, a7, x1.z, x1.w);
    }

    unsigned mask = 0xffffffffu;
    float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] += __shfl_xor_sync(mask, d[i], 4);
        d[i] += __shfl_xor_sync(mask, d[i], 8);
    }

    if (grp == 0) {
        const float s2 = w2_scale2[e];
        const int p = lane & 1;
        const int q = (lane >> 1) & 1;
        const int h = (lane >> 4) & 1;
        const int n0 = n_base + p + 4 * h;
        const int n1 = n0 + 2;
        const int m_uniq[4] = {q * 2, q * 2 + 1, q * 2 + 4, q * 2 + 5};
        int   tok4[4];
        float rw4[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (m_uniq[u] < t_cnt) {
                tok4[u] = __ldg(sorted_tok + t_start + m_uniq[u]);
                rw4[u]  = __ldg(sorted_w + t_start + m_uniq[u]) * s2;
            } else {
                tok4[u] = -1;
                rw4[u]  = 0.0f;
            }
        }
        if (tok4[0] >= 0) {
            atomicAdd(&routed_f32[static_cast<size_t>(tok4[0]) * kMoeLatentSize + n0], d[0] * rw4[0]);
            atomicAdd(&routed_f32[static_cast<size_t>(tok4[0]) * kMoeLatentSize + n1], d[2] * rw4[0]);
        }
        if (tok4[1] >= 0) {
            atomicAdd(&routed_f32[static_cast<size_t>(tok4[1]) * kMoeLatentSize + n0], d[1] * rw4[1]);
            atomicAdd(&routed_f32[static_cast<size_t>(tok4[1]) * kMoeLatentSize + n1], d[3] * rw4[1]);
        }
        if (tok4[2] >= 0) {
            atomicAdd(&routed_f32[static_cast<size_t>(tok4[2]) * kMoeLatentSize + n0], d[4] * rw4[2]);
            atomicAdd(&routed_f32[static_cast<size_t>(tok4[2]) * kMoeLatentSize + n1], d[6] * rw4[2]);
        }
        if (tok4[3] >= 0) {
            atomicAdd(&routed_f32[static_cast<size_t>(tok4[3]) * kMoeLatentSize + n0], d[5] * rw4[3]);
            atomicAdd(&routed_f32[static_cast<size_t>(tok4[3]) * kMoeLatentSize + n1], d[7] * rw4[3]);
        }
    }
}

__global__ void moe_prefill_scatter_kernel(const int32_t* __restrict__ topk_ids,
                                           const float* __restrict__ topk_weights,
                                           int32_t* __restrict__ exp_cursor,
                                           int32_t* __restrict__ sorted_tok,
                                           float* __restrict__ sorted_w,
                                           int total_pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_pairs) {
        int e = topk_ids[i];
        int pos = atomicAdd(&exp_cursor[e], 1);
        sorted_tok[pos] = i / kTopK;
        sorted_w[pos] = topk_weights[i];
    }
}

// Prefill TILE_M=32 x TILE_N=64 Fused W1 + W3 + SiTU:
//   - 128 threads = 2 W1 warps + 2 W3 warps -> 1 M-warp (ZERO redundant weight loads!)
//   - CTA-uniform dynamic M-tile early-skip (1..4 M-tiles of 8)
//   - Grid: (max_tiles, 4) -> 256 / 64 = 4 N-blocks
__global__ void moe_prefill_w13_situ_kernel(
    const __half* __restrict__ latent,     // [T, 2048]
    const uint64_t* __restrict__ w13_q,    // [512, 64, 128, 8]
    const uint8_t* __restrict__ w13_scale, // [512, 64, 128, 8]
    const float* __restrict__ w13_scale2,  // [512, 2]
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_tok,
    __half* __restrict__ inter_out) {      // [T*10, 256]
    const int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    const int e = tile_exp[tile_id];
    const int t_start = tile_start[tile_id];
    const int t_cnt = tile_count[tile_id];
    const int nb64 = blockIdx.x;

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0,1 = W1; 2,3 = W3
    const int is_w3 = wid >> 1;
    const int wn = wid & 1;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_local = nb64 * 64 + wn * 32 + grp * 8;
    const int n_full = is_w3 ? (kMoeInterPerRank + n_local) : n_local;

    __shared__ int32_t s_tok[32];
    if (tid < 32) {
        s_tok[tid] = (tid < t_cnt) ? sorted_tok[t_start + tid] : -1;
    }
    __syncthreads();

    __shared__ union {
        __half sX[2][32][40];
        float s_gate[32][64];
    } smem;

    constexpr int kNFull = 2 * kMoeInterPerRank;
    constexpr int kKG = kMoeLatentSize / 16; // 128
    const size_t exp_stride = static_cast<size_t>(kNFull) * kKG;
    const uint64_t* e_q = w13_q + static_cast<size_t>(e) * exp_stride;
    const uint8_t*  e_s = w13_scale + static_cast<size_t>(e) * exp_stride;
    const size_t w_off = static_cast<size_t>(n_full >> 3) * kKG * 8 + r8;

    const int load_m = tid >> 2;
    const int load_c8 = (tid & 3) * 8;
    const int load_tok = s_tok[load_m];

    auto load_stage = [&](int buf, int k_base) {
        uint4 v = (load_tok >= 0)
            ? __ldg(reinterpret_cast<const uint4*>(
                  latent + static_cast<size_t>(load_tok) * kMoeLatentSize + k_base + load_c8))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&smem.sX[buf][load_m][load_c8]) = v;
    };

    load_stage(0, 0);
    __syncthreads();

    float d[4][8] = {{0}};
    const int num_mt = (t_cnt + 7) >> 3;

    for (int ks = 0; ks < kMoeLatentSize / 32; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        if (ks + 1 < kMoeLatentSize / 32) {
            load_stage(nxt, (ks + 1) * 32);
        }

        const int kg0 = ks * 2;
        uint64_t w64_0 = __ldg(e_q + w_off + static_cast<size_t>(kg0 + 0) * 8);
        uint32_t sc_0  = __ldg(e_s + w_off + static_cast<size_t>(kg0 + 0) * 8);
        uint64_t w64_1 = __ldg(e_q + w_off + static_cast<size_t>(kg0 + 1) * 8);
        uint32_t sc_1  = __ldg(e_s + w_off + static_cast<size_t>(kg0 + 1) * 8);

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int sc_k = sub * 16;
            uint64_t w64 = (sub == 0) ? w64_0 : w64_1;
            uint32_t sc_u8 = (sub == 0) ? sc_0 : sc_1;
            __half2 sc2 = __half2half2(decode_e4m3_scale_x128(sc_u8));
            uint32_t wlo = static_cast<uint32_t>(w64), whi = static_cast<uint32_t>(w64 >> 32);

            uint32_t a0 = unpack_nvfp4_scaled(wlo & 0xFFu, sc2);
            uint32_t a1 = unpack_nvfp4_scaled((wlo >> 8) & 0xFFu, sc2);
            uint32_t a2 = unpack_nvfp4_scaled((wlo >> 16) & 0xFFu, sc2);
            uint32_t a3 = unpack_nvfp4_scaled((wlo >> 24) & 0xFFu, sc2);
            uint32_t a4 = unpack_nvfp4_scaled(whi & 0xFFu, sc2);
            uint32_t a5 = unpack_nvfp4_scaled((whi >> 8) & 0xFFu, sc2);
            uint32_t a6 = unpack_nvfp4_scaled((whi >> 16) & 0xFFu, sc2);
            uint32_t a7 = unpack_nvfp4_scaled((whi >> 24) & 0xFFu, sc2);

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < num_mt) {
                    uint4 x0 = *reinterpret_cast<const uint4*>(&smem.sX[cur][mt * 8 + r8][sc_k + 0]);
                    uint4 x1 = *reinterpret_cast<const uint4*>(&smem.sX[cur][mt * 8 + r8][sc_k + 8]);
                    hmma_m8n8k4(d[mt][0],d[mt][1],d[mt][2],d[mt][3],d[mt][4],d[mt][5],d[mt][6],d[mt][7], a0, a1, x0.x, x0.y);
                    hmma_m8n8k4(d[mt][0],d[mt][1],d[mt][2],d[mt][3],d[mt][4],d[mt][5],d[mt][6],d[mt][7], a2, a3, x0.z, x0.w);
                    hmma_m8n8k4(d[mt][0],d[mt][1],d[mt][2],d[mt][3],d[mt][4],d[mt][5],d[mt][6],d[mt][7], a4, a5, x1.x, x1.y);
                    hmma_m8n8k4(d[mt][0],d[mt][1],d[mt][2],d[mt][3],d[mt][4],d[mt][5],d[mt][6],d[mt][7], a6, a7, x1.z, x1.w);
                }
            }
        }
        __syncthreads();
    }

    const int p = lane & 1;
    const int q = (lane >> 1) & 1;
    const int h = (lane >> 4) & 1;
    const int n0_cta = wn * 32 + grp * 8 + p + 4 * h;
    const int n1_cta = n0_cta + 2;
    const int m_off[8] = {q * 2, q * 2 + 1, q * 2, q * 2 + 1,
                          q * 2 + 4, q * 2 + 5, q * 2 + 4, q * 2 + 5};
    const int nc_idx[8] = {n0_cta, n0_cta, n1_cta, n1_cta, n0_cta, n0_cta, n1_cta, n1_cta};

    if (is_w3 == 0) {
        const float s2_w1 = w13_scale2[e * 2 + 0];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < num_mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int lm = mt * 8 + m_off[i];
                    if (lm < t_cnt) smem.s_gate[lm][nc_idx[i]] = d[mt][i] * s2_w1;
                }
            }
        }
    }
    __syncthreads();
    if (is_w3 == 1) {
        const float s2_w3 = w13_scale2[e * 2 + 1];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < num_mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int lm = mt * 8 + m_off[i];
                    if (lm < t_cnt) {
                        float val = situ_f32(smem.s_gate[lm][nc_idx[i]], d[mt][i] * s2_w3);
                        inter_out[static_cast<size_t>(t_start + lm) * kMoeInterPerRank + nb64 * 64 + nc_idx[i]] =
                            __float2half_rn(val);
                    }
                }
            }
        }
    }
}

// Prefill TILE_M=32 x TILE_N=128 W2 + Weighted Scatter-Accumulate:
//   - 128 threads = 1 M-warp x 4 N-warps (ZERO redundant weight loads!)
//   - Grid: (max_tiles, 16) -> 2048 / 128 = 16 N-blocks
__global__ void moe_prefill_w2_scatter_kernel(
    const __half* __restrict__ inter_in,   // [T*10, 256]
    const uint64_t* __restrict__ w2_q,     // [512, 256, 16, 8]
    const uint8_t* __restrict__ w2_scale,  // [512, 256, 16, 8]
    const float* __restrict__ w2_scale2,   // [512]
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    float* __restrict__ routed_f32) {      // [T, 2048]
    const int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    const int e = tile_exp[tile_id];
    const int t_start = tile_start[tile_id];
    const int t_cnt = tile_count[tile_id];
    const int nb128 = blockIdx.x;

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3 -> 128 N-rows/CTA
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = nb128 * 128 + wid * 32 + grp * 8;

    __shared__ int32_t s_tok[32];
    __shared__ float s_w[32];
    if (tid < 32) {
        s_tok[tid] = (tid < t_cnt) ? sorted_tok[t_start + tid] : -1;
        s_w[tid]   = (tid < t_cnt) ? sorted_w[t_start + tid]   : 0.0f;
    }
    __syncthreads();

    __shared__ __half sX[2][32][40];

    constexpr int kKG = kMoeInterPerRank / 16; // 16
    const size_t exp_stride = static_cast<size_t>(kMoeLatentSize) * kKG;
    const uint64_t* e_q = w2_q + static_cast<size_t>(e) * exp_stride;
    const uint8_t*  e_s = w2_scale + static_cast<size_t>(e) * exp_stride;
    const size_t w_off = static_cast<size_t>(n_base >> 3) * kKG * 8 + r8;

    const int load_m = tid >> 2;
    const int load_c8 = (tid & 3) * 8;
    auto load_stage = [&](int buf, int k_base) {
        uint4 v = (load_m < t_cnt)
            ? __ldg(reinterpret_cast<const uint4*>(
                  inter_in + static_cast<size_t>(t_start + load_m) * kMoeInterPerRank + k_base + load_c8))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sX[buf][load_m][load_c8]) = v;
    };

    load_stage(0, 0);
    __syncthreads();

    float d[4][8] = {{0}};
    const int num_mt = (t_cnt + 7) >> 3;

    for (int ks = 0; ks < kMoeInterPerRank / 32; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        if (ks + 1 < kMoeInterPerRank / 32) {
            load_stage(nxt, (ks + 1) * 32);
        }

        const int kg0 = ks * 2;
        uint64_t w64_0 = __ldg(e_q + w_off + static_cast<size_t>(kg0 + 0) * 8);
        uint32_t sc_0  = __ldg(e_s + w_off + static_cast<size_t>(kg0 + 0) * 8);
        uint64_t w64_1 = __ldg(e_q + w_off + static_cast<size_t>(kg0 + 1) * 8);
        uint32_t sc_1  = __ldg(e_s + w_off + static_cast<size_t>(kg0 + 1) * 8);

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int sc_k = sub * 16;
            uint64_t w64 = (sub == 0) ? w64_0 : w64_1;
            uint32_t sc_u8 = (sub == 0) ? sc_0 : sc_1;
            __half2 sc2 = __half2half2(decode_e4m3_scale_x128(sc_u8));
            uint32_t wlo = static_cast<uint32_t>(w64), whi = static_cast<uint32_t>(w64 >> 32);

            uint32_t a0 = unpack_nvfp4_scaled(wlo & 0xFFu, sc2);
            uint32_t a1 = unpack_nvfp4_scaled((wlo >> 8) & 0xFFu, sc2);
            uint32_t a2 = unpack_nvfp4_scaled((wlo >> 16) & 0xFFu, sc2);
            uint32_t a3 = unpack_nvfp4_scaled((wlo >> 24) & 0xFFu, sc2);
            uint32_t a4 = unpack_nvfp4_scaled(whi & 0xFFu, sc2);
            uint32_t a5 = unpack_nvfp4_scaled((whi >> 8) & 0xFFu, sc2);
            uint32_t a6 = unpack_nvfp4_scaled((whi >> 16) & 0xFFu, sc2);
            uint32_t a7 = unpack_nvfp4_scaled((whi >> 24) & 0xFFu, sc2);

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < num_mt) {
                    uint4 x0 = *reinterpret_cast<const uint4*>(&sX[cur][mt * 8 + r8][sc_k + 0]);
                    uint4 x1 = *reinterpret_cast<const uint4*>(&sX[cur][mt * 8 + r8][sc_k + 8]);
                    hmma_m8n8k4(d[mt][0],d[mt][1],d[mt][2],d[mt][3],d[mt][4],d[mt][5],d[mt][6],d[mt][7], a0, a1, x0.x, x0.y);
                    hmma_m8n8k4(d[mt][0],d[mt][1],d[mt][2],d[mt][3],d[mt][4],d[mt][5],d[mt][6],d[mt][7], a2, a3, x0.z, x0.w);
                    hmma_m8n8k4(d[mt][0],d[mt][1],d[mt][2],d[mt][3],d[mt][4],d[mt][5],d[mt][6],d[mt][7], a4, a5, x1.x, x1.y);
                    hmma_m8n8k4(d[mt][0],d[mt][1],d[mt][2],d[mt][3],d[mt][4],d[mt][5],d[mt][6],d[mt][7], a6, a7, x1.z, x1.w);
                }
            }
        }
        __syncthreads();
    }

    const float s2 = w2_scale2[e];
    const int p = lane & 1;
    const int q = (lane >> 1) & 1;
    const int h = (lane >> 4) & 1;
    const int n0 = n_base + p + 4 * h;
    const int n1 = n0 + 2;
    const int m_off[8] = {q * 2, q * 2 + 1, q * 2, q * 2 + 1,
                          q * 2 + 4, q * 2 + 5, q * 2 + 4, q * 2 + 5};
    const int n_idx[8] = {n0, n0, n1, n1, n0, n0, n1, n1};

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt < num_mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lm = mt * 8 + m_off[i];
                if (lm < t_cnt) {
                    atomicAdd(&routed_f32[static_cast<size_t>(s_tok[lm]) * kMoeLatentSize + n_idx[i]],
                              d[mt][i] * s_w[lm] * s2);
                }
            }
        }
    }
}

} // namespace

MoeScratch alloc_moe_scratch(GpuArena& arena, int max_T) {
    MoeScratch sc{};
    sc.router_logits = arena.alloc<float>(static_cast<size_t>(max_T) * 2 * kNumExperts);
    sc.topk_weights  = arena.alloc<float>(static_cast<size_t>(max_T) * kTopK);
    sc.topk_ids      = arena.alloc<int32_t>(static_cast<size_t>(max_T) * kTopK);

    sc.d_num_unique  = arena.alloc<int32_t>(1);
    sc.active_exp    = arena.alloc<int32_t>(kMaxUniqueDecodeExperts);
    sc.active_mask   = arena.alloc<uint8_t>(kMaxUniqueDecodeExperts);
    sc.active_w      = arena.alloc<float>(kMaxUniqueDecodeExperts * kMaxDecodeM);
    sc.decode_inter  = arena.alloc<__half>(static_cast<size_t>(kMaxUniqueDecodeExperts) * kMaxDecodeM * kMoeInterPerRank);

    int max_tiles = kNumExperts + (max_T * kTopK + 7) / 8 + 16;
    sc.exp_counts    = arena.alloc<int32_t>(kNumExperts);
    sc.exp_offsets   = arena.alloc<int32_t>(kNumExperts + 1);
    sc.exp_cursor    = arena.alloc<int32_t>(kNumExperts);
    sc.sorted_tok    = arena.alloc<int32_t>(static_cast<size_t>(max_T) * kTopK);
    sc.sorted_w      = arena.alloc<float>(static_cast<size_t>(max_T) * kTopK);
    sc.tile_exp      = arena.alloc<int32_t>(max_tiles);
    sc.tile_start    = arena.alloc<int32_t>(max_tiles);
    sc.tile_count    = arena.alloc<int32_t>(max_tiles);
    sc.d_num_tiles   = arena.alloc<int32_t>(1);
    sc.prefill_inter = arena.alloc<__half>(static_cast<size_t>(max_T) * kTopK * kMoeInterPerRank);

    sc.routed_f32    = arena.alloc<float>(static_cast<size_t>(max_T) * kMoeLatentSize);
    return sc;
}

void multi_router_topk(const float* logits,
                       const float* e_score_bias,
                       const float* per_expert_scale,
                       float* topk_weights,
                       int32_t* topk_ids,
                       int T,
                       cudaStream_t stream) {
    if (T <= 0) return;
    multi_router_topk_kernel<<<T, 256, 0, stream>>>(
        logits, e_score_bias, per_expert_scale, topk_weights, topk_ids, T);
}

void moe_nvfp4_forward(const __half* latent,
                       const float* topk_weights,
                       const int32_t* topk_ids,
                       const MoeWeights& w,
                       MoeScratch& sc,
                       __half* routed_out,
                       int T,
                       cudaStream_t stream) {
    if (T <= 0) return;
    const size_t out_elems = static_cast<size_t>(T) * kMoeLatentSize;
    CHECK_CUDA(cudaMemsetAsync(sc.routed_f32, 0, out_elems * sizeof(float), stream));

    if (T <= kMaxDecodeM) {
        moe_decode_plan_kernel<<<1, 256, 0, stream>>>(
            topk_weights, topk_ids, T,
            sc.d_num_unique, sc.active_exp, sc.active_mask, sc.active_w);

        dim3 grid_w13(kMoeInterPerRank / 8, kMaxUniqueDecodeExperts); // (32, 80)
        moe_decode_w13_situ_kernel<2><<<grid_w13, 128, 0, stream>>>(
            latent, w.w13_q, w.w13_scale, w.w13_scale2,
            sc.d_num_unique, sc.active_exp, sc.active_mask,
            sc.decode_inter, T);

        dim3 grid_w2(kMoeLatentSize / 32, kMaxUniqueDecodeExperts); // (64, 80)
        moe_decode_w2_combine_kernel<<<grid_w2, 128, 0, stream>>>(
            sc.decode_inter, w.w2_q, w.w2_scale, w.w2_scale2,
            sc.d_num_unique, sc.active_exp, sc.active_mask, sc.active_w,
            sc.routed_f32, T);

        if (routed_out != nullptr) {
            f32_to_fp16_vec_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
                sc.routed_f32, routed_out, out_elems);
        }
        return;
    }

    const int total_pairs = T * kTopK;
    CHECK_CUDA(cudaMemsetAsync(sc.exp_counts, 0, kNumExperts * sizeof(int32_t), stream));
    moe_prefill_count_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        topk_ids, sc.exp_counts, total_pairs);

    // Batched decode (T = 9..64): K-Quadpair TILE_M=8 with expert-major (N, tile) grid!
    if (T <= kMaxDecodeBatch) {
        moe_prefill_prefix_and_tiles_kernel<8><<<1, 256, 0, stream>>>(
            sc.exp_counts, sc.exp_offsets, sc.exp_cursor,
            sc.tile_exp, sc.tile_start, sc.tile_count, sc.d_num_tiles);
        moe_prefill_scatter_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
            topk_ids, topk_weights, sc.exp_cursor, sc.sorted_tok, sc.sorted_w, total_pairs);

        const int max_tiles = std::min(kNumExperts + (total_pairs + 7) / 8, total_pairs);
        dim3 grid_w13(kMoeInterPerRank / 8, max_tiles); // (32, max_tiles)
        moe_batched8_w13_situ_kernel<2><<<grid_w13, 128, 0, stream>>>(
            latent, w.w13_q, w.w13_scale, w.w13_scale2,
            sc.d_num_tiles, sc.tile_exp, sc.tile_start, sc.tile_count, sc.sorted_tok,
            sc.prefill_inter);

        dim3 grid_w2(kMoeLatentSize / 32, max_tiles); // (64, max_tiles)
        moe_batched8_w2_scatter_kernel<<<grid_w2, 128, 0, stream>>>(
            sc.prefill_inter, w.w2_q, w.w2_scale, w.w2_scale2,
            sc.d_num_tiles, sc.tile_exp, sc.tile_start, sc.tile_count,
            sc.sorted_tok, sc.sorted_w, sc.routed_f32);

        if (routed_out != nullptr) {
            f32_to_fp16_vec_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
                sc.routed_f32, routed_out, out_elems);
        }
        return;
    }

    moe_prefill_prefix_and_tiles_kernel<32><<<1, 256, 0, stream>>>(
        sc.exp_counts, sc.exp_offsets, sc.exp_cursor,
        sc.tile_exp, sc.tile_start, sc.tile_count, sc.d_num_tiles);
    moe_prefill_scatter_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        topk_ids, topk_weights, sc.exp_cursor, sc.sorted_tok, sc.sorted_w, total_pairs);

    const int max_tiles = kNumExperts + (total_pairs + 31) / 32;
    dim3 grid_w13(kMoeInterPerRank / 64, max_tiles); // (4, max_tiles)
    moe_prefill_w13_situ_kernel<<<grid_w13, 128, 0, stream>>>(
        latent, w.w13_q, w.w13_scale, w.w13_scale2,
        sc.d_num_tiles, sc.tile_exp, sc.tile_start, sc.tile_count, sc.sorted_tok,
        sc.prefill_inter);

    dim3 grid_w2(kMoeLatentSize / 128, max_tiles); // (16, max_tiles)
    moe_prefill_w2_scatter_kernel<<<grid_w2, 128, 0, stream>>>(
        sc.prefill_inter, w.w2_q, w.w2_scale, w.w2_scale2,
        sc.d_num_tiles, sc.tile_exp, sc.tile_start, sc.tile_count,
        sc.sorted_tok, sc.sorted_w, sc.routed_f32);

    if (routed_out != nullptr) {
        f32_to_fp16_vec_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
            sc.routed_f32, routed_out, out_elems);
    }
}

} // namespace ernie55
