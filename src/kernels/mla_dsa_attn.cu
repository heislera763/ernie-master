#include "kernels/mla_dsa_attn.cuh"
#include "comm/collectives.cuh"
#include "common/cuda_utils.h"
#include "kernels/gemm_fp16.cuh"

#include <algorithm>
#include <cfloat>
#include <cstdio>

namespace ernie55 {

namespace {

constexpr int kMlaDecodeSplits = 16;
constexpr int kMlaKvTile = 32;
constexpr float kHadamardScale128 = 0.08838834764831845f; // 128^-0.5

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

// Order-preserving float -> uint32_t for descending radix top-k (handles negative & positive floats!)
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// ============================================================================
// 1. Fused MLA q_a RMSNorm + kv_c RMSNorm + k_pe Interleaved RoPE + Cache Store
// ============================================================================
__global__ void mla_prepare_q_kv_store_kernel(
    const __half* __restrict__ fused_qkv_a, // [T, 1600]
    const __half* __restrict__ q_a_norm_w,  // [1024]
    const __half* __restrict__ kv_a_norm_w, // [512]
    const float* __restrict__ rope_mla_cs,  // [max_pos, 64] interleaved
    const int32_t* __restrict__ d_positions,
    __half* __restrict__ q_a_normed,        // [T, 1024]
    __half* __restrict__ mla_kv_cache,      // [max_ctx, 576]
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255
    const __half* row = fused_qkv_a + static_cast<size_t>(t) * (kMlaQLoraRank + kMlaKvCacheDim);
    const int pos = d_positions[t];

    // Part A: q_a RMSNorm (1024 = 256 threads * 4 elems)
    float qx[4];
    float q_sq = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        qx[u] = __half2float(row[tid + u * 256]);
        q_sq += qx[u] * qx[u];
    }
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) q_sq += __shfl_down_sync(mask, q_sq, off);
    __shared__ float s_red[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_red[warp] = q_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_red[0] = rsqrtf(v / static_cast<float>(kMlaQLoraRank) + kRmsNormEps);
    }
    __syncthreads();
    const float q_rstd = s_red[0];
    __half* q_dst = q_a_normed + static_cast<size_t>(t) * kMlaQLoraRank;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        int c = tid + u * 256;
        q_dst[c] = __float2half_rn(qx[u] * q_rstd * __half2float(q_a_norm_w[c]));
    }

    // Part B: kv_c RMSNorm (512 = 256 threads * 2 elems) -> mla_kv_cache[pos, 0..511]
    const __half* kv_src = row + kMlaQLoraRank;
    float k0 = __half2float(kv_src[tid]);
    float k1 = __half2float(kv_src[tid + 256]);
    float k_sq = k0 * k0 + k1 * k1;
    for (int off = 16; off > 0; off >>= 1) k_sq += __shfl_down_sync(mask, k_sq, off);
    if (lane == 0) s_red[warp] = k_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_red[0] = rsqrtf(v / static_cast<float>(kMlaKvLoraRank) + kRmsNormEps);
    }
    __syncthreads();
    const float k_rstd = s_red[0];
    __half* kv_dst = mla_kv_cache + static_cast<size_t>(pos) * kMlaKvCacheDim;
    kv_dst[tid]       = __float2half_rn(k0 * k_rstd * __half2float(kv_a_norm_w[tid]));
    kv_dst[tid + 256] = __float2half_rn(k1 * k_rstd * __half2float(kv_a_norm_w[tid + 256]));

    // Part C: k_pe Interleaved Plain RoPE (64 = 32 pairs -> first 32 threads!)
    if (tid < 32) {
        const __half* kpe_src = row + kMlaQLoraRank + kMlaKvLoraRank;
        const float* f = rope_mla_cs + static_cast<size_t>(pos) * 64;
        float r0 = __half2float(kpe_src[tid * 2]);
        float r1 = __half2float(kpe_src[tid * 2 + 1]);
        float cos_v = f[tid * 2];
        float sin_v = f[tid * 2 + 1];
        kv_dst[kMlaKvLoraRank + tid * 2]     = __float2half_rn(r0 * cos_v - r1 * sin_v);
        kv_dst[kMlaKvLoraRank + tid * 2 + 1] = __float2half_rn(r0 * sin_v + r1 * cos_v);
    }
}

// ============================================================================
// 2. MLA q_pe Interleaved Plain RoPE -> store into q_all[t, h, 512..575]
// ============================================================================
__global__ void mla_q_pe_rope_store_kernel(
    const __half* __restrict__ q_b_out,   // [T, H, 256]
    const float* __restrict__ rope_mla_cs,// [max_pos, 64]
    const int32_t* __restrict__ d_positions,
    __half* __restrict__ q_all,           // [T, H, 576]
    int T, int H) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= T * H) return;
    const int t = row / H;
    const int pair = threadIdx.x; // 0..31

    int pos = d_positions[t];
    const float* f = rope_mla_cs + static_cast<size_t>(pos) * 64;
    float cos_v = f[pair * 2];
    float sin_v = f[pair * 2 + 1];

    const __half* src = q_b_out + static_cast<size_t>(row) * kMlaQkHeadDim + kMlaQkNopeDim;
    __half* dst = q_all + static_cast<size_t>(row) * kMlaKvCacheDim + kMlaKvLoraRank;
    float r0 = __half2float(src[pair * 2]);
    float r1 = __half2float(src[pair * 2 + 1]);
    dst[pair * 2]     = __float2half_rn(r0 * cos_v - r1 * sin_v);
    dst[pair * 2 + 1] = __float2half_rn(r0 * sin_v + r1 * cos_v);
}

// ============================================================================
// 3. DSA Indexer K & Q Prepare: LayerNorm(K) + NeoX RoPE[:64] + 128-pt Hadamard!
// ============================================================================
// Helper: 128-element Walsh-Hadamard transform across 128 threads in shared memory (7 stages)
__device__ __forceinline__ float hadamard_128_smem(float val, float* s_buf, int tid) {
    s_buf[tid] = val;
    __syncthreads();
#pragma unroll
    for (int step = 1; step < 128; step <<= 1) {
        float peer = s_buf[tid ^ step];
        __syncthreads();
        val = ((tid & step) == 0) ? (val + peer) : (peer - val);
        s_buf[tid] = val;
        __syncthreads();
    }
    return val * kHadamardScale128;
}

// Prepare & store Index-K + scale Index-W!
// Grid: (T), Block: 128 threads (1 thread per dim d=0..127)
__global__ void dsa_prepare_k_and_w_kernel(
    const float* __restrict__ idx_kw,       // [T, 192] FP32 ([wk(128) | weights_proj(64)])
    const float* __restrict__ k_norm_w,     // [128] FP32
    const float* __restrict__ k_norm_b,     // [128] FP32
    const float* __restrict__ rope_idx_cs,  // [max_pos, 64] NeoX {cos[0..31], sin[0..31]}
    const int32_t* __restrict__ d_positions,
    __half* __restrict__ idx_k_cache,       // [max_ctx, 128] FP16
    float* __restrict__ idx_w_out,          // [T, 64] FP32
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..127
    const float* row = idx_kw + static_cast<size_t>(t) * (kIndexHeadDim + kIndexNHeads);

    // Scale head gates (threads 0..63)
    if (tid < kIndexNHeads) {
        idx_w_out[static_cast<size_t>(t) * kIndexNHeads + tid] =
            row[kIndexHeadDim + tid] * kIndexWeightScale;
    }

    // LayerNorm (eps = 1e-6) over 128 dims!
    __shared__ float s_buf[128];
    float x = row[tid];
    s_buf[tid] = x;
    __syncthreads();
    // Mean
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_buf[tid] += s_buf[tid + stride];
        __syncthreads();
    }
    float mean = s_buf[0] * (1.0f / 128.0f);
    __syncthreads();
    x -= mean;
    s_buf[tid] = x * x;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_buf[tid] += s_buf[tid + stride];
        __syncthreads();
    }
    float rstd = rsqrtf(s_buf[0] * (1.0f / 128.0f) + kRmsNormEps);
    __syncthreads();
    x = x * rstd * k_norm_w[tid] + k_norm_b[tid];

    // NeoX split-half RoPE on FIRST 64 dims ([0..31] / [32..63])!
    s_buf[tid] = x;
    __syncthreads();
    int pos = d_positions[t];
    if (tid < 64) {
        const float* f = rope_idx_cs + static_cast<size_t>(pos) * 64;
        float cos_v = f[tid & 31];
        float sin_v = f[32 + (tid & 31)];
        float peer = s_buf[tid ^ 32];
        x = (tid < 32) ? (x * cos_v - peer * sin_v) : (x * cos_v + peer * sin_v);
    }
    __syncthreads();

    // 128-point Walsh-Hadamard transform
    x = hadamard_128_smem(x, s_buf, tid);
    idx_k_cache[static_cast<size_t>(pos) * kIndexHeadDim + tid] = __float2half_rn(x);
}

// Prepare Index-Q in-place: NeoX RoPE on [:64] + 128-pt Walsh-Hadamard!
// Grid: (T, 64), Block: 128 threads
__global__ void dsa_prepare_q_inplace_kernel(
    __half* __restrict__ idx_q,            // [T, 64, 128] FP16
    const float* __restrict__ rope_idx_cs, // [max_pos, 64] NeoX
    const int32_t* __restrict__ d_positions,
    int T) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..63
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..127

    __half* q_ptr = idx_q + (static_cast<size_t>(t) * kIndexNHeads + h) * kIndexHeadDim;
    __shared__ float s_buf[128];
    float x = __half2float(q_ptr[tid]);
    s_buf[tid] = x;
    __syncthreads();
    if (tid < 64) {
        int pos = d_positions[t];
        const float* f = rope_idx_cs + static_cast<size_t>(pos) * 64;
        float cos_v = f[tid & 31];
        float sin_v = f[32 + (tid & 31)];
        float peer = s_buf[tid ^ 32];
        x = (tid < 32) ? (x * cos_v - peer * sin_v) : (x * cos_v + peer * sin_v);
    }
    __syncthreads();
    x = hadamard_128_smem(x, s_buf, tid);
    q_ptr[tid] = __float2half_rn(x);
}

// ============================================================================
// 4. DSA Fast-Path (prefix_len <= 2048): fill trivial [0 .. pos] indices!
// ============================================================================
__global__ void dsa_fill_all_causal_kernel(
    const int32_t* __restrict__ d_positions,
    int32_t* __restrict__ sel_ids,  // [T, kMlaMaxSelected]
    int32_t* __restrict__ sel_lens, // [T]
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int len = d_positions[t] + 1;
    if (threadIdx.x == 0) sel_lens[t] = len;
    int32_t* row = sel_ids + static_cast<size_t>(t) * kMlaMaxSelected;
    for (int i = threadIdx.x; i < kMlaMaxSelected; i += blockDim.x) {
        row[i] = (i < len) ? i : -1;
    }
}

// ============================================================================
// 5. DSA Long-Context Indexer Scorer (Volta HMMA.884 FP16 -> ReLU * idx_w -> sum_h)
//    Fixed grid (kScoreBlocks, chunk_T), 100% CUDA-Graph capturable!
//    Block: 128 threads (4 warps), tile = 32 keys x 64 heads!
// ============================================================================
constexpr int kIdxScoreTileK = 32;

__global__ void dsa_index_score_hmma_kernel(
    const __half* __restrict__ idx_q,       // [chunk_T, 64, 128]
    const float* __restrict__ idx_w,        // [chunk_T, 64]
    const __half* __restrict__ idx_k_cache, // [max_ctx, 128]
    const int32_t* __restrict__ d_positions,// [chunk_T]
    float* __restrict__ scores_out,         // [chunk_T, score_stride]
    int chunk_T, int score_stride) {
    const int t = blockIdx.y;
    if (t >= chunk_T) return;

    const int pos = d_positions[t];
    const int prefix_len = pos + 1 - kSwaWindow;
    if (prefix_len <= kIndexTopK) return; // fast-path topk handles this without scores!

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int p = lane & 1;
    const int q_bit = (lane >> 1) & 1;
    const int h_bit = (lane >> 4) & 1;

    // Shared memory:
    //   sQ[64][136] FP16 = 17,408 B (loads ALL 64 heads of query t ONCE per CTA!)
    //   sW[64] FP32      =    256 B
    //   sK[32][136] FP16 =  8,704 B
    //   sOut[4][32] FP32 =    512 B
    //   Total = ~27 KB (3 CTAs/SM on Volta!)
    __shared__ __half sQ[64][136];
    __shared__ float  sW[64];
    __shared__ __half sK[kIdxScoreTileK][136];
    __shared__ float  sSum[4][kIdxScoreTileK];

    // Load ALL 64 heads of query t into sQ (64*16 = 1024 uint4 / 128 = 8 uint4/thread)
    const uint4* q_src = reinterpret_cast<const uint4*>(
        idx_q + static_cast<size_t>(t) * kIndexNHeads * kIndexHeadDim);
    for (int i = tid; i < 1024; i += 128) {
        *reinterpret_cast<uint4*>(&sQ[i >> 4][(i & 15) * 8]) = q_src[i];
    }
    if (tid < 64) sW[tid] = idx_w[static_cast<size_t>(t) * 64 + tid];
    __syncthreads();

    const int num_tiles = (prefix_len + kIdxScoreTileK - 1) / kIdxScoreTileK;
    float* row_scores = scores_out + static_cast<size_t>(t) * score_stride;

    // Grid-stride loop over 32-key tiles!
    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int k_base = tile * kIdxScoreTileK;
        const int valid_k = min(kIdxScoreTileK, prefix_len - k_base);

        // Load 32 keys x 128 FP16 (512 uint4 / 128 = 4 uint4/thread)
        for (int i = tid; i < kIdxScoreTileK * 16; i += 128) {
            int j = i >> 4;
            int c8 = (i & 15) * 8;
            uint4 v = (j < valid_k)
                ? __ldg(reinterpret_cast<const uint4*>(
                      idx_k_cache + static_cast<size_t>(k_base + j) * kIndexHeadDim + c8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sK[j][c8]) = v;
        }
        __syncthreads();

        // Each of the 4 warps processes 16 heads (2 chunks of 8 heads!) across ALL 32 keys!
        // A = sK[32, 128] (4 quadpairs x 8 keys = 32 keys!), B = sQ[8 heads, 128]!
        float my_key_sum[2] = {0.0f, 0.0f}; // for j0 and j1!
        const int k_row = grp * 8 + r8;
        const int j0 = grp * 8 + p + 4 * h_bit;
        const int j1 = j0 + 2;

#pragma unroll
        for (int hc = 0; hc < 2; ++hc) {
            const int h_base = wid * 16 + hc * 8;
            float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
            for (int c = 0; c < kIndexHeadDim; c += 8) {
                uint4 kv = *reinterpret_cast<const uint4*>(&sK[k_row][c]);
                uint4 qv = *reinterpret_cast<const uint4*>(&sQ[h_base + r8][c]);
                hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, kv.x, kv.y, qv.x, qv.y);
                hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, kv.z, kv.w, qv.z, qv.w);
            }
            // Apply ReLU * sW[head] and sum into key j0 / j1!
            const int hb0 = h_base + q_bit * 2;
            my_key_sum[0] += fmaxf(d0, 0.0f) * sW[hb0 + 0] + fmaxf(d1, 0.0f) * sW[hb0 + 1] +
                             fmaxf(d4, 0.0f) * sW[hb0 + 4] + fmaxf(d5, 0.0f) * sW[hb0 + 5];
            my_key_sum[1] += fmaxf(d2, 0.0f) * sW[hb0 + 0] + fmaxf(d3, 0.0f) * sW[hb0 + 1] +
                             fmaxf(d6, 0.0f) * sW[hb0 + 4] + fmaxf(d7, 0.0f) * sW[hb0 + 5];
        }

        // Within each quadpair, threads with q_bit=0 and q_bit=1 hold the SAME (j0, j1) for disjoint head halves!
        // Combine across q_bit (lane ^ 2) via warp shuffle!
        unsigned mask = 0xffffffffu;
        my_key_sum[0] += __shfl_xor_sync(mask, my_key_sum[0], 2);
        my_key_sum[1] += __shfl_xor_sync(mask, my_key_sum[1], 2);
        if (q_bit == 0) {
            sSum[wid][j0] = my_key_sum[0];
            sSum[wid][j1] = my_key_sum[1];
        }
        __syncthreads();

        if (tid < valid_k) {
            row_scores[k_base + tid] = sSum[0][tid] + sSum[1][tid] + sSum[2][tid] + sSum[3][tid];
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. Exact 4-Pass 8-bit Radix Top-2048 + SWA-128 Append (100% CUDA-Graph Safe!)
//    1 CTA (512 threads, float4 vectorized!) per query row t. Zero global temp memory!
// ============================================================================
__global__ void dsa_radix_topk2048_append_kernel(
    const float* __restrict__ scores,       // [chunk_T, score_stride]
    const int32_t* __restrict__ d_positions,// [chunk_T]
    int32_t* __restrict__ sel_ids,          // [chunk_T, kMlaMaxSelected]
    int32_t* __restrict__ sel_lens,         // [chunk_T]
    int chunk_T, int score_stride) {
    const int t = blockIdx.x;
    if (t >= chunk_T) return;
    const int tid = threadIdx.x; // 0..511
    const int nthreads = blockDim.x;

    const int pos = d_positions[t];
    const int seq = pos + 1;
    const int prefix_len = max(0, seq - kSwaWindow);
    int32_t* out_row = sel_ids + static_cast<size_t>(t) * kMlaMaxSelected;

    // Fast path: prefix_len <= 2048 -> all causal tokens 0..pos fit!
    if (prefix_len <= kIndexTopK) {
        if (tid == 0) sel_lens[t] = seq;
        for (int i = tid; i < kMlaMaxSelected; i += nthreads) {
            out_row[i] = (i < seq) ? i : -1;
        }
        return;
    }

    const float* row = scores + static_cast<size_t>(t) * score_stride;
    const int prefix_vec4 = prefix_len >> 2;
    const int prefix_tail = prefix_vec4 << 2;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_cursor;

    if (tid == 0) {
        s_prefix_val = 0u;
        s_rem_k = kIndexTopK;
    }
    __syncthreads();

    uint32_t prefix_mask = 0u;
    // 4 passes of 8 bits (MSB -> LSB) to locate exact 2048th largest ordered u32 key!
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pval = s_prefix_val;
        if (aligned16) {
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i = tid; i < prefix_vec4; i += nthreads) {
                float4 v = __ldg(row4 + i);
                uint32_t k0 = float_to_ordered_u32(v.x);
                uint32_t k1 = float_to_ordered_u32(v.y);
                uint32_t k2 = float_to_ordered_u32(v.z);
                uint32_t k3 = float_to_ordered_u32(v.w);
                if ((k0 & prefix_mask) == pval) atomicAdd(&s_hist[(k0 >> shift) & 0xFFu], 1u);
                if ((k1 & prefix_mask) == pval) atomicAdd(&s_hist[(k1 >> shift) & 0xFFu], 1u);
                if ((k2 & prefix_mask) == pval) atomicAdd(&s_hist[(k2 >> shift) & 0xFFu], 1u);
                if ((k3 & prefix_mask) == pval) atomicAdd(&s_hist[(k3 >> shift) & 0xFFu], 1u);
            }
            for (int i = prefix_tail + tid; i < prefix_len; i += nthreads) {
                uint32_t key = float_to_ordered_u32(row[i]);
                if ((key & prefix_mask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        } else {
            for (int i = tid; i < prefix_len; i += nthreads) {
                uint32_t key = float_to_ordered_u32(row[i]);
                if ((key & prefix_mask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_rem_k;
            uint32_t chosen_bin = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t cnt = s_hist[b];
                if (cnt >= rem) {
                    chosen_bin = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix_val = pval | (chosen_bin << shift);
            s_rem_k = rem;
        }
        __syncthreads();
        prefix_mask |= (0xFFu << shift);
    }

    // Collect top-2048 indices: first all strictly > thresh, then fill ties == thresh up to 2048
    const uint32_t thresh = s_prefix_val;
    if (tid == 0) s_gt_count = 0u;
    __syncthreads();

    if (aligned16) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = tid; i < prefix_vec4; i += nthreads) {
            float4 v = __ldg(row4 + i);
            int base = i << 2;
            if (float_to_ordered_u32(v.x) > thresh) { uint32_t d = atomicAdd(&s_gt_count, 1u); if (d < kIndexTopK) out_row[d] = base + 0; }
            if (float_to_ordered_u32(v.y) > thresh) { uint32_t d = atomicAdd(&s_gt_count, 1u); if (d < kIndexTopK) out_row[d] = base + 1; }
            if (float_to_ordered_u32(v.z) > thresh) { uint32_t d = atomicAdd(&s_gt_count, 1u); if (d < kIndexTopK) out_row[d] = base + 2; }
            if (float_to_ordered_u32(v.w) > thresh) { uint32_t d = atomicAdd(&s_gt_count, 1u); if (d < kIndexTopK) out_row[d] = base + 3; }
        }
        for (int i = prefix_tail + tid; i < prefix_len; i += nthreads) {
            if (float_to_ordered_u32(row[i]) > thresh) {
                uint32_t d = atomicAdd(&s_gt_count, 1u);
                if (d < kIndexTopK) out_row[d] = i;
            }
        }
    } else {
        for (int i = tid; i < prefix_len; i += nthreads) {
            if (float_to_ordered_u32(row[i]) > thresh) {
                uint32_t d = atomicAdd(&s_gt_count, 1u);
                if (d < kIndexTopK) out_row[d] = i;
            }
        }
    }
    __syncthreads();
    if (tid == 0) s_eq_cursor = s_gt_count;
    __syncthreads();

    if (s_gt_count < kIndexTopK) {
        for (int i = tid; i < prefix_len; i += nthreads) {
            if (float_to_ordered_u32(row[i]) == thresh) {
                uint32_t dst = atomicAdd(&s_eq_cursor, 1u);
                if (dst < kIndexTopK) out_row[dst] = i;
            }
        }
    }
    __syncthreads();

    // Append trailing SWA window [prefix_len .. pos] (exactly 128 tokens!)
    if (tid < kSwaWindow) {
        out_row[kIndexTopK + tid] = prefix_len + tid;
    }
    if (tid == 0) {
        sel_lens[t] = kIndexTopK + kSwaWindow; // 2176
    }
}

__global__ void dsa_set_sel_lens_kernel(const int32_t* __restrict__ d_positions,
                                        int32_t* __restrict__ sel_lens,
                                        int T) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) sel_lens[t] = min(d_positions[t] + 1, kMlaMaxSelected);
}

// ============================================================================
// 7. Absorbed Sparse MLA Attention (Volta HMMA.884, Q[T,8,576] x KV[sel,576] -> O[T,8,512])
//    Supports BOTH Split-K (decode T <= 16, splits=16) AND Single-Pass (prefill T > 16, splits=1)!
// ============================================================================
constexpr size_t kMlaAttnSmemBytes = 53248; // 52 KB dynamic smem (carved from Volta 96 KB)

template <bool SplitK>
__global__ void mla_sparse_attn_hmma_kernel(
    const __half* __restrict__ Q,            // [T, 8, 576]
    const __half* __restrict__ mla_kv_cache, // [max_ctx, 576]
    const int32_t* __restrict__ sel_ids,     // [T, kMlaMaxSelected]
    const int32_t* __restrict__ sel_lens,    // [T]
    const float* __restrict__ sink,          // [8] (used directly when !SplitK)
    __half* __restrict__ O,                  // [T, 8, 512] (when !SplitK)
    float* __restrict__ part_o,              // [T, splits, 8, 512] (when SplitK)
    float* __restrict__ part_lse,            // [T, splits, 8] (when SplitK)
    int T, int splits) {
    const int t = blockIdx.x;
    const int sp = SplitK ? blockIdx.y : 0;
    if (t >= T) return;

    const int n_sel = sel_lens[t];
    const int total_tiles = (n_sel + kMlaKvTile - 1) / kMlaKvTile;
    const int tiles_per_sp = SplitK ? ((total_tiles + splits - 1) / splits) : total_tiles;
    const int tile_beg = SplitK ? (sp * tiles_per_sp) : 0;
    const int tile_end = SplitK ? min(tile_beg + tiles_per_sp, total_tiles) : total_tiles;

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int p = lane & 1;
    const int q_bit = (lane >> 1) & 1;
    const int h_bit = (lane >> 4) & 1;

    if (SplitK && tile_beg >= tile_end) {
        if (tid < 8) part_lse[(t * splits + sp) * 8 + tid] = -FLT_MAX;
        return;
    }

    // Dynamic shared memory layout (~51.5 KB, 16-byte aligned!)
    extern __shared__ uint8_t dyn_smem[];
    auto sQ = reinterpret_cast<__half (*)[584]>(dyn_smem);                                  // 9,344 B
    auto sK = reinterpret_cast<__half (*)[584]>(dyn_smem + 9344);                           // 37,376 B
    auto sScore = reinterpret_cast<float (*)[8][kMlaKvTile]>(dyn_smem + 9344 + 37376);      // 4,096 B
    auto sP = reinterpret_cast<__half (*)[kMlaKvTile]>(dyn_smem + 9344 + 37376 + 4096);     // 512 B
    __shared__ float  sRescale[8];
    __shared__ float  sMax[8];
    __shared__ float  sDenom[8];
    __shared__ int32_t sIds[kMlaKvTile];

    // Load Q[t, 8, 576] (8 * 72 = 576 uint4 / 128 = 4.5 uint4/thread)
    const uint4* q_src = reinterpret_cast<const uint4*>(Q + static_cast<size_t>(t) * 8 * kMlaKvCacheDim);
    for (int i = tid; i < 8 * 72; i += 128) {
        int hh = i / 72;
        int c8 = (i % 72) * 8;
        *reinterpret_cast<uint4*>(&sQ[hh][c8]) = q_src[i];
    }
    if (tid < 8) {
        if constexpr (!SplitK) {
            sMax[tid] = sink[tid];
            sDenom[tid] = 1.0f;
        } else {
            sMax[tid] = -FLT_MAX;
            sDenom[tid] = 0.0f;
        }
    }
    __syncthreads();

    float acc[4][8];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[dt][i] = 0.0f;

    const int32_t* t_ids = sel_ids + static_cast<size_t>(t) * kMlaMaxSelected;

    for (int tile = tile_beg; tile < tile_end; ++tile) {
        const int k_base = tile * kMlaKvTile;
        const int valid_k = min(kMlaKvTile, n_sel - k_base);
        if (tid < kMlaKvTile) {
            sIds[tid] = (tid < valid_k) ? t_ids[k_base + tid] : -1;
        }
        __syncthreads();

        // Load 32 selected KV rows x 576 FP16 (32 * 72 = 2304 uint4 / 128 = 18 uint4/thread)
        for (int i = tid; i < kMlaKvTile * 72; i += 128) {
            int j = i / 72;
            int c8 = (i % 72) * 8;
            int slot = sIds[j];
            uint4 v = (slot >= 0)
                ? __ldg(reinterpret_cast<const uint4*>(
                      mla_kv_cache + static_cast<size_t>(slot) * kMlaKvCacheDim + c8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sK[j][c8]) = v;
        }
        __syncthreads();

        // QK^T over ALL 576 dims! 4 warps split 576 -> 144 dims/warp (18 steps of 8, exact 576/4 = 144!)
        float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
        const int k_row = grp * 8 + r8;
        for (int d = wid * 144; d < (wid + 1) * 144; d += 8) {
            uint4 kv = *reinterpret_cast<const uint4*>(&sK[k_row][d]);
            uint4 qv = *reinterpret_cast<const uint4*>(&sQ[r8][d]);
            hmma_m8n8k4(s0,s1,s2,s3,s4,s5,s6,s7, kv.x, kv.y, qv.x, qv.y);
            hmma_m8n8k4(s0,s1,s2,s3,s4,s5,s6,s7, kv.z, kv.w, qv.z, qv.w);
        }
        const int j0 = grp * 8 + p + 4 * h_bit;
        const int j1 = j0 + 2;
        const int h0 = q_bit * 2;
        sScore[wid][h0 + 0][j0] = s0; sScore[wid][h0 + 1][j0] = s1;
        sScore[wid][h0 + 0][j1] = s2; sScore[wid][h0 + 1][j1] = s3;
        sScore[wid][h0 + 4][j0] = s4; sScore[wid][h0 + 5][j0] = s5;
        sScore[wid][h0 + 4][j1] = s6; sScore[wid][h0 + 5][j1] = s7;
        __syncthreads();

        // Online softmax
        unsigned mask = 0xffffffffu;
        const bool key_valid = (lane < valid_k) && (sIds[lane] >= 0);
#pragma unroll
        for (int hh_off = 0; hh_off < 2; ++hh_off) {
            int hh = wid * 2 + hh_off;
            float sc = key_valid
                ? (sScore[0][hh][lane] + sScore[1][hh][lane] +
                   sScore[2][hh][lane] + sScore[3][hh][lane]) * kMlaSoftmaxScale
                : -FLT_MAX;
            float tmax = sc;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(mask, tmax, off));
            float old_m = sMax[hh];
            float new_m = fmaxf(old_m, tmax);
            float rsc = (old_m == -FLT_MAX) ? 0.0f : expf(old_m - new_m);
            float pr = key_valid ? expf(sc - new_m) : 0.0f;
            float tsum = pr;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tsum += __shfl_xor_sync(mask, tsum, off);
            sP[hh][lane] = __float2half_rn(pr);
            if (lane == 0) {
                sRescale[hh] = rsc;
                sMax[hh] = new_m;
                sDenom[hh] = sDenom[hh] * rsc + tsum;
            }
        }
        __syncthreads();

        // Rescale PV accumulators
        const float r_m0 = sRescale[h0 + 0], r_m1 = sRescale[h0 + 1];
        const float r_m4 = sRescale[h0 + 4], r_m5 = sRescale[h0 + 5];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt][0] *= r_m0; acc[dt][1] *= r_m1;
            acc[dt][2] *= r_m0; acc[dt][3] *= r_m1;
            acc[dt][4] *= r_m4; acc[dt][5] *= r_m5;
            acc[dt][6] *= r_m4; acc[dt][7] *= r_m5;
        }

        // PV over FIRST 512 dims (kv_c)! 4 warps split 512 -> 128 dims/warp!
#pragma unroll
        for (int kk = 0; kk < kMlaKvTile; kk += 4) {
            uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sP[r8][kk + 0]);
            uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sP[r8][kk + 2]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                int d_col = wid * 128 + dt * 32 + grp * 8 + r8;
                __half2 vh0 = __halves2half2(sK[kk + 0][d_col], sK[kk + 1][d_col]);
                __half2 vh1 = __halves2half2(sK[kk + 2][d_col], sK[kk + 3][d_col]);
                uint32_t a0, a1;
                memcpy(&a0, &vh0, 4);
                memcpy(&a1, &vh1, 4);
                hmma_m8n8k4(acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                            acc[dt][4], acc[dt][5], acc[dt][6], acc[dt][7],
                            a0, a1, p0, p1);
            }
        }
        __syncthreads();
    }

    const int h_idx[8] = {q_bit*2, q_bit*2+1, q_bit*2, q_bit*2+1,
                          q_bit*2+4, q_bit*2+5, q_bit*2+4, q_bit*2+5};
    float inv_d[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float den = sDenom[h_idx[i]];
        inv_d[i] = (den > 0.0f) ? (1.0f / den) : 0.0f;
    }

    if constexpr (SplitK) {
        float* po_base = part_o + static_cast<size_t>(t * splits + sp) * 8 * 512;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            int d0 = wid * 128 + dt * 32 + grp * 8 + p + 4 * h_bit;
            int d1 = d0 + 2;
            const int d_idx[8] = {d0, d0, d1, d1, d0, d0, d1, d1};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                po_base[h_idx[i] * 512 + d_idx[i]] = acc[dt][i] * inv_d[i];
            }
        }
        if (tid < 8) {
            float den = sDenom[tid];
            part_lse[(t * splits + sp) * 8 + tid] = (den > 0.0f) ? (sMax[tid] + logf(den)) : -FLT_MAX;
        }
    } else {
        __half* dst = O + static_cast<size_t>(t) * 8 * 512;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            int d0 = wid * 128 + dt * 32 + grp * 8 + p + 4 * h_bit;
            int d1 = d0 + 2;
            const int d_idx[8] = {d0, d0, d1, d1, d0, d0, d1, d1};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[h_idx[i] * 512 + d_idx[i]] = __float2half_rn(acc[dt][i] * inv_d[i]);
            }
        }
    }
}

// ============================================================================
// 7b. High-Occupancy Prefill Sparse MLA Attention (8 warps, KV_TILE=16, 32 KB smem -> 3 CTAs/SM!)
//     6x higher occupancy (24 warps/SM vs 4 warps/SM) and half the registers (acc[2][8])!
// ============================================================================
constexpr int kMlaPrefillKvTile = 16;

__global__ void mla_sparse_attn_prefill_hmma_kernel(
    const __half* __restrict__ Q,            // [T, 8, 576]
    const __half* __restrict__ mla_kv_cache, // [max_ctx, 576]
    const int32_t* __restrict__ sel_ids,     // [T, kMlaMaxSelected]
    const int32_t* __restrict__ sel_lens,    // [T]
    const float* __restrict__ sink,          // [8]
    __half* __restrict__ O,                  // [T, 8, 512]
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const int n_sel = sel_lens[t];
    const int total_tiles = (n_sel + kMlaPrefillKvTile - 1) / kMlaPrefillKvTile;

    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int grp_row = grp & 1; // 0..1 (keys 0..7 vs 8..15)
    const int grp_k   = grp >> 1; // 0..1 (splits warp's 72 QK dims into 2x36!)
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int p = lane & 1;
    const int q_bit = (lane >> 1) & 1;
    const int h_bit = (lane >> 4) & 1;

    // Static shared memory = 9344 + 18688 + 4096 + 256 + 160 = 32,544 B <= 32,768 B (3 CTAs/SM on Volta 96 KB!)
    __shared__ __half sQ[8][584];
    __shared__ __half sK[kMlaPrefillKvTile][584];
    __shared__ float  sScore[8][8][kMlaPrefillKvTile];
    __shared__ __half sP[8][kMlaPrefillKvTile];
    __shared__ float  sRescale[8];
    __shared__ float  sMax[8];
    __shared__ float  sDenom[8];
    __shared__ int32_t sIds[kMlaPrefillKvTile];

    // Load Q[t, 8, 576] (576 uint4 / 256 threads = 2.25 loads/thread!)
    const uint4* q_src = reinterpret_cast<const uint4*>(Q + static_cast<size_t>(t) * 8 * kMlaKvCacheDim);
    for (int i = tid; i < 8 * 72; i += 256) {
        int hh = i / 72;
        int c8 = (i % 72) * 8;
        *reinterpret_cast<uint4*>(&sQ[hh][c8]) = q_src[i];
    }
    if (tid < 8) {
        sMax[tid] = sink[tid];
        sDenom[tid] = 1.0f;
    }
    __syncthreads();

    // Each of 8 warps owns 64 output dims (2 tiles of 32 dims -> only 16 float accumulators!)
    float acc[2][8] = {{0}};
    const int32_t* t_ids = sel_ids + static_cast<size_t>(t) * kMlaMaxSelected;
    const int k_row = grp_row * 8 + r8;
    const int qk_d_beg = wid * 72 + grp_k * 36;
    const int qk_d_end = qk_d_beg + 36;
    const int j0 = grp_row * 8 + p + 4 * h_bit;
    const int j1 = j0 + 2;
    const int h0 = q_bit * 2;
    const int pv_d0 = wid * 64 + 0  + grp * 8 + r8;
    const int pv_d1 = wid * 64 + 32 + grp * 8 + r8;

    for (int tile = 0; tile < total_tiles; ++tile) {
        const int k_base = tile * kMlaPrefillKvTile;
        const int valid_k = min(kMlaPrefillKvTile, n_sel - k_base);
        if (tid < kMlaPrefillKvTile) {
            sIds[tid] = (tid < valid_k) ? t_ids[k_base + tid] : -1;
        }
        __syncthreads();

        // Load 16 selected KV rows x 576 FP16 (1152 uint4 / 256 threads = 4.5 loads/thread!)
        for (int i = tid; i < kMlaPrefillKvTile * 72; i += 256) {
            int j = i / 72;
            int c8 = (i % 72) * 8;
            int slot = sIds[j];
            uint4 v = (slot >= 0)
                ? __ldg(reinterpret_cast<const uint4*>(
                      mla_kv_cache + static_cast<size_t>(slot) * kMlaKvCacheDim + c8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sK[j][c8]) = v;
        }
        __syncthreads();

        // QK^T over ALL 576 dims: 8 warps x 2 grp_k = 16 splits x 36 dims (9 steps of 4)!
        float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
#pragma unroll
        for (int d = qk_d_beg; d < qk_d_end; d += 4) {
            uint2 kv = *reinterpret_cast<const uint2*>(&sK[k_row][d]);
            uint2 qv = *reinterpret_cast<const uint2*>(&sQ[r8][d]);
            hmma_m8n8k4(s0,s1,s2,s3,s4,s5,s6,s7, kv.x, kv.y, qv.x, qv.y);
        }
        // Reduce grp_k=0 and grp_k=1 via warp shuffle (bit 3 of lane -> xor 8)
        unsigned mask = 0xffffffffu;
        s0 += __shfl_xor_sync(mask, s0, 8); s1 += __shfl_xor_sync(mask, s1, 8);
        s2 += __shfl_xor_sync(mask, s2, 8); s3 += __shfl_xor_sync(mask, s3, 8);
        s4 += __shfl_xor_sync(mask, s4, 8); s5 += __shfl_xor_sync(mask, s5, 8);
        s6 += __shfl_xor_sync(mask, s6, 8); s7 += __shfl_xor_sync(mask, s7, 8);
        if (grp_k == 0) {
            sScore[wid][h0 + 0][j0] = s0; sScore[wid][h0 + 1][j0] = s1;
            sScore[wid][h0 + 0][j1] = s2; sScore[wid][h0 + 1][j1] = s3;
            sScore[wid][h0 + 4][j0] = s4; sScore[wid][h0 + 5][j0] = s5;
            sScore[wid][h0 + 4][j1] = s6; sScore[wid][h0 + 5][j1] = s7;
        }
        __syncthreads();

        // Online softmax: 8 warps = 1 head per warp (wid), lanes 0..15 = 16 keys!
        if (lane < kMlaPrefillKvTile) {
            constexpr unsigned kMask16 = 0x0000ffffu;
            const bool key_valid = (lane < valid_k) && (sIds[lane] >= 0);
            float sc = key_valid
                ? ((sScore[0][wid][lane] + sScore[1][wid][lane] +
                    sScore[2][wid][lane] + sScore[3][wid][lane]) +
                   (sScore[4][wid][lane] + sScore[5][wid][lane] +
                    sScore[6][wid][lane] + sScore[7][wid][lane])) * kMlaSoftmaxScale
                : -FLT_MAX;
            float tmax = sc;
            tmax = fmaxf(tmax, __shfl_xor_sync(kMask16, tmax, 8));
            tmax = fmaxf(tmax, __shfl_xor_sync(kMask16, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(kMask16, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(kMask16, tmax, 1));
            float old_m = sMax[wid];
            float new_m = fmaxf(old_m, tmax);
            float rsc = expf(old_m - new_m);
            float pr = key_valid ? expf(sc - new_m) : 0.0f;
            float tsum = pr;
            tsum += __shfl_xor_sync(kMask16, tsum, 8);
            tsum += __shfl_xor_sync(kMask16, tsum, 4);
            tsum += __shfl_xor_sync(kMask16, tsum, 2);
            tsum += __shfl_xor_sync(kMask16, tsum, 1);
            sP[wid][lane] = __float2half_rn(pr);
            if (lane == 0) {
                sRescale[wid] = rsc;
                sMax[wid] = new_m;
                sDenom[wid] = sDenom[wid] * rsc + tsum;
            }
        }
        __syncthreads();

        // Rescale PV accumulators (only 2 tiles!)
        const float r_m0 = sRescale[h0 + 0], r_m1 = sRescale[h0 + 1];
        const float r_m4 = sRescale[h0 + 4], r_m5 = sRescale[h0 + 5];
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            acc[dt][0] *= r_m0; acc[dt][1] *= r_m1;
            acc[dt][2] *= r_m0; acc[dt][3] *= r_m1;
            acc[dt][4] *= r_m4; acc[dt][5] *= r_m5;
            acc[dt][6] *= r_m4; acc[dt][7] *= r_m5;
        }

        // PV over FIRST 512 dims: 8 warps split 512 -> 64 dims/warp (dt=0,1)!
#pragma unroll
        for (int kk = 0; kk < kMlaPrefillKvTile; kk += 4) {
            uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sP[r8][kk + 0]);
            uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sP[r8][kk + 2]);
            {
                __half2 vh0 = __halves2half2(sK[kk + 0][pv_d0], sK[kk + 1][pv_d0]);
                __half2 vh1 = __halves2half2(sK[kk + 2][pv_d0], sK[kk + 3][pv_d0]);
                uint32_t a0, a1;
                memcpy(&a0, &vh0, 4); memcpy(&a1, &vh1, 4);
                hmma_m8n8k4(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                            acc[0][4], acc[0][5], acc[0][6], acc[0][7],
                            a0, a1, p0, p1);
            }
            {
                __half2 vh0 = __halves2half2(sK[kk + 0][pv_d1], sK[kk + 1][pv_d1]);
                __half2 vh1 = __halves2half2(sK[kk + 2][pv_d1], sK[kk + 3][pv_d1]);
                uint32_t a0, a1;
                memcpy(&a0, &vh0, 4); memcpy(&a1, &vh1, 4);
                hmma_m8n8k4(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                            acc[1][4], acc[1][5], acc[1][6], acc[1][7],
                            a0, a1, p0, p1);
            }
        }
        __syncthreads();
    }

    const int h_idx[8] = {q_bit*2, q_bit*2+1, q_bit*2, q_bit*2+1,
                          q_bit*2+4, q_bit*2+5, q_bit*2+4, q_bit*2+5};
    float inv_d[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float den = sDenom[h_idx[i]];
        inv_d[i] = (den > 0.0f) ? (1.0f / den) : 0.0f;
    }

    __half* dst = O + static_cast<size_t>(t) * 8 * 512;
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        int d0 = wid * 64 + dt * 32 + grp * 8 + p + 4 * h_bit;
        int d1 = d0 + 2;
        const int d_idx[8] = {d0, d0, d1, d1, d0, d0, d1, d1};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[h_idx[i] * 512 + d_idx[i]] = __float2half_rn(acc[dt][i] * inv_d[i]);
        }
    }
}

__global__ void mla_splitk_reduce_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_lse,
    const float* __restrict__ sink,
    __half* __restrict__ O,
    int T, int splits) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T) return;
    const int d = threadIdx.x; // 0..255 -> 2 dims/thread = 512

    float max_lse = sink[h];
    for (int sp = 0; sp < splits; ++sp) {
        max_lse = fmaxf(max_lse, part_lse[(t * splits + sp) * 8 + h]);
    }
    float denom = expf(sink[h] - max_lse);
    float o0 = 0.0f, o1 = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        float lse = part_lse[(t * splits + sp) * 8 + h];
        if (lse > -1e30f) {
            float w = expf(lse - max_lse);
            denom += w;
            const float* src = part_o + (static_cast<size_t>(t * splits + sp) * 8 + h) * 512;
            o0 = fmaf(w, src[d], o0);
            o1 = fmaf(w, src[d + 256], o1);
        }
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    __half* dst = O + (static_cast<size_t>(t) * 8 + h) * 512;
    dst[d]       = __float2half_rn(o0 * inv);
    dst[d + 256] = __float2half_rn(o1 * inv);
}

// Opt-in >48 KB dynamic shared memory on Volta sm_70 for mla_sparse_attn_hmma_kernel (~52 KB)!
void ensure_mla_smem_attr() {
    static bool done[kWorldSize] = {false};
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    if (!done[dev]) {
        CHECK_CUDA(cudaFuncSetAttribute(mla_sparse_attn_hmma_kernel<true>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kMlaAttnSmemBytes)));
        CHECK_CUDA(cudaFuncSetAttribute(mla_sparse_attn_hmma_kernel<false>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kMlaAttnSmemBytes)));
        CHECK_CUDA(cudaFuncSetAttribute(mla_sparse_attn_hmma_kernel<true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 67));
        CHECK_CUDA(cudaFuncSetAttribute(mla_sparse_attn_hmma_kernel<false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 67));
        CHECK_CUDA(cudaFuncSetAttribute(mla_sparse_attn_prefill_hmma_kernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        done[dev] = true;
    }
}

} // namespace

MlaScratch alloc_mla_scratch(GpuArena& arena, int max_T, int max_ctx) {
    MlaScratch sc{};
    sc.max_ctx = max_ctx;
    sc.score_chunk_rows = 16; // 16 rows * 262,144 * 4B = 16 MB (fits decode M=8 in 1 shot, prefill chunks by 16!)
    sc.part_o     = arena.alloc<float>(16ULL * kMlaDecodeSplits * kMlaLocalHeads * kMlaKvLoraRank);
    sc.part_lse   = arena.alloc<float>(16ULL * kMlaDecodeSplits * kMlaLocalHeads);
    sc.idx_q      = arena.alloc<__half>(static_cast<size_t>(max_T) * kIndexNHeads * kIndexHeadDim);
    sc.idx_kw     = arena.alloc<float>(static_cast<size_t>(max_T) * (kIndexHeadDim + kIndexNHeads));
    sc.idx_w      = arena.alloc<float>(static_cast<size_t>(max_T) * kIndexNHeads);
    sc.idx_scores = arena.alloc<float>(static_cast<size_t>(sc.score_chunk_rows) * max_ctx);
    sc.sel_ids    = arena.alloc<int32_t>(static_cast<size_t>(max_T) * kMlaMaxSelected);
    sc.sel_lens   = arena.alloc<int32_t>(max_T);
    sc.local_sel  = arena.alloc<int32_t>(static_cast<size_t>((max_T + 7) / 8) * kMlaMaxSelected);
    return sc;
}

void mla_prepare_q_kv_store(const __half* fused_qkv_a,
                            const __half* q_a_norm_w,
                            const __half* kv_a_norm_w,
                            const float* rope_mla_cs,
                            const int32_t* d_positions,
                            __half* q_a_normed,
                            __half* mla_kv_cache,
                            int T,
                            cudaStream_t stream) {
    if (T <= 0) return;
    mla_prepare_q_kv_store_kernel<<<T, 256, 0, stream>>>(
        fused_qkv_a, q_a_norm_w, kv_a_norm_w, rope_mla_cs,
        d_positions, q_a_normed, mla_kv_cache, T);
}

void mla_q_pe_rope_store(const __half* q_b_out,
                         const float* rope_mla_cs,
                         const int32_t* d_positions,
                         __half* q_all,
                         int T, int H,
                         cudaStream_t stream) {
    if (T <= 0) return;
    int rows = T * H;
    dim3 block(32, 4);
    int grid = (rows + 3) / 4;
    mla_q_pe_rope_store_kernel<<<grid, block, 0, stream>>>(
        q_b_out, rope_mla_cs, d_positions, q_all, T, H);
}

void dsa_indexer_forward(DualQuadRuntime& rt, int rank,
                         const __half* x,
                         const __half* q_a_normed,
                         const MlaAttnWeights& w,
                         const float* rope_idx_cs,
                         const int32_t* d_positions,
                         MlaLayerKvCache& kv_cache,
                         MlaScratch& sc,
                         int T,
                         int max_pos_host,
                         int mb_slot,
                         cublasHandle_t cublas,
                         cudaStream_t stream) {
    if (T <= 0) return;

    // 1. Always compute & store index-K (and head gates) for ALL T tokens so future tokens see them!
    linear_fp16_out_fp32(x, w.idx_wk_weights, sc.idx_kw, T,
                         kIndexHeadDim + kIndexNHeads, kHiddenSize, cublas, stream);
    dsa_prepare_k_and_w_kernel<<<T, 128, 0, stream>>>(
        sc.idx_kw, w.idx_k_norm_w, w.idx_k_norm_b, rope_idx_cs,
        d_positions, kv_cache.idx_k_cache, sc.idx_w, T);

    // 2. Host-known short context fast path (prefill with max_pos < 2176): skip Q & scoring completely!
    if (max_pos_host >= 0 && (max_pos_host + 1) <= kMlaMaxSelected) {
        dsa_fill_all_causal_kernel<<<T, 256, 0, stream>>>(d_positions, sc.sel_ids, sc.sel_lens, T);
        return;
    }

    // 3. Long-context prefill (ANY T >= 64!): 8-GPU query-sharded scoring & top-k!
    //    Pad local_T = ceil(T / 8) so arbitrary prompt/chunk lengths NEVER fall back to single-GPU DSA!
    if (max_pos_host >= 0 && T >= 64) {
        const int local_T = (T + kWorldSize - 1) / kWorldSize;
        const int row_off = rank * local_T;
        const int my_rows = std::max(0, std::min(local_T, T - row_off));
        if (my_rows > 0) {
            // Project & prepare Q ONLY for this rank's 1/8 query slice! (8x faster!)
            linear_fp16_out_fp16(q_a_normed + static_cast<size_t>(row_off) * kMlaQLoraRank,
                                 w.idx_wq_b, sc.idx_q, my_rows,
                                 kIndexNHeads * kIndexHeadDim, kMlaQLoraRank, cublas, stream);
            dim3 grid_q(my_rows, kIndexNHeads);
            dsa_prepare_q_inplace_kernel<<<grid_q, 128, 0, stream>>>(
                sc.idx_q, rope_idx_cs, d_positions + row_off, my_rows);

            const int score_stride = std::min(sc.max_ctx, max_pos_host + 1);
            for (int s0 = 0; s0 < my_rows; s0 += sc.score_chunk_rows) {
                int cnt = std::min(sc.score_chunk_rows, my_rows - s0);
                int score_blocks = std::min(256, (score_stride + kIdxScoreTileK - 1) / kIdxScoreTileK);
                dim3 grid_sc(std::max(1, score_blocks), cnt);
                dsa_index_score_hmma_kernel<<<grid_sc, 128, 0, stream>>>(
                    sc.idx_q + static_cast<size_t>(s0) * kIndexNHeads * kIndexHeadDim,
                    sc.idx_w + static_cast<size_t>(row_off + s0) * kIndexNHeads,
                    kv_cache.idx_k_cache,
                    d_positions + row_off + s0,
                    sc.idx_scores, cnt, score_stride);
                dsa_radix_topk2048_append_kernel<<<cnt, 512, 0, stream>>>(
                    sc.idx_scores, d_positions + row_off + s0,
                    sc.local_sel + static_cast<size_t>(s0) * kMlaMaxSelected,
                    sc.sel_lens + row_off + s0, // overwritten globally below
                    cnt, score_stride);
            }
        }

        // AllGather [local_T, 2176] int32 -> [8*local_T, 2176] int32 across all 8 GPUs!
        // Note: 2176 * 4B = 8704 B (multiple of 16B!), and 8*local_T <= align_up(max_T, 8) = 1024.
        const size_t slice_bytes = static_cast<size_t>(local_T) * kMlaMaxSelected * sizeof(int32_t);
        dual_quad_allgather_bytes(rt, rank, sc.local_sel, sc.sel_ids, slice_bytes, mb_slot);

        // Fill exact sel_lens[0..T-1] locally on every GPU (trivial: min(pos+1, 2176))
        dsa_set_sel_lens_kernel<<<(T + 255) / 256, 256, 0, stream>>>(d_positions, sc.sel_lens, T);
        return;
    }

    // 4. Decode / Verify M == 8 (CUDA Graph capturable!):
    //    8-GPU query-sharded DSA (1 query per GPU -> 8x less scoring/topk work at 32K..260K!)
    //    followed by a single 25 us Graph-safe dual_quad_allgather_small_bytes (8.5 KB/GPU)!
    if (T == kWorldSize) {
        linear_fp16_out_fp16(q_a_normed + static_cast<size_t>(rank) * kMlaQLoraRank,
                             w.idx_wq_b, sc.idx_q, 1,
                             kIndexNHeads * kIndexHeadDim, kMlaQLoraRank, cublas, stream);
        dim3 grid_q(1, kIndexNHeads);
        dsa_prepare_q_inplace_kernel<<<grid_q, 128, 0, stream>>>(
            sc.idx_q, rope_idx_cs, d_positions + rank, 1);

        const int score_stride = (max_pos_host >= 0) ? std::min(sc.max_ctx, max_pos_host + 1) : sc.max_ctx;
        dim3 grid_sc(256, 1);
        dsa_index_score_hmma_kernel<<<grid_sc, 128, 0, stream>>>(
            sc.idx_q,
            sc.idx_w + static_cast<size_t>(rank) * kIndexNHeads,
            kv_cache.idx_k_cache,
            d_positions + rank,
            sc.idx_scores, 1, score_stride);
        dsa_radix_topk2048_append_kernel<<<1, 512, 0, stream>>>(
            sc.idx_scores, d_positions + rank,
            sc.local_sel, sc.sel_lens + rank, 1, score_stride);

        const size_t slice_bytes = static_cast<size_t>(kMlaMaxSelected) * sizeof(int32_t); // 8,704 B
        dual_quad_allgather_small_bytes(rt, rank, sc.local_sel, sc.sel_ids, slice_bytes, stream);
        dsa_set_sel_lens_kernel<<<1, 32, 0, stream>>>(d_positions, sc.sel_lens, T);
        return;
    }

    // 5. Other small-T decode path (e.g. M = 1 or tail < 64): run all T queries locally (ZERO cross-quad comm!)
    linear_fp16_out_fp16(q_a_normed, w.idx_wq_b, sc.idx_q, T,
                         kIndexNHeads * kIndexHeadDim, kMlaQLoraRank, cublas, stream);
    dim3 grid_q(T, kIndexNHeads);
    dsa_prepare_q_inplace_kernel<<<grid_q, 128, 0, stream>>>(sc.idx_q, rope_idx_cs, d_positions, T);

    const int score_stride = (max_pos_host >= 0) ? std::min(sc.max_ctx, max_pos_host + 1) : sc.max_ctx;
    for (int s0 = 0; s0 < T; s0 += sc.score_chunk_rows) {
        int cnt = std::min(sc.score_chunk_rows, T - s0);
        dim3 grid_sc(256, cnt);
        dsa_index_score_hmma_kernel<<<grid_sc, 128, 0, stream>>>(
            sc.idx_q + static_cast<size_t>(s0) * kIndexNHeads * kIndexHeadDim,
            sc.idx_w + static_cast<size_t>(s0) * kIndexNHeads,
            kv_cache.idx_k_cache,
            d_positions + s0,
            sc.idx_scores, cnt, score_stride);
        dsa_radix_topk2048_append_kernel<<<cnt, 512, 0, stream>>>(
            sc.idx_scores, d_positions + s0,
            sc.sel_ids + static_cast<size_t>(s0) * kMlaMaxSelected,
            sc.sel_lens + s0, cnt, score_stride);
    }
}

void mla_sparse_attention_forward(const __half* q_all,
                                  const __half* mla_kv_cache,
                                  const int32_t* sel_ids,
                                  const int32_t* sel_lens,
                                  const float* sink,
                                  __half* o_lat,
                                  MlaScratch& sc,
                                  int T,
                                  cudaStream_t stream) {
    if (T <= 0) return;
    ensure_mla_smem_attr();
    if (T <= 16) {
        dim3 grid_sp(T, kMlaDecodeSplits);
        mla_sparse_attn_hmma_kernel<true><<<grid_sp, 128, kMlaAttnSmemBytes, stream>>>(
            q_all, mla_kv_cache, sel_ids, sel_lens,
            sink, nullptr, sc.part_o, sc.part_lse, T, kMlaDecodeSplits);
        dim3 grid_red(T, kMlaLocalHeads);
        mla_splitk_reduce_kernel<<<grid_red, 256, 0, stream>>>(
            sc.part_o, sc.part_lse, sink, o_lat, T, kMlaDecodeSplits);
    } else {
        mla_sparse_attn_prefill_hmma_kernel<<<T, 256, 0, stream>>>(
            q_all, mla_kv_cache, sel_ids, sel_lens,
            sink, o_lat, T);
    }
}

// ============================================================================
// 8. Multi-Slot 128-Token Paged MLA + DSA Kernels (emits physical token IDs!)
// ============================================================================
namespace {

__device__ __forceinline__ int32_t logical_to_phys_tok(
    const int32_t* __restrict__ slot_pt, int logical_pos) {
    const int32_t page = __ldg(slot_pt + (logical_pos >> 7));
    return (page << 7) | (logical_pos & 127);
}

__global__ void mla_prepare_q_kv_store_paged_kernel(
    const __half* __restrict__ fused_qkv_a,
    const __half* __restrict__ q_a_norm_w,
    const __half* __restrict__ kv_a_norm_w,
    const float* __restrict__ rope_mla_cs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ page_table,
    int pt_stride,
    __half* __restrict__ q_a_normed,
    __half* __restrict__ mla_kv_pool,
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255
    const __half* row = fused_qkv_a + static_cast<size_t>(t) * (kMlaQLoraRank + kMlaKvCacheDim);
    const int slot = d_slot_ids[t];
    const int pos = d_positions[t];

    // Part A: q_a RMSNorm (always run so q_a_normed is finite even on padded rows!)
    float qx[4];
    float q_sq = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        qx[u] = __half2float(row[tid + u * 256]);
        q_sq += qx[u] * qx[u];
    }
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) q_sq += __shfl_down_sync(mask, q_sq, off);
    __shared__ float s_red[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_red[warp] = q_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_red[0] = rsqrtf(v / static_cast<float>(kMlaQLoraRank) + kRmsNormEps);
    }
    __syncthreads();
    const float q_rstd = s_red[0];
    __half* q_dst = q_a_normed + static_cast<size_t>(t) * kMlaQLoraRank;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        int c = tid + u * 256;
        q_dst[c] = __float2half_rn(qx[u] * q_rstd * __half2float(q_a_norm_w[c]));
    }

    if (slot < 0) return; // padded dummy row: never touch KV pool!

    // Part B: kv_c RMSNorm -> mla_kv_pool[phys_tok, 0..511]
    const __half* kv_src = row + kMlaQLoraRank;
    float k0 = __half2float(kv_src[tid]);
    float k1 = __half2float(kv_src[tid + 256]);
    float k_sq = k0 * k0 + k1 * k1;
    for (int off = 16; off > 0; off >>= 1) k_sq += __shfl_down_sync(mask, k_sq, off);
    if (lane == 0) s_red[warp] = k_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_red[0] = rsqrtf(v / static_cast<float>(kMlaKvLoraRank) + kRmsNormEps);
    }
    __syncthreads();
    const float k_rstd = s_red[0];

    const int32_t phys_tok = logical_to_phys_tok(page_table + static_cast<size_t>(slot) * pt_stride, pos);
    __half* kv_dst = mla_kv_pool + static_cast<size_t>(phys_tok) * kMlaKvCacheDim;
    kv_dst[tid]       = __float2half_rn(k0 * k_rstd * __half2float(kv_a_norm_w[tid]));
    kv_dst[tid + 256] = __float2half_rn(k1 * k_rstd * __half2float(kv_a_norm_w[tid + 256]));

    if (tid < 32) {
        const __half* kpe_src = row + kMlaQLoraRank + kMlaKvLoraRank;
        const float* f = rope_mla_cs + static_cast<size_t>(pos) * 64;
        float r0 = __half2float(kpe_src[tid * 2]);
        float r1 = __half2float(kpe_src[tid * 2 + 1]);
        float cos_v = f[tid * 2];
        float sin_v = f[tid * 2 + 1];
        kv_dst[kMlaKvLoraRank + tid * 2]     = __float2half_rn(r0 * cos_v - r1 * sin_v);
        kv_dst[kMlaKvLoraRank + tid * 2 + 1] = __float2half_rn(r0 * sin_v + r1 * cos_v);
    }
}

__global__ void dsa_prepare_k_and_w_paged_kernel(
    const float* __restrict__ idx_kw,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    const float* __restrict__ rope_idx_cs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ page_table,
    int pt_stride,
    __half* __restrict__ idx_k_pool,
    float* __restrict__ idx_w_out,
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..127
    const float* row = idx_kw + static_cast<size_t>(t) * (kIndexHeadDim + kIndexNHeads);

    if (tid < kIndexNHeads) {
        idx_w_out[static_cast<size_t>(t) * kIndexNHeads + tid] =
            row[kIndexHeadDim + tid] * kIndexWeightScale;
    }

    const int slot = d_slot_ids[t];
    if (slot < 0) return;

    __shared__ float s_buf[128];
    float x = row[tid];
    s_buf[tid] = x;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_buf[tid] += s_buf[tid + stride];
        __syncthreads();
    }
    float mean = s_buf[0] * (1.0f / 128.0f);
    __syncthreads();
    x -= mean;
    s_buf[tid] = x * x;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_buf[tid] += s_buf[tid + stride];
        __syncthreads();
    }
    float rstd = rsqrtf(s_buf[0] * (1.0f / 128.0f) + kRmsNormEps);
    __syncthreads();
    x = x * rstd * k_norm_w[tid] + k_norm_b[tid];

    s_buf[tid] = x;
    __syncthreads();
    const int pos = d_positions[t];
    if (tid < 64) {
        const float* f = rope_idx_cs + static_cast<size_t>(pos) * 64;
        float cos_v = f[tid & 31];
        float sin_v = f[32 + (tid & 31)];
        float peer = s_buf[tid ^ 32];
        x = (tid < 32) ? (x * cos_v - peer * sin_v) : (x * cos_v + peer * sin_v);
    }
    __syncthreads();

    x = hadamard_128_smem(x, s_buf, tid);
    const int32_t phys_tok = logical_to_phys_tok(page_table + static_cast<size_t>(slot) * pt_stride, pos);
    idx_k_pool[static_cast<size_t>(phys_tok) * kIndexHeadDim + tid] = __float2half_rn(x);
}

__global__ void dsa_fill_all_causal_paged_kernel(
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ page_table,
    int pt_stride,
    int32_t* __restrict__ sel_ids,
    int32_t* __restrict__ sel_lens,
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int slot = d_slot_ids[t];
    int32_t* row = sel_ids + static_cast<size_t>(t) * kMlaMaxSelected;
    if (slot < 0) {
        if (threadIdx.x == 0) sel_lens[t] = 0;
        return;
    }
    const int len = d_positions[t] + 1;
    if (threadIdx.x == 0) sel_lens[t] = len;
    const int32_t* slot_pt = page_table + static_cast<size_t>(slot) * pt_stride;
    for (int i = threadIdx.x; i < kMlaMaxSelected; i += blockDim.x) {
        row[i] = (i < len) ? logical_to_phys_tok(slot_pt, i) : -1;
    }
}

__global__ void dsa_index_score_paged_hmma_kernel(
    const __half* __restrict__ idx_q,        // [chunk_T, 64, 128]
    const float* __restrict__ idx_w,         // [chunk_T, 64]
    const __half* __restrict__ idx_k_pool,   // [num_pages * 128, 128]
    const int32_t* __restrict__ page_table,  // [max_slots, pt_stride]
    int pt_stride,
    const int32_t* __restrict__ d_slot_ids,  // [chunk_T]
    const int32_t* __restrict__ d_positions, // [chunk_T]
    float* __restrict__ scores_out,          // [chunk_T, score_stride]
    int chunk_T, int score_stride) {
    const int t = blockIdx.y;
    if (t >= chunk_T) return;
    const int slot = d_slot_ids[t];
    if (slot < 0) return;

    const int pos = d_positions[t];
    const int prefix_len = pos + 1 - kSwaWindow;
    if (prefix_len <= kIndexTopK) return;

    const int32_t* slot_pt = page_table + static_cast<size_t>(slot) * pt_stride;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int p = lane & 1;
    const int q_bit = (lane >> 1) & 1;
    const int h_bit = (lane >> 4) & 1;

    __shared__ __half sQ[64][136];
    __shared__ float  sW[64];
    __shared__ __half sK[kIdxScoreTileK][136];
    __shared__ float  sSum[4][kIdxScoreTileK];

    const uint4* q_src = reinterpret_cast<const uint4*>(
        idx_q + static_cast<size_t>(t) * kIndexNHeads * kIndexHeadDim);
    for (int i = tid; i < 1024; i += 128) {
        *reinterpret_cast<uint4*>(&sQ[i >> 4][(i & 15) * 8]) = q_src[i];
    }
    if (tid < 64) sW[tid] = idx_w[static_cast<size_t>(t) * 64 + tid];
    __syncthreads();

    const int num_tiles = (prefix_len + kIdxScoreTileK - 1) / kIdxScoreTileK;
    float* row_scores = scores_out + static_cast<size_t>(t) * score_stride;

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int k_base = tile * kIdxScoreTileK;
        const int valid_k = min(kIdxScoreTileK, prefix_len - k_base);
        // kIdxScoreTileK (32) divides kPageSize (128) -> ENTIRE 32-key tile is 100% contiguous inside ONE page!
        const int32_t phys_base = (__ldg(slot_pt + (k_base >> 7)) << 7) | (k_base & 127);

        for (int i = tid; i < kIdxScoreTileK * 16; i += 128) {
            int j = i >> 4;
            int c8 = (i & 15) * 8;
            uint4 v = (j < valid_k)
                ? __ldg(reinterpret_cast<const uint4*>(
                      idx_k_pool + static_cast<size_t>(phys_base + j) * kIndexHeadDim + c8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sK[j][c8]) = v;
        }
        __syncthreads();

        float my_key_sum[2] = {0.0f, 0.0f};
        const int k_row = grp * 8 + r8;
        const int j0 = grp * 8 + p + 4 * h_bit;
        const int j1 = j0 + 2;

#pragma unroll
        for (int hc = 0; hc < 2; ++hc) {
            const int h_base = wid * 16 + hc * 8;
            float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
            for (int c = 0; c < kIndexHeadDim; c += 8) {
                uint4 kv = *reinterpret_cast<const uint4*>(&sK[k_row][c]);
                uint4 qv = *reinterpret_cast<const uint4*>(&sQ[h_base + r8][c]);
                hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, kv.x, kv.y, qv.x, qv.y);
                hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, kv.z, kv.w, qv.z, qv.w);
            }
            const int hb0 = h_base + q_bit * 2;
            my_key_sum[0] += fmaxf(d0, 0.0f) * sW[hb0 + 0] + fmaxf(d1, 0.0f) * sW[hb0 + 1] +
                             fmaxf(d4, 0.0f) * sW[hb0 + 4] + fmaxf(d5, 0.0f) * sW[hb0 + 5];
            my_key_sum[1] += fmaxf(d2, 0.0f) * sW[hb0 + 0] + fmaxf(d3, 0.0f) * sW[hb0 + 1] +
                             fmaxf(d6, 0.0f) * sW[hb0 + 4] + fmaxf(d7, 0.0f) * sW[hb0 + 5];
        }

        unsigned mask = 0xffffffffu;
        my_key_sum[0] += __shfl_xor_sync(mask, my_key_sum[0], 2);
        my_key_sum[1] += __shfl_xor_sync(mask, my_key_sum[1], 2);
        if (q_bit == 0) {
            sSum[wid][j0] = my_key_sum[0];
            sSum[wid][j1] = my_key_sum[1];
        }
        __syncthreads();

        if (tid < valid_k) {
            row_scores[k_base + tid] = sSum[0][tid] + sSum[1][tid] + sSum[2][tid] + sSum[3][tid];
        }
        __syncthreads();
    }
}

__global__ void dsa_radix_topk2048_append_paged_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ page_table,
    int pt_stride,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t* __restrict__ sel_ids,
    int32_t* __restrict__ sel_lens,
    int chunk_T, int score_stride) {
    const int t = blockIdx.x;
    if (t >= chunk_T) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int slot = d_slot_ids[t];
    int32_t* out_row = sel_ids + static_cast<size_t>(t) * kMlaMaxSelected;

    if (slot < 0) {
        if (tid == 0) sel_lens[t] = 0;
        return;
    }

    const int32_t* slot_pt = page_table + static_cast<size_t>(slot) * pt_stride;
    const int pos = d_positions[t];
    const int seq = pos + 1;
    const int prefix_len = max(0, seq - kSwaWindow);

    if (prefix_len <= kIndexTopK) {
        if (tid == 0) sel_lens[t] = seq;
        for (int i = tid; i < kMlaMaxSelected; i += nthreads) {
            out_row[i] = (i < seq) ? logical_to_phys_tok(slot_pt, i) : -1;
        }
        return;
    }

    const float* row = scores + static_cast<size_t>(t) * score_stride;
    const int prefix_vec4 = prefix_len >> 2;
    const int prefix_tail = prefix_vec4 << 2;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_cursor;

    if (tid == 0) {
        s_prefix_val = 0u;
        s_rem_k = kIndexTopK;
    }
    __syncthreads();

    uint32_t prefix_mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pval = s_prefix_val;
        if (aligned16) {
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i = tid; i < prefix_vec4; i += nthreads) {
                float4 v = __ldg(row4 + i);
                uint32_t k0 = float_to_ordered_u32(v.x);
                uint32_t k1 = float_to_ordered_u32(v.y);
                uint32_t k2 = float_to_ordered_u32(v.z);
                uint32_t k3 = float_to_ordered_u32(v.w);
                if ((k0 & prefix_mask) == pval) atomicAdd(&s_hist[(k0 >> shift) & 0xFFu], 1u);
                if ((k1 & prefix_mask) == pval) atomicAdd(&s_hist[(k1 >> shift) & 0xFFu], 1u);
                if ((k2 & prefix_mask) == pval) atomicAdd(&s_hist[(k2 >> shift) & 0xFFu], 1u);
                if ((k3 & prefix_mask) == pval) atomicAdd(&s_hist[(k3 >> shift) & 0xFFu], 1u);
            }
            for (int i = prefix_tail + tid; i < prefix_len; i += nthreads) {
                uint32_t key = float_to_ordered_u32(row[i]);
                if ((key & prefix_mask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        } else {
            for (int i = tid; i < prefix_len; i += nthreads) {
                uint32_t key = float_to_ordered_u32(row[i]);
                if ((key & prefix_mask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_rem_k;
            uint32_t chosen_bin = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t cnt = s_hist[b];
                if (cnt >= rem) {
                    chosen_bin = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix_val = pval | (chosen_bin << shift);
            s_rem_k = rem;
        }
        __syncthreads();
        prefix_mask |= (0xFFu << shift);
    }

    const uint32_t thresh = s_prefix_val;
    if (tid == 0) s_gt_count = 0u;
    __syncthreads();

    if (aligned16) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = tid; i < prefix_vec4; i += nthreads) {
            float4 v = __ldg(row4 + i);
            int base = i << 2;
            if (float_to_ordered_u32(v.x) > thresh) { uint32_t d = atomicAdd(&s_gt_count, 1u); if (d < kIndexTopK) out_row[d] = logical_to_phys_tok(slot_pt, base + 0); }
            if (float_to_ordered_u32(v.y) > thresh) { uint32_t d = atomicAdd(&s_gt_count, 1u); if (d < kIndexTopK) out_row[d] = logical_to_phys_tok(slot_pt, base + 1); }
            if (float_to_ordered_u32(v.z) > thresh) { uint32_t d = atomicAdd(&s_gt_count, 1u); if (d < kIndexTopK) out_row[d] = logical_to_phys_tok(slot_pt, base + 2); }
            if (float_to_ordered_u32(v.w) > thresh) { uint32_t d = atomicAdd(&s_gt_count, 1u); if (d < kIndexTopK) out_row[d] = logical_to_phys_tok(slot_pt, base + 3); }
        }
        for (int i = prefix_tail + tid; i < prefix_len; i += nthreads) {
            if (float_to_ordered_u32(row[i]) > thresh) {
                uint32_t d = atomicAdd(&s_gt_count, 1u);
                if (d < kIndexTopK) out_row[d] = logical_to_phys_tok(slot_pt, i);
            }
        }
    } else {
        for (int i = tid; i < prefix_len; i += nthreads) {
            if (float_to_ordered_u32(row[i]) > thresh) {
                uint32_t d = atomicAdd(&s_gt_count, 1u);
                if (d < kIndexTopK) out_row[d] = logical_to_phys_tok(slot_pt, i);
            }
        }
    }
    __syncthreads();
    if (tid == 0) s_eq_cursor = s_gt_count;
    __syncthreads();

    if (s_gt_count < kIndexTopK) {
        for (int i = tid; i < prefix_len; i += nthreads) {
            if (float_to_ordered_u32(row[i]) == thresh) {
                uint32_t dst = atomicAdd(&s_eq_cursor, 1u);
                if (dst < kIndexTopK) out_row[dst] = logical_to_phys_tok(slot_pt, i);
            }
        }
    }
    __syncthreads();

    if (tid < kSwaWindow) {
        out_row[kIndexTopK + tid] = logical_to_phys_tok(slot_pt, prefix_len + tid);
    }
    if (tid == 0) {
        sel_lens[t] = kIndexTopK + kSwaWindow;
    }
}

__global__ void dsa_set_sel_lens_paged_kernel(
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t* __restrict__ sel_lens,
    int T) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) {
        sel_lens[t] = (d_slot_ids[t] < 0) ? 0 : min(d_positions[t] + 1, kMlaMaxSelected);
    }
}

} // namespace

void mla_prepare_q_kv_store_paged(const __half* fused_qkv_a,
                                  const __half* q_a_norm_w,
                                  const __half* kv_a_norm_w,
                                  const float* rope_mla_cs,
                                  const int32_t* d_slot_ids,
                                  const int32_t* d_positions,
                                  __half* q_a_normed,
                                  const MlaPagedKv& kv,
                                  int T,
                                  cudaStream_t stream) {
    if (T <= 0) return;
    mla_prepare_q_kv_store_paged_kernel<<<T, 256, 0, stream>>>(
        fused_qkv_a, q_a_norm_w, kv_a_norm_w, rope_mla_cs,
        d_slot_ids, d_positions, kv.page_table, kv.pt_stride,
        q_a_normed, kv.kv_pool, T);
}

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
                               int max_pos_host,
                               int mb_slot,
                               cublasHandle_t cublas,
                               cudaStream_t stream) {
    if (T <= 0) return;

    // 1. Compute & store index-K into paged idx_k_pool (skips padded slot_ids < 0)
    linear_fp16_out_fp32(x, w.idx_wk_weights, sc.idx_kw, T,
                         kIndexHeadDim + kIndexNHeads, kHiddenSize, cublas, stream);
    dsa_prepare_k_and_w_paged_kernel<<<T, 128, 0, stream>>>(
        sc.idx_kw, w.idx_k_norm_w, w.idx_k_norm_b, rope_idx_cs,
        d_slot_ids, d_positions, kv.page_table, kv.pt_stride,
        kv.idx_k_pool, sc.idx_w, T);

    // 2. Short-context host fast path (prefill with max_pos < 2176): skip Q & scoring completely!
    if (max_pos_host >= 0 && (max_pos_host + 1) <= kMlaMaxSelected) {
        dsa_fill_all_causal_paged_kernel<<<T, 256, 0, stream>>>(
            d_slot_ids, d_positions, kv.page_table, kv.pt_stride, sc.sel_ids, sc.sel_lens, T);
        return;
    }

    // 3. Long-context prefill (T >= 64, host-known): 8-GPU query-sharded scoring & top-k!
    if (max_pos_host >= 0 && T >= 64) {
        const int local_T = (T + kWorldSize - 1) / kWorldSize;
        const int row_off = rank * local_T;
        const int my_rows = std::max(0, std::min(local_T, T - row_off));
        if (my_rows > 0) {
            linear_fp16_out_fp16(q_a_normed + static_cast<size_t>(row_off) * kMlaQLoraRank,
                                 w.idx_wq_b, sc.idx_q, my_rows,
                                 kIndexNHeads * kIndexHeadDim, kMlaQLoraRank, cublas, stream);
            dim3 grid_q(my_rows, kIndexNHeads);
            dsa_prepare_q_inplace_kernel<<<grid_q, 128, 0, stream>>>(
                sc.idx_q, rope_idx_cs, d_positions + row_off, my_rows);

            const int score_stride = std::min(sc.max_ctx, max_pos_host + 1);
            for (int s0 = 0; s0 < my_rows; s0 += sc.score_chunk_rows) {
                int cnt = std::min(sc.score_chunk_rows, my_rows - s0);
                int score_blocks = std::min(256, (score_stride + kIdxScoreTileK - 1) / kIdxScoreTileK);
                dim3 grid_sc(std::max(1, score_blocks), cnt);
                dsa_index_score_paged_hmma_kernel<<<grid_sc, 128, 0, stream>>>(
                    sc.idx_q + static_cast<size_t>(s0) * kIndexNHeads * kIndexHeadDim,
                    sc.idx_w + static_cast<size_t>(row_off + s0) * kIndexNHeads,
                    kv.idx_k_pool, kv.page_table, kv.pt_stride,
                    d_slot_ids + row_off + s0, d_positions + row_off + s0,
                    sc.idx_scores, cnt, score_stride);
                dsa_radix_topk2048_append_paged_kernel<<<cnt, 512, 0, stream>>>(
                    sc.idx_scores, kv.page_table, kv.pt_stride,
                    d_slot_ids + row_off + s0, d_positions + row_off + s0,
                    sc.local_sel + static_cast<size_t>(s0) * kMlaMaxSelected,
                    sc.sel_lens + row_off + s0,
                    cnt, score_stride);
            }
        }

        const size_t slice_bytes = static_cast<size_t>(local_T) * kMlaMaxSelected * sizeof(int32_t);
        dual_quad_allgather_bytes(rt, rank, sc.local_sel, sc.sel_ids, slice_bytes, mb_slot);
        dsa_set_sel_lens_paged_kernel<<<(T + 255) / 256, 256, 0, stream>>>(
            d_slot_ids, d_positions, sc.sel_lens, T);
        return;
    }

    // 4. Batched Decode CUDA-Graph path (T = 8, 16, 24, 32, 48, 64 — exact multiples of 8!):
    //    8-GPU query-sharded scoring & top-k (local_T = T/8 <= 8 <= score_chunk_rows!) +
    //    ONE single-launch Graph-safe dual_quad_allgather_small_bytes (<= 68 KB/rank)!
    if ((T % kWorldSize) == 0 && T <= kMaxDecodeBatch) {
        const int local_T = T / kWorldSize;
        const int row_off = rank * local_T;
        linear_fp16_out_fp16(q_a_normed + static_cast<size_t>(row_off) * kMlaQLoraRank,
                             w.idx_wq_b, sc.idx_q, local_T,
                             kIndexNHeads * kIndexHeadDim, kMlaQLoraRank, cublas, stream);
        dim3 grid_q(local_T, kIndexNHeads);
        dsa_prepare_q_inplace_kernel<<<grid_q, 128, 0, stream>>>(
            sc.idx_q, rope_idx_cs, d_positions + row_off, local_T);

        const int score_stride = (max_pos_host >= 0) ? std::min(sc.max_ctx, max_pos_host + 1) : sc.max_ctx;
        dim3 grid_sc(std::max(32, 256 / local_T), local_T);
        dsa_index_score_paged_hmma_kernel<<<grid_sc, 128, 0, stream>>>(
            sc.idx_q,
            sc.idx_w + static_cast<size_t>(row_off) * kIndexNHeads,
            kv.idx_k_pool, kv.page_table, kv.pt_stride,
            d_slot_ids + row_off, d_positions + row_off,
            sc.idx_scores, local_T, score_stride);
        dsa_radix_topk2048_append_paged_kernel<<<local_T, 512, 0, stream>>>(
            sc.idx_scores, kv.page_table, kv.pt_stride,
            d_slot_ids + row_off, d_positions + row_off,
            sc.local_sel, sc.sel_lens + row_off, local_T, score_stride);

        const size_t slice_bytes = static_cast<size_t>(local_T) * kMlaMaxSelected * sizeof(int32_t);
        dual_quad_allgather_small_bytes(rt, rank, sc.local_sel, sc.sel_ids, slice_bytes, stream);
        dsa_set_sel_lens_paged_kernel<<<(T + 31) / 32, 32, 0, stream>>>(
            d_slot_ids, d_positions, sc.sel_lens, T);
        return;
    }

    // 5. Small-T decode / non-multiple-of-8 tail (e.g. T = 1, 2, 4): run all T queries locally (ZERO comm!)
    linear_fp16_out_fp16(q_a_normed, w.idx_wq_b, sc.idx_q, T,
                         kIndexNHeads * kIndexHeadDim, kMlaQLoraRank, cublas, stream);
    dim3 grid_q(T, kIndexNHeads);
    dsa_prepare_q_inplace_kernel<<<grid_q, 128, 0, stream>>>(sc.idx_q, rope_idx_cs, d_positions, T);

    const int score_stride = (max_pos_host >= 0) ? std::min(sc.max_ctx, max_pos_host + 1) : sc.max_ctx;
    for (int s0 = 0; s0 < T; s0 += sc.score_chunk_rows) {
        int cnt = std::min(sc.score_chunk_rows, T - s0);
        dim3 grid_sc(std::max(32, 256 / cnt), cnt);
        dsa_index_score_paged_hmma_kernel<<<grid_sc, 128, 0, stream>>>(
            sc.idx_q + static_cast<size_t>(s0) * kIndexNHeads * kIndexHeadDim,
            sc.idx_w + static_cast<size_t>(s0) * kIndexNHeads,
            kv.idx_k_pool, kv.page_table, kv.pt_stride,
            d_slot_ids + s0, d_positions + s0,
            sc.idx_scores, cnt, score_stride);
        dsa_radix_topk2048_append_paged_kernel<<<cnt, 512, 0, stream>>>(
            sc.idx_scores, kv.page_table, kv.pt_stride,
            d_slot_ids + s0, d_positions + s0,
            sc.sel_ids + static_cast<size_t>(s0) * kMlaMaxSelected,
            sc.sel_lens + s0, cnt, score_stride);
    }
}

} // namespace ernie55
