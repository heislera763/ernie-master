#include "kernels/hca_attn.cuh"
#include "common/cuda_utils.h"

#include <algorithm>
#include <cfloat>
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
// 1. Fused Q Unit-RMSNorm + Forward Interleaved YaRN RoPE on [448..511]
// ============================================================================
__global__ void fused_q_norm_rope_hca_kernel(
    const __half* __restrict__ wq_b_out,
    __half* __restrict__ q_out,
    const float* __restrict__ rope_hca_cs,
    const int32_t* __restrict__ d_positions,
    int T, int wq_b_stride) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..7
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255 -> 2 elements/thread = 512 exact!

    const __half* src = wq_b_out + static_cast<size_t>(t) * wq_b_stride + h * kHcaHeadDim;
    __half* dst = q_out + (static_cast<size_t>(t) * kHcaLocalHeads + h) * kHcaHeadDim;

    int d0 = tid * 2;
    int d1 = d0 + 1;
    float x0 = __half2float(src[d0]);
    float x1 = __half2float(src[d1]);
    float sq = x0 * x0 + x1 * x1;

    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_sum[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(kHcaHeadDim) + kRmsNormEps);
    }
    __syncthreads();
    const float rstd = s_sum[0];

    // Match exact FP16 rounding between RMSNorm and RoPE!
    __half h0 = __float2half_rn(x0 * rstd);
    __half h1 = __float2half_rn(x1 * rstd);
    if (d0 < kHcaQkNopeDim) {
        dst[d0] = h0;
        dst[d1] = h1;
    } else {
        int pair = (d0 - kHcaQkNopeDim) >> 1; // 0..31
        int pos = d_positions[t];
        const float* f = rope_hca_cs + static_cast<size_t>(pos) * 64;
        float cos_v = f[pair * 2];
        float sin_v = f[pair * 2 + 1];
        float y0 = __half2float(h0);
        float y1 = __half2float(h1);
        dst[d0] = __float2half_rn(y0 * cos_v - y1 * sin_v);
        dst[d1] = __float2half_rn(y0 * sin_v + y1 * cos_v);
    }
}

// ============================================================================
// 2. Fused KV RMSNorm + Forward Interleaved YaRN RoPE + Ring/Linear Store
// ============================================================================
__global__ void fused_kv_norm_rope_store_hca_kernel(
    const __half* __restrict__ kv_in,
    const __half* __restrict__ kv_norm_w,
    const float* __restrict__ rope_hca_cs,
    const int32_t* __restrict__ d_positions,
    __half* __restrict__ dst,
    int T, int kv_in_stride, int ring_mask,
    const int32_t* __restrict__ d_accepted_ptr) {
    const int t = blockIdx.x;
    if (t >= T) return;
    if (d_accepted_ptr != nullptr && t > d_accepted_ptr[0]) return;
    const int tid = threadIdx.x; // 0..255 -> 2 elements/thread = 512 exact!

    const __half* src = kv_in + static_cast<size_t>(t) * kv_in_stride;
    int d0 = tid * 2;
    int d1 = d0 + 1;
    float x0 = __half2float(src[d0]);
    float x1 = __half2float(src[d1]);
    float sq = x0 * x0 + x1 * x1;

    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_sum[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(kHcaHeadDim) + kRmsNormEps);
    }
    __syncthreads();
    const float rstd = s_sum[0];

    __half h0 = __float2half_rn(x0 * rstd * __half2float(kv_norm_w[d0]));
    __half h1 = __float2half_rn(x1 * rstd * __half2float(kv_norm_w[d1]));

    int pos = d_positions[t];
    int slot = (ring_mask >= 0) ? (pos & ring_mask) : t;
    __half* out = dst + static_cast<size_t>(slot) * kHcaHeadDim;

    if (d0 < kHcaQkNopeDim) {
        out[d0] = h0;
        out[d1] = h1;
    } else {
        int pair = (d0 - kHcaQkNopeDim) >> 1;
        const float* f = rope_hca_cs + static_cast<size_t>(pos) * 64;
        float cos_v = f[pair * 2];
        float sin_v = f[pair * 2 + 1];
        float y0 = __half2float(h0);
        float y1 = __half2float(h1);
        out[d0] = __float2half_rn(y0 * cos_v - y1 * sin_v);
        out[d1] = __float2half_rn(y0 * sin_v + y1 * cos_v);
    }
}

// ============================================================================
// 3. In-place Inverse Interleaved YaRN RoPE on o [T, H, 512] last 64 dims
// ============================================================================
__global__ void inv_rope_hca_inplace_kernel(
    __half* __restrict__ o,
    const float* __restrict__ rope_hca_cs,
    const int32_t* __restrict__ d_positions,
    int T, int H) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y; // 0 .. T*H - 1
    if (row >= T * H) return;
    const int t = row / H;
    const int pair = threadIdx.x; // 0..31

    int pos = d_positions[t];
    const float* f = rope_hca_cs + static_cast<size_t>(pos) * 64;
    float cos_v = f[pair * 2];
    float sin_v = f[pair * 2 + 1];

    __half* p = o + static_cast<size_t>(row) * kHcaHeadDim + kHcaQkNopeDim + pair * 2;
    float x0 = __half2float(p[0]);
    float x1 = __half2float(p[1]);
    p[0] = __float2half_rn(x0 * cos_v + x1 * sin_v);
    p[1] = __float2half_rn(x1 * cos_v - x0 * sin_v);
}

// ============================================================================
// 4. HCA c128 Compressor: Ring Write + Channel-wise Softmax + Norm + RoPE + Store
// ============================================================================
__global__ void hca_comp_write_ring_kernel(
    const float* __restrict__ kv_score, // [T, 1024] FP32
    const int32_t* __restrict__ d_positions,
    float* __restrict__ comp_ring,      // [256, 1024] FP32
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int slot = d_positions[t] & (kHcaCompRingSlots - 1);
    const float4* src = reinterpret_cast<const float4*>(kv_score + static_cast<size_t>(t) * 1024);
    float4* dst = reinterpret_cast<float4*>(comp_ring + static_cast<size_t>(slot) * 1024);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// Launched with grid=(T), block=(256): each CTA checks if (pos[t]+1) % 128 == 0!
// 100% CUDA-graph capturable (zero host branches)!
// Each of 256 threads computes 2 channels (d0=2*tid, d1=2*tid+1) across j=0..127!
__global__ void hca_comp_reduce_norm_rope_kernel(
    const float* __restrict__ comp_ring,   // [256, 1024]
    const float* __restrict__ comp_ape,    // [128, 512]
    const float* __restrict__ comp_norm_w, // [512]
    const float* __restrict__ rope_hca_cs,
    const int32_t* __restrict__ d_positions,
    __half* __restrict__ comp_kv,          // [max_blocks, 512]
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos = d_positions[t];
    const int seq = pos + 1;
    if ((seq & 127) != 0) return;

    const int block_id = (seq >> 7) - 1;
    const int ring_base = (pos - 127) & (kHcaCompRingSlots - 1); // 0 or 128!
    const int tid = threadIdx.x; // 0..255
    const int d0 = tid * 2;
    const int d1 = d0 + 1;

    // Pass 1: channel-wise max over j=0..127
    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    for (int j = 0; j < 128; ++j) {
        const float* row = comp_ring + static_cast<size_t>(ring_base + j) * 1024;
        const float* ape = comp_ape + j * 512;
        float s0 = row[512 + d0] + ape[d0];
        float s1 = row[512 + d1] + ape[d1];
        mx0 = fmaxf(mx0, s0);
        mx1 = fmaxf(mx1, s1);
    }

    // Pass 2: exp sum & weighted value sum
    float es0 = 0.0f, es1 = 0.0f;
    float pv0 = 0.0f, pv1 = 0.0f;
    for (int j = 0; j < 128; ++j) {
        const float* row = comp_ring + static_cast<size_t>(ring_base + j) * 1024;
        const float* ape = comp_ape + j * 512;
        float e0 = __expf((row[512 + d0] + ape[d0]) - mx0);
        float e1 = __expf((row[512 + d1] + ape[d1]) - mx1);
        es0 += e0; pv0 += e0 * row[d0];
        es1 += e1; pv1 += e1 * row[d1];
    }
    float v0 = pv0 / es0;
    float v1 = pv1 / es1;

    // RMSNorm over 512 dims (matches sm70_hca.py:_store_compressed bit-for-bit!)
    float sq = v0 * v0 + v1 * v1;
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_sum[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sv += __shfl_down_sync(mask, sv, off);
        if (lane == 0) s_sum[0] = rsqrtf(sv / 512.0f + kRmsNormEps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    v0 *= inv * comp_norm_w[d0];
    v1 *= inv * comp_norm_w[d1];

    __half* dst = comp_kv + static_cast<size_t>(block_id) * 512;
    if (d0 < kHcaQkNopeDim) {
        dst[d0] = __float2half_rn(v0);
        dst[d1] = __float2half_rn(v1);
    } else {
        int pair = (d0 - kHcaQkNopeDim) >> 1;
        const float* f = rope_hca_cs + static_cast<size_t>(seq - 128) * 64;
        float cos_v = f[pair * 2];
        float sin_v = f[pair * 2 + 1];
        dst[d0] = __float2half_rn(v0 * cos_v - v1 * sin_v);
        dst[d1] = __float2half_rn(v0 * sin_v + v1 * cos_v);
    }
}

// Parallel direct prefill c128 compressor for T > 128:
// For any token t in [128 .. T-1] where (pos[t]+1) % 128 == 0, all 128 tokens [t-127 .. t]
// are guaranteed contiguous inside kv_score[0 .. T-1] -> reduce ALL full blocks in parallel!
__global__ void hca_comp_reduce_direct_kernel(
    const float* __restrict__ kv_score,    // [T, 1024]
    const float* __restrict__ comp_ape,    // [128, 512]
    const float* __restrict__ comp_norm_w, // [512]
    const float* __restrict__ rope_hca_cs,
    const int32_t* __restrict__ d_positions,
    __half* __restrict__ comp_kv,          // [max_blocks, 512]
    int T) {
    const int t = 128 + blockIdx.x;
    if (t >= T) return;
    const int pos = d_positions[t];
    const int seq = pos + 1;
    if ((seq & 127) != 0) return;

    const int block_id = (seq >> 7) - 1;
    const int base_t = t - 127;
    const int tid = threadIdx.x; // 0..255
    const int d0 = tid * 2;
    const int d1 = d0 + 1;

    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    for (int j = 0; j < 128; ++j) {
        const float* row = kv_score + static_cast<size_t>(base_t + j) * 1024;
        const float* ape = comp_ape + j * 512;
        float2 s = *reinterpret_cast<const float2*>(row + 512 + d0);
        float2 a = *reinterpret_cast<const float2*>(ape + d0);
        mx0 = fmaxf(mx0, s.x + a.x);
        mx1 = fmaxf(mx1, s.y + a.y);
    }

    float es0 = 0.0f, es1 = 0.0f;
    float pv0 = 0.0f, pv1 = 0.0f;
    for (int j = 0; j < 128; ++j) {
        const float* row = kv_score + static_cast<size_t>(base_t + j) * 1024;
        const float* ape = comp_ape + j * 512;
        float2 s = *reinterpret_cast<const float2*>(row + 512 + d0);
        float2 a = *reinterpret_cast<const float2*>(ape + d0);
        float2 v = *reinterpret_cast<const float2*>(row + d0);
        float e0 = __expf((s.x + a.x) - mx0);
        float e1 = __expf((s.y + a.y) - mx1);
        es0 += e0; pv0 += e0 * v.x;
        es1 += e1; pv1 += e1 * v.y;
    }
    float v0 = pv0 / es0;
    float v1 = pv1 / es1;

    float sq = v0 * v0 + v1 * v1;
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_sum[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sv += __shfl_down_sync(mask, sv, off);
        if (lane == 0) s_sum[0] = rsqrtf(sv / 512.0f + kRmsNormEps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    v0 *= inv * comp_norm_w[d0];
    v1 *= inv * comp_norm_w[d1];

    __half* dst = comp_kv + static_cast<size_t>(block_id) * 512;
    if (d0 < kHcaQkNopeDim) {
        dst[d0] = __float2half_rn(v0);
        dst[d1] = __float2half_rn(v1);
    } else {
        int pair = (d0 - kHcaQkNopeDim) >> 1;
        const float* f = rope_hca_cs + static_cast<size_t>(seq - 128) * 64;
        float cos_v = f[pair * 2];
        float sin_v = f[pair * 2 + 1];
        dst[d0] = __float2half_rn(v0 * cos_v - v1 * sin_v);
        dst[d1] = __float2half_rn(v0 * sin_v + v1 * cos_v);
    }
}

// ============================================================================
// 5. Split-K Volta HMMA.884 HCA Decode Attention (8 heads x 512 dim!)
//    Processes BOTH SWA ring (<=128) and c128 bank (0..2048) in ONE fused pass!
//    4 warps (128 threads) per CTA, KV tile = 32 keys!
// ============================================================================
constexpr int kHcaDecodeSplits = 16;
constexpr int kHcaKvTile = 32;

__global__ void hca_decode_splitk_hmma_kernel(
    const __half* __restrict__ Q,         // [T, 8, 512]
    const __half* __restrict__ swa_ring,  // [2048, 512]
    const __half* __restrict__ comp_kv,   // [max_blocks, 512]
    const int32_t* __restrict__ d_positions,
    float* __restrict__ part_o,           // [T, splits, 8, 512]
    float* __restrict__ part_lse,         // [T, splits, 8]
    int T, int splits) {
    const int t = blockIdx.x;
    const int sp = blockIdx.y;
    if (t >= T) return;

    const int pos = d_positions[t];
    const int seq = pos + 1;
    const int n_swa = (seq < kSwaWindow) ? seq : kSwaWindow;
    const int swa_start_pos = seq - n_swa;
    const int n_comp = seq >> 7;
    const int total_keys = n_swa + n_comp;
    const int total_tiles = (total_keys + kHcaKvTile - 1) / kHcaKvTile;
    const int tiles_per_sp = (total_tiles + splits - 1) / splits;
    const int tile_beg = sp * tiles_per_sp;
    const int tile_end = min(tile_beg + tiles_per_sp, total_tiles);

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int p = lane & 1;
    const int q_bit = (lane >> 1) & 1;
    const int h_bit = (lane >> 4) & 1;

    // Early exit for empty split
    if (tile_beg >= tile_end) {
        if (tid < 8) {
            part_lse[(t * splits + sp) * 8 + tid] = -FLT_MAX;
        }
        return;
    }

    // Shared memory:
    //   sQ[8][520]     =  8,320 B (stride 520 = 1040B, 16B aligned, bank-conflict-free)
    //   sK[32][520]    = 33,280 B
    //   sScore[4][8][32] = 4,096 B (partial QK^T from 4 warps)
    //   sP[8][32]      =    512 B (FP16 probs)
    //   Total = ~46.2 KB (fits 2 CTAs/SM on Volta's 96 KB smem!)
    __shared__ __half sQ[8][520];
    __shared__ __half sK[kHcaKvTile][520];
    __shared__ float  sScore[4][8][kHcaKvTile];
    __shared__ __half sP[8][kHcaKvTile];
    __shared__ float  sRescale[8];
    __shared__ float  sMax[8];
    __shared__ float  sDenom[8];

    // Load Q[t, 8, 512] into sQ (8*64 = 512 uint4s / 128 threads = 4 uint4/thread!)
    const uint4* q_src = reinterpret_cast<const uint4*>(Q + static_cast<size_t>(t) * 8 * 512);
    for (int i = tid; i < 512; i += 128) {
        int hh = i >> 6;        // 0..7
        int c8 = (i & 63) * 8;  // 0..504
        *reinterpret_cast<uint4*>(&sQ[hh][c8]) = q_src[i];
    }
    if (tid < 8) {
        sMax[tid] = -FLT_MAX;
        sDenom[tid] = 0.0f;
    }
    __syncthreads();

    // Per-warp PV accumulators: each of 4 warps owns 128 output dims (4 tiles of 32)!
    // 1 warp computes 8 heads x 32 dims in ONE hmma_m8n8k4 -> 4 tiles = 4 * 8 = 32 floats/thread!
    float acc[4][8];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[dt][i] = 0.0f;
    }

    // Main KV tile loop
    for (int tile = tile_beg; tile < tile_end; ++tile) {
        const int k_base = tile * kHcaKvTile;
        const int valid_k = min(kHcaKvTile, total_keys - k_base);

        // Cooperatively load 32 keys x 512 FP16 (2048 uint4s / 128 threads = 16 uint4/thread)
        for (int idx = tid; idx < kHcaKvTile * 64; idx += 128) {
            int j = idx >> 6;       // 0..31
            int c8 = (idx & 63) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j < valid_k) {
                int gk = k_base + j;
                const __half* src_k = (gk < n_swa)
                    ? (swa_ring + static_cast<size_t>((swa_start_pos + gk) & (kHcaSwaRingSlots - 1)) * 512)
                    : (comp_kv + static_cast<size_t>(gk - n_swa) * 512);
                v = __ldg(reinterpret_cast<const uint4*>(src_k + c8));
            }
            *reinterpret_cast<uint4*>(&sK[j][c8]) = v;
        }
        __syncthreads();

        // QK^T: [8, 512] x [32, 512]^T -> [8, 32]
        // Swap operands in HMMA: A = sK[32, 512] (4 groups x 8 rows = 32!), B = sQ[8, 512]!
        // 4 warps split D=512 -> wid owns [wid*128 .. wid*128+127] (16 steps of 8)!
        float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
        const int k_row = grp * 8 + r8; // 0..31
        for (int d = wid * 128; d < (wid + 1) * 128; d += 8) {
            uint4 kv = *reinterpret_cast<const uint4*>(&sK[k_row][d]);
            uint4 qv = *reinterpret_cast<const uint4*>(&sQ[r8][d]);
            hmma_m8n8k4(s0,s1,s2,s3,s4,s5,s6,s7, kv.x, kv.y, qv.x, qv.y);
            hmma_m8n8k4(s0,s1,s2,s3,s4,s5,s6,s7, kv.z, kv.w, qv.z, qv.w);
        }
        // Output mapping: A-row = key j (n0, n1), B-col = head h (m0, m1, m4, m5)
        const int j0 = grp * 8 + p + 4 * h_bit;
        const int j1 = j0 + 2;
        const int h0 = q_bit * 2;
        sScore[wid][h0 + 0][j0] = s0; sScore[wid][h0 + 1][j0] = s1;
        sScore[wid][h0 + 0][j1] = s2; sScore[wid][h0 + 1][j1] = s3;
        sScore[wid][h0 + 4][j0] = s4; sScore[wid][h0 + 5][j0] = s5;
        sScore[wid][h0 + 4][j1] = s6; sScore[wid][h0 + 5][j1] = s7;
        __syncthreads();

        // Online softmax over 8 heads x 32 keys (4 warps x 2 heads each, 32 lanes = 32 keys!)
        unsigned mask = 0xffffffffu;
#pragma unroll
        for (int hh_off = 0; hh_off < 2; ++hh_off) {
            int hh = wid * 2 + hh_off;
            float sc = (lane < valid_k)
                ? (sScore[0][hh][lane] + sScore[1][hh][lane] +
                   sScore[2][hh][lane] + sScore[3][hh][lane]) * kHcaSoftmaxScale
                : -FLT_MAX;
            float tmax = sc;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(mask, tmax, off));
            float old_m = sMax[hh];
            float new_m = fmaxf(old_m, tmax);
            float rsc = (old_m == -FLT_MAX) ? 0.0f : expf(old_m - new_m);
            float pr = (lane < valid_k) ? expf(sc - new_m) : 0.0f;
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

        // Rescale PV accumulators for heads (m0, m1, m4, m5)
        const float r_m0 = sRescale[h0 + 0], r_m1 = sRescale[h0 + 1];
        const float r_m4 = sRescale[h0 + 4], r_m5 = sRescale[h0 + 5];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt][0] *= r_m0; acc[dt][1] *= r_m1;
            acc[dt][2] *= r_m0; acc[dt][3] *= r_m1;
            acc[dt][4] *= r_m4; acc[dt][5] *= r_m5;
            acc[dt][6] *= r_m4; acc[dt][7] *= r_m5;
        }

        // PV: [8, 32] x [32, 512] -> [8, 512]
        // Swap operands so A = V^T [512, 32] (row = dim d, col = key k) and B = P [8, 32] (col-major: head r8, k=0..31)!
        // Wait: sK is stored [32, 520] (k major, d minor), so loading 4 consecutive k's for dim d = 4 scalar half loads
        // into 2 uint32_t (pack 2x half2 = 4 halfs)! Only 4 half loads from smem (ZERO bank conflicts on stride 520)!
#pragma unroll
        for (int kk = 0; kk < kHcaKvTile; kk += 4) {
            // Load P[r8, kk..kk+3] (2 uint32_t = 4 halfs)
            uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sP[r8][kk + 0]);
            uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sP[r8][kk + 2]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                int d_col = wid * 128 + dt * 32 + grp * 8 + r8;
                __half v0 = sK[kk + 0][d_col];
                __half v1 = sK[kk + 1][d_col];
                __half v2 = sK[kk + 2][d_col];
                __half v3 = sK[kk + 3][d_col];
                __half2 vh0 = __halves2half2(v0, v1);
                __half2 vh1 = __halves2half2(v2, v3);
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

    // Store partial normalized O and LSE for this split
    const int h_idx[8] = {q_bit*2, q_bit*2+1, q_bit*2, q_bit*2+1,
                          q_bit*2+4, q_bit*2+5, q_bit*2+4, q_bit*2+5};
    float inv_d[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float den = sDenom[h_idx[i]];
        inv_d[i] = (den > 0.0f) ? (1.0f / den) : 0.0f;
    }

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
}

// Combine split-K partials with exact attn_sink[h] -> O [T, 8, 512] FP16
__global__ void hca_decode_splitk_reduce_kernel(
    const float* __restrict__ part_o,   // [T, splits, 8, 512]
    const float* __restrict__ part_lse, // [T, splits, 8]
    const float* __restrict__ attn_sink,// [8]
    __half* __restrict__ O,             // [T, 8, 512]
    int T, int splits) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..7
    if (t >= T) return;
    const int d = threadIdx.x; // 0..255 -> 2 dims/thread = 512!

    float max_lse = attn_sink[h];
    for (int sp = 0; sp < splits; ++sp) {
        max_lse = fmaxf(max_lse, part_lse[(t * splits + sp) * 8 + h]);
    }
    float denom = expf(attn_sink[h] - max_lse);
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

// ============================================================================
// 6. DSpark Draft Attention (M = 7 bidirectional block + <=128 committed ctx KV)
//    Single-pass HMMA.884 (splits=1, 7 CTAs -> < 12 us, 100% Graph capturable!)
// ============================================================================
__global__ void dspark_draft_attn_hmma_kernel(
    const __half* __restrict__ Q,         // [block_size, 8, 512]
    const __half* __restrict__ swa_ring,  // [256, 512] OR [kDsparkMaxSlots, 256, 512]
    const int32_t* __restrict__ d_slot_id,// nullptr => slot 0, else slot index
    const __half* __restrict__ block_kv,  // [block_size, 512]
    const float* __restrict__ attn_sink,  // [8]
    const int32_t* __restrict__ d_ctx_len,// [1]
    int block_size,
    __half* __restrict__ O) {
    const int t = blockIdx.x; // 0..block_size-1
    if (t >= block_size) return;

    const int slot = (d_slot_id != nullptr) ? d_slot_id[0] : 0;
    const __half* slot_swa = swa_ring + static_cast<size_t>(slot) * kDraftSwaRingSlots * 512;
    const int ctx_len = *d_ctx_len;
    const int n_ctx = (ctx_len < kSwaWindow) ? ctx_len : kSwaWindow;
    const int ctx_start_pos = ctx_len - n_ctx;
    const int total_keys = n_ctx + block_size;
    const int total_tiles = (total_keys + kHcaKvTile - 1) / kHcaKvTile;

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int p = lane & 1;
    const int q_bit = (lane >> 1) & 1;
    const int h_bit = (lane >> 4) & 1;

    __shared__ __half sQ[8][520];
    __shared__ __half sK[kHcaKvTile][520];
    __shared__ float  sScore[4][8][kHcaKvTile];
    __shared__ __half sP[8][kHcaKvTile];
    __shared__ float  sRescale[8];
    __shared__ float  sMax[8];
    __shared__ float  sDenom[8];

    const uint4* q_src = reinterpret_cast<const uint4*>(Q + static_cast<size_t>(t) * 8 * 512);
    for (int i = tid; i < 512; i += 128) {
        *reinterpret_cast<uint4*>(&sQ[i >> 6][(i & 63) * 8]) = q_src[i];
    }
    if (tid < 8) {
        sMax[tid] = attn_sink[tid];
        sDenom[tid] = 1.0f; // exp(sink - sink) = 1.0!
    }
    __syncthreads();

    float acc[4][8];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[dt][i] = 0.0f;

    for (int tile = 0; tile < total_tiles; ++tile) {
        const int k_base = tile * kHcaKvTile;
        const int valid_k = min(kHcaKvTile, total_keys - k_base);

        for (int idx = tid; idx < kHcaKvTile * 64; idx += 128) {
            int j = idx >> 6;
            int c8 = (idx & 63) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j < valid_k) {
                int gk = k_base + j;
                const __half* src_k = (gk < n_ctx)
                    ? (slot_swa + static_cast<size_t>((ctx_start_pos + gk) & (kDraftSwaRingSlots - 1)) * 512)
                    : (block_kv + static_cast<size_t>(gk - n_ctx) * 512);
                v = __ldg(reinterpret_cast<const uint4*>(src_k + c8));
            }
            *reinterpret_cast<uint4*>(&sK[j][c8]) = v;
        }
        __syncthreads();

        float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
        const int k_row = grp * 8 + r8;
        for (int d = wid * 128; d < (wid + 1) * 128; d += 8) {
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

        unsigned mask = 0xffffffffu;
#pragma unroll
        for (int hh_off = 0; hh_off < 2; ++hh_off) {
            int hh = wid * 2 + hh_off;
            float sc = (lane < valid_k)
                ? (sScore[0][hh][lane] + sScore[1][hh][lane] +
                   sScore[2][hh][lane] + sScore[3][hh][lane]) * kHcaSoftmaxScale
                : -FLT_MAX;
            float tmax = sc;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(mask, tmax, off));
            float old_m = sMax[hh];
            float new_m = fmaxf(old_m, tmax);
            float rsc = expf(old_m - new_m);
            float pr = (lane < valid_k) ? expf(sc - new_m) : 0.0f;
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

        const float r_m0 = sRescale[h0 + 0], r_m1 = sRescale[h0 + 1];
        const float r_m4 = sRescale[h0 + 4], r_m5 = sRescale[h0 + 5];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt][0] *= r_m0; acc[dt][1] *= r_m1;
            acc[dt][2] *= r_m0; acc[dt][3] *= r_m1;
            acc[dt][4] *= r_m4; acc[dt][5] *= r_m5;
            acc[dt][6] *= r_m4; acc[dt][7] *= r_m5;
        }

#pragma unroll
        for (int kk = 0; kk < kHcaKvTile; kk += 4) {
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
    for (int i = 0; i < 8; ++i) inv_d[i] = 1.0f / sDenom[h_idx[i]];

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

// ============================================================================
// 7. Grouped-32 Prefill HCA Attention (95 TFLOPS cuBLAS Strided Batched GEMM!)
//    Each group of 32 consecutive tokens [pos_g .. pos_g+31] shares ONE bank:
//      cols [0 .. swa_bank_w-1]: union of SWA tokens [pos_g_first - 127 .. pos_g_last] (<= 159 tokens)
//      cols [swa_bank_w .. bank_w-1]: c128 blocks [0 .. (pos_g_last+1)/128 - 1]
// ============================================================================
constexpr int kHcaPrefillGroup = 32;
constexpr int kHcaSwaBankW = 160; // >= 128 + 31 = 159, multiple of 16!

__global__ void hca_build_prefill_bank_kernel(
    const __half* __restrict__ swa_ring,
    const __half* __restrict__ comp_kv,
    __half* __restrict__ bank, // [ng, bank_w, 512]
    int g0_pos, int ng, int bank_w) {
    const int grp = blockIdx.x;
    const int col = blockIdx.y;
    if (grp >= ng || col >= bank_w) return;

    const int first_pos = g0_pos + grp * kHcaPrefillGroup;
    const int last_pos  = first_pos + kHcaPrefillGroup - 1;
    // Union of SWA positions needed by queries [first_pos .. last_pos]:
    //   pos_u = (first_pos - 127) + col  for col in [0 .. 158]
    //   valid iff pos_u >= 0 and pos_u <= last_pos!
    const __half* src = nullptr;
    if (col < kHcaSwaBankW) {
        int pos_u = (first_pos - (kSwaWindow - 1)) + col;
        if (pos_u >= 0 && pos_u <= last_pos) {
            src = swa_ring + static_cast<size_t>(pos_u & (kHcaSwaRingSlots - 1)) * 512;
        }
    } else {
        int blk = col - kHcaSwaBankW;
        int max_blks = (last_pos + 1) >> 7;
        if (blk < max_blks) {
            src = comp_kv + static_cast<size_t>(blk) * 512;
        }
    }

    uint4* dst = reinterpret_cast<uint4*>(
        bank + (static_cast<size_t>(grp) * bank_w + col) * 512);
    if (src != nullptr) {
        const uint4* s = reinterpret_cast<const uint4*>(src);
        for (int i = threadIdx.x; i < 64; i += blockDim.x) dst[i] = __ldg(s + i);
    } else {
        uint4 zero = make_uint4(0, 0, 0, 0);
        for (int i = threadIdx.x; i < 64; i += blockDim.x) dst[i] = zero;
    }
}

__global__ void hca_prefill_softmax_kernel(
    const float* __restrict__ logits, // [ng, 32*8, bank_w]
    const float* __restrict__ sink,   // [8]
    __half* __restrict__ probs,       // [ng, 32*8, bank_w]
    int g0_pos, int ng, int bank_w) {
    const int grp = blockIdx.x;
    const int gh  = blockIdx.y; // 0 .. 255 (= q_off * 8 + h)
    if (grp >= ng) return;
    const int q_off = gh >> 3;  // 0..31
    const int h     = gh & 7;   // 0..7
    const int q_pos = g0_pos + grp * kHcaPrefillGroup + q_off;
    const int first_pos = g0_pos + grp * kHcaPrefillGroup;
    const int swa_origin = first_pos - (kSwaWindow - 1);
    const int swa_lo_pos = max(0, q_pos - (kSwaWindow - 1));
    const int swa_lo_col = swa_lo_pos - swa_origin;
    const int swa_hi_col = q_pos - swa_origin; // inclusive!
    const int n_comp = (q_pos + 1) >> 7;

    const float* row_l = logits + (static_cast<size_t>(grp) * (kHcaPrefillGroup * 8) + gh) * bank_w;
    __half* row_p      = probs  + (static_cast<size_t>(grp) * (kHcaPrefillGroup * 8) + gh) * bank_w;

    auto is_live = [&](int col) -> bool {
        if (col < kHcaSwaBankW) return (col >= swa_lo_col) && (col <= swa_hi_col);
        return (col - kHcaSwaBankW) < n_comp;
    };

    const int tid = threadIdx.x; // 0..255
    const int nthreads = blockDim.x;
    unsigned mask = 0xffffffffu;

    // Pass 1: max
    float mx = (tid == 0) ? sink[h] : -FLT_MAX;
    for (int col = tid; col < bank_w; col += nthreads) {
        if (is_live(col)) mx = fmaxf(mx, row_l[col] * kHcaSoftmaxScale);
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(mask, mx, off));
    __shared__ float s_red[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : -FLT_MAX;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(mask, v, off));
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    const float max_v = s_red[0];

    // Pass 2: denom
    float sm = (tid == 0) ? expf(sink[h] - max_v) : 0.0f;
    for (int col = tid; col < bank_w; col += nthreads) {
        if (is_live(col)) sm += expf(row_l[col] * kHcaSoftmaxScale - max_v);
    }
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(mask, sm, off);
    if (lane == 0) s_red[warp] = sm;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_red[0] = 1.0f / v;
    }
    __syncthreads();
    const float inv_denom = s_red[0];

    // Pass 3: write probs FP16
    for (int col = tid; col < bank_w; col += nthreads) {
        float p = is_live(col) ? (expf(row_l[col] * kHcaSoftmaxScale - max_v) * inv_denom) : 0.0f;
        row_p[col] = __float2half_rn(p);
    }
}

} // namespace

HcaScratch alloc_hca_scratch(GpuArena& arena) {
    HcaScratch sc{};
    sc.part_o   = arena.alloc<float>(32ULL * kHcaDecodeSplits * kHcaLocalHeads * kHcaHeadDim); // 8 MB
    sc.part_lse = arena.alloc<float>(32ULL * kHcaDecodeSplits * kHcaLocalHeads);
    // Reserve bounded 48 MB prefill buffers (handles ANY context up to 524K via group chunking!)
    sc.bank_cap_bytes   = 16ULL * 1024 * 1024;
    sc.logits_cap_bytes = 24ULL * 1024 * 1024;
    sc.probs_cap_bytes  = 12ULL * 1024 * 1024;
    sc.bank   = arena.alloc<__half>(sc.bank_cap_bytes / sizeof(__half));
    sc.logits = arena.alloc<float>(sc.logits_cap_bytes / sizeof(float));
    sc.probs  = arena.alloc<__half>(sc.probs_cap_bytes / sizeof(__half));
    sc.prefill_kv = arena.alloc<__half>(static_cast<size_t>(kPrefillMicrobatch) * kHcaHeadDim); // 1 MB
    return sc;
}

void fused_q_norm_rope_hca(const __half* wq_b_out,
                           __half* q_out,
                           const float* rope_hca_cs,
                           const int32_t* d_positions,
                           int T, int wq_b_stride,
                           cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(T, kHcaLocalHeads);
    fused_q_norm_rope_hca_kernel<<<grid, 256, 0, stream>>>(
        wq_b_out, q_out, rope_hca_cs, d_positions, T, wq_b_stride);
}

void fused_kv_norm_rope_store_hca(const __half* kv_in,
                                  const __half* kv_norm_w,
                                  const float* rope_hca_cs,
                                  const int32_t* d_positions,
                                  __half* dst,
                                  int T, int kv_in_stride, int ring_mask,
                                  cudaStream_t stream,
                                  const int32_t* d_accepted_ptr) {
    if (T <= 0) return;
    fused_kv_norm_rope_store_hca_kernel<<<T, 256, 0, stream>>>(
        kv_in, kv_norm_w, rope_hca_cs, d_positions, dst, T, kv_in_stride, ring_mask, d_accepted_ptr);
}

void inv_rope_hca_inplace(__half* o,
                          const float* rope_hca_cs,
                          const int32_t* d_positions,
                          int T, int H,
                          cudaStream_t stream) {
    if (T <= 0) return;
    int rows = T * H;
    dim3 block(32, 4);
    int grid = (rows + 3) / 4;
    inv_rope_hca_inplace_kernel<<<grid, block, 0, stream>>>(o, rope_hca_cs, d_positions, T, H);
}

void hca_c128_compress_and_store(const float* kv_score,
                                 const float* comp_ape,
                                 const float* comp_norm_w,
                                 const float* rope_hca_cs,
                                 const int32_t* d_positions,
                                 HcaLayerKvCache& kv_cache,
                                 int T,
                                 cudaStream_t stream) {
    if (T <= 0) return;
    if (T <= kCompressRatio) {
        // Decode / CUDA Graph / small chunk (<= 128 tokens): single ring pass!
        hca_comp_write_ring_kernel<<<T, 256, 0, stream>>>(
            kv_score, d_positions, kv_cache.comp_ring, T);
        hca_comp_reduce_norm_rope_kernel<<<T, 256, 0, stream>>>(
            kv_cache.comp_ring, comp_ape, comp_norm_w, rope_hca_cs,
            d_positions, kv_cache.comp_kv, T);
        return;
    }
    // Prefill (T > 128):
    //   1. First 128 tokens go through comp_ring to combine with any partial block from prior chunk.
    hca_comp_write_ring_kernel<<<kCompressRatio, 256, 0, stream>>>(
        kv_score, d_positions, kv_cache.comp_ring, kCompressRatio);
    hca_comp_reduce_norm_rope_kernel<<<kCompressRatio, 256, 0, stream>>>(
        kv_cache.comp_ring, comp_ape, comp_norm_w, rope_hca_cs,
        d_positions, kv_cache.comp_kv, kCompressRatio);
    //   2. All remaining full 128-token blocks [128 .. T-1] reduce IN PARALLEL directly from kv_score!
    hca_comp_reduce_direct_kernel<<<T - kCompressRatio, 256, 0, stream>>>(
        kv_score, comp_ape, comp_norm_w, rope_hca_cs,
        d_positions, kv_cache.comp_kv, T);
    //   3. Persist the trailing <=128 tokens into comp_ring for the next chunk!
    const int tail_n = std::min(kCompressRatio, T - kCompressRatio);
    const int tail_off = T - tail_n;
    hca_comp_write_ring_kernel<<<tail_n, 256, 0, stream>>>(
        kv_score + static_cast<size_t>(tail_off) * 1024,
        d_positions + tail_off,
        kv_cache.comp_ring,
        tail_n);
}

void hca_c128_write_ring_only(const float* kv_score,
                              const int32_t* d_positions,
                              HcaLayerKvCache& kv_cache,
                              int T,
                              cudaStream_t stream) {
    if (T <= 0) return;
    hca_comp_write_ring_kernel<<<T, 256, 0, stream>>>(
        kv_score, d_positions, kv_cache.comp_ring, T);
}

void hca_attention_forward(const __half* q,
                           const HcaLayerKvCache& kv_cache,
                           const float* attn_sink,
                           const int32_t* d_positions,
                           int T,
                           int pos0_host,
                           __half* o,
                           HcaScratch& sc,
                           cublasHandle_t cublas,
                           cudaStream_t stream) {
    if (T <= 0) return;

    // Decode / Verify / small tail (or CUDA-Graph capture where pos0_host < 0):
    if (T < kHcaPrefillGroup || pos0_host < 0) {
        dim3 grid_sp(T, kHcaDecodeSplits);
        hca_decode_splitk_hmma_kernel<<<grid_sp, 128, 0, stream>>>(
            q, kv_cache.swa_ring, kv_cache.comp_kv, d_positions,
            sc.part_o, sc.part_lse, T, kHcaDecodeSplits);
        dim3 grid_red(T, kHcaLocalHeads);
        hca_decode_splitk_reduce_kernel<<<grid_red, 256, 0, stream>>>(
            sc.part_o, sc.part_lse, attn_sink, o, T, kHcaDecodeSplits);
        return;
    }

    // Grouped-32 Prefill (95 TFLOPS cuBLAS Strided Batched GEMM!)
    const int num_groups = T / kHcaPrefillGroup;
    const int last_grp_end_pos = pos0_host + num_groups * kHcaPrefillGroup - 1;
    const int max_comp = (last_grp_end_pos + 1) >> 7;
    const int comp_bank_w = ((max_comp + 15) / 16) * 16;
    const int bank_w = kHcaSwaBankW + comp_bank_w;

    const size_t bank_per_g   = static_cast<size_t>(bank_w) * kHcaHeadDim * sizeof(__half);
    const size_t logits_per_g = static_cast<size_t>(kHcaPrefillGroup * kHcaLocalHeads) * bank_w * sizeof(float);
    const size_t probs_per_g  = static_cast<size_t>(kHcaPrefillGroup * kHcaLocalHeads) * bank_w * sizeof(__half);
    int chunk_groups = std::min({
        num_groups,
        std::max(1, static_cast<int>(sc.bank_cap_bytes / bank_per_g)),
        std::max(1, static_cast<int>(sc.logits_cap_bytes / logits_per_g)),
        std::max(1, static_cast<int>(sc.probs_cap_bytes / probs_per_g)),
    });

    const float alpha = 1.0f, beta = 0.0f;
    for (int g0 = 0; g0 < num_groups; g0 += chunk_groups) {
        const int ng = std::min(chunk_groups, num_groups - g0);
        const int r0 = g0 * kHcaPrefillGroup;
        const int g0_pos = pos0_host + r0;

        dim3 grid_bank(ng, bank_w);
        hca_build_prefill_bank_kernel<<<grid_bank, 64, 0, stream>>>(
            kv_cache.swa_ring, kv_cache.comp_kv, sc.bank, g0_pos, ng, bank_w);

        // Logits [ng, 256, bank_w] = Q_grp [ng, 256, 512] * Bank [ng, bank_w, 512]^T
        // Col-major: [bank_w, 256] = [512, bank_w]^T * [512, 256]
        const int M_grp = kHcaPrefillGroup * kHcaLocalHeads; // 256
        CHECK_CUBLAS(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            bank_w, M_grp, kHcaHeadDim,
            &alpha,
            sc.bank, CUDA_R_16F, kHcaHeadDim, static_cast<long long>(bank_w) * kHcaHeadDim,
            q + static_cast<size_t>(r0) * kHcaLocalHeads * kHcaHeadDim,
            CUDA_R_16F, kHcaHeadDim, static_cast<long long>(M_grp) * kHcaHeadDim,
            &beta,
            sc.logits, CUDA_R_32F, bank_w, static_cast<long long>(M_grp) * bank_w,
            ng, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        dim3 grid_sm(ng, M_grp);
        hca_prefill_softmax_kernel<<<grid_sm, 256, 0, stream>>>(
            sc.logits, attn_sink, sc.probs, g0_pos, ng, bank_w);

        // O_grp [ng, 256, 512] = Probs [ng, 256, bank_w] * Bank [ng, bank_w, 512]
        // Col-major: [512, 256] = [512, bank_w] * [bank_w, 256]
        CHECK_CUBLAS(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            kHcaHeadDim, M_grp, bank_w,
            &alpha,
            sc.bank, CUDA_R_16F, kHcaHeadDim, static_cast<long long>(bank_w) * kHcaHeadDim,
            sc.probs, CUDA_R_16F, bank_w, static_cast<long long>(M_grp) * bank_w,
            &beta,
            o + static_cast<size_t>(r0) * kHcaLocalHeads * kHcaHeadDim,
            CUDA_R_16F, kHcaHeadDim, static_cast<long long>(M_grp) * kHcaHeadDim,
            ng, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Remainder tail (< 32 rows) -> split-K HMMA.884
    const int tail_start = num_groups * kHcaPrefillGroup;
    const int tail_T = T - tail_start;
    if (tail_T > 0) {
        dim3 grid_sp(tail_T, kHcaDecodeSplits);
        hca_decode_splitk_hmma_kernel<<<grid_sp, 128, 0, stream>>>(
            q + static_cast<size_t>(tail_start) * kHcaLocalHeads * kHcaHeadDim,
            kv_cache.swa_ring, kv_cache.comp_kv, d_positions + tail_start,
            sc.part_o, sc.part_lse, tail_T, kHcaDecodeSplits);
        dim3 grid_red(tail_T, kHcaLocalHeads);
        hca_decode_splitk_reduce_kernel<<<grid_red, 256, 0, stream>>>(
            sc.part_o, sc.part_lse, attn_sink,
            o + static_cast<size_t>(tail_start) * kHcaLocalHeads * kHcaHeadDim,
            tail_T, kHcaDecodeSplits);
    }
}

void dspark_draft_attention_forward(const __half* q,
                                    const DraftLayerKvCache& kv,
                                    const __half* block_kv,
                                    const float* attn_sink,
                                    const int32_t* d_ctx_len,
                                    int block_size,
                                    __half* o,
                                    cudaStream_t stream) {
    dspark_draft_attn_hmma_kernel<<<block_size, 128, 0, stream>>>(
        q, kv.swa_ring, nullptr, block_kv, attn_sink, d_ctx_len, block_size, o);
}

void dspark_draft_attention_forward_paged(const __half* q,
                                          const __half* swa_ring_all,
                                          const int32_t* d_slot_id,
                                          const __half* block_kv,
                                          const float* attn_sink,
                                          const int32_t* d_ctx_len,
                                          int block_size,
                                          __half* o,
                                          cudaStream_t stream) {
    dspark_draft_attn_hmma_kernel<<<block_size, 128, 0, stream>>>(
        q, swa_ring_all, d_slot_id, block_kv, attn_sink, d_ctx_len, block_size, o);
}

// ============================================================================
// 8. Multi-Slot 128-Token Paged HCA Kernels + Prefix SWA Snapshot Copy
// ============================================================================
namespace {

__global__ void fused_kv_norm_rope_store_hca_paged_kernel(
    const __half* __restrict__ kv_in,
    const __half* __restrict__ kv_norm_w,
    const float* __restrict__ rope_hca_cs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    __half* __restrict__ swa_ring_all, // [max_slots, ring_slots, 512]
    int T, int kv_in_stride, int ring_slots,
    const int32_t* __restrict__ d_accepted_ptr) {
    const int t = blockIdx.x;
    if (t >= T) return;
    if (d_accepted_ptr != nullptr && t > d_accepted_ptr[0]) return;
    const int slot = d_slot_ids[t];
    if (slot < 0) return;

    const int tid = threadIdx.x; // 0..255
    const __half* src = kv_in + static_cast<size_t>(t) * kv_in_stride;
    int d0 = tid * 2;
    int d1 = d0 + 1;
    float x0 = __half2float(src[d0]);
    float x1 = __half2float(src[d1]);
    float sq = x0 * x0 + x1 * x1;

    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_sum[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(kHcaHeadDim) + kRmsNormEps);
    }
    __syncthreads();
    const float rstd = s_sum[0];

    __half h0 = __float2half_rn(x0 * rstd * __half2float(kv_norm_w[d0]));
    __half h1 = __float2half_rn(x1 * rstd * __half2float(kv_norm_w[d1]));

    const int pos = d_positions[t];
    const int ridx = pos & (ring_slots - 1);
    __half* out = swa_ring_all + (static_cast<size_t>(slot) * ring_slots + ridx) * kHcaHeadDim;

    if (d0 < kHcaQkNopeDim) {
        out[d0] = h0;
        out[d1] = h1;
    } else {
        int pair = (d0 - kHcaQkNopeDim) >> 1;
        const float* f = rope_hca_cs + static_cast<size_t>(pos) * 64;
        float cos_v = f[pair * 2];
        float sin_v = f[pair * 2 + 1];
        float y0 = __half2float(h0);
        float y1 = __half2float(h1);
        out[d0] = __float2half_rn(y0 * cos_v - y1 * sin_v);
        out[d1] = __float2half_rn(y0 * sin_v + y1 * cos_v);
    }
}

__global__ void hca_comp_write_ring_paged_kernel(
    const float* __restrict__ kv_score, // [T, 1024] FP32
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    __half* __restrict__ comp_ring_all, // [max_slots, 256, 1024] FP16
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int slot = d_slot_ids[t];
    if (slot < 0) return;
    const int ridx = d_positions[t] & (kHcaCompRingSlots - 1);
    const float4* src = reinterpret_cast<const float4*>(kv_score + static_cast<size_t>(t) * 1024);
    uint2* dst = reinterpret_cast<uint2*>(
        comp_ring_all + (static_cast<size_t>(slot) * kHcaCompRingSlots + ridx) * 1024);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        float4 v = src[i];
        uint2 u;
        __half2* h = reinterpret_cast<__half2*>(&u);
        h[0] = __floats2half2_rn(v.x, v.y);
        h[1] = __floats2half2_rn(v.z, v.w);
        dst[i] = u;
    }
}

__global__ void hca_comp_reduce_norm_rope_paged_kernel(
    const __half* __restrict__ comp_ring_all, // [max_slots, 256, 1024] FP16
    const float* __restrict__ comp_ape,       // [128, 512]
    const float* __restrict__ comp_norm_w,    // [512]
    const float* __restrict__ rope_hca_cs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ page_table,
    int pt_stride,
    __half* __restrict__ comp_kv_pool,        // [num_pages, 512]
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int slot = d_slot_ids[t];
    if (slot < 0) return;
    const int pos = d_positions[t];
    const int seq = pos + 1;
    if ((seq & 127) != 0) return;

    const int block_id = (seq >> 7) - 1;
    const int phys_page = page_table[static_cast<size_t>(slot) * pt_stride + block_id];
    const int ring_base = (pos - 127) & (kHcaCompRingSlots - 1);
    const __half* slot_ring = comp_ring_all + static_cast<size_t>(slot) * kHcaCompRingSlots * 1024;
    const int tid = threadIdx.x; // 0..255
    const int d0 = tid * 2;
    const int d1 = d0 + 1;

    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    for (int j = 0; j < 128; ++j) {
        const __half* row = slot_ring + static_cast<size_t>(ring_base + j) * 1024;
        const float* ape = comp_ape + j * 512;
        float2 s = __half22float2(*reinterpret_cast<const __half2*>(row + 512 + d0));
        float2 a = *reinterpret_cast<const float2*>(ape + d0);
        mx0 = fmaxf(mx0, s.x + a.x);
        mx1 = fmaxf(mx1, s.y + a.y);
    }

    float es0 = 0.0f, es1 = 0.0f;
    float pv0 = 0.0f, pv1 = 0.0f;
    for (int j = 0; j < 128; ++j) {
        const __half* row = slot_ring + static_cast<size_t>(ring_base + j) * 1024;
        const float* ape = comp_ape + j * 512;
        float2 s = __half22float2(*reinterpret_cast<const __half2*>(row + 512 + d0));
        float2 v = __half22float2(*reinterpret_cast<const __half2*>(row + d0));
        float2 a = *reinterpret_cast<const float2*>(ape + d0);
        float e0 = __expf((s.x + a.x) - mx0);
        float e1 = __expf((s.y + a.y) - mx1);
        es0 += e0; pv0 += e0 * v.x;
        es1 += e1; pv1 += e1 * v.y;
    }
    float v0 = pv0 / es0;
    float v1 = pv1 / es1;

    float sq = v0 * v0 + v1 * v1;
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_sum[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sv += __shfl_down_sync(mask, sv, off);
        if (lane == 0) s_sum[0] = rsqrtf(sv / 512.0f + kRmsNormEps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    v0 *= inv * comp_norm_w[d0];
    v1 *= inv * comp_norm_w[d1];

    __half* dst = comp_kv_pool + static_cast<size_t>(phys_page) * 512;
    if (d0 < kHcaQkNopeDim) {
        dst[d0] = __float2half_rn(v0);
        dst[d1] = __float2half_rn(v1);
    } else {
        int pair = (d0 - kHcaQkNopeDim) >> 1;
        const float* f = rope_hca_cs + static_cast<size_t>(seq - 128) * 64;
        float cos_v = f[pair * 2];
        float sin_v = f[pair * 2 + 1];
        dst[d0] = __float2half_rn(v0 * cos_v - v1 * sin_v);
        dst[d1] = __float2half_rn(v0 * sin_v + v1 * cos_v);
    }
}

__global__ void hca_comp_reduce_direct_paged_kernel(
    const float* __restrict__ kv_score, // [span_len, 1024]
    const float* __restrict__ comp_ape,
    const float* __restrict__ comp_norm_w,
    const float* __restrict__ rope_hca_cs,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ slot_page_table, // page_table[slot_id]
    __half* __restrict__ comp_kv_pool,
    int span_len) {
    const int t = 128 + blockIdx.x;
    if (t >= span_len) return;
    const int pos = d_positions[t];
    const int seq = pos + 1;
    if ((seq & 127) != 0) return;

    const int block_id = (seq >> 7) - 1;
    const int phys_page = slot_page_table[block_id];
    const int base_t = t - 127;
    const int tid = threadIdx.x;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;

    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    for (int j = 0; j < 128; ++j) {
        const float* row = kv_score + static_cast<size_t>(base_t + j) * 1024;
        const float* ape = comp_ape + j * 512;
        float2 s = *reinterpret_cast<const float2*>(row + 512 + d0);
        float2 a = *reinterpret_cast<const float2*>(ape + d0);
        mx0 = fmaxf(mx0, s.x + a.x);
        mx1 = fmaxf(mx1, s.y + a.y);
    }

    float es0 = 0.0f, es1 = 0.0f;
    float pv0 = 0.0f, pv1 = 0.0f;
    for (int j = 0; j < 128; ++j) {
        const float* row = kv_score + static_cast<size_t>(base_t + j) * 1024;
        const float* ape = comp_ape + j * 512;
        float2 s = *reinterpret_cast<const float2*>(row + 512 + d0);
        float2 a = *reinterpret_cast<const float2*>(ape + d0);
        float2 v = *reinterpret_cast<const float2*>(row + d0);
        float e0 = __expf((s.x + a.x) - mx0);
        float e1 = __expf((s.y + a.y) - mx1);
        es0 += e0; pv0 += e0 * v.x;
        es1 += e1; pv1 += e1 * v.y;
    }
    float v0 = pv0 / es0;
    float v1 = pv1 / es1;

    float sq = v0 * v0 + v1 * v1;
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_sum[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sv += __shfl_down_sync(mask, sv, off);
        if (lane == 0) s_sum[0] = rsqrtf(sv / 512.0f + kRmsNormEps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    v0 *= inv * comp_norm_w[d0];
    v1 *= inv * comp_norm_w[d1];

    __half* dst = comp_kv_pool + static_cast<size_t>(phys_page) * 512;
    if (d0 < kHcaQkNopeDim) {
        dst[d0] = __float2half_rn(v0);
        dst[d1] = __float2half_rn(v1);
    } else {
        int pair = (d0 - kHcaQkNopeDim) >> 1;
        const float* f = rope_hca_cs + static_cast<size_t>(seq - 128) * 64;
        float cos_v = f[pair * 2];
        float sin_v = f[pair * 2 + 1];
        dst[d0] = __float2half_rn(v0 * cos_v - v1 * sin_v);
        dst[d1] = __float2half_rn(v0 * sin_v + v1 * cos_v);
    }
}

__global__ void hca_decode_splitk_paged_hmma_kernel(
    const __half* __restrict__ Q,             // [T, 8, 512]
    const __half* __restrict__ swa_ring_all,  // [max_slots, 256, 512]
    const __half* __restrict__ comp_kv_pool,  // [num_pages, 512]
    const int32_t* __restrict__ page_table,   // [max_slots, pt_stride]
    int pt_stride,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    float* __restrict__ part_o,               // [T, splits, 8, 512]
    float* __restrict__ part_lse,             // [T, splits, 8]
    int T, int splits) {
    const int t = blockIdx.x;
    const int sp = blockIdx.y;
    if (t >= T) return;

    const int tid = threadIdx.x;
    const int slot = d_slot_ids[t];
    if (slot < 0) {
        if (tid < 8) part_lse[(t * splits + sp) * 8 + tid] = -FLT_MAX;
        return;
    }

    const int pos = d_positions[t];
    const int seq = pos + 1;
    const int n_swa = (seq < kSwaWindow) ? seq : kSwaWindow;
    const int swa_start_pos = seq - n_swa;
    const int n_comp = seq >> 7;
    const int total_keys = n_swa + n_comp;
    const int total_tiles = (total_keys + kHcaKvTile - 1) / kHcaKvTile;
    const int tiles_per_sp = (total_tiles + splits - 1) / splits;
    const int tile_beg = sp * tiles_per_sp;
    const int tile_end = min(tile_beg + tiles_per_sp, total_tiles);

    if (tile_beg >= tile_end) {
        if (tid < 8) part_lse[(t * splits + sp) * 8 + tid] = -FLT_MAX;
        return;
    }

    const __half* slot_swa = swa_ring_all + static_cast<size_t>(slot) * kSlotHcaSwaRingSlots * 512;
    const int32_t* slot_pt = page_table + static_cast<size_t>(slot) * pt_stride;

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int p = lane & 1;
    const int q_bit = (lane >> 1) & 1;
    const int h_bit = (lane >> 4) & 1;

    __shared__ __half sQ[8][520];
    __shared__ __half sK[kHcaKvTile][520];
    __shared__ float  sScore[4][8][kHcaKvTile];
    __shared__ __half sP[8][kHcaKvTile];
    __shared__ float  sRescale[8];
    __shared__ float  sMax[8];
    __shared__ float  sDenom[8];

    const uint4* q_src = reinterpret_cast<const uint4*>(Q + static_cast<size_t>(t) * 8 * 512);
    for (int i = tid; i < 512; i += 128) {
        *reinterpret_cast<uint4*>(&sQ[i >> 6][(i & 63) * 8]) = q_src[i];
    }
    if (tid < 8) {
        sMax[tid] = -FLT_MAX;
        sDenom[tid] = 0.0f;
    }
    __syncthreads();

    float acc[4][8];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[dt][i] = 0.0f;

    for (int tile = tile_beg; tile < tile_end; ++tile) {
        const int k_base = tile * kHcaKvTile;
        const int valid_k = min(kHcaKvTile, total_keys - k_base);

        for (int idx = tid; idx < kHcaKvTile * 64; idx += 128) {
            int j = idx >> 6;
            int c8 = (idx & 63) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j < valid_k) {
                int gk = k_base + j;
                const __half* src_k;
                if (gk < n_swa) {
                    src_k = slot_swa + static_cast<size_t>((swa_start_pos + gk) & (kSlotHcaSwaRingSlots - 1)) * 512;
                } else {
                    int phys_page = __ldg(slot_pt + (gk - n_swa));
                    src_k = comp_kv_pool + static_cast<size_t>(phys_page) * 512;
                }
                v = __ldg(reinterpret_cast<const uint4*>(src_k + c8));
            }
            *reinterpret_cast<uint4*>(&sK[j][c8]) = v;
        }
        __syncthreads();

        float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
        const int k_row = grp * 8 + r8;
        for (int d = wid * 128; d < (wid + 1) * 128; d += 8) {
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

        unsigned mask = 0xffffffffu;
#pragma unroll
        for (int hh_off = 0; hh_off < 2; ++hh_off) {
            int hh = wid * 2 + hh_off;
            float sc = (lane < valid_k)
                ? (sScore[0][hh][lane] + sScore[1][hh][lane] +
                   sScore[2][hh][lane] + sScore[3][hh][lane]) * kHcaSoftmaxScale
                : -FLT_MAX;
            float tmax = sc;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(mask, tmax, off));
            float old_m = sMax[hh];
            float new_m = fmaxf(old_m, tmax);
            float rsc = (old_m == -FLT_MAX) ? 0.0f : expf(old_m - new_m);
            float pr = (lane < valid_k) ? expf(sc - new_m) : 0.0f;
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

        const float r_m0 = sRescale[h0 + 0], r_m1 = sRescale[h0 + 1];
        const float r_m4 = sRescale[h0 + 4], r_m5 = sRescale[h0 + 5];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt][0] *= r_m0; acc[dt][1] *= r_m1;
            acc[dt][2] *= r_m0; acc[dt][3] *= r_m1;
            acc[dt][4] *= r_m4; acc[dt][5] *= r_m5;
            acc[dt][6] *= r_m4; acc[dt][7] *= r_m5;
        }

#pragma unroll
        for (int kk = 0; kk < kHcaKvTile; kk += 4) {
            uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sP[r8][kk + 0]);
            uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sP[r8][kk + 2]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                int d_col = wid * 128 + dt * 32 + grp * 8 + r8;
                __half2 vh0 = __halves2half2(sK[kk + 0][d_col], sK[kk + 1][d_col]);
                __half2 vh1 = __halves2half2(sK[kk + 2][d_col], sK[kk + 3][d_col]);
                uint32_t a0, a1;
                memcpy(&a0, &vh0, 4); memcpy(&a1, &vh1, 4);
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
}

__global__ void hca_build_prefill_bank_paged_kernel(
    const __half* __restrict__ slot_swa,        // [256, 512] (trailing prior-chunk / snapshot KV)
    const __half* __restrict__ span_prefill_kv, // [span_len, 512] (contiguous current-span KV, never wraps!)
    const __half* __restrict__ comp_kv_pool,    // [num_pages, 512]
    const int32_t* __restrict__ slot_pt,        // [pt_stride]
    __half* __restrict__ bank,                  // [ng, bank_w, 512]
    int span_pos0, int g0_pos, int ng, int bank_w) {
    const int grp = blockIdx.x;
    const int col = blockIdx.y;
    if (grp >= ng || col >= bank_w) return;

    const int first_pos = g0_pos + grp * kHcaPrefillGroup;
    const int last_pos  = first_pos + kHcaPrefillGroup - 1;
    const __half* src = nullptr;
    if (col < kHcaSwaBankW) {
        int pos_u = (first_pos - (kSwaWindow - 1)) + col;
        if (pos_u >= 0 && pos_u <= last_pos) {
            if (span_prefill_kv != nullptr && pos_u >= span_pos0) {
                src = span_prefill_kv + static_cast<size_t>(pos_u - span_pos0) * 512;
            } else {
                src = slot_swa + static_cast<size_t>(pos_u & (kSlotHcaSwaRingSlots - 1)) * 512;
            }
        }
    } else {
        int blk = col - kHcaSwaBankW;
        int max_blks = (last_pos + 1) >> 7;
        if (blk < max_blks) {
            int phys_page = __ldg(slot_pt + blk);
            src = comp_kv_pool + static_cast<size_t>(phys_page) * 512;
        }
    }

    uint4* dst = reinterpret_cast<uint4*>(
        bank + (static_cast<size_t>(grp) * bank_w + col) * 512);
    if (src != nullptr) {
        const uint4* s = reinterpret_cast<const uint4*>(src);
        for (int i = threadIdx.x; i < 64; i += blockDim.x) dst[i] = __ldg(s + i);
    } else {
        uint4 zero = make_uint4(0, 0, 0, 0);
        for (int i = threadIdx.x; i < 64; i += blockDim.x) dst[i] = zero;
    }
}

__global__ void hca_commit_span_tail_to_swa_ring_kernel(
    const __half* __restrict__ span_prefill_kv, // [span_len, 512]
    __half* __restrict__ slot_swa,              // [kSlotHcaSwaRingSlots (256), 512]
    int span_pos0, int tail_off, int tail_n) {
    const int b = blockIdx.x; // 0 .. tail_n - 1 (<= 256 -> unique pos & 255, zero race!)
    if (b >= tail_n) return;
    const int idx = tail_off + b;
    const int pos = span_pos0 + idx;
    const int ridx = pos & (kSlotHcaSwaRingSlots - 1);
    const uint4* src = reinterpret_cast<const uint4*>(span_prefill_kv + static_cast<size_t>(idx) * 512);
    uint4* dst = reinterpret_cast<uint4*>(slot_swa + static_cast<size_t>(ridx) * 512);
    const int c = threadIdx.x; // 0..63 (64 uint4 = 512 FP16 exact!)
    dst[c] = __ldg(src + c);
}

struct HcaRingPtrPack {
    __half* ptr[kNumHcaLayers];
};
struct DraftRingPtrPack {
    __half* ptr[kDsparkNumStages];
};

template <bool Save>
__global__ void hca_prefix_snapshot_kernel(
    HcaRingPtrPack rings,
    __half* __restrict__ snap_base, // [kNumHcaLayers, 128, 512]
    int slot_id, int ring_base_off) {
    const int hi = blockIdx.x; // 0..36
    const int j  = blockIdx.y; // 0..127
    const int c  = threadIdx.x; // 0..63 (64 uint4 = 512 FP16 exact!)
    __half* ring_row = rings.ptr[hi] + (static_cast<size_t>(slot_id) * kSlotHcaSwaRingSlots + ring_base_off + j) * 512;
    __half* snap_row = snap_base + (static_cast<size_t>(hi) * kSwaWindow + j) * 512;
    if constexpr (Save) {
        reinterpret_cast<uint4*>(snap_row)[c] = reinterpret_cast<const uint4*>(ring_row)[c];
    } else {
        reinterpret_cast<uint4*>(ring_row)[c] = reinterpret_cast<const uint4*>(snap_row)[c];
    }
}

template <bool Save>
__global__ void draft_prefix_snapshot_kernel(
    DraftRingPtrPack rings,
    __half* __restrict__ snap_base, // [kDsparkNumStages, 128, 512]
    int slot_id, int ring_base_off) {
    const int s = blockIdx.x; // 0..2
    const int j = blockIdx.y; // 0..127
    const int c = threadIdx.x; // 0..63
    __half* ring_row = rings.ptr[s] + (static_cast<size_t>(slot_id) * kDraftSwaRingSlots + ring_base_off + j) * 512;
    __half* snap_row = snap_base + (static_cast<size_t>(s) * kSwaWindow + j) * 512;
    if constexpr (Save) {
        reinterpret_cast<uint4*>(snap_row)[c] = reinterpret_cast<const uint4*>(ring_row)[c];
    } else {
        reinterpret_cast<uint4*>(ring_row)[c] = reinterpret_cast<const uint4*>(snap_row)[c];
    }
}

} // namespace

void fused_kv_norm_rope_store_hca_paged(const __half* kv_in,
                                        const __half* kv_norm_w,
                                        const float* rope_hca_cs,
                                        const int32_t* d_slot_ids,
                                        const int32_t* d_positions,
                                        __half* swa_ring_all,
                                        int T, int kv_in_stride, int ring_slots,
                                        cudaStream_t stream,
                                        const int32_t* d_accepted_ptr) {
    if (T <= 0) return;
    fused_kv_norm_rope_store_hca_paged_kernel<<<T, 256, 0, stream>>>(
        kv_in, kv_norm_w, rope_hca_cs, d_slot_ids, d_positions,
        swa_ring_all, T, kv_in_stride, ring_slots, d_accepted_ptr);
}

void hca_c128_compress_and_store_paged(const float* kv_score,
                                       const float* comp_ape,
                                       const float* comp_norm_w,
                                       const float* rope_hca_cs,
                                       const int32_t* d_slot_ids,
                                       const int32_t* d_positions,
                                       const HcaPagedKv& kv,
                                       int T,
                                       const PrefillSeqSpan* spans, int num_spans,
                                       cudaStream_t stream) {
    if (T <= 0) return;
    if (spans == nullptr || num_spans <= 0 || T <= kCompressRatio) {
        // Batched decode (arbitrary slots, CUDA-Graph safe!) or small chunk <= 128
        hca_comp_write_ring_paged_kernel<<<T, 256, 0, stream>>>(
            kv_score, d_slot_ids, d_positions, kv.comp_ring, T);
        hca_comp_reduce_norm_rope_paged_kernel<<<T, 256, 0, stream>>>(
            kv.comp_ring, comp_ape, comp_norm_w, rope_hca_cs,
            d_slot_ids, d_positions, kv.page_table, kv.pt_stride, kv.comp_kv, T);
        return;
    }

    // Packed multi-sequence prefill: process each sequence span cleanly (handles >128 parallel direct reduce!)
    for (int si = 0; si < num_spans; ++si) {
        const auto& sp = spans[si];
        if (sp.len <= 0) continue;
        const float* sp_kv = kv_score + static_cast<size_t>(sp.tok_off) * 1024;
        const int32_t* sp_slots = d_slot_ids + sp.tok_off;
        const int32_t* sp_pos = d_positions + sp.tok_off;
        if (sp.len <= kCompressRatio) {
            hca_comp_write_ring_paged_kernel<<<sp.len, 256, 0, stream>>>(
                sp_kv, sp_slots, sp_pos, kv.comp_ring, sp.len);
            hca_comp_reduce_norm_rope_paged_kernel<<<sp.len, 256, 0, stream>>>(
                kv.comp_ring, comp_ape, comp_norm_w, rope_hca_cs,
                sp_slots, sp_pos, kv.page_table, kv.pt_stride, kv.comp_kv, sp.len);
        } else {
            // 1. First 128 tokens through ring (combines with any prior partial block)
            hca_comp_write_ring_paged_kernel<<<kCompressRatio, 256, 0, stream>>>(
                sp_kv, sp_slots, sp_pos, kv.comp_ring, kCompressRatio);
            hca_comp_reduce_norm_rope_paged_kernel<<<kCompressRatio, 256, 0, stream>>>(
                kv.comp_ring, comp_ape, comp_norm_w, rope_hca_cs,
                sp_slots, sp_pos, kv.page_table, kv.pt_stride, kv.comp_kv, kCompressRatio);
            // 2. All remaining full 128-token blocks in parallel directly from FP32 kv_score!
            hca_comp_reduce_direct_paged_kernel<<<sp.len - kCompressRatio, 256, 0, stream>>>(
                sp_kv, comp_ape, comp_norm_w, rope_hca_cs,
                sp_pos, kv.page_table + static_cast<size_t>(sp.slot_id) * kv.pt_stride,
                kv.comp_kv, sp.len);
            // 3. Persist trailing <=128 tokens into ring for next chunk/decode
            const int tail_n = std::min(kCompressRatio, sp.len - kCompressRatio);
            const int tail_off = sp.len - tail_n;
            hca_comp_write_ring_paged_kernel<<<tail_n, 256, 0, stream>>>(
                sp_kv + static_cast<size_t>(tail_off) * 1024,
                sp_slots + tail_off, sp_pos + tail_off, kv.comp_ring, tail_n);
        }
    }
}

void hca_c128_write_ring_only_paged(const float* kv_score,
                                    const int32_t* d_slot_ids,
                                    const int32_t* d_positions,
                                    const HcaPagedKv& kv,
                                    int T,
                                    cudaStream_t stream) {
    if (T <= 0) return;
    hca_comp_write_ring_paged_kernel<<<T, 256, 0, stream>>>(
        kv_score, d_slot_ids, d_positions, kv.comp_ring, T);
}

void hca_attention_forward_paged(const __half* q,
                                 const HcaPagedKv& kv,
                                 const float* attn_sink,
                                 const int32_t* d_slot_ids,
                                 const int32_t* d_positions,
                                 int T,
                                 const PrefillSeqSpan* spans, int num_spans,
                                 __half* o,
                                 HcaScratch& sc,
                                 cublasHandle_t cublas,
                                 cudaStream_t stream) {
    if (T <= 0) return;

    auto run_splitk = [&](const __half* q_ptr, const int32_t* sl_ptr, const int32_t* pos_ptr, __half* o_ptr, int n) {
        if (n <= 0) return;
        // Adaptive splits keeps T * splits <= 256 (fits existing 8 MB part_o!) & saturates 80 SMs!
        const int splits = (n <= 16) ? 16 : ((n <= 32) ? 8 : 4);
        dim3 grid_sp(n, splits);
        hca_decode_splitk_paged_hmma_kernel<<<grid_sp, 128, 0, stream>>>(
            q_ptr, kv.swa_ring, kv.comp_kv, kv.page_table, kv.pt_stride,
            sl_ptr, pos_ptr, sc.part_o, sc.part_lse, n, splits);
        dim3 grid_red(n, kHcaLocalHeads);
        hca_decode_splitk_reduce_kernel<<<grid_red, 256, 0, stream>>>(
            sc.part_o, sc.part_lse, attn_sink, o_ptr, n, splits);
    };

    // Batched decode / CUDA Graph path (arbitrary per-token slots!)
    if (spans == nullptr || num_spans <= 0) {
        run_splitk(q, d_slot_ids, d_positions, o, T);
        return;
    }

    // Packed multi-sequence prefill: Grouped-32 cuBLAS per span (>= 32 tok) + SWA tail commit + split-K tail!
    const float alpha = 1.0f, beta = 0.0f;
    for (int si = 0; si < num_spans; ++si) {
        const auto& sp = spans[si];
        if (sp.len <= 0) continue;
        const __half* q_sp = q + static_cast<size_t>(sp.tok_off) * kHcaLocalHeads * kHcaHeadDim;
        __half*       o_sp = o + static_cast<size_t>(sp.tok_off) * kHcaLocalHeads * kHcaHeadDim;
        const int32_t* sl_sp  = d_slot_ids + sp.tok_off;
        const int32_t* pos_sp = d_positions + sp.tok_off;

        __half* slot_swa = kv.swa_ring + static_cast<size_t>(sp.slot_id) * kSlotHcaSwaRingSlots * 512;
        const __half* span_kv = (sc.prefill_kv != nullptr)
            ? (sc.prefill_kv + static_cast<size_t>(sp.tok_off) * kHcaHeadDim)
            : nullptr;

        auto commit_span_tail = [&]() {
            if (span_kv == nullptr) return;
            const int tail_n = std::min(kSlotHcaSwaRingSlots, sp.len);
            const int tail_off = sp.len - tail_n;
            hca_commit_span_tail_to_swa_ring_kernel<<<tail_n, 64, 0, stream>>>(
                span_kv, slot_swa, sp.pos0, tail_off, tail_n);
        };

        if (sp.len < kHcaPrefillGroup) {
            commit_span_tail();
            run_splitk(q_sp, sl_sp, pos_sp, o_sp, sp.len);
            continue;
        }

        const int32_t* slot_pt = kv.page_table + static_cast<size_t>(sp.slot_id) * kv.pt_stride;

        const int num_groups = sp.len / kHcaPrefillGroup;
        const int last_grp_end_pos = sp.pos0 + num_groups * kHcaPrefillGroup - 1;
        const int max_comp = (last_grp_end_pos + 1) >> 7;
        const int comp_bank_w = ((max_comp + 15) / 16) * 16;
        const int bank_w = kHcaSwaBankW + comp_bank_w;

        const size_t bank_per_g   = static_cast<size_t>(bank_w) * kHcaHeadDim * sizeof(__half);
        const size_t logits_per_g = static_cast<size_t>(kHcaPrefillGroup * kHcaLocalHeads) * bank_w * sizeof(float);
        const size_t probs_per_g  = static_cast<size_t>(kHcaPrefillGroup * kHcaLocalHeads) * bank_w * sizeof(__half);
        int chunk_groups = std::min({
            num_groups,
            std::max(1, static_cast<int>(sc.bank_cap_bytes / bank_per_g)),
            std::max(1, static_cast<int>(sc.logits_cap_bytes / logits_per_g)),
            std::max(1, static_cast<int>(sc.probs_cap_bytes / probs_per_g)),
        });

        for (int g0 = 0; g0 < num_groups; g0 += chunk_groups) {
            const int ng = std::min(chunk_groups, num_groups - g0);
            const int r0 = g0 * kHcaPrefillGroup;
            const int g0_pos = sp.pos0 + r0;

            dim3 grid_bank(ng, bank_w);
            hca_build_prefill_bank_paged_kernel<<<grid_bank, 64, 0, stream>>>(
                slot_swa, span_kv, kv.comp_kv, slot_pt, sc.bank, sp.pos0, g0_pos, ng, bank_w);

            const int M_grp = kHcaPrefillGroup * kHcaLocalHeads; // 256
            CHECK_CUBLAS(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                bank_w, M_grp, kHcaHeadDim,
                &alpha,
                sc.bank, CUDA_R_16F, kHcaHeadDim, static_cast<long long>(bank_w) * kHcaHeadDim,
                q_sp + static_cast<size_t>(r0) * kHcaLocalHeads * kHcaHeadDim,
                CUDA_R_16F, kHcaHeadDim, static_cast<long long>(M_grp) * kHcaHeadDim,
                &beta,
                sc.logits, CUDA_R_32F, bank_w, static_cast<long long>(M_grp) * bank_w,
                ng, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            dim3 grid_sm(ng, M_grp);
            hca_prefill_softmax_kernel<<<grid_sm, 256, 0, stream>>>(
                sc.logits, attn_sink, sc.probs, g0_pos, ng, bank_w);

            CHECK_CUBLAS(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                kHcaHeadDim, M_grp, bank_w,
                &alpha,
                sc.bank, CUDA_R_16F, kHcaHeadDim, static_cast<long long>(bank_w) * kHcaHeadDim,
                sc.probs, CUDA_R_16F, bank_w, static_cast<long long>(M_grp) * bank_w,
                &beta,
                o_sp + static_cast<size_t>(r0) * kHcaLocalHeads * kHcaHeadDim,
                CUDA_R_16F, kHcaHeadDim, static_cast<long long>(M_grp) * kHcaHeadDim,
                ng, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }

        // Persist trailing <= 256 span tokens into slot_swa BEFORE split-K tail / next chunk / snapshot!
        commit_span_tail();

        const int tail_start = num_groups * kHcaPrefillGroup;
        const int tail_T = sp.len - tail_start;
        if (tail_T > 0) {
            run_splitk(q_sp + static_cast<size_t>(tail_start) * kHcaLocalHeads * kHcaHeadDim,
                       sl_sp + tail_start, pos_sp + tail_start,
                       o_sp + static_cast<size_t>(tail_start) * kHcaLocalHeads * kHcaHeadDim,
                       tail_T);
        }
    }
}

void kv_save_prefix_snapshot(__half* const hca_swa_rings[kNumHcaLayers],
                             __half* const draft_swa_rings[kDsparkNumStages],
                             __half* prefix_hca_snap,
                             __half* prefix_draft_snap,
                             int slot_id, int snap_id, int end_pos_exclusive,
                             bool save_draft, cudaStream_t stream) {
    if (slot_id < 0 || snap_id < 0 || end_pos_exclusive < kSwaWindow) return;
    // end_pos_exclusive is a multiple of 128 => (end_pos - 128) & 255 is 0 or 128 (100% contiguous!)
    const int ring_base = (end_pos_exclusive - kSwaWindow) & (kSlotHcaSwaRingSlots - 1);
    HcaRingPtrPack hp{};
    for (int i = 0; i < kNumHcaLayers; ++i) hp.ptr[i] = hca_swa_rings[i];
    __half* h_snap = prefix_hca_snap + static_cast<size_t>(snap_id) * kNumHcaLayers * kSwaWindow * kHcaHeadDim;
    hca_prefix_snapshot_kernel<true><<<dim3(kNumHcaLayers, kSwaWindow), 64, 0, stream>>>(
        hp, h_snap, slot_id, ring_base);

    if (save_draft && slot_id < kDsparkMaxSlots && draft_swa_rings != nullptr && prefix_draft_snap != nullptr) {
        DraftRingPtrPack dp{};
        for (int s = 0; s < kDsparkNumStages; ++s) dp.ptr[s] = draft_swa_rings[s];
        __half* d_snap = prefix_draft_snap + static_cast<size_t>(snap_id) * kDsparkNumStages * kSwaWindow * kHcaHeadDim;
        const int dring_base = (end_pos_exclusive - kSwaWindow) & (kDraftSwaRingSlots - 1);
        draft_prefix_snapshot_kernel<true><<<dim3(kDsparkNumStages, kSwaWindow), 64, 0, stream>>>(
            dp, d_snap, slot_id, dring_base);
    }
}

void kv_restore_prefix_snapshot(__half* const hca_swa_rings[kNumHcaLayers],
                                __half* const draft_swa_rings[kDsparkNumStages],
                                const __half* prefix_hca_snap,
                                const __half* prefix_draft_snap,
                                int slot_id, int snap_id, int end_pos_exclusive,
                                bool restore_draft, cudaStream_t stream) {
    if (slot_id < 0 || snap_id < 0 || end_pos_exclusive < kSwaWindow) return;
    const int ring_base = (end_pos_exclusive - kSwaWindow) & (kSlotHcaSwaRingSlots - 1);
    HcaRingPtrPack hp{};
    for (int i = 0; i < kNumHcaLayers; ++i) hp.ptr[i] = hca_swa_rings[i];
    __half* h_snap = const_cast<__half*>(
        prefix_hca_snap + static_cast<size_t>(snap_id) * kNumHcaLayers * kSwaWindow * kHcaHeadDim);
    hca_prefix_snapshot_kernel<false><<<dim3(kNumHcaLayers, kSwaWindow), 64, 0, stream>>>(
        hp, h_snap, slot_id, ring_base);

    if (restore_draft && slot_id < kDsparkMaxSlots && draft_swa_rings != nullptr && prefix_draft_snap != nullptr) {
        DraftRingPtrPack dp{};
        for (int s = 0; s < kDsparkNumStages; ++s) dp.ptr[s] = draft_swa_rings[s];
        __half* d_snap = const_cast<__half*>(
            prefix_draft_snap + static_cast<size_t>(snap_id) * kDsparkNumStages * kSwaWindow * kHcaHeadDim);
        const int dring_base = (end_pos_exclusive - kSwaWindow) & (kDraftSwaRingSlots - 1);
        draft_prefix_snapshot_kernel<false><<<dim3(kDsparkNumStages, kSwaWindow), 64, 0, stream>>>(
            dp, d_snap, slot_id, dring_base);
    }
}

} // namespace ernie55
