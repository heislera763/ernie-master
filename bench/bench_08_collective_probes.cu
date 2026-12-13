#include "comm/collectives.cuh"
#include "common/config.h"
#include "common/cuda_utils.h"
#include "kernels/hca_attn.cuh"
#include "kernels/mhc_norm_act.cuh"
#include "runtime/runtime.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace ernie55;

namespace {

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ bool ep_ok(uint32_t obs, uint32_t tgt) {
    return static_cast<int32_t>(obs - tgt) >= 0;
}

struct P2pQuadBufs {
    void* ptr[kQuadSize];
};

// ============================================================================
// PROBE 1: FUSED DIMENSION-PARTITIONED VHA-AR8-INVROPE (1 kernel replaces 4!)
//   - Cuts intra-quad NVLink2 traffic 2x (48 KB vs 96 KB per phase!)
//   - Zero vha_lat HBM buffer, zero Phase-1 stage0 copy, exact FP32 intra-quad sum!
//   - WireMode: 0 = FP16 (exact 32 KB/GPU), 1 = Block-Scaled INT8 (16.5 KB/GPU, 1.94x smaller!)
// ============================================================================
template <int D, int WIRE_MODE, bool DO_INV_ROPE>
__global__ void vha_fused_dual_quad_kernel(
    P2pQuadBufs o_peers,            // [T, 8, D] FP16 per intra-quad peer (already P2P!)
    const float* __restrict__ U_q,  // [32, 16] FP32 (full quad's U!)
    const float* __restrict__ V_q,  // [32, 16] FP32 (full quad's V!)
    const float* __restrict__ rope_cs,
    const int32_t* __restrict__ d_positions,
    int T,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0, void* h_remote_outbox1,
    void* h_local_inbox0,   void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ blk_epoch,
    uint32_t* __restrict__ xquad_epoch) {
    // Grid: T blocks (1 CTA per token, up to 8 CTAs — 8 CTAs matches M=8 exact!)
    // Block: 128 threads for D=512 (D/4 = 128 dims -> 1 dim/thread!) or 64 threads for D=256 (D/4 = 64 dims!)
    constexpr int D_Q = D / kQuadSize; // 128 (HCA) or 64 (MLA)
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0 .. D_Q - 1
    if (t >= T) return;

    __shared__ uint32_t s_tgt, s_xqt;
    __shared__ float sU[32][16];
    __shared__ float sV[32][16];
    if (tid == 0) {
        s_tgt = blk_epoch[t] + 1u;
        s_xqt = xquad_epoch[t] + 1u;
    }
    for (int i = tid; i < 32 * 16; i += blockDim.x) {
        sU[i >> 4][i & 15] = U_q[i];
        sV[i >> 4][i & 15] = V_q[i];
    }
    // Entry barrier: ensure all 4 quad peers finished writing o_peers before P2P pull!
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys(peers.flag0[qrank] + t, blk_epoch[t] + 1u);
    }
    __syncthreads();
    const uint32_t target = s_tgt;
    const uint32_t xq_target = s_xqt;
    const int slot = int(target & 1u);
    const int xq_slot = int(xq_target & 1u);

    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + t;
        while (!ep_ok(ld_acq_sys(pf), target)) {}
    }
    __syncthreads();

    // Phase 1+2 FUSED: Pull 32 heads x 1 dim (my quarter d = qrank*D_Q + tid) from 4 quad peers!
    // Remote NVLink pull = 3 peers x 8 heads x D_Q x 2B = 48 KB (HALF of 96 KB!)
    const int d_my = qrank * D_Q + tid;
    float h_in[32];
#pragma unroll
    for (int p = 0; p < kQuadSize; ++p) {
        const __half* po = reinterpret_cast<const __half*>(o_peers.ptr[p]) + size_t(t) * 8 * D + d_my;
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            h_in[p * 8 + hh] = __half2float(__ldg(po + hh * D));
        }
    }

    // Compute 16 VHA latent channels for dim d_my in EXACT FP32 registers!
    float lat[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            acc = fmaf(sU[h][r], h_in[h], acc);
        }
        lat[r] = acc;
    }

    // Cross-quad POSTED PCIe write of my quarter's 16 channels x D_Q dims!
    if constexpr (WIRE_MODE == 0) {
        // Exact FP16 wire: [T, 16, D_Q] FP16 -> 32 KB/GPU for HCA (T=8)
        __half* r_out = reinterpret_cast<__half*>(xq_slot == 0 ? h_remote_outbox0 : h_remote_outbox1)
                        + size_t(t) * 16 * D_Q;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            r_out[r * D_Q + tid] = __float2half_rn(lat[r]);
        }
    } else {
        // Paper 2 Sec 6: Block-Scaled INT8 per (t, r) over D_Q dims!
        // Layout per (t, r): D_Q int8s + 1 float scale (aligned to 16B: D_Q + 16 bytes -> 144B vs 256B = 1.78x!)
        // Wait: pack scales at end of token [16 floats = 64B] + [16 * D_Q int8s] -> 16*128 + 64 = 2112B/tok (16.9 KB vs 32 KB = 1.90x!)
        constexpr size_t kTokBytes = 16 * D_Q + 64;
        uint8_t* r_base = reinterpret_cast<uint8_t*>(xq_slot == 0 ? h_remote_outbox0 : h_remote_outbox1)
                          + size_t(t) * kTokBytes;
        int8_t* r_q = reinterpret_cast<int8_t*>(r_base);
        float*  r_s = reinterpret_cast<float*>(r_base + 16 * D_Q);
        __shared__ float s_mx[4];
        const int warp = tid >> 5;
        const int lane = tid & 31;
        constexpr int nwarps = D_Q >> 5;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            float am = fabsf(lat[r]);
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
            if (lane == 0) s_mx[warp] = am;
            __syncthreads();
            float gmx = s_mx[0];
#pragma unroll
            for (int w = 1; w < nwarps; ++w) gmx = fmaxf(gmx, s_mx[w]);
            float sc = (gmx > 1e-8f) ? (gmx / 127.0f) : 1.0f;
            float inv = (gmx > 1e-8f) ? (127.0f / gmx) : 0.0f;
            int qv = __float2int_rn(lat[r] * inv);
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            r_q[r * D_Q + tid] = static_cast<int8_t>(qv);
            if (tid == 0) r_s[r] = sc;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys(h_remote_flag + t, xq_target);
        // Wait for cross-quad peer's POSTED write into my LOCAL NUMA host inbox!
        while (!ep_ok(ld_acq_sys(h_local_flag + t), xq_target)) {}
    }
    __syncthreads();

    // Phase 3: Add cross-quad peer's contribution in EXACT FP32 registers!
    if constexpr (WIRE_MODE == 0) {
        const __half* l_in = reinterpret_cast<const __half*>(xq_slot == 0 ? h_local_inbox0 : h_local_inbox1)
                             + size_t(t) * 16 * D_Q;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            lat[r] = __half2float(__float2half_rn(lat[r])) + __half2float(l_in[r * D_Q + tid]);
        }
    } else {
        constexpr size_t kTokBytes = 16 * D_Q + 64;
        const uint8_t* l_base = reinterpret_cast<const uint8_t*>(xq_slot == 0 ? h_local_inbox0 : h_local_inbox1)
                                + size_t(t) * kTokBytes;
        const int8_t* l_q = reinterpret_cast<const int8_t*>(l_base);
        const float*  l_s = reinterpret_cast<const float*>(l_base + 16 * D_Q);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            lat[r] += static_cast<float>(l_q[r * D_Q + tid]) * l_s[r];
        }
    }

    // Immediately project V_quad[32, 16] @ lat[16] -> store delta [4 peers, 8 heads, D_Q] into my_stage1!
    // Each peer p only pulls its OWN 8 heads x D_Q (16 KB/peer = 48 KB total, 2x LESS than 96 KB!)
    __half* my_s1 = reinterpret_cast<__half*>(peers.stage1[slot][qrank]) + size_t(t) * 32 * D_Q;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        float acc = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            acc = fmaf(sV[h][r], lat[r], acc);
        }
        my_s1[h * D_Q + tid] = __float2half_rn(acc);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys(peers.flag1[qrank] + t, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag1[tid] + t;
        while (!ep_ok(ld_acq_sys(pf), target)) {}
    }
    __syncthreads();

    // Phase 4: Pull my 8 heads across all 4 dim-quarters, add to my local o[t, 0..7, d], apply inv_rope if HCA!
    __half* my_o = reinterpret_cast<__half*>(o_peers.ptr[qrank]) + size_t(t) * 8 * D;
    const int pos = DO_INV_ROPE ? d_positions[t] : 0;
    const float* rcs = DO_INV_ROPE ? (rope_cs + size_t(pos) * 64) : nullptr;

#pragma unroll
    for (int q = 0; q < kQuadSize; ++q) {
        const __half* sq = reinterpret_cast<const __half*>(peers.stage1[slot][q])
                           + (size_t(t) * 32 + qrank * 8) * D_Q;
        const int d = q * D_Q + tid;
        if constexpr (DO_INV_ROPE) {
            // Note: for HCA D=512, D_Q=128, dims [448..511] live ENTIRELY inside quarter q == 3 (tid >= 64)!
            if (q < 3 || tid < 64) {
#pragma unroll
                for (int hh = 0; hh < 8; ++hh) {
                    float v = __half2float(my_o[hh * D + d]) + __half2float(__ldg(sq + hh * D_Q + tid));
                    my_o[hh * D + d] = __float2half_rn(v);
                }
            } else {
                // q == 3 && tid in [64..127] -> dims [448..511], pairs are (even, odd) via warp shuffle XOR 1!
                const int pair = (tid - 64) >> 1; // 0..31
                const float c = rcs[pair * 2];
                const float s = rcs[pair * 2 + 1];
                const bool is_odd = (tid & 1) != 0;
#pragma unroll
                for (int hh = 0; hh < 8; ++hh) {
                    float v = __half2float(__float2half_rn(__half2float(my_o[hh * D + d]) + __half2float(__ldg(sq + hh * D_Q + tid))));
                    float partner = __shfl_xor_sync(0xffffffffu, v, 1);
                    float outv = is_odd ? (v * c - partner * s) : (v * c + partner * s);
                    my_o[hh * D + d] = __float2half_rn(outv);
                }
            }
        } else {
#pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
                float v = __half2float(my_o[hh * D + d]) + __half2float(__ldg(sq + hh * D_Q + tid));
                my_o[hh * D + d] = __float2half_rn(v);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        blk_epoch[t] = target;
        xquad_epoch[t] = xq_target;
    }
}

// ============================================================================
// PROBE 2: FUSED ROUTED_F32 DIRECT-P2P DUAL-QUAD REDUCE + 32-BYTE SCALAR RMSNORM!
//   Replaces: f32_to_fp16 + AR8(routed 32KB) + rmsnorm_slice_quad!
//   - Zero f32_to_fp16 cast, zero stage0 copy, exact FP32 accumulation!
//   - Phase 4 transfers ONLY 1 float/token (32 bytes!) instead of 32 KB (1,024x less!)
// ============================================================================
template <bool WIRE_FP32>
__global__ void routed_f32_dual_quad_rmsnorm_slice_kernel(
    P2pQuadBufs routed_f32_peers,       // [T, 2048] FP32 per quad peer (directly from moe_decode_w2_combine!)
    const __half* __restrict__ norm_w,  // [2048] FP16
    __half* __restrict__ fc2_in_out,    // [T, 512] FP16 (only my quarter!)
    int T,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0, void* h_remote_outbox1,
    void* h_local_inbox0,   void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ blk_epoch,
    uint32_t* __restrict__ xquad_epoch) {
    // Grid: T blocks (1 CTA/token, up to 8 CTAs), Block: 256 threads (2 cols/thread = 512 quarter exact!)
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= T) return;

    __shared__ uint32_t s_tgt, s_xqt;
    if (tid == 0) {
        s_tgt = blk_epoch[t] + 1u;
        s_xqt = xquad_epoch[t] + 1u;
        __threadfence_system();
        st_rel_sys(peers.flag0[qrank] + t, s_tgt);
    }
    __syncthreads();
    const uint32_t target = s_tgt;
    const uint32_t xq_target = s_xqt;
    const int slot = int(target & 1u);
    const int xq_slot = int(xq_target & 1u);

    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + t;
        while (!ep_ok(ld_acq_sys(pf), target)) {}
    }
    __syncthreads();

    // Phase 1+2: Pull my quarter [qrank*512 .. +512] in EXACT FP32 from all 4 quad peers!
    const int c0 = qrank * 512 + tid;
    const int c1 = c0 + 256;
    const size_t row_off = size_t(t) * 2048;
    float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
    for (int p = 0; p < kQuadSize; ++p) {
        const float* pr = reinterpret_cast<const float*>(routed_f32_peers.ptr[p]) + row_off;
        v0 += __ldg(pr + c0);
        v1 += __ldg(pr + c1);
    }

    // Cross-quad POSTED PCIe write of my 512-elem quarter
    if constexpr (WIRE_FP32) {
        float* r_out = reinterpret_cast<float*>(xq_slot == 0 ? h_remote_outbox0 : h_remote_outbox1) + size_t(t) * 512;
        r_out[tid] = v0;
        r_out[tid + 256] = v1;
    } else {
        __half* r_out = reinterpret_cast<__half*>(xq_slot == 0 ? h_remote_outbox0 : h_remote_outbox1) + size_t(t) * 512;
        r_out[tid] = __float2half_rn(v0);
        r_out[tid + 256] = __float2half_rn(v1);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys(h_remote_flag + t, xq_target);
        while (!ep_ok(ld_acq_sys(h_local_flag + t), xq_target)) {}
    }
    __syncthreads();

    // Phase 3: Add cross-quad peer in FP32 -> compute local quarter sum_sq in registers!
    if constexpr (WIRE_FP32) {
        const float* l_in = reinterpret_cast<const float*>(xq_slot == 0 ? h_local_inbox0 : h_local_inbox1) + size_t(t) * 512;
        v0 += l_in[tid];
        v1 += l_in[tid + 256];
    } else {
        const __half* l_in = reinterpret_cast<const __half*>(xq_slot == 0 ? h_local_inbox0 : h_local_inbox1) + size_t(t) * 512;
        v0 = __half2float(__float2half_rn(v0)) + __half2float(l_in[tid]);
        v1 = __half2float(__float2half_rn(v1)) + __half2float(l_in[tid + 256]);
    }

    float sq = v0 * v0 + v1 * v1;
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_w[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) sv += __shfl_down_sync(mask, sv, off);
        if (lane == 0) {
            // Phase 4: Exchange ONLY 1 float (4 bytes!) per token across Quad (1,024x less than 32 KB AG4!)
            reinterpret_cast<float*>(peers.stage1[slot][qrank])[t] = sv;
            __threadfence_system();
            st_rel_sys(peers.flag1[qrank] + t, target);
        }
        if (lane < kQuadSize && lane != qrank) {
            const uint32_t* pf = peers.flag1[lane] + t;
            while (!ep_ok(ld_acq_sys(pf), target)) {}
        }
        __syncwarp();
        if (lane == 0) {
            float tot = reinterpret_cast<const float*>(peers.stage1[slot][0])[t]
                      + reinterpret_cast<const float*>(peers.stage1[slot][1])[t]
                      + reinterpret_cast<const float*>(peers.stage1[slot][2])[t]
                      + reinterpret_cast<const float*>(peers.stage1[slot][3])[t];
            s_w[0] = rsqrtf(tot * (1.0f / 2048.0f) + kRmsNormEps);
        }
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    __half* dst = fc2_in_out + size_t(t) * 512;
    dst[tid]       = __float2half_rn(v0 * inv_rms * __half2float(norm_w[c0]));
    dst[tid + 256] = __float2half_rn(v1 * inv_rms * __half2float(norm_w[c1]));

    __syncthreads();
    if (tid == 0) {
        blk_epoch[t] = target;
        xquad_epoch[t] = xq_target;
    }
}

// ============================================================================
// PROBE 3: DIRECT-P2P AR8(sub_out) + FUSED mHC_POST (eliminates stage0 copy + mhc_post!)
// ============================================================================
__global__ void ar8_subout_fused_mhc_post_kernel(
    P2pQuadBufs sub_peers,               // [T, 4096] FP16 per quad peer (directly from wo_b/o_proj!)
    const __half* __restrict__ res_in,   // [T, 4, 4096]
    const float* __restrict__ hc_post,   // [T, 4]
    const float* __restrict__ hc_comb,   // [T, 16]
    __half* __restrict__ res_out,        // [T, 4, 4096] (in-place safe!)
    int T,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0, void* h_remote_outbox1,
    void* h_local_inbox0,   void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ blk_epoch,
    uint32_t* __restrict__ xquad_epoch) {
    // Grid: T blocks (1 CTA/token, up to 8 CTAs), Block: 128 threads -> 128 uint4 = 1024 FP16 = 1 quarter EXACT!
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..127 -> 1 uint4 (8 FP16) per thread = 1024 FP16 = quarter!
    if (t >= T) return;

    __shared__ uint32_t s_tgt, s_xqt;
    if (tid == 0) {
        s_tgt = blk_epoch[t] + 1u;
        s_xqt = xquad_epoch[t] + 1u;
        __threadfence_system();
        st_rel_sys(peers.flag0[qrank] + t, s_tgt);
    }
    __syncthreads();
    const uint32_t target = s_tgt;
    const uint32_t xq_target = s_xqt;
    const int slot = int(target & 1u);
    const int xq_slot = int(xq_target & 1u);

    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + t;
        while (!ep_ok(ld_acq_sys(pf), target)) {}
    }
    __syncthreads();

    // Phase 1+2: Direct P2P sum of my 1024-elem quarter (128 uint4s) -> POSTED PCIe write!
    constexpr size_t kQVecs = 128; // 1024 / 8
    const size_t my_off = size_t(t) * 512 + size_t(qrank) * kQVecs + tid;
    uint4 v0 = reinterpret_cast<const uint4*>(sub_peers.ptr[0])[my_off];
    uint4 v1 = reinterpret_cast<const uint4*>(sub_peers.ptr[1])[my_off];
    uint4 v2 = reinterpret_cast<const uint4*>(sub_peers.ptr[2])[my_off];
    uint4 v3 = reinterpret_cast<const uint4*>(sub_peers.ptr[3])[my_off];

    float2 s_f[4];
    uint4 s_h;
    const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
    __half2* hs = reinterpret_cast<__half2*>(&s_h);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __half22float2(h0[j]), f1 = __half22float2(h1[j]);
        float2 f2 = __half22float2(h2[j]), f3 = __half22float2(h3[j]);
        s_f[j].x = f0.x + f1.x + f2.x + f3.x;
        s_f[j].y = f0.y + f1.y + f2.y + f3.y;
        hs[j] = __floats2half2_rn(s_f[j].x, s_f[j].y);
    }
    uint4* r_out = reinterpret_cast<uint4*>(xq_slot == 0 ? h_remote_outbox0 : h_remote_outbox1) + size_t(t) * kQVecs;
    r_out[tid] = s_h;

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys(h_remote_flag + t, xq_target);
        while (!ep_ok(ld_acq_sys(h_local_flag + t), xq_target)) {}
    }
    __syncthreads();

    // Phase 3: Add cross-quad inbox -> write global quarter to stage1
    const uint4* l_in = reinterpret_cast<const uint4*>(xq_slot == 0 ? h_local_inbox0 : h_local_inbox1) + size_t(t) * kQVecs;
    uint4 in_v = l_in[tid];
    const __half2* hi = reinterpret_cast<const __half2*>(&in_v);
    uint4 g_h;
    __half2* hg = reinterpret_cast<__half2*>(&g_h);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fi = __half22float2(hi[j]);
        float2 fs = __half22float2(hs[j]);
        hg[j] = __floats2half2_rn(fs.x + fi.x, fs.y + fi.y);
    }
    reinterpret_cast<uint4*>(peers.stage1[slot][qrank])[size_t(t) * kQVecs + tid] = g_h;

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys(peers.flag1[qrank] + t, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag1[tid] + t;
        while (!ep_ok(ld_acq_sys(pf), target)) {}
    }
    __syncthreads();

    // Phase 4 FUSED WITH mHC_POST: pull all 4 quarters directly into registers & update all 4 mHC residual streams!
    const float p0 = hc_post[t * 4 + 0], p1 = hc_post[t * 4 + 1], p2 = hc_post[t * 4 + 2], p3 = hc_post[t * 4 + 3];
    float C[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) C[k] = hc_comb[t * 16 + k];

    const uint4* r_base = reinterpret_cast<const uint4*>(res_in  + size_t(t) * 4 * 4096);
    uint4*       o_base = reinterpret_cast<uint4*>(res_out + size_t(t) * 4 * 4096);
#pragma unroll
    for (int q = 0; q < kQuadSize; ++q) {
        const size_t col_vec = size_t(q) * kQVecs + tid;
        uint4 x_v = (q == qrank) ? g_h : reinterpret_cast<const uint4*>(peers.stage1[slot][q])[size_t(t) * kQVecs + tid];
        uint4 rv0 = r_base[0 * 512 + col_vec];
        uint4 rv1 = r_base[1 * 512 + col_vec];
        uint4 rv2 = r_base[2 * 512 + col_vec];
        uint4 rv3 = r_base[3 * 512 + col_vec];

        const __half2* hx  = reinterpret_cast<const __half2*>(&x_v);
        const __half2* hr0 = reinterpret_cast<const __half2*>(&rv0);
        const __half2* hr1 = reinterpret_cast<const __half2*>(&rv1);
        const __half2* hr2 = reinterpret_cast<const __half2*>(&rv2);
        const __half2* hr3 = reinterpret_cast<const __half2*>(&rv3);

        uint4 ov0, ov1, ov2, ov3;
        __half2* ho0 = reinterpret_cast<__half2*>(&ov0);
        __half2* ho1 = reinterpret_cast<__half2*>(&ov1);
        __half2* ho2 = reinterpret_cast<__half2*>(&ov2);
        __half2* ho3 = reinterpret_cast<__half2*>(&ov3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __half22float2(hx[j]);
            float2 f0 = __half22float2(hr0[j]), f1 = __half22float2(hr1[j]);
            float2 f2 = __half22float2(hr2[j]), f3 = __half22float2(hr3[j]);
            ho0[j] = __floats2half2_rn(p0*fx.x + C[0]*f0.x + C[4]*f1.x + C[8]*f2.x  + C[12]*f3.x,
                                       p0*fx.y + C[0]*f0.y + C[4]*f1.y + C[8]*f2.y  + C[12]*f3.y);
            ho1[j] = __floats2half2_rn(p1*fx.x + C[1]*f0.x + C[5]*f1.x + C[9]*f2.x  + C[13]*f3.x,
                                       p1*fx.y + C[1]*f0.y + C[5]*f1.y + C[9]*f2.y  + C[13]*f3.y);
            ho2[j] = __floats2half2_rn(p2*fx.x + C[2]*f0.x + C[6]*f1.x + C[10]*f2.x + C[14]*f3.x,
                                       p2*fx.y + C[2]*f0.y + C[6]*f1.y + C[10]*f2.y + C[14]*f3.y);
            ho3[j] = __floats2half2_rn(p3*fx.x + C[3]*f0.x + C[7]*f1.x + C[11]*f2.x + C[15]*f3.x,
                                       p3*fx.y + C[3]*f0.y + C[7]*f1.y + C[11]*f2.y + C[15]*f3.y);
        }
        o_base[0 * 512 + col_vec] = ov0;
        o_base[1 * 512 + col_vec] = ov1;
        o_base[2 * 512 + col_vec] = ov2;
        o_base[3 * 512 + col_vec] = ov3;
    }
    __syncthreads();
    if (tid == 0) {
        blk_epoch[t] = target;
        xquad_epoch[t] = xq_target;
    }
}

} // namespace

int main() {
    DualQuadRuntime rt;
    rt.init(64ULL << 20);
    constexpr int T = 8;

    __half *d_o[8], *d_o_backup[8], *d_vha_lat[8], *d_sub[8], *d_res[8], *d_routed[8], *d_fc2_in[8], *d_normw[8];
    float *d_U[8], *d_V[8], *d_Uq[8], *d_Vq[8], *d_rope[8], *d_rf32[8], *d_hcpost[8], *d_hccomb[8];
    int32_t *d_pos[8];

    // Deterministic synthetic U, V, o, routed_f32
    std::vector<float> hU(64 * 16), hV(64 * 16), hRope(64 * 16);
    for (int i = 0; i < 64 * 16; ++i) {
        hU[i] = ((i * 17 % 23) - 11) * 0.03f;
        hV[i] = ((i * 29 % 19) - 9) * 0.03f;
    }
    for (int t = 0; t < 16; ++t) for (int p = 0; p < 32; ++p) {
        float ang = float(t) * 0.1f / powf(1.2f, float(p));
        hRope[t * 64 + p * 2] = cosf(ang);
        hRope[t * 64 + p * 2 + 1] = sinf(ang);
    }

    rt.run_all([&](int r) {
        auto& a = rt.gpu(r).scratch;
        d_o[r]        = a.alloc<__half>(T * 8 * 512);
        d_o_backup[r] = a.alloc<__half>(T * 8 * 512);
        d_vha_lat[r]  = a.alloc<__half>(T * 16 * 512);
        d_sub[r]      = a.alloc<__half>(T * 4096);
        d_res[r]      = a.alloc<__half>(T * 4 * 4096);
        d_routed[r]   = a.alloc<__half>(T * 2048);
        d_fc2_in[r]   = a.alloc<__half>(T * 512);
        d_normw[r]    = a.alloc<__half>(2048);
        d_U[r]        = a.alloc<float>(8 * 16);
        d_V[r]        = a.alloc<float>(8 * 16);
        d_Uq[r]       = a.alloc<float>(32 * 16);
        d_Vq[r]       = a.alloc<float>(32 * 16);
        d_rope[r]     = a.alloc<float>(64 * 16);
        d_rf32[r]     = a.alloc<float>(T * 2048);
        d_hcpost[r]   = a.alloc<float>(T * 4);
        d_hccomb[r]   = a.alloc<float>(T * 16);
        d_pos[r]      = a.alloc<int32_t>(T);

        std::vector<__half> ho(T * 8 * 512), hsub(T * 4096), hnw(2048);
        std::vector<float> hrf(T * 2048);
        std::vector<int32_t> hpos(T);
        for (int i = 0; i < T * 8 * 512; ++i) ho[i] = __float2half_rn((((i * 13 + r * 7) % 31) - 15) * 0.05f);
        for (int i = 0; i < T * 4096; ++i) hsub[i] = __float2half_rn((((i * 7 + r * 11) % 29) - 14) * 0.05f);
        for (int i = 0; i < T * 2048; ++i) hrf[i] = (((i * 19 + r * 5) % 27) - 13) * 0.04f;
        for (int i = 0; i < 2048; ++i) hnw[i] = __float2half_rn(1.0f);
        for (int i = 0; i < T; ++i) hpos[i] = i;

        CHECK_CUDA(cudaMemcpy(d_o[r], ho.data(), ho.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_o_backup[r], ho.data(), ho.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sub[r], hsub.data(), hsub.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rf32[r], hrf.data(), hrf.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_normw[r], hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_U[r], hU.data() + r * 8 * 16, 8 * 16 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_V[r], hV.data() + r * 8 * 16, 8 * 16 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Uq[r], hU.data() + (r / 4) * 32 * 16, 32 * 16 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Vq[r], hV.data() + (r / 4) * 32 * 16, 32 * 16 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rope[r], hRope.data(), hRope.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos[r], hpos.data(), T * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_res[r], 0, T * 4 * 4096 * 2));
        CHECK_CUDA(cudaMemset(d_hcpost[r], 0, T * 4 * 4));
        CHECK_CUDA(cudaMemset(d_hccomb[r], 0, T * 16 * 4));
        CHECK_CUDA(cudaDeviceSynchronize());
    });

    auto time_graph = [&](const char* name, auto body, int iters = 100) -> double {
        cudaGraphExec_t execs[8];
        rt.run_all([&](int r) {
            cudaStream_t st = rt.gpu(r).compute_stream;
            body(r, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            rt.host_barrier();
            cudaGraph_t gr = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            for (int k = 0; k < 10; ++k) body(r, st);
            CHECK_CUDA(cudaStreamEndCapture(st, &gr));
            CHECK_CUDA(cudaGraphInstantiate(&execs[r], gr, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(gr));
            rt.host_barrier();
        });
        for (int i = 0; i < 5; ++i) {
            rt.run_all([&](int r) {
                CHECK_CUDA(cudaGraphLaunch(execs[r], rt.gpu(r).compute_stream));
                CHECK_CUDA(cudaStreamSynchronize(rt.gpu(r).compute_stream));
            });
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            rt.run_all([&](int r) {
                CHECK_CUDA(cudaGraphLaunch(execs[r], rt.gpu(r).compute_stream));
                CHECK_CUDA(cudaStreamSynchronize(rt.gpu(r).compute_stream));
            });
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (iters * 10.0);
        rt.run_all([&](int r) { CHECK_CUDA(cudaGraphExecDestroy(execs[r])); });
        printf("  %-46s %7.2f us\n", name, us);
        return us;
    };

    printf("=== 8-GPU COLLECTIVE & REPRESENTATION PROBES (T=8, CUDA-Graphed, 10x unrolled) ===\n");

    // 1. VHA Baseline vs Fused FP16 vs Fused INT8
    double t_vha_base = time_graph("1a. BASE VHA (projU + AR8 128KB + applyV + invR)", [&](int r, cudaStream_t st) {
        vha_proj_u_fp16(d_o[r], d_U[r], d_vha_lat[r], T, 8, r, 512, st);
        dual_quad_allreduce_fp16_small(rt, r, d_vha_lat[r], size_t(T) * 16 * 512, st);
        vha_apply_v_fp16(d_o[r], d_vha_lat[r], d_V[r], d_o[r], T, 8, r, 512, st);
        inv_rope_hca_inplace(d_o[r], d_rope[r], d_pos[r], T, 8, st);
    });
    double t_vha_f16 = time_graph("1b. FUSED DimPart VHA-AR8-InvRoPE (FP16 wire)", [&](int r, cudaStream_t st) {
        auto& g = rt.gpu(r);
        SmallPeerTable pt = make_small_peer_table(rt, r);
        P2pQuadBufs op; int qb = g.quad * 4;
        for (int i = 0; i < 4; ++i) op.ptr[i] = d_o[qb + i];
        vha_fused_dual_quad_kernel<512, 0, true><<<T, 128, 0, st>>>(
            op, d_Uq[r], d_Vq[r], d_rope[r], d_pos[r], T, g.qrank, pt,
            g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
            g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
            g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
            g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
    });
    double t_vha_i8 = time_graph("1c. FUSED DimPart VHA-AR8-InvRoPE (INT8 wire)", [&](int r, cudaStream_t st) {
        auto& g = rt.gpu(r);
        SmallPeerTable pt = make_small_peer_table(rt, r);
        P2pQuadBufs op; int qb = g.quad * 4;
        for (int i = 0; i < 4; ++i) op.ptr[i] = d_o[qb + i];
        vha_fused_dual_quad_kernel<512, 1, true><<<T, 128, 0, st>>>(
            op, d_Uq[r], d_Vq[r], d_rope[r], d_pos[r], T, g.qrank, pt,
            g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
            g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
            g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
            g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
    });
    printf("      => VHA speedup: FP16=%.2fx (-%.1f us/layer = -%.2f ms/step), INT8=%.2fx (-%.1f us/layer = -%.2f ms/step)\n",
           t_vha_base / t_vha_f16, t_vha_base - t_vha_f16, (t_vha_base - t_vha_f16)*40/1000.0,
           t_vha_base / t_vha_i8, t_vha_base - t_vha_i8, (t_vha_base - t_vha_i8)*40/1000.0);

    // 2. Routed AR8 + RMSNorm Slice Baseline vs Fused Direct-P2P 32B-Scalar-RMSNorm
    double t_rt_base = time_graph("2a. BASE AR8(routed 32KB) only", [&](int r, cudaStream_t st) {
        dual_quad_allreduce_fp16_small(rt, r, d_routed[r], size_t(T) * 2048, st);
    });
    double t_rt_f16 = time_graph("2b. FUSED routed_f32 + 32B-sq RMSNorm (FP16w)", [&](int r, cudaStream_t st) {
        auto& g = rt.gpu(r);
        SmallPeerTable pt = make_small_peer_table(rt, r);
        P2pQuadBufs rp; int qb = g.quad * 4;
        for (int i = 0; i < 4; ++i) rp.ptr[i] = d_rf32[qb + i];
        routed_f32_dual_quad_rmsnorm_slice_kernel<false><<<T, 256, 0, st>>>(
            rp, d_normw[r], d_fc2_in[r], T, g.qrank, pt,
            g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
            g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
            g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
            g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
    });
    double t_rt_f32 = time_graph("2c. FUSED routed_f32 + 32B-sq RMSNorm (FP32w)", [&](int r, cudaStream_t st) {
        auto& g = rt.gpu(r);
        SmallPeerTable pt = make_small_peer_table(rt, r);
        P2pQuadBufs rp; int qb = g.quad * 4;
        for (int i = 0; i < 4; ++i) rp.ptr[i] = d_rf32[qb + i];
        routed_f32_dual_quad_rmsnorm_slice_kernel<true><<<T, 256, 0, st>>>(
            rp, d_normw[r], d_fc2_in[r], T, g.qrank, pt,
            g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
            g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
            g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
            g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
    });
    printf("      => Routed+RMS: base_AR8_only=%.1f us (+cast+rms ~6 us) vs fused_f16=%.1f us, fused_f32=%.1f us\n",
           t_rt_base, t_rt_f16, t_rt_f32);

    // 3. sub_out AR8 + mhc_post Baseline vs Direct-P2P Fused AR8+mhc_post
    double t_sub_base = time_graph("3a. BASE AR8(sub_out 64KB) + mhc_post", [&](int r, cudaStream_t st) {
        dual_quad_allreduce_fp16_small(rt, r, d_sub[r], size_t(T) * 4096, st);
        mhc_post(d_sub[r], d_res[r], d_hcpost[r], d_hccomb[r], d_res[r], T, st);
    });
    double t_sub_fused = time_graph("3b. FUSED P2P-Direct AR8(sub_out) + mhc_post", [&](int r, cudaStream_t st) {
        auto& g = rt.gpu(r);
        SmallPeerTable pt = make_small_peer_table(rt, r);
        P2pQuadBufs sp; int qb = g.quad * 4;
        for (int i = 0; i < 4; ++i) sp.ptr[i] = d_sub[qb + i];
        ar8_subout_fused_mhc_post_kernel<<<T, 128, 0, st>>>(
            sp, d_res[r], d_hcpost[r], d_hccomb[r], d_res[r], T, g.qrank, pt,
            g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
            g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
            g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
            g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
    });
    printf("      => sub_out+mhc_post: %.2fx (-%.1f us/layer = -%.2f ms/step)\n",
           t_sub_base / t_sub_fused, t_sub_base - t_sub_fused, (t_sub_base - t_sub_fused)*46/1000.0);

    // Verify numerical exactness of Probe 1b (Fused DimPart VHA-AR8-InvRoPE FP16) vs 1a (Base)!
    std::vector<__half> ref_o(T * 8 * 512), f16_o(T * 8 * 512), i8_o(T * 8 * 512);
    rt.run_all([&](int r) {
        CHECK_CUDA(cudaMemcpy(d_o[r], d_o_backup[r], T * 8 * 512 * 2, cudaMemcpyDeviceToDevice));
        cudaStream_t st = rt.gpu(r).compute_stream;
        vha_proj_u_fp16(d_o[r], d_U[r], d_vha_lat[r], T, 8, r, 512, st);
        dual_quad_allreduce_fp16_small(rt, r, d_vha_lat[r], size_t(T) * 16 * 512, st);
        vha_apply_v_fp16(d_o[r], d_vha_lat[r], d_V[r], d_o[r], T, 8, r, 512, st);
        inv_rope_hca_inplace(d_o[r], d_rope[r], d_pos[r], T, 8, st);
        CHECK_CUDA(cudaStreamSynchronize(st));
    });
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMemcpy(ref_o.data(), d_o[0], ref_o.size() * 2, cudaMemcpyDeviceToHost));

    rt.run_all([&](int r) {
        CHECK_CUDA(cudaMemcpy(d_o[r], d_o_backup[r], T * 8 * 512 * 2, cudaMemcpyDeviceToDevice));
        auto& g = rt.gpu(r); cudaStream_t st = g.compute_stream;
        SmallPeerTable pt = make_small_peer_table(rt, r);
        P2pQuadBufs op; int qb = g.quad * 4; for (int i = 0; i < 4; ++i) op.ptr[i] = d_o[qb + i];
        vha_fused_dual_quad_kernel<512, 0, true><<<T, 128, 0, st>>>(
            op, d_Uq[r], d_Vq[r], d_rope[r], d_pos[r], T, g.qrank, pt,
            g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
            g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
            g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
            g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
        CHECK_CUDA(cudaStreamSynchronize(st));
    });
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMemcpy(f16_o.data(), d_o[0], f16_o.size() * 2, cudaMemcpyDeviceToHost));

    rt.run_all([&](int r) {
        CHECK_CUDA(cudaMemcpy(d_o[r], d_o_backup[r], T * 8 * 512 * 2, cudaMemcpyDeviceToDevice));
        auto& g = rt.gpu(r); cudaStream_t st = g.compute_stream;
        SmallPeerTable pt = make_small_peer_table(rt, r);
        P2pQuadBufs op; int qb = g.quad * 4; for (int i = 0; i < 4; ++i) op.ptr[i] = d_o[qb + i];
        vha_fused_dual_quad_kernel<512, 1, true><<<T, 128, 0, st>>>(
            op, d_Uq[r], d_Vq[r], d_rope[r], d_pos[r], T, g.qrank, pt,
            g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
            g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
            g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
            g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
        CHECK_CUDA(cudaStreamSynchronize(st));
    });
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMemcpy(i8_o.data(), d_o[0], i8_o.size() * 2, cudaMemcpyDeviceToHost));

    double max_f16 = 0, sq_f16 = 0, max_i8 = 0, sq_i8 = 0, sq_ref = 0;
    for (size_t i = 0; i < ref_o.size(); ++i) {
        double a = __half2float(ref_o[i]), b = __half2float(f16_o[i]), c = __half2float(i8_o[i]);
        max_f16 = fmax(max_f16, fabs(a - b)); sq_f16 += (a - b) * (a - b);
        max_i8  = fmax(max_i8,  fabs(a - c)); sq_i8  += (a - c) * (a - c);
        sq_ref += a * a;
    }
    printf("\n=== ACCURACY CHECK (Rank 0, 32768 elems) ===\n");
    printf("  Fused VHA FP16 vs Base: max_abs=%.2e  rel_rmse=%.2e\n", max_f16, sqrt(sq_f16 / sq_ref));
    printf("  Fused VHA INT8 vs Base: max_abs=%.2e  rel_rmse=%.2e\n", max_i8,  sqrt(sq_i8  / sq_ref));
    return 0;
}
