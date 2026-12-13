#include "comm/collectives.cuh"
#include "common/cuda_utils.h"

#include <cfloat>
#include <cstdio>

namespace ernie55 {

namespace {

// System-scope acquire/release primitives for Volta (sm_70, PTX ISA >= 6.0)
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_sys(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ bool epoch_reached(uint32_t observed, uint32_t target) {
    return static_cast<int32_t>(observed - target) >= 0;
}

__device__ __forceinline__ uint4 add_half8(uint4 a, uint4 b) {
    uint4 out;
    const __half2* ha = reinterpret_cast<const __half2*>(&a);
    const __half2* hb = reinterpret_cast<const __half2*>(&b);
    __half2* ho = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __half22float2(ha[i]);
        float2 fb = __half22float2(hb[i]);
        ho[i] = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
    }
    return out;
}

__device__ __forceinline__ uint4 sum4_half8(uint4 v0, uint4 v1, uint4 v2, uint4 v3) {
    uint4 out;
    const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
    __half2* ho = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __half22float2(h0[i]);
        float2 f1 = __half22float2(h1[i]);
        float2 f2 = __half22float2(h2[i]);
        float2 f3 = __half22float2(h3[i]);
        ho[i] = __floats2half2_rn(f0.x + f1.x + f2.x + f3.x,
                                  f0.y + f1.y + f2.y + f3.y);
    }
    return out;
}

__device__ __forceinline__ uint4 add_bin2(uint4 a, uint4 b) {
    uint4 out;
    const BinSumCnt* ba = reinterpret_cast<const BinSumCnt*>(&a);
    const BinSumCnt* bb = reinterpret_cast<const BinSumCnt*>(&b);
    BinSumCnt* bo = reinterpret_cast<BinSumCnt*>(&out);
    bo[0].sum = ba[0].sum + bb[0].sum;
    bo[0].cnt = ba[0].cnt + bb[0].cnt;
    bo[1].sum = ba[1].sum + bb[1].sum;
    bo[1].cnt = ba[1].cnt + bb[1].cnt;
    return out;
}

__device__ __forceinline__ uint4 sum4_bin2(uint4 v0, uint4 v1, uint4 v2, uint4 v3) {
    uint4 out;
    const BinSumCnt* b0 = reinterpret_cast<const BinSumCnt*>(&v0);
    const BinSumCnt* b1 = reinterpret_cast<const BinSumCnt*>(&v1);
    const BinSumCnt* b2 = reinterpret_cast<const BinSumCnt*>(&v2);
    const BinSumCnt* b3 = reinterpret_cast<const BinSumCnt*>(&v3);
    BinSumCnt* bo = reinterpret_cast<BinSumCnt*>(&out);
    bo[0].sum = (b0[0].sum + b1[0].sum) + (b2[0].sum + b3[0].sum);
    bo[0].cnt = b0[0].cnt + b1[0].cnt + b2[0].cnt + b3[0].cnt;
    bo[1].sum = (b0[1].sum + b1[1].sum) + (b2[1].sum + b3[1].sum);
    bo[1].cnt = b0[1].cnt + b1[1].cnt + b2[1].cnt + b3[1].cnt;
    return out;
}

__device__ __forceinline__ uint64_t splitmix64_hash(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float rng_gumbel_f32(uint64_t seed, uint64_t ctr) {
    uint64_t h = splitmix64_hash(seed ^ splitmix64_hash(ctr));
    double u = (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return static_cast<float>(-log(-log(u)));
}

// ============================================================================
// 1. Small Quad AR4 (<= 512 KB, 1-shot, 100% CUDA-Graph capturable)
// ============================================================================
__global__ void ar4_oneshot_fp16_kernel(
    __half* __restrict__ buf,
    size_t vec_count, // count / 8 (uint4 elements)
    int qrank,
    SmallPeerTable peers,
    uint32_t* __restrict__ blk_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_target;
    if (tid == 0) {
        s_target = blk_epoch[bid] + 1u;
    }
    __syncthreads();
    const uint32_t target = s_target;
    const int slot = static_cast<int>(target & 1u);

    uint4* my_stage = reinterpret_cast<uint4*>(peers.stage0[slot][qrank]);
    uint4* g_buf = reinterpret_cast<uint4*>(buf);

    // Phase 1: copy local buf -> my P2P stage0[slot]
    const size_t start = (vec_count * bid) / nblocks;
    const size_t end   = (vec_count * (bid + 1)) / nblocks;
    for (size_t i = start + tid; i < end; i += nthreads) {
        my_stage[i] = g_buf[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + bid, target);
    }
    // Wait for all 3 intra-quad peers
    if (tid < kQuadSize) {
        if (tid != qrank) {
            const uint32_t* pf = peers.flag0[tid] + bid;
            while (!epoch_reached(ld_acquire_sys(pf), target)) {}
        }
    }
    __syncthreads();

    // Phase 2: pull from all 4 peers in quad and write directly to g_buf
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.stage0[slot][0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.stage0[slot][1]);
    const uint4* p2 = reinterpret_cast<const uint4*>(peers.stage0[slot][2]);
    const uint4* p3 = reinterpret_cast<const uint4*>(peers.stage0[slot][3]);
    for (size_t i = start + tid; i < end; i += nthreads) {
        g_buf[i] = sum4_half8(p0[i], p1[i], p2[i], p3[i]);
    }
    __syncthreads();
    if (tid == 0) {
        blk_epoch[bid] = target;
    }
}

// ============================================================================
// 2. Small Quad 2D AllGather (<= 512 KB total output, CUDA-Graph capturable)
//    local_in: [rows, local_cols] -> full_out: [rows, 4 * local_cols]
// ============================================================================
__global__ void ag4_2d_fp16_kernel(
    const __half* __restrict__ local_in,
    __half* __restrict__ full_out,
    int rows,
    int local_vecs, // local_cols / 8
    int qrank,
    SmallPeerTable peers,
    uint32_t* __restrict__ blk_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_target;
    if (tid == 0) s_target = blk_epoch[bid] + 1u;
    __syncthreads();
    const uint32_t target = s_target;
    const int slot = static_cast<int>(target & 1u);

    const size_t total_local = static_cast<size_t>(rows) * local_vecs;
    uint4* my_stage = reinterpret_cast<uint4*>(peers.stage0[slot][qrank]);
    const uint4* g_in = reinterpret_cast<const uint4*>(local_in);

    const size_t start = (total_local * bid) / nblocks;
    const size_t end   = (total_local * (bid + 1)) / nblocks;
    for (size_t i = start + tid; i < end; i += nthreads) {
        my_stage[i] = g_in[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + bid, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    uint4* g_out = reinterpret_cast<uint4*>(full_out);
    const uint4* p[kQuadSize];
#pragma unroll
    for (int q = 0; q < kQuadSize; ++q) {
        p[q] = reinterpret_cast<const uint4*>(peers.stage0[slot][q]);
    }
    const int full_vecs = local_vecs * kQuadSize;
    for (size_t i = start + tid; i < end; i += nthreads) {
        int r = static_cast<int>(i / local_vecs);
        int c = static_cast<int>(i % local_vecs);
        size_t out_row = static_cast<size_t>(r) * full_vecs;
#pragma unroll
        for (int q = 0; q < kQuadSize; ++q) {
            g_out[out_row + q * local_vecs + c] = p[q][i];
        }
    }
    __syncthreads();
    if (tid == 0) {
        blk_epoch[bid] = target;
    }
}

// ============================================================================
// 3. Small Dual-Quad 8-GPU Fused AR8 (<= 512 KB, single launch, Graph-safe!)
// ============================================================================
template <bool IsBins>
__global__ void dual_quad_ar8_fused_vec_kernel(
    uint4* __restrict__ g_buf,
    size_t vec_count, // uint4 count (must be multiple of 4 so quarter_vecs is exact)
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0,
    void* h_remote_outbox1,
    void* h_local_inbox0,
    void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ blk_epoch,
    uint32_t* __restrict__ xquad_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_target;
    __shared__ uint32_t s_xq_target;
    if (tid == 0) {
        s_target = blk_epoch[bid] + 1u;
        s_xq_target = xquad_epoch[bid] + 1u;
    }
    __syncthreads();
    const uint32_t target = s_target;
    const uint32_t xq_target = s_xq_target;
    const int slot = static_cast<int>(target & 1u);
    const int xq_slot = static_cast<int>(xq_target & 1u);

    uint4* my_stage0 = reinterpret_cast<uint4*>(peers.stage0[slot][qrank]);

    // Phase 1: Copy my buf slice across all 4 quarters into P2P stage0[slot]
    const size_t quarter_vecs = vec_count / kQuadSize;
    const size_t q_start = (quarter_vecs * bid) / nblocks;
    const size_t q_end   = (quarter_vecs * (bid + 1)) / nblocks;
#pragma unroll
    for (int q = 0; q < kQuadSize; ++q) {
        const size_t base = static_cast<size_t>(q) * quarter_vecs;
        for (size_t i = q_start + tid; i < q_end; i += nthreads) {
            my_stage0[base + i] = g_buf[base + i];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + bid, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    // Phase 2: Quad ReduceScatter on MY quarter (qrank * quarter_vecs) -> POSTED PCIe write
    const size_t my_q_base = static_cast<size_t>(qrank) * quarter_vecs;
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.stage0[slot][0]) + my_q_base;
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.stage0[slot][1]) + my_q_base;
    const uint4* p2 = reinterpret_cast<const uint4*>(peers.stage0[slot][2]) + my_q_base;
    const uint4* p3 = reinterpret_cast<const uint4*>(peers.stage0[slot][3]) + my_q_base;
    uint4* my_stage1 = reinterpret_cast<uint4*>(peers.stage1[slot][qrank]);
    uint4* remote_out = reinterpret_cast<uint4*>(xq_slot == 0 ? h_remote_outbox0 : h_remote_outbox1);

    const bool fits_regs = ((q_end - q_start) <= static_cast<size_t>(2 * nthreads));
    uint4 s_reg0, s_reg1;
    if (fits_regs) {
        size_t i0 = q_start + tid;
        size_t i1 = i0 + nthreads;
        if (i0 < q_end) {
            s_reg0 = IsBins ? sum4_bin2(p0[i0], p1[i0], p2[i0], p3[i0])
                            : sum4_half8(p0[i0], p1[i0], p2[i0], p3[i0]);
            remote_out[i0] = s_reg0;
        }
        if (i1 < q_end) {
            s_reg1 = IsBins ? sum4_bin2(p0[i1], p1[i1], p2[i1], p3[i1])
                            : sum4_half8(p0[i1], p1[i1], p2[i1], p3[i1]);
            remote_out[i1] = s_reg1;
        }
    } else {
        for (size_t i = q_start + tid; i < q_end; i += nthreads) {
            uint4 s = IsBins ? sum4_bin2(p0[i], p1[i], p2[i], p3[i])
                             : sum4_half8(p0[i], p1[i], p2[i], p3[i]);
            my_stage1[i] = s;
            remote_out[i] = s;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(h_remote_flag + bid, xq_target);
    }

    // Phase 3: Wait for cross-quad peer's POSTED write into my LOCAL NUMA host inbox!
    if (tid == 0) {
        while (!epoch_reached(ld_acquire_sys(h_local_flag + bid), xq_target)) {}
    }
    __syncthreads();

    const uint4* local_in = reinterpret_cast<const uint4*>(xq_slot == 0 ? h_local_inbox0 : h_local_inbox1);
    if (fits_regs) {
        size_t i0 = q_start + tid;
        size_t i1 = i0 + nthreads;
        if (i0 < q_end) my_stage1[i0] = IsBins ? add_bin2(s_reg0, local_in[i0]) : add_half8(s_reg0, local_in[i0]);
        if (i1 < q_end) my_stage1[i1] = IsBins ? add_bin2(s_reg1, local_in[i1]) : add_half8(s_reg1, local_in[i1]);
    } else {
        for (size_t i = q_start + tid; i < q_end; i += nthreads) {
            my_stage1[i] = IsBins ? add_bin2(my_stage1[i], local_in[i]) : add_half8(my_stage1[i], local_in[i]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag1[qrank] + bid, target);
    }

    // Phase 4: Wait for all 3 intra-quad peers' global quarter sums, parallel 3-peer NVLink2 AllGather -> g_buf
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag1[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    const uint4* g0 = reinterpret_cast<const uint4*>(peers.stage1[slot][0]);
    const uint4* g1 = reinterpret_cast<const uint4*>(peers.stage1[slot][1]);
    const uint4* g2 = reinterpret_cast<const uint4*>(peers.stage1[slot][2]);
    const uint4* g3 = reinterpret_cast<const uint4*>(peers.stage1[slot][3]);
    for (size_t i = q_start + tid; i < q_end; i += nthreads) {
        g_buf[0 * quarter_vecs + i] = g0[i];
        g_buf[1 * quarter_vecs + i] = g1[i];
        g_buf[2 * quarter_vecs + i] = g2[i];
        g_buf[3 * quarter_vecs + i] = g3[i];
    }
    __syncthreads();
    if (tid == 0) {
        blk_epoch[bid] = target;
        xquad_epoch[bid] = xq_target;
    }
}

// ============================================================================
// 3b. Small Dual-Quad 8-GPU AllGather (slice_bytes <= 128 KB, single launch, Graph-safe!)
//     Overlaps cross-quad POSTED PCIe write behind intra-quad gather!
// ============================================================================
__global__ void dual_quad_ag8_small_bytes_kernel(
    const uint4* __restrict__ local_in,
    uint4* __restrict__ full_out,
    size_t slice_vecs,
    int quad,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0,
    void* h_remote_outbox1,
    void* h_local_inbox0,
    void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ blk_epoch,
    uint32_t* __restrict__ xquad_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_target;
    __shared__ uint32_t s_xq_target;
    if (tid == 0) {
        s_target = blk_epoch[bid] + 1u;
        s_xq_target = xquad_epoch[bid] + 1u;
    }
    __syncthreads();
    const uint32_t target = s_target;
    const uint32_t xq_target = s_xq_target;
    const int slot = static_cast<int>(target & 1u);
    const int xq_slot = static_cast<int>(xq_target & 1u);

    const size_t start = (slice_vecs * bid) / nblocks;
    const size_t end   = (slice_vecs * (bid + 1)) / nblocks;

    // Phase 1: Stage to local NVLink stage0 AND fire POSTED PCIe write to cross-quad peer simultaneously!
    uint4* my_stage0 = reinterpret_cast<uint4*>(peers.stage0[slot][qrank]);
    uint4* remote_out = reinterpret_cast<uint4*>(xq_slot == 0 ? h_remote_outbox0 : h_remote_outbox1);
    for (size_t i = start + tid; i < end; i += nthreads) {
        uint4 v = local_in[i];
        my_stage0[i] = v;
        remote_out[i] = v;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + bid, target);
        st_release_sys(h_remote_flag + bid, xq_target);
    }

    // Phase 2: Wait for intra-quad peers & gather my quad's 4 slices (overlaps cross-quad PCIe flight!)
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    uint4* my_quad_out = full_out + static_cast<size_t>(quad * kQuadSize) * slice_vecs;
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.stage0[slot][0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.stage0[slot][1]);
    const uint4* p2 = reinterpret_cast<const uint4*>(peers.stage0[slot][2]);
    const uint4* p3 = reinterpret_cast<const uint4*>(peers.stage0[slot][3]);
    for (size_t i = start + tid; i < end; i += nthreads) {
        my_quad_out[0 * slice_vecs + i] = p0[i];
        my_quad_out[1 * slice_vecs + i] = p1[i];
        my_quad_out[2 * slice_vecs + i] = p2[i];
        my_quad_out[3 * slice_vecs + i] = p3[i];
    }

    // Phase 3: Wait for cross-quad peer's POSTED write -> copy into NVLink stage1 & signal flag1
    if (tid == 0) {
        while (!epoch_reached(ld_acquire_sys(h_local_flag + bid), xq_target)) {}
    }
    __syncthreads();

    uint4* my_stage1 = reinterpret_cast<uint4*>(peers.stage1[slot][qrank]);
    const uint4* local_in_h = reinterpret_cast<const uint4*>(xq_slot == 0 ? h_local_inbox0 : h_local_inbox1);
    for (size_t i = start + tid; i < end; i += nthreads) {
        my_stage1[i] = local_in_h[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag1[qrank] + bid, target);
    }

    // Phase 4: Wait for intra-quad peers' stage1 & gather peer quad's 4 slices
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag1[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    uint4* peer_quad_out = full_out + static_cast<size_t>((1 - quad) * kQuadSize) * slice_vecs;
    const uint4* q0 = reinterpret_cast<const uint4*>(peers.stage1[slot][0]);
    const uint4* q1 = reinterpret_cast<const uint4*>(peers.stage1[slot][1]);
    const uint4* q2 = reinterpret_cast<const uint4*>(peers.stage1[slot][2]);
    const uint4* q3 = reinterpret_cast<const uint4*>(peers.stage1[slot][3]);
    for (size_t i = start + tid; i < end; i += nthreads) {
        peer_quad_out[0 * slice_vecs + i] = q0[i];
        peer_quad_out[1 * slice_vecs + i] = q1[i];
        peer_quad_out[2 * slice_vecs + i] = q2[i];
        peer_quad_out[3 * slice_vecs + i] = q3[i];
    }
    __syncthreads();
    if (tid == 0) {
        blk_epoch[bid] = target;
        xquad_epoch[bid] = xq_target;
    }
}

// ============================================================================
// 4. Vocab-Sharded Global Argmax (8 GPUs, M <= 16 rows, Graph-safe!)
// ============================================================================
struct ValIdx {
    float val;
    int32_t idx;
};

__device__ __forceinline__ ValIdx better_val_idx(ValIdx a, ValIdx b) {
    if (b.val > a.val || (b.val == a.val && b.idx < a.idx)) return b;
    return a;
}

template <typename T>
__global__ void local_vocab_argmax_kernel(
    const T* __restrict__ logits,
    int rows,
    int local_vocab,
    int vocab_offset,
    ValIdx* __restrict__ out_pair) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const T* row_ptr = logits + static_cast<size_t>(row) * local_vocab;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int c = threadIdx.x; c < local_vocab; c += blockDim.x) {
        float v;
        if constexpr (std::is_same_v<T, __half>) {
            v = __half2float(row_ptr[c]);
        } else {
            v = row_ptr[c];
        }
        if (v > best_v) {
            best_v = v;
            best_i = vocab_offset + c;
        }
    }

    // Warp reduce
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(mask, best_v, off);
        int32_t oi = __shfl_down_sync(mask, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[32];
    __shared__ int32_t s_i[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        best_v = (lane < nwarps) ? s_v[lane] : -FLT_MAX;
        best_i = (lane < nwarps) ? s_i[lane] : 0x7fffffff;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(mask, best_v, off);
            int32_t oi = __shfl_down_sync(mask, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_pair[row] = ValIdx{best_v, best_i};
        }
    }
}

// Single-block (32-thread) 8-GPU exact argmax reduction over up to 16 rows
__global__ void dual_quad_argmax_reduce_kernel(
    const ValIdx* __restrict__ local_pairs,
    int rows,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0,
    void* h_remote_outbox1,
    void* h_local_inbox0,
    void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ d_tiny_epoch,
    int32_t* __restrict__ global_ids_out) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_target;
    if (tid == 0) s_target = (*d_tiny_epoch) + 1u;
    __syncthreads();
    const uint32_t target = s_target;
    const int slot = static_cast<int>(target & 1u);
    constexpr int kTinyFlagIdx = kMaxCollectiveBlocks - 1;

    ValIdx* my_tiny = reinterpret_cast<ValIdx*>(peers.tiny_stage[slot][qrank]);
    if (tid < rows) {
        my_tiny[tid] = local_pairs[tid];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + kTinyFlagIdx, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + kTinyFlagIdx;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    ValIdx qbest{-FLT_MAX, 0x7fffffff};
    if (tid < rows) {
        for (int q = 0; q < kQuadSize; ++q) {
            ValIdx v = reinterpret_cast<const ValIdx*>(peers.tiny_stage[slot][q])[tid];
            qbest = better_val_idx(qbest, v);
        }
        ValIdx* remote_out = reinterpret_cast<ValIdx*>(slot == 0 ? h_remote_outbox0 : h_remote_outbox1);
        remote_out[tid] = qbest;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(h_remote_flag, target);
        while (!epoch_reached(ld_acquire_sys(h_local_flag), target)) {}
    }
    __syncthreads();
    if (tid < rows) {
        const ValIdx* local_in = reinterpret_cast<const ValIdx*>(slot == 0 ? h_local_inbox0 : h_local_inbox1);
        ValIdx gbest = better_val_idx(qbest, local_in[tid]);
        global_ids_out[tid] = gbest.idx;
    }
    __syncthreads();
    if (tid == 0) {
        *d_tiny_epoch = target;
    }
}

// ============================================================================
// 4b. Fused DSpark Markov Greedy & Stochastic Gumbel-Max Steps
// ============================================================================
constexpr int kMarkovArgmaxBlocks = 160; // 2 CTAs/SM on 80 V100 SMs!

template <bool Stochastic>
__global__ void markov_bias_block_step_kernel(
    const __half* __restrict__ base_logits, // [local_vocab]
    const __half* __restrict__ markov_w1,   // [201216, 256]
    const __half* __restrict__ markov_w2,   // [local_vocab, 256]
    const int32_t* __restrict__ d_prev_tok, // [1]
    const float* __restrict__ d_inv_temp,   // [1] (used when Stochastic)
    const uint64_t* __restrict__ d_seed,    // [1] (used when Stochastic)
    int step_idx,
    int local_vocab,
    int vocab_offset,
    float* __restrict__ out_scaled_logits,  // [local_vocab] (used when Stochastic)
    ValIdx* __restrict__ block_out) {       // [kMarkovArgmaxBlocks]
    __shared__ uint4 s_emb[32];
    __shared__ float s_inv_temp;
    __shared__ uint64_t s_seed;
    const int tid = threadIdx.x; // 0..255
    if (tid < 32) {
        int tok = d_prev_tok[0];
        if (tok < 0 || tok >= kVocabSize) tok = 0;
        s_emb[tid] = __ldg(reinterpret_cast<const uint4*>(
            markov_w1 + static_cast<size_t>(tok) * kDsparkMarkovRank) + tid);
    }
    if constexpr (Stochastic) {
        if (tid == 0) {
            s_inv_temp = d_inv_temp[0];
            s_seed = d_seed[0];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;
    const float inv_temp = Stochastic ? s_inv_temp : 1.0f;
    const uint64_t seed = Stochastic ? s_seed : 0ULL;

    // Unpack prev_embed slice ONCE into registers (reused across ~20 rows!)
    uint4 ev = s_emb[lane];
    const __half2* eh = reinterpret_cast<const __half2*>(&ev);
    float2 ef0 = __half22float2(eh[0]);
    float2 ef1 = __half22float2(eh[1]);
    float2 ef2 = __half22float2(eh[2]);
    float2 ef3 = __half22float2(eh[3]);

    float best_v = -FLT_MAX;
    int32_t best_i = 0x7fffffff;
    unsigned mask = 0xffffffffu;

    for (int n = global_warp; n < local_vocab; n += total_warps) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(
            markov_w2 + static_cast<size_t>(n) * kDsparkMarkovRank) + lane);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]);
        float2 wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]);
        float2 wf3 = __half22float2(wh[3]);
        float acc = fmaf(ef0.x, wf0.x, ef0.y * wf0.y);
        acc = fmaf(ef1.x, wf1.x, fmaf(ef1.y, wf1.y, acc));
        acc = fmaf(ef2.x, wf2.x, fmaf(ef2.y, wf2.y, acc));
        acc = fmaf(ef3.x, wf3.x, fmaf(ef3.y, wf3.y, acc));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
        if (lane == 0) {
            float raw = __half2float(base_logits[n]) + acc;
            int32_t gid = vocab_offset + n;
            float sc;
            if constexpr (Stochastic) {
                float z = raw * inv_temp;
                out_scaled_logits[n] = z;
                uint64_t ctr = (static_cast<uint64_t>(step_idx) << 32) | static_cast<uint32_t>(gid);
                sc = z + rng_gumbel_f32(seed, ctr);
            } else {
                sc = raw;
            }
            if (sc > best_v || (sc == best_v && gid < best_i)) {
                best_v = sc;
                best_i = gid;
            }
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? s_i[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(mask, v, off);
            int32_t oi = __shfl_down_sync(mask, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) block_out[blockIdx.x] = ValIdx{v, idx};
    }
}

__global__ void dual_quad_markov_argmax_reduce_kernel(
    const ValIdx* __restrict__ block_pairs,
    int num_blocks,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0,
    void* h_remote_outbox1,
    void* h_local_inbox0,
    void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ d_tiny_epoch,
    int32_t* __restrict__ global_id_out) {
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    ValIdx best = (tid < num_blocks) ? block_pairs[tid] : ValIdx{-FLT_MAX, 0x7fffffff};
    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ValIdx o{__shfl_down_sync(mask, best.val, off), __shfl_down_sync(mask, best.idx, off)};
        best = better_val_idx(best, o);
    }
    __shared__ ValIdx s_w[8];
    __shared__ uint32_t s_target;
    if (lane == 0) s_w[warp] = best;
    if (tid == 0) s_target = (*d_tiny_epoch) + 1u;
    __syncthreads();

    if (warp == 0) {
        ValIdx v = (lane < 8) ? s_w[lane] : ValIdx{-FLT_MAX, 0x7fffffff};
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            ValIdx o{__shfl_down_sync(mask, v.val, off), __shfl_down_sync(mask, v.idx, off)};
            v = better_val_idx(v, o);
        }
        const uint32_t target = s_target;
        const int slot = static_cast<int>(target & 1u);
        constexpr int kTinyFlagIdx = kMaxCollectiveBlocks - 1;
        if (lane == 0) {
            reinterpret_cast<ValIdx*>(peers.tiny_stage[slot][qrank])[0] = v;
            __threadfence_system();
            st_release_sys(peers.flag0[qrank] + kTinyFlagIdx, target);
        }
        if (lane < kQuadSize && lane != qrank) {
            const uint32_t* pf = peers.flag0[lane] + kTinyFlagIdx;
            while (!epoch_reached(ld_acquire_sys(pf), target)) {}
        }
        __syncwarp();
        if (lane == 0) {
            ValIdx qbest{-FLT_MAX, 0x7fffffff};
#pragma unroll
            for (int q = 0; q < kQuadSize; ++q) {
                qbest = better_val_idx(qbest, reinterpret_cast<const ValIdx*>(peers.tiny_stage[slot][q])[0]);
            }
            ValIdx* remote_out = reinterpret_cast<ValIdx*>(slot == 0 ? h_remote_outbox0 : h_remote_outbox1);
            remote_out[0] = qbest;
            __threadfence_system();
            st_release_sys(h_remote_flag, target);
            while (!epoch_reached(ld_acquire_sys(h_local_flag), target)) {}
            const ValIdx* local_in = reinterpret_cast<const ValIdx*>(slot == 0 ? h_local_inbox0 : h_local_inbox1);
            ValIdx gbest = better_val_idx(qbest, local_in[0]);
            global_id_out[0] = gbest.idx;
            *d_tiny_epoch = target;
        }
    }
}

// ============================================================================
// 4c. Tiny 8-GPU Scalar AllReduce / AllGather (<= 32 elems, symmetric 4-pair)
// ============================================================================
enum TinyOp { TINY_FP32_MAX = 0, TINY_FP32_SUM = 1, TINY_INT32_SUM = 2 };

template <typename T, int Op>
__global__ void dual_quad_tiny_allreduce_kernel(
    const T* __restrict__ d_in,
    T* __restrict__ d_out,
    int count,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0,
    void* h_remote_outbox1,
    void* h_local_inbox0,
    void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ d_tiny_epoch) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_target;
    if (tid == 0) s_target = (*d_tiny_epoch) + 1u;
    __syncthreads();
    const uint32_t target = s_target;
    const int slot = static_cast<int>(target & 1u);
    constexpr int kTinyFlagIdx = kMaxCollectiveBlocks - 1;

    T* my_tiny = reinterpret_cast<T*>(peers.tiny_stage[slot][qrank]);
    if (tid < count) my_tiny[tid] = d_in[tid];
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + kTinyFlagIdx, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + kTinyFlagIdx;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    T qval{};
    if (tid < count) {
        qval = reinterpret_cast<const T*>(peers.tiny_stage[slot][0])[tid];
        for (int q = 1; q < kQuadSize; ++q) {
            T v = reinterpret_cast<const T*>(peers.tiny_stage[slot][q])[tid];
            if constexpr (Op == TINY_FP32_MAX) {
                qval = fmaxf(qval, v);
            } else {
                qval = qval + v;
            }
        }
        T* remote_out = reinterpret_cast<T*>(slot == 0 ? h_remote_outbox0 : h_remote_outbox1);
        remote_out[tid] = qval;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(h_remote_flag, target);
        while (!epoch_reached(ld_acquire_sys(h_local_flag), target)) {}
    }
    __syncthreads();
    if (tid < count) {
        T peer_v = reinterpret_cast<const T*>(slot == 0 ? h_local_inbox0 : h_local_inbox1)[tid];
        if constexpr (Op == TINY_FP32_MAX) {
            d_out[tid] = fmaxf(qval, peer_v);
        } else {
            d_out[tid] = qval + peer_v;
        }
    }
    __syncthreads();
    if (tid == 0) *d_tiny_epoch = target;
}

__global__ void dual_quad_tiny_allgather_fp32_kernel(
    const float* __restrict__ d_in,
    float* __restrict__ d_out_8x,
    int count_per_rank, // <= 8
    int quad,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0,
    void* h_remote_outbox1,
    void* h_local_inbox0,
    void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ d_tiny_epoch) {
    const int tid = threadIdx.x; // 0..63
    const int quad_elems = kQuadSize * count_per_rank;
    __shared__ uint32_t s_target;
    if (tid == 0) s_target = (*d_tiny_epoch) + 1u;
    __syncthreads();
    const uint32_t target = s_target;
    const int slot = static_cast<int>(target & 1u);
    constexpr int kTinyFlagIdx = kMaxCollectiveBlocks - 1;

    float* my_tiny = reinterpret_cast<float*>(peers.tiny_stage[slot][qrank]);
    if (tid < count_per_rank) my_tiny[tid] = d_in[tid];
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + kTinyFlagIdx, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + kTinyFlagIdx;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    float* remote_out = reinterpret_cast<float*>(slot == 0 ? h_remote_outbox0 : h_remote_outbox1);
    if (tid < quad_elems) {
        int q = tid / count_per_rank;
        int c = tid % count_per_rank;
        float v = reinterpret_cast<const float*>(peers.tiny_stage[slot][q])[c];
        remote_out[tid] = v;
        d_out_8x[quad * quad_elems + tid] = v;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(h_remote_flag, target);
        while (!epoch_reached(ld_acquire_sys(h_local_flag), target)) {}
    }
    __syncthreads();
    const float* local_in = reinterpret_cast<const float*>(slot == 0 ? h_local_inbox0 : h_local_inbox1);
    if (tid < quad_elems) {
        d_out_8x[(1 - quad) * quad_elems + tid] = local_in[tid];
    }
    __syncthreads();
    if (tid == 0) *d_tiny_epoch = target;
}

// ============================================================================
// 5. Large 2-Shot 3-Peer NVLink2 Collectives (for Prefill > 512 KB, up to 32 MB)
// ============================================================================
__global__ void quad_copy_to_p2p_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    size_t vec_count,
    uint32_t* __restrict__ my_flag,
    uint32_t* __restrict__ d_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;
    const size_t start = (vec_count * bid) / nblocks;
    const size_t end   = (vec_count * (bid + 1)) / nblocks;
    for (size_t i = start + tid; i < end; i += nthreads) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t target = d_epoch[bid] + 1u;
        __threadfence_system();
        st_release_sys(my_flag + bid, target);
        d_epoch[bid] = target;
    }
}

template <bool UseRsFlag>
__global__ void quad_rs_3peer_fp16_kernel(
    size_t quarter_vecs,
    int qrank,
    QuadPeerTable peers,
    uint32_t* __restrict__ my_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    // Wait for all 3 peers' copy_to_p2p to finish on this block
    __shared__ uint32_t s_target;
    if (tid == 0) s_target = my_epoch[bid];
    __syncthreads();
    const uint32_t target = s_target;
    uint32_t* const* flags = UseRsFlag ? peers.rs_flag : peers.large_flag;
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = flags[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    const size_t q_base = static_cast<size_t>(qrank) * quarter_vecs;
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.large_full[0]) + q_base;
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.large_full[1]) + q_base;
    const uint4* p2 = reinterpret_cast<const uint4*>(peers.large_full[2]) + q_base;
    const uint4* p3 = reinterpret_cast<const uint4*>(peers.large_full[3]) + q_base;
    uint4* dst = reinterpret_cast<uint4*>(peers.large_local[qrank]);

    const size_t start = (quarter_vecs * bid) / nblocks;
    const size_t end   = (quarter_vecs * (bid + 1)) / nblocks;
    for (size_t i = start + tid; i < end; i += nthreads) {
        dst[i] = sum4_half8(p0[i], p1[i], p2[i], p3[i]);
    }
}

// Add peer quarter (optional) + signal + 3-peer NVLink2 AllGather into buf
__global__ void quad_add_ag_3peer_fp16_kernel(
    __half* __restrict__ buf,
    const __half* __restrict__ peer_quarter, // nullptr for Quad-AR4 only!
    size_t quarter_vecs,
    int qrank,
    QuadPeerTable peers,
    uint32_t* __restrict__ my_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_target;
    if (tid == 0) s_target = my_epoch[bid] + 1u;
    __syncthreads();
    const uint32_t target = s_target;

    const size_t start = (quarter_vecs * bid) / nblocks;
    const size_t end   = (quarter_vecs * (bid + 1)) / nblocks;

    uint4* my_q = reinterpret_cast<uint4*>(peers.large_local[qrank]);
    if (peer_quarter != nullptr) {
        const uint4* pq = reinterpret_cast<const uint4*>(peer_quarter);
        for (size_t i = start + tid; i < end; i += nthreads) {
            my_q[i] = add_half8(my_q[i], pq[i]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.large_flag[qrank] + bid, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.large_flag[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    uint4* g_buf = reinterpret_cast<uint4*>(buf);
    const uint4* q0 = reinterpret_cast<const uint4*>(peers.large_local[0]);
    const uint4* q1 = reinterpret_cast<const uint4*>(peers.large_local[1]);
    const uint4* q2 = reinterpret_cast<const uint4*>(peers.large_local[2]);
    const uint4* q3 = reinterpret_cast<const uint4*>(peers.large_local[3]);
    for (size_t i = start + tid; i < end; i += nthreads) {
        g_buf[0 * quarter_vecs + i] = q0[i];
        g_buf[1 * quarter_vecs + i] = q1[i];
        g_buf[2 * quarter_vecs + i] = q2[i];
        g_buf[3 * quarter_vecs + i] = q3[i];
    }
    __syncthreads();
    // Trailing intra-quad read-done barrier so fast peers never overwrite large_local before slow peers finish reading!
    if (tid == 0) {
        st_release_sys(peers.large_flag[qrank] + bid, target + 1u);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.large_flag[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target + 1u)) {}
    }
    __syncthreads();
    if (tid == 0) {
        my_epoch[bid] = target + 1u;
    }
}

// Large 2D AllGather inside Quad: [rows, local_cols] -> [rows, 4*local_cols]
__global__ void quad_ag_2d_large_kernel(
    const __half* __restrict__ local_in,
    __half* __restrict__ full_out,
    int rows,
    int local_vecs,
    int qrank,
    QuadPeerTable peers,
    uint32_t* __restrict__ my_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_target;
    if (tid == 0) s_target = my_epoch[bid] + 1u;
    __syncthreads();
    const uint32_t target = s_target;

    const size_t total_local = static_cast<size_t>(rows) * local_vecs;
    const size_t start = (total_local * bid) / nblocks;
    const size_t end   = (total_local * (bid + 1)) / nblocks;

    uint4* my_dst = reinterpret_cast<uint4*>(peers.large_local[qrank]);
    const uint4* g_in = reinterpret_cast<const uint4*>(local_in);
    for (size_t i = start + tid; i < end; i += nthreads) {
        my_dst[i] = g_in[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.large_flag[qrank] + bid, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.large_flag[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    uint4* g_out = reinterpret_cast<uint4*>(full_out);
    const uint4* p0 = reinterpret_cast<const uint4*>(peers.large_local[0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(peers.large_local[1]);
    const uint4* p2 = reinterpret_cast<const uint4*>(peers.large_local[2]);
    const uint4* p3 = reinterpret_cast<const uint4*>(peers.large_local[3]);
    const int full_vecs = local_vecs * kQuadSize;
    for (size_t i = start + tid; i < end; i += nthreads) {
        int r = static_cast<int>(i / local_vecs);
        int c = static_cast<int>(i % local_vecs);
        size_t out_row = static_cast<size_t>(r) * full_vecs;
        g_out[out_row + 0 * local_vecs + c] = p0[i];
        g_out[out_row + 1 * local_vecs + c] = p1[i];
        g_out[out_row + 2 * local_vecs + c] = p2[i];
        g_out[out_row + 3 * local_vecs + c] = p3[i];
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys(peers.large_flag[qrank] + bid, target + 1u);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.large_flag[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target + 1u)) {}
    }
    __syncthreads();
    if (tid == 0) {
        my_epoch[bid] = target + 1u;
    }
}

// Generic 4-GPU Quad AllGather of arbitrary 16-byte-aligned byte slices (for 8-GPU AllGather)
template <bool UseFullBuf>
__global__ void quad_ag_bytes_kernel(
    const uint4* __restrict__ local_in,
    uint4* __restrict__ full_out,
    size_t slice_vecs,
    int qrank,
    QuadPeerTable peers,
    uint32_t* __restrict__ my_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_target;
    if (tid == 0) s_target = my_epoch[bid] + 1u;
    __syncthreads();
    const uint32_t target = s_target;

    const size_t start = (slice_vecs * bid) / nblocks;
    const size_t end   = (slice_vecs * (bid + 1)) / nblocks;
    void* const* buf_table = UseFullBuf ? peers.large_full : peers.large_local;
    uint4* my_dst = reinterpret_cast<uint4*>(buf_table[qrank]);
    for (size_t i = start + tid; i < end; i += nthreads) {
        my_dst[i] = local_in[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.large_flag[qrank] + bid, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.large_flag[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    const uint4* p0 = reinterpret_cast<const uint4*>(buf_table[0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(buf_table[1]);
    const uint4* p2 = reinterpret_cast<const uint4*>(buf_table[2]);
    const uint4* p3 = reinterpret_cast<const uint4*>(buf_table[3]);
    for (size_t i = start + tid; i < end; i += nthreads) {
        full_out[0 * slice_vecs + i] = p0[i];
        full_out[1 * slice_vecs + i] = p1[i];
        full_out[2 * slice_vecs + i] = p2[i];
        full_out[3 * slice_vecs + i] = p3[i];
    }
    __syncthreads();
    if (tid == 0) {
        my_epoch[bid] = target;
    }
}

constexpr int kLargeCommBlocks = 32;

} // namespace

SmallPeerTable make_small_peer_table(const DualQuadRuntime& rt, int rank) {
    SmallPeerTable t{};
    int base = quad_of(rank) * kQuadSize;
    for (int i = 0; i < kQuadSize; ++i) {
        const auto& c = rt.gpu(base + i).comm;
        for (int s = 0; s < kNumPingPongSlots; ++s) {
            t.stage0[s][i]     = c.d_small_stage0[s];
            t.stage1[s][i]     = c.d_small_stage1[s];
            t.tiny_stage[s][i] = c.d_tiny_stage[s];
        }
        t.flag0[i] = c.d_quad_flag0;
        t.flag1[i] = c.d_quad_flag1;
    }
    return t;
}

void quad_allreduce_fp16_small(const DualQuadRuntime& rt, int rank,
                               __half* buf, size_t count, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    ar4_oneshot_fp16_kernel<<<kSmallCommBlocks, 256, 0, stream>>>(
        buf, count / 8, g.qrank, peers, g.comm.d_blk_epoch);
}

void quad_allgather_2d_fp16_small(const DualQuadRuntime& rt, int rank,
                                  const __half* local_in, __half* full_out,
                                  int rows, int local_cols, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    ag4_2d_fp16_kernel<<<kSmallCommBlocks, 256, 0, stream>>>(
        local_in, full_out, rows, local_cols / 8, g.qrank, peers, g.comm.d_blk_epoch);
}

void dual_quad_allreduce_fp16_small(const DualQuadRuntime& rt, int rank,
                                    __half* buf, size_t count, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    dual_quad_ar8_fused_vec_kernel<false><<<kSmallCommBlocks, 256, 0, stream>>>(
        reinterpret_cast<uint4*>(buf), count / 8, g.qrank, peers,
        g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
        g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
        g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
        g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
}

void dual_quad_allreduce_bins_small(const DualQuadRuntime& rt, int rank,
                                    BinSumCnt* buf, size_t num_bins, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    dual_quad_ar8_fused_vec_kernel<true><<<kSmallCommBlocks, 256, 0, stream>>>(
        reinterpret_cast<uint4*>(buf), num_bins / 2, g.qrank, peers,
        g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
        g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
        g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
        g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
}

void dual_quad_allgather_small_bytes(const DualQuadRuntime& rt, int rank,
                                     const void* local_in, void* full_out,
                                     size_t slice_bytes, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    dual_quad_ag8_small_bytes_kernel<<<kSmallCommBlocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(local_in),
        reinterpret_cast<uint4*>(full_out),
        slice_bytes / sizeof(uint4), g.quad, g.qrank, peers,
        g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
        g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
        g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
        g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
}

void dual_quad_argmax_fp16(const DualQuadRuntime& rt, int rank,
                           const __half* local_logits, int rows, int local_vocab,
                           int32_t* global_ids_out, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    ValIdx* tmp = reinterpret_cast<ValIdx*>(
        static_cast<uint8_t*>(g.comm.d_tiny_stage[0]) + 512);
    local_vocab_argmax_kernel<__half><<<rows, 256, 0, stream>>>(
        local_logits, rows, local_vocab, rank * local_vocab, tmp);
    dual_quad_argmax_reduce_kernel<<<1, 32, 0, stream>>>(
        tmp, rows, g.qrank, peers,
        g.comm.h_tiny_remote_outbox[0], g.comm.h_tiny_remote_outbox[1],
        g.comm.h_tiny_local_inbox[0], g.comm.h_tiny_local_inbox[1],
        g.comm.h_tiny_remote_flag, g.comm.h_tiny_local_flag,
        g.comm.d_tiny_epoch, global_ids_out);
}

void dual_quad_argmax_fp32(const DualQuadRuntime& rt, int rank,
                           const float* local_logits, int rows, int local_vocab,
                           int32_t* global_ids_out, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    ValIdx* tmp = reinterpret_cast<ValIdx*>(
        static_cast<uint8_t*>(g.comm.d_tiny_stage[0]) + 512);
    local_vocab_argmax_kernel<float><<<rows, 256, 0, stream>>>(
        local_logits, rows, local_vocab, rank * local_vocab, tmp);
    dual_quad_argmax_reduce_kernel<<<1, 32, 0, stream>>>(
        tmp, rows, g.qrank, peers,
        g.comm.h_tiny_remote_outbox[0], g.comm.h_tiny_remote_outbox[1],
        g.comm.h_tiny_local_inbox[0], g.comm.h_tiny_local_inbox[1],
        g.comm.h_tiny_remote_flag, g.comm.h_tiny_local_flag,
        g.comm.d_tiny_epoch, global_ids_out);
}

void dual_quad_markov_greedy_step(const DualQuadRuntime& rt, int rank,
                                  const __half* base_logits,
                                  const __half* markov_w1,
                                  const __half* markov_w2,
                                  const int32_t* d_prev_tok,
                                  int local_vocab,
                                  int32_t* d_out_tok,
                                  cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    ValIdx* tmp = reinterpret_cast<ValIdx*>(g.comm.d_large_peer[0]);
    markov_bias_block_step_kernel<false><<<kMarkovArgmaxBlocks, 256, 0, stream>>>(
        base_logits, markov_w1, markov_w2, d_prev_tok,
        nullptr, nullptr, 0, local_vocab, rank * local_vocab, nullptr, tmp);
    dual_quad_markov_argmax_reduce_kernel<<<1, 256, 0, stream>>>(
        tmp, kMarkovArgmaxBlocks, g.qrank, peers,
        g.comm.h_tiny_remote_outbox[0], g.comm.h_tiny_remote_outbox[1],
        g.comm.h_tiny_local_inbox[0], g.comm.h_tiny_local_inbox[1],
        g.comm.h_tiny_remote_flag, g.comm.h_tiny_local_flag,
        g.comm.d_tiny_epoch, d_out_tok);
}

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
                                      cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    ValIdx* tmp = reinterpret_cast<ValIdx*>(g.comm.d_large_peer[0]);
    markov_bias_block_step_kernel<true><<<kMarkovArgmaxBlocks, 256, 0, stream>>>(
        base_logits, markov_w1, markov_w2, d_prev_tok,
        d_inv_temp, d_seed, step_idx, local_vocab, rank * local_vocab, out_scaled_logits, tmp);
    dual_quad_markov_argmax_reduce_kernel<<<1, 256, 0, stream>>>(
        tmp, kMarkovArgmaxBlocks, g.qrank, peers,
        g.comm.h_tiny_remote_outbox[0], g.comm.h_tiny_remote_outbox[1],
        g.comm.h_tiny_local_inbox[0], g.comm.h_tiny_local_inbox[1],
        g.comm.h_tiny_remote_flag, g.comm.h_tiny_local_flag,
        g.comm.d_tiny_epoch, d_out_tok);
}

void dual_quad_tiny_allreduce_fp32_max(const DualQuadRuntime& rt, int rank,
                                       const float* d_in, float* d_out, int count,
                                       cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    dual_quad_tiny_allreduce_kernel<float, TINY_FP32_MAX><<<1, 32, 0, stream>>>(
        d_in, d_out, count, g.qrank, peers,
        g.comm.h_tiny_remote_outbox[0], g.comm.h_tiny_remote_outbox[1],
        g.comm.h_tiny_local_inbox[0], g.comm.h_tiny_local_inbox[1],
        g.comm.h_tiny_remote_flag, g.comm.h_tiny_local_flag,
        g.comm.d_tiny_epoch);
}

void dual_quad_tiny_allreduce_fp32_sum(const DualQuadRuntime& rt, int rank,
                                       const float* d_in, float* d_out, int count,
                                       cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    dual_quad_tiny_allreduce_kernel<float, TINY_FP32_SUM><<<1, 32, 0, stream>>>(
        d_in, d_out, count, g.qrank, peers,
        g.comm.h_tiny_remote_outbox[0], g.comm.h_tiny_remote_outbox[1],
        g.comm.h_tiny_local_inbox[0], g.comm.h_tiny_local_inbox[1],
        g.comm.h_tiny_remote_flag, g.comm.h_tiny_local_flag,
        g.comm.d_tiny_epoch);
}

void dual_quad_tiny_allreduce_int32_sum(const DualQuadRuntime& rt, int rank,
                                        const int32_t* d_in, int32_t* d_out, int count,
                                        cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    dual_quad_tiny_allreduce_kernel<int32_t, TINY_INT32_SUM><<<1, 32, 0, stream>>>(
        d_in, d_out, count, g.qrank, peers,
        g.comm.h_tiny_remote_outbox[0], g.comm.h_tiny_remote_outbox[1],
        g.comm.h_tiny_local_inbox[0], g.comm.h_tiny_local_inbox[1],
        g.comm.h_tiny_remote_flag, g.comm.h_tiny_local_flag,
        g.comm.d_tiny_epoch);
}

void dual_quad_tiny_allgather_fp32(const DualQuadRuntime& rt, int rank,
                                   const float* d_in, float* d_out_8x, int count_per_rank,
                                   cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    dual_quad_tiny_allgather_fp32_kernel<<<1, 64, 0, stream>>>(
        d_in, d_out_8x, count_per_rank, g.quad, g.qrank, peers,
        g.comm.h_tiny_remote_outbox[0], g.comm.h_tiny_remote_outbox[1],
        g.comm.h_tiny_local_inbox[0], g.comm.h_tiny_local_inbox[1],
        g.comm.h_tiny_remote_flag, g.comm.h_tiny_local_flag,
        g.comm.d_tiny_epoch);
}

void quad_allreduce_fp16(DualQuadRuntime& rt, int rank,
                         __half* buf, size_t count, int mb_slot, cudaStream_t stream) {
    const size_t bytes = count * sizeof(__half);
    if (bytes <= kSmallCollectiveMaxBytes) {
        quad_allreduce_fp16_small(rt, rank, buf, count, stream);
        return;
    }
    auto& g = rt.gpu(rank);
    const int slot = mb_slot & 1;
    QuadPeerTable peers = rt.quad_peers(rank, slot);
    const size_t vecs = count / 8;
    const size_t qvecs = vecs / kQuadSize;
    quad_copy_to_p2p_kernel<<<kLargeCommBlocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(buf),
        reinterpret_cast<uint4*>(g.comm.d_large_full[slot]),
        vecs, g.comm.d_large_flag, g.comm.d_large_epoch);
    quad_rs_3peer_fp16_kernel<false><<<kLargeCommBlocks, 256, 0, stream>>>(
        qvecs, g.qrank, peers, g.comm.d_large_epoch);
    quad_add_ag_3peer_fp16_kernel<<<kLargeCommBlocks, 256, 0, stream>>>(
        buf, nullptr, qvecs, g.qrank, peers, g.comm.d_large_epoch);
}

void quad_allgather_2d_fp16(DualQuadRuntime& rt, int rank,
                            const __half* local_in, __half* full_out,
                            int rows, int local_cols, int mb_slot, cudaStream_t stream) {
    const size_t local_bytes = static_cast<size_t>(rows) * local_cols * sizeof(__half);
    if (local_bytes <= kSmallCollectiveMaxBytes) {
        quad_allgather_2d_fp16_small(rt, rank, local_in, full_out, rows, local_cols, stream);
        return;
    }
    auto& g = rt.gpu(rank);
    const int slot = mb_slot & 1;
    QuadPeerTable peers = rt.quad_peers(rank, slot);
    quad_ag_2d_large_kernel<<<kLargeCommBlocks, 256, 0, stream>>>(
        local_in, full_out, rows, local_cols / 8, g.qrank, peers, g.comm.d_large_epoch);
}

void dual_quad_ar8_large_rs_d2h(DualQuadRuntime& rt, int rank,
                                const __half* buf, size_t count, int mb_slot) {
    auto& g = rt.gpu(rank);
    auto& peer = rt.gpu(g.peer_rank);
    const int slot = mb_slot & 1;
    QuadPeerTable peers = rt.quad_peers(rank, slot);
    const size_t vecs = count / 8;
    const size_t qvecs = vecs / kQuadSize;
    const size_t slice_bytes = qvecs * sizeof(uint4);

    // Stage 1: Copy to P2P mirror + 3-peer NVLink2 ReduceScatter on compute_stream
    quad_copy_to_p2p_kernel<<<kLargeCommBlocks, 256, 0, g.compute_stream>>>(
        reinterpret_cast<const uint4*>(buf),
        reinterpret_cast<uint4*>(g.comm.d_large_full[slot]),
        vecs, g.comm.d_large_flag, g.comm.d_large_epoch);
    quad_rs_3peer_fp16_kernel<false><<<kLargeCommBlocks, 256, 0, g.compute_stream>>>(
        qvecs, g.qrank, peers, g.comm.d_large_epoch);
    CHECK_CUDA(cudaEventRecord(g.ev_rs_done[slot], g.compute_stream));

    // Stage 2a: Full-duplex pipelined D2H on d2h_stream
    CHECK_CUDA(cudaStreamWaitEvent(g.d2h_stream, g.ev_rs_done[slot], 0));
    uint8_t* dst_base = static_cast<uint8_t*>(g.comm.h_large_remote_outbox[slot]);
    const uint8_t* src_base = static_cast<const uint8_t*>(g.comm.d_large_local[slot]);
    for (int c = 0; c < kDmaChunks; ++c) {
        size_t off = (slice_bytes * c) / kDmaChunks;
        size_t end = (slice_bytes * (c + 1)) / kDmaChunks;
        size_t len = end - off;
        CHECK_CUDA(cudaStreamWaitEvent(g.d2h_stream, peer.ev_h2d_chunk[slot][c], 0));
        if (len > 0) {
            CHECK_CUDA(cudaMemcpyAsync(dst_base + off, src_base + off,
                                       len, cudaMemcpyDeviceToHost, g.d2h_stream));
        }
        CHECK_CUDA(cudaEventRecord(g.ev_d2h_chunk[slot][c], g.d2h_stream));
    }
    CHECK_CUDA(cudaEventRecord(g.ev_d2h_done[slot], g.d2h_stream));
}

void dual_quad_ar8_large_enqueue_h2d(DualQuadRuntime& rt, int rank,
                                     size_t count, int mb_slot) {
    auto& g = rt.gpu(rank);
    auto& peer = rt.gpu(g.peer_rank);
    const int slot = mb_slot & 1;
    const size_t qvecs = (count / 8) / kQuadSize;
    const size_t slice_bytes = qvecs * sizeof(uint4);

    // Stage 2b: Full-duplex pipelined H2D on h2d_stream!
    uint8_t* dst_base = static_cast<uint8_t*>(g.comm.d_large_peer[slot]);
    const uint8_t* src_base = static_cast<const uint8_t*>(g.comm.h_large_local_inbox[slot]);
    for (int c = 0; c < kDmaChunks; ++c) {
        size_t off = (slice_bytes * c) / kDmaChunks;
        size_t end = (slice_bytes * (c + 1)) / kDmaChunks;
        size_t len = end - off;
        CHECK_CUDA(cudaStreamWaitEvent(g.h2d_stream, peer.ev_d2h_chunk[slot][c], 0));
        if (len > 0) {
            CHECK_CUDA(cudaMemcpyAsync(dst_base + off, src_base + off,
                                       len, cudaMemcpyHostToDevice, g.h2d_stream));
        }
        CHECK_CUDA(cudaEventRecord(g.ev_h2d_chunk[slot][c], g.h2d_stream));
    }
    CHECK_CUDA(cudaEventRecord(g.ev_h2d_done[slot], g.h2d_stream));
}

void dual_quad_ar8_large_ag(DualQuadRuntime& rt, int rank,
                            __half* buf, size_t count, int mb_slot) {
    auto& g = rt.gpu(rank);
    const int slot = mb_slot & 1;
    QuadPeerTable peers = rt.quad_peers(rank, slot);
    const size_t qvecs = (count / 8) / kQuadSize;

    // Stage 3: Wait for BOTH our H2D (d_large_peer ready) AND our own D2H (done reading d_large_local!)
    CHECK_CUDA(cudaStreamWaitEvent(g.compute_stream, g.ev_h2d_done[slot], 0));
    CHECK_CUDA(cudaStreamWaitEvent(g.compute_stream, g.ev_d2h_done[slot], 0));
    quad_add_ag_3peer_fp16_kernel<<<kLargeCommBlocks, 256, 0, g.compute_stream>>>(
        buf, reinterpret_cast<const __half*>(g.comm.d_large_peer[slot]),
        qvecs, g.qrank, peers, g.comm.d_large_epoch);
}

void dual_quad_ar8_large_h2d_ag(DualQuadRuntime& rt, int rank,
                                __half* buf, size_t count, int mb_slot) {
    dual_quad_ar8_large_enqueue_h2d(rt, rank, count, mb_slot);
    dual_quad_ar8_large_ag(rt, rank, buf, count, mb_slot);
}

void dual_quad_allreduce_fp16(DualQuadRuntime& rt, int rank,
                              __half* buf, size_t count, int mb_slot) {
    const size_t bytes = count * sizeof(__half);
    if (bytes <= kSmallCollectiveMaxBytes) {
        dual_quad_allreduce_fp16_small(rt, rank, buf, count, rt.gpu(rank).compute_stream);
        return;
    }
    dual_quad_ar8_large_rs_d2h(rt, rank, buf, count, mb_slot);
    rt.host_barrier(); // ensures peer recorded ev_d2h_chunk before cross-device wait
    dual_quad_ar8_large_enqueue_h2d(rt, rank, count, mb_slot);
    dual_quad_ar8_large_ag(rt, rank, buf, count, mb_slot);
    rt.host_barrier(); // ensures peer recorded ev_h2d_chunk before next call on this slot
}

void dual_quad_allgather_bytes(DualQuadRuntime& rt, int rank,
                               const void* local_in, void* full_out,
                               size_t slice_bytes, int mb_slot) {
    auto& g = rt.gpu(rank);
    auto& peer = rt.gpu(g.peer_rank);
    const int slot = mb_slot & 1;
    const size_t slice_vecs = slice_bytes / sizeof(uint4);
    uint8_t* out_bytes = static_cast<uint8_t*>(full_out);
    uint8_t* my_quad_out   = out_bytes + static_cast<size_t>(g.quad) * 4 * slice_bytes;
    uint8_t* peer_quad_out = out_bytes + static_cast<size_t>(1 - g.quad) * 4 * slice_bytes;

    // Step 1: Full-duplex 8-chunk cross-quad D2H on d2h_stream
    CHECK_CUDA(cudaEventRecord(g.ev_rs_done[slot], g.compute_stream));
    CHECK_CUDA(cudaStreamWaitEvent(g.d2h_stream, g.ev_rs_done[slot], 0));
    uint8_t* d2h_dst = static_cast<uint8_t*>(g.comm.h_large_remote_outbox[slot]);
    const uint8_t* d2h_src = static_cast<const uint8_t*>(local_in);
    for (int c = 0; c < kDmaChunks; ++c) {
        size_t off = (slice_bytes * c) / kDmaChunks;
        size_t end = (slice_bytes * (c + 1)) / kDmaChunks;
        size_t len = end - off;
        CHECK_CUDA(cudaStreamWaitEvent(g.d2h_stream, peer.ev_h2d_chunk[slot][c], 0));
        if (len > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d2h_dst + off, d2h_src + off,
                                       len, cudaMemcpyDeviceToHost, g.d2h_stream));
        }
        CHECK_CUDA(cudaEventRecord(g.ev_d2h_chunk[slot][c], g.d2h_stream));
    }
    CHECK_CUDA(cudaEventRecord(g.ev_d2h_done[slot], g.d2h_stream));

    // Meanwhile, Quad-local AllGather of my quad's 4 slices -> my_quad_out (uses large_full[slot])!
    QuadPeerTable peers = rt.quad_peers(rank, slot);
    quad_ag_bytes_kernel<true><<<kLargeCommBlocks, 256, 0, g.compute_stream>>>(
        reinterpret_cast<const uint4*>(local_in),
        reinterpret_cast<uint4*>(my_quad_out),
        slice_vecs, g.qrank, peers, g.comm.d_large_epoch);

    rt.host_barrier();

    // Step 2: Full-duplex 8-chunk cross-quad H2D on h2d_stream
    uint8_t* h2d_dst = static_cast<uint8_t*>(g.comm.d_large_peer[slot]);
    const uint8_t* h2d_src = static_cast<const uint8_t*>(g.comm.h_large_local_inbox[slot]);
    for (int c = 0; c < kDmaChunks; ++c) {
        size_t off = (slice_bytes * c) / kDmaChunks;
        size_t end = (slice_bytes * (c + 1)) / kDmaChunks;
        size_t len = end - off;
        CHECK_CUDA(cudaStreamWaitEvent(g.h2d_stream, peer.ev_d2h_chunk[slot][c], 0));
        if (len > 0) {
            CHECK_CUDA(cudaMemcpyAsync(h2d_dst + off, h2d_src + off,
                                       len, cudaMemcpyHostToDevice, g.h2d_stream));
        }
        CHECK_CUDA(cudaEventRecord(g.ev_h2d_chunk[slot][c], g.h2d_stream));
    }
    CHECK_CUDA(cudaEventRecord(g.ev_h2d_done[slot], g.h2d_stream));
    CHECK_CUDA(cudaStreamWaitEvent(g.compute_stream, g.ev_h2d_done[slot], 0));
    CHECK_CUDA(cudaStreamWaitEvent(g.compute_stream, g.ev_d2h_done[slot], 0));

    // Step 3: Quad-local AllGather of the 4 received peer-quad slices -> peer_quad_out (uses large_local[slot])!
    quad_ag_bytes_kernel<false><<<kLargeCommBlocks, 256, 0, g.compute_stream>>>(
        reinterpret_cast<const uint4*>(g.comm.d_large_peer[slot]),
        reinterpret_cast<uint4*>(peer_quad_out),
        slice_vecs, g.qrank, peers, g.comm.d_large_epoch);
    rt.host_barrier(); // ensures peer recorded ev_h2d_chunk before next call on this slot
}

// ============================================================================
// Research-Prototype Fused Representation & Topology Collectives
// ============================================================================
namespace {

// Pillar 4 (Decode): 4-CTA Vectorized (float4) Direct-P2P routed_f32 Dual-Quad Reduce (exact FP32!)
// + 32-Byte Scalar sum_sq Quad AR4 + Local-Quarter RMSNorm -> fc2_in [T, 512] FP16!
__global__ void routed_f32_dual_quad_rmsnorm_4cta_kernel(
    P2pQuadPtrs routed_f32_peers,       // [T, 2048] FP32 per quad peer
    const __half* __restrict__ norm_w,  // [2048] FP16
    __half* __restrict__ fc2_in_out,    // [T, 512] FP16
    int T,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0, void* h_remote_outbox1,
    void* h_local_inbox0,   void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ blk_epoch,
    uint32_t* __restrict__ xquad_epoch) {
    const int bid = blockIdx.x;  // 0..3
    const int tid = threadIdx.x; // 0..127 -> 1 float4 (4 floats) * 128 = 512 floats = 1 quarter EXACT!
    const int nblocks = gridDim.x;

    __shared__ uint32_t s_tgt, s_xqt;
    if (tid == 0) {
        uint32_t tg = blk_epoch[bid] + 1u;
        s_tgt = tg;
        s_xqt = xquad_epoch[bid] + 1u;
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + bid, tg);
    }
    __syncthreads();
    const uint32_t target = s_tgt;
    const uint32_t xq_target = s_xqt;
    const int slot = static_cast<int>(target & 1u);
    const int xq_slot = static_cast<int>(xq_target & 1u);

    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    const int t_beg = (T * bid) / nblocks;
    const int t_end = (T * (bid + 1)) / nblocks;
    const int n_tok = t_end - t_beg; // <= 2 for T <= 8!

    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* r_out = reinterpret_cast<float4*>(xq_slot == 0 ? h_remote_outbox0 : h_remote_outbox1);

    // Phase 1+2: Direct P2P float4 sum of my 512-elem quarter in EXACT FP32 -> POSTED PCIe float4 write! (0 stack!)
    const int q_f4_off = qrank * 128 + tid;
    if (n_tok >= 1) {
        const int t = t_beg;
        const size_t off = static_cast<size_t>(t) * 512 + q_f4_off;
        float4 a0 = __ldg(reinterpret_cast<const float4*>(routed_f32_peers.ptr[0]) + off);
        float4 a1 = __ldg(reinterpret_cast<const float4*>(routed_f32_peers.ptr[1]) + off);
        float4 a2 = __ldg(reinterpret_cast<const float4*>(routed_f32_peers.ptr[2]) + off);
        float4 a3 = __ldg(reinterpret_cast<const float4*>(routed_f32_peers.ptr[3]) + off);
        v0 = make_float4((a0.x + a1.x) + (a2.x + a3.x),
                         (a0.y + a1.y) + (a2.y + a3.y),
                         (a0.z + a1.z) + (a2.z + a3.z),
                         (a0.w + a1.w) + (a2.w + a3.w));
        r_out[static_cast<size_t>(t) * 128 + tid] = v0;
    }
    if (n_tok >= 2) {
        const int t = t_beg + 1;
        const size_t off = static_cast<size_t>(t) * 512 + q_f4_off;
        float4 a0 = __ldg(reinterpret_cast<const float4*>(routed_f32_peers.ptr[0]) + off);
        float4 a1 = __ldg(reinterpret_cast<const float4*>(routed_f32_peers.ptr[1]) + off);
        float4 a2 = __ldg(reinterpret_cast<const float4*>(routed_f32_peers.ptr[2]) + off);
        float4 a3 = __ldg(reinterpret_cast<const float4*>(routed_f32_peers.ptr[3]) + off);
        v1 = make_float4((a0.x + a1.x) + (a2.x + a3.x),
                         (a0.y + a1.y) + (a2.y + a3.y),
                         (a0.z + a1.z) + (a2.z + a3.z),
                         (a0.w + a1.w) + (a2.w + a3.w));
        r_out[static_cast<size_t>(t) * 128 + tid] = v1;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(h_remote_flag + bid, xq_target);
        while (!epoch_reached(ld_acquire_sys(h_local_flag + bid), xq_target)) {}
    }
    __syncthreads();

    // Phase 3: Add cross-quad FP32 inbox + reduce 1 scalar sum_sq per token across 128 threads (4 warps)
    const float4* l_in = reinterpret_cast<const float4*>(xq_slot == 0 ? h_local_inbox0 : h_local_inbox1);
    __shared__ float s_w[2][4];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    unsigned mask = 0xffffffffu;

    if (n_tok >= 1) {
        float4 pi = l_in[static_cast<size_t>(t_beg) * 128 + tid];
        v0.x += pi.x; v0.y += pi.y; v0.z += pi.z; v0.w += pi.w;
        float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
        if (lane == 0) s_w[0][warp] = sq;
    }
    if (n_tok >= 2) {
        float4 pi = l_in[static_cast<size_t>(t_beg + 1) * 128 + tid];
        v1.x += pi.x; v1.y += pi.y; v1.z += pi.z; v1.w += pi.w;
        float sq = v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
        if (lane == 0) s_w[1][warp] = sq;
    }
    __syncthreads();

    // Phase 4: Exchange ONLY n_tok floats (<= 8 bytes/CTA, 32 bytes total!) across Quad (1,024x less than AG4!)
    __shared__ float s_inv_rms[2];
    if (warp == 0) {
        if (lane < n_tok) {
            float sq_tot = s_w[lane][0] + s_w[lane][1] + s_w[lane][2] + s_w[lane][3];
            reinterpret_cast<float*>(peers.stage1[slot][qrank])[t_beg + lane] = sq_tot;
        }
        __syncwarp();
        if (lane == 0) {
            __threadfence_system();
            st_release_sys(peers.flag1[qrank] + bid, target);
        }
        if (lane < kQuadSize && lane != qrank) {
            const uint32_t* pf = peers.flag1[lane] + bid;
            while (!epoch_reached(ld_acquire_sys(pf), target)) {}
        }
        __syncwarp();
        if (lane < n_tok) {
            int t = t_beg + lane;
            float tot = reinterpret_cast<const float*>(peers.stage1[slot][0])[t]
                      + reinterpret_cast<const float*>(peers.stage1[slot][1])[t]
                      + reinterpret_cast<const float*>(peers.stage1[slot][2])[t]
                      + reinterpret_cast<const float*>(peers.stage1[slot][3])[t];
            s_inv_rms[lane] = rsqrtf(tot * (1.0f / static_cast<float>(kMoeLatentSize)) + kRmsNormEps);
        }
    }
    __syncthreads();

    // Load my 4 norm weights ONCE & write normalized fc2_in [T, 512] FP16 (uint2 = 4 FP16 coalesced!)
    const uint2 nw_u = __ldg(reinterpret_cast<const uint2*>(norm_w + qrank * 512) + tid);
    const __half2* nwh = reinterpret_cast<const __half2*>(&nw_u);
    float2 nw0 = __half22float2(nwh[0]);
    float2 nw1 = __half22float2(nwh[1]);

    if (n_tok >= 1) {
        const float ir = s_inv_rms[0];
        uint2 out_u;
        __half2* oh = reinterpret_cast<__half2*>(&out_u);
        oh[0] = __floats2half2_rn(v0.x * ir * nw0.x, v0.y * ir * nw0.y);
        oh[1] = __floats2half2_rn(v0.z * ir * nw1.x, v0.w * ir * nw1.y);
        reinterpret_cast<uint2*>(fc2_in_out + static_cast<size_t>(t_beg) * 512)[tid] = out_u;
    }
    if (n_tok >= 2) {
        const float ir = s_inv_rms[1];
        uint2 out_u;
        __half2* oh = reinterpret_cast<__half2*>(&out_u);
        oh[0] = __floats2half2_rn(v1.x * ir * nw0.x, v1.y * ir * nw0.y);
        oh[1] = __floats2half2_rn(v1.z * ir * nw1.x, v1.w * ir * nw1.y);
        reinterpret_cast<uint2*>(fc2_in_out + static_cast<size_t>(t_beg + 1) * 512)[tid] = out_u;
    }
    __syncthreads();
    if (tid == 0) {
        blk_epoch[bid] = target;
        xquad_epoch[bid] = xq_target;
    }
}

// Pillar 4 (Prefill): In-place Add + Full-Row RMSNorm on rank's [rows_per_q, 2048] slice,
// followed by 4x-smaller column-quarter NVLink2 pull directly into fc2_in [T, 512]!
__global__ void quad_large_add_rmsnorm_2048_kernel(
    __half* __restrict__ local_rows,       // [rows_per_q, 2048] (in-place!)
    const __half* __restrict__ peer_rows,  // [rows_per_q, 2048]
    const __half* __restrict__ norm_w,     // [2048]
    int rows_per_q) {
    const int r = blockIdx.x;
    if (r >= rows_per_q) return;
    const int tid = threadIdx.x; // 0..255 -> 1 uint4 (8 FP16) * 256 = 2048 EXACT!
    uint4* lptr = reinterpret_cast<uint4*>(local_rows + static_cast<size_t>(r) * 2048);
    const uint4* pptr = reinterpret_cast<const uint4*>(peer_rows + static_cast<size_t>(r) * 2048);
    const uint4* wptr = reinterpret_cast<const uint4*>(norm_w);

    uint4 lv = lptr[tid];
    uint4 pv = pptr[tid];
    const __half2* lh = reinterpret_cast<const __half2*>(&lv);
    const __half2* ph = reinterpret_cast<const __half2*>(&pv);
    float2 sum_f[4];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __half22float2(lh[j]);
        float2 b = __half22float2(ph[j]);
        // Match FP16 merge + exact RMSNorm
        __half2 m = __floats2half2_rn(a.x + b.x, a.y + b.y);
        float2 f = __half22float2(m);
        sum_f[j] = f;
        sq += f.x * f.x + f.y * f.y;
    }
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(mask, sq, off);
    __shared__ float s_w[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_w[0] = rsqrtf(v * (1.0f / 2048.0f) + kRmsNormEps);
    }
    __syncthreads();
    const float ir = s_w[0];
    uint4 wv = __ldg(wptr + tid);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    uint4 ov;
    __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __half22float2(wh[j]);
        oh[j] = __floats2half2_rn(sum_f[j].x * ir * wf.x, sum_f[j].y * ir * wf.y);
    }
    lptr[tid] = ov;
}

__global__ void quad_large_pull_quarter_512_kernel(
    __half* __restrict__ fc2_in_out, // [T, 512]
    int rows_per_q,
    int qrank,
    QuadPeerTable peers,
    uint32_t* __restrict__ blk_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_tgt;
    if (tid == 0) {
        uint32_t tg = blk_epoch[bid] + 1u;
        s_tgt = tg;
        __threadfence_system();
        st_release_sys(peers.large_flag[qrank] + bid, tg);
    }
    __syncthreads();
    const uint32_t target = s_tgt;
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.large_flag[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    // Each peer p holds rows [p*rows_per_q .. (p+1)*rows_per_q - 1], 2048 cols (256 uint4s/row).
    // Pull ONLY my 512-col quarter (64 uint4s starting at qrank*64)! (4x less NVLink2 traffic!)
    const size_t total_vecs = static_cast<size_t>(rows_per_q) * 64;
    const size_t start = (total_vecs * bid) / nblocks;
    const size_t end   = (total_vecs * (bid + 1)) / nblocks;
    const int col_off = qrank * 64;
    uint4* dst_u4 = reinterpret_cast<uint4*>(fc2_in_out);

    for (size_t i = start + tid; i < end; i += nthreads) {
        const size_t r = i >> 6;
        const size_t c = i & 63;
        const size_t src_idx = r * 256 + col_off + c;
#pragma unroll
        for (int p = 0; p < kQuadSize; ++p) {
            const uint4* sp = reinterpret_cast<const uint4*>(peers.large_local[p]);
            dst_u4[(static_cast<size_t>(p) * rows_per_q + r) * 64 + c] = sp[src_idx];
        }
    }
    __syncthreads();
    // Trailing intra-quad read-done barrier so fast peers never overwrite large_local before slow peers finish reading!
    if (tid == 0) {
        st_release_sys(peers.large_flag[qrank] + bid, target + 1u);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.large_flag[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target + 1u)) {}
    }
    __syncthreads();
    if (tid == 0) blk_epoch[bid] = target + 1u;
}

// Direct-P2P Zero-Stage0-Copy Dual-Quad AR8 (separate dst keeps in_peers read-only for alt_stream!)
__global__ void dual_quad_ar8_p2p_fp16_kernel(
    P2pQuadPtrs in_peers,
    uint4* __restrict__ g_dst,
    size_t vec_count,
    int qrank,
    SmallPeerTable peers,
    void* h_remote_outbox0, void* h_remote_outbox1,
    void* h_local_inbox0,   void* h_local_inbox1,
    uint32_t* __restrict__ h_remote_flag,
    const uint32_t* __restrict__ h_local_flag,
    uint32_t* __restrict__ blk_epoch,
    uint32_t* __restrict__ xquad_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_target, s_xq_target;
    if (tid == 0) {
        uint32_t tg = blk_epoch[bid] + 1u;
        s_target = tg;
        s_xq_target = xquad_epoch[bid] + 1u;
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + bid, tg);
    }
    __syncthreads();
    const uint32_t target = s_target;
    const uint32_t xq_target = s_xq_target;
    const int slot = static_cast<int>(target & 1u);
    const int xq_slot = static_cast<int>(xq_target & 1u);

    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    const size_t quarter_vecs = vec_count / kQuadSize;
    const size_t q_start = (quarter_vecs * bid) / nblocks;
    const size_t q_end   = (quarter_vecs * (bid + 1)) / nblocks;
    const size_t my_q_base = static_cast<size_t>(qrank) * quarter_vecs;

    const uint4* p0 = reinterpret_cast<const uint4*>(in_peers.ptr[0]) + my_q_base;
    const uint4* p1 = reinterpret_cast<const uint4*>(in_peers.ptr[1]) + my_q_base;
    const uint4* p2 = reinterpret_cast<const uint4*>(in_peers.ptr[2]) + my_q_base;
    const uint4* p3 = reinterpret_cast<const uint4*>(in_peers.ptr[3]) + my_q_base;
    uint4* my_stage1 = reinterpret_cast<uint4*>(peers.stage1[slot][qrank]);
    uint4* remote_out = reinterpret_cast<uint4*>(xq_slot == 0 ? h_remote_outbox0 : h_remote_outbox1);

    const bool fits_regs = ((q_end - q_start) <= static_cast<size_t>(2 * nthreads));
    uint4 s_reg0, s_reg1;
    if (fits_regs) {
        size_t i0 = q_start + tid;
        size_t i1 = i0 + nthreads;
        if (i0 < q_end) { s_reg0 = sum4_half8(p0[i0], p1[i0], p2[i0], p3[i0]); remote_out[i0] = s_reg0; }
        if (i1 < q_end) { s_reg1 = sum4_half8(p0[i1], p1[i1], p2[i1], p3[i1]); remote_out[i1] = s_reg1; }
    } else {
        for (size_t i = q_start + tid; i < q_end; i += nthreads) {
            uint4 s = sum4_half8(p0[i], p1[i], p2[i], p3[i]);
            my_stage1[i] = s;
            remote_out[i] = s;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(h_remote_flag + bid, xq_target);
        while (!epoch_reached(ld_acquire_sys(h_local_flag + bid), xq_target)) {}
    }
    __syncthreads();

    const uint4* local_in = reinterpret_cast<const uint4*>(xq_slot == 0 ? h_local_inbox0 : h_local_inbox1);
    if (fits_regs) {
        size_t i0 = q_start + tid;
        size_t i1 = i0 + nthreads;
        if (i0 < q_end) my_stage1[i0] = add_half8(s_reg0, local_in[i0]);
        if (i1 < q_end) my_stage1[i1] = add_half8(s_reg1, local_in[i1]);
    } else {
        for (size_t i = q_start + tid; i < q_end; i += nthreads) {
            my_stage1[i] = add_half8(my_stage1[i], local_in[i]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys(peers.flag1[qrank] + bid, target);
    }
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag1[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    const uint4* g0 = reinterpret_cast<const uint4*>(peers.stage1[slot][0]);
    const uint4* g1 = reinterpret_cast<const uint4*>(peers.stage1[slot][1]);
    const uint4* g2 = reinterpret_cast<const uint4*>(peers.stage1[slot][2]);
    const uint4* g3 = reinterpret_cast<const uint4*>(peers.stage1[slot][3]);
    for (size_t i = q_start + tid; i < q_end; i += nthreads) {
        g_dst[0 * quarter_vecs + i] = g0[i];
        g_dst[1 * quarter_vecs + i] = g1[i];
        g_dst[2 * quarter_vecs + i] = g2[i];
        g_dst[3 * quarter_vecs + i] = g3[i];
    }
    __syncthreads();
    if (tid == 0) {
        blk_epoch[bid] = target;
        xquad_epoch[bid] = xq_target;
    }
}

// Direct-P2P Zero-Stage0-Copy Quad AR4 (separate dst keeps in_peers read-only for alt_stream!)
__global__ void quad_ar4_p2p_fp16_kernel(
    P2pQuadPtrs in_peers,
    uint4* __restrict__ g_dst,
    size_t vec_count,
    int qrank,
    SmallPeerTable peers,
    uint32_t* __restrict__ blk_epoch) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int nthreads = blockDim.x;

    __shared__ uint32_t s_target;
    if (tid == 0) {
        uint32_t tg = blk_epoch[bid] + 1u;
        s_target = tg;
        __threadfence_system();
        st_release_sys(peers.flag0[qrank] + bid, tg);
    }
    __syncthreads();
    const uint32_t target = s_target;
    if (tid < kQuadSize && tid != qrank) {
        const uint32_t* pf = peers.flag0[tid] + bid;
        while (!epoch_reached(ld_acquire_sys(pf), target)) {}
    }
    __syncthreads();

    const size_t start = (vec_count * bid) / nblocks;
    const size_t end   = (vec_count * (bid + 1)) / nblocks;
    const uint4* p0 = reinterpret_cast<const uint4*>(in_peers.ptr[0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(in_peers.ptr[1]);
    const uint4* p2 = reinterpret_cast<const uint4*>(in_peers.ptr[2]);
    const uint4* p3 = reinterpret_cast<const uint4*>(in_peers.ptr[3]);
    for (size_t i = start + tid; i < end; i += nthreads) {
        g_dst[i] = sum4_half8(p0[i], p1[i], p2[i], p3[i]);
    }
    __syncthreads();
    if (tid == 0) blk_epoch[bid] = target;
}

} // namespace

void dual_quad_routed_f32_rmsnorm_slice(const DualQuadRuntime& rt, int rank,
                                        P2pQuadPtrs routed_f32_peers,
                                        const __half* latent_norm_w,
                                        __half* fc2_in_out,
                                        int T, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    // Keep n_tok <= 2 per CTA (0 stack frame!) across T = 1..64 by scaling CTAs up to 32 (<= kMaxCollectiveBlocks=64)
    const int nblocks = (T <= 8) ? kSmallCommBlocks : std::min(32, (T + 1) / 2);
    routed_f32_dual_quad_rmsnorm_4cta_kernel<<<nblocks, 128, 0, stream>>>(
        routed_f32_peers, latent_norm_w, fc2_in_out, T, g.qrank, peers,
        g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
        g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
        g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
        g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
}

void dual_quad_ar8_large_routed_rmsnorm_slice(DualQuadRuntime& rt, int rank,
                                              const __half* latent_norm_w,
                                              __half* fc2_in_out,
                                              int T, int mb_slot) {
    auto& g = rt.gpu(rank);
    const int slot = mb_slot & 1;
    QuadPeerTable peers = rt.quad_peers(rank, slot);
    const int rows_per_q = T / kQuadSize;
    CHECK_CUDA(cudaStreamWaitEvent(g.compute_stream, g.ev_h2d_done[slot], 0));
    CHECK_CUDA(cudaStreamWaitEvent(g.compute_stream, g.ev_d2h_done[slot], 0));
    quad_large_add_rmsnorm_2048_kernel<<<rows_per_q, 256, 0, g.compute_stream>>>(
        reinterpret_cast<__half*>(g.comm.d_large_local[slot]),
        reinterpret_cast<const __half*>(g.comm.d_large_peer[slot]),
        latent_norm_w, rows_per_q);
    quad_large_pull_quarter_512_kernel<<<kLargeCommBlocks, 256, 0, g.compute_stream>>>(
        fc2_in_out, rows_per_q, g.qrank, peers, g.comm.d_large_epoch);
}

void dual_quad_ar8_p2p_fp16(const DualQuadRuntime& rt, int rank,
                            P2pQuadPtrs in_peers, __half* dst_out,
                            size_t count, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    const size_t bytes = count * sizeof(__half);
    const int nblocks = (bytes <= 131072) ? kSmallCommBlocks : ((bytes <= 262144) ? 8 : 16);
    dual_quad_ar8_p2p_fp16_kernel<<<nblocks, 256, 0, stream>>>(
        in_peers, reinterpret_cast<uint4*>(dst_out), count / 8, g.qrank, peers,
        g.comm.h_small_remote_outbox[0], g.comm.h_small_remote_outbox[1],
        g.comm.h_small_local_inbox[0], g.comm.h_small_local_inbox[1],
        g.comm.h_small_remote_flag, g.comm.h_small_local_flag,
        g.comm.d_blk_epoch, g.comm.d_xquad_epoch);
}

void quad_ar4_p2p_fp16(const DualQuadRuntime& rt, int rank,
                       P2pQuadPtrs in_peers, __half* dst_out,
                       size_t count, cudaStream_t stream) {
    const auto& g = rt.gpu(rank);
    SmallPeerTable peers = make_small_peer_table(rt, rank);
    const size_t bytes = count * sizeof(__half);
    const int nblocks = (bytes <= 131072) ? kSmallCommBlocks : ((bytes <= 262144) ? 8 : 16);
    quad_ar4_p2p_fp16_kernel<<<nblocks, 256, 0, stream>>>(
        in_peers, reinterpret_cast<uint4*>(dst_out), count / 8, g.qrank, peers,
        g.comm.d_blk_epoch);
}

} // namespace ernie55
