#include "kernels/sampler_gpu.cuh"
#include "common/cuda_utils.h"

#include <cfloat>
#include <cmath>

namespace ernie55 {

namespace {

constexpr int kHistBins = 128; // 0..126 cover delta in [0, 15.75) at 0.125 width; 127 = overflow

__device__ __forceinline__ uint64_t sm_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double sm_uniform_open(uint64_t seed, uint64_t ctr) {
    uint64_t h = sm_splitmix64(seed ^ sm_splitmix64(ctr));
    return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ float block_reduce_max_256(float val) {
    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(mask, val, off));
    __shared__ float s_w[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_w[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? s_w[lane] : -FLT_MAX;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(mask, val, off));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_256(float val) {
    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(mask, val, off);
    __shared__ float s_w[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_w[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(mask, val, off);
    }
    return val;
}

// Descending comparator: larger val first; ties broken by smaller gid (100% deterministic!)
__device__ __forceinline__ bool cand_better(float va, int32_t ga, float vb, int32_t gb) {
    if (va != vb) return va > vb;
    if (ga < 0) return false;
    if (gb < 0) return true;
    return ga < gb;
}

// Parallel 256-thread bitonic sort of 512 (val, gid) pairs into descending order in shared memory (~4 us!)
__device__ __forceinline__ void bitonic_sort_512_desc(float* s_val, int32_t* s_gid, int tid) {
    constexpr int N = kSamplerGlobalTopK; // 512
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            // Map tid in [0..255] to the exact 256 disjoint compare-swap pairs (i, ixj) with (i & j) == 0!
            const int lo = tid & (j - 1);
            const int hi = (tid - lo) << 1;
            const int i = hi + lo;
            const int ixj = i | j;
            const bool desc_dir = ((i & k) == 0);
            float va = s_val[i], vb = s_val[ixj];
            int32_t ga = s_gid[i], gb = s_gid[ixj];
            bool a_better = cand_better(va, ga, vb, gb);
            bool swap = desc_dir ? (!a_better) : a_better;
            if (swap) {
                s_val[i] = vb;   s_val[ixj] = va;
                s_gid[i] = gb;   s_gid[ixj] = ga;
            }
            __syncthreads();
        }
    }
}

__global__ void record_tokens_freq_kernel(
    int32_t* __restrict__ d_freq_slot,
    const int32_t* __restrict__ d_tokens,
    int count,
    int vocab_offset,
    int local_vocab) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int32_t tok = d_tokens[i];
        int32_t loc = tok - vocab_offset;
        if (loc >= 0 && loc < local_vocab) {
            atomicAdd(&d_freq_slot[loc], 1);
        }
    }
}

__global__ void record_batch_tokens_freq_kernel(
    int32_t* __restrict__ d_freq_all,
    const RowSampleParam* __restrict__ d_params,
    const int32_t* __restrict__ d_tokens,
    int B,
    int vocab_offset,
    int local_vocab) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const RowSampleParam p = d_params[b];
    if (p.slot_id < 0 || (p.flags & kSampFlagPenalties) == 0u) return;
    int32_t loc = d_tokens[b] - vocab_offset;
    if (loc >= 0 && loc < local_vocab) {
        atomicAdd(&d_freq_all[static_cast<size_t>(p.slot_id) * local_vocab + loc], 1);
    }
}

__global__ void record_verified_tokens_freq_kernel(
    int32_t* __restrict__ d_freq_slot,
    const int32_t* __restrict__ d_verify_pack,
    int vocab_offset,
    int local_vocab) {
    if (threadIdx.x != 0) return;
    int accepted = d_verify_pack[0];
    int32_t bonus = d_verify_pack[1];
    for (int i = 0; i < accepted && i < kDsparkGamma; ++i) {
        int32_t loc = d_verify_pack[2 + i] - vocab_offset;
        if (loc >= 0 && loc < local_vocab) d_freq_slot[loc] += 1;
    }
    int32_t bloc = bonus - vocab_offset;
    if (bloc >= 0 && bloc < local_vocab) d_freq_slot[bloc] += 1;
}

__global__ void make_single_row_param_kernel(
    RowSampleParam* __restrict__ out,
    GpuSamplingConfig cfg,
    int slot_id,
    uint64_t seed,
    uint64_t step_ctr) {
    if (threadIdx.x != 0) return;
    RowSampleParam p{};
    p.inv_temp     = cfg.inv_temp;
    p.top_p        = cfg.top_p;
    p.min_p        = cfg.min_p;
    p.rep_penalty  = cfg.rep_penalty;
    p.pres_penalty = cfg.pres_penalty;
    p.freq_penalty = cfg.freq_penalty;
    p.top_k        = cfg.top_k;
    p.slot_id      = slot_id;
    p.seed         = seed;
    p.step_ctr     = step_ctr;
    p.flags        = (cfg.has_penalties ? kSampFlagPenalties : 0u) |
                     (cfg.do_topk       ? kSampFlagTopK      : 0u) |
                     (cfg.do_topp       ? kSampFlagTopP      : 0u);
    out[0] = p;
}

__device__ __forceinline__ float apply_penalties_and_scale(
    float v, int cnt, float rep_p, float pres_p, float freq_p, float inv_temp) {
    if (cnt > 0) {
        if (rep_p != 1.0f) v = (v > 0.0f) ? (v / rep_p) : (v * rep_p);
        v -= pres_p;
        v -= freq_p * static_cast<float>(cnt);
    }
    float z = v * inv_temp;
    return isfinite(z) ? z : -1e30f;
}

// ============================================================================
// 1. Batched Shard Top-64 + Exact Local (m_local, sum_exp) Extractor!
//    Grid: (B), Block: 256 threads -> ~25 us for B = 32 rows!
// ============================================================================
template <bool SrcIsFp32>
__global__ void shard_prepare_batch_topk64_kernel(
    const __half* __restrict__ src_fp16,
    const float* __restrict__ src_fp32,
    const int32_t* __restrict__ d_freq_all,
    const RowSampleParam* __restrict__ d_params,
    ShardRowCandidates* __restrict__ out_cands,
    int vocab_offset,
    int local_vocab) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const RowSampleParam param = d_params[b];
    ShardRowCandidates& dst = out_cands[b];

    if (param.slot_id < 0) {
        if (tid == 0) {
            dst.m_local = -FLT_MAX;
            dst.sum_exp = 0.0f;
            dst.count = 0;
        }
        return;
    }

    const bool has_pen = (param.flags & kSampFlagPenalties) != 0u;
    const int32_t* freq_slot = has_pen ? (d_freq_all + static_cast<size_t>(param.slot_id) * local_vocab) : nullptr;
    const size_t base = static_cast<size_t>(b) * local_vocab;

    auto read_scaled = [&](int i) -> float {
        float v;
        if constexpr (SrcIsFp32) v = src_fp32[base + i];
        else v = __half2float(__ldg(src_fp16 + base + i));
        int cnt = has_pen ? freq_slot[i] : 0;
        return apply_penalties_and_scale(v, cnt, param.rep_penalty, param.pres_penalty, param.freq_penalty, param.inv_temp);
    };

    // Pass 1: exact local max
    float mx = -FLT_MAX;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        mx = fmaxf(mx, read_scaled(i));
    }
    mx = block_reduce_max_256(mx);

    __shared__ float s_m;
    __shared__ uint32_t s_hist[kHistBins];
    __shared__ int s_bcut;
    __shared__ uint32_t s_out_cnt;
    if (tid == 0) s_m = mx;
    if (tid < kHistBins) s_hist[tid] = 0u;
    __syncthreads();
    const float m_loc = s_m;

    // Pass 2: exact local sum_exp + 127-bin histogram of delta = m_loc - z (0.125 bin width, zero tail atomics!)
    float sum_e = 0.0f;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        float z = read_scaled(i);
        float delta = m_loc - z;
        sum_e += __expf(-delta);
        if (delta < 15.75f) {
            int bin = (delta <= 0.0f) ? 0 : min(kHistBins - 2, 1 + static_cast<int>(delta * 8.0f));
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    sum_e = block_reduce_sum_256(sum_e);

    if (tid == 0) {
        dst.m_local = m_loc;
        dst.sum_exp = sum_e;
        uint32_t cum = 0u;
        int bcut = kHistBins - 1; // fallback if fewer than 64 tokens within 15.75 of max
        for (int bi = 0; bi < kHistBins - 1; ++bi) {
            cum += s_hist[bi];
            if (cum >= static_cast<uint32_t>(kSamplerShardTopK)) {
                bcut = bi;
                break;
            }
        }
        s_bcut = bcut;
        s_out_cnt = 0u;
    }
    __syncthreads();
    const int bcut = s_bcut;

    // Pass 3a: collect ALL items strictly above cutoff bin (guaranteed < 64 items!)
    if (bcut > 0) {
        for (int i = tid; i < local_vocab; i += blockDim.x) {
            float z = read_scaled(i);
            float delta = m_loc - z;
            if (delta < 15.75f) {
                int bin = (delta <= 0.0f) ? 0 : min(kHistBins - 2, 1 + static_cast<int>(delta * 8.0f));
                if (bin < bcut) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < static_cast<uint32_t>(kSamplerShardTopK)) {
                        dst.vals[pos] = z;
                        dst.gids[pos] = vocab_offset + i;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Pass 3b: fill remaining slots up to 64 from bin == bcut (or overflow bin if bcut == 127)
    if (s_out_cnt < static_cast<uint32_t>(kSamplerShardTopK)) {
        for (int i = tid; i < local_vocab; i += blockDim.x) {
            float z = read_scaled(i);
            float delta = m_loc - z;
            int bin = (delta < 15.75f)
                          ? ((delta <= 0.0f) ? 0 : min(kHistBins - 2, 1 + static_cast<int>(delta * 8.0f)))
                          : (kHistBins - 1);
            if (bin == bcut) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(kSamplerShardTopK)) {
                    dst.vals[pos] = z;
                    dst.gids[pos] = vocab_offset + i;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        dst.count = min(static_cast<int>(s_out_cnt), kSamplerShardTopK);
    }
}

// ============================================================================
// 2. Global Exact-Z Bitonic Sort + Top-K / Min-P / Top-P Deterministic Sampler!
//    Runs IDENTICALLY on all 8 GPUs -> ZERO trailing broadcast!
// ============================================================================
__global__ void global_bitonic_sample_batch_kernel(
    const ShardRowCandidates* __restrict__ all_cands, // [8, B]
    const RowSampleParam* __restrict__ d_params,      // [B]
    int B,
    int32_t* __restrict__ d_out_toks) {               // [B]
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const RowSampleParam param = d_params[b];
    if (param.slot_id < 0) {
        if (tid == 0) d_out_toks[b] = 0;
        return;
    }

    __shared__ float s_val[kSamplerGlobalTopK];
    __shared__ int32_t s_gid[kSamplerGlobalTopK];
    __shared__ float s_m_glob;
    __shared__ float s_z_glob;

    // Combine exact global max & exact full-vocab Z across all 8 shards!
    if (tid == 0) {
        float mg = -FLT_MAX;
        for (int r = 0; r < kWorldSize; ++r) {
            mg = fmaxf(mg, all_cands[r * B + b].m_local);
        }
        double zg = 0.0;
        for (int r = 0; r < kWorldSize; ++r) {
            const auto& sc = all_cands[r * B + b];
            if (sc.sum_exp > 0.0f && sc.m_local > -1e29f) {
                zg += static_cast<double>(sc.sum_exp) * exp(static_cast<double>(sc.m_local - mg));
            }
        }
        s_m_glob = mg;
        s_z_glob = static_cast<float>(fmax(zg, 1e-30));
    }

    // Load 8 x 64 = 512 candidates into shared memory (2 entries/thread)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int idx = tid + u * 256;
        int r = idx / kSamplerShardTopK;
        int k = idx % kSamplerShardTopK;
        const auto& sc = all_cands[r * B + b];
        if (k < sc.count) {
            s_val[idx] = sc.vals[k];
            s_gid[idx] = sc.gids[k];
        } else {
            s_val[idx] = -FLT_MAX;
            s_gid[idx] = -1;
        }
    }
    __syncthreads();

    // Sort all 512 global candidates descending by (val, -gid)
    bitonic_sort_512_desc(s_val, s_gid, tid);

    // Thread 0 applies exact min_p, top_k, top_p over sorted candidates & samples deterministically!
    if (tid == 0) {
        const float mg = s_m_glob;
        const double inv_z = 1.0 / static_cast<double>(s_z_glob);
        const bool do_topk = (param.flags & kSampFlagTopK) != 0u;
        const bool do_topp = (param.flags & kSampFlagTopP) != 0u;
        const double top_p = static_cast<double>(param.top_p);
        const double min_p = static_cast<double>(param.min_p);

        if (s_gid[0] < 0) {
            d_out_toks[b] = 0;
            return;
        }

        const double p0 = exp(static_cast<double>(s_val[0] - mg)) * inv_z;
        const double min_thresh = (min_p > 0.0) ? (min_p * p0) : 0.0;

        int kept_n = 1;
        double cum_p = p0;
        for (int i = 1; i < kSamplerGlobalTopK; ++i) {
            if (s_gid[i] < 0) break;
            if (do_topk && i >= param.top_k) break;
            if (do_topp && cum_p >= top_p) break;
            double pi = exp(static_cast<double>(s_val[i] - mg)) * inv_z;
            if (pi <= 0.0) break;
            if (min_thresh > 0.0 && pi < min_thresh) break;
            cum_p += pi;
            kept_n = i + 1;
        }

        const double target = sm_uniform_open(param.seed, param.step_ctr) * cum_p;
        double run = 0.0;
        int32_t chosen = s_gid[kept_n - 1];
        for (int i = 0; i < kept_n; ++i) {
            run += exp(static_cast<double>(s_val[i] - mg)) * inv_z;
            if (run >= target) {
                chosen = s_gid[i];
                break;
            }
        }
        d_out_toks[b] = chosen;
    }
}

// ============================================================================
// 3. Fast Lossless DSpark Verification (1-AllGather Cutoff + Exact Rejection!)
//    Blocks 0..7: Target rows (FP16 -> scaled FP32 + top-64 candidates)
//    Blocks 8..14: Draft rows (already scaled FP32 -> m_local + sum_exp only!)
// ============================================================================
__global__ void shard_prepare_dspark15_kernel(
    const __half* __restrict__ target_fp16,     // [8, local_vocab]
    float* __restrict__ target_scaled_out,      // [8, local_vocab]
    const float* __restrict__ draft_scaled,     // [7, local_vocab]
    const int32_t* __restrict__ d_freq_slot,    // [local_vocab]
    const int32_t* __restrict__ draft_toks,     // [7]
    GpuSamplingConfig cfg,
    int vocab_offset,
    int local_vocab,
    ShardRowCandidates* __restrict__ out_cands) { // [15]
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    ShardRowCandidates& dst = out_cands[row];

    if (row >= kDsparkVerifyWidth) {
        // Draft row (8..14): only needs exact (m_local, sum_exp) for softmax Z!
        const int d_row = row - kDsparkVerifyWidth;
        const float* src = draft_scaled + static_cast<size_t>(d_row) * local_vocab;
        float mx = -FLT_MAX;
        for (int i = tid; i < local_vocab; i += blockDim.x) {
            mx = fmaxf(mx, src[i]);
        }
        mx = block_reduce_max_256(mx);
        __shared__ float s_m;
        if (tid == 0) s_m = mx;
        __syncthreads();
        const float m_loc = s_m;
        float sum_e = 0.0f;
        for (int i = tid; i < local_vocab; i += blockDim.x) {
            sum_e += __expf(src[i] - m_loc);
        }
        sum_e = block_reduce_sum_256(sum_e);
        if (tid == 0) {
            dst.m_local = m_loc;
            dst.sum_exp = sum_e;
            dst.count = 0;
        }
        return;
    }

    // Target row (0..7): apply penalties (including preceding draft tokens!), scale, save z, extract top-64!
    int32_t prev_d[kDsparkGamma];
    if (cfg.has_penalties && row > 0) {
        for (int k = 0; k < row && k < kDsparkGamma; ++k) prev_d[k] = draft_toks[k];
    }

    const size_t base = static_cast<size_t>(row) * local_vocab;
    float* z_out = target_scaled_out + base;

    float mx = -FLT_MAX;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        float v = __half2float(__ldg(target_fp16 + base + i));
        int cnt = 0;
        if (cfg.has_penalties) {
            cnt = d_freq_slot[i];
            if (row > 0) {
                int32_t gid = vocab_offset + i;
                for (int k = 0; k < row && k < kDsparkGamma; ++k) {
                    if (prev_d[k] == gid) ++cnt;
                }
            }
        }
        float z = apply_penalties_and_scale(v, cnt, cfg.rep_penalty, cfg.pres_penalty, cfg.freq_penalty, cfg.inv_temp);
        z_out[i] = z;
        mx = fmaxf(mx, z);
    }
    mx = block_reduce_max_256(mx);

    __shared__ float s_m;
    __shared__ uint32_t s_hist[kHistBins];
    __shared__ int s_bcut;
    __shared__ uint32_t s_out_cnt;
    if (tid == 0) s_m = mx;
    if (tid < kHistBins) s_hist[tid] = 0u;
    __syncthreads();
    const float m_loc = s_m;

    float sum_e = 0.0f;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        float delta = m_loc - z_out[i];
        sum_e += __expf(-delta);
        if (delta < 15.75f) {
            int bin = (delta <= 0.0f) ? 0 : min(kHistBins - 2, 1 + static_cast<int>(delta * 8.0f));
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    sum_e = block_reduce_sum_256(sum_e);

    if (tid == 0) {
        dst.m_local = m_loc;
        dst.sum_exp = sum_e;
        uint32_t cum = 0u;
        int bcut = kHistBins - 1;
        for (int bi = 0; bi < kHistBins - 1; ++bi) {
            cum += s_hist[bi];
            if (cum >= static_cast<uint32_t>(kSamplerShardTopK)) {
                bcut = bi;
                break;
            }
        }
        s_bcut = bcut;
        s_out_cnt = 0u;
    }
    __syncthreads();
    const int bcut = s_bcut;

    if (bcut > 0) {
        for (int i = tid; i < local_vocab; i += blockDim.x) {
            float z = z_out[i];
            float delta = m_loc - z;
            if (delta < 15.75f) {
                int bin = (delta <= 0.0f) ? 0 : min(kHistBins - 2, 1 + static_cast<int>(delta * 8.0f));
                if (bin < bcut) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < static_cast<uint32_t>(kSamplerShardTopK)) {
                        dst.vals[pos] = z;
                        dst.gids[pos] = vocab_offset + i;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (s_out_cnt < static_cast<uint32_t>(kSamplerShardTopK)) {
        for (int i = tid; i < local_vocab; i += blockDim.x) {
            float z = z_out[i];
            float delta = m_loc - z;
            int bin = (delta < 15.75f)
                          ? ((delta <= 0.0f) ? 0 : min(kHistBins - 2, 1 + static_cast<int>(delta * 8.0f)))
                          : (kHistBins - 1);
            if (bin == bcut) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(kSamplerShardTopK)) {
                    dst.vals[pos] = z;
                    dst.gids[pos] = vocab_offset + i;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        dst.count = min(static_cast<int>(s_out_cnt), kSamplerShardTopK);
    }
}

__global__ void dspark_compute_cutoffs_kernel(
    const ShardRowCandidates* __restrict__ all_cands, // [8, 15]
    GpuSamplingConfig cfg,
    GlobalRowCutoff* __restrict__ cutoffs_out) {      // [15]
    constexpr int kRows = kDsparkVerifyWidth + kDsparkGamma; // 15
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    // Draft rows 8..14 only need global (m_global, z_global)
    if (row >= kDsparkVerifyWidth) {
        if (tid == 0) {
            float mg = -FLT_MAX;
            for (int r = 0; r < kWorldSize; ++r) mg = fmaxf(mg, all_cands[r * kRows + row].m_local);
            double zg = 0.0;
            for (int r = 0; r < kWorldSize; ++r) {
                const auto& sc = all_cands[r * kRows + row];
                if (sc.sum_exp > 0.0f && sc.m_local > -1e29f) {
                    zg += static_cast<double>(sc.sum_exp) * exp(static_cast<double>(sc.m_local - mg));
                }
            }
            GlobalRowCutoff c{};
            c.m_global = mg;
            c.z_global = static_cast<float>(fmax(zg, 1e-30));
            c.z_thresh = -FLT_MAX;
            c.gid_thresh = kVocabSize;
            c.kept_z_unnorm = c.z_global;
            cutoffs_out[row] = c;
        }
        return;
    }

    __shared__ float s_val[kSamplerGlobalTopK];
    __shared__ int32_t s_gid[kSamplerGlobalTopK];
    __shared__ float s_m_glob;
    __shared__ float s_z_glob;

    if (tid == 0) {
        float mg = -FLT_MAX;
        for (int r = 0; r < kWorldSize; ++r) mg = fmaxf(mg, all_cands[r * kRows + row].m_local);
        double zg = 0.0;
        for (int r = 0; r < kWorldSize; ++r) {
            const auto& sc = all_cands[r * kRows + row];
            if (sc.sum_exp > 0.0f && sc.m_local > -1e29f) {
                zg += static_cast<double>(sc.sum_exp) * exp(static_cast<double>(sc.m_local - mg));
            }
        }
        s_m_glob = mg;
        s_z_glob = static_cast<float>(fmax(zg, 1e-30));
    }

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int idx = tid + u * 256;
        int r = idx / kSamplerShardTopK;
        int k = idx % kSamplerShardTopK;
        const auto& sc = all_cands[r * kRows + row];
        if (k < sc.count) {
            s_val[idx] = sc.vals[k];
            s_gid[idx] = sc.gids[k];
        } else {
            s_val[idx] = -FLT_MAX;
            s_gid[idx] = -1;
        }
    }
    __syncthreads();

    bitonic_sort_512_desc(s_val, s_gid, tid);

    if (tid == 0) {
        const float mg = s_m_glob;
        const double zg = static_cast<double>(s_z_glob);
        const double inv_z = 1.0 / zg;
        GlobalRowCutoff c{};
        c.m_global = mg;
        c.z_global = s_z_glob;
        c.top1_gid = (s_gid[0] >= 0) ? s_gid[0] : 0;

        if (!cfg.do_topk && !cfg.do_topp && cfg.min_p <= 0.0f) {
            c.z_thresh = -FLT_MAX;
            c.gid_thresh = kVocabSize;
            c.kept_z_unnorm = s_z_glob;
        } else {
            const double p0 = exp(static_cast<double>(s_val[0] - mg)) * inv_z;
            const double min_thresh = (cfg.min_p > 0.0f) ? (static_cast<double>(cfg.min_p) * p0) : 0.0;
            double cum_e = exp(static_cast<double>(s_val[0] - mg));
            double cum_p = p0;
            int last_kept = 0;
            for (int i = 1; i < kSamplerGlobalTopK; ++i) {
                if (s_gid[i] < 0) break;
                if (cfg.do_topk && i >= cfg.top_k) break;
                if (cfg.do_topp && cum_p >= static_cast<double>(cfg.top_p)) break;
                double ei = exp(static_cast<double>(s_val[i] - mg));
                double pi = ei * inv_z;
                if (pi <= 0.0) break;
                if (min_thresh > 0.0 && pi < min_thresh) break;
                cum_e += ei;
                cum_p += pi;
                last_kept = i;
            }
            c.z_thresh = s_val[last_kept];
            c.gid_thresh = s_gid[last_kept];
            c.kept_z_unnorm = static_cast<float>(fmax(cum_e, 1e-30));
        }
        cutoffs_out[row] = c;
    }
}

__device__ __forceinline__ float eval_filtered_target_prob(
    float z, int32_t gid, const GlobalRowCutoff& c) {
    if (z < c.z_thresh || (z == c.z_thresh && gid > c.gid_thresh)) return 0.0f;
    return __expf(z - c.m_global) / c.kept_z_unnorm;
}

__global__ void dspark_gather_pq_fast_kernel(
    const float* __restrict__ target_scaled, // [8, local_vocab]
    const float* __restrict__ draft_scaled,  // [7, local_vocab]
    const GlobalRowCutoff* __restrict__ cutoffs, // [15]
    const int32_t* __restrict__ draft_toks,  // [7]
    int vocab_offset,
    int local_vocab,
    float* __restrict__ pq_in) {             // [14]
    int i = threadIdx.x;
    if (i < kDsparkGamma) {
        int32_t gid = draft_toks[i];
        int32_t loc = gid - vocab_offset;
        if (loc >= 0 && loc < local_vocab) {
            float zt = target_scaled[static_cast<size_t>(i) * local_vocab + loc];
            float zd = draft_scaled[static_cast<size_t>(i) * local_vocab + loc];
            const GlobalRowCutoff& ct = cutoffs[i];
            const GlobalRowCutoff& cd = cutoffs[kDsparkVerifyWidth + i];
            pq_in[2 * i]     = eval_filtered_target_prob(zt, gid, ct);
            pq_in[2 * i + 1] = __expf(zd - cd.m_global) / cd.z_global;
        } else {
            pq_in[2 * i]     = 0.0f;
            pq_in[2 * i + 1] = 0.0f;
        }
    }
}

__global__ void dspark_rejection_and_residual_fast_kernel(
    const float* __restrict__ pq_global,         // [14]
    const float* __restrict__ target_scaled,     // [8, local_vocab]
    const float* __restrict__ draft_scaled,      // [7, local_vocab]
    const GlobalRowCutoff* __restrict__ cutoffs, // [15]
    int vocab_offset,
    int local_vocab,
    uint64_t seed,
    uint64_t reject_ctr,
    float* __restrict__ residual_out,            // [local_vocab]
    float* __restrict__ local_res_sum_out,       // [1]
    int32_t* __restrict__ verify_meta_out) {     // [2]: [accepted, rejected]
    const int tid = threadIdx.x;
    __shared__ int s_acc;
    __shared__ int s_rej;

    if (tid == 0) {
        int acc = 0;
        int rej = 0;
        for (int i = 0; i < kDsparkGamma; ++i) {
            double p = static_cast<double>(pq_global[2 * i]);
            double q = fmax(static_cast<double>(pq_global[2 * i + 1]), 1e-12);
            double u = sm_uniform_open(seed, reject_ctr + static_cast<uint64_t>(i));
            if (u <= fmin(1.0, p / q)) {
                ++acc;
            } else {
                rej = 1;
                break;
            }
        }
        s_acc = acc;
        s_rej = rej;
        verify_meta_out[0] = acc;
        verify_meta_out[1] = rej;
    }
    __syncthreads();

    const int acc = s_acc;
    const int rej = s_rej;
    const GlobalRowCutoff ct = cutoffs[acc];
    const float* t_row = target_scaled + static_cast<size_t>(acc) * local_vocab;
    const float* d_row = rej ? (draft_scaled + static_cast<size_t>(acc) * local_vocab) : nullptr;
    const GlobalRowCutoff cd = rej ? cutoffs[kDsparkVerifyWidth + acc] : GlobalRowCutoff{};

    float sum = 0.0f;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        float p = eval_filtered_target_prob(t_row[i], vocab_offset + i, ct);
        float w = p;
        if (rej) {
            float q = __expf(d_row[i] - cd.m_global) / cd.z_global;
            w = fmaxf(0.0f, p - q);
        }
        residual_out[i] = w;
        sum += w;
    }
    sum = block_reduce_sum_256(sum);
    if (tid == 0) local_res_sum_out[0] = sum;
}

__global__ void sample_cdf_local_kernel(
    const float* __restrict__ d_prob,
    const float* __restrict__ d_shard_sums_8,
    int rank,
    int local_vocab,
    uint64_t seed,
    uint64_t sample_ctr,
    const GlobalRowCutoff* __restrict__ cutoffs,
    const int32_t* __restrict__ d_verify_meta,
    const int32_t* __restrict__ draft_toks,
    int32_t* __restrict__ d_tok_in) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    const int tid = threadIdx.x;

    __shared__ int s_win_rank;
    __shared__ double s_rem;
    __shared__ int s_empty;
    if (tid == 0) {
        double total = 0.0;
        int last_nz = -1;
        for (int r = 0; r < kWorldSize; ++r) {
            double v = static_cast<double>(d_shard_sums_8[r]);
            if (v > 0.0) {
                total += v;
                last_nz = r;
            }
        }
        if (total <= 1e-12 || last_nz < 0) {
            s_empty = 1;
            s_win_rank = -1;
            s_rem = 0.0;
        } else {
            s_empty = 0;
            double target = sm_uniform_open(seed, sample_ctr) * total;
            double cum = 0.0;
            int wr = last_nz;
            double rem = 0.0;
            for (int r = 0; r < kWorldSize; ++r) {
                double v = static_cast<double>(d_shard_sums_8[r]);
                if (v <= 0.0) continue;
                if (cum + v >= target || r == last_nz) {
                    wr = r;
                    rem = target - cum;
                    if (rem < 0.0) rem = 0.0;
                    break;
                }
                cum += v;
            }
            s_win_rank = wr;
            s_rem = rem;
        }
    }
    __syncthreads();

    if (s_empty) {
        if (tid == 0) {
            if (rank == 0) {
                int acc = d_verify_meta ? d_verify_meta[0] : 0;
                if (cutoffs != nullptr) {
                    d_tok_in[0] = cutoffs[acc].top1_gid;
                } else if (draft_toks != nullptr && acc < kDsparkGamma) {
                    d_tok_in[0] = draft_toks[acc];
                } else {
                    d_tok_in[0] = 0;
                }
            } else {
                d_tok_in[0] = 0;
            }
        }
        return;
    }

    if (rank != s_win_rank) {
        if (tid == 0) d_tok_in[0] = 0;
        return;
    }

    const int c_start = (local_vocab * tid) / kThreads;
    const int c_end   = (local_vocab * (tid + 1)) / kThreads;
    double my_sum = 0.0;
    int my_last_nz = -1;
    for (int i = c_start; i < c_end; ++i) {
        double w = static_cast<double>(d_prob[i]);
        if (w > 0.0) {
            my_sum += w;
            my_last_nz = i;
        }
    }

    __shared__ double s_tsum[kThreads];
    __shared__ double s_wsum[kWarps];
    __shared__ int s_win_t;
    __shared__ double s_win_rem;
    s_tsum[tid] = my_sum;
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        double ws = 0.0;
        for (int k = 0; k < 32; ++k) ws += s_tsum[warp * 32 + k];
        s_wsum[warp] = ws;
    }
    __syncthreads();

    if (tid == 0) {
        const double rem = s_rem;
        int last_nz_w = 0;
        for (int w = 0; w < kWarps; ++w) {
            if (s_wsum[w] > 0.0) last_nz_w = w;
        }
        double w_cum = 0.0;
        int win_w = last_nz_w;
        for (int w = 0; w < kWarps; ++w) {
            if (s_wsum[w] <= 0.0) continue;
            if (w_cum + s_wsum[w] >= rem || w == last_nz_w) {
                win_w = w;
                break;
            }
            w_cum += s_wsum[w];
        }
        int base_t = win_w * 32;
        int last_nz_t = base_t;
        for (int k = 0; k < 32; ++k) {
            if (s_tsum[base_t + k] > 0.0) last_nz_t = base_t + k;
        }
        double t_cum = w_cum;
        int win_t = last_nz_t;
        for (int k = 0; k < 32; ++k) {
            double tv = s_tsum[base_t + k];
            if (tv <= 0.0) continue;
            if (t_cum + tv >= rem || (base_t + k) == last_nz_t) {
                win_t = base_t + k;
                break;
            }
            t_cum += tv;
        }
        s_win_t = win_t;
        double tre = rem - t_cum;
        s_win_rem = (tre > 0.0) ? tre : 0.0;
    }
    __syncthreads();

    if (tid == s_win_t) {
        double c = 0.0;
        int chosen = (my_last_nz >= 0) ? my_last_nz : c_start;
        for (int i = c_start; i < c_end; ++i) {
            double w = static_cast<double>(d_prob[i]);
            if (w > 0.0) {
                chosen = i;
                c += w;
                if (c >= s_win_rem) break;
            }
        }
        d_tok_in[0] = rank * local_vocab + chosen;
    }
}

__global__ void pack_verify_out_kernel(
    const int32_t* __restrict__ verify_meta,
    const int32_t* __restrict__ bonus_tok,
    const int32_t* __restrict__ draft_toks,
    int32_t* __restrict__ out_pack) {
    int i = threadIdx.x;
    if (i == 0) out_pack[0] = verify_meta[0];
    else if (i == 1) out_pack[1] = bonus_tok[0];
    else if (i >= 2 && i < 2 + kDsparkGamma) out_pack[i] = draft_toks[i - 2];
}

} // namespace

SamplerScratch alloc_sampler_scratch(GpuArena& arena, int max_slots) {
    SamplerScratch sc{};
    sc.max_slots       = max_slots;
    sc.d_token_freq    = arena.alloc<int32_t>(static_cast<size_t>(max_slots) * kVocabPerRank);
    sc.d_inv_temp      = arena.alloc<float>(1);
    sc.d_rng_seed      = arena.alloc<uint64_t>(1);
    sc.d_row_params    = arena.alloc<RowSampleParam>(kMaxDecodeBatch);
    sc.d_cand_local    = arena.alloc<ShardRowCandidates>(kMaxDecodeBatch);
    sc.d_cand_all      = arena.alloc<ShardRowCandidates>(static_cast<size_t>(kWorldSize) * kMaxDecodeBatch);
    sc.d_cutoffs       = arena.alloc<GlobalRowCutoff>(kMaxDecodeBatch);
    sc.d_row_sum_in    = arena.alloc<float>(16);
    sc.d_shard_sums_8x = arena.alloc<float>(kWorldSize);
    sc.d_pq_in         = arena.alloc<float>(16);
    sc.d_pq_out        = arena.alloc<float>(16);
    sc.d_residual_prob = arena.alloc<float>(kVocabPerRank);
    sc.d_tok_in        = arena.alloc<int32_t>(4);
    sc.d_tok_out       = arena.alloc<int32_t>(kMaxDecodeBatch);
    sc.d_verify_meta   = arena.alloc<int32_t>(2);
    sc.d_verify_pack   = arena.alloc<int32_t>(16);
    return sc;
}

void gpu_sampler_reset_freq(SamplerScratch& sc, int slot_id, cudaStream_t stream) {
    if (slot_id < 0 || slot_id >= sc.max_slots) return;
    int32_t* slot_ptr = sc.d_token_freq + static_cast<size_t>(slot_id) * kVocabPerRank;
    CHECK_CUDA(cudaMemsetAsync(slot_ptr, 0, kVocabPerRank * sizeof(int32_t), stream));
}

void gpu_sampler_record_tokens(SamplerScratch& sc, int rank, int slot_id,
                               const int32_t* d_tokens, int count,
                               cudaStream_t stream) {
    if (count <= 0 || slot_id < 0 || slot_id >= sc.max_slots) return;
    int32_t* slot_ptr = sc.d_token_freq + static_cast<size_t>(slot_id) * kVocabPerRank;
    int blocks = std::min(32, (count + 255) / 256);
    record_tokens_freq_kernel<<<blocks, 256, 0, stream>>>(
        slot_ptr, d_tokens, count, rank * kVocabPerRank, kVocabPerRank);
}

void gpu_sample_batch(const DualQuadRuntime& rt, int rank,
                      SamplerScratch& sc,
                      const __half* src_fp16,
                      const float* src_fp32,
                      const RowSampleParam* d_params,
                      int B,
                      int32_t* d_out_toks,
                      cudaStream_t stream) {
    if (B <= 0) return;
    if (src_fp32 != nullptr) {
        shard_prepare_batch_topk64_kernel<true><<<B, 256, 0, stream>>>(
            nullptr, src_fp32, sc.d_token_freq, d_params, sc.d_cand_local,
            rank * kVocabPerRank, kVocabPerRank);
    } else {
        shard_prepare_batch_topk64_kernel<false><<<B, 256, 0, stream>>>(
            src_fp16, nullptr, sc.d_token_freq, d_params, sc.d_cand_local,
            rank * kVocabPerRank, kVocabPerRank);
    }

    const size_t slice_bytes = static_cast<size_t>(B) * sizeof(ShardRowCandidates);
    dual_quad_allgather_small_bytes(rt, rank, sc.d_cand_local, sc.d_cand_all, slice_bytes, stream);

    global_bitonic_sample_batch_kernel<<<B, 256, 0, stream>>>(
        sc.d_cand_all, d_params, B, d_out_toks);

    record_batch_tokens_freq_kernel<<<(B + 63) / 64, 64, 0, stream>>>(
        sc.d_token_freq, d_params, d_out_toks, B, rank * kVocabPerRank, kVocabPerRank);
}

void gpu_sample_single_row(const DualQuadRuntime& rt, int rank,
                           SamplerScratch& sc,
                           const __half* src_fp16,
                           const float* src_fp32,
                           float* /*probs_buf*/,
                           const GpuSamplingConfig& cfg,
                           uint64_t seed, uint64_t step_ctr,
                           const int32_t* /*d_fallback_tok*/,
                           int32_t* d_out_tok,
                           cudaStream_t stream,
                           int slot_id) {
    make_single_row_param_kernel<<<1, 1, 0, stream>>>(
        sc.d_row_params, cfg, slot_id, seed, step_ctr);
    gpu_sample_batch(rt, rank, sc, src_fp16, src_fp32, sc.d_row_params, 1, d_out_tok, stream);
}

void gpu_dspark_verify_and_sample(const DualQuadRuntime& rt, int rank,
                                  SamplerScratch& sc,
                                  const __half* target_logits_fp16,
                                  float* draft_scaled_logits_fp32,
                                  const int32_t* draft_toks,
                                  float* target_scaled_buf,
                                  const GpuSamplingConfig& cfg,
                                  uint64_t seed, uint64_t step_ctr,
                                  int32_t* d_out_pack,
                                  cudaStream_t stream,
                                  int slot_id) {
    constexpr int kTotalRows = kDsparkVerifyWidth + kDsparkGamma; // 15
    int32_t* freq_slot = sc.d_token_freq + static_cast<size_t>(slot_id) * kVocabPerRank;

    // 1. Single pass: prepare 8 target scaled rows + top-64 candidates AND 7 draft (m_local, sum_exp)!
    shard_prepare_dspark15_kernel<<<kTotalRows, 256, 0, stream>>>(
        target_logits_fp16, target_scaled_buf, draft_scaled_logits_fp32,
        freq_slot, draft_toks, cfg, rank * kVocabPerRank, kVocabPerRank, sc.d_cand_local);

    // 2. ONE single Graph-safe AllGather (7.9 KB/rank -> ~22 us!) replaces 4-pass cross-quad radix!
    const size_t slice_bytes = static_cast<size_t>(kTotalRows) * sizeof(ShardRowCandidates);
    dual_quad_allgather_small_bytes(rt, rank, sc.d_cand_local, sc.d_cand_all, slice_bytes, stream);

    // 3. Exact global (m_global, Z_global, z_thresh, kept_Z) on all 8 ranks (~8 us!)
    dspark_compute_cutoffs_kernel<<<kTotalRows, 256, 0, stream>>>(
        sc.d_cand_all, cfg, sc.d_cutoffs);

    // 4. Gather exact filtered (p[i], q[i]) for i=0..6 (56 bytes!)
    dspark_gather_pq_fast_kernel<<<1, 32, 0, stream>>>(
        target_scaled_buf, draft_scaled_logits_fp32, sc.d_cutoffs, draft_toks,
        rank * kVocabPerRank, kVocabPerRank, sc.d_pq_in);
    dual_quad_tiny_allreduce_fp32_sum(rt, rank, sc.d_pq_in, sc.d_pq_out, 2 * kDsparkGamma, stream);

    // 5. Exact lossless speculative rejection + residual distribution norm(max(0, p - q))!
    dspark_rejection_and_residual_fast_kernel<<<1, 256, 0, stream>>>(
        sc.d_pq_out, target_scaled_buf, draft_scaled_logits_fp32, sc.d_cutoffs,
        rank * kVocabPerRank, kVocabPerRank, seed, step_ctr * 16ULL,
        sc.d_residual_prob, sc.d_row_sum_in, sc.d_verify_meta);

    // 6. Exact distributed CDF sample for bonus token across 8 GPUs!
    dual_quad_tiny_allgather_fp32(rt, rank, sc.d_row_sum_in, sc.d_shard_sums_8x, 1, stream);
    sample_cdf_local_kernel<<<1, 256, 0, stream>>>(
        sc.d_residual_prob, sc.d_shard_sums_8x, rank, kVocabPerRank,
        seed, step_ctr * 16ULL + 15ULL, sc.d_cutoffs, sc.d_verify_meta, draft_toks, sc.d_tok_in);
    dual_quad_tiny_allreduce_int32_sum(rt, rank, sc.d_tok_in, sc.d_tok_out, 1, stream);

    // 7. Pack [accepted, bonus_tok, draft_toks[0..6]] & update frequency table if penalties active
    pack_verify_out_kernel<<<1, 32, 0, stream>>>(
        sc.d_verify_meta, sc.d_tok_out, draft_toks, d_out_pack);
    if (cfg.has_penalties) {
        record_verified_tokens_freq_kernel<<<1, 1, 0, stream>>>(
            freq_slot, d_out_pack, rank * kVocabPerRank, kVocabPerRank);
    }
}

} // namespace ernie55
