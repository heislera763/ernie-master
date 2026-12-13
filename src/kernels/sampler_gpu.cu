#include "kernels/sampler_gpu.cuh"
#include "common/cuda_utils.h"

#include <cfloat>
#include <cmath>

namespace ernie55 {

namespace {

constexpr int kRadixBins = 128; // 7 bits/pass x 4 passes = 28 bits (bit-exact FP32 in [2^-31, 1.0])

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

// Monotonic 1-to-1 mapping of positive FP32 p in [2^-31, 1.0] -> [1, 0x0f800001u] (< 2^28),
// with sub-2^-31 positive values mapped to 0.
__device__ __forceinline__ uint32_t prob_to_key28(float p) {
    uint32_t u = __float_as_uint(p);
    if (u < 0x30000000u) return 0u;
    if (u > 0x3f800000u) u = 0x3f800000u;
    return (u - 0x30000000u) + 1u;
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

__global__ void record_tokens_freq_kernel(
    int32_t* __restrict__ d_freq,
    const int32_t* __restrict__ d_tokens,
    int count,
    int vocab_offset,
    int local_vocab) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int32_t tok = d_tokens[i];
        int32_t loc = tok - vocab_offset;
        if (loc >= 0 && loc < local_vocab) {
            atomicAdd(&d_freq[loc], 1);
        }
    }
}

__global__ void record_verified_tokens_freq_kernel(
    int32_t* __restrict__ d_freq,
    const int32_t* __restrict__ d_verify_pack, // [accepted, bonus_tok, draft_toks[0..6]]
    int vocab_offset,
    int local_vocab) {
    if (threadIdx.x != 0) return;
    int accepted = d_verify_pack[0];
    int32_t bonus = d_verify_pack[1];
    for (int i = 0; i < accepted && i < kDsparkGamma; ++i) {
        int32_t loc = d_verify_pack[2 + i] - vocab_offset;
        if (loc >= 0 && loc < local_vocab) d_freq[loc] += 1;
    }
    int32_t bloc = bonus - vocab_offset;
    if (bloc >= 0 && bloc < local_vocab) d_freq[bloc] += 1;
}

// ============================================================================
// Pass 1: Prepare scaled logits (penalties + inv_temp) & per-row local max
//   - For DSpark verify: blocks 0..7 = target rows (FP16 -> FP32),
//                        blocks 8..14 = draft rows (already scaled FP32!)
// ============================================================================
template <bool SrcIsFp32, bool WithDraftRows>
__global__ void prepare_logits_and_max_kernel(
    const __half* __restrict__ target_fp16,
    const float* target_fp32_in,
    float* target_out,                        // [num_target_rows, local_vocab] (may alias target_fp32_in!)
    const float* __restrict__ draft_scaled,   // [7, local_vocab] (if WithDraftRows)
    const int32_t* __restrict__ d_token_freq, // [local_vocab]
    const int32_t* __restrict__ draft_toks,   // [7] (if WithDraftRows)
    GpuSamplingConfig cfg,
    int num_target_rows,
    int vocab_offset,
    int local_vocab,
    float* __restrict__ row_max_out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    float mx = -FLT_MAX;
    if (!WithDraftRows || row < num_target_rows) {
        // Cache preceding draft tokens in registers for exact sequential penalty accounting!
        int32_t prev_d[kDsparkGamma];
        if constexpr (WithDraftRows) {
            if (cfg.has_penalties && row > 0) {
                for (int k = 0; k < row && k < kDsparkGamma; ++k) prev_d[k] = draft_toks[k];
            }
        }
        const size_t base = static_cast<size_t>(row) * local_vocab;
        float* dst = target_out + base;
        for (int i = tid; i < local_vocab; i += blockDim.x) {
            float v;
            if constexpr (SrcIsFp32) {
                v = target_fp32_in[base + i];
            } else {
                v = __half2float(target_fp16[base + i]);
            }
            if (cfg.has_penalties) {
                int cnt = d_token_freq[i];
                if constexpr (WithDraftRows) {
                    if (row > 0) {
                        int32_t gid = vocab_offset + i;
                        for (int k = 0; k < row && k < kDsparkGamma; ++k) {
                            if (prev_d[k] == gid) ++cnt;
                        }
                    }
                }
                if (cnt > 0) {
                    if (cfg.rep_penalty != 1.0f) {
                        v = (v > 0.0f) ? (v / cfg.rep_penalty) : (v * cfg.rep_penalty);
                    }
                    v -= cfg.pres_penalty;
                    v -= cfg.freq_penalty * static_cast<float>(cnt);
                }
            }
            float z = v * cfg.inv_temp;
            dst[i] = z;
            mx = fmaxf(mx, z);
        }
    } else {
        const int d_row = row - num_target_rows;
        const float* src = draft_scaled + static_cast<size_t>(d_row) * local_vocab;
        for (int i = tid; i < local_vocab; i += blockDim.x) {
            mx = fmaxf(mx, src[i]);
        }
    }

    mx = block_reduce_max_256(mx);
    if (tid == 0) row_max_out[row] = mx;
}

// ============================================================================
// Pass 2: Exponentiate in-place & compute local sum per row
// ============================================================================
template <bool WithDraftRows>
__global__ void exp_and_sum_kernel(
    float* __restrict__ target_buf,
    float* __restrict__ draft_buf,
    const float* __restrict__ row_global_max,
    int num_target_rows,
    int local_vocab,
    float* __restrict__ row_sum_out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float gmax = row_global_max[row];

    float* ptr = (!WithDraftRows || row < num_target_rows)
                     ? (target_buf + static_cast<size_t>(row) * local_vocab)
                     : (draft_buf + static_cast<size_t>(row - num_target_rows) * local_vocab);

    float sum = 0.0f;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        float e = expf(ptr[i] - gmax);
        ptr[i] = e;
        sum += e;
    }
    sum = block_reduce_sum_256(sum);
    if (tid == 0) row_sum_out[row] = sum;
}

// ============================================================================
// Pass 3: Normalize probs (and apply min_p to target rows; optionally save local shard sum!)
// ============================================================================
template <bool WithDraftRows>
__global__ void normalize_and_minp_kernel(
    float* __restrict__ target_buf,
    float* __restrict__ draft_buf,
    const float* __restrict__ row_global_sum,
    GpuSamplingConfig cfg,
    int num_target_rows,
    int local_vocab,
    float* __restrict__ target_local_sum_out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float gsum = row_global_sum[row];
    const float inv_s = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    const bool is_target = (!WithDraftRows || row < num_target_rows);
    const float min_thresh = (is_target && cfg.min_p > 0.0f) ? (cfg.min_p * inv_s) : 0.0f;

    float* ptr = is_target
                     ? (target_buf + static_cast<size_t>(row) * local_vocab)
                     : (draft_buf + static_cast<size_t>(row - num_target_rows) * local_vocab);

    float lsum = 0.0f;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        float p = ptr[i] * inv_s;
        if (min_thresh > 0.0f && p < min_thresh) p = 0.0f;
        ptr[i] = p;
        if (is_target && target_local_sum_out != nullptr) lsum += p;
    }
    if (is_target && target_local_sum_out != nullptr) {
        lsum = block_reduce_sum_256(lsum);
        if (tid == 0) target_local_sum_out[row] = lsum;
    }
}

// ============================================================================
// Exact 4-Pass 128-Bin IEEE-754 Radix top_k / top_p Selection (ALL rows in parallel!)
// ============================================================================
__global__ void radix_init_kernel(
    uint32_t* __restrict__ prefix,
    float* __restrict__ sum_abv,
    uint32_t* __restrict__ cnt_abv,
    uint32_t* __restrict__ done,
    int num_rows) {
    int r = threadIdx.x;
    if (r < num_rows) {
        prefix[r] = 0u;
        sum_abv[r] = 0.0f;
        cnt_abv[r] = 0u;
        done[r] = 0u;
    }
}

__global__ void radix_hist_pass_kernel(
    const float* __restrict__ target_probs,
    const uint32_t* __restrict__ prefix,
    const uint32_t* __restrict__ done,
    BinSumCnt* __restrict__ hist_out, // [num_rows, 128]
    int local_vocab,
    int pass) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float s_sum[kRadixBins];
    __shared__ uint32_t s_cnt[kRadixBins];
    if (tid < kRadixBins) {
        s_sum[tid] = 0.0f;
        s_cnt[tid] = 0u;
    }
    __syncthreads();

    if (done[row] == 0u) {
        const int shift = 21 - 7 * pass;
        const uint32_t match_shift = shift + 7;
        const uint32_t target_pfx = (pass > 0) ? (prefix[row] >> match_shift) : 0u;
        const float* ptr = target_probs + static_cast<size_t>(row) * local_vocab;

        for (int i = tid; i < local_vocab; i += blockDim.x) {
            float p = ptr[i];
            if (p <= 1e-9f) continue; // avoids serialized atomicAdd on bin 0; matches >1e-9f support!
            uint32_t key = prob_to_key28(p);
            if (pass == 0 || ((key >> match_shift) == target_pfx)) {
                int b = static_cast<int>((key >> shift) & 127u);
                atomicAdd(&s_sum[b], p);
                atomicAdd(&s_cnt[b], 1u);
            }
        }
    }
    __syncthreads();

    if (tid < kRadixBins) {
        hist_out[row * kRadixBins + tid] = BinSumCnt{s_sum[tid], s_cnt[tid]};
    }
}

__global__ void radix_select_bin_kernel(
    const BinSumCnt* __restrict__ global_hist,
    uint32_t* __restrict__ prefix,
    float* __restrict__ sum_abv,
    uint32_t* __restrict__ cnt_abv,
    uint32_t* __restrict__ done,
    GpuSamplingConfig cfg,
    int num_rows,
    int pass) {
    const int r = threadIdx.x;
    if (r >= num_rows || done[r] != 0u) return;

    const int shift = 21 - 7 * pass;
    const BinSumCnt* h = global_hist + r * kRadixBins;
    double cum_s = static_cast<double>(sum_abv[r]);
    uint32_t cum_c = cnt_abv[r];
    int found = -1;

    for (int b = kRadixBins - 1; b >= 0; --b) {
        uint32_t bc = h[b].cnt;
        if (bc == 0u) continue;
        double bs = static_cast<double>(h[b].sum);
        bool hit_p = cfg.do_topp && (cum_s + bs >= static_cast<double>(cfg.top_p));
        bool hit_k = cfg.do_topk && (cum_c + bc >= static_cast<uint32_t>(cfg.top_k));
        if (hit_p || hit_k) {
            found = b;
            break;
        }
        cum_s += bs;
        cum_c += bc;
    }

    if (found >= 0) {
        sum_abv[r] = static_cast<float>(cum_s);
        cnt_abv[r] = cum_c;
        prefix[r] |= (static_cast<uint32_t>(found) << shift);
    } else {
        if (pass == 0) {
            // Total positive support is below top_p and top_k -> keep all positive tokens
            prefix[r] = 0u;
        }
        // If pass > 0, FP32 rounding put us at the bottom of the current prefix bucket; keep prefix[r] as lower bound!
        done[r] = 1u;
    }
}

// Apply exact radix cutoff key_star and compute post-filter local sum per row
__global__ void apply_radix_cutoff_kernel(
    float* __restrict__ target_probs,
    const uint32_t* __restrict__ prefix,
    int local_vocab,
    float* __restrict__ row_sum_out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t key_star = prefix[row];
    float* ptr = target_probs + static_cast<size_t>(row) * local_vocab;

    float sum = 0.0f;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        float p = ptr[i];
        if (p > 0.0f) {
            if (key_star > 0u && prob_to_key28(p) < key_star) {
                ptr[i] = 0.0f;
            } else {
                sum += p;
            }
        }
    }
    sum = block_reduce_sum_256(sum);
    if (tid == 0) row_sum_out[row] = sum;
}

__global__ void renorm_rows_kernel(
    float* __restrict__ target_probs,
    const float* __restrict__ row_global_sum,
    int local_vocab,
    float* __restrict__ local_shard_sum_out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float gsum = row_global_sum[row];
    const float inv_s = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    float* ptr = target_probs + static_cast<size_t>(row) * local_vocab;

    float lsum = 0.0f;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        float p = ptr[i] * inv_s;
        ptr[i] = p;
        if (local_shard_sum_out != nullptr) lsum += p;
    }
    if (local_shard_sum_out != nullptr) {
        lsum = block_reduce_sum_256(lsum);
        if (tid == 0) local_shard_sum_out[row] = lsum;
    }
}

// ============================================================================
// Exact Distributed CDF Sampler (1 block of 256 threads; runs on winning rank only!)
// ============================================================================
__global__ void sample_cdf_local_kernel(
    const float* __restrict__ d_prob,         // [local_vocab]
    const float* __restrict__ d_shard_sums_8, // [8]
    int rank,
    int local_vocab,
    uint64_t seed,
    uint64_t sample_ctr,
    const int32_t* __restrict__ d_fallback_tok, // used if total_sum <= 1e-12
    const int32_t* __restrict__ d_verify_meta,  // optional: if non-null, fallback = draft_toks[meta[0]]
    const int32_t* __restrict__ draft_toks,
    int32_t* __restrict__ d_tok_in) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32; // 8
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
                if (d_verify_meta != nullptr && draft_toks != nullptr) {
                    int acc = d_verify_meta[0];
                    d_tok_in[0] = (acc < kDsparkGamma) ? draft_toks[acc] : 0;
                } else if (d_fallback_tok != nullptr) {
                    d_tok_in[0] = d_fallback_tok[0];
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

    // Winning rank: exact contiguous block CDF scan in FP64!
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

// ============================================================================
// Lossless Speculative Rejection Verification & Residual Distribution Builder
// ============================================================================
__global__ void gather_draft_pq_kernel(
    const float* __restrict__ target_probs, // [8, local_vocab]
    const float* __restrict__ draft_probs,  // [7, local_vocab]
    const int32_t* __restrict__ draft_toks, // [7]
    int vocab_offset,
    int local_vocab,
    float* __restrict__ pq_in) {            // [14]
    int i = threadIdx.x;
    if (i < kDsparkGamma) {
        int32_t loc = draft_toks[i] - vocab_offset;
        if (loc >= 0 && loc < local_vocab) {
            pq_in[2 * i]     = target_probs[static_cast<size_t>(i) * local_vocab + loc];
            pq_in[2 * i + 1] = draft_probs[static_cast<size_t>(i) * local_vocab + loc];
        } else {
            pq_in[2 * i]     = 0.0f;
            pq_in[2 * i + 1] = 0.0f;
        }
    }
}

__global__ void rejection_and_residual_kernel(
    const float* __restrict__ pq_global,    // [14]: (p[i], q[i]) for i=0..6
    const float* __restrict__ target_probs, // [8, local_vocab]
    const float* __restrict__ draft_probs,  // [7, local_vocab]
    int local_vocab,
    uint64_t seed,
    uint64_t reject_ctr,
    float* __restrict__ residual_out,       // [local_vocab]
    float* __restrict__ local_res_sum_out,  // [1]
    int32_t* __restrict__ verify_meta_out) {// [2]: [accepted, rejected]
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
    const float* t_row = target_probs + static_cast<size_t>(acc) * local_vocab;
    const float* d_row = rej ? (draft_probs + static_cast<size_t>(acc) * local_vocab) : nullptr;

    float sum = 0.0f;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        float w = rej ? fmaxf(0.0f, t_row[i] - d_row[i]) : t_row[i];
        residual_out[i] = w;
        sum += w;
    }
    sum = block_reduce_sum_256(sum);
    if (tid == 0) local_res_sum_out[0] = sum;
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

// Helper: run 4-pass radix top_k / top_p + renorm on `num_rows` target probability rows
void run_radix_and_renorm(const DualQuadRuntime& rt, int rank,
                          SamplerScratch& sc,
                          float* target_probs,
                          const GpuSamplingConfig& cfg,
                          int num_rows,
                          float* single_row_local_sum_out,
                          cudaStream_t stream) {
    if (cfg.do_topk || cfg.do_topp) {
        radix_init_kernel<<<1, 32, 0, stream>>>(
            sc.d_radix_prefix, sc.d_radix_sum_abv, sc.d_radix_cnt_abv, sc.d_radix_done, num_rows);
        for (int pass = 0; pass < 4; ++pass) {
            radix_hist_pass_kernel<<<num_rows, 256, 0, stream>>>(
                target_probs, sc.d_radix_prefix, sc.d_radix_done, sc.d_radix_hist, kVocabPerRank, pass);
            dual_quad_allreduce_bins_small(rt, rank, sc.d_radix_hist,
                                           static_cast<size_t>(num_rows) * kRadixBins, stream);
            radix_select_bin_kernel<<<1, 32, 0, stream>>>(
                sc.d_radix_hist, sc.d_radix_prefix, sc.d_radix_sum_abv, sc.d_radix_cnt_abv,
                sc.d_radix_done, cfg, num_rows, pass);
        }
        apply_radix_cutoff_kernel<<<num_rows, 256, 0, stream>>>(
            target_probs, sc.d_radix_prefix, kVocabPerRank, sc.d_row_sum_in);
        dual_quad_tiny_allreduce_fp32_sum(rt, rank, sc.d_row_sum_in, sc.d_row_sum_out, num_rows, stream);
        renorm_rows_kernel<<<num_rows, 256, 0, stream>>>(
            target_probs, sc.d_row_sum_out, kVocabPerRank, single_row_local_sum_out);
    } else if (cfg.min_p > 0.0f) {
        // min_p zeroed tail entries -> renormalize target rows
        dual_quad_tiny_allreduce_fp32_sum(rt, rank, sc.d_row_sum_in, sc.d_row_sum_out, num_rows, stream);
        renorm_rows_kernel<<<num_rows, 256, 0, stream>>>(
            target_probs, sc.d_row_sum_out, kVocabPerRank, single_row_local_sum_out);
    }
}

} // namespace

SamplerScratch alloc_sampler_scratch(GpuArena& arena) {
    SamplerScratch sc{};
    sc.d_token_freq    = arena.alloc<int32_t>(kVocabPerRank);
    sc.d_inv_temp      = arena.alloc<float>(1);
    sc.d_rng_seed      = arena.alloc<uint64_t>(1);
    sc.d_row_max_in    = arena.alloc<float>(16);
    sc.d_row_max_out   = arena.alloc<float>(16);
    sc.d_row_sum_in    = arena.alloc<float>(16);
    sc.d_row_sum_out   = arena.alloc<float>(16);
    sc.d_shard_sums_8x = arena.alloc<float>(kWorldSize);
    sc.d_pq_in         = arena.alloc<float>(16);
    sc.d_pq_out        = arena.alloc<float>(16);
    sc.d_residual_prob = arena.alloc<float>(kVocabPerRank);
    sc.d_tok_in        = arena.alloc<int32_t>(4);
    sc.d_tok_out       = arena.alloc<int32_t>(4);
    sc.d_verify_meta   = arena.alloc<int32_t>(2);
    sc.d_verify_pack   = arena.alloc<int32_t>(16);
    sc.d_radix_prefix  = arena.alloc<uint32_t>(kDsparkVerifyWidth);
    sc.d_radix_sum_abv = arena.alloc<float>(kDsparkVerifyWidth);
    sc.d_radix_cnt_abv = arena.alloc<uint32_t>(kDsparkVerifyWidth);
    sc.d_radix_done    = arena.alloc<uint32_t>(kDsparkVerifyWidth);
    sc.d_radix_hist    = arena.alloc<BinSumCnt>(static_cast<size_t>(kDsparkVerifyWidth) * kRadixBins);
    return sc;
}

void gpu_sampler_reset_freq(SamplerScratch& sc, cudaStream_t stream) {
    CHECK_CUDA(cudaMemsetAsync(sc.d_token_freq, 0, kVocabPerRank * sizeof(int32_t), stream));
}

void gpu_sampler_record_tokens(SamplerScratch& sc, int rank,
                               const int32_t* d_tokens, int count,
                               cudaStream_t stream) {
    if (count <= 0) return;
    int blocks = std::min(32, (count + 255) / 256);
    record_tokens_freq_kernel<<<blocks, 256, 0, stream>>>(
        sc.d_token_freq, d_tokens, count, rank * kVocabPerRank, kVocabPerRank);
}

void gpu_sample_single_row(const DualQuadRuntime& rt, int rank,
                           SamplerScratch& sc,
                           const __half* src_fp16,
                           const float* src_fp32,
                           float* probs_buf,
                           const GpuSamplingConfig& cfg,
                           uint64_t seed, uint64_t step_ctr,
                           const int32_t* d_fallback_tok,
                           int32_t* d_out_tok,
                           cudaStream_t stream) {
    if (src_fp32 != nullptr) {
        prepare_logits_and_max_kernel<true, false><<<1, 256, 0, stream>>>(
            nullptr, src_fp32, probs_buf, nullptr, sc.d_token_freq, nullptr,
            cfg, 1, rank * kVocabPerRank, kVocabPerRank, sc.d_row_max_in);
    } else {
        prepare_logits_and_max_kernel<false, false><<<1, 256, 0, stream>>>(
            src_fp16, nullptr, probs_buf, nullptr, sc.d_token_freq, nullptr,
            cfg, 1, rank * kVocabPerRank, kVocabPerRank, sc.d_row_max_in);
    }
    dual_quad_tiny_allreduce_fp32_max(rt, rank, sc.d_row_max_in, sc.d_row_max_out, 1, stream);

    exp_and_sum_kernel<false><<<1, 256, 0, stream>>>(
        probs_buf, nullptr, sc.d_row_max_out, 1, kVocabPerRank, sc.d_row_sum_in);
    dual_quad_tiny_allreduce_fp32_sum(rt, rank, sc.d_row_sum_in, sc.d_row_sum_out, 1, stream);

    // Normalize + min_p; always capture local shard sum into sc.d_row_sum_in[0]
    normalize_and_minp_kernel<false><<<1, 256, 0, stream>>>(
        probs_buf, nullptr, sc.d_row_sum_out, cfg, 1, kVocabPerRank, sc.d_row_sum_in);

    // Optional top_k / top_p / min_p renorm (updates sc.d_row_sum_in[0] with post-filter shard sum)
    run_radix_and_renorm(rt, rank, sc, probs_buf, cfg, 1, sc.d_row_sum_in, stream);

    // Exact distributed CDF sample across 8 GPUs
    dual_quad_tiny_allgather_fp32(rt, rank, sc.d_row_sum_in, sc.d_shard_sums_8x, 1, stream);
    sample_cdf_local_kernel<<<1, 256, 0, stream>>>(
        probs_buf, sc.d_shard_sums_8x, rank, kVocabPerRank,
        seed, step_ctr, d_fallback_tok, nullptr, nullptr, sc.d_tok_in);
    dual_quad_tiny_allreduce_int32_sum(rt, rank, sc.d_tok_in, d_out_tok, 1, stream);

    if (cfg.has_penalties) {
        gpu_sampler_record_tokens(sc, rank, d_out_tok, 1, stream);
    }
}

void gpu_dspark_verify_and_sample(const DualQuadRuntime& rt, int rank,
                                  SamplerScratch& sc,
                                  const __half* target_logits_fp16,
                                  float* draft_scaled_logits_fp32,
                                  const int32_t* draft_toks,
                                  float* target_probs_buf,
                                  const GpuSamplingConfig& cfg,
                                  uint64_t seed, uint64_t step_ctr,
                                  int32_t* d_out_pack,
                                  cudaStream_t stream) {
    constexpr int kTargetRows = kDsparkVerifyWidth; // 8
    constexpr int kTotalRows  = kDsparkVerifyWidth + kDsparkGamma; // 15

    // 1. Batched 15-row softmax (8 target rows with penalties + 7 draft rows already scaled by inv_temp!)
    prepare_logits_and_max_kernel<false, true><<<kTotalRows, 256, 0, stream>>>(
        target_logits_fp16, nullptr, target_probs_buf, draft_scaled_logits_fp32,
        sc.d_token_freq, draft_toks, cfg, kTargetRows,
        rank * kVocabPerRank, kVocabPerRank, sc.d_row_max_in);
    dual_quad_tiny_allreduce_fp32_max(rt, rank, sc.d_row_max_in, sc.d_row_max_out, kTotalRows, stream);

    exp_and_sum_kernel<true><<<kTotalRows, 256, 0, stream>>>(
        target_probs_buf, draft_scaled_logits_fp32, sc.d_row_max_out,
        kTargetRows, kVocabPerRank, sc.d_row_sum_in);
    dual_quad_tiny_allreduce_fp32_sum(rt, rank, sc.d_row_sum_in, sc.d_row_sum_out, kTotalRows, stream);

    float* minp_sum_ptr = (!cfg.do_topk && !cfg.do_topp && cfg.min_p > 0.0f) ? sc.d_row_sum_in : nullptr;
    normalize_and_minp_kernel<true><<<kTotalRows, 256, 0, stream>>>(
        target_probs_buf, draft_scaled_logits_fp32, sc.d_row_sum_out,
        cfg, kTargetRows, kVocabPerRank, minp_sum_ptr);

    // 2. Exact 4-pass IEEE-754 Radix top_k / top_p truncation & renorm on the 8 target rows!
    run_radix_and_renorm(rt, rank, sc, target_probs_buf, cfg, kTargetRows, nullptr, stream);

    // 3. Gather exact (p[i], q[i]) for i = 0..6 across all 8 GPUs (14 floats = 56 bytes!)
    gather_draft_pq_kernel<<<1, 32, 0, stream>>>(
        target_probs_buf, draft_scaled_logits_fp32, draft_toks,
        rank * kVocabPerRank, kVocabPerRank, sc.d_pq_in);
    dual_quad_tiny_allreduce_fp32_sum(rt, rank, sc.d_pq_in, sc.d_pq_out, 2 * kDsparkGamma, stream);

    // 4. Lossless speculative rejection test + build residual norm(max(0, p - q)) or bonus row 7!
    rejection_and_residual_kernel<<<1, 256, 0, stream>>>(
        sc.d_pq_out, target_probs_buf, draft_scaled_logits_fp32, kVocabPerRank,
        seed, step_ctr * 16ULL, sc.d_residual_prob, sc.d_row_sum_in, sc.d_verify_meta);

    // 5. Exact distributed CDF sample for bonus_tok across 8 GPUs!
    dual_quad_tiny_allgather_fp32(rt, rank, sc.d_row_sum_in, sc.d_shard_sums_8x, 1, stream);
    sample_cdf_local_kernel<<<1, 256, 0, stream>>>(
        sc.d_residual_prob, sc.d_shard_sums_8x, rank, kVocabPerRank,
        seed, step_ctr * 16ULL + 15ULL, nullptr, sc.d_verify_meta, draft_toks, sc.d_tok_in);
    dual_quad_tiny_allreduce_int32_sum(rt, rank, sc.d_tok_in, sc.d_tok_out, 1, stream);

    // 6. Pack [accepted, bonus_tok, draft_toks[0..6]] into d_out_pack[0..8] (36 bytes!)
    pack_verify_out_kernel<<<1, 32, 0, stream>>>(
        sc.d_verify_meta, sc.d_tok_out, draft_toks, d_out_pack);

    // 7. Update per-GPU token frequency counters if penalties are active!
    if (cfg.has_penalties) {
        record_verified_tokens_freq_kernel<<<1, 1, 0, stream>>>(
            sc.d_token_freq, d_out_pack, rank * kVocabPerRank, kVocabPerRank);
    }
}

} // namespace ernie55
