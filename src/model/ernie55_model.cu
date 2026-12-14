#include "model/ernie55_model.h"

#include "comm/collectives.cuh"
#include "common/cuda_utils.h"
#include "kernels/gemm_fp16.cuh"
#include "kernels/hca_attn.cuh"
#include "kernels/mhc_norm_act.cuh"
#include "kernels/mla_dsa_attn.cuh"
#include "kernels/moe_nvfp4.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_set>

namespace ernie55 {

namespace {

// ============================================================================
// Small Fused Plumbing Kernels (Zero extra round-trips, 100% Graph-Capturable!)
// ============================================================================
__global__ void rmsnorm_strided_fp16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int rows, int cols, int in_stride, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int vecs = cols >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * in_stride);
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
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_sum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (nthreads >> 5)) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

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
            oh[j] = __floats2half2_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        yr[i] = ov;
    }
}

__device__ __forceinline__ float situ_elem(float gate, float up) {
    float g = kSituBeta * tanhf(gate * (1.0f / kSituBeta)) * (1.0f / (1.0f + expf(-gate)));
    float u = kSituLinearBeta * tanhf(up * (1.0f / kSituLinearBeta));
    return g * u;
}

__global__ void split_fc1_and_shared_situ_kernel(
    const __half* __restrict__ fc1_sh,
    __half* __restrict__ fc1_local,
    __half* __restrict__ shared_inter,
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int d = threadIdx.x; // 0..255
    const __half* row = fc1_sh + static_cast<size_t>(t) * (kMoeQuadLatent + 2 * kMoeQuadShared);
    __half* dst_fc1 = fc1_local + static_cast<size_t>(t) * kMoeQuadLatent;
    __half* dst_sh  = shared_inter + static_cast<size_t>(t) * kMoeQuadShared;

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int col = d + u * 256;
        dst_fc1[col] = row[col];
        float g = __half2float(row[kMoeQuadLatent + col]);
        float up = __half2float(row[kMoeQuadLatent + kMoeQuadShared + col]);
        dst_sh[col] = __float2half_rn(situ_elem(g, up));
    }
}

__global__ void rmsnorm_slice_quad_kernel(
    const __half* __restrict__ routed_full,
    const __half* __restrict__ latent_norm,
    __half* __restrict__ fc2_q_in,
    int T, int qrank) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255
    const uint4* xr = reinterpret_cast<const uint4*>(routed_full + static_cast<size_t>(t) * kMoeLatentSize);

    uint4 xv = xr[tid];
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
    float sum_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(xh[j]);
        sum_sq += f.x * f.x + f.y * f.y;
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
        if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(kMoeLatentSize) + kRmsNormEps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    const int q_start = qrank * (kMoeQuadLatent >> 3);
    if (tid >= q_start && tid < q_start + (kMoeQuadLatent >> 3)) {
        uint4 wv = reinterpret_cast<const uint4*>(latent_norm)[tid];
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        uint4 ov;
        __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 wf = __half22float2(wh[j]);
            oh[j] = __floats2half2_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        reinterpret_cast<uint4*>(fc2_q_in + static_cast<size_t>(t) * kMoeQuadLatent)[tid - q_start] = ov;
    }
}

__global__ void hc_mean_to_aux_slice_kernel(
    const __half* __restrict__ residual,
    __half* __restrict__ aux_concat,
    int T, int slot) {
    const int t = blockIdx.x;
    if (t >= T) return;
    constexpr int kVecs = kHiddenSize / 8;
    const uint4* base = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(t) * kHcFlatDim);
    uint4* dst = reinterpret_cast<uint4*>(
        aux_concat + static_cast<size_t>(t) * (kDsparkNumStages * kHiddenSize) +
        static_cast<size_t>(slot) * kHiddenSize);
    for (int i = threadIdx.x; i < kVecs; i += blockDim.x) {
        uint4 v0 = base[0 * kVecs + i];
        uint4 v1 = base[1 * kVecs + i];
        uint4 v2 = base[2 * kVecs + i];
        uint4 v3 = base[3 * kVecs + i];
        const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
        const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
        uint4 out;
        __half2* ho = reinterpret_cast<__half2*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __half22float2(h0[j]);
            float2 f1 = __half22float2(h1[j]);
            float2 f2 = __half22float2(h2[j]);
            float2 f3 = __half22float2(h3[j]);
            ho[j] = __floats2half2_rn(0.25f * (f0.x + f1.x + f2.x + f3.x),
                                      0.25f * (f0.y + f1.y + f2.y + f3.y));
        }
        dst[i] = out;
    }
}

// Copy drafted tokens [0..6] -> m.token_ids[1..7], set m.positions[7], and propagate slot_id[0] -> [7]!
__global__ void prepare_verify_inputs_kernel(
    int32_t* __restrict__ token_ids,
    int32_t* __restrict__ positions,
    int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ draft_out_tokens) {
    int i = threadIdx.x;
    if (i < kDsparkGamma) {
        token_ids[1 + i] = draft_out_tokens[i];
    }
    if (i == 0) {
        positions[kDsparkGamma] = positions[kDsparkGamma - 1] + 1;
        slot_ids[kDsparkGamma] = slot_ids[0];
    }
}

__global__ void fp16_to_fp32_vec_kernel(const __half* __restrict__ src,
                                        float* __restrict__ dst,
                                        size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

void init_engine_scratch(EngineScratch& sc, int max_T, int max_ctx, int max_slots) {
    // 600 MiB static scratch arena per GPU (handles 512K DSA idx_scores + B=64 decode + 2x1024 prefill!)
    sc.arena.init(600ULL << 20);

    for (int s = 0; s < kNumPingPongSlots; ++s) {
        auto& m = sc.mb[s];
        m.token_ids  = sc.arena.alloc<int32_t>(max_T);
        m.positions  = sc.arena.alloc<int32_t>(max_T);
        m.slot_ids   = sc.arena.alloc<int32_t>(max_T);
        m.residual   = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHcFlatDim);
        m.tmp_embed  = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHiddenSize);
        m.x_norm     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHiddenSize);
        m.hc_post    = sc.arena.alloc<float>(static_cast<size_t>(max_T) * kHcMult);
        m.hc_comb    = sc.arena.alloc<float>(static_cast<size_t>(max_T) * kHcMult * kHcMult);
        m.hc_mix     = sc.arena.alloc<float>(static_cast<size_t>(max_T) * kHcMixDim);
        m.hc_sq      = sc.arena.alloc<float>(max_T);
        m.hc_part    = sc.arena.alloc<float>(static_cast<size_t>(max_T) * 16 * 25);

        m.qkv_a      = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * (kMlaQLoraRank + kMlaKvCacheDim));
        m.q_a_norm   = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHcaQLoraRank);
        m.wq_b_out   = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * (kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank));
        m.mla_gate   = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * (kMlaLocalHeads * kMlaVHeadDim));
        m.q_attn     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kMlaLocalHeads * kMlaKvCacheDim);
        m.attn_o     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHcaLocalHeads * kHcaHeadDim);
        m.o_v_mla    = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kMlaLocalHeads * kMlaVHeadDim);
        m.vha_lat    = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHcaVhaRank * kHcaHeadDim);
        m.o_lora     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHcaOLoraRank);
        m.sub_out    = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHiddenSize);
        m.comp_buf   = sc.arena.alloc<float>(static_cast<size_t>(max_T) * (2 * kHcaHeadDim));

        m.dense_gu   = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * (2 * kDenseInterPerRank));
        m.dense_mid  = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kDenseInterPerRank);
        m.fc1_sh     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * (kMoeQuadLatent + 2 * kMoeQuadShared));
        m.fc1_local  = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kMoeQuadLatent);
        m.latent     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kMoeLatentSize);
        m.sh_inter   = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kMoeQuadShared);
        m.routed     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kMoeLatentSize);
        m.fc2_in     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kMoeQuadLatent);

        m.sub_out_global = sc.arena.alloc<__half>(static_cast<size_t>(kMaxDecodeBatch) * kHiddenSize);
        m.vha_lat_global = sc.arena.alloc<__half>(static_cast<size_t>(kMaxDecodeBatch) * kHcaVhaRank * kHcaHeadDim);
        m.res_base       = sc.arena.alloc<__half>(static_cast<size_t>(kMaxDecodeBatch) * kHcFlatDim);
        m.hc_part32      = sc.arena.alloc<float>(static_cast<size_t>(kMaxDecodeBatch) * 64 * 25);
        m.sh_gu          = sc.arena.alloc<__half>(static_cast<size_t>(kMaxDecodeBatch) * (2 * kMoeQuadShared));

        m.aux_concat = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * (kDsparkNumStages * kHiddenSize));
    }

    sc.hca_sc  = alloc_hca_scratch(sc.arena);
    sc.mla_sc  = alloc_mla_scratch(sc.arena, max_T, max_ctx);
    sc.moe_sc  = alloc_moe_scratch(sc.arena, max_T);
    sc.samp_sc = alloc_sampler_scratch(sc.arena, max_slots);

    sc.final_h           = sc.arena.alloc<__half>(static_cast<size_t>(kMaxDecodeBatch) * kHiddenSize);
    sc.gather_res        = sc.arena.alloc<__half>(static_cast<size_t>(kMaxDecodeBatch) * kHcFlatDim);
    sc.local_logits_fp16 = sc.arena.alloc<__half>(static_cast<size_t>(kMaxDecodeBatch) * kVocabPerRank);
    sc.local_logits_fp32 = sc.arena.alloc<float>(static_cast<size_t>(kDsparkVerifyWidth) * kVocabPerRank);
    sc.argmax_out        = sc.arena.alloc<int32_t>(kDsparkVerifyWidth);

    sc.main_proj_local   = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * (kHiddenSize / kQuadSize));
    sc.main_proj_out     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHiddenSize);
    sc.main_norm_out     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHiddenSize);
    sc.commit_kv_tmp     = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * kHcaHeadDim);
    sc.draft_block_kv    = sc.arena.alloc<__half>(static_cast<size_t>(kDsparkGamma) * kHcaHeadDim);
    sc.draft_ctx_len     = sc.arena.alloc<int32_t>(1);
    sc.draft_anchor_tok  = sc.arena.alloc<int32_t>(1);
    sc.draft_out_tokens  = sc.arena.alloc<int32_t>(kDsparkGamma);
    sc.draft_base_logits = sc.arena.alloc<__half>(static_cast<size_t>(kDsparkGamma) * kVocabPerRank);
    sc.markov_prev_emb   = sc.arena.alloc<__half>(kDsparkMarkovRank);
    sc.markov_step_log   = sc.arena.alloc<float>(static_cast<size_t>(kDsparkGamma) * kVocabPerRank);

    sc.full_logits_fp32  = sc.arena.alloc<float>(kVocabSize);

    CHECK_CUDA(cudaHostAlloc(&sc.h_tokens,     static_cast<size_t>(kNumPingPongSlots) * max_T * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&sc.h_pos,        static_cast<size_t>(kNumPingPongSlots) * max_T * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&sc.h_slots,      static_cast<size_t>(kNumPingPongSlots) * max_T * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&sc.h_out_ids,    (kMaxDecodeBatch + 16) * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&sc.h_row_params, kMaxDecodeBatch * sizeof(RowSampleParam), cudaHostAllocDefault));
}

GpuSamplingConfig make_gpu_sampling_cfg(const SamplingParams& p) {
    GpuSamplingConfig cfg{};
    cfg.inv_temp      = 1.0f / std::max(p.temperature, kMinAllowedTemperature);
    cfg.top_p         = p.top_p;
    cfg.top_k         = p.top_k;
    cfg.min_p         = p.min_p;
    cfg.rep_penalty   = p.repetition_penalty;
    cfg.pres_penalty  = p.presence_penalty;
    cfg.freq_penalty  = p.frequency_penalty;
    cfg.has_penalties = (p.repetition_penalty != 1.0f) ||
                        (p.presence_penalty != 0.0f) ||
                        (p.frequency_penalty != 0.0f);
    cfg.do_topk       = (p.top_k > 0 && p.top_k < kVocabSize);
    cfg.do_topp       = (p.top_p > 0.0f && p.top_p < 1.0f);
    return cfg;
}

RowSampleParam make_row_sample_param(const SamplingParams& p, int slot_id, uint64_t seed, uint64_t step_ctr) {
    RowSampleParam r{};
    r.inv_temp     = 1.0f / std::max(p.temperature, kMinAllowedTemperature);
    r.top_p        = p.top_p;
    r.min_p        = p.min_p;
    r.rep_penalty  = p.repetition_penalty;
    r.pres_penalty = p.presence_penalty;
    r.freq_penalty = p.frequency_penalty;
    r.top_k        = p.top_k;
    r.slot_id      = slot_id;
    r.seed         = seed;
    r.step_ctr     = step_ctr;
    bool has_pen   = (p.repetition_penalty != 1.0f) || (p.presence_penalty != 0.0f) || (p.frequency_penalty != 0.0f);
    bool do_topk   = (p.top_k > 0 && p.top_k < kVocabSize);
    bool do_topp   = (p.top_p > 0.0f && p.top_p < 1.0f);
    r.flags        = (has_pen ? kSampFlagPenalties : 0u) |
                     (do_topk ? kSampFlagTopK      : 0u) |
                     (do_topp ? kSampFlagTopP      : 0u);
    return r;
}

int pick_decode_bucket(int B) {
    for (int i = 0; i < kNumDecodeBuckets; ++i) {
        if (kDecodeBuckets[i] >= B) return i;
    }
    return kNumDecodeBuckets - 1;
}

int detect_system_snap_block(const std::vector<int32_t>& prompt, int hint_sys_end) {
    int sys_end = hint_sys_end;
    if (sys_end < 0) {
        // ERNIE 5.5 chat template starts with <|ERNIE_MASK|><|ernie:im_start|>system ... <|ernie:im_end|>\n
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (prompt[i] == kImEndTokenId) {
                sys_end = static_cast<int>(i) + 1;
                break;
            }
        }
    }
    if (sys_end >= kPageSize && sys_end < static_cast<int>(prompt.size())) {
        return (sys_end / kPageSize) - 1;
    }
    return -1;
}

uint64_t next_random_seed() {
    static std::mutex mu;
    static std::mt19937_64 rng{std::random_device{}()};
    std::lock_guard<std::mutex> lk(mu);
    uint64_t s = rng();
    return s ? s : 0x55aacc33119977bbULL;
}

} // namespace

// ============================================================================
// Per-Request Continuous Batching State
// ============================================================================
struct Ernie55Engine::ActiveSeq {
    BatchRequest req;
    std::promise<GenerationStats> promise;
    GenerationStats stats{};

    std::chrono::steady_clock::time_point t_submit;
    std::chrono::steady_clock::time_point t_admit;
    std::chrono::steady_clock::time_point t_dec_start;

    int slot_id = -1;
    int prefill_cursor = 0;      // how many prompt tokens have been prefilled so far
    int cur_pos = 0;             // position of next token to feed during decode (== P initially)
    int32_t anchor_tok = 0;      // next token to feed into decode
    int emitted = 0;
    uint64_t rng_seed = 0;
    uint64_t samp_step_ctr = 1;
    bool decoding = false;
    bool draft_kv_valid = false;
    bool snap_has_draft = false;
    bool keep_going = true;

    // Radix prefix caching & cold-prefix leader state
    uint64_t block0_hash = 0;
    int sys_snap_blk = -1;
    int promote_snap_blk = -1;
    int committed_blocks = 0;
    std::vector<int32_t> all_tokens; // prompt + committed generated tokens (for block cache commit)

    bool is_stop_tok(int32_t tok) const {
        if (req.params.ignore_eos) return false;
        if (tok == kMaskTokenId || tok == kImEndTokenId) return true;
        for (int32_t s : req.params.stop_token_ids) {
            if (tok == s) return true;
        }
        return false;
    }
};

// ============================================================================
// Ernie55Engine Lifecycle
// ============================================================================
Ernie55Engine::~Ernie55Engine() { destroy(); }

HcaPagedKv Ernie55Engine::hca_paged_view(int rank, int hi) const {
    const auto& kv = kv_[rank];
    return HcaPagedKv{kv.hca_swa_ring[hi], kv.hca_comp_kv_pool[hi], kv.hca_comp_ring[hi],
                      kv.d_page_table, kv.max_pages_per_seq};
}

MlaPagedKv Ernie55Engine::mla_paged_view(int rank, int mi) const {
    const auto& kv = kv_[rank];
    return MlaPagedKv{kv.mla_kv_pool[mi], kv.mla_idx_k_pool[mi], kv.d_page_table, kv.max_pages_per_seq};
}

void Ernie55Engine::sync_slot_page_table(int slot_id) {
    const auto& pages = kv_mgr_.slot_pages(slot_id);
    if (pages.empty()) return;
    const int n = static_cast<int>(pages.size());
    rt_.run_all([&](int rank) {
        auto& g = rt_.gpu(rank);
        auto& kv = kv_[rank];
        const size_t row_off = static_cast<size_t>(slot_id) * kv.max_pages_per_seq;
        std::memcpy(kv.h_page_table + row_off, pages.data(), n * sizeof(int32_t));
        CHECK_CUDA(cudaMemcpyAsync(kv.d_page_table + row_off, kv.h_page_table + row_off,
                                   n * sizeof(int32_t), cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
    });
}

void Ernie55Engine::init(const std::string& model_dir, int max_context, bool capture_graphs, int max_slots) {
    if (initialized_) destroy();
    max_context_ = max_context;
    max_slots_ = std::max(1, std::min(max_slots, kMaxActiveSlots));
    if (const char* env_m = std::getenv("ERNIE_PROTO_MASK")) {
        proto_mask_ = std::atoi(env_m);
        std::printf("[ernie55-volta] ERNIE_PROTO_MASK=%d (P1=%d P2=%d P3=%d P4=%d P5=%d)\n",
                    proto_mask_, (proto_mask_>>0)&1, (proto_mask_>>1)&1, (proto_mask_>>2)&1,
                    (proto_mask_>>3)&1, (proto_mask_>>4)&1);
    }

    std::printf("[ernie55-volta] Initializing 8x V100 Dual-Quad Continuous-Batching Engine (max_context=%d, max_slots=%d)...\n",
                max_context_, max_slots_);
    // Pass 0 for unused GpuContext::scratch -> reclaims +1.0 GiB/GPU (+125K KV tokens)!
    rt_.init(0);

    load_time_sec_ = load_ernie55_weights(rt_, model_dir, weights_, max_context_ + 4096);

    // Allocate per-GPU scratch first so cudaMemGetInfo reflects exact remaining VRAM for the paged KV pool!
    rt_.run_all([&](int rank) {
        init_engine_scratch(scratch_[rank], kPrefillMicrobatch, max_context_, max_slots_);
        CHECK_CUDA(cudaDeviceSynchronize());
    });

    size_t free_vram = 0, total_vram = 0;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMemGetInfo(&free_vram, &total_vram));

    // Reserve safe driver / cuBLAS / CUDA-Graph headroom (512 MiB) and fit max paged KV pool!
    const size_t kSafetyHeadroom = 512ULL << 20;
    const int max_pages_per_seq = (max_context_ + kPageSize - 1) / kPageSize + 2;
    size_t fixed_kv = ModelKvCache::fixed_ring_and_meta_bytes(max_slots_, max_pages_per_seq, kMaxPrefixSnapshots);
    while (max_slots_ > 8 &&
           (free_vram < kSafetyHeadroom + fixed_kv + static_cast<size_t>(max_pages_per_seq) * ModelKvCache::bytes_per_page())) {
        max_slots_ /= 2;
        fixed_kv = ModelKvCache::fixed_ring_and_meta_bytes(max_slots_, max_pages_per_seq, kMaxPrefixSnapshots);
    }
    const size_t avail_for_pages = (free_vram > kSafetyHeadroom + fixed_kv + (16ULL << 20))
                                       ? (free_vram - kSafetyHeadroom - fixed_kv - (16ULL << 20))
                                       : (256ULL << 20);
    num_kv_pages_ = static_cast<int>(avail_for_pages / ModelKvCache::bytes_per_page());
    num_kv_pages_ = std::max(num_kv_pages_, 256);

    rt_.run_all([&](int rank) {
        kv_[rank].init(max_context_, max_slots_, num_kv_pages_, kMaxPrefixSnapshots);
        CHECK_CUDA(cudaDeviceSynchronize());
    });

    kv_mgr_.init(max_slots_, num_kv_pages_, kv_[0].max_pages_per_seq, kMaxPrefixSnapshots);
    kv_active_pages_metric_.store(0, std::memory_order_relaxed);
    kv_cached_pages_metric_.store(0, std::memory_order_relaxed);
    kv_free_pages_metric_.store(num_kv_pages_, std::memory_order_relaxed);
    snaps_used_metric_.store(0, std::memory_order_relaxed);

    std::printf("[ernie55-volta] Per-GPU VRAM: weights=%.2f GiB | kv=%.2f GiB (%d pages = %d tok, %d slots, %d snaps) | scratch=%.2f GiB | total=%.2f / %.2f GiB\n",
                weights_[0].arena.used() / double(1ULL << 30),
                kv_[0].arena.used() / double(1ULL << 30),
                num_kv_pages_, num_kv_pages_ * kPageSize, max_slots_, kMaxPrefixSnapshots,
                scratch_[0].arena.used() / double(1ULL << 30),
                (weights_[0].arena.used() + kv_[0].arena.used() + scratch_[0].arena.used()) / double(1ULL << 30),
                total_vram / double(1ULL << 30));
    std::printf("[ernie55-volta] Lab sampling enforced: default T=%.2f, top_p=%.2f (temperature=0 BANNED)\n",
                kLabDefaultTemperature, kLabDefaultTopP);

    initialized_ = true;

    if (capture_graphs) {
        capture_decode_graphs();
    }

    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        start_scheduler_locked();
    }
}

void Ernie55Engine::destroy() {
    if (!initialized_) return;
    stop_scheduler();
    rt_.run_all([&](int rank) {
        CHECK_CUDA(cudaDeviceSynchronize());
        scratch_[rank].destroy();
        kv_[rank].destroy();
        weights_[rank].destroy();
    });
    rt_.destroy();
    graphs_captured_ = false;
    initialized_ = false;
}

void Ernie55Engine::reset_cache() {
    std::unique_lock<std::mutex> lk(sched_mu_);
    if (!sched_running_) {
        kv_mgr_.clear_unpinned_cache();
        return;
    }
    reset_cache_requested_ = true;
    sched_cv_.notify_one();
    idle_cv_.wait(lk, [&] { return !reset_cache_requested_ || !sched_running_; });
}

void Ernie55Engine::start_scheduler_locked() {
    if (sched_running_) return;
    sched_stop_ = false;
    sched_running_ = true;
    sched_thread_ = std::thread(&Ernie55Engine::scheduler_loop, this);
}

void Ernie55Engine::stop_scheduler() {
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        if (!sched_running_) return;
        sched_stop_ = true;
        sched_cv_.notify_all();
    }
    if (sched_thread_.joinable()) sched_thread_.join();
    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        sched_running_ = false;
        idle_cv_.notify_all();
    }
}

std::future<GenerationStats> Ernie55Engine::submit(BatchRequest req) {
    sanitize_sampling_params(req.params);
    auto seq = std::make_shared<ActiveSeq>();
    seq->req = std::move(req);
    seq->t_submit = std::chrono::steady_clock::now();
    seq->stats.effective_temperature = seq->req.params.temperature;
    seq->stats.effective_top_p = seq->req.params.top_p;
    seq->rng_seed = seq->req.params.seed ? seq->req.params.seed : next_random_seed();
    seq->sys_snap_blk = detect_system_snap_block(seq->req.prompt_tokens, seq->req.system_end_pos);
    if (seq->req.prompt_tokens.size() >= kPageSize) {
        seq->block0_hash = hash_kv_block_128(0ULL, seq->req.prompt_tokens.data());
    }
    auto fut = seq->promise.get_future();

    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        start_scheduler_locked();
        pending_q_.push_back(std::move(seq));
        queued_reqs_metric_.store(static_cast<int>(pending_q_.size()), std::memory_order_relaxed);
    }
    sched_cv_.notify_one();
    return fut;
}

GenerationStats Ernie55Engine::generate(const std::vector<int32_t>& prompt_tokens,
                                        const SamplingParams& params,
                                        const std::function<bool(int32_t)>& on_token) {
    BatchRequest br;
    br.prompt_tokens = prompt_tokens;
    br.params = params;
    br.on_token = on_token;
    return submit(std::move(br)).get();
}

std::vector<GenerationStats> Ernie55Engine::generate_batch(std::vector<BatchRequest> requests) {
    std::vector<std::future<GenerationStats>> futs;
    futs.reserve(requests.size());
    {
        // Enqueue ALL requests atomically under lock so the scheduler sees the entire batch together!
        std::lock_guard<std::mutex> lk(sched_mu_);
        start_scheduler_locked();
        auto now = std::chrono::steady_clock::now();
        for (auto& req : requests) {
            sanitize_sampling_params(req.params);
            auto seq = std::make_shared<ActiveSeq>();
            seq->req = std::move(req);
            seq->t_submit = now;
            seq->stats.effective_temperature = seq->req.params.temperature;
            seq->stats.effective_top_p = seq->req.params.top_p;
            seq->rng_seed = seq->req.params.seed ? seq->req.params.seed : next_random_seed();
            seq->sys_snap_blk = detect_system_snap_block(seq->req.prompt_tokens, seq->req.system_end_pos);
            if (seq->req.prompt_tokens.size() >= kPageSize) {
                seq->block0_hash = hash_kv_block_128(0ULL, seq->req.prompt_tokens.data());
            }
            futs.push_back(seq->promise.get_future());
            pending_q_.push_back(std::move(seq));
        }
        queued_reqs_metric_.store(static_cast<int>(pending_q_.size()), std::memory_order_relaxed);
    }
    sched_cv_.notify_one();

    std::vector<GenerationStats> out;
    out.reserve(futs.size());
    for (auto& f : futs) out.push_back(f.get());
    return out;
}

// ============================================================================
// Core Layer Forward (Target Decoder Layer 0..42, 100% Paged KV!)
//   - Fast 5-Pillar Decode Path for ALL T <= 64 (CUDA-Graph capturable!)
//   - Packed Multi-Sequence Prefill Path for T > 64 or explicit spans
// ============================================================================
void Ernie55Engine::run_target_layer(int rank, int layer_id, int T, int mb_slot,
                                     const PrefillSeqSpan* spans, int num_spans, int max_pos_host,
                                     bool capture_aux, bool skip_pre_mhc, bool defer_comp) {
    auto& g = rt_.gpu(rank);
    auto& mw = weights_[rank];
    auto& ly = mw.layers[layer_id];
    auto& sc = scratch_[rank];
    auto& m = sc.mb[mb_slot];
    cudaStream_t st = g.compute_stream;
    cublasHandle_t cb = g.cublas;

    const bool decode_fast = (spans == nullptr && T <= kMaxDecodeBatch);
    if (decode_fast) {
        const bool p1 = (proto_mask_ & 1) != 0;
        const bool p2 = (proto_mask_ & 2) != 0;
        const bool p3 = (proto_mask_ & 4) != 0;
        const bool p4 = (proto_mask_ & 8) != 0;
        const bool p5 = (proto_mask_ & 16) != 0;
        const int qbase = g.quad * kQuadSize;
        auto peer_mb = [&](auto member_ptr) -> P2pQuadPtrs {
            P2pQuadPtrs p{};
            for (int i = 0; i < kQuadSize; ++i) p.ptr[i] = scratch_[qbase + i].mb[mb_slot].*member_ptr;
            return p;
        };

        // 1. Pre-Attention mHC + Input RMSNorm (skipped for layers 1..42 when P1 fused into layer l-1 tail!)
        if (!(p1 && skip_pre_mhc)) {
            mhc_pre_and_norm(m.residual, ly.hc_attn, ly.input_layernorm,
                             m.x_norm, m.hc_post, m.hc_comb,
                             m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
        }

        // 2. Attention (HCA vs MLA+DSA, 100% Paged!)
        if (!ly.is_mla) {
            const int hi = hca_layer_index(layer_id);
            const auto& a = ly.hca;
            const HcaPagedKv hkv = hca_paged_view(rank, hi);
            const int q_up_dim = kHcaLocalHeads * kHcaHeadDim;
            const int wqb_dim  = q_up_dim + kHcaOLoraRank;
            const bool do_defer_comp = p3 && defer_comp;

            linear_fp16_out_fp16(m.x_norm, a.wqkv_a, m.qkv_a, T, kHcaQLoraRank + kHcaHeadDim, kHiddenSize, cb, st);

            if (p3) {
                CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
                CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
                fused_kv_norm_rope_store_hca_paged(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                                   m.slot_ids, m.positions, hkv.swa_ring, T,
                                                   kHcaQLoraRank + kHcaHeadDim, kSlotHcaSwaRingSlots, g.alt_stream);
                if (!do_defer_comp) {
                    linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf,
                                         T, 2 * kHcaHeadDim, kHiddenSize, g.cublas_alt, g.alt_stream);
                    hca_c128_compress_and_store_paged(m.comp_buf, a.comp_ape, a.comp_norm, mw.rope_hca_cs,
                                                      m.slot_ids, m.positions, hkv, T, nullptr, 0, g.alt_stream);
                }
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));

                rmsnorm_strided_fp16_kernel<<<T, 256, 0, st>>>(
                    m.qkv_a, a.q_norm, m.q_a_norm, T, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
                linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, T, q_up_dim, kHcaQLoraRank, cb, st);
                fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, T, q_up_dim, st);
                CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
            } else {
                rmsnorm_strided_fp16_kernel<<<T, 256, 0, st>>>(
                    m.qkv_a, a.q_norm, m.q_a_norm, T, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
                fused_kv_norm_rope_store_hca_paged(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                                   m.slot_ids, m.positions, hkv.swa_ring, T,
                                                   kHcaQLoraRank + kHcaHeadDim, kSlotHcaSwaRingSlots, st);
                linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf, T, 2 * kHcaHeadDim, kHiddenSize, cb, st);
                hca_c128_compress_and_store_paged(m.comp_buf, a.comp_ape, a.comp_norm, mw.rope_hca_cs,
                                                  m.slot_ids, m.positions, hkv, T, nullptr, 0, st);
                linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, T, wqb_dim, kHcaQLoraRank, cb, st);
                fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, T, wqb_dim, st);
            }

            hca_attention_forward_paged(m.q_attn, hkv, a.attn_sink, m.slot_ids, m.positions,
                                        T, nullptr, 0, m.attn_o, sc.hca_sc, cb, st);

            vha_proj_u_fp16(m.attn_o, a.vha_u, m.vha_lat, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
            if (p3) {
                CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
                CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
                const __half* w_gate_local = a.wq_b + static_cast<size_t>(q_up_dim) * kHcaQLoraRank;
                linear_fp16_out_fp16(m.q_a_norm, w_gate_local, m.mla_gate,
                                     T, kHcaOLoraRank, kHcaQLoraRank, g.cublas_alt, g.alt_stream);
                if (do_defer_comp) {
                    linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf,
                                         T, 2 * kHcaHeadDim, kHiddenSize, g.cublas_alt, g.alt_stream);
                    hca_c128_write_ring_only_paged(m.comp_buf, m.slot_ids, m.positions, hkv, T, g.alt_stream);
                }
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));
            }

            if (p2) {
                dual_quad_ar8_p2p_fp16(rt_, rank, peer_mb(&EngineScratch::MbBufs::vha_lat),
                                       m.vha_lat_global, static_cast<size_t>(T) * kHcaVhaRank * kHcaHeadDim, st);
                vha_apply_v_inv_rope_fp16(m.attn_o, m.vha_lat_global, a.vha_v, mw.rope_hca_cs, m.positions,
                                          m.attn_o, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
            } else {
                dual_quad_allreduce_fp16_small(rt_, rank, m.vha_lat,
                                               static_cast<size_t>(T) * kHcaVhaRank * kHcaHeadDim, st);
                vha_apply_v_fp16(m.attn_o, m.vha_lat, a.vha_v, m.attn_o, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
                inv_rope_hca_inplace(m.attn_o, mw.rope_hca_cs, m.positions, T, kHcaLocalHeads, st);
            }
            if (p3) CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));

            const __half* gate_ptr = p3 ? m.mla_gate : (m.wq_b_out + q_up_dim);
            const int gate_stride  = p3 ? kHcaOLoraRank : wqb_dim;
            if (p5) {
                linear_fp16_gated_out_fp16(m.attn_o, a.wo_a, gate_ptr, m.o_lora,
                                           T, kHcaOLoraRank, q_up_dim, gate_stride, cb, st);
            } else {
                linear_fp16_out_fp16(m.attn_o, a.wo_a, m.o_lora, T, kHcaOLoraRank, q_up_dim, cb, st);
                fused_sigmoid_mul_fp16(m.o_lora, gate_ptr, m.o_lora, T, kHcaOLoraRank, gate_stride, st);
            }
            linear_fp16_out_fp16(m.o_lora, a.wo_b, m.sub_out, T, kHiddenSize, kHcaOLoraRank, cb, st);
        } else {
            const int mi = mla_layer_index(layer_id);
            const auto& a = ly.mla;
            const MlaPagedKv mkv = mla_paged_view(rank, mi);

            linear_fp16_out_fp16(m.x_norm, a.fused_qkv_a, m.qkv_a, T, kMlaQLoraRank + kMlaKvCacheDim, kHiddenSize, cb, st);
            mla_prepare_q_kv_store_paged(m.qkv_a, a.q_a_norm, a.kv_a_norm, mw.rope_mla_cs,
                                         m.slot_ids, m.positions, m.q_a_norm, mkv, T, st);

            if (p3) {
                CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
                CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
                linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out,
                                     T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, g.cublas_alt, g.alt_stream);
                mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, g.cublas_alt, g.alt_stream);
                mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, g.alt_stream);
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));

                dsa_indexer_forward_paged(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs,
                                          m.slot_ids, m.positions, mkv, sc.mla_sc, T, max_pos_host, mb_slot, cb, st);
                CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
            } else {
                dsa_indexer_forward_paged(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs,
                                          m.slot_ids, m.positions, mkv, sc.mla_sc, T, max_pos_host, mb_slot, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out, T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.gate_proj, m.mla_gate, T, kMlaLocalHeads * kMlaVHeadDim, kMlaQLoraRank, cb, st);
                mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, cb, st);
                mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, st);
            }

            // sc.mla_sc.sel_ids holds PHYSICAL token indices -> direct read from mkv.kv_pool!
            mla_sparse_attention_forward(m.q_attn, mkv.kv_pool, sc.mla_sc.sel_ids, sc.mla_sc.sel_lens,
                                         a.sink, m.attn_o, sc.mla_sc, T, st);
            mla_unabsorb_v(m.attn_o, a.w_vc, m.o_v_mla, T, kMlaLocalHeads, cb, st);

            vha_proj_u_fp16(m.o_v_mla, a.vha_u, m.vha_lat, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
            if (p3) {
                CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
                CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
                linear_fp16_out_fp16(m.q_a_norm, a.gate_proj, m.mla_gate,
                                     T, kMlaLocalHeads * kMlaVHeadDim, kMlaQLoraRank, g.cublas_alt, g.alt_stream);
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));
            }
            if (p2) {
                dual_quad_ar8_p2p_fp16(rt_, rank, peer_mb(&EngineScratch::MbBufs::vha_lat),
                                       m.vha_lat_global, static_cast<size_t>(T) * kMlaVhaRank * kMlaVHeadDim, st);
                vha_apply_v_fp16(m.o_v_mla, m.vha_lat_global, a.vha_v, m.o_v_mla, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
            } else {
                dual_quad_allreduce_fp16_small(rt_, rank, m.vha_lat,
                                               static_cast<size_t>(T) * kMlaVhaRank * kMlaVHeadDim, st);
                vha_apply_v_fp16(m.o_v_mla, m.vha_lat, a.vha_v, m.o_v_mla, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
            }
            if (p3) CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));

            fused_sigmoid_mul_fp16(m.o_v_mla, m.mla_gate, m.o_v_mla,
                                   T, kMlaLocalHeads * kMlaVHeadDim, kMlaLocalHeads * kMlaVHeadDim, st);
            linear_fp16_out_fp16(m.o_v_mla, a.o_proj, m.sub_out, T, kHiddenSize, kMlaLocalHeads * kMlaVHeadDim, cb, st);
        }

        // 3+4. Attention Tail (Pillar 1 for ALL T = 1..64!)
        if (p1) {
            dual_quad_ar8_p2p_fp16(rt_, rank, peer_mb(&EngineScratch::MbBufs::sub_out),
                                   m.sub_out_global, static_cast<size_t>(T) * kHiddenSize, st);
            mhc_post_and_pre_norm(m.sub_out_global, m.residual, m.res_base,
                                  m.hc_post, m.hc_comb, ly.hc_ffn, ly.post_attention_layernorm,
                                  m.x_norm, m.hc_part32, nullptr, 0, T, /*use_fp16_fn=*/true, st,
                                  m.hc_mix, m.hc_sq, cb);
        } else {
            dual_quad_allreduce_fp16_small(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, st);
            mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
            mhc_pre_and_norm(m.residual, ly.hc_ffn, ly.post_attention_layernorm,
                             m.x_norm, m.hc_post, m.hc_comb,
                             m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
        }

        // 5. FFN: Layer 0 Dense SiTU MLP vs Layers 1..42 Latent Multi-Router NVFP4 MoE
        if (ly.is_dense_mlp) {
            linear_fp16_out_fp16(m.x_norm, ly.dense_mlp.gate_up, m.dense_gu,
                                 T, 2 * kDenseInterPerRank, kHiddenSize, cb, st);
            situ_and_mul_fp16(m.dense_gu, m.dense_mid, T, kDenseInterPerRank, st);
            linear_fp16_out_fp16(m.dense_mid, ly.dense_mlp.down, m.sub_out,
                                 T, kHiddenSize, kDenseInterPerRank, cb, st);
        } else {
            const auto& moe = ly.moe;
            if (p3) {
                CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
                CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
                linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits,
                                     T, 2 * kNumExperts, kHiddenSize, g.cublas_alt, g.alt_stream);
                multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale,
                                  sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, T, g.alt_stream);
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));

                linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_local,
                                     T, kMoeQuadLatent, kHiddenSize, cb, st);
                quad_allgather_2d_fp16_small(rt_, rank, m.fc1_local, m.latent, T, kMoeQuadLatent, st);
                CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
            } else {
                linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits,
                                     T, 2 * kNumExperts, kHiddenSize, cb, st);
                multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale,
                                  sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, T, st);
                linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_sh,
                                     T, kMoeQuadLatent + 2 * kMoeQuadShared, kHiddenSize, cb, st);
                split_fc1_and_shared_situ_kernel<<<T, 256, 0, st>>>(m.fc1_sh, m.fc1_local, m.sh_inter, T);
                quad_allgather_2d_fp16_small(rt_, rank, m.fc1_local, m.latent, T, kMoeQuadLatent, st);
            }

            moe_nvfp4_forward(m.latent, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids,
                              moe, sc.moe_sc, p4 ? nullptr : m.routed, T, st);

            CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
            CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
            if (p3) {
                const __half* shared_w13_ptr = moe.fc1_shared_w13 + static_cast<size_t>(kMoeQuadLatent) * kHiddenSize;
                linear_fp16_out_fp16(m.x_norm, shared_w13_ptr, m.sh_gu,
                                     T, 2 * kMoeQuadShared, kHiddenSize, g.cublas_alt, g.alt_stream);
                situ_and_mul_fp16(m.sh_gu, m.sh_inter, T, kMoeQuadShared, g.alt_stream);
            }
            linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out,
                                 T, kHiddenSize, kMoeQuadShared, g.cublas_alt, g.alt_stream, false);
            CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));

            if (p4) {
                P2pQuadPtrs rf32_peers{};
                for (int i = 0; i < kQuadSize; ++i) rf32_peers.ptr[i] = scratch_[qbase + i].moe_sc.routed_f32;
                dual_quad_routed_f32_rmsnorm_slice(rt_, rank, rf32_peers, moe.latent_norm, m.fc2_in, T, st);
            } else {
                dual_quad_allreduce_fp16_small(rt_, rank, m.routed, static_cast<size_t>(T) * kMoeLatentSize, st);
                rmsnorm_slice_quad_kernel<<<T, 256, 0, st>>>(m.routed, moe.latent_norm, m.fc2_in, T, g.qrank);
            }
            CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));

            linear_fp16_out_fp16(m.fc2_in, moe.fc2_q, m.sub_out, T, kHiddenSize, kMoeQuadLatent, cb, st, true);
        }

        // 6+7. FFN Tail (Pillar 1 for ALL T = 1..64!)
        if (p1) {
            if (ly.is_dense_mlp) {
                dual_quad_ar8_p2p_fp16(rt_, rank, peer_mb(&EngineScratch::MbBufs::sub_out),
                                       m.sub_out_global, static_cast<size_t>(T) * kHiddenSize, st);
            } else {
                quad_ar4_p2p_fp16(rt_, rank, peer_mb(&EngineScratch::MbBufs::sub_out),
                                  m.sub_out_global, static_cast<size_t>(T) * kHiddenSize, st);
            }
            if (layer_id + 1 < kNumLayers) {
                const auto& next_ly = mw.layers[layer_id + 1];
                __half* aux_ptr = (capture_aux && (layer_id == 40 || layer_id == 41)) ? m.aux_concat : nullptr;
                const int aux_idx = (layer_id == 40) ? 0 : 1;
                mhc_post_and_pre_norm(m.sub_out_global, m.res_base, m.residual,
                                      m.hc_post, m.hc_comb, next_ly.hc_attn, next_ly.input_layernorm,
                                      m.x_norm, m.hc_part32, aux_ptr, aux_idx, T, /*use_fp16_fn=*/true, st,
                                      m.hc_mix, m.hc_sq, cb);
            } else {
                mhc_post(m.sub_out_global, m.res_base, m.hc_post, m.hc_comb, m.residual, T, st);
                if (capture_aux) {
                    hc_mean_to_aux_slice_kernel<<<T, 256, 0, st>>>(m.residual, m.aux_concat, T, 2);
                }
            }
        } else {
            if (ly.is_dense_mlp) {
                dual_quad_allreduce_fp16_small(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, st);
            } else {
                quad_allreduce_fp16_small(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, st);
            }
            mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
            if (capture_aux) {
                for (int s = 0; s < kDsparkNumStages; ++s) {
                    if (layer_id == kDsparkTargetLayers[s]) {
                        hc_mean_to_aux_slice_kernel<<<T, 256, 0, st>>>(m.residual, m.aux_concat, T, s);
                        break;
                    }
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Single-Microbatch Packed Prefill Path (T = 1..511, arbitrary spans!)
    // ------------------------------------------------------------------------
    mhc_pre_and_norm(m.residual, ly.hc_attn, ly.input_layernorm,
                     m.x_norm, m.hc_post, m.hc_comb,
                     m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);

    if (!ly.is_mla) {
        const int hi = hca_layer_index(layer_id);
        const auto& a = ly.hca;
        const HcaPagedKv hkv = hca_paged_view(rank, hi);
        const int wqb_dim = kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank;

        linear_fp16_out_fp16(m.x_norm, a.wqkv_a, m.qkv_a, T, kHcaQLoraRank + kHcaHeadDim, kHiddenSize, cb, st);
        rmsnorm_strided_fp16_kernel<<<T, 256, 0, st>>>(
            m.qkv_a, a.q_norm, m.q_a_norm, T, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
        // Stage flat prefill KV (ring_mask=-1) so spans > 256 never wrap slot_swa before Grouped-32 reads it!
        fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                     m.positions, sc.hca_sc.prefill_kv, T,
                                     kHcaQLoraRank + kHcaHeadDim, -1, st);
        linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf, T, 2 * kHcaHeadDim, kHiddenSize, cb, st);
        hca_c128_compress_and_store_paged(m.comp_buf, a.comp_ape, a.comp_norm, mw.rope_hca_cs,
                                          m.slot_ids, m.positions, hkv, T, spans, num_spans, st);
        linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, T, wqb_dim, kHcaQLoraRank, cb, st);
        fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, T, wqb_dim, st);
        hca_attention_forward_paged(m.q_attn, hkv, a.attn_sink, m.slot_ids, m.positions,
                                    T, spans, num_spans, m.attn_o, sc.hca_sc, cb, st);

        vha_proj_u_fp16(m.attn_o, a.vha_u, m.vha_lat, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
        dual_quad_allreduce_fp16(rt_, rank, m.vha_lat, static_cast<size_t>(T) * kHcaVhaRank * kHcaHeadDim, mb_slot);
        vha_apply_v_inv_rope_fp16(m.attn_o, m.vha_lat, a.vha_v, mw.rope_hca_cs, m.positions,
                                  m.attn_o, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
        linear_fp16_out_fp16(m.attn_o, a.wo_a, m.o_lora, T, kHcaOLoraRank, kHcaLocalHeads * kHcaHeadDim, cb, st);
        fused_sigmoid_mul_fp16(m.o_lora, m.wq_b_out + kHcaLocalHeads * kHcaHeadDim,
                               m.o_lora, T, kHcaOLoraRank, wqb_dim, st);
        linear_fp16_out_fp16(m.o_lora, a.wo_b, m.sub_out, T, kHiddenSize, kHcaOLoraRank, cb, st);
        dual_quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, mb_slot);
    } else {
        const int mi = mla_layer_index(layer_id);
        const auto& a = ly.mla;
        const MlaPagedKv mkv = mla_paged_view(rank, mi);

        linear_fp16_out_fp16(m.x_norm, a.fused_qkv_a, m.qkv_a, T, kMlaQLoraRank + kMlaKvCacheDim, kHiddenSize, cb, st);
        mla_prepare_q_kv_store_paged(m.qkv_a, a.q_a_norm, a.kv_a_norm, mw.rope_mla_cs,
                                     m.slot_ids, m.positions, m.q_a_norm, mkv, T, st);
        dsa_indexer_forward_paged(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs,
                                  m.slot_ids, m.positions, mkv, sc.mla_sc, T, max_pos_host, mb_slot, cb, st);
        linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out, T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, cb, st);
        linear_fp16_out_fp16(m.q_a_norm, a.gate_proj, m.mla_gate, T, kMlaLocalHeads * kMlaVHeadDim, kMlaQLoraRank, cb, st);
        mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, cb, st);
        mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, st);
        mla_sparse_attention_forward(m.q_attn, mkv.kv_pool, sc.mla_sc.sel_ids, sc.mla_sc.sel_lens,
                                     a.sink, m.attn_o, sc.mla_sc, T, st);
        mla_unabsorb_v(m.attn_o, a.w_vc, m.o_v_mla, T, kMlaLocalHeads, cb, st);
        vha_proj_u_fp16(m.o_v_mla, a.vha_u, m.vha_lat, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
        dual_quad_allreduce_fp16(rt_, rank, m.vha_lat, static_cast<size_t>(T) * kMlaVhaRank * kMlaVHeadDim, mb_slot);
        vha_apply_v_fp16(m.o_v_mla, m.vha_lat, a.vha_v, m.o_v_mla, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
        fused_sigmoid_mul_fp16(m.o_v_mla, m.mla_gate, m.o_v_mla,
                               T, kMlaLocalHeads * kMlaVHeadDim, kMlaLocalHeads * kMlaVHeadDim, st);
        linear_fp16_out_fp16(m.o_v_mla, a.o_proj, m.sub_out, T, kHiddenSize, kMlaLocalHeads * kMlaVHeadDim, cb, st);
        dual_quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, mb_slot);
    }

    mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
    mhc_pre_and_norm(m.residual, ly.hc_ffn, ly.post_attention_layernorm,
                     m.x_norm, m.hc_post, m.hc_comb,
                     m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);

    if (ly.is_dense_mlp) {
        linear_fp16_out_fp16(m.x_norm, ly.dense_mlp.gate_up, m.dense_gu, T, 2 * kDenseInterPerRank, kHiddenSize, cb, st);
        situ_and_mul_fp16(m.dense_gu, m.dense_mid, T, kDenseInterPerRank, st);
        linear_fp16_out_fp16(m.dense_mid, ly.dense_mlp.down, m.sub_out, T, kHiddenSize, kDenseInterPerRank, cb, st);
        dual_quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, mb_slot);
    } else {
        const auto& moe = ly.moe;
        linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits, T, 2 * kNumExperts, kHiddenSize, cb, st);
        multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale,
                          sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, T, st);
        linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_sh, T, kMoeQuadLatent + 2 * kMoeQuadShared, kHiddenSize, cb, st);
        split_fc1_and_shared_situ_kernel<<<T, 256, 0, st>>>(m.fc1_sh, m.fc1_local, m.sh_inter, T);
        quad_allgather_2d_fp16(rt_, rank, m.fc1_local, m.latent, T, kMoeQuadLatent, mb_slot, st);
        moe_nvfp4_forward(m.latent, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, moe, sc.moe_sc, m.routed, T, st);
        dual_quad_allreduce_fp16(rt_, rank, m.routed, static_cast<size_t>(T) * kMoeLatentSize, mb_slot);
        linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out, T, kHiddenSize, kMoeQuadShared, cb, st, false);
        rmsnorm_slice_quad_kernel<<<T, 256, 0, st>>>(m.routed, moe.latent_norm, m.fc2_in, T, g.qrank);
        linear_fp16_out_fp16(m.fc2_in, moe.fc2_q, m.sub_out, T, kHiddenSize, kMoeQuadLatent, cb, st, true);
        quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, mb_slot, st);
    }

    mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
    if (capture_aux) {
        for (int s = 0; s < kDsparkNumStages; ++s) {
            if (layer_id == kDsparkTargetLayers[s]) {
                hc_mean_to_aux_slice_kernel<<<T, 256, 0, st>>>(m.residual, m.aux_concat, T, s);
                break;
            }
        }
    }
}

void Ernie55Engine::run_target_forward_decode(int rank, int T, bool run_lm_head_all_rows,
                                              bool run_batch_sampler, bool capture_aux, bool defer_comp) {
    auto& g = rt_.gpu(rank);
    auto& mw = weights_[rank];
    auto& sc = scratch_[rank];
    auto& m = sc.mb[0];
    cudaStream_t st = g.compute_stream;

    embed_tokens_expand_hc(rt_, rank, m.token_ids, T, mw.embed_tokens, m.residual, m.tmp_embed, 0);

    for (int l = 0; l < kNumLayers; ++l) {
        run_target_layer(rank, l, T, 0, nullptr, 0, -1, capture_aux,
                         /*skip_pre_mhc=*/(l > 0), /*defer_comp=*/defer_comp);
    }

    if (run_lm_head_all_rows) {
        mhc_contract_head_and_norm(m.residual, mw.hc_head, mw.norm_weight, sc.final_h, T, st);
        lm_head_packed_fp16(sc.final_h, mw.lm_head_packed, mw.multimax_ranges, mw.multimax_ts,
                            sc.local_logits_fp16, nullptr, T, kVocabPerRank, kHiddenSize, st);
        if (run_batch_sampler) {
            gpu_sample_batch(rt_, rank, sc.samp_sc, sc.local_logits_fp16, nullptr,
                             sc.samp_sc.d_row_params, T, sc.samp_sc.d_tok_out, st);
        }
    }
}

// ============================================================================
// Packed Multi-Sequence 2-Microbatch Ping-Pong Prefill (Paged KV!)
// ============================================================================
void Ernie55Engine::run_packed_prefill_chunk(const std::vector<int32_t>& packed_tokens,
                                             const std::vector<int32_t>& packed_pos,
                                             const std::vector<int32_t>& packed_slots,
                                             const std::vector<PrefillSeqSpan>& spans,
                                             const std::vector<int>& finish_tok_indices,
                                             const std::vector<int>& finish_slot_ids,
                                             bool inject_dspark_for_single) {
    const int count = static_cast<int>(packed_tokens.size());
    if (count <= 0) return;

    const bool use_ping_pong = (count >= 512);
    const int T0 = use_ping_pong ? std::min(kPrefillMicrobatch, ((count / 2 + 7) & ~7)) : count;
    const int T1 = count - T0;
    const bool pp_active = use_ping_pong && (T1 >= 64);

    const int num_fin = static_cast<int>(finish_tok_indices.size());

    if (!pp_active) {
        int max_pos = 0;
        for (int p : packed_pos) max_pos = std::max(max_pos, p);

        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            auto& mw = weights_[rank];
            auto& sc = scratch_[rank];
            auto& m = sc.mb[0];
            cudaStream_t st = g.compute_stream;

            std::memcpy(sc.h_tokens, packed_tokens.data(), count * sizeof(int32_t));
            std::memcpy(sc.h_pos,    packed_pos.data(),    count * sizeof(int32_t));
            std::memcpy(sc.h_slots,  packed_slots.data(),  count * sizeof(int32_t));
            CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, count * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos,    count * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(m.slot_ids,  sc.h_slots,  count * sizeof(int32_t), cudaMemcpyHostToDevice, st));

            embed_tokens_expand_hc(rt_, rank, m.token_ids, count, mw.embed_tokens, m.residual, m.tmp_embed, 0);
            for (int l = 0; l < kNumLayers; ++l) {
                run_target_layer(rank, l, count, 0, spans.data(), static_cast<int>(spans.size()),
                                 max_pos, /*capture_aux=*/inject_dspark_for_single);
            }

            if (inject_dspark_for_single) {
                const int inj = std::min(count, kSwaWindow);
                const int inj_off = count - inj;
                run_dspark_kv_inject(rank,
                                     m.aux_concat + static_cast<size_t>(inj_off) * (kDsparkNumStages * kHiddenSize),
                                     m.slot_ids + inj_off, m.positions + inj_off, inj);
            }

            if (num_fin > 0) {
                for (int fi = 0; fi < num_fin; ++fi) {
                    int tidx = finish_tok_indices[fi];
                    CHECK_CUDA(cudaMemcpyAsync(
                        sc.gather_res + static_cast<size_t>(fi) * kHcFlatDim,
                        m.residual + static_cast<size_t>(tidx) * kHcFlatDim,
                        kHcFlatDim * sizeof(__half), cudaMemcpyDeviceToDevice, st));
                }
                mhc_contract_head_and_norm(sc.gather_res, mw.hc_head, mw.norm_weight, sc.final_h, num_fin, st);
                lm_head_packed_fp16(sc.final_h, mw.lm_head_packed, mw.multimax_ranges, mw.multimax_ts,
                                    sc.local_logits_fp16, (num_fin == 1) ? sc.local_logits_fp32 : nullptr,
                                    num_fin, kVocabPerRank, kHiddenSize, st);
            }
            CHECK_CUDA(cudaStreamSynchronize(st));
        });
        return;
    }

    // Split spans cleanly into microbatch 0 [0..T0) and microbatch 1 [T0..count)
    std::vector<PrefillSeqSpan> spans_mb[2];
    int max_pos_mb[2] = {0, 0};
    for (const auto& sp : spans) {
        int s_beg = sp.tok_off;
        int s_end = sp.tok_off + sp.len;
        if (s_beg < T0) {
            int l_end = std::min(s_end, T0);
            PrefillSeqSpan a{sp.slot_id, s_beg, l_end - s_beg, sp.pos0};
            max_pos_mb[0] = std::max(max_pos_mb[0], a.pos0 + a.len - 1);
            spans_mb[0].push_back(a);
        }
        if (s_end > T0) {
            int r_beg = std::max(s_beg, T0);
            PrefillSeqSpan b{sp.slot_id, r_beg - T0, s_end - r_beg, sp.pos0 + (r_beg - s_beg)};
            max_pos_mb[1] = std::max(max_pos_mb[1], b.pos0 + b.len - 1);
            spans_mb[1].push_back(b);
        }
    }

    const int Ts[2] = {T0, T1};
    const int Offs[2] = {0, T0};
    (void)finish_slot_ids;

    rt_.run_all([&](int rank) {
        auto& g = rt_.gpu(rank);
        auto& mw = weights_[rank];
        auto& sc = scratch_[rank];
        cudaStream_t st = g.compute_stream;
        cublasHandle_t cb = g.cublas;

        auto launch_ar8 = [&](__half* buf, size_t cnt, int s) {
            if (cnt * sizeof(__half) > kSmallCollectiveMaxBytes) {
                dual_quad_ar8_large_rs_d2h(rt_, rank, buf, cnt, s);
                rt_.host_barrier();
                dual_quad_ar8_large_enqueue_h2d(rt_, rank, cnt, s);
                rt_.host_barrier();
            } else {
                dual_quad_allreduce_fp16_small(rt_, rank, buf, cnt, st);
            }
        };
        auto finish_ar8 = [&](__half* buf, size_t cnt, int s) {
            if (cnt * sizeof(__half) > kSmallCollectiveMaxBytes) {
                dual_quad_ar8_large_ag(rt_, rank, buf, cnt, s);
            }
        };

        auto vha_cnt = [&](int l, int s) -> size_t {
            const auto& ly = mw.layers[l];
            return static_cast<size_t>(Ts[s]) * (ly.is_mla ? (kMlaVhaRank * kMlaVHeadDim)
                                                           : (kHcaVhaRank * kHcaHeadDim));
        };
        auto sub_cnt = [&](int s) -> size_t { return static_cast<size_t>(Ts[s]) * kHiddenSize; };
        auto ffn_buf = [&](int l, int s) -> __half* {
            return mw.layers[l].is_dense_mlp ? sc.mb[s].sub_out : sc.mb[s].routed;
        };
        auto ffn_cnt = [&](int l, int s) -> size_t {
            return static_cast<size_t>(Ts[s]) * (mw.layers[l].is_dense_mlp ? kHiddenSize : kMoeLatentSize);
        };

        auto stage1_attn_pre = [&](int l, int s) {
            const auto& ly = mw.layers[l];
            auto& m = sc.mb[s];
            const int T = Ts[s];
            const PrefillSeqSpan* sps = spans_mb[s].data();
            const int nsps = static_cast<int>(spans_mb[s].size());

            mhc_pre_and_norm(m.residual, ly.hc_attn, ly.input_layernorm,
                             m.x_norm, m.hc_post, m.hc_comb,
                             m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
            if (!ly.is_mla) {
                const int hi = hca_layer_index(l);
                const auto& a = ly.hca;
                const HcaPagedKv hkv = hca_paged_view(rank, hi);
                const int wqb_dim = kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank;
                linear_fp16_out_fp16(m.x_norm, a.wqkv_a, m.qkv_a, T, kHcaQLoraRank + kHcaHeadDim, kHiddenSize, cb, st);
                rmsnorm_strided_fp16_kernel<<<T, 256, 0, st>>>(
                    m.qkv_a, a.q_norm, m.q_a_norm, T, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
                // Stage flat prefill KV (ring_mask=-1) so spans > 256 never wrap slot_swa before Grouped-32 reads it!
                fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                             m.positions, sc.hca_sc.prefill_kv, T,
                                             kHcaQLoraRank + kHcaHeadDim, -1, st);
                linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf, T, 2 * kHcaHeadDim, kHiddenSize, cb, st);
                hca_c128_compress_and_store_paged(m.comp_buf, a.comp_ape, a.comp_norm, mw.rope_hca_cs,
                                                  m.slot_ids, m.positions, hkv, T, sps, nsps, st);
                linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, T, wqb_dim, kHcaQLoraRank, cb, st);
                fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, T, wqb_dim, st);
                hca_attention_forward_paged(m.q_attn, hkv, a.attn_sink, m.slot_ids, m.positions,
                                            T, sps, nsps, m.attn_o, sc.hca_sc, cb, st);
                vha_proj_u_fp16(m.attn_o, a.vha_u, m.vha_lat, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
            } else {
                const int mi = mla_layer_index(l);
                const auto& a = ly.mla;
                const MlaPagedKv mkv = mla_paged_view(rank, mi);
                linear_fp16_out_fp16(m.x_norm, a.fused_qkv_a, m.qkv_a, T, kMlaQLoraRank + kMlaKvCacheDim, kHiddenSize, cb, st);
                mla_prepare_q_kv_store_paged(m.qkv_a, a.q_a_norm, a.kv_a_norm, mw.rope_mla_cs,
                                             m.slot_ids, m.positions, m.q_a_norm, mkv, T, st);
                dsa_indexer_forward_paged(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs,
                                          m.slot_ids, m.positions, mkv, sc.mla_sc, T, max_pos_mb[s], s, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out, T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.gate_proj, m.mla_gate, T, kMlaLocalHeads * kMlaVHeadDim, kMlaQLoraRank, cb, st);
                mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, cb, st);
                mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, st);
                mla_sparse_attention_forward(m.q_attn, mkv.kv_pool, sc.mla_sc.sel_ids, sc.mla_sc.sel_lens,
                                             a.sink, m.attn_o, sc.mla_sc, T, st);
                mla_unabsorb_v(m.attn_o, a.w_vc, m.o_v_mla, T, kMlaLocalHeads, cb, st);
                vha_proj_u_fp16(m.o_v_mla, a.vha_u, m.vha_lat, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
            }
        };

        auto stage2_attn_post = [&](int l, int s) {
            const auto& ly = mw.layers[l];
            auto& m = sc.mb[s];
            int T = Ts[s];
            if (!ly.is_mla) {
                const auto& a = ly.hca;
                const int wqb_dim = kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank;
                vha_apply_v_inv_rope_fp16(m.attn_o, m.vha_lat, a.vha_v, mw.rope_hca_cs, m.positions,
                                          m.attn_o, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
                linear_fp16_out_fp16(m.attn_o, a.wo_a, m.o_lora, T, kHcaOLoraRank, kHcaLocalHeads * kHcaHeadDim, cb, st);
                fused_sigmoid_mul_fp16(m.o_lora, m.wq_b_out + kHcaLocalHeads * kHcaHeadDim,
                                       m.o_lora, T, kHcaOLoraRank, wqb_dim, st);
                linear_fp16_out_fp16(m.o_lora, a.wo_b, m.sub_out, T, kHiddenSize, kHcaOLoraRank, cb, st);
            } else {
                const auto& a = ly.mla;
                vha_apply_v_fp16(m.o_v_mla, m.vha_lat, a.vha_v, m.o_v_mla, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
                fused_sigmoid_mul_fp16(m.o_v_mla, m.mla_gate, m.o_v_mla,
                                       T, kMlaLocalHeads * kMlaVHeadDim, kMlaLocalHeads * kMlaVHeadDim, st);
                linear_fp16_out_fp16(m.o_v_mla, a.o_proj, m.sub_out, T, kHiddenSize, kMlaLocalHeads * kMlaVHeadDim, cb, st);
            }
        };

        auto stage3_ffn_pre = [&](int l, int s) {
            const auto& ly = mw.layers[l];
            auto& m = sc.mb[s];
            int T = Ts[s];
            // Fused mhc_post + sq_mean + cuBLAS fn_fp16 saves an extra residual pass on every layer!
            mhc_post_and_pre_norm(m.sub_out, m.residual, m.residual,
                                  m.hc_post, m.hc_comb, ly.hc_ffn, ly.post_attention_layernorm,
                                  m.x_norm, nullptr, nullptr, 0, T, true, st,
                                  m.hc_mix, m.hc_sq, cb);
            if (ly.is_dense_mlp) {
                linear_fp16_out_fp16(m.x_norm, ly.dense_mlp.gate_up, m.dense_gu,
                                     T, 2 * kDenseInterPerRank, kHiddenSize, cb, st);
                situ_and_mul_fp16(m.dense_gu, m.dense_mid, T, kDenseInterPerRank, st);
                linear_fp16_out_fp16(m.dense_mid, ly.dense_mlp.down, m.sub_out,
                                     T, kHiddenSize, kDenseInterPerRank, cb, st);
            } else {
                const auto& moe = ly.moe;
                linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits,
                                     T, 2 * kNumExperts, kHiddenSize, cb, st);
                multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale,
                                  sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, T, st);
                linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_sh,
                                     T, kMoeQuadLatent + 2 * kMoeQuadShared, kHiddenSize, cb, st);
                split_fc1_and_shared_situ_kernel<<<T, 256, 0, st>>>(m.fc1_sh, m.fc1_local, m.sh_inter, T);
                quad_allgather_2d_fp16(rt_, rank, m.fc1_local, m.latent, T, kMoeQuadLatent, s, st);
                moe_nvfp4_forward(m.latent, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids,
                                  moe, sc.moe_sc, m.routed, T, st);
            }
        };

        auto finish_ffn_ar8_and_stage4 = [&](int l, int s) {
            const auto& ly = mw.layers[l];
            auto& m = sc.mb[s];
            int T = Ts[s];
            if (ly.is_dense_mlp) {
                finish_ar8(m.sub_out, sub_cnt(s), s);
            } else {
                const auto& moe = ly.moe;
                const size_t cnt = ffn_cnt(l, s);
                if ((T % kQuadSize == 0) && (cnt * sizeof(__half) > kSmallCollectiveMaxBytes)) {
                    dual_quad_ar8_large_routed_rmsnorm_slice(rt_, rank, moe.latent_norm, m.fc2_in, T, s);
                    linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out, T, kHiddenSize, kMoeQuadShared, cb, st, false);
                } else {
                    finish_ar8(m.routed, cnt, s);
                    linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out, T, kHiddenSize, kMoeQuadShared, cb, st, false);
                    rmsnorm_slice_quad_kernel<<<T, 256, 0, st>>>(m.routed, moe.latent_norm, m.fc2_in, T, g.qrank);
                }
                linear_fp16_out_fp16(m.fc2_in, moe.fc2_q, m.sub_out, T, kHiddenSize, kMoeQuadLatent, cb, st, true);
                quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, s, st);
            }
            mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
            if (inject_dspark_for_single) {
                for (int k = 0; k < kDsparkNumStages; ++k) {
                    if (l == kDsparkTargetLayers[k]) {
                        hc_mean_to_aux_slice_kernel<<<T, 256, 0, st>>>(m.residual, m.aux_concat, T, k);
                        break;
                    }
                }
            }
        };

        for (int s = 0; s < 2; ++s) {
            int T = Ts[s], off = Offs[s];
            int32_t* ht = sc.h_tokens + static_cast<size_t>(s) * kPrefillMicrobatch;
            int32_t* hp = sc.h_pos    + static_cast<size_t>(s) * kPrefillMicrobatch;
            int32_t* hs = sc.h_slots  + static_cast<size_t>(s) * kPrefillMicrobatch;
            std::memcpy(ht, packed_tokens.data() + off, T * sizeof(int32_t));
            std::memcpy(hp, packed_pos.data()    + off, T * sizeof(int32_t));
            std::memcpy(hs, packed_slots.data()  + off, T * sizeof(int32_t));
            CHECK_CUDA(cudaMemcpyAsync(sc.mb[s].token_ids, ht, T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(sc.mb[s].positions, hp, T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(sc.mb[s].slot_ids,  hs, T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            embed_tokens_expand_hc(rt_, rank, sc.mb[s].token_ids, T, mw.embed_tokens,
                                   sc.mb[s].residual, sc.mb[s].tmp_embed, s);
        }

        stage1_attn_pre(0, 0);
        launch_ar8(sc.mb[0].vha_lat, vha_cnt(0, 0), 0);
        stage1_attn_pre(0, 1);
        finish_ar8(sc.mb[0].vha_lat, vha_cnt(0, 0), 0);
        stage2_attn_post(0, 0);
        launch_ar8(sc.mb[0].sub_out, sub_cnt(0), 0);
        launch_ar8(sc.mb[1].vha_lat, vha_cnt(0, 1), 1);

        for (int l = 0; l < kNumLayers; ++l) {
            finish_ar8(sc.mb[0].sub_out, sub_cnt(0), 0);
            stage3_ffn_pre(l, 0);
            launch_ar8(ffn_buf(l, 0), ffn_cnt(l, 0), 0);

            finish_ar8(sc.mb[1].vha_lat, vha_cnt(l, 1), 1);
            stage2_attn_post(l, 1);
            launch_ar8(sc.mb[1].sub_out, sub_cnt(1), 1);

            finish_ffn_ar8_and_stage4(l, 0);
            if (l + 1 < kNumLayers) {
                stage1_attn_pre(l + 1, 0);
                launch_ar8(sc.mb[0].vha_lat, vha_cnt(l + 1, 0), 0);
            }

            finish_ar8(sc.mb[1].sub_out, sub_cnt(1), 1);
            stage3_ffn_pre(l, 1);
            launch_ar8(ffn_buf(l, 1), ffn_cnt(l, 1), 1);

            if (l + 1 < kNumLayers) {
                finish_ar8(sc.mb[0].vha_lat, vha_cnt(l + 1, 0), 0);
                stage2_attn_post(l + 1, 0);
                launch_ar8(sc.mb[0].sub_out, sub_cnt(0), 0);
            }

            finish_ffn_ar8_and_stage4(l, 1);
            if (l + 1 < kNumLayers) {
                stage1_attn_pre(l + 1, 1);
                launch_ar8(sc.mb[1].vha_lat, vha_cnt(l + 1, 1), 1);
            }
        }

        if (inject_dspark_for_single) {
            if (T1 < kSwaWindow) {
                int need0 = std::min(T0, kSwaWindow - T1);
                int off0 = T0 - need0;
                run_dspark_kv_inject(rank,
                                     sc.mb[0].aux_concat + static_cast<size_t>(off0) * (kDsparkNumStages * kHiddenSize),
                                     sc.mb[0].slot_ids + off0, sc.mb[0].positions + off0, need0);
                run_dspark_kv_inject(rank, sc.mb[1].aux_concat, sc.mb[1].slot_ids, sc.mb[1].positions, T1);
            } else {
                int off1 = T1 - kSwaWindow;
                run_dspark_kv_inject(rank,
                                     sc.mb[1].aux_concat + static_cast<size_t>(off1) * (kDsparkNumStages * kHiddenSize),
                                     sc.mb[1].slot_ids + off1, sc.mb[1].positions + off1, kSwaWindow);
            }
        }

        if (num_fin > 0) {
            for (int fi = 0; fi < num_fin; ++fi) {
                int tidx = finish_tok_indices[fi];
                const __half* src_res = (tidx < T0)
                    ? (sc.mb[0].residual + static_cast<size_t>(tidx) * kHcFlatDim)
                    : (sc.mb[1].residual + static_cast<size_t>(tidx - T0) * kHcFlatDim);
                CHECK_CUDA(cudaMemcpyAsync(
                    sc.gather_res + static_cast<size_t>(fi) * kHcFlatDim,
                    src_res, kHcFlatDim * sizeof(__half), cudaMemcpyDeviceToDevice, st));
            }
            mhc_contract_head_and_norm(sc.gather_res, mw.hc_head, mw.norm_weight, sc.final_h, num_fin, st);
            lm_head_packed_fp16(sc.final_h, mw.lm_head_packed, mw.multimax_ranges, mw.multimax_ts,
                                sc.local_logits_fp16, (num_fin == 1) ? sc.local_logits_fp32 : nullptr,
                                num_fin, kVocabPerRank, kHiddenSize, st);
        }
        CHECK_CUDA(cudaStreamSynchronize(st));
    });
}

// ============================================================================
// DSpark Target Aux KV Injection + 3-Stage Draft + Stochastic Markov Refine
// ============================================================================
void Ernie55Engine::run_dspark_kv_inject(int rank, const __half* aux_concat,
                                         const int32_t* d_slot_ids, const int32_t* d_pos, int count,
                                         const int32_t* d_accepted_ptr) {
    if (count <= 0) return;
    auto& g = rt_.gpu(rank);
    auto& d = weights_[rank].draft;
    auto& kv = kv_[rank];
    auto& sc = scratch_[rank];
    cudaStream_t st = g.compute_stream;
    cublasHandle_t cb = g.cublas;

    constexpr int kMainLocal = kHiddenSize / kQuadSize;
    linear_fp16_out_fp16(aux_concat, d.main_proj, sc.main_proj_local,
                         count, kMainLocal, kDsparkNumStages * kHiddenSize, cb, st);
    quad_allgather_2d_fp16(rt_, rank, sc.main_proj_local, sc.main_proj_out,
                           count, kMainLocal, 0, st);
    rmsnorm_fp16(sc.main_proj_out, d.main_norm, sc.main_norm_out, count, kHiddenSize, kRmsNormEps, st);

    for (int s = 0; s < kDsparkNumStages; ++s) {
        const auto& a = d.stages[s].hca;
        const __half* wkv = a.wqkv_a + static_cast<size_t>(kHcaQLoraRank) * kHiddenSize;
        linear_fp16_out_fp16(sc.main_norm_out, wkv, sc.commit_kv_tmp, count, kHcaHeadDim, kHiddenSize, cb, st);
        fused_kv_norm_rope_store_hca_paged(sc.commit_kv_tmp, a.kv_norm, weights_[rank].rope_hca_cs,
                                           d_slot_ids, d_pos, kv.draft_swa_ring[s], count,
                                           kHcaHeadDim, kDraftSwaRingSlots, st, d_accepted_ptr);
    }
}

void Ernie55Engine::run_dspark_draft_base(int rank) {
    auto& g = rt_.gpu(rank);
    auto& mw = weights_[rank];
    auto& d = mw.draft;
    auto& kv = kv_[rank];
    auto& sc = scratch_[rank];
    auto& m = sc.mb[0];
    cudaStream_t st = g.compute_stream;
    cublasHandle_t cb = g.cublas;
    constexpr int B = kDsparkGamma; // 7
    const int qbase = g.quad * kQuadSize;

    auto peer_mb = [&](auto member_ptr) -> P2pQuadPtrs {
        P2pQuadPtrs p{};
        for (int i = 0; i < kQuadSize; ++i) p.ptr[i] = scratch_[qbase + i].mb[0].*member_ptr;
        return p;
    };

    embed_tokens_expand_hc(rt_, rank, m.token_ids, B, mw.embed_tokens, m.residual, m.tmp_embed, 0);

    const bool p1 = (proto_mask_ & 1) != 0;
    const bool p2 = (proto_mask_ & 2) != 0;
    const bool p3 = (proto_mask_ & 4) != 0;
    const bool p4 = (proto_mask_ & 8) != 0;
    const bool p5 = (proto_mask_ & 16) != 0;
    for (int s = 0; s < kDsparkNumStages; ++s) {
        const auto& stg = d.stages[s];
        const auto& a = stg.hca;
        const int q_up_dim = kHcaLocalHeads * kHcaHeadDim;
        const int wqb_dim  = q_up_dim + kHcaOLoraRank;

        if (!(p1 && s > 0)) {
            mhc_pre_and_norm(m.residual, stg.hc_attn, stg.input_layernorm,
                             m.x_norm, m.hc_post, m.hc_comb,
                             m.hc_mix, m.hc_sq, m.hc_part, B, cb, st);
        }

        linear_fp16_out_fp16(m.x_norm, a.wqkv_a, m.qkv_a, B, kHcaQLoraRank + kHcaHeadDim, kHiddenSize, cb, st);
        if (p3) {
            CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
            CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
            fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                         m.positions, sc.draft_block_kv, B,
                                         kHcaQLoraRank + kHcaHeadDim, -1, g.alt_stream);
            CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));

            rmsnorm_strided_fp16_kernel<<<B, 256, 0, st>>>(
                m.qkv_a, a.q_norm, m.q_a_norm, B, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
            linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, B, q_up_dim, kHcaQLoraRank, cb, st);
            fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, B, q_up_dim, st);
            CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
        } else {
            rmsnorm_strided_fp16_kernel<<<B, 256, 0, st>>>(
                m.qkv_a, a.q_norm, m.q_a_norm, B, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
            fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                         m.positions, sc.draft_block_kv, B,
                                         kHcaQLoraRank + kHcaHeadDim, -1, st);
            linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, B, wqb_dim, kHcaQLoraRank, cb, st);
            fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, B, wqb_dim, st);
        }

        dspark_draft_attention_forward_paged(m.q_attn, kv.draft_swa_ring[s], m.slot_ids,
                                             sc.draft_block_kv, a.attn_sink, sc.draft_ctx_len, B, m.attn_o, st);

        if (p2) {
            vha_proj_u_fp16(m.attn_o, a.vha_u, m.vha_lat, B, kHcaLocalHeads, rank, kHcaHeadDim, st);
        } else {
            inv_rope_hca_inplace(m.attn_o, mw.rope_hca_cs, m.positions, B, kHcaLocalHeads, st);
            vha_proj_u_fp16(m.attn_o, a.vha_u, m.vha_lat, B, kHcaLocalHeads, rank, kHcaHeadDim, st);
        }
        if (p3) {
            CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
            CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
            const __half* w_gate_local = a.wq_b + static_cast<size_t>(q_up_dim) * kHcaQLoraRank;
            linear_fp16_out_fp16(m.q_a_norm, w_gate_local, m.mla_gate,
                                 B, kHcaOLoraRank, kHcaQLoraRank, g.cublas_alt, g.alt_stream);
            CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));
        }

        if (p2) {
            dual_quad_ar8_p2p_fp16(rt_, rank, peer_mb(&EngineScratch::MbBufs::vha_lat),
                                   m.vha_lat_global, static_cast<size_t>(B) * kHcaVhaRank * kHcaHeadDim, st);
            vha_apply_v_inv_rope_fp16(m.attn_o, m.vha_lat_global, a.vha_v, mw.rope_hca_cs, m.positions,
                                      m.attn_o, B, kHcaLocalHeads, rank, kHcaHeadDim, st);
        } else {
            dual_quad_allreduce_fp16_small(rt_, rank, m.vha_lat, static_cast<size_t>(B) * kHcaVhaRank * kHcaHeadDim, st);
            vha_apply_v_fp16(m.attn_o, m.vha_lat, a.vha_v, m.attn_o, B, kHcaLocalHeads, rank, kHcaHeadDim, st);
        }
        if (p3) CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));

        const __half* gate_ptr = p3 ? m.mla_gate : (m.wq_b_out + q_up_dim);
        const int gate_stride  = p3 ? kHcaOLoraRank : wqb_dim;
        if (p5) {
            linear_fp16_gated_out_fp16(m.attn_o, a.wo_a, gate_ptr, m.o_lora, B, kHcaOLoraRank, q_up_dim, gate_stride, cb, st);
        } else {
            linear_fp16_out_fp16(m.attn_o, a.wo_a, m.o_lora, B, kHcaOLoraRank, q_up_dim, cb, st);
            fused_sigmoid_mul_fp16(m.o_lora, gate_ptr, m.o_lora, B, kHcaOLoraRank, gate_stride, st);
        }
        linear_fp16_out_fp16(m.o_lora, a.wo_b, m.sub_out, B, kHiddenSize, kHcaOLoraRank, cb, st);

        if (p1) {
            dual_quad_ar8_p2p_fp16(rt_, rank, peer_mb(&EngineScratch::MbBufs::sub_out),
                                   m.sub_out_global, static_cast<size_t>(B) * kHiddenSize, st);
            mhc_post_and_pre_norm(m.sub_out_global, m.residual, m.res_base,
                                  m.hc_post, m.hc_comb, stg.hc_ffn, stg.post_attention_layernorm,
                                  m.x_norm, m.hc_part32, nullptr, 0, B, true, st, m.hc_mix, m.hc_sq, cb);
        } else {
            dual_quad_allreduce_fp16_small(rt_, rank, m.sub_out, static_cast<size_t>(B) * kHiddenSize, st);
            mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, B, st);
            mhc_pre_and_norm(m.residual, stg.hc_ffn, stg.post_attention_layernorm,
                             m.x_norm, m.hc_post, m.hc_comb, m.hc_mix, m.hc_sq, m.hc_part, B, cb, st);
        }

        const auto& moe = stg.moe;
        if (p3) {
            CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
            CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
            linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits,
                                 B, 2 * kNumExperts, kHiddenSize, g.cublas_alt, g.alt_stream);
            multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale,
                              sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, B, g.alt_stream);
            CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));

            linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_local, B, kMoeQuadLatent, kHiddenSize, cb, st);
            quad_allgather_2d_fp16_small(rt_, rank, m.fc1_local, m.latent, B, kMoeQuadLatent, st);
            CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
        } else {
            linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits, B, 2 * kNumExperts, kHiddenSize, cb, st);
            multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale,
                              sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, B, st);
            linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_sh, B, kMoeQuadLatent + 2 * kMoeQuadShared, kHiddenSize, cb, st);
            split_fc1_and_shared_situ_kernel<<<B, 256, 0, st>>>(m.fc1_sh, m.fc1_local, m.sh_inter, B);
            quad_allgather_2d_fp16_small(rt_, rank, m.fc1_local, m.latent, B, kMoeQuadLatent, st);
        }

        moe_nvfp4_forward(m.latent, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, moe, sc.moe_sc, p4 ? nullptr : m.routed, B, st);

        CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
        CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
        if (p3) {
            const __half* shared_w13_ptr = moe.fc1_shared_w13 + static_cast<size_t>(kMoeQuadLatent) * kHiddenSize;
            linear_fp16_out_fp16(m.x_norm, shared_w13_ptr, m.sh_gu, B, 2 * kMoeQuadShared, kHiddenSize, g.cublas_alt, g.alt_stream);
            situ_and_mul_fp16(m.sh_gu, m.sh_inter, B, kMoeQuadShared, g.alt_stream);
        }
        linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out, B, kHiddenSize, kMoeQuadShared, g.cublas_alt, g.alt_stream, false);
        CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));

        if (p4) {
            P2pQuadPtrs rf32_peers{};
            for (int i = 0; i < kQuadSize; ++i) rf32_peers.ptr[i] = scratch_[qbase + i].moe_sc.routed_f32;
            dual_quad_routed_f32_rmsnorm_slice(rt_, rank, rf32_peers, moe.latent_norm, m.fc2_in, B, st);
        } else {
            dual_quad_allreduce_fp16_small(rt_, rank, m.routed, static_cast<size_t>(B) * kMoeLatentSize, st);
            rmsnorm_slice_quad_kernel<<<B, 256, 0, st>>>(m.routed, moe.latent_norm, m.fc2_in, B, g.qrank);
        }
        CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));

        linear_fp16_out_fp16(m.fc2_in, moe.fc2_q, m.sub_out, B, kHiddenSize, kMoeQuadLatent, cb, st, true);

        if (p1) {
            quad_ar4_p2p_fp16(rt_, rank, peer_mb(&EngineScratch::MbBufs::sub_out),
                              m.sub_out_global, static_cast<size_t>(B) * kHiddenSize, st);
            if (s + 1 < kDsparkNumStages) {
                const auto& next_stg = d.stages[s + 1];
                mhc_post_and_pre_norm(m.sub_out_global, m.res_base, m.residual,
                                      m.hc_post, m.hc_comb, next_stg.hc_attn, next_stg.input_layernorm,
                                      m.x_norm, m.hc_part32, nullptr, 0, B, true, st, m.hc_mix, m.hc_sq, cb);
            } else {
                mhc_post(m.sub_out_global, m.res_base, m.hc_post, m.hc_comb, m.residual, B, st);
            }
        } else {
            quad_allreduce_fp16_small(rt_, rank, m.sub_out, static_cast<size_t>(B) * kHiddenSize, st);
            mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, B, st);
        }
    }

    mhc_contract_head_and_norm(m.residual, d.hc_head, d.norm_weight, sc.final_h, B, st);
    lm_head_packed_fp16(sc.final_h, mw.lm_head_packed, mw.multimax_ranges, mw.multimax_ts,
                        sc.draft_base_logits, nullptr, B, kVocabPerRank, kHiddenSize, st);
}

void Ernie55Engine::run_dspark_markov_stochastic(int rank) {
    auto& g = rt_.gpu(rank);
    auto& d = weights_[rank].draft;
    auto& sc = scratch_[rank];
    cudaStream_t st = g.compute_stream;

    for (int step = 0; step < kDsparkGamma; ++step) {
        const int32_t* prev_ptr = (step == 0) ? sc.draft_anchor_tok : (sc.draft_out_tokens + step - 1);
        dual_quad_markov_stochastic_step(rt_, rank,
                                         sc.draft_base_logits + static_cast<size_t>(step) * kVocabPerRank,
                                         d.markov_w1, d.markov_w2, prev_ptr,
                                         sc.samp_sc.d_inv_temp, sc.samp_sc.d_rng_seed, step,
                                         kVocabPerRank,
                                         sc.markov_step_log + static_cast<size_t>(step) * kVocabPerRank,
                                         sc.draft_out_tokens + step, st);
    }
}

// ============================================================================
// CUDA Graph Warmup & Capture Across All 8 GPUs (DSpark + All 9 Batch Buckets!)
// ============================================================================
void Ernie55Engine::capture_decode_graphs() {
    auto t0 = std::chrono::steady_clock::now();

    // 1. Eager warmup pass for DSpark + all decode buckets (initializes cuBLAS plans & MLA smem attrs!)
    rt_.run_all([&](int rank) {
        auto& g = rt_.gpu(rank);
        auto& sc = scratch_[rank];
        auto& m = sc.mb[0];
        cudaStream_t st = g.compute_stream;

        for (int i = 0; i < kMaxDecodeBatch; ++i) {
            sc.h_tokens[i] = (i == 0) ? 1 : kDsparkNoiseTokenId;
            sc.h_pos[i]    = i & 7;
            sc.h_slots[i]  = (i < max_slots_) ? i : -1;
            sc.h_row_params[i] = make_row_sample_param(SamplingParams{}, sc.h_slots[i], 42ULL + i, 1ULL);
        }
        int32_t zero = 0;
        float one_f = 1.0f;
        uint64_t dummy_seed = 42ULL;
        CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, kMaxDecodeBatch * 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos,    kMaxDecodeBatch * 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(m.slot_ids,  sc.h_slots,  kMaxDecodeBatch * 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_row_params, sc.h_row_params,
                                   kMaxDecodeBatch * sizeof(RowSampleParam), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(sc.draft_ctx_len, &zero, 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(sc.draft_anchor_tok, &sc.h_tokens[0], 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_inv_temp, &one_f, 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_rng_seed, &dummy_seed, 8, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_verify_pack, &zero, 4, cudaMemcpyHostToDevice, st));

        // Warmup DSpark graphs
        run_target_forward_decode(rank, kDsparkVerifyWidth, true, false, true, /*defer_comp=*/true);
        run_target_forward_decode(rank, kDsparkVerifyWidth, true, false, true, /*defer_comp=*/false);
        run_dspark_draft_base(rank);
        run_dspark_markov_stochastic(rank);
        run_dspark_kv_inject(rank, m.aux_concat, m.slot_ids, m.positions, kDsparkVerifyWidth, sc.samp_sc.d_verify_pack);

        // Warmup all 9 continuous batched decode buckets (1, 2, 4, 8, 16, 24, 32, 48, 64)!
        for (int bi = 0; bi < kNumDecodeBuckets; ++bi) {
            const int B = kDecodeBuckets[bi];
            if (B > max_slots_ && bi > 0 && kDecodeBuckets[bi - 1] >= max_slots_) continue;
            run_target_forward_decode(rank, B, true, /*run_batch_sampler=*/true, false, false);
        }
        CHECK_CUDA(cudaStreamSynchronize(st));
    });

    // 2. Capture all persistent CUDA Graphs in lockstep across all 8 GPUs!
    rt_.run_all([&](int rank) {
        auto& g = rt_.gpu(rank);
        auto& sc = scratch_[rank];
        auto& m = sc.mb[0];
        cudaStream_t st = g.compute_stream;

        auto capture_one = [&](cudaGraphExec_t& exec_out, auto fn) {
            if (exec_out) { cudaGraphExecDestroy(exec_out); exec_out = nullptr; }
            cudaGraph_t graph = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            fn();
            CHECK_CUDA(cudaStreamEndCapture(st, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec_out, graph, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(graph));
        };

        capture_one(sc.target_verify_graph, [&] {
            run_target_forward_decode(rank, kDsparkVerifyWidth, true, false, true, /*defer_comp=*/true);
        });
        rt_.host_barrier();

        capture_one(sc.target_verify_graph_bnd, [&] {
            run_target_forward_decode(rank, kDsparkVerifyWidth, true, false, true, /*defer_comp=*/false);
        });
        rt_.host_barrier();

        capture_one(sc.dspark_draft_stochastic_graph, [&] {
            run_dspark_draft_base(rank);
            run_dspark_markov_stochastic(rank);
        });
        rt_.host_barrier();

        capture_one(sc.dspark_kv_inject_graph, [&] {
            run_dspark_kv_inject(rank, m.aux_concat, m.slot_ids, m.positions, kDsparkVerifyWidth, sc.samp_sc.d_verify_pack);
        });
        rt_.host_barrier();

        for (int bi = 0; bi < kNumDecodeBuckets; ++bi) {
            const int B = kDecodeBuckets[bi];
            if (B > max_slots_ && bi > 0 && kDecodeBuckets[bi - 1] >= max_slots_) continue;
            capture_one(sc.batch_decode_graphs[bi], [&] {
                run_target_forward_decode(rank, B, true, /*run_batch_sampler=*/true, false, false);
            });
            rt_.host_barrier();
        }
    });

    graphs_captured_ = true;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[ernie55-volta] Captured 4 DSpark + %d Batched Decode CUDA Graphs (B=1..%d) across 8 GPUs in %.1f ms!\n",
                kNumDecodeBuckets, max_slots_, ms);
}

// ============================================================================
// Continuous Batching Scheduler Loop (Packed Prefill + Radix Cache + Batched Decode!)
// ============================================================================
void Ernie55Engine::scheduler_loop() {
    std::vector<std::shared_ptr<ActiveSeq>> prefilling;
    std::vector<std::shared_ptr<ActiveSeq>> decoding;
    std::unordered_set<uint64_t> inflight_cold_leaders;
    int consecutive_prefills = 0;

    auto publish_kv_metrics = [&]() {
        auto u = kv_mgr_.usage_stats();
        kv_active_pages_metric_.store(u.active_pages, std::memory_order_relaxed);
        kv_cached_pages_metric_.store(u.cached_pages, std::memory_order_relaxed);
        kv_free_pages_metric_.store(u.free_pages, std::memory_order_relaxed);
        snaps_used_metric_.store(u.snapshots_used, std::memory_order_relaxed);
    };

    auto finish_seq = [&](const std::shared_ptr<ActiveSeq>& seq, const std::string& reason) {
        if (seq->stats.finish_reason.empty()) seq->stats.finish_reason = reason;
        seq->stats.generated_tokens = seq->emitted;
        if (seq->decoding) {
            seq->stats.decode_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - seq->t_dec_start).count();
        }
        // Commit any newly completed 128-token blocks into the radix cache before releasing slot!
        if (seq->slot_id >= 0) {
            const int total_full_blks = static_cast<int>(seq->all_tokens.size()) / kPageSize;
            for (int b = seq->committed_blocks; b < total_full_blks; ++b) {
                kv_mgr_.commit_full_block(seq->slot_id, b, seq->all_tokens.data() + b * kPageSize, false);
            }
            if (seq->block0_hash != 0) inflight_cold_leaders.erase(seq->block0_hash);
            kv_mgr_.release_slot(seq->slot_id);
            seq->slot_id = -1;
            publish_kv_metrics();
        }
        if (seq->req.on_done) seq->req.on_done();
        seq->promise.set_value(seq->stats);
    };

    auto commit_and_snapshot_slot = [&](const std::shared_ptr<ActiveSeq>& seq, int up_to_toks,
                                        bool allow_sys_snap, bool allow_end_snap, bool save_draft_snap) {
        const int full_blks = up_to_toks / kPageSize;
        if (full_blks <= 0) return;
        const int end_blk = full_blks - 1;
        bool pt_changed = false;
        std::vector<std::pair<int, int>> snaps_to_save; // (snap_id, end_pos_exclusive)

        auto ring_intact_at = [&](int blk) -> bool {
            const int end_pos = (blk + 1) * kPageSize;
            return (up_to_toks >= end_pos) &&
                   ((up_to_toks - end_pos) <= (kSlotHcaSwaRingSlots - kSwaWindow));
        };

        // Recycle any superseded linear prior-turn snapshot on this conversation before saving a deeper end_blk!
        if (allow_end_snap && end_blk > seq->sys_snap_blk && ring_intact_at(end_blk)) {
            kv_mgr_.recycle_prior_turn_snapshots(seq->slot_id, seq->sys_snap_blk, end_blk);
        }

        for (int b = seq->committed_blocks; b < full_blks; ++b) {
            const bool want_snap = ring_intact_at(b) && (
                (allow_sys_snap && b == seq->sys_snap_blk) ||
                (allow_sys_snap && b == seq->promote_snap_blk) ||
                (allow_end_snap && b == end_blk));
            int32_t old_p = kv_mgr_.slot_pages(seq->slot_id)[b];
            int sid = kv_mgr_.commit_full_block(seq->slot_id, b, seq->all_tokens.data() + b * kPageSize, want_snap);
            if (kv_mgr_.slot_pages(seq->slot_id)[b] != old_p) pt_changed = true;
            if (sid >= 0) {
                kv_mgr_.mark_snapshot_has_draft(sid, save_draft_snap);
                snaps_to_save.push_back({sid, (b + 1) * kPageSize});
            }
        }
        // Also upgrade already-committed sys_snap_blk if it had no snapshot yet & SWA ring is intact!
        if (allow_sys_snap && seq->sys_snap_blk >= 0 && seq->sys_snap_blk < seq->committed_blocks &&
            ring_intact_at(seq->sys_snap_blk)) {
            int sid = kv_mgr_.commit_full_block(seq->slot_id, seq->sys_snap_blk,
                                                seq->all_tokens.data() + seq->sys_snap_blk * kPageSize, true);
            if (sid >= 0) {
                kv_mgr_.mark_snapshot_has_draft(sid, save_draft_snap);
                snaps_to_save.push_back({sid, (seq->sys_snap_blk + 1) * kPageSize});
            }
        }

        seq->committed_blocks = std::max(seq->committed_blocks, full_blks);
        if (pt_changed) sync_slot_page_table(seq->slot_id);

        if (!snaps_to_save.empty()) {
            rt_.run_all([&](int rank) {
                auto& g = rt_.gpu(rank);
                auto& kv = kv_[rank];
                for (auto [sid, end_pos] : snaps_to_save) {
                    kv_save_prefix_snapshot(kv.hca_swa_ring, kv.draft_swa_ring,
                                            kv.prefix_hca_snap, kv.prefix_draft_snap,
                                            seq->slot_id, sid, end_pos, save_draft_snap, g.compute_stream);
                }
                CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            });
        }
        publish_kv_metrics();
    };

    while (true) {
        // 1. Wait when completely idle (0% CPU spin!) & service reset_cache requests
        {
            std::unique_lock<std::mutex> lk(sched_mu_);
            if (prefilling.empty() && decoding.empty()) {
                if (reset_cache_requested_) {
                    kv_mgr_.clear_unpinned_cache();
                    publish_kv_metrics();
                    reset_cache_requested_ = false;
                    idle_cv_.notify_all();
                }
                if (pending_q_.empty() && !sched_stop_) {
                    active_reqs_metric_.store(0, std::memory_order_relaxed);
                    queued_reqs_metric_.store(0, std::memory_order_relaxed);
                    publish_kv_metrics();
                    rt_.set_active_spin(false);
                    sched_cv_.wait(lk, [&] {
                        return !pending_q_.empty() || sched_stop_ || reset_cache_requested_;
                    });
                    if (reset_cache_requested_) {
                        kv_mgr_.clear_unpinned_cache();
                        publish_kv_metrics();
                        reset_cache_requested_ = false;
                        idle_cv_.notify_all();
                    }
                    if (sched_stop_ && pending_q_.empty()) break;
                    if (!pending_q_.empty()) rt_.set_active_spin(true);
                }
            }
            if (sched_stop_ && pending_q_.empty() && prefilling.empty() && decoding.empty()) break;

            // 2. Admit queued requests into free slots (with Cold-Prefix Leader Coalescing + Batched GPU Restore!)
            struct AdmittedGpuInit {
                int slot = -1;
                int reuse = 0;
                int snap_id = -1;
                bool snap_has_draft = false;
                bool has_penalties = false;
                std::shared_ptr<ActiveSeq> seq;
            };
            std::vector<AdmittedGpuInit> admitted_inits;
            std::deque<std::shared_ptr<ActiveSeq>> deferred;
            while (!pending_q_.empty()) {
                auto seq = pending_q_.front();
                const int P = static_cast<int>(seq->req.prompt_tokens.size());
                if (P <= 0 || seq->req.params.max_tokens <= 0 || P >= max_context_ - 16) {
                    pending_q_.pop_front();
                    seq->stats.prompt_tokens = P;
                    seq->stats.finish_reason = "length";
                    if (seq->req.on_done) seq->req.on_done();
                    seq->promise.set_value(seq->stats);
                    continue;
                }

                // Check slot & KV page headroom before admitting
                const int active_total = static_cast<int>(prefilling.size() + decoding.size());
                if (active_total >= max_slots_) break;

                std::vector<int32_t> matched_pages;
                std::vector<uint64_t> matched_keys;
                int snap_id = -1;
                bool snap_has_draft = false;
                int promote_blk = -1;
                int reuse = kv_mgr_.match_prefix(seq->req.prompt_tokens, matched_pages, matched_keys,
                                                 snap_id, snap_has_draft, promote_blk);

                // Cold-Prefix Leader Coalescing: if another active sequence is currently prefilling
                // this EXACT same cold block-0 shared system prompt, wait ~1 chunk so we get an instant
                // 100% cache hit instead of redundantly prefilling the shared system prompt 32x!
                if (reuse == 0 && seq->block0_hash != 0 && inflight_cold_leaders.count(seq->block0_hash)) {
                    pending_q_.pop_front();
                    deferred.push_back(std::move(seq));
                    continue;
                }

                const int need_new_pages = ((P + kPageSize - 1) / kPageSize) - static_cast<int>(matched_pages.size()) + 2;
                if (need_new_pages > kv_mgr_.free_or_evictable_pages()) {
                    if (active_total == 0) {
                        pending_q_.pop_front();
                        seq->stats.prompt_tokens = P;
                        seq->stats.finish_reason = "length";
                        if (seq->req.on_done) seq->req.on_done();
                        seq->promise.set_value(seq->stats);
                        continue;
                    }
                    break;
                }

                int slot = kv_mgr_.acquire_slot();
                if (slot < 0) break;
                pending_q_.pop_front();

                seq->slot_id = slot;
                seq->t_admit = std::chrono::steady_clock::now();
                seq->stats.queue_ms = std::chrono::duration<double, std::milli>(seq->t_admit - seq->t_submit).count();
                seq->stats.prompt_tokens = P;
                seq->stats.cached_prefix_tokens = reuse;
                seq->stats.prefill_tokens = P - reuse;
                seq->prefill_cursor = reuse;
                seq->promote_snap_blk = promote_blk;
                seq->snap_has_draft = snap_has_draft;
                seq->all_tokens = seq->req.prompt_tokens;

                if (reuse > 0) {
                    kv_mgr_.attach_prefix_to_slot(slot, matched_pages, matched_keys);
                    seq->committed_blocks = static_cast<int>(matched_pages.size());
                }
                kv_mgr_.ensure_pages_for_length(slot, P);

                const GpuSamplingConfig scfg = make_gpu_sampling_cfg(seq->req.params);
                admitted_inits.push_back(AdmittedGpuInit{slot, reuse, snap_id, snap_has_draft, scfg.has_penalties, seq});

                // Mark as cold-prefix leader if it has a multi-block prefix to snapshot for waiting peers!
                if (reuse == 0 && seq->block0_hash != 0 && (seq->sys_snap_blk >= 0 || seq->promote_snap_blk >= 0)) {
                    inflight_cold_leaders.insert(seq->block0_hash);
                }

                prefilling.push_back(std::move(seq));
            }
            while (!deferred.empty()) {
                pending_q_.push_front(std::move(deferred.back()));
                deferred.pop_back();
            }
            queued_reqs_metric_.store(static_cast<int>(pending_q_.size()), std::memory_order_relaxed);
            active_reqs_metric_.store(static_cast<int>(prefilling.size() + decoding.size()), std::memory_order_relaxed);
            publish_kv_metrics();
            lk.unlock();

            // Batch ALL admitted slots' page-table H2D + SWA snapshot restores in ONE single 8-GPU barrier!
            if (!admitted_inits.empty()) {
                rt_.run_all([&](int rank) {
                    auto& g = rt_.gpu(rank);
                    auto& kv = kv_[rank];
                    auto& sc = scratch_[rank];
                    cudaStream_t st = g.compute_stream;
                    for (const auto& ai : admitted_inits) {
                        const auto& pages = kv_mgr_.slot_pages(ai.slot);
                        if (!pages.empty()) {
                            const size_t row_off = static_cast<size_t>(ai.slot) * kv.max_pages_per_seq;
                            std::memcpy(kv.h_page_table + row_off, pages.data(), pages.size() * sizeof(int32_t));
                            CHECK_CUDA(cudaMemcpyAsync(kv.d_page_table + row_off, kv.h_page_table + row_off,
                                                       pages.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                        }
                        if (ai.reuse > 0 && ai.snap_id >= 0) {
                            kv_restore_prefix_snapshot(kv.hca_swa_ring, kv.draft_swa_ring,
                                                       kv.prefix_hca_snap, kv.prefix_draft_snap,
                                                       ai.slot, ai.snap_id, ai.reuse,
                                                       (ai.slot < kDsparkMaxSlots) && ai.snap_has_draft, st);
                        }
                        if (ai.has_penalties) {
                            gpu_sampler_reset_freq(sc.samp_sc, ai.slot, st);
                            const int P = static_cast<int>(ai.seq->req.prompt_tokens.size());
                            for (int off = 0; off < P; off += kPrefillMicrobatch) {
                                int n = std::min(kPrefillMicrobatch, P - off);
                                std::memcpy(sc.h_tokens, ai.seq->req.prompt_tokens.data() + off, n * sizeof(int32_t));
                                CHECK_CUDA(cudaMemcpyAsync(sc.mb[0].token_ids, sc.h_tokens, n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                                gpu_sampler_record_tokens(sc.samp_sc, rank, ai.slot, sc.mb[0].token_ids, n, st);
                                CHECK_CUDA(cudaStreamSynchronize(st));
                            }
                        }
                    }
                    CHECK_CUDA(cudaStreamSynchronize(st));
                });
            }
        }

        // 3. Packed Multi-Sequence Chunked Prefill Step (packs up to 2048 tokens across waiting prompts!)
        if (!prefilling.empty()) {
            constexpr int kMaxChunk = 2 * kPrefillMicrobatch; // 2048
            std::vector<int32_t> packed_tokens, packed_pos, packed_slots;
            std::vector<PrefillSeqSpan> spans;
            std::vector<int> finish_tok_indices;
            std::vector<int> finish_slot_ids;
            std::vector<std::shared_ptr<ActiveSeq>> finishing_seqs;
            std::vector<std::pair<std::shared_ptr<ActiveSeq>, int>> chunk_progressed;

            packed_tokens.reserve(kMaxChunk);
            packed_pos.reserve(kMaxChunk);
            packed_slots.reserve(kMaxChunk);

            for (auto& seq : prefilling) {
                const int budget = kMaxChunk - static_cast<int>(packed_tokens.size());
                if (budget <= 0) break;
                const int P = static_cast<int>(seq->req.prompt_tokens.size());
                int rem = P - seq->prefill_cursor;
                if (rem <= 0) continue;

                int take = std::min(budget, rem);
                // If this request has an unsaved system-prompt snapshot block strictly before P - 128,
                // snap the chunk end cleanly to (sys_snap_blk + 1) * 128 so we capture its exact 128-tok SWA!
                const int target_snap_blk = (seq->promote_snap_blk >= 0) ? seq->promote_snap_blk : seq->sys_snap_blk;
                if (target_snap_blk >= 0) {
                    const int snap_end = (target_snap_blk + 1) * kPageSize;
                    if (seq->prefill_cursor < snap_end && seq->prefill_cursor + take > snap_end &&
                        (seq->prefill_cursor + take - snap_end) > (kSlotHcaSwaRingSlots - kSwaWindow)) {
                        take = snap_end - seq->prefill_cursor;
                    }
                }

                const int tok_off = static_cast<int>(packed_tokens.size());
                spans.push_back(PrefillSeqSpan{seq->slot_id, tok_off, take, seq->prefill_cursor});
                for (int i = 0; i < take; ++i) {
                    packed_tokens.push_back(seq->req.prompt_tokens[seq->prefill_cursor + i]);
                    packed_pos.push_back(seq->prefill_cursor + i);
                    packed_slots.push_back(seq->slot_id);
                }

                const int new_cursor = seq->prefill_cursor + take;
                chunk_progressed.push_back({seq, new_cursor});
                if (new_cursor == P) {
                    finish_tok_indices.push_back(tok_off + take - 1);
                    finish_slot_ids.push_back(seq->slot_id);
                    finishing_seqs.push_back(seq);
                }
            }

            // Inject DSpark Draft KV ONLY when a single active request is finishing & wants DSpark!
            const bool total_single_dspark =
                (finishing_seqs.size() == 1) &&
                (prefilling.size() == 1) &&
                decoding.empty() &&
                finishing_seqs[0]->req.params.enable_dspark &&
                (finishing_seqs[0]->slot_id < kDsparkMaxSlots);

            run_packed_prefill_chunk(packed_tokens, packed_pos, packed_slots, spans,
                                     finish_tok_indices, finish_slot_ids, total_single_dspark);

            // Commit completed blocks & save SWA prefix snapshots for all progressed sequences!
            for (auto& [seq, new_cur] : chunk_progressed) {
                seq->prefill_cursor = new_cur;
                const int P = static_cast<int>(seq->req.prompt_tokens.size());
                const bool finished_prompt = (new_cur == P);
                const bool save_draft = total_single_dspark && finished_prompt;
                commit_and_snapshot_slot(seq, new_cur, /*allow_sys_snap=*/true,
                                         /*allow_end_snap=*/finished_prompt, save_draft);
                // Release cold-prefix leader hold as soon as sys_snap_blk (or prompt) is committed!
                if (seq->block0_hash != 0 && inflight_cold_leaders.count(seq->block0_hash)) {
                    const int hold_blk = (seq->promote_snap_blk >= 0) ? seq->promote_snap_blk : seq->sys_snap_blk;
                    if (finished_prompt || (hold_blk >= 0 && new_cur >= (hold_blk + 1) * kPageSize)) {
                        inflight_cold_leaders.erase(seq->block0_hash);
                    }
                }
            }

            // Batched GPU stochastic sampling for ALL sequences that finished prefill in this chunk!
            const int num_fin = static_cast<int>(finishing_seqs.size());
            if (num_fin > 0) {
                std::vector<RowSampleParam> rparams(num_fin);
                for (int i = 0; i < num_fin; ++i) {
                    auto& s = finishing_seqs[i];
                    rparams[i] = make_row_sample_param(s->req.params, s->slot_id, s->rng_seed, s->samp_step_ctr++);
                }
                rt_.run_all([&](int rank) {
                    auto& g = rt_.gpu(rank);
                    auto& sc = scratch_[rank];
                    cudaStream_t st = g.compute_stream;
                    std::memcpy(sc.h_row_params, rparams.data(), num_fin * sizeof(RowSampleParam));
                    CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_row_params, sc.h_row_params,
                                               num_fin * sizeof(RowSampleParam), cudaMemcpyHostToDevice, st));
                    gpu_sample_batch(rt_, rank, sc.samp_sc,
                                     (num_fin == 1) ? nullptr : sc.local_logits_fp16,
                                     (num_fin == 1) ? sc.local_logits_fp32 : nullptr,
                                     sc.samp_sc.d_row_params, num_fin, sc.samp_sc.d_tok_out, st);
                    if (rank == 0) {
                        CHECK_CUDA(cudaMemcpyAsync(sc.h_out_ids, sc.samp_sc.d_tok_out,
                                                   num_fin * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                    }
                    CHECK_CUDA(cudaStreamSynchronize(st));
                });

                auto t_now = std::chrono::steady_clock::now();
                for (int i = 0; i < num_fin; ++i) {
                    auto& seq = finishing_seqs[i];
                    int32_t first_tok = scratch_[0].h_out_ids[i];
                    seq->stats.prefill_ms = std::chrono::duration<double, std::milli>(t_now - seq->t_admit).count();
                    seq->stats.ttft_ms = std::chrono::duration<double, std::milli>(t_now - seq->t_submit).count();
                    seq->cur_pos = static_cast<int>(seq->req.prompt_tokens.size());
                    seq->anchor_tok = first_tok;
                    // Draft SWA ring is complete iff we injected >= 128 tokens, OR cold prompt, OR restored draft snap!
                    seq->draft_kv_valid = total_single_dspark &&
                        (seq->stats.cached_prefix_tokens == 0 ||
                         seq->stats.prefill_tokens >= kSwaWindow ||
                         seq->snap_has_draft);
                    seq->emitted = 1;

                    if (seq->req.on_token && !seq->req.on_token(first_tok)) seq->keep_going = false;
                    if (seq->is_stop_tok(first_tok)) {
                        seq->stats.finish_reason = "stop";
                        seq->keep_going = false;
                    }
                    if (!seq->keep_going || seq->emitted >= seq->req.params.max_tokens) {
                        finish_seq(seq, seq->stats.finish_reason.empty() ? "length" : seq->stats.finish_reason);
                    } else {
                        seq->decoding = true;
                        seq->t_dec_start = t_now;
                        decoding.push_back(seq);
                    }
                }

                // Remove finished-prefill sequences from `prefilling`
                prefilling.erase(
                    std::remove_if(prefilling.begin(), prefilling.end(),
                                   [](const std::shared_ptr<ActiveSeq>& s) {
                                       return s->prefill_cursor >= static_cast<int>(s->req.prompt_tokens.size());
                                   }),
                    prefilling.end());
            }

            ++consecutive_prefills;
            // Prefill-First Burst Draining:
            // When multiple prompts are queued/prefilling in a bulk burst (or cold leader just finished
            // and followers are waiting to admit!), keep draining prefill chunks back-to-back so all
            // concurrent requests enter full-width B=32/64 lockstep CUDA-Graph decode together!
            // If only a single lone prompt arrived alongside active streaming users, fall through to
            // interleave 1 decode step per chunk so interactive streams stay smooth!
            const bool more_bulk_prefill =
                (!prefilling.empty() && (decoding.empty() || (prefilling.size() >= 2 && consecutive_prefills < 32))) ||
                (prefilling.empty() && queued_reqs_metric_.load(std::memory_order_relaxed) >= 2 && consecutive_prefills < 32);
            if (more_bulk_prefill) continue;
        }

        // 4. Continuous Batched Decode Step (B=1 Stochastic DSpark OR B=1..64 CUDA-Graphed Batched Decode!)
        if (decoding.empty()) continue;
        consecutive_prefills = 0;

        const int B = static_cast<int>(decoding.size());

        // Fast Single-User Stochastic DSpark Path (when B == 1 & no queued work waiting & draft KV valid!)
        bool has_waiting = !prefilling.empty() || (queued_reqs_metric_.load(std::memory_order_relaxed) > 0);
        if (B == 1 && !has_waiting &&
            decoding[0]->req.params.enable_dspark &&
            decoding[0]->draft_kv_valid &&
            decoding[0]->slot_id < kDsparkMaxSlots &&
            (decoding[0]->req.params.max_tokens - decoding[0]->emitted) >= 2 &&
            (decoding[0]->cur_pos + kDsparkVerifyWidth) < max_context_) {

            auto& seq = decoding[0];
            const int slot = seq->slot_id;
            const int cur_pos = seq->cur_pos;

            if (!kv_mgr_.ensure_pages_for_length(slot, cur_pos + kDsparkVerifyWidth)) {
                finish_seq(seq, "length");
                decoding.clear();
                continue;
            }
            sync_slot_page_table(slot);

            const GpuSamplingConfig scfg = make_gpu_sampling_cfg(seq->req.params);
            const uint64_t step_ctr = seq->samp_step_ctr++;
            const uint64_t draft_step_seed = seq->rng_seed ^ (step_ctr * 0x9e3779b97f4a7c15ULL);
            const bool hits_c128_bnd = ((cur_pos & (kCompressRatio - 1)) >= (kCompressRatio - kDsparkVerifyWidth));

            rt_.run_all([&](int rank) {
                auto& g = rt_.gpu(rank);
                auto& sc = scratch_[rank];
                auto& m = sc.mb[0];
                cudaStream_t st = g.compute_stream;

                sc.h_tokens[0] = seq->anchor_tok;
                for (int i = 1; i < kDsparkGamma; ++i) sc.h_tokens[i] = kDsparkNoiseTokenId;
                for (int i = 0; i < kDsparkGamma; ++i) {
                    sc.h_pos[i] = cur_pos + i;
                    sc.h_slots[i] = slot;
                }
                int32_t ctx_len = cur_pos;
                CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, kDsparkGamma * 4, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos,    kDsparkGamma * 4, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(m.slot_ids,  sc.h_slots,  kDsparkGamma * 4, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(sc.draft_ctx_len, &ctx_len, 4, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(sc.draft_anchor_tok, &seq->anchor_tok, 4, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_inv_temp, &scfg.inv_temp, 4, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_rng_seed, &draft_step_seed, 8, cudaMemcpyHostToDevice, st));

                if (graphs_captured_) {
                    CHECK_CUDA(cudaGraphLaunch(sc.dspark_draft_stochastic_graph, st));
                } else {
                    run_dspark_draft_base(rank);
                    run_dspark_markov_stochastic(rank);
                }

                prepare_verify_inputs_kernel<<<1, 32, 0, st>>>(m.token_ids, m.positions, m.slot_ids, sc.draft_out_tokens);

                if (graphs_captured_) {
                    CHECK_CUDA(cudaGraphLaunch(hits_c128_bnd ? sc.target_verify_graph_bnd : sc.target_verify_graph, st));
                } else {
                    run_target_forward_decode(rank, kDsparkVerifyWidth, true, false, true, /*defer_comp=*/!hits_c128_bnd);
                }

                gpu_dspark_verify_and_sample(rt_, rank, sc.samp_sc,
                                             sc.local_logits_fp16, sc.markov_step_log,
                                             sc.draft_out_tokens, sc.local_logits_fp32,
                                             scfg, seq->rng_seed, step_ctr,
                                             sc.samp_sc.d_verify_pack, st, slot);

                if (graphs_captured_) {
                    CHECK_CUDA(cudaGraphLaunch(sc.dspark_kv_inject_graph, st));
                } else {
                    run_dspark_kv_inject(rank, m.aux_concat, m.slot_ids, m.positions, kDsparkVerifyWidth, sc.samp_sc.d_verify_pack);
                }
                if (rank == 0) {
                    CHECK_CUDA(cudaMemcpyAsync(sc.h_out_ids, sc.samp_sc.d_verify_pack,
                                               (2 + kDsparkGamma) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                }
                CHECK_CUDA(cudaStreamSynchronize(st));
            });

            const int accepted = scratch_[0].h_out_ids[0];
            const int32_t bonus_tok = scratch_[0].h_out_ids[1];
            int32_t draft_toks[kDsparkGamma];
            std::memcpy(draft_toks, scratch_[0].h_out_ids + 2, kDsparkGamma * sizeof(int32_t));

            seq->stats.spec_steps += 1;
            seq->stats.spec_drafted += kDsparkGamma;
            seq->stats.spec_accepted += accepted;
            seq->stats.decode_steps += 1;

            seq->all_tokens.push_back(seq->anchor_tok);
            for (int i = 0; i < accepted; ++i) seq->all_tokens.push_back(draft_toks[i]);
            seq->cur_pos += accepted + 1;

            for (int i = 0; i < accepted && seq->keep_going && seq->emitted < seq->req.params.max_tokens; ++i) {
                ++seq->emitted;
                if (seq->req.on_token && !seq->req.on_token(draft_toks[i])) seq->keep_going = false;
                if (seq->is_stop_tok(draft_toks[i])) {
                    seq->stats.finish_reason = "stop";
                    seq->keep_going = false;
                }
            }
            if (seq->keep_going && seq->emitted < seq->req.params.max_tokens) {
                ++seq->emitted;
                if (seq->req.on_token && !seq->req.on_token(bonus_tok)) seq->keep_going = false;
                if (seq->is_stop_tok(bonus_tok)) {
                    seq->stats.finish_reason = "stop";
                    seq->keep_going = false;
                }
            }
            seq->anchor_tok = bonus_tok;

            if (!seq->keep_going || seq->emitted >= seq->req.params.max_tokens || seq->cur_pos + 1 >= max_context_) {
                finish_seq(seq, seq->stats.finish_reason.empty() ? "length" : seq->stats.finish_reason);
                decoding.clear();
            }
            continue;
        }

        // ====================================================================
        // CONTINUOUS BATCHED DECODE STEP (B = 1..64, 100% CUDA-GRAPHED!)
        // ====================================================================
        // Ensure pages for every active sequence in this decode wave
        std::vector<std::shared_ptr<ActiveSeq>> active_wave;
        active_wave.reserve(B);
        for (auto& seq : decoding) {
            if (seq->cur_pos + 1 >= max_context_) {
                finish_seq(seq, "length");
                continue;
            }
            const int prev_pages = static_cast<int>(kv_mgr_.slot_pages(seq->slot_id).size());
            if (!kv_mgr_.ensure_pages_for_length(seq->slot_id, seq->cur_pos + 1)) {
                finish_seq(seq, "length");
                continue;
            }
            if (static_cast<int>(kv_mgr_.slot_pages(seq->slot_id).size()) != prev_pages) {
                sync_slot_page_table(seq->slot_id);
                publish_kv_metrics();
            }
            active_wave.push_back(seq);
        }
        if (active_wave.empty()) {
            decoding.clear();
            continue;
        }

        const int cur_B = static_cast<int>(active_wave.size());
        const int bi = pick_decode_bucket(cur_B);
        const int M_cap = kDecodeBuckets[bi];

        std::vector<int32_t> h_tok(M_cap, 1);
        std::vector<int32_t> h_pos(M_cap, 0);
        std::vector<int32_t> h_slt(M_cap, -1);
        std::vector<RowSampleParam> h_rp(M_cap);
        for (int i = 0; i < M_cap; ++i) {
            if (i < cur_B) {
                auto& s = active_wave[i];
                h_tok[i] = s->anchor_tok;
                h_pos[i] = s->cur_pos;
                h_slt[i] = s->slot_id;
                h_rp[i]  = make_row_sample_param(s->req.params, s->slot_id, s->rng_seed, s->samp_step_ctr++);
                s->draft_kv_valid = false; // entered batched decode (draft SWA not advanced)
            } else {
                h_rp[i] = make_row_sample_param(SamplingParams{}, -1, 0ULL, 0ULL);
            }
        }

        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            auto& sc = scratch_[rank];
            auto& m = sc.mb[0];
            cudaStream_t st = g.compute_stream;

            std::memcpy(sc.h_tokens,     h_tok.data(), M_cap * sizeof(int32_t));
            std::memcpy(sc.h_pos,        h_pos.data(), M_cap * sizeof(int32_t));
            std::memcpy(sc.h_slots,      h_slt.data(), M_cap * sizeof(int32_t));
            std::memcpy(sc.h_row_params, h_rp.data(),  M_cap * sizeof(RowSampleParam));
            CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, M_cap * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos,    M_cap * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(m.slot_ids,  sc.h_slots,  M_cap * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_row_params, sc.h_row_params,
                                       M_cap * sizeof(RowSampleParam), cudaMemcpyHostToDevice, st));

            if (graphs_captured_ && sc.batch_decode_graphs[bi] != nullptr) {
                CHECK_CUDA(cudaGraphLaunch(sc.batch_decode_graphs[bi], st));
            } else {
                run_target_forward_decode(rank, M_cap, true, /*run_batch_sampler=*/true, false, false);
            }
            if (rank == 0) {
                CHECK_CUDA(cudaMemcpyAsync(sc.h_out_ids, sc.samp_sc.d_tok_out,
                                           cur_B * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            }
            CHECK_CUDA(cudaStreamSynchronize(st));
        });

        std::vector<std::shared_ptr<ActiveSeq>> still_decoding;
        still_decoding.reserve(cur_B);
        for (int i = 0; i < cur_B; ++i) {
            auto& seq = active_wave[i];
            int32_t next_tok = scratch_[0].h_out_ids[i];
            seq->all_tokens.push_back(seq->anchor_tok);
            seq->cur_pos += 1;
            seq->stats.decode_steps += 1;
            seq->emitted += 1;

            if (seq->req.on_token && !seq->req.on_token(next_tok)) seq->keep_going = false;
            if (seq->is_stop_tok(next_tok)) {
                seq->stats.finish_reason = "stop";
                seq->keep_going = false;
            }
            seq->anchor_tok = next_tok;

            if (!seq->keep_going || seq->emitted >= seq->req.params.max_tokens || seq->cur_pos + 1 >= max_context_) {
                finish_seq(seq, seq->stats.finish_reason.empty() ? "length" : seq->stats.finish_reason);
            } else {
                still_decoding.push_back(std::move(seq));
            }
        }
        decoding.swap(still_decoding);
    }
}

// ============================================================================
// Diagnostic & Parity Logits + Batched Scaling Profiler
// ============================================================================
void Ernie55Engine::gather_row_logits_to_host(int row, bool from_fp32, const float* src_fp32_override,
                                              std::vector<float>& out_host) {
    out_host.resize(kVocabSize);
    rt_.run_all([&](int rank) {
        auto& g = rt_.gpu(rank);
        auto& sc = scratch_[rank];
        cudaStream_t st = g.compute_stream;
        const float* src = nullptr;
        if (src_fp32_override) {
            src = src_fp32_override + static_cast<size_t>(row) * kVocabPerRank;
        } else if (from_fp32) {
            src = sc.local_logits_fp32 + static_cast<size_t>(row) * kVocabPerRank;
        } else {
            fp16_to_fp32_vec_kernel<<<(kVocabPerRank + 255) / 256, 256, 0, st>>>(
                sc.local_logits_fp16 + static_cast<size_t>(row) * kVocabPerRank,
                sc.local_logits_fp32, kVocabPerRank);
            src = sc.local_logits_fp32;
        }
        CHECK_CUDA(cudaMemcpyAsync(out_host.data() + static_cast<size_t>(rank) * kVocabPerRank,
                                   src, kVocabPerRank * sizeof(float), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
    });
}

std::vector<float> Ernie55Engine::prefill_and_get_logits(const std::vector<int32_t>& prompt_tokens) {
    reset_cache();
    int slot = kv_mgr_.acquire_slot();
    const int P = static_cast<int>(prompt_tokens.size());
    kv_mgr_.ensure_pages_for_length(slot, P);
    sync_slot_page_table(slot);

    constexpr int kChunk = 2 * kPrefillMicrobatch;
    for (int off = 0; off < P; off += kChunk) {
        int cnt = std::min(kChunk, P - off);
        bool is_last = (off + cnt == P);
        std::vector<int32_t> pt(prompt_tokens.begin() + off, prompt_tokens.begin() + off + cnt);
        std::vector<int32_t> pp(cnt), ps(cnt, slot);
        for (int i = 0; i < cnt; ++i) pp[i] = off + i;
        std::vector<PrefillSeqSpan> sps = {{slot, 0, cnt, off}};
        std::vector<int> fin_idx, fin_slots;
        if (is_last) {
            fin_idx.push_back(cnt - 1);
            fin_slots.push_back(slot);
        }
        run_packed_prefill_chunk(pt, pp, ps, sps, fin_idx, fin_slots, false);
    }

    std::vector<float> logits;
    gather_row_logits_to_host(0, /*from_fp32=*/true, nullptr, logits);
    kv_mgr_.release_slot(slot);
    return logits;
}

void Ernie55Engine::profile_hotpath(const std::vector<int32_t>& prompt_tokens) {
    reset_cache();
    // Prefill slot 0 so pages exist & copy its page table across slots 0..max_slots-1 for clean batch scaling probe!
    const int P = static_cast<int>(prompt_tokens.size());
    int s0 = kv_mgr_.acquire_slot();
    kv_mgr_.ensure_pages_for_length(s0, P + 16);
    sync_slot_page_table(s0);

    constexpr int kChunk = 2 * kPrefillMicrobatch;
    for (int off = 0; off < P; off += kChunk) {
        int cnt = std::min(kChunk, P - off);
        std::vector<int32_t> pt(prompt_tokens.begin() + off, prompt_tokens.begin() + off + cnt);
        std::vector<int32_t> pp(cnt), ps(cnt, s0);
        for (int i = 0; i < cnt; ++i) pp[i] = off + i;
        std::vector<PrefillSeqSpan> sps = {{s0, 0, cnt, off}};
        std::vector<int> fi, fs;
        if (off + cnt == P) { fi.push_back(cnt - 1); fs.push_back(s0); }
        run_packed_prefill_chunk(pt, pp, ps, sps, fi, fs, (off + cnt == P));
    }

    std::printf("\n=== BATCHED DECODE CUDA-GRAPH SCALING (ctx=%d, T=%.2f, top_p=%.2f, ALL 8 GPUs) ===\n",
                P, kLabDefaultTemperature, kLabDefaultTopP);

    for (int bi = 0; bi < kNumDecodeBuckets; ++bi) {
        const int B = kDecodeBuckets[bi];
        if (B > max_slots_ || scratch_[0].batch_decode_graphs[bi] == nullptr) continue;

        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            auto& sc = scratch_[rank];
            auto& m = sc.mb[0];
            cudaStream_t st = g.compute_stream;
            for (int i = 0; i < B; ++i) {
                sc.h_tokens[i] = 1000 + i;
                sc.h_pos[i] = P;
                sc.h_slots[i] = s0; // share slot 0's intact KV pages for clean memory-read scaling!
                sc.h_row_params[i] = make_row_sample_param(SamplingParams{}, s0, 12345ULL + i, 1ULL);
            }
            CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, B * 4, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos,    B * 4, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(m.slot_ids,  sc.h_slots,  B * 4, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_row_params, sc.h_row_params,
                                       B * sizeof(RowSampleParam), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaStreamSynchronize(st));
        });

        std::vector<double> ms_list;
        for (int it = -2; it < 10; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            rt_.run_all([&](int rank) {
                auto& g = rt_.gpu(rank);
                CHECK_CUDA(cudaGraphLaunch(scratch_[rank].batch_decode_graphs[bi], g.compute_stream));
                CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            });
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (it >= 0) ms_list.push_back(ms);
        }
        std::sort(ms_list.begin(), ms_list.end());
        double med = ms_list[ms_list.size() / 2];
        double per_user = 1000.0 / med;
        double agg = B * per_user;
        std::printf("  B=%2d | step=%6.2f ms | per-user=%5.1f tok/s | AGGREGATE=%7.1f tok/s!\n",
                    B, med, per_user, agg);
        std::fflush(stdout);
    }

    kv_mgr_.release_slot(s0);
}

} // namespace ernie55
