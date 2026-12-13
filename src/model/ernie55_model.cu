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
#include <unordered_map>

namespace ernie55 {

namespace {

// ============================================================================
// Small Fused Plumbing Kernels (Zero extra round-trips, 100% Graph-Capturable!)
// ============================================================================

// Strided RMSNorm FP16: reads x[r, 0..cols-1] with row stride `in_stride`, writes contiguous y[r, 0..cols-1].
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

// Fused MoE Quad-TP4 Split + Shared-Expert SiTU:
//   Input:  fc1_sh [T, 1536] = [fc1_q (512) | shared_w1_q (512) | shared_w3_q (512)]
//   Output: fc1_local [T, 512] + shared_inter [T, 512] = SiTU(shared_w1_q, shared_w3_q)
__global__ void split_fc1_and_shared_situ_kernel(
    const __half* __restrict__ fc1_sh,
    __half* __restrict__ fc1_local,
    __half* __restrict__ shared_inter,
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int d = threadIdx.x; // 0..255 -> 2 elements/thread = 512!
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

// Fused Latent RMSNorm (full 2048 dims) + Quad-TP4 512-dim slice extract for fc2_q!
__global__ void rmsnorm_slice_quad_kernel(
    const __half* __restrict__ routed_full, // [T, 2048]
    const __half* __restrict__ latent_norm, // [2048]
    __half* __restrict__ fc2_q_in,          // [T, 512]
    int T, int qrank) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255 -> 256 uint4 = 2048 FP16 (1 uint4/thread!)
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

    // Only the 64 threads belonging to this GPU's quad slice [qrank*64 .. (qrank+1)*64 - 1] write out!
    const int q_start = qrank * (kMoeQuadLatent >> 3); // qrank * 64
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

// Fused mHC 4-stream mean -> aux_concat[t, slot*4096 .. (slot+1)*4096 - 1]
__global__ void hc_mean_to_aux_slice_kernel(
    const __half* __restrict__ residual, // [T, 4, 4096]
    __half* __restrict__ aux_concat,     // [T, 12288]
    int T, int slot) {
    const int t = blockIdx.x;
    if (t >= T) return;
    constexpr int kVecs = kHiddenSize / 8; // 512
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

// Copy drafted tokens [0..6] -> m.token_ids[1..7] & set m.positions[7] on device (zero host sync!)
__global__ void prepare_verify_inputs_kernel(
    int32_t* __restrict__ token_ids,
    int32_t* __restrict__ positions,
    const int32_t* __restrict__ draft_out_tokens) {
    int i = threadIdx.x;
    if (i < kDsparkGamma) {
        token_ids[1 + i] = draft_out_tokens[i];
    }
    if (i == 0) {
        positions[kDsparkGamma] = positions[kDsparkGamma - 1] + 1;
    }
}

// Pack greedy verification result [accepted, bonus_tok, draft_toks[0..6]] on device (36 B D2H!)
__global__ void pack_greedy_verify_kernel(
    const int32_t* __restrict__ target_ids,
    const int32_t* __restrict__ draft_toks,
    int32_t* __restrict__ out_pack) {
    if (threadIdx.x != 0) return;
    int acc = 0;
    while (acc < kDsparkGamma && target_ids[acc] == draft_toks[acc]) ++acc;
    out_pack[0] = acc;
    out_pack[1] = target_ids[acc];
    for (int i = 0; i < kDsparkGamma; ++i) out_pack[2 + i] = draft_toks[i];
}

__global__ void fp16_to_fp32_vec_kernel(const __half* __restrict__ src,
                                        float* __restrict__ dst,
                                        size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// Allocate per-GPU scratch arena (fits comfortably inside ~420 MiB out of 1 GiB!)
void init_engine_scratch(EngineScratch& sc, int max_T, int max_ctx) {
    // Generous 512 MiB static arena per GPU (leaving >5.5 GiB free on 32 GiB V100!)
    sc.arena.init(512ULL << 20);

    for (int s = 0; s < kNumPingPongSlots; ++s) {
        auto& m = sc.mb[s];
        m.token_ids  = sc.arena.alloc<int32_t>(max_T);
        m.positions  = sc.arena.alloc<int32_t>(max_T);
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

        m.sub_out_global = sc.arena.alloc<__half>(static_cast<size_t>(kDsparkVerifyWidth) * kHiddenSize);
        m.vha_lat_global = sc.arena.alloc<__half>(static_cast<size_t>(kDsparkVerifyWidth) * kHcaVhaRank * kHcaHeadDim);
        m.res_base       = sc.arena.alloc<__half>(static_cast<size_t>(kDsparkVerifyWidth) * kHcFlatDim);
        m.hc_part32      = sc.arena.alloc<float>(static_cast<size_t>(64) * kDsparkVerifyWidth * 25);
        m.sh_gu          = sc.arena.alloc<__half>(static_cast<size_t>(kDsparkVerifyWidth) * (2 * kMoeQuadShared));

        m.aux_concat = sc.arena.alloc<__half>(static_cast<size_t>(max_T) * (kDsparkNumStages * kHiddenSize));
    }

    sc.hca_sc  = alloc_hca_scratch(sc.arena);
    sc.mla_sc  = alloc_mla_scratch(sc.arena, max_T, max_ctx);
    sc.moe_sc  = alloc_moe_scratch(sc.arena, max_T);
    sc.samp_sc = alloc_sampler_scratch(sc.arena);

    sc.final_h           = sc.arena.alloc<__half>(kDsparkVerifyWidth * kHiddenSize);
    sc.local_logits_fp16 = sc.arena.alloc<__half>(static_cast<size_t>(kDsparkVerifyWidth) * kVocabPerRank);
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
    sc.full_logits_fp16  = sc.arena.alloc<__half>(static_cast<size_t>(kDsparkVerifyWidth) * kVocabSize);

    CHECK_CUDA(cudaHostAlloc(&sc.h_tokens,  static_cast<size_t>(max_T) * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&sc.h_pos,     static_cast<size_t>(max_T) * sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&sc.h_out_ids, 16 * sizeof(int32_t), cudaHostAllocDefault));
}

GpuSamplingConfig make_gpu_sampling_cfg(const SamplingParams& p) {
    GpuSamplingConfig cfg{};
    cfg.inv_temp      = 1.0f / std::max(p.temperature, 1e-4f);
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

} // namespace

// ============================================================================
// Ernie55Engine Lifecycle
// ============================================================================
Ernie55Engine::~Ernie55Engine() { destroy(); }

void Ernie55Engine::init(const std::string& model_dir, int max_context, bool capture_graphs) {
    if (initialized_) destroy();
    max_context_ = max_context;
    if (const char* env_m = std::getenv("ERNIE_PROTO_MASK")) {
        proto_mask_ = std::atoi(env_m);
        std::printf("[ernie55-volta] ERNIE_PROTO_MASK=%d (P1=%d P2=%d P3=%d P4=%d P5=%d)\n",
                    proto_mask_, (proto_mask_>>0)&1, (proto_mask_>>1)&1, (proto_mask_>>2)&1,
                    (proto_mask_>>3)&1, (proto_mask_>>4)&1);
    }

    std::printf("[ernie55-volta] Initializing 8x V100 Dual-Quad runtime (max_context=%d)...\n", max_context_);
    rt_.init();

    // Load all 278,186 tensors directly into per-GPU arenas across all 8 GPUs in parallel!
    load_time_sec_ = load_ernie55_weights(rt_, model_dir, weights_, max_context_ + 4096);

    // Allocate per-GPU static KV cache & scratch arenas in parallel across all 8 GPUs!
    rt_.run_all([&](int rank) {
        kv_[rank].init(max_context_);
        init_engine_scratch(scratch_[rank], kPrefillMicrobatch, max_context_);
        CHECK_CUDA(cudaDeviceSynchronize());
    });

    std::printf("[ernie55-volta] Per-GPU VRAM: weights=%.2f GiB | kv=%.2f GiB | scratch=%.2f GiB | total=%.2f GiB\n",
                weights_[0].arena.used() / double(1ULL << 30),
                kv_[0].arena.used() / double(1ULL << 30),
                scratch_[0].arena.used() / double(1ULL << 30),
                (weights_[0].arena.used() + kv_[0].arena.used() + scratch_[0].arena.used()) / double(1ULL << 30));

    initialized_ = true;
    prefix_cache_.clear();

    if (capture_graphs) {
        capture_decode_graphs();
    }
}

void Ernie55Engine::destroy() {
    if (!initialized_) return;
    rt_.run_all([&](int rank) {
        CHECK_CUDA(cudaDeviceSynchronize());
        scratch_[rank].destroy();
        kv_[rank].destroy();
        weights_[rank].destroy();
    });
    rt_.destroy();
    prefix_cache_.clear();
    graphs_captured_ = false;
    initialized_ = false;
}

void Ernie55Engine::reset_cache() { prefix_cache_.clear(); }

// ============================================================================
// Core Layer Forward (Target Decoder Layer 0..42)
// ============================================================================
void Ernie55Engine::run_target_layer(int rank, int layer_id, int T, int pos0_host, int mb_slot,
                                     bool capture_aux, bool skip_pre_mhc, bool defer_comp) {
    auto& g = rt_.gpu(rank);
    auto& mw = weights_[rank];
    auto& ly = mw.layers[layer_id];
    auto& kv = kv_[rank];
    auto& sc = scratch_[rank];
    auto& m = sc.mb[mb_slot];
    cudaStream_t st = g.compute_stream;
    cublasHandle_t cb = g.cublas;

    // ------------------------------------------------------------------------
    // RESEARCH-PROTOTYPE DECODE FAST PATH (T <= 8): All 5 Pillars Active!
    //   Pillar 1: Algebraic Linearity-Split mHC overlapping AR8(sub_out) & AR4(fc2+sh)
    //   Pillar 2: 4-CTA Vectorized Dimension-Partitioned VHA-AR8-InvRoPE
    //   Pillar 3: Critical-Path Branch Hiding on alt_stream (gate, comp, MLA q_b, router, shared!)
    //   Pillar 4: Exact FP32 routed_f32 Dual-Quad Reduce + 32-Byte Scalar sum_sq RMSNorm
    //   Pillar 5: Fused wo_a + sigmoid_mul Epilogue
    // ------------------------------------------------------------------------
    if (T <= kDsparkVerifyWidth) {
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

        // 2. Attention (HCA vs MLA+DSA)
        if (!ly.is_mla) {
            const int hi = hca_layer_index(layer_id);
            const auto& a = ly.hca;
            const int q_up_dim = kHcaLocalHeads * kHcaHeadDim;
            const int wqb_dim  = q_up_dim + kHcaOLoraRank;
            const bool do_defer_comp = p3 && defer_comp;

            // 2a. wqkv_a [1536, 4096] -> [q_a (1024) | kv (512)]
            linear_fp16_out_fp16(m.x_norm, a.wqkv_a, m.qkv_a, T, kHcaQLoraRank + kHcaHeadDim, kHiddenSize, cb, st);

            // 2b+2c. Pillar 3: Overlap kv_norm_rope_store on alt_stream behind q_norm + q_up + q_norm_rope!
            if (p3) {
                CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
                CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
                fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                             m.positions, kv.hca[hi].swa_ring, T,
                                             kHcaQLoraRank + kHcaHeadDim, kHcaSwaRingSlots - 1, g.alt_stream);
                if (!do_defer_comp) {
                    linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf,
                                         T, 2 * kHcaHeadDim, kHiddenSize, g.cublas_alt, g.alt_stream);
                    hca_c128_compress_and_store(m.comp_buf, a.comp_ape, a.comp_norm, mw.rope_hca_cs,
                                                m.positions, kv.hca[hi], T, g.alt_stream);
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
                fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                             m.positions, kv.hca[hi].swa_ring, T,
                                             kHcaQLoraRank + kHcaHeadDim, kHcaSwaRingSlots - 1, st);
                linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf, T, 2 * kHcaHeadDim, kHiddenSize, cb, st);
                hca_c128_compress_and_store(m.comp_buf, a.comp_ape, a.comp_norm, mw.rope_hca_cs,
                                            m.positions, kv.hca[hi], T, st);
                linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, T, wqb_dim, kHcaQLoraRank, cb, st);
                fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, T, wqb_dim, st);
            }

            // 2d. HCA Dual-Bank Attention
            hca_attention_forward(m.q_attn, kv.hca[hi], a.attn_sink, m.positions,
                                  T, pos0_host, m.attn_o, sc.hca_sc, cb, st);

            // 2e. Refined Pillar 2 (Direct-P2P uint4 AR8(vha_lat) + Fused vha_apply_v_inv_rope)
            //     + Pillar 3 (overlap gate_local + deferred comp on alt_stream behind VHA-AR8!)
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
                    hca_c128_write_ring_only(m.comp_buf, m.positions, kv.hca[hi], T, g.alt_stream);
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

            // 2f. Pillar 5: Fused wo_a + round_sigmoid gate epilogue vs separate sigmoid_mul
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

            // 2a. fused_qkv_a -> q_a_norm + kv_cache store
            linear_fp16_out_fp16(m.x_norm, a.fused_qkv_a, m.qkv_a, T, kMlaQLoraRank + kMlaKvCacheDim, kHiddenSize, cb, st);
            mla_prepare_q_kv_store(m.qkv_a, a.q_a_norm, a.kv_a_norm, mw.rope_mla_cs,
                                   m.positions, m.q_a_norm, kv.mla[mi].kv_cache, T, st);

            // 2b. Pillar 3: Overlap q_b + mla_absorb_q_nope + q_pe RoPE on alt_stream behind 8-GPU DSA Indexer!
            const int max_pos_host = (pos0_host >= 0) ? (pos0_host + T - 1) : -1;
            if (p3) {
                CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
                CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
                linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out,
                                     T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, g.cublas_alt, g.alt_stream);
                mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, g.cublas_alt, g.alt_stream);
                mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, g.alt_stream);
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));

                dsa_indexer_forward(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs,
                                    m.positions, kv.mla[mi], sc.mla_sc, T, max_pos_host, mb_slot, cb, st);
                CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
            } else {
                dsa_indexer_forward(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs,
                                    m.positions, kv.mla[mi], sc.mla_sc, T, max_pos_host, mb_slot, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out, T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.gate_proj, m.mla_gate, T, kMlaLocalHeads * kMlaVHeadDim, kMlaQLoraRank, cb, st);
                mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, cb, st);
                mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, st);
            }

            // 2c. Absorbed Sparse MLA Attention -> unabsorb V
            mla_sparse_attention_forward(m.q_attn, kv.mla[mi].kv_cache, sc.mla_sc.sel_ids, sc.mla_sc.sel_lens,
                                         a.sink, m.attn_o, sc.mla_sc, T, st);
            mla_unabsorb_v(m.attn_o, a.w_vc, m.o_v_mla, T, kMlaLocalHeads, cb, st);

            // 2d. Refined Pillar 2 (Direct-P2P uint4 AR8(vha_lat)) + Pillar 3 (overlap gate_proj behind VHA-AR8!)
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

        // 3+4. Attention Tail (Refined Pillar 1: Direct-P2P AR8 + Zero-Comm Fused mhc_post_and_pre_norm!)
        if (p1) {
            dual_quad_ar8_p2p_fp16(rt_, rank, peer_mb(&EngineScratch::MbBufs::sub_out),
                                   m.sub_out_global, static_cast<size_t>(T) * kHiddenSize, st);
            // Ping-pong residual -> res_base (zero in-place CTA race, zero copy!)
            mhc_post_and_pre_norm(m.sub_out_global, m.residual, m.res_base,
                                  m.hc_post, m.hc_comb, ly.hc_ffn, ly.post_attention_layernorm,
                                  m.x_norm, m.hc_part32, nullptr, 0, T, /*use_fp16_fn=*/true, st);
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
                // Upgrade 3A: Launch router+topk on alt_stream CONCURRENTLY with fc1_q + AG4(fc1)!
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

        // 6+7. FFN Tail (Refined Pillar 1: Direct-P2P AR8/AR4 + Zero-Comm Fused mhc_post_and_pre_norm!)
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
                // Ping-pong res_base -> residual (returns every layer boundary cleanly in m.residual!)
                mhc_post_and_pre_norm(m.sub_out_global, m.res_base, m.residual,
                                      m.hc_post, m.hc_comb, next_ly.hc_attn, next_ly.input_layernorm,
                                      m.x_norm, m.hc_part32, aux_ptr, aux_idx, T, /*use_fp16_fn=*/true, st);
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
    // Standard Single-Microbatch Prefill Path (T > 8, e.g., 9..511 tokens)
    // ------------------------------------------------------------------------
    // 1. Pre-Attention mHC + Input RMSNorm
    mhc_pre_and_norm(m.residual, ly.hc_attn, ly.input_layernorm,
                     m.x_norm, m.hc_post, m.hc_comb,
                     m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);

    // 2. Attention (HCA vs MLA+DSA)
    if (!ly.is_mla) {
        const int hi = hca_layer_index(layer_id);
        const auto& a = ly.hca;

        // 2a. wqkv_a [1536, 4096] -> [q_a (1024) | kv (512)]
        linear_fp16_out_fp16(m.x_norm, a.wqkv_a, m.qkv_a, T, kHcaQLoraRank + kHcaHeadDim, kHiddenSize, cb, st);

        // 2b. q_norm (strided 1536 -> contiguous 1024) + kv_norm + YaRN RoPE + swa_ring store
        rmsnorm_strided_fp16_kernel<<<T, 256, 0, st>>>(
            m.qkv_a, a.q_norm, m.q_a_norm, T, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
        fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                     m.positions, kv.hca[hi].swa_ring, T,
                                     kHcaQLoraRank + kHcaHeadDim, kHcaSwaRingSlots - 1, st);

        // 2c. HCA c128 Compressor (BEFORE attention so pos%128==127 sees new block!)
        linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf, T, 2 * kHcaHeadDim, kHiddenSize, cb, st);
        hca_c128_compress_and_store(m.comp_buf, a.comp_ape, a.comp_norm, mw.rope_hca_cs,
                                    m.positions, kv.hca[hi], T, st);

        // 2d. wq_b [5120, 1024] -> [q_up_local (4096) | gate_local (1024)]
        const int wqb_dim = kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank;
        linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, T, wqb_dim, kHcaQLoraRank, cb, st);

        // 2e. Fused unit-RMSNorm + YaRN RoPE on Q
        fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, T, wqb_dim, st);

        // 2f. HCA Dual-Bank Attention (SWA=128 + c128 compressed + attn_sink)
        hca_attention_forward(m.q_attn, kv.hca[hi], a.attn_sink, m.positions,
                              T, pos0_host, m.attn_o, sc.hca_sc, cb, st);

        // 2g. VHA PostMix (proj U -> AR8 -> apply V)
        vha_proj_u_fp16(m.attn_o, a.vha_u, m.vha_lat, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
        dual_quad_allreduce_fp16(rt_, rank, m.vha_lat,
                                 static_cast<size_t>(T) * kHcaVhaRank * kHcaHeadDim, mb_slot);
        vha_apply_v_fp16(m.attn_o, m.vha_lat, a.vha_v, m.attn_o, T, kHcaLocalHeads, rank, kHcaHeadDim, st);

        // 2h. Inverse YaRN RoPE on o[:, :, 448:512]
        inv_rope_hca_inplace(m.attn_o, mw.rope_hca_cs, m.positions, T, kHcaLocalHeads, st);

        // 2i. wo_a [1024, 4096] (1 local output group = 1 plain GEMM!) -> sigmoid gate -> wo_b [4096, 1024] -> AR8
        linear_fp16_out_fp16(m.attn_o, a.wo_a, m.o_lora, T, kHcaOLoraRank, kHcaLocalHeads * kHcaHeadDim, cb, st);
        fused_sigmoid_mul_fp16(m.o_lora, m.wq_b_out + kHcaLocalHeads * kHcaHeadDim,
                               m.o_lora, T, kHcaOLoraRank, wqb_dim, st);
        linear_fp16_out_fp16(m.o_lora, a.wo_b, m.sub_out, T, kHiddenSize, kHcaOLoraRank, cb, st);
        dual_quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, mb_slot);
    } else {
        const int mi = mla_layer_index(layer_id);
        const auto& a = ly.mla;

        // 2a. fused_qkv_a [1600, 4096] -> q_a_norm + kv_cache[pos, 0..575]
        linear_fp16_out_fp16(m.x_norm, a.fused_qkv_a, m.qkv_a, T, kMlaQLoraRank + kMlaKvCacheDim, kHiddenSize, cb, st);
        mla_prepare_q_kv_store(m.qkv_a, a.q_a_norm, a.kv_a_norm, mw.rope_mla_cs,
                               m.positions, m.q_a_norm, kv.mla[mi].kv_cache, T, st);

        // 2b. DSA Indexer (LayerNorm + NeoX RoPE + Hadamard + Top-2048 + SWA-128)
        const int max_pos_host = (pos0_host >= 0) ? (pos0_host + T - 1) : -1;
        dsa_indexer_forward(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs,
                            m.positions, kv.mla[mi], sc.mla_sc, T, max_pos_host, mb_slot, cb, st);

        // 2c. q_b [2048, 1024] & gate_proj [2048, 1024]
        linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out, T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, cb, st);
        linear_fp16_out_fp16(m.q_a_norm, a.gate_proj, m.mla_gate, T, kMlaLocalHeads * kMlaVHeadDim, kMlaQLoraRank, cb, st);

        // 2d. Absorbed Q: q_nope @ w_kc -> q_all[0..511] + interleaved plain RoPE(q_pe) -> q_all[512..575]
        mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, cb, st);
        mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, st);

        // 2e. Absorbed Sparse MLA Attention -> o_lat [T, 8, 512] -> unabsorb V -> o_v [T, 8, 256]
        mla_sparse_attention_forward(m.q_attn, kv.mla[mi].kv_cache, sc.mla_sc.sel_ids, sc.mla_sc.sel_lens,
                                     a.sink, m.attn_o, sc.mla_sc, T, st);
        mla_unabsorb_v(m.attn_o, a.w_vc, m.o_v_mla, T, kMlaLocalHeads, cb, st);

        // 2f. VHA PostMix -> sigmoid gate -> o_proj [4096, 2048] -> AR8
        vha_proj_u_fp16(m.o_v_mla, a.vha_u, m.vha_lat, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
        dual_quad_allreduce_fp16(rt_, rank, m.vha_lat,
                                 static_cast<size_t>(T) * kMlaVhaRank * kMlaVHeadDim, mb_slot);
        vha_apply_v_fp16(m.o_v_mla, m.vha_lat, a.vha_v, m.o_v_mla, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);

        fused_sigmoid_mul_fp16(m.o_v_mla, m.mla_gate, m.o_v_mla,
                               T, kMlaLocalHeads * kMlaVHeadDim, kMlaLocalHeads * kMlaVHeadDim, st);
        linear_fp16_out_fp16(m.o_v_mla, a.o_proj, m.sub_out, T, kHiddenSize, kMlaLocalHeads * kMlaVHeadDim, cb, st);
        dual_quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, mb_slot);
    }

    // 3. Post-Attention mHC Combine
    mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);

    // 4. Pre-FFN mHC + Post-Attention RMSNorm
    mhc_pre_and_norm(m.residual, ly.hc_ffn, ly.post_attention_layernorm,
                     m.x_norm, m.hc_post, m.hc_comb,
                     m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);

    // 5. FFN: Layer 0 Dense SiTU MLP vs Layers 1..42 Latent Multi-Router NVFP4 MoE (Quad-TP4 fused!)
    if (ly.is_dense_mlp) {
        linear_fp16_out_fp16(m.x_norm, ly.dense_mlp.gate_up, m.dense_gu,
                             T, 2 * kDenseInterPerRank, kHiddenSize, cb, st);
        situ_and_mul_fp16(m.dense_gu, m.dense_mid, T, kDenseInterPerRank, st);
        linear_fp16_out_fp16(m.dense_mid, ly.dense_mlp.down, m.sub_out,
                             T, kHiddenSize, kDenseInterPerRank, cb, st);
        dual_quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, mb_slot);
    } else {
        const auto& moe = ly.moe;
        // 5a. Multi-Router Top-10 (replicated)
        linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits,
                             T, 2 * kNumExperts, kHiddenSize, cb, st);
        multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale,
                          sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, T, st);

        // 5b. Fused Quad-TP4 [fc1_q (512); shared_w1_q (512); shared_w3_q (512)]
        linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_sh,
                             T, kMoeQuadLatent + 2 * kMoeQuadShared, kHiddenSize, cb, st);
        split_fc1_and_shared_situ_kernel<<<T, 256, 0, st>>>(m.fc1_sh, m.fc1_local, m.sh_inter, T);

        // 5c. Intra-Quad NVLink2 AG4 for fc1_q -> latent [T, 2048] (ZERO QPI!)
        quad_allgather_2d_fp16(rt_, rank, m.fc1_local, m.latent, T, kMoeQuadLatent, mb_slot, st);

        // 5d. Routed NVFP4 Experts (TP8) -> AR8(routed [T, 2048])
        //     Overlap shared_w2_q on alt_stream behind small AR8(routed) (76 idle SMs during 29 us AR8!)
        moe_nvfp4_forward(m.latent, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids,
                          moe, sc.moe_sc, m.routed, T, st);
        if (T <= 8) {
            CHECK_CUDA(cudaEventRecord(g.ev_alt_done, st));
            CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_done, 0));
            linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out,
                                 T, kHiddenSize, kMoeQuadShared, g.cublas_alt, g.alt_stream, false);
            CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));
            dual_quad_allreduce_fp16(rt_, rank, m.routed, static_cast<size_t>(T) * kMoeLatentSize, mb_slot);
            rmsnorm_slice_quad_kernel<<<T, 256, 0, st>>>(m.routed, moe.latent_norm, m.fc2_in, T, g.qrank);
            CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
        } else {
            dual_quad_allreduce_fp16(rt_, rank, m.routed, static_cast<size_t>(T) * kMoeLatentSize, mb_slot);
            linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out, T, kHiddenSize, kMoeQuadShared, cb, st, false);
            rmsnorm_slice_quad_kernel<<<T, 256, 0, st>>>(m.routed, moe.latent_norm, m.fc2_in, T, g.qrank);
        }

        // 5e. fc2_q accumulate onto m.sub_out -> ONE NVLink2 AR4 (ZERO QPI!)
        linear_fp16_out_fp16(m.fc2_in, moe.fc2_q, m.sub_out, T, kHiddenSize, kMoeQuadLatent, cb, st, true);
        quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, mb_slot, st);
    }

    // 6. Post-FFN mHC Combine
    mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);

    // 7. Capture DSpark Target Aux hidden state (mean of 4 mHC streams at output of layers 40, 41, 42)
    if (capture_aux) {
        for (int s = 0; s < kDsparkNumStages; ++s) {
            if (layer_id == kDsparkTargetLayers[s]) {
                hc_mean_to_aux_slice_kernel<<<T, 256, 0, st>>>(m.residual, m.aux_concat, T, s);
                break;
            }
        }
    }
}

void Ernie55Engine::run_target_forward(int rank, int T, int pos0_host, int mb_slot,
                                       bool run_lm_head_all_rows, bool run_lm_head_last_row,
                                       bool capture_aux, bool defer_comp) {
    auto& g = rt_.gpu(rank);
    auto& mw = weights_[rank];
    auto& sc = scratch_[rank];
    auto& m = sc.mb[mb_slot];
    cudaStream_t st = g.compute_stream;

    // 1. Embedding lookup + AR8 + expand 4 mHC streams
    embed_tokens_expand_hc(rt_, rank, m.token_ids, T, mw.embed_tokens, m.residual, m.tmp_embed, mb_slot);

    // 2. All 43 decoder layers
    for (int l = 0; l < kNumLayers; ++l) {
        run_target_layer(rank, l, T, pos0_host, mb_slot, capture_aux,
                         /*skip_pre_mhc=*/(T <= kDsparkVerifyWidth && l > 0),
                         /*defer_comp=*/(T <= kDsparkVerifyWidth && defer_comp));
    }

    // 3. Final mHC contract head + RMSNorm + Packed HMMA.884 lm_head + multimax + global argmax
    if (run_lm_head_all_rows) {
        mhc_contract_head_and_norm(m.residual, mw.hc_head, mw.norm_weight, sc.final_h, T, st);
        lm_head_packed_fp16(sc.final_h, mw.lm_head_packed, mw.multimax_ranges, mw.multimax_ts,
                            sc.local_logits_fp16, nullptr, T, kVocabPerRank, kHiddenSize, st);
        dual_quad_argmax_fp16(rt_, rank, sc.local_logits_fp16, T, kVocabPerRank, sc.argmax_out, st);
    } else if (run_lm_head_last_row) {
        const __half* last_res = m.residual + static_cast<size_t>(T - 1) * kHcFlatDim;
        mhc_contract_head_and_norm(last_res, mw.hc_head, mw.norm_weight, sc.final_h, 1, st);
        lm_head_packed_fp16(sc.final_h, mw.lm_head_packed, mw.multimax_ranges, mw.multimax_ts,
                            sc.local_logits_fp16, sc.local_logits_fp32, 1, kVocabPerRank, kHiddenSize, st);
        dual_quad_argmax_fp16(rt_, rank, sc.local_logits_fp16, 1, kVocabPerRank, sc.argmax_out, st);
    }
}

// ============================================================================
// 2-Microbatch Ping-Pong Prefill (Overlaps ALL Large QPI AR8s Behind Compute!)
// ============================================================================
void Ernie55Engine::run_prefill_chunk(const std::vector<int32_t>& tokens,
                                      int start_pos, int count,
                                      bool need_final_logits) {
    if (count <= 0) return;

    // Fast single-microbatch path for small chunks (<= 512 tokens) OR exact tail,
    // and full 2-microbatch ping-pong overlap for long chunks (count > 512, split into two <= 1024 halves)!
    const bool use_ping_pong = (count >= 512);
    const int T0 = use_ping_pong ? ((count / 2 + 7) & ~7) : count; // align T0 to 8 for 8-GPU DSA sharding!
    const int T1 = count - T0;
    const bool pp_active = use_ping_pong && (T1 >= 64);

    if (!pp_active) {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            auto& sc = scratch_[rank];
            auto& m = sc.mb[0];
            std::memcpy(sc.h_tokens, tokens.data() + start_pos, count * sizeof(int32_t));
            for (int i = 0; i < count; ++i) sc.h_pos[i] = start_pos + i;
            CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, count * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, g.compute_stream));
            CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos, count * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, g.compute_stream));
            run_target_forward(rank, count, start_pos, 0, false, need_final_logits, /*capture_aux=*/true);

            // Inject committed Target aux KV for the last min(count, 128) tokens (or all count if <= 128)
            // into Draft SWA ring!
            const int inj = std::min(count, kSwaWindow);
            const int inj_off = count - inj;
            run_dspark_kv_inject(rank,
                                 m.aux_concat + static_cast<size_t>(inj_off) * (kDsparkNumStages * kHiddenSize),
                                 m.positions + inj_off, inj);
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
        return;
    }

    // HALF-LAYER STAGGERED 2-MICROBATCH PING-PONG PREFILL (T0 in slot 0, T1 in slot 1)!
    // Causally 100% exact: mb 0 ALWAYS executes Stage 1 (KV store) before mb 1 at every layer.
    // mb 0 leads mb 1 by half a layer (Attn vs FFN), overlapping ALL 6 cross-quad AR8s/layer
    // (112 MB/layer of PCIe/QPI traffic!) behind MoE/Attn compute in strict CE FIFO order (~98% overlap)!
    const int pos0 = start_pos;
    const int pos1 = start_pos + T0;
    const int Ts[2] = {T0, T1};
    const int Ps[2] = {pos0, pos1};

    rt_.run_all([&](int rank) {
        auto& g = rt_.gpu(rank);
        auto& mw = weights_[rank];
        auto& kv = kv_[rank];
        auto& sc = scratch_[rank];
        cudaStream_t st = g.compute_stream;
        cublasHandle_t cb = g.cublas;

        auto launch_ar8 = [&](__half* buf, size_t cnt, int s) {
            if (cnt * sizeof(__half) > kSmallCollectiveMaxBytes) {
                dual_quad_ar8_large_rs_d2h(rt_, rank, buf, cnt, s);
                rt_.host_barrier(); // ensures peer recorded ev_d2h_chunk[s][*]
                dual_quad_ar8_large_enqueue_h2d(rt_, rank, cnt, s);
                rt_.host_barrier(); // ensures peer recorded ev_h2d_chunk[s][*]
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
        auto sub_cnt = [&](int s) -> size_t {
            return static_cast<size_t>(Ts[s]) * kHiddenSize;
        };
        auto ffn_buf = [&](int l, int s) -> __half* {
            return mw.layers[l].is_dense_mlp ? sc.mb[s].sub_out : sc.mb[s].routed;
        };
        auto ffn_cnt = [&](int l, int s) -> size_t {
            return static_cast<size_t>(Ts[s]) * (mw.layers[l].is_dense_mlp ? kHiddenSize : kMoeLatentSize);
        };

        // Stage 1: Pre-Attn mHC + QKV + KV Store + c128/DSA + Attention + VHA proj U
        auto stage1_attn_pre = [&](int l, int s) {
            const auto& ly = mw.layers[l];
            auto& m = sc.mb[s];
            int T = Ts[s], p0 = Ps[s];
            mhc_pre_and_norm(m.residual, ly.hc_attn, ly.input_layernorm,
                             m.x_norm, m.hc_post, m.hc_comb,
                             m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
            if (!ly.is_mla) {
                const int hi = hca_layer_index(l);
                const auto& a = ly.hca;
                const int wqb_dim = kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank;
                linear_fp16_out_fp16(m.x_norm, a.wqkv_a, m.qkv_a, T, kHcaQLoraRank + kHcaHeadDim, kHiddenSize, cb, st);
                rmsnorm_strided_fp16_kernel<<<T, 256, 0, st>>>(
                    m.qkv_a, a.q_norm, m.q_a_norm, T, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
                fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs,
                                             m.positions, kv.hca[hi].swa_ring, T,
                                             kHcaQLoraRank + kHcaHeadDim, kHcaSwaRingSlots - 1, st);
                linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf, T, 2 * kHcaHeadDim, kHiddenSize, cb, st);
                hca_c128_compress_and_store(m.comp_buf, a.comp_ape, a.comp_norm, mw.rope_hca_cs,
                                            m.positions, kv.hca[hi], T, st);
                linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, T, wqb_dim, kHcaQLoraRank, cb, st);
                fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, T, wqb_dim, st);
                hca_attention_forward(m.q_attn, kv.hca[hi], a.attn_sink, m.positions,
                                      T, p0, m.attn_o, sc.hca_sc, cb, st);
                vha_proj_u_fp16(m.attn_o, a.vha_u, m.vha_lat, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
            } else {
                const int mi = mla_layer_index(l);
                const auto& a = ly.mla;
                linear_fp16_out_fp16(m.x_norm, a.fused_qkv_a, m.qkv_a, T, kMlaQLoraRank + kMlaKvCacheDim, kHiddenSize, cb, st);
                mla_prepare_q_kv_store(m.qkv_a, a.q_a_norm, a.kv_a_norm, mw.rope_mla_cs,
                                       m.positions, m.q_a_norm, kv.mla[mi].kv_cache, T, st);
                dsa_indexer_forward(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs,
                                    m.positions, kv.mla[mi], sc.mla_sc, T, p0 + T - 1, s, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out, T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.gate_proj, m.mla_gate, T, kMlaLocalHeads * kMlaVHeadDim, kMlaQLoraRank, cb, st);
                mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, cb, st);
                mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, st);
                mla_sparse_attention_forward(m.q_attn, kv.mla[mi].kv_cache, sc.mla_sc.sel_ids, sc.mla_sc.sel_lens,
                                             a.sink, m.attn_o, sc.mla_sc, T, st);
                mla_unabsorb_v(m.attn_o, a.w_vc, m.o_v_mla, T, kMlaLocalHeads, cb, st);
                vha_proj_u_fp16(m.o_v_mla, a.vha_u, m.vha_lat, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
            }
        };

        // Stage 2: VHA apply V + Output Projection -> m.sub_out
        auto stage2_attn_post = [&](int l, int s) {
            const auto& ly = mw.layers[l];
            auto& m = sc.mb[s];
            int T = Ts[s];
            if (!ly.is_mla) {
                const auto& a = ly.hca;
                const int wqb_dim = kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank;
                vha_apply_v_fp16(m.attn_o, m.vha_lat, a.vha_v, m.attn_o, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
                inv_rope_hca_inplace(m.attn_o, mw.rope_hca_cs, m.positions, T, kHcaLocalHeads, st);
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

        // Stage 3: Post-Attn mHC + Pre-FFN mHC + Dense MLP / Routed NVFP4 MoE
        auto stage3_ffn_pre = [&](int l, int s) {
            const auto& ly = mw.layers[l];
            auto& m = sc.mb[s];
            int T = Ts[s];
            mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
            mhc_pre_and_norm(m.residual, ly.hc_ffn, ly.post_attention_layernorm,
                             m.x_norm, m.hc_post, m.hc_comb,
                             m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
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

        // Stage 4: Quad-TP4 Shared + FC2 + AR4 + Post-FFN mHC + DSpark Aux Capture
        auto finish_ffn_ar8_and_stage4 = [&](int l, int s) {
            const auto& ly = mw.layers[l];
            auto& m = sc.mb[s];
            int T = Ts[s];
            if (ly.is_dense_mlp) {
                finish_ar8(m.sub_out, sub_cnt(s), s);
            } else {
                const auto& moe = ly.moe;
                const size_t cnt = ffn_cnt(l, s);
                // Pillar 4 Prefill: Fused H2D-add + 2048-dim RMSNorm + 4x-smaller 512-col quarter pull!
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
            for (int k = 0; k < kDsparkNumStages; ++k) {
                if (l == kDsparkTargetLayers[k]) {
                    hc_mean_to_aux_slice_kernel<<<T, 256, 0, st>>>(m.residual, m.aux_concat, T, k);
                    break;
                }
            }
        };

        // Upload tokens & positions and run embeddings for both microbatches
        for (int s = 0; s < 2; ++s) {
            int T = Ts[s], p0 = Ps[s];
            std::memcpy(sc.h_tokens, tokens.data() + p0, T * sizeof(int32_t));
            for (int i = 0; i < T; ++i) sc.h_pos[i] = p0 + i;
            CHECK_CUDA(cudaMemcpyAsync(sc.mb[s].token_ids, sc.h_tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(sc.mb[s].positions, sc.h_pos, T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            embed_tokens_expand_hc(rt_, rank, sc.mb[s].token_ids, T, mw.embed_tokens,
                                   sc.mb[s].residual, sc.mb[s].tmp_embed, s);
        }

        // Prelude (Layer 0): enter steady state with mb0.sub_out (slot 0) FIRST and mb1.vha_lat (slot 1) SECOND!
        stage1_attn_pre(0, 0);
        launch_ar8(sc.mb[0].vha_lat, vha_cnt(0, 0), 0);
        stage1_attn_pre(0, 1); // overlaps mb0.vha_lat!
        finish_ar8(sc.mb[0].vha_lat, vha_cnt(0, 0), 0);
        stage2_attn_post(0, 0);
        launch_ar8(sc.mb[0].sub_out, sub_cnt(0), 0); // CE FIFO #1
        launch_ar8(sc.mb[1].vha_lat, vha_cnt(0, 1), 1); // CE FIFO #2

        // Steady-state half-layer staggered loop (strict 1-to-1 CE FIFO order across ALL 43 layers!)
        for (int l = 0; l < kNumLayers; ++l) {
            // 1. mb 0 Stage 3 (MoE!) hides mb 1 vha_lat (slot 1)!
            finish_ar8(sc.mb[0].sub_out, sub_cnt(0), 0);
            stage3_ffn_pre(l, 0);
            launch_ar8(ffn_buf(l, 0), ffn_cnt(l, 0), 0);

            // 2. mb 1 Stage 2 hides mb 0 ffn (slot 0)!
            finish_ar8(sc.mb[1].vha_lat, vha_cnt(l, 1), 1);
            stage2_attn_post(l, 1);
            launch_ar8(sc.mb[1].sub_out, sub_cnt(1), 1);

            // 3. mb 0 Stage 4 + Layer (l+1) Stage 1 hides mb 1 sub_out (slot 1)!
            finish_ffn_ar8_and_stage4(l, 0);
            if (l + 1 < kNumLayers) {
                stage1_attn_pre(l + 1, 0);
                launch_ar8(sc.mb[0].vha_lat, vha_cnt(l + 1, 0), 0);
            }

            // 4. mb 1 Stage 3 (MoE!) hides mb 0 Layer (l+1) vha_lat (slot 0)!
            finish_ar8(sc.mb[1].sub_out, sub_cnt(1), 1);
            stage3_ffn_pre(l, 1);
            launch_ar8(ffn_buf(l, 1), ffn_cnt(l, 1), 1);

            // 5. mb 0 Layer (l+1) Stage 2 hides mb 1 ffn (slot 1)!
            if (l + 1 < kNumLayers) {
                finish_ar8(sc.mb[0].vha_lat, vha_cnt(l + 1, 0), 0);
                stage2_attn_post(l + 1, 0);
                launch_ar8(sc.mb[0].sub_out, sub_cnt(0), 0);
            }

            // 6. mb 1 Stage 4 + Layer (l+1) Stage 1 hides mb 0 Layer (l+1) sub_out (slot 0)!
            finish_ffn_ar8_and_stage4(l, 1);
            if (l + 1 < kNumLayers) {
                stage1_attn_pre(l + 1, 1);
                launch_ar8(sc.mb[1].vha_lat, vha_cnt(l + 1, 1), 1);
            }
        }

        // Inject last min(count, 128) tokens' aux KV into Draft SWA ring (always from slot 1, plus tail of slot 0 if T1 < 128)
        if (T1 < kSwaWindow) {
            int need0 = std::min(T0, kSwaWindow - T1);
            int off0 = T0 - need0;
            run_dspark_kv_inject(rank,
                                 sc.mb[0].aux_concat + static_cast<size_t>(off0) * (kDsparkNumStages * kHiddenSize),
                                 sc.mb[0].positions + off0, need0);
            run_dspark_kv_inject(rank, sc.mb[1].aux_concat, sc.mb[1].positions, T1);
        } else {
            int off1 = T1 - kSwaWindow;
            run_dspark_kv_inject(rank,
                                 sc.mb[1].aux_concat + static_cast<size_t>(off1) * (kDsparkNumStages * kHiddenSize),
                                 sc.mb[1].positions + off1, kSwaWindow);
        }

        // Final token logits if this is the last chunk of the prompt
        if (need_final_logits) {
            const __half* last_res = sc.mb[1].residual + static_cast<size_t>(T1 - 1) * kHcFlatDim;
            mhc_contract_head_and_norm(last_res, mw.hc_head, mw.norm_weight, sc.final_h, 1, st);
            lm_head_packed_fp16(sc.final_h, mw.lm_head_packed, mw.multimax_ranges, mw.multimax_ts,
                                sc.local_logits_fp16, sc.local_logits_fp32, 1, kVocabPerRank, kHiddenSize, st);
            dual_quad_argmax_fp16(rt_, rank, sc.local_logits_fp16, 1, kVocabPerRank, sc.argmax_out, st);
        }
        CHECK_CUDA(cudaStreamSynchronize(st));
    });
}

// ============================================================================
// DSpark Target Aux KV Injection + 3-Stage Draft + 7-Step Markov Refine
// ============================================================================
void Ernie55Engine::run_dspark_kv_inject(int rank, const __half* aux_concat,
                                         const int32_t* d_pos, int count,
                                         const int32_t* d_accepted_ptr) {
    if (count <= 0) return;
    auto& g = rt_.gpu(rank);
    auto& d = weights_[rank].draft;
    auto& kv = kv_[rank];
    auto& sc = scratch_[rank];
    cudaStream_t st = g.compute_stream;
    cublasHandle_t cb = g.cublas;

    // 1. Pillar 5: Quad-TP4 row-sharded main_proj [1024, 12288] (24 MB/GPU, 4x faster!) + NVLink2 AG4 -> main_norm
    constexpr int kMainLocal = kHiddenSize / kQuadSize; // 1024
    linear_fp16_out_fp16(aux_concat, d.main_proj, sc.main_proj_local,
                         count, kMainLocal, kDsparkNumStages * kHiddenSize, cb, st);
    quad_allgather_2d_fp16(rt_, rank, sc.main_proj_local, sc.main_proj_out,
                           count, kMainLocal, 0, st);
    rmsnorm_fp16(sc.main_proj_out, d.main_norm, sc.main_norm_out, count, kHiddenSize, kRmsNormEps, st);

    // 2. For each of the 3 draft stages: project through stage.wkv (= wqkv_a[1024..1535]),
    //    kv_norm + YaRN RoPE + store into draft[s].swa_ring[pos & 255] (gated by d_accepted_ptr when non-null)!
    for (int s = 0; s < kDsparkNumStages; ++s) {
        const auto& a = d.stages[s].hca;
        const __half* wkv = a.wqkv_a + static_cast<size_t>(kHcaQLoraRank) * kHiddenSize;
        linear_fp16_out_fp16(sc.main_norm_out, wkv, sc.commit_kv_tmp, count, kHcaHeadDim, kHiddenSize, cb, st);
        fused_kv_norm_rope_store_hca(sc.commit_kv_tmp, a.kv_norm, weights_[rank].rope_hca_cs,
                                     d_pos, kv.draft[s].swa_ring, count, kHcaHeadDim,
                                     kDraftSwaRingSlots - 1, st, d_accepted_ptr);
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

    // 1. Embed block tokens [anchor, 1024, 1024, 1024, 1024, 1024, 1024] using TARGET embed_tokens!
    embed_tokens_expand_hc(rt_, rank, m.token_ids, B, mw.embed_tokens, m.residual, m.tmp_embed, 0);

    // 2. Run all 3 DSpark Draft stages (gated by proto_mask_!)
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
                                         kHcaQLoraRank + kHcaHeadDim, /*ring_mask=*/-1, g.alt_stream);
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
                                         kHcaQLoraRank + kHcaHeadDim, /*ring_mask=*/-1, st);
            linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, B, wqb_dim, kHcaQLoraRank, cb, st);
            fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, B, wqb_dim, st);
        }

        dspark_draft_attention_forward(m.q_attn, kv.draft[s], sc.draft_block_kv, a.attn_sink,
                                       sc.draft_ctx_len, B, m.attn_o, st);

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
            dual_quad_allreduce_fp16_small(rt_, rank, m.vha_lat,
                                           static_cast<size_t>(B) * kHcaVhaRank * kHcaHeadDim, st);
            vha_apply_v_fp16(m.attn_o, m.vha_lat, a.vha_v, m.attn_o, B, kHcaLocalHeads, rank, kHcaHeadDim, st);
        }
        if (p3) CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));

        const __half* gate_ptr = p3 ? m.mla_gate : (m.wq_b_out + q_up_dim);
        const int gate_stride  = p3 ? kHcaOLoraRank : wqb_dim;
        if (p5) {
            linear_fp16_gated_out_fp16(m.attn_o, a.wo_a, gate_ptr, m.o_lora,
                                       B, kHcaOLoraRank, q_up_dim, gate_stride, cb, st);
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
                                  m.x_norm, m.hc_part32, nullptr, 0, B, /*use_fp16_fn=*/true, st);
        } else {
            dual_quad_allreduce_fp16_small(rt_, rank, m.sub_out, static_cast<size_t>(B) * kHiddenSize, st);
            mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, B, st);
            mhc_pre_and_norm(m.residual, stg.hc_ffn, stg.post_attention_layernorm,
                             m.x_norm, m.hc_post, m.hc_comb,
                             m.hc_mix, m.hc_sq, m.hc_part, B, cb, st);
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

            linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_local,
                                 B, kMoeQuadLatent, kHiddenSize, cb, st);
            quad_allgather_2d_fp16_small(rt_, rank, m.fc1_local, m.latent, B, kMoeQuadLatent, st);
            CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
        } else {
            linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits,
                                 B, 2 * kNumExperts, kHiddenSize, cb, st);
            multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale,
                              sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, B, st);
            linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_sh,
                                 B, kMoeQuadLatent + 2 * kMoeQuadShared, kHiddenSize, cb, st);
            split_fc1_and_shared_situ_kernel<<<B, 256, 0, st>>>(m.fc1_sh, m.fc1_local, m.sh_inter, B);
            quad_allgather_2d_fp16_small(rt_, rank, m.fc1_local, m.latent, B, kMoeQuadLatent, st);
        }

        moe_nvfp4_forward(m.latent, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids,
                          moe, sc.moe_sc, p4 ? nullptr : m.routed, B, st);

        CHECK_CUDA(cudaEventRecord(g.ev_alt_start, st));
        CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_start, 0));
        if (p3) {
            const __half* shared_w13_ptr = moe.fc1_shared_w13 + static_cast<size_t>(kMoeQuadLatent) * kHiddenSize;
            linear_fp16_out_fp16(m.x_norm, shared_w13_ptr, m.sh_gu,
                                 B, 2 * kMoeQuadShared, kHiddenSize, g.cublas_alt, g.alt_stream);
            situ_and_mul_fp16(m.sh_gu, m.sh_inter, B, kMoeQuadShared, g.alt_stream);
        }
        linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out,
                             B, kHiddenSize, kMoeQuadShared, g.cublas_alt, g.alt_stream, false);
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
                                      m.x_norm, m.hc_part32, nullptr, 0, B, /*use_fp16_fn=*/true, st);
            } else {
                mhc_post(m.sub_out_global, m.res_base, m.hc_post, m.hc_comb, m.residual, B, st);
            }
        } else {
            quad_allreduce_fp16_small(rt_, rank, m.sub_out, static_cast<size_t>(B) * kHiddenSize, st);
            mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, B, st);
        }
    }

    // 3. Draft hc_head + norm + TARGET lm_head_packed + multimax -> draft_base_logits [7, 25152] FP16!
    mhc_contract_head_and_norm(m.residual, d.hc_head, d.norm_weight, sc.final_h, B, st);
    lm_head_packed_fp16(sc.final_h, mw.lm_head_packed, mw.multimax_ranges, mw.multimax_ts,
                        sc.draft_base_logits, nullptr, B, kVocabPerRank, kHiddenSize, st);
}

void Ernie55Engine::run_dspark_markov_greedy(int rank) {
    auto& g = rt_.gpu(rank);
    auto& d = weights_[rank].draft;
    auto& sc = scratch_[rank];
    cudaStream_t st = g.compute_stream;

    // 7 sequential fused Markov refine + 8-GPU exact argmax steps inside the SAME CUDA Graph!
    // Eliminates global 100 KB FP32 logit write+read and cuts 4 launches -> 2 launches per step!
    for (int step = 0; step < kDsparkGamma; ++step) {
        const int32_t* prev_ptr = (step == 0) ? sc.draft_anchor_tok : (sc.draft_out_tokens + step - 1);
        dual_quad_markov_greedy_step(rt_, rank,
                                     sc.draft_base_logits + static_cast<size_t>(step) * kVocabPerRank,
                                     d.markov_w1, d.markov_w2, prev_ptr,
                                     kVocabPerRank, sc.draft_out_tokens + step, st);
    }
}

void Ernie55Engine::run_dspark_markov_stochastic(int rank) {
    auto& g = rt_.gpu(rank);
    auto& d = weights_[rank].draft;
    auto& sc = scratch_[rank];
    cudaStream_t st = g.compute_stream;

    // 7 sequential fused 1-pass Gumbel-Max Markov steps inside ONE persistent CUDA Graph!
    // Simultaneously writes scaled logits z = (base + dot) / T to sc.markov_step_log[step]
    // for exact GPU target verification, with ZERO host syncs and ZERO D2H logit transfers!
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
// CUDA Graph Warmup & Capture Across All 8 GPUs in Lockstep
// ============================================================================
void Ernie55Engine::capture_decode_graphs() {
    auto t0 = std::chrono::steady_clock::now();

    // 1. Eager warmup pass on dummy pos [0..7] (initializes cuBLAS plans + MLA smem attrs on all 8 GPUs!)
    rt_.run_all([&](int rank) {
        auto& g = rt_.gpu(rank);
        auto& sc = scratch_[rank];
        auto& m = sc.mb[0];
        for (int i = 0; i < kDsparkVerifyWidth; ++i) {
            sc.h_tokens[i] = (i == 0) ? 1 : kDsparkNoiseTokenId;
            sc.h_pos[i] = i;
        }
        int32_t zero = 0;
        float one_f = 1.0f;
        uint64_t dummy_seed = 42ULL;
        CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, kDsparkVerifyWidth * 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos, kDsparkVerifyWidth * 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(sc.draft_ctx_len, &zero, 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(sc.draft_anchor_tok, &sc.h_tokens[0], 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_inv_temp, &one_f, 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_rng_seed, &dummy_seed, 8, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_verify_pack, &zero, 4, cudaMemcpyHostToDevice, g.compute_stream));

        run_target_forward(rank, kDsparkVerifyWidth, -1, 0, true, false, true, /*defer_comp=*/true);
        run_target_forward(rank, kDsparkVerifyWidth, -1, 0, true, false, true, /*defer_comp=*/false);
        run_target_forward(rank, 1, -1, 0, true, false, false, /*defer_comp=*/false);
        run_dspark_draft_base(rank);
        run_dspark_markov_greedy(rank);
        run_dspark_markov_stochastic(rank);
        run_dspark_kv_inject(rank, m.aux_concat, m.positions, kDsparkVerifyWidth, sc.samp_sc.d_verify_pack);
        CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
    });

    // 2. Capture all 6 persistent CUDA Graphs across all 8 GPUs in lockstep!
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
            run_target_forward(rank, kDsparkVerifyWidth, -1, 0, true, false, true, /*defer_comp=*/true);
        });
        rt_.host_barrier();

        capture_one(sc.target_verify_graph_bnd, [&] {
            run_target_forward(rank, kDsparkVerifyWidth, -1, 0, true, false, true, /*defer_comp=*/false);
        });
        rt_.host_barrier();

        capture_one(sc.target_single_graph, [&] {
            run_target_forward(rank, 1, -1, 0, true, false, false, /*defer_comp=*/false);
        });
        rt_.host_barrier();

        capture_one(sc.dspark_draft_greedy_graph, [&] {
            run_dspark_draft_base(rank);
            run_dspark_markov_greedy(rank);
        });
        rt_.host_barrier();

        capture_one(sc.dspark_draft_stochastic_graph, [&] {
            run_dspark_draft_base(rank);
            run_dspark_markov_stochastic(rank);
        });
        rt_.host_barrier();

        capture_one(sc.dspark_kv_inject_graph, [&] {
            run_dspark_kv_inject(rank, m.aux_concat, m.positions, kDsparkVerifyWidth, sc.samp_sc.d_verify_pack);
        });
        rt_.host_barrier();
    });

    // Clear dummy warmup KV state
    prefix_cache_.clear();
    graphs_captured_ = true;

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[ernie55-volta] Captured 6 persistent 8-GPU CUDA Graphs (verify8_fast, verify8_bnd, decode1, draft_greedy, draft_stoch, kv_inject) in %.1f ms!\n", ms);
}

// ============================================================================
// Gather Full Vocab Logits [kVocabSize] for One Row to Host (Temperature > 0 / Parity)
// ============================================================================
void Ernie55Engine::gather_row_logits_to_host(int row, bool from_fp32,
                                              const float* src_fp32_override,
                                              std::vector<float>& out_host) {
    out_host.resize(kVocabSize);
    rt_.run_all([&](int rank) {
        auto& g = rt_.gpu(rank);
        auto& sc = scratch_[rank];
        cudaStream_t st = g.compute_stream;
        const float* src_f32 = nullptr;
        if (from_fp32) {
            src_f32 = src_fp32_override ? src_fp32_override
                                        : (sc.local_logits_fp32 + static_cast<size_t>(row) * kVocabPerRank);
        } else {
            fp16_to_fp32_vec_kernel<<<(kVocabPerRank + 255) / 256, 256, 0, st>>>(
                sc.local_logits_fp16 + static_cast<size_t>(row) * kVocabPerRank,
                sc.local_logits_fp32, kVocabPerRank);
            src_f32 = sc.local_logits_fp32;
        }
        // Copy each rank's 25,152 FP32 shard directly into its exact offset in out_host (100 KB PCIe DMA!)
        CHECK_CUDA(cudaMemcpyAsync(out_host.data() + static_cast<size_t>(rank) * kVocabPerRank,
                                   src_f32, kVocabPerRank * sizeof(float),
                                   cudaMemcpyDeviceToHost, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
    });
}

// ============================================================================
// Diagnostic / Parity API: Prefill & Return Exact Final-Token FP32 Logits
// ============================================================================
std::vector<float> Ernie55Engine::prefill_and_get_logits(const std::vector<int32_t>& prompt_tokens) {
    if (prompt_tokens.empty()) return {};
    reset_cache();
    const int P = static_cast<int>(prompt_tokens.size());
    constexpr int kChunk = 2 * kPrefillMicrobatch; // 2048
    for (int off = 0; off < P; off += kChunk) {
        int cnt = std::min(kChunk, P - off);
        bool is_last = (off + cnt == P);
        run_prefill_chunk(prompt_tokens, off, cnt, is_last);
    }
    prefix_cache_.tokens = prompt_tokens;
    prefix_cache_.draft_committed_len = P;

    std::vector<float> logits;
    gather_row_logits_to_host(0, /*from_fp32=*/true, nullptr, logits);
    return logits;
}

// ============================================================================
// Main End-to-End Generation Loop (Prefix Cache + Ping-Pong Prefill + DSpark!)
// ============================================================================
GenerationStats Ernie55Engine::generate(const std::vector<int32_t>& prompt_tokens,
                                        const SamplingParams& params,
                                        const std::function<bool(int32_t)>& on_token) {
    GenerationStats stats{};
    if (prompt_tokens.empty() || params.max_tokens <= 0) {
        stats.finish_reason = "length";
        return stats;
    }

    const int P = static_cast<int>(prompt_tokens.size());
    if (P >= max_context_ - 16) {
        std::fprintf(stderr, "[ernie55-volta] ERROR: prompt_tokens (%d) exceeds max_context (%d)\n", P, max_context_);
        stats.finish_reason = "length";
        return stats;
    }
    stats.prompt_tokens = P;

    auto t_start = std::chrono::steady_clock::now();

    // 1. Check safe prefix reuse
    const int reuse = prefix_cache_.compute_safe_reuse(prompt_tokens);
    stats.cached_prefix_tokens = reuse;
    stats.prefill_tokens = P - reuse;

    // Truncate prefix_cache_ to `reuse` before prefilling [reuse .. P-1]
    prefix_cache_.tokens.resize(reuse);
    if (prefix_cache_.draft_committed_len > reuse) {
        prefix_cache_.draft_committed_len = reuse;
    }

    // 2. Chunked 2-microbatch ping-pong prefill for [reuse .. P-1]
    constexpr int kChunk = 2 * kPrefillMicrobatch; // 2048
    for (int off = reuse; off < P; off += kChunk) {
        int cnt = std::min(kChunk, P - off);
        bool is_last = (off + cnt == P);
        run_prefill_chunk(prompt_tokens, off, cnt, is_last);
    }
    prefix_cache_.tokens = prompt_tokens;
    prefix_cache_.draft_committed_len = P;

    // 3. Produce FIRST generated token (anchor_token) from final prefill logits — 100% ON GPU!
    const bool greedy = (params.temperature <= 1e-6f) &&
                        (params.repetition_penalty == 1.0f) &&
                        (params.presence_penalty == 0.0f) &&
                        (params.frequency_penalty == 0.0f);
    const GpuSamplingConfig scfg = make_gpu_sampling_cfg(params);
    uint64_t rng_seed = params.seed;
    if (!greedy && rng_seed == 0) {
        std::random_device rd;
        rng_seed = (static_cast<uint64_t>(rd()) << 32) | rd();
        if (rng_seed == 0) rng_seed = 0x55aacc33119977bbULL;
    }
    uint64_t samp_step_ctr = 1ULL;

    int32_t anchor_tok = 0;
    if (greedy) {
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaMemcpy(&anchor_tok, scratch_[0].argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
    } else {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            auto& sc = scratch_[rank];
            auto& m = sc.mb[0];
            cudaStream_t st = g.compute_stream;
            if (scfg.has_penalties) {
                gpu_sampler_reset_freq(sc.samp_sc, st);
                for (int off = 0; off < P; off += kPrefillMicrobatch) {
                    int n = std::min(kPrefillMicrobatch, P - off);
                    std::memcpy(sc.h_tokens, prompt_tokens.data() + off, n * sizeof(int32_t));
                    CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, n * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, st));
                    gpu_sampler_record_tokens(sc.samp_sc, rank, m.token_ids, n, st);
                    CHECK_CUDA(cudaStreamSynchronize(st));
                }
            }
            // Note: prefill left exact FP32 post-multimax logits of final token in sc.local_logits_fp32[0]!
            gpu_sample_single_row(rt_, rank, sc.samp_sc,
                                  nullptr, sc.local_logits_fp32, sc.local_logits_fp32,
                                  scfg, rng_seed, samp_step_ctr,
                                  sc.argmax_out, sc.samp_sc.d_tok_out, st);
            if (rank == 0) {
                CHECK_CUDA(cudaMemcpyAsync(sc.h_out_ids, sc.samp_sc.d_tok_out, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, st));
            }
            CHECK_CUDA(cudaStreamSynchronize(st));
        });
        anchor_tok = scratch_[0].h_out_ids[0];
        ++samp_step_ctr;
    }

    auto t_first = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
    stats.ttft_ms = stats.prefill_ms;

    auto is_stop_tok = [&](int32_t tok) -> bool {
        if (params.ignore_eos) return false;
        if (tok == kMaskTokenId || tok == kImEndTokenId) return true;
        for (int32_t s : params.stop_token_ids) {
            if (tok == s) return true;
        }
        return false;
    };

    // Emit first generated token!
    int emitted = 0;
    bool keep_going = true;
    {
        ++emitted;
        if (on_token && !on_token(anchor_tok)) keep_going = false;
        if (is_stop_tok(anchor_tok)) {
            stats.finish_reason = "stop";
            keep_going = false;
        }
    }

    if (!keep_going || emitted >= params.max_tokens) {
        if (stats.finish_reason.empty()) stats.finish_reason = "length";
        stats.generated_tokens = emitted;
        return stats;
    }

    // 4. Autoregressive Decode Loop (100% GPU-Resident DSpark gamma=7 OR M=1!)
    auto t_dec_start = std::chrono::steady_clock::now();
    int cur_pos = P; // Position of `anchor_tok` (not yet fed through target KV!)
    const bool use_dspark = params.enable_dspark && (params.max_tokens - emitted >= 2);

    while (keep_going && emitted < params.max_tokens && cur_pos + kDsparkVerifyWidth < max_context_) {
        if (!use_dspark) {
            // Single-token target decode (M = 1) — 100% ON GPU for both greedy and stochastic!
            const uint64_t step_ctr = samp_step_ctr++;
            rt_.run_all([&](int rank) {
                auto& g = rt_.gpu(rank);
                auto& sc = scratch_[rank];
                auto& m = sc.mb[0];
                cudaStream_t st = g.compute_stream;
                sc.h_tokens[0] = anchor_tok;
                sc.h_pos[0] = cur_pos;
                CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, 4, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos, 4, cudaMemcpyHostToDevice, st));
                if (graphs_captured_) {
                    CHECK_CUDA(cudaGraphLaunch(sc.target_single_graph, st));
                } else {
                    run_target_forward(rank, 1, -1, 0, true, false, false);
                }
                if (greedy) {
                    if (rank == 0) {
                        CHECK_CUDA(cudaMemcpyAsync(sc.h_out_ids, sc.argmax_out, 4, cudaMemcpyDeviceToHost, st));
                    }
                } else {
                    gpu_sample_single_row(rt_, rank, sc.samp_sc,
                                          sc.local_logits_fp16, nullptr, sc.local_logits_fp32,
                                          scfg, rng_seed, step_ctr,
                                          sc.argmax_out, sc.samp_sc.d_tok_out, st);
                    if (rank == 0) {
                        CHECK_CUDA(cudaMemcpyAsync(sc.h_out_ids, sc.samp_sc.d_tok_out, 4, cudaMemcpyDeviceToHost, st));
                    }
                }
                CHECK_CUDA(cudaStreamSynchronize(st));
            });

            prefix_cache_.tokens.push_back(anchor_tok);
            cur_pos += 1;

            int32_t next_tok = scratch_[0].h_out_ids[0];
            ++emitted;
            if (on_token && !on_token(next_tok)) keep_going = false;
            if (is_stop_tok(next_tok)) {
                stats.finish_reason = "stop";
                keep_going = false;
            }
            anchor_tok = next_tok;
            continue;
        }

        // ====================================================================
        // FULL 3-STAGE DSPARK SPECULATIVE STEP — 100% GPU-RESIDENT!
        // Single host sync per speculative step (Draft Graph -> Device Stitch ->
        // Target Verify Graph -> Exact Greedy or Lossless Stochastic GPU Verify -> 36 B D2H!)
        // ====================================================================
        const uint64_t step_ctr = samp_step_ctr++;
        const uint64_t draft_step_seed = rng_seed ^ (step_ctr * 0x9e3779b97f4a7c15ULL);

        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            auto& sc = scratch_[rank];
            auto& m = sc.mb[0];
            cudaStream_t st = g.compute_stream;

            // Step A: Launch DSpark Draft Graph (greedy OR 1-pass Gumbel-Max stochastic!)
            sc.h_tokens[0] = anchor_tok;
            for (int i = 1; i < kDsparkGamma; ++i) sc.h_tokens[i] = kDsparkNoiseTokenId;
            for (int i = 0; i < kDsparkGamma; ++i) sc.h_pos[i] = cur_pos + i;
            int32_t ctx_len = cur_pos;
            CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, kDsparkGamma * 4, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos, kDsparkGamma * 4, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(sc.draft_ctx_len, &ctx_len, 4, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(sc.draft_anchor_tok, &anchor_tok, 4, cudaMemcpyHostToDevice, st));

            if (greedy) {
                if (graphs_captured_) {
                    CHECK_CUDA(cudaGraphLaunch(sc.dspark_draft_greedy_graph, st));
                } else {
                    run_dspark_draft_base(rank);
                    run_dspark_markov_greedy(rank);
                }
            } else {
                CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_inv_temp, &scfg.inv_temp, 4, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_rng_seed, &draft_step_seed, 8, cudaMemcpyHostToDevice, st));
                if (graphs_captured_) {
                    CHECK_CUDA(cudaGraphLaunch(sc.dspark_draft_stochastic_graph, st));
                } else {
                    run_dspark_draft_base(rank);
                    run_dspark_markov_stochastic(rank);
                }
            }

            // Stitch Draft -> Target Verify inputs directly on GPU (ZERO host sync!)
            prepare_verify_inputs_kernel<<<1, 32, 0, st>>>(m.token_ids, m.positions, sc.draft_out_tokens);

            // Step B: Launch Target Verify M = 8 Graph (fast non-boundary vs exact c128 boundary)!
            const bool hits_c128_bnd = ((cur_pos & (kCompressRatio - 1)) >= (kCompressRatio - kDsparkVerifyWidth));
            if (graphs_captured_) {
                CHECK_CUDA(cudaGraphLaunch(hits_c128_bnd ? sc.target_verify_graph_bnd : sc.target_verify_graph, st));
            } else {
                run_target_forward(rank, kDsparkVerifyWidth, -1, 0, true, false, true, /*defer_comp=*/!hits_c128_bnd);
            }

            // Step C: Exact Verification on GPU (Greedy OR Lossless Speculative Rejection Sampling — all 8 ranks!)
            if (greedy) {
                pack_greedy_verify_kernel<<<1, 32, 0, st>>>(
                    sc.argmax_out, sc.draft_out_tokens, sc.samp_sc.d_verify_pack);
            } else {
                gpu_dspark_verify_and_sample(rt_, rank, sc.samp_sc,
                                             sc.local_logits_fp16, sc.markov_step_log,
                                             sc.draft_out_tokens, sc.local_logits_fp32,
                                             scfg, rng_seed, step_ctr,
                                             sc.samp_sc.d_verify_pack, st);
            }

            // Step D: GPU-Driven Quad-TP4 Aux KV Injection inside the SAME single host sync!
            //         Only rows [0 .. accepted] (d_verify_pack[0]) are written to draft[s].swa_ring!
            if (graphs_captured_) {
                CHECK_CUDA(cudaGraphLaunch(sc.dspark_kv_inject_graph, st));
            } else {
                run_dspark_kv_inject(rank, m.aux_concat, m.positions, kDsparkVerifyWidth, sc.samp_sc.d_verify_pack);
            }
            if (rank == 0) {
                CHECK_CUDA(cudaMemcpyAsync(sc.h_out_ids, sc.samp_sc.d_verify_pack,
                                           (2 + kDsparkGamma) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, st));
            }
            CHECK_CUDA(cudaStreamSynchronize(st));
        });

        const int accepted = scratch_[0].h_out_ids[0];
        const int32_t bonus_tok = scratch_[0].h_out_ids[1];
        int32_t draft_toks[kDsparkGamma];
        std::memcpy(draft_toks, scratch_[0].h_out_ids + 2, kDsparkGamma * sizeof(int32_t));

        stats.spec_steps += 1;
        stats.spec_drafted += kDsparkGamma;
        stats.spec_accepted += accepted;

        const int commit_n = accepted + 1;

        // Update prefix cache & positions for the committed input tokens [anchor, d0..d_{accepted-1}]
        prefix_cache_.tokens.push_back(anchor_tok);
        for (int i = 0; i < accepted; ++i) {
            prefix_cache_.tokens.push_back(draft_toks[i]);
        }
        cur_pos += commit_n;
        prefix_cache_.draft_committed_len = cur_pos;

        // Emit accepted draft tokens + bonus token immediately (streaming!)
        for (int i = 0; i < accepted && keep_going && emitted < params.max_tokens; ++i) {
            ++emitted;
            if (on_token && !on_token(draft_toks[i])) keep_going = false;
            if (is_stop_tok(draft_toks[i])) {
                stats.finish_reason = "stop";
                keep_going = false;
            }
        }
        if (keep_going && emitted < params.max_tokens) {
            ++emitted;
            if (on_token && !on_token(bonus_tok)) keep_going = false;
            if (is_stop_tok(bonus_tok)) {
                stats.finish_reason = "stop";
                keep_going = false;
            }
        }
        anchor_tok = bonus_tok;
    }

    auto t_end = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_dec_start).count();
    stats.generated_tokens = emitted;
    if (stats.finish_reason.empty()) stats.finish_reason = "length";
    return stats;
}

// ============================================================================
// Fine-Grained Per-Operator GPU Timing + Paper 2 Cross-Quad Cancellation Audit
// ============================================================================
void Ernie55Engine::profile_hotpath(const std::vector<int32_t>& prompt_tokens) {
    reset_cache();
    const int P = static_cast<int>(prompt_tokens.size());
    constexpr int kChunk = 2 * kPrefillMicrobatch;
    for (int off = 0; off < P; off += kChunk) {
        int cnt = std::min(kChunk, P - off);
        run_prefill_chunk(prompt_tokens, off, cnt, (off + cnt == P));
    }
    prefix_cache_.tokens = prompt_tokens;
    prefix_cache_.draft_committed_len = P;

    // 1. Macro CUDA-Graph timing breakdown (median of 10 runs at ctx = P)
    std::printf("\n=== 1. MACRO GRAPH / PHASE TIMING (ctx=%d, M=8 verify + M=7 draft) ===\n", P);
    auto time_phase = [&](const char* name, int iters, auto fn) -> double {
        std::vector<double> ms_list;
        ms_list.reserve(iters);
        for (int it = -2; it < iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (it >= 0) ms_list.push_back(ms);
        }
        std::sort(ms_list.begin(), ms_list.end());
        double med = ms_list[ms_list.size() / 2];
        double mn  = ms_list.front();
        double mx  = ms_list.back();
        std::printf("  %-30s median=%7.3f ms  (min=%6.3f, max=%6.3f)\n", name, med, mn, mx);
        return med;
    };

    // Prepare dummy inputs at cur_pos = P
    rt_.run_all([&](int rank) {
        auto& g = rt_.gpu(rank);
        auto& sc = scratch_[rank];
        auto& m = sc.mb[0];
        for (int i = 0; i < kDsparkVerifyWidth; ++i) {
            sc.h_tokens[i] = (i == 0) ? 3646 : (1000 + i);
            sc.h_pos[i] = P + i;
        }
        int32_t ctx_len = P;
        int32_t anchor = 3646;
        float inv_t = 1.0f;
        uint64_t seed = 12345ULL;
        CHECK_CUDA(cudaMemcpyAsync(m.token_ids, sc.h_tokens, kDsparkVerifyWidth * 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(m.positions, sc.h_pos, kDsparkVerifyWidth * 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(sc.draft_ctx_len, &ctx_len, 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(sc.draft_anchor_tok, &anchor, 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_inv_temp, &inv_t, 4, cudaMemcpyHostToDevice, g.compute_stream));
        int32_t acc3 = 3;
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_rng_seed, &seed, 8, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(sc.samp_sc.d_verify_pack, &acc3, 4, cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
    });

    double t_verify = time_phase("target_verify_fast (M=8)", 10, [&] {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            CHECK_CUDA(cudaGraphLaunch(scratch_[rank].target_verify_graph, g.compute_stream));
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
    });
    double t_verify_bnd = time_phase("target_verify_bnd (M=8)", 10, [&] {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            CHECK_CUDA(cudaGraphLaunch(scratch_[rank].target_verify_graph_bnd, g.compute_stream));
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
    });
    (void)t_verify_bnd;
    double t_draft_g = time_phase("dspark_draft_greedy (M=7)", 10, [&] {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            CHECK_CUDA(cudaGraphLaunch(scratch_[rank].dspark_draft_greedy_graph, g.compute_stream));
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
    });
    double t_draft_s = time_phase("dspark_draft_stoch (M=7)", 10, [&] {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            CHECK_CUDA(cudaGraphLaunch(scratch_[rank].dspark_draft_stochastic_graph, g.compute_stream));
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
    });
    double t_kvinj = time_phase("dspark_kv_inject_graph (M=8)", 10, [&] {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            CHECK_CUDA(cudaGraphLaunch(scratch_[rank].dspark_kv_inject_graph, g.compute_stream));
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
    });
    double t_m1 = time_phase("target_single_graph (M=1)", 10, [&] {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            CHECK_CUDA(cudaGraphLaunch(scratch_[rank].target_single_graph, g.compute_stream));
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
    });
    double t_draft_base = time_phase("dspark_draft_base (eager)", 5, [&] {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            run_dspark_draft_base(rank);
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
    });
    double t_markov = time_phase("dspark_markov_greedy (eager)", 5, [&] {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            run_dspark_markov_greedy(rank);
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
    });
    std::printf("  => Sum (verify + draft_g + kv_inject) = %.3f ms (draft_base=%.3f, markov=%.3f)\n",
                t_verify + t_draft_g + t_kvinj, t_draft_base, t_markov);
    (void)t_draft_s;
    (void)t_m1;

    // 1b. Isolated 5-Pillar Ablation Table (exact graphed ms + M=8 vs Baseline & M=8 vs M=1 logit error!)
    std::printf("\n=== 1B. 5-PILLAR ISOLATED ABLATION (ctx=%d, recaptured CUDA Graphs + logit parity) ===\n", P);
    struct AblCase { int mask; const char* name; };
    AblCase cases[] = {
        {0,  "Baseline (00000)"},
        {1,  "+P1 Fused mHC+P2P"},
        {2,  "+P2 P2P-VHA+InvRoPE"},
        {4,  "+P3 Branch-overlap+"},
        {8,  "+P4 Routed-f32"},
        {16, "+P5 Gated-wo_a"},
        {15, "P1+P2+P3+P4 (no P5)"},
        {31, "ALL P1+P2+P3+P4+P5"},
    };
    const int saved_mask = proto_mask_;
    std::vector<float> base_m8_logits, base_m1_logits;
    for (const auto& ac : cases) {
        proto_mask_ = ac.mask;
        // Recapture verify_fast, verify_bnd, single, draft_greedy for this mask!
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            auto& sc = scratch_[rank];
            cudaStream_t st = g.compute_stream;
            auto cap = [&](cudaGraphExec_t& ex, auto fn) {
                if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
                cudaGraph_t gr = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
                fn();
                CHECK_CUDA(cudaStreamEndCapture(st, &gr));
                CHECK_CUDA(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
                CHECK_CUDA(cudaGraphDestroy(gr));
            };
            cap(sc.target_verify_graph,     [&]{ run_target_forward(rank, kDsparkVerifyWidth, -1, 0, true, false, true, true); });
            rt_.host_barrier();
            cap(sc.target_single_graph,     [&]{ run_target_forward(rank, 1, -1, 0, true, false, false, false); });
            rt_.host_barrier();
            cap(sc.dspark_draft_greedy_graph,[&]{ run_dspark_draft_base(rank); run_dspark_markov_greedy(rank); });
            rt_.host_barrier();
        });
        // Capture row-0 logits for M=8 and M=1 at pos=P (exact same token!)
        auto run_and_get_row0 = [&](bool is_m8) -> std::vector<float> {
            rt_.run_all([&](int rank) {
                auto& g = rt_.gpu(rank);
                auto& sc = scratch_[rank];
                CHECK_CUDA(cudaGraphLaunch(is_m8 ? sc.target_verify_graph : sc.target_single_graph, g.compute_stream));
                CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            });
            std::vector<float> out;
            gather_row_logits_to_host(0, /*from_fp32=*/false, nullptr, out);
            return out;
        };
        std::vector<float> m8_log = run_and_get_row0(true);
        std::vector<float> m1_log = run_and_get_row0(false);
        if (ac.mask == 0) { base_m8_logits = m8_log; base_m1_logits = m1_log; }

        auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
            float mx = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
            return mx;
        };
        int top_m8 = static_cast<int>(std::max_element(m8_log.begin(), m8_log.end()) - m8_log.begin());
        int top_m1 = static_cast<int>(std::max_element(m1_log.begin(), m1_log.end()) - m1_log.begin());

        auto med_ms = [&](auto fn) -> double {
            std::vector<double> v;
            for (int it = -2; it < 8; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                fn();
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (it >= 0) v.push_back(ms);
            }
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        double v8 = med_ms([&]{ rt_.run_all([&](int r){ CHECK_CUDA(cudaGraphLaunch(scratch_[r].target_verify_graph, rt_.gpu(r).compute_stream)); CHECK_CUDA(cudaStreamSynchronize(rt_.gpu(r).compute_stream)); }); });
        double v1 = med_ms([&]{ rt_.run_all([&](int r){ CHECK_CUDA(cudaGraphLaunch(scratch_[r].target_single_graph, rt_.gpu(r).compute_stream)); CHECK_CUDA(cudaStreamSynchronize(rt_.gpu(r).compute_stream)); }); });
        double dg = med_ms([&]{ rt_.run_all([&](int r){ CHECK_CUDA(cudaGraphLaunch(scratch_[r].dspark_draft_greedy_graph, rt_.gpu(r).compute_stream)); CHECK_CUDA(cudaStreamSynchronize(rt_.gpu(r).compute_stream)); }); });
        std::printf("  %-24s | M8=%6.3f ms | M1=%6.3f ms | Draft=%5.3f ms | err(M8,base)=%.4f | err(M8,M1)=%.4f | top=%d/%d\n",
                    ac.name, v8, v1, dg, max_diff(m8_log, base_m8_logits), max_diff(m8_log, m1_log), top_m8, top_m1);
    }
    proto_mask_ = saved_mask;
    if (graphs_captured_) capture_decode_graphs();

    // 2. Fine-grained per-op CUDA-event breakdown on Layer 1 (HCA+MoE) and Layer 7 (MLA+DSA+MoE) at T=8
    std::printf("\n=== 2. PER-OP CUDA EVENT BREAKDOWN (T=8, ctx=%d, avg of 5 runs on Rank 0) ===\n", P);
    constexpr int kOps = 24;
    double hca_us[kOps] = {};
    double mla_us[kOps] = {};
    const char* hca_names[] = {
        "mhc_pre_attn", "wqkv_a", "q_kv_norm_rope", "comp_wkv_gate+store",
        "wq_b", "q_norm_rope", "hca_attn", "vha_proj_u", "AR8(vha_lat 128KB)",
        "vha_apply_v", "inv_rope", "wo_a", "sigmoid_mul", "wo_b", "AR8(sub_out 64KB)",
        "mhc_post_attn", "mhc_pre_ffn", "router+topk", "fc1_sh+split", "AG4(fc1 32KB)",
        "moe_nvfp4", "AR8(routed)+sh_w2+rms", "fc2_q+AR4(sub_out)", "mhc_post_ffn"
    };
    const char* mla_names[] = {
        "mhc_pre_attn", "fused_qkv_a+prep", "dsa_indexer(8-GPU)", "q_b+gate_proj",
        "absorb_q+rope", "mla_sparse_attn", "unabsorb_v", "vha_proj_u", "AR8(vha_lat 64KB)",
        "vha_apply_v", "sigmoid_mul+o_proj", "AR8(sub_out 64KB)", "mhc_post_attn",
        "mhc_pre_ffn", "router+topk", "fc1_sh+split", "AG4(fc1 32KB)", "moe_nvfp4",
        "AR8(routed)+sh_w2+rms", "fc2_q+AR4(sub_out)", "mhc_post_ffn"
    };

    const int kRuns = 5;
    for (int run = -1; run < kRuns; ++run) {
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            auto& mw = weights_[rank];
            auto& kv = kv_[rank];
            auto& sc = scratch_[rank];
            auto& m = sc.mb[0];
            cudaStream_t st = g.compute_stream;
            cublasHandle_t cb = g.cublas;
            constexpr int T = 8;

            cudaEvent_t ev[kOps + 1];
            if (rank == 0) {
                for (int i = 0; i <= kOps; ++i) CHECK_CUDA(cudaEventCreate(&ev[i]));
            }
            auto mark = [&](int idx) { if (rank == 0) CHECK_CUDA(cudaEventRecord(ev[idx], st)); };

            // --- Layer 1 (HCA + MoE) ---
            {
                const int layer_id = 1;
                const auto& ly = mw.layers[layer_id];
                const int hi = hca_layer_index(layer_id);
                const auto& a = ly.hca;
                const int wqb_dim = kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank;
                mark(0);
                mhc_pre_and_norm(m.residual, ly.hc_attn, ly.input_layernorm,
                                 m.x_norm, m.hc_post, m.hc_comb, m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
                mark(1);
                linear_fp16_out_fp16(m.x_norm, a.wqkv_a, m.qkv_a, T, kHcaQLoraRank + kHcaHeadDim, kHiddenSize, cb, st);
                mark(2);
                rmsnorm_strided_fp16_kernel<<<T, 256, 0, st>>>(m.qkv_a, a.q_norm, m.q_a_norm, T, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
                fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs, m.positions, kv.hca[hi].swa_ring, T, kHcaQLoraRank + kHcaHeadDim, kHcaSwaRingSlots - 1, st);
                mark(3);
                linear_fp16_out_fp32(m.x_norm, a.comp_wkv_gate, m.comp_buf, T, 2 * kHcaHeadDim, kHiddenSize, cb, st);
                hca_c128_compress_and_store(m.comp_buf, a.comp_ape, a.comp_norm, mw.rope_hca_cs, m.positions, kv.hca[hi], T, st);
                mark(4);
                linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, T, wqb_dim, kHcaQLoraRank, cb, st);
                mark(5);
                fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, T, wqb_dim, st);
                mark(6);
                hca_attention_forward(m.q_attn, kv.hca[hi], a.attn_sink, m.positions, T, -1, m.attn_o, sc.hca_sc, cb, st);
                mark(7);
                vha_proj_u_fp16(m.attn_o, a.vha_u, m.vha_lat, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
                mark(8);
                dual_quad_allreduce_fp16(rt_, rank, m.vha_lat, static_cast<size_t>(T) * kHcaVhaRank * kHcaHeadDim, 0);
                mark(9);
                vha_apply_v_fp16(m.attn_o, m.vha_lat, a.vha_v, m.attn_o, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
                mark(10);
                inv_rope_hca_inplace(m.attn_o, mw.rope_hca_cs, m.positions, T, kHcaLocalHeads, st);
                mark(11);
                linear_fp16_out_fp16(m.attn_o, a.wo_a, m.o_lora, T, kHcaOLoraRank, kHcaLocalHeads * kHcaHeadDim, cb, st);
                mark(12);
                fused_sigmoid_mul_fp16(m.o_lora, m.wq_b_out + kHcaLocalHeads * kHcaHeadDim, m.o_lora, T, kHcaOLoraRank, wqb_dim, st);
                mark(13);
                linear_fp16_out_fp16(m.o_lora, a.wo_b, m.sub_out, T, kHiddenSize, kHcaOLoraRank, cb, st);
                mark(14);
                dual_quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, 0);
                mark(15);
                mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
                mark(16);
                mhc_pre_and_norm(m.residual, ly.hc_ffn, ly.post_attention_layernorm, m.x_norm, m.hc_post, m.hc_comb, m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
                mark(17);
                const auto& moe = ly.moe;
                linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits, T, 2 * kNumExperts, kHiddenSize, cb, st);
                multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, T, st);
                mark(18);
                linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_sh, T, kMoeQuadLatent + 2 * kMoeQuadShared, kHiddenSize, cb, st);
                split_fc1_and_shared_situ_kernel<<<T, 256, 0, st>>>(m.fc1_sh, m.fc1_local, m.sh_inter, T);
                mark(19);
                quad_allgather_2d_fp16(rt_, rank, m.fc1_local, m.latent, T, kMoeQuadLatent, 0, st);
                mark(20);
                moe_nvfp4_forward(m.latent, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, moe, sc.moe_sc, m.routed, T, st);
                mark(21);
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, st));
                CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_done, 0));
                linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out, T, kHiddenSize, kMoeQuadShared, g.cublas_alt, g.alt_stream, false);
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));
                dual_quad_allreduce_fp16(rt_, rank, m.routed, static_cast<size_t>(T) * kMoeLatentSize, 0);
                rmsnorm_slice_quad_kernel<<<T, 256, 0, st>>>(m.routed, moe.latent_norm, m.fc2_in, T, g.qrank);
                CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
                mark(22);
                linear_fp16_out_fp16(m.fc2_in, moe.fc2_q, m.sub_out, T, kHiddenSize, kMoeQuadLatent, cb, st, true);
                quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, 0, st);
                mark(23);
                mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
                mark(24);
                CHECK_CUDA(cudaStreamSynchronize(st));
                if (rank == 0 && run >= 0) {
                    for (int i = 0; i < 24; ++i) {
                        float ms = 0.0f;
                        CHECK_CUDA(cudaEventElapsedTime(&ms, ev[i], ev[i + 1]));
                        hca_us[i] += ms * 1000.0;
                    }
                }
            }
            rt_.host_barrier();

            // --- Layer 7 (MLA + DSA + MoE) ---
            {
                const int layer_id = 7;
                const auto& ly = mw.layers[layer_id];
                const int mi = mla_layer_index(layer_id);
                const auto& a = ly.mla;
                mark(0);
                mhc_pre_and_norm(m.residual, ly.hc_attn, ly.input_layernorm, m.x_norm, m.hc_post, m.hc_comb, m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
                mark(1);
                linear_fp16_out_fp16(m.x_norm, a.fused_qkv_a, m.qkv_a, T, kMlaQLoraRank + kMlaKvCacheDim, kHiddenSize, cb, st);
                mla_prepare_q_kv_store(m.qkv_a, a.q_a_norm, a.kv_a_norm, mw.rope_mla_cs, m.positions, m.q_a_norm, kv.mla[mi].kv_cache, T, st);
                mark(2);
                dsa_indexer_forward(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs, m.positions, kv.mla[mi], sc.mla_sc, T, -1, 0, cb, st);
                mark(3);
                linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out, T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.gate_proj, m.mla_gate, T, kMlaLocalHeads * kMlaVHeadDim, kMlaQLoraRank, cb, st);
                mark(4);
                mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, cb, st);
                mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, st);
                mark(5);
                mla_sparse_attention_forward(m.q_attn, kv.mla[mi].kv_cache, sc.mla_sc.sel_ids, sc.mla_sc.sel_lens, a.sink, m.attn_o, sc.mla_sc, T, st);
                mark(6);
                mla_unabsorb_v(m.attn_o, a.w_vc, m.o_v_mla, T, kMlaLocalHeads, cb, st);
                mark(7);
                vha_proj_u_fp16(m.o_v_mla, a.vha_u, m.vha_lat, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
                mark(8);
                dual_quad_allreduce_fp16(rt_, rank, m.vha_lat, static_cast<size_t>(T) * kMlaVhaRank * kMlaVHeadDim, 0);
                mark(9);
                vha_apply_v_fp16(m.o_v_mla, m.vha_lat, a.vha_v, m.o_v_mla, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
                mark(10);
                fused_sigmoid_mul_fp16(m.o_v_mla, m.mla_gate, m.o_v_mla, T, kMlaLocalHeads * kMlaVHeadDim, kMlaLocalHeads * kMlaVHeadDim, st);
                linear_fp16_out_fp16(m.o_v_mla, a.o_proj, m.sub_out, T, kHiddenSize, kMlaLocalHeads * kMlaVHeadDim, cb, st);
                mark(11);
                dual_quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, 0);
                mark(12);
                mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
                mark(13);
                mhc_pre_and_norm(m.residual, ly.hc_ffn, ly.post_attention_layernorm, m.x_norm, m.hc_post, m.hc_comb, m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
                mark(14);
                const auto& moe = ly.moe;
                linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits, T, 2 * kNumExperts, kHiddenSize, cb, st);
                multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, T, st);
                mark(15);
                linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_sh, T, kMoeQuadLatent + 2 * kMoeQuadShared, kHiddenSize, cb, st);
                split_fc1_and_shared_situ_kernel<<<T, 256, 0, st>>>(m.fc1_sh, m.fc1_local, m.sh_inter, T);
                mark(16);
                quad_allgather_2d_fp16(rt_, rank, m.fc1_local, m.latent, T, kMoeQuadLatent, 0, st);
                mark(17);
                moe_nvfp4_forward(m.latent, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, moe, sc.moe_sc, m.routed, T, st);
                mark(18);
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, st));
                CHECK_CUDA(cudaStreamWaitEvent(g.alt_stream, g.ev_alt_done, 0));
                linear_fp16_out_fp16(m.sh_inter, moe.shared_w2_q, m.sub_out, T, kHiddenSize, kMoeQuadShared, g.cublas_alt, g.alt_stream, false);
                CHECK_CUDA(cudaEventRecord(g.ev_alt_done, g.alt_stream));
                dual_quad_allreduce_fp16(rt_, rank, m.routed, static_cast<size_t>(T) * kMoeLatentSize, 0);
                rmsnorm_slice_quad_kernel<<<T, 256, 0, st>>>(m.routed, moe.latent_norm, m.fc2_in, T, g.qrank);
                CHECK_CUDA(cudaStreamWaitEvent(st, g.ev_alt_done, 0));
                mark(19);
                linear_fp16_out_fp16(m.fc2_in, moe.fc2_q, m.sub_out, T, kHiddenSize, kMoeQuadLatent, cb, st, true);
                quad_allreduce_fp16(rt_, rank, m.sub_out, static_cast<size_t>(T) * kHiddenSize, 0, st);
                mark(20);
                mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
                mark(21);
                CHECK_CUDA(cudaStreamSynchronize(st));
                if (rank == 0 && run >= 0) {
                    for (int i = 0; i < 21; ++i) {
                        float ms = 0.0f;
                        CHECK_CUDA(cudaEventElapsedTime(&ms, ev[i], ev[i + 1]));
                        mla_us[i] += ms * 1000.0;
                    }
                }
            }
            if (rank == 0) {
                for (int i = 0; i <= kOps; ++i) CHECK_CUDA(cudaEventDestroy(ev[i]));
            }
        });
    }

    double sum_hca = 0.0, sum_mla = 0.0;
    std::printf("  --- HCA Layer 1 (x37 target + x3 draft) ---\n");
    for (int i = 0; i < 24; ++i) {
        double u = hca_us[i] / kRuns;
        sum_hca += u;
        std::printf("    %-24s %7.1f us  (x37 = %6.2f ms)\n", hca_names[i], u, u * 37.0 / 1000.0);
    }
    std::printf("    TOTAL HCA layer          %7.1f us  (x37 = %6.2f ms)\n", sum_hca, sum_hca * 37.0 / 1000.0);
    std::printf("  --- MLA+DSA Layer 7 (x6 target) ---\n");
    for (int i = 0; i < 21; ++i) {
        double u = mla_us[i] / kRuns;
        sum_mla += u;
        std::printf("    %-24s %7.1f us  (x6  = %6.2f ms)\n", mla_names[i], u, u * 6.0 / 1000.0);
    }
    std::printf("    TOTAL MLA layer          %7.1f us  (x6  = %6.2f ms)\n", sum_mla, sum_mla * 6.0 / 1000.0);

    // 3. Paper 2 Live Cross-Quad Cancellation & Dynamic Range Probe (real activations on L1 & L20!)
    std::printf("\n=== 3. PAPER 2 LIVE CROSS-QUAD CANCELLATION & PRECISION AUDIT (T=8) ===\n");
    auto audit_boundary = [&](const char* label, const std::vector<std::vector<float>>& rank_vals) {
        const size_t N = rank_vals[0].size();
        double sum_abs_q = 0.0, sum_abs_tot = 0.0, max_q = 0.0, max_tot = 0.0;
        double sum_sq_err16 = 0.0, sum_sq_tot = 0.0, max_err16 = 0.0;
        double max_cancel = 0.0;
        int cancel_gt4 = 0, cancel_gt16 = 0, active_cnt = 0;
        for (size_t i = 0; i < N; ++i) {
            float q0 = rank_vals[0][i] + rank_vals[1][i] + rank_vals[2][i] + rank_vals[3][i];
            float q1 = rank_vals[4][i] + rank_vals[5][i] + rank_vals[6][i] + rank_vals[7][i];
            float exact = q0 + q1;
            // Simulate current FP16 wire merge: fp16(fp16(q0) + fp16(q1))
            float q0_16 = __half2float(__float2half_rn(q0));
            float q1_16 = __half2float(__float2half_rn(q1));
            float m16 = __half2float(__float2half_rn(q0_16 + q1_16));
            float e16 = std::fabs(m16 - exact);
            max_err16 = std::max(max_err16, double(e16));
            sum_sq_err16 += double(e16) * e16;
            sum_sq_tot += double(exact) * exact;

            double aq = std::fabs(q0) + std::fabs(q1);
            double at = std::fabs(exact);
            sum_abs_q += aq;
            sum_abs_tot += at;
            max_q = std::max(max_q, std::max(double(std::fabs(q0)), double(std::fabs(q1))));
            max_tot = std::max(max_tot, at);
            if (aq > 1e-2) {
                ++active_cnt;
                double cr = aq / std::max(at, 1e-4);
                if (cr > max_cancel) max_cancel = cr;
                if (cr > 4.0) ++cancel_gt4;
                if (cr > 16.0) ++cancel_gt16;
            }
        }
        double mean_cr = sum_abs_q / std::max(sum_abs_tot, 1e-12);
        double rel_rmse16 = std::sqrt(sum_sq_err16 / std::max(sum_sq_tot, 1e-12));
        std::printf("  %-22s | N=%5zu | maxQ=%7.3f maxSum=%7.3f | mean_cancel=%5.2fx (>4x:%4.1f%%, >16x:%4.1f%%) | fp16_rel_rmse=%.2e max_err=%.2e\n",
                    label, N, max_q, max_tot, mean_cr,
                    100.0 * cancel_gt4 / std::max(active_cnt, 1),
                    100.0 * cancel_gt16 / std::max(active_cnt, 1),
                    rel_rmse16, max_err16);
    };

    // Run real forward from Layer 0..20 and capture pre-AR8 partials at Layers 1, 7, 20!
    std::vector<std::vector<float>> cap_vha(kWorldSize), cap_sub(kWorldSize), cap_routed(kWorldSize);
    int sample_layers[] = {1, 7, 20};
    for (int target_l : sample_layers) {
        // Re-run cleanly from embed up to target_l
        rt_.run_all([&](int rank) {
            auto& g = rt_.gpu(rank);
            auto& mw = weights_[rank];
            auto& sc = scratch_[rank];
            auto& m = sc.mb[0];
            embed_tokens_expand_hc(rt_, rank, m.token_ids, 8, mw.embed_tokens, m.residual, m.tmp_embed, 0);
            for (int l = 0; l < target_l; ++l) {
                run_target_layer(rank, l, 8, -1, 0, false, /*skip_pre_mhc=*/(l > 0), /*defer_comp=*/false);
            }
            // Now inside target_l, stop BEFORE each AR8 to dump per-rank partials!
            const auto& ly = mw.layers[target_l];
            auto& kv = kv_[rank];
            cudaStream_t st = g.compute_stream;
            cublasHandle_t cb = g.cublas;
            constexpr int T = 8;

            mhc_pre_and_norm(m.residual, ly.hc_attn, ly.input_layernorm, m.x_norm, m.hc_post, m.hc_comb, m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
            if (!ly.is_mla) {
                const int hi = hca_layer_index(target_l);
                const auto& a = ly.hca;
                const int wqb_dim = kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank;
                linear_fp16_out_fp16(m.x_norm, a.wqkv_a, m.qkv_a, T, kHcaQLoraRank + kHcaHeadDim, kHiddenSize, cb, st);
                rmsnorm_strided_fp16_kernel<<<T, 256, 0, st>>>(m.qkv_a, a.q_norm, m.q_a_norm, T, kHcaQLoraRank, kHcaQLoraRank + kHcaHeadDim, kRmsNormEps);
                fused_kv_norm_rope_store_hca(m.qkv_a + kHcaQLoraRank, a.kv_norm, mw.rope_hca_cs, m.positions, kv.hca[hi].swa_ring, T, kHcaQLoraRank + kHcaHeadDim, kHcaSwaRingSlots - 1, st);
                linear_fp16_out_fp16(m.q_a_norm, a.wq_b, m.wq_b_out, T, wqb_dim, kHcaQLoraRank, cb, st);
                fused_q_norm_rope_hca(m.wq_b_out, m.q_attn, mw.rope_hca_cs, m.positions, T, wqb_dim, st);
                hca_attention_forward(m.q_attn, kv.hca[hi], a.attn_sink, m.positions, T, -1, m.attn_o, sc.hca_sc, cb, st);
                vha_proj_u_fp16(m.attn_o, a.vha_u, m.vha_lat, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
                CHECK_CUDA(cudaStreamSynchronize(st));
                size_t nv = static_cast<size_t>(T) * kHcaVhaRank * kHcaHeadDim;
                std::vector<__half> tmp(nv);
                CHECK_CUDA(cudaMemcpy(tmp.data(), m.vha_lat, nv * 2, cudaMemcpyDeviceToHost));
                cap_vha[rank].resize(nv);
                for (size_t i = 0; i < nv; ++i) cap_vha[rank][i] = __half2float(tmp[i]);

                dual_quad_allreduce_fp16(rt_, rank, m.vha_lat, nv, 0);
                vha_apply_v_fp16(m.attn_o, m.vha_lat, a.vha_v, m.attn_o, T, kHcaLocalHeads, rank, kHcaHeadDim, st);
                inv_rope_hca_inplace(m.attn_o, mw.rope_hca_cs, m.positions, T, kHcaLocalHeads, st);
                linear_fp16_out_fp16(m.attn_o, a.wo_a, m.o_lora, T, kHcaOLoraRank, kHcaLocalHeads * kHcaHeadDim, cb, st);
                fused_sigmoid_mul_fp16(m.o_lora, m.wq_b_out + kHcaLocalHeads * kHcaHeadDim, m.o_lora, T, kHcaOLoraRank, wqb_dim, st);
                linear_fp16_out_fp16(m.o_lora, a.wo_b, m.sub_out, T, kHiddenSize, kHcaOLoraRank, cb, st);
                CHECK_CUDA(cudaStreamSynchronize(st));
                size_t ns = static_cast<size_t>(T) * kHiddenSize;
                tmp.resize(ns);
                CHECK_CUDA(cudaMemcpy(tmp.data(), m.sub_out, ns * 2, cudaMemcpyDeviceToHost));
                cap_sub[rank].resize(ns);
                for (size_t i = 0; i < ns; ++i) cap_sub[rank][i] = __half2float(tmp[i]);
                dual_quad_allreduce_fp16(rt_, rank, m.sub_out, ns, 0);
            } else {
                const int mi = mla_layer_index(target_l);
                const auto& a = ly.mla;
                linear_fp16_out_fp16(m.x_norm, a.fused_qkv_a, m.qkv_a, T, kMlaQLoraRank + kMlaKvCacheDim, kHiddenSize, cb, st);
                mla_prepare_q_kv_store(m.qkv_a, a.q_a_norm, a.kv_a_norm, mw.rope_mla_cs, m.positions, m.q_a_norm, kv.mla[mi].kv_cache, T, st);
                dsa_indexer_forward(rt_, rank, m.x_norm, m.q_a_norm, a, mw.rope_idx_cs, m.positions, kv.mla[mi], sc.mla_sc, T, -1, 0, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.q_b, m.wq_b_out, T, kMlaLocalHeads * kMlaQkHeadDim, kMlaQLoraRank, cb, st);
                linear_fp16_out_fp16(m.q_a_norm, a.gate_proj, m.mla_gate, T, kMlaLocalHeads * kMlaVHeadDim, kMlaQLoraRank, cb, st);
                mla_absorb_q_nope(m.wq_b_out, a.w_kc, m.q_attn, T, kMlaLocalHeads, cb, st);
                mla_q_pe_rope_store(m.wq_b_out, mw.rope_mla_cs, m.positions, m.q_attn, T, kMlaLocalHeads, st);
                mla_sparse_attention_forward(m.q_attn, kv.mla[mi].kv_cache, sc.mla_sc.sel_ids, sc.mla_sc.sel_lens, a.sink, m.attn_o, sc.mla_sc, T, st);
                mla_unabsorb_v(m.attn_o, a.w_vc, m.o_v_mla, T, kMlaLocalHeads, cb, st);
                vha_proj_u_fp16(m.o_v_mla, a.vha_u, m.vha_lat, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
                CHECK_CUDA(cudaStreamSynchronize(st));
                size_t nv = static_cast<size_t>(T) * kMlaVhaRank * kMlaVHeadDim;
                std::vector<__half> tmp(nv);
                CHECK_CUDA(cudaMemcpy(tmp.data(), m.vha_lat, nv * 2, cudaMemcpyDeviceToHost));
                cap_vha[rank].resize(nv);
                for (size_t i = 0; i < nv; ++i) cap_vha[rank][i] = __half2float(tmp[i]);

                dual_quad_allreduce_fp16(rt_, rank, m.vha_lat, nv, 0);
                vha_apply_v_fp16(m.o_v_mla, m.vha_lat, a.vha_v, m.o_v_mla, T, kMlaLocalHeads, rank, kMlaVHeadDim, st);
                fused_sigmoid_mul_fp16(m.o_v_mla, m.mla_gate, m.o_v_mla, T, kMlaLocalHeads * kMlaVHeadDim, kMlaLocalHeads * kMlaVHeadDim, st);
                linear_fp16_out_fp16(m.o_v_mla, a.o_proj, m.sub_out, T, kHiddenSize, kMlaLocalHeads * kMlaVHeadDim, cb, st);
                CHECK_CUDA(cudaStreamSynchronize(st));
                size_t ns = static_cast<size_t>(T) * kHiddenSize;
                tmp.resize(ns);
                CHECK_CUDA(cudaMemcpy(tmp.data(), m.sub_out, ns * 2, cudaMemcpyDeviceToHost));
                cap_sub[rank].resize(ns);
                for (size_t i = 0; i < ns; ++i) cap_sub[rank][i] = __half2float(tmp[i]);
                dual_quad_allreduce_fp16(rt_, rank, m.sub_out, ns, 0);
            }
            mhc_post(m.sub_out, m.residual, m.hc_post, m.hc_comb, m.residual, T, st);
            mhc_pre_and_norm(m.residual, ly.hc_ffn, ly.post_attention_layernorm, m.x_norm, m.hc_post, m.hc_comb, m.hc_mix, m.hc_sq, m.hc_part, T, cb, st);
            const auto& moe = ly.moe;
            linear_fp16_out_fp32(m.x_norm, moe.gate_weight, sc.moe_sc.router_logits, T, 2 * kNumExperts, kHiddenSize, cb, st);
            multi_router_topk(sc.moe_sc.router_logits, moe.e_score_bias, moe.per_expert_scale, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, T, st);
            linear_fp16_out_fp16(m.x_norm, moe.fc1_shared_w13, m.fc1_sh, T, kMoeQuadLatent + 2 * kMoeQuadShared, kHiddenSize, cb, st);
            split_fc1_and_shared_situ_kernel<<<T, 256, 0, st>>>(m.fc1_sh, m.fc1_local, m.sh_inter, T);
            quad_allgather_2d_fp16(rt_, rank, m.fc1_local, m.latent, T, kMoeQuadLatent, 0, st);
            moe_nvfp4_forward(m.latent, sc.moe_sc.topk_weights, sc.moe_sc.topk_ids, moe, sc.moe_sc, m.routed, T, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            size_t nr = static_cast<size_t>(T) * kMoeLatentSize;
            cap_routed[rank].resize(nr);
            CHECK_CUDA(cudaMemcpy(cap_routed[rank].data(), sc.moe_sc.routed_f32, nr * 4, cudaMemcpyDeviceToHost));
        });
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "L%d vha_lat", target_l);    audit_boundary(lbl, cap_vha);
        std::snprintf(lbl, sizeof(lbl), "L%d attn sub_out", target_l); audit_boundary(lbl, cap_sub);
        std::snprintf(lbl, sizeof(lbl), "L%d moe routed(f32)", target_l); audit_boundary(lbl, cap_routed);
    }
    reset_cache();
}

} // namespace ernie55
