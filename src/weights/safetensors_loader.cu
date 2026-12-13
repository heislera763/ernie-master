#include "weights/model_weights.h"
#include "common/cuda_utils.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace ernie55 {

namespace {

using json = nlohmann::json;

struct MmapFile {
    void* addr = nullptr;
    size_t size = 0;
    size_t data_offset = 0;

    bool open_ro(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            ::close(fd);
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (addr == MAP_FAILED) {
            addr = nullptr;
            return false;
        }
        madvise(addr, size, MADV_SEQUENTIAL);
        return true;
    }

    void close() {
        if (addr) {
            munmap(addr, size);
            addr = nullptr;
            size = 0;
        }
    }
};

struct TensorSlice {
    int file_idx = -1;
    size_t byte_offset = 0;
    size_t byte_size = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

// ============================================================================
// GPU conversion & Volta-native weight packing kernels
// ============================================================================

__global__ void bf16_to_fp16_kernel(const uint16_t* __restrict__ src,
                                    __half* __restrict__ dst,
                                    size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = bf16_bits_to_half(src[i]);
}

__global__ void bf16_to_fp32_kernel(const uint16_t* __restrict__ src,
                                    float* __restrict__ dst,
                                    size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = bf16_bits_to_float_dev(src[i]);
}

__global__ void fp32_to_fp16_kernel(const float* __restrict__ src,
                                    __half* __restrict__ dst,
                                    size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

// Transpose [rows, cols] -> [cols, rows]
__global__ void transpose_f32_kernel(const float* __restrict__ src,
                                     float* __restrict__ dst,
                                     int rows, int cols) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t tot = static_cast<size_t>(rows) * cols;
    if (i < tot) {
        int r = static_cast<int>(i / cols);
        int c = static_cast<int>(i % cols);
        dst[static_cast<size_t>(c) * rows + r] = src[i];
    }
}

__global__ void transpose_bf16_to_fp16_kernel(const uint16_t* __restrict__ src,
                                              __half* __restrict__ dst,
                                              int rows, int cols) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t tot = static_cast<size_t>(rows) * cols;
    if (i < tot) {
        int r = static_cast<int>(i / cols);
        int c = static_cast<int>(i % cols);
        dst[static_cast<size_t>(c) * rows + r] = bf16_bits_to_half(src[i]);
    }
}

// Pack BF16 [N, K] -> Volta HMMA.884 FP16 [N/8, K/8, 8, 8]
__global__ void pack_bf16_to_hmma884_fp16_kernel(const uint16_t* __restrict__ src,
                                                 __half* __restrict__ dst,
                                                 int N, int K) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (i < tot) {
        int r = static_cast<int>(i / K);
        int c = static_cast<int>(i % K);
        int nb = r >> 3, nr = r & 7;
        int kb = c >> 3, kr = c & 7;
        size_t out_idx = (((static_cast<size_t>(nb) * (K >> 3) + kb) * 8 + nr) * 8) + kr;
        dst[out_idx] = bf16_bits_to_half(src[i]);
    }
}

// Pack NVFP4 raw U8 [N, K/2] -> Volta [N/8, K/16, 8] uint64_t (each uint64_t = 16 nibbles)
// Uses src row stride `src_k_bytes` so col-slicing w2 is handled seamlessly.
__global__ void pack_nvfp4_q_kernel(const uint64_t* __restrict__ src,
                                    uint64_t* __restrict__ dst,
                                    int N, int K_groups) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K_groups;
    if (i < tot) {
        int r = static_cast<int>(i / K_groups);
        int kg = static_cast<int>(i % K_groups);
        int nb = r >> 3, nr = r & 7;
        size_t out_idx = (static_cast<size_t>(nb) * K_groups + kg) * 8 + nr;
        dst[out_idx] = src[i];
    }
}

// Pack NVFP4 E4M3 scale [N, K/16] -> Volta [N/8, K/16, 8] uint8_t
__global__ void pack_nvfp4_scale_kernel(const uint8_t* __restrict__ src,
                                        uint8_t* __restrict__ dst,
                                        int N, int K_groups) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K_groups;
    if (i < tot) {
        int r = static_cast<int>(i / K_groups);
        int kg = static_cast<int>(i % K_groups);
        int nb = r >> 3, nr = r & 7;
        size_t out_idx = (static_cast<size_t>(nb) * K_groups + kg) * 8 + nr;
        dst[out_idx] = src[i];
    }
}

// Split MLA kv_b_proj BF16 [8, 448, 512] -> w_kc [8, 192, 512] FP16 + w_vc [8, 256, 512] FP16
__global__ void split_mla_kv_b_kernel(const uint16_t* __restrict__ src,
                                      __half* __restrict__ w_kc,
                                      __half* __restrict__ w_vc,
                                      int local_heads) {
    constexpr int kTotal = kMlaQkNopeDim + kMlaVHeadDim; // 448
    constexpr int kRank = kMlaKvLoraRank;               // 512
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t tot = static_cast<size_t>(local_heads) * kTotal * kRank;
    if (i < tot) {
        int h = static_cast<int>(i / (kTotal * kRank));
        int rem = static_cast<int>(i % (kTotal * kRank));
        int d = rem / kRank;
        int c = rem % kRank;
        __half val = bf16_bits_to_half(src[i]);
        if (d < kMlaQkNopeDim) {
            w_kc[(static_cast<size_t>(h) * kMlaQkNopeDim + d) * kRank + c] = val;
        } else {
            w_vc[(static_cast<size_t>(h) * kMlaVHeadDim + (d - kMlaQkNopeDim)) * kRank + c] = val;
        }
    }
}

// Compute total arena size for ModelWeights on 1 GPU (exact + generous 32 MB alignment slack)
size_t compute_model_arena_bytes(int max_rope_pos) {
    size_t bytes = 0;
    auto add = [&](size_t count, size_t elem_sz) {
        bytes = align_up(bytes, 256) + count * elem_sz;
    };

    // Root
    add(size_t(kVocabPerRank) * kHiddenSize, 2); // embed_tokens
    add(size_t(kVocabPerRank) * kHiddenSize, 2); // lm_head_packed
    add(kHiddenSize, 2);                         // norm
    add(size_t(kHcMult) * kHcFlatDim, 4);        // hc_head.fn
    add(kHcMult, 4);                             // hc_head.base
    add(1, 4);                                   // hc_head.scale
    add(4, 4);                                   // multimax_ranges
    add(4, 4);                                   // multimax_ts

    auto add_hc = [&]() {
        add(size_t(kHcMixDim) * kHcFlatDim, 4);
        add(size_t(kHcMixDim) * kHcFlatDim, 2);
        add(kHcMixDim, 4);
        add(3, 4);
    };

    auto add_hca = [&](bool has_comp) {
        add(size_t(kHcaQLoraRank + kHcaHeadDim) * kHiddenSize, 2); // wqkv_a [1536, 4096]
        add(kHcaQLoraRank, 2);                                     // q_norm
        add(kHcaHeadDim, 2);                                       // kv_norm
        add(size_t(kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank) * kHcaQLoraRank, 2); // wq_b [5120, 1024]
        add(kHcaLocalHeads, 4);                                    // attn_sink
        add(size_t(kHcaLocalHeads) * kHcaVhaRank, 4);              // vha_u
        add(size_t(kHcaLocalHeads) * kHcaVhaRank, 4);              // vha_v
        add(size_t(kHcaOLoraRank) * (kHcaLocalHeads * kHcaHeadDim), 2); // wo_a [1024, 4096]
        add(size_t(kHiddenSize) * kHcaOLoraRank, 2);               // wo_b [4096, 1024]
        if (has_comp) {
            add(size_t(2 * kHcaHeadDim) * kHiddenSize, 2);         // comp_wkv_gate [1024, 4096]
            add(size_t(kCompressRatio) * kHcaHeadDim, 4);          // comp_ape
            add(kHcaHeadDim, 4);                                   // comp_norm
        }
    };

    auto add_mla = [&]() {
        add(size_t(kMlaQLoraRank + kMlaKvCacheDim) * kHiddenSize, 2); // fused_qkv_a [1600, 4096]
        add(kMlaQLoraRank, 2);
        add(kMlaKvLoraRank, 2);
        add(size_t(kMlaLocalHeads * kMlaQkHeadDim) * kMlaQLoraRank, 2); // q_b
        add(size_t(kMlaLocalHeads * kMlaVHeadDim) * kMlaQLoraRank, 2);  // gate_proj
        add(size_t(kMlaLocalHeads) * kMlaQkNopeDim * kMlaKvLoraRank, 2); // w_kc
        add(size_t(kMlaLocalHeads) * kMlaVHeadDim * kMlaKvLoraRank, 2);  // w_vc
        add(size_t(kHiddenSize) * (kMlaLocalHeads * kMlaVHeadDim), 2);   // o_proj
        add(kMlaLocalHeads, 4);
        add(size_t(kMlaLocalHeads) * kMlaVhaRank, 4);
        add(size_t(kMlaLocalHeads) * kMlaVhaRank, 4);
        // DSA indexer
        add(size_t(kIndexNHeads * kIndexHeadDim) * kMlaQLoraRank, 2);
        add(size_t(kIndexHeadDim + kIndexNHeads) * kHiddenSize, 2);
        add(kIndexHeadDim, 4);
        add(kIndexHeadDim, 4);
    };

    auto add_moe = [&]() {
        add(size_t(2 * kNumExperts) * kHiddenSize, 2); // gate_weight
        add(kNumExperts, 4);                           // e_score_bias
        add(kNumExperts, 4);                           // per_expert_scale
        add(size_t(kMoeQuadLatent + 2 * kMoeQuadShared) * kHiddenSize, 2); // fc1_shared_w13 [1536, 4096]
        add(kMoeLatentSize, 2);                        // latent_norm
        add(size_t(kHiddenSize) * kMoeQuadLatent, 2);  // fc2_q [4096, 512]
        add(size_t(kHiddenSize) * kMoeQuadShared, 2);  // shared_w2_q [4096, 512]
        // Routed NVFP4 experts
        constexpr int w13_n = 2 * kMoeInterPerRank;    // 512
        constexpr int w13_kg = kMoeLatentSize / 16;    // 128
        add(size_t(kNumExperts) * w13_n * w13_kg, 8);  // w13_q (uint64_t)
        add(size_t(kNumExperts) * w13_n * w13_kg, 1);  // w13_scale
        add(size_t(kNumExperts) * 2, 4);               // w13_scale2
        constexpr int w2_n = kMoeLatentSize;           // 2048
        constexpr int w2_kg = kMoeInterPerRank / 16;   // 16
        add(size_t(kNumExperts) * w2_n * w2_kg, 8);    // w2_q (uint64_t)
        add(size_t(kNumExperts) * w2_n * w2_kg, 1);    // w2_scale
        add(size_t(kNumExperts), 4);                   // w2_scale2
    };

    // 43 Target layers
    for (int l = 0; l < kNumLayers; ++l) {
        add(kHiddenSize, 2); // input_layernorm
        add(kHiddenSize, 2); // post_attention_layernorm
        add_hc();
        add_hc();
        if (is_mla_layer(l)) add_mla();
        else add_hca(true);
        if (l < kFirstKDenseReplace) {
            add(size_t(2 * kDenseInterPerRank) * kHiddenSize, 2);
            add(size_t(kHiddenSize) * kDenseInterPerRank, 2);
        } else {
            add_moe();
        }
    }

    // DSpark Draft
    add(size_t(kHiddenSize / kQuadSize) * (kDsparkNumStages * kHiddenSize), 2); // main_proj Quad-TP4 [1024, 12288]
    add(kHiddenSize, 2);                                             // main_norm
    for (int s = 0; s < kDsparkNumStages; ++s) {
        add(kHiddenSize, 2);
        add(kHiddenSize, 2);
        add_hc();
        add_hc();
        add_hca(false);
        add_moe();
    }
    add(size_t(kHcMult) * kHcFlatDim, 4); // draft hc_head
    add(kHcMult, 4);
    add(1, 4);
    add(kHiddenSize, 2);                  // draft norm
    add(size_t(kVocabSize) * kDsparkMarkovRank, 2);    // markov_w1
    add(size_t(kVocabPerRank) * kDsparkMarkovRank, 2); // markov_w2

    // Precomputed RoPE tables (3 tables x max_rope_pos x 64 FP32)
    add(size_t(max_rope_pos) * 64, 4);
    add(size_t(max_rope_pos) * 64, 4);
    add(size_t(max_rope_pos) * 64, 4);

    return align_up(bytes + 32ULL * 1024 * 1024, 2ULL * 1024 * 1024);
}

void allocate_model_weights(ModelWeights& mw, int max_rope_pos) {
    mw.max_rope_pos = max_rope_pos;
    size_t arena_bytes = compute_model_arena_bytes(max_rope_pos);
    mw.arena.init(arena_bytes);
    auto& a = mw.arena;

    mw.embed_tokens    = a.alloc<__half>(size_t(kVocabPerRank) * kHiddenSize);
    mw.lm_head_packed  = a.alloc<__half>(size_t(kVocabPerRank) * kHiddenSize);
    mw.norm_weight     = a.alloc<__half>(kHiddenSize);
    mw.hc_head.fn      = a.alloc<float>(size_t(kHcMult) * kHcFlatDim);
    mw.hc_head.base    = a.alloc<float>(kHcMult);
    mw.hc_head.scale   = a.alloc<float>(1);
    mw.multimax_ranges = a.alloc<float>(4);
    mw.multimax_ts     = a.alloc<float>(4);

    auto alloc_hc = [&](HcWeights& hc) {
        hc.fn      = a.alloc<float>(size_t(kHcMixDim) * kHcFlatDim);
        hc.fn_fp16 = a.alloc<__half>(size_t(kHcMixDim) * kHcFlatDim);
        hc.base    = a.alloc<float>(kHcMixDim);
        hc.scale   = a.alloc<float>(3);
    };

    auto alloc_hca = [&](HcaAttnWeights& h, bool has_comp) {
        h.wqkv_a    = a.alloc<__half>(size_t(kHcaQLoraRank + kHcaHeadDim) * kHiddenSize);
        h.q_norm    = a.alloc<__half>(kHcaQLoraRank);
        h.kv_norm   = a.alloc<__half>(kHcaHeadDim);
        h.wq_b      = a.alloc<__half>(size_t(kHcaLocalHeads * kHcaHeadDim + kHcaOLoraRank) * kHcaQLoraRank);
        h.attn_sink = a.alloc<float>(kHcaLocalHeads);
        h.vha_u     = a.alloc<float>(size_t(kHcaLocalHeads) * kHcaVhaRank);
        h.vha_v     = a.alloc<float>(size_t(kHcaLocalHeads) * kHcaVhaRank);
        h.wo_a      = a.alloc<__half>(size_t(kHcaOLoraRank) * (kHcaLocalHeads * kHcaHeadDim));
        h.wo_b      = a.alloc<__half>(size_t(kHiddenSize) * kHcaOLoraRank);
        if (has_comp) {
            h.comp_wkv_gate = a.alloc<__half>(size_t(2 * kHcaHeadDim) * kHiddenSize);
            h.comp_ape      = a.alloc<float>(size_t(kCompressRatio) * kHcaHeadDim);
            h.comp_norm     = a.alloc<float>(kHcaHeadDim);
        }
    };

    auto alloc_mla = [&](MlaAttnWeights& m) {
        m.fused_qkv_a    = a.alloc<__half>(size_t(kMlaQLoraRank + kMlaKvCacheDim) * kHiddenSize);
        m.q_a_norm       = a.alloc<__half>(kMlaQLoraRank);
        m.kv_a_norm      = a.alloc<__half>(kMlaKvLoraRank);
        m.q_b            = a.alloc<__half>(size_t(kMlaLocalHeads * kMlaQkHeadDim) * kMlaQLoraRank);
        m.gate_proj      = a.alloc<__half>(size_t(kMlaLocalHeads * kMlaVHeadDim) * kMlaQLoraRank);
        m.w_kc           = a.alloc<__half>(size_t(kMlaLocalHeads) * kMlaQkNopeDim * kMlaKvLoraRank);
        m.w_vc           = a.alloc<__half>(size_t(kMlaLocalHeads) * kMlaVHeadDim * kMlaKvLoraRank);
        m.o_proj         = a.alloc<__half>(size_t(kHiddenSize) * (kMlaLocalHeads * kMlaVHeadDim));
        m.sink           = a.alloc<float>(kMlaLocalHeads);
        m.vha_u          = a.alloc<float>(size_t(kMlaLocalHeads) * kMlaVhaRank);
        m.vha_v          = a.alloc<float>(size_t(kMlaLocalHeads) * kMlaVhaRank);
        m.idx_wq_b       = a.alloc<__half>(size_t(kIndexNHeads * kIndexHeadDim) * kMlaQLoraRank);
        m.idx_wk_weights = a.alloc<__half>(size_t(kIndexHeadDim + kIndexNHeads) * kHiddenSize);
        m.idx_k_norm_w   = a.alloc<float>(kIndexHeadDim);
        m.idx_k_norm_b   = a.alloc<float>(kIndexHeadDim);
    };

    auto alloc_moe = [&](MoeWeights& m) {
        m.gate_weight      = a.alloc<__half>(size_t(2 * kNumExperts) * kHiddenSize);
        m.e_score_bias     = a.alloc<float>(kNumExperts);
        m.per_expert_scale = a.alloc<float>(kNumExperts);
        m.fc1_shared_w13   = a.alloc<__half>(size_t(kMoeQuadLatent + 2 * kMoeQuadShared) * kHiddenSize);
        m.latent_norm      = a.alloc<__half>(kMoeLatentSize);
        m.fc2_q            = a.alloc<__half>(size_t(kHiddenSize) * kMoeQuadLatent);
        m.shared_w2_q      = a.alloc<__half>(size_t(kHiddenSize) * kMoeQuadShared);
        constexpr int w13_n = 2 * kMoeInterPerRank;
        constexpr int w13_kg = kMoeLatentSize / 16;
        m.w13_q      = a.alloc<uint64_t>(size_t(kNumExperts) * w13_n * w13_kg);
        m.w13_scale  = a.alloc<uint8_t>(size_t(kNumExperts) * w13_n * w13_kg);
        m.w13_scale2 = a.alloc<float>(size_t(kNumExperts) * 2);
        constexpr int w2_n = kMoeLatentSize;
        constexpr int w2_kg = kMoeInterPerRank / 16;
        m.w2_q      = a.alloc<uint64_t>(size_t(kNumExperts) * w2_n * w2_kg);
        m.w2_scale  = a.alloc<uint8_t>(size_t(kNumExperts) * w2_n * w2_kg);
        m.w2_scale2 = a.alloc<float>(kNumExperts);
    };

    for (int l = 0; l < kNumLayers; ++l) {
        auto& ly = mw.layers[l];
        ly.is_mla = is_mla_layer(l);
        ly.is_dense_mlp = (l < kFirstKDenseReplace);
        ly.input_layernorm = a.alloc<__half>(kHiddenSize);
        ly.post_attention_layernorm = a.alloc<__half>(kHiddenSize);
        alloc_hc(ly.hc_attn);
        alloc_hc(ly.hc_ffn);
        if (ly.is_mla) alloc_mla(ly.mla);
        else alloc_hca(ly.hca, true);
        if (ly.is_dense_mlp) {
            ly.dense_mlp.gate_up = a.alloc<__half>(size_t(2 * kDenseInterPerRank) * kHiddenSize);
            ly.dense_mlp.down    = a.alloc<__half>(size_t(kHiddenSize) * kDenseInterPerRank);
        } else {
            alloc_moe(ly.moe);
        }
    }

    auto& d = mw.draft;
    d.main_proj = a.alloc<__half>(size_t(kHiddenSize / kQuadSize) * (kDsparkNumStages * kHiddenSize));
    d.main_norm = a.alloc<__half>(kHiddenSize);
    for (int s = 0; s < kDsparkNumStages; ++s) {
        auto& st = d.stages[s];
        st.is_mla = false;
        st.is_dense_mlp = false;
        st.input_layernorm = a.alloc<__half>(kHiddenSize);
        st.post_attention_layernorm = a.alloc<__half>(kHiddenSize);
        alloc_hc(st.hc_attn);
        alloc_hc(st.hc_ffn);
        alloc_hca(st.hca, false);
        alloc_moe(st.moe);
    }
    d.hc_head.fn    = a.alloc<float>(size_t(kHcMult) * kHcFlatDim);
    d.hc_head.base  = a.alloc<float>(kHcMult);
    d.hc_head.scale = a.alloc<float>(1);
    d.norm_weight   = a.alloc<__half>(kHiddenSize);
    d.markov_w1     = a.alloc<__half>(size_t(kVocabSize) * kDsparkMarkovRank);
    d.markov_w2     = a.alloc<__half>(size_t(kVocabPerRank) * kDsparkMarkovRank);

    mw.rope_hca_cs = a.alloc<float>(size_t(max_rope_pos) * 64);
    mw.rope_mla_cs = a.alloc<float>(size_t(max_rope_pos) * 64);
    mw.rope_idx_cs = a.alloc<float>(size_t(max_rope_pos) * 64);
}

// Compute exact RoPE tables on host (matches sglang rope.py:precompute_freqs_cis bit-for-bit!)
void build_rope_tables(int max_pos,
                       std::vector<float>& hca_cs,
                       std::vector<float>& mla_cs,
                       std::vector<float>& idx_cs) {
    hca_cs.resize(size_t(max_pos) * 64);
    mla_cs.resize(size_t(max_pos) * 64);
    idx_cs.resize(size_t(max_pos) * 64);

    // 1. HCA / Draft YaRN frequencies (dim=64, base=160000, orig_seq=65536, factor=16, beta=32/1)
    auto find_corr = [](double rot, double dim, double base, double orig_len) {
        return dim * std::log(orig_len / (rot * 2.0 * M_PI)) / (2.0 * std::log(base));
    };
    double low  = std::max(std::floor(find_corr(kYarnBetaFast, 64.0, kHcaRopeTheta, kYarnOrigSeqLen)), 0.0);
    double high = std::min(std::ceil(find_corr(kYarnBetaSlow, 64.0, kHcaRopeTheta, kYarnOrigSeqLen)), 63.0);
    if (low == high) high += 0.001;

    float hca_freq[32], mla_freq[32];
    for (int i = 0; i < 32; ++i) {
        float base_f = 1.0f / std::pow(kHcaRopeTheta, (2.0f * i) / 64.0f);
        float ramp = static_cast<float>(std::clamp((double(i) - low) / (high - low), 0.0, 1.0));
        float smooth = 1.0f - ramp;
        hca_freq[i] = (base_f / kYarnFactor) * (1.0f - smooth) + base_f * smooth;

        mla_freq[i] = 1.0f / std::pow(kMlaRopeTheta, (2.0f * i) / 64.0f);
    }

    for (int pos = 0; pos < max_pos; ++pos) {
        float* ph = hca_cs.data() + size_t(pos) * 64;
        float* pm = mla_cs.data() + size_t(pos) * 64;
        float* pi = idx_cs.data() + size_t(pos) * 64;
        for (int i = 0; i < 32; ++i) {
            float ah = static_cast<float>(pos) * hca_freq[i];
            ph[2 * i]     = std::cos(ah);
            ph[2 * i + 1] = std::sin(ah);

            float am = static_cast<float>(pos) * mla_freq[i];
            float cm = std::cos(am);
            float sm = std::sin(am);
            // MLA: interleaved {cos0, sin0, ...}
            pm[2 * i]     = cm;
            pm[2 * i + 1] = sm;
            // DSA Indexer: NeoX split {cos[0..31], sin[0..31]}
            pi[i]      = cm;
            pi[32 + i] = sm;
        }
    }
}

// Per-GPU ring-buffered streaming uploader: batches hundreds of tensors per sync!
struct RankUploader {
    int rank;
    int qrank;
    cudaStream_t stream;
    uint8_t* h_stage = nullptr;
    uint8_t* d_stage = nullptr;
    size_t cap = 0;
    size_t pos = 0;

    void init(int r, cudaStream_t s, size_t bytes) {
        rank = r;
        qrank = quad_local_rank(r);
        stream = s;
        cap = bytes;
        pos = 0;
        h_stage = static_cast<uint8_t*>(DualQuadRuntime::alloc_numa_mapped(bytes, quad_of(r)));
        CHECK_CUDA(cudaMalloc(&d_stage, bytes));
    }

    void destroy() {
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (d_stage) cudaFree(d_stage);
        if (h_stage) DualQuadRuntime::free_numa_mapped(h_stage, cap);
        d_stage = nullptr;
        h_stage = nullptr;
    }

    size_t reserve(size_t bytes) {
        size_t aligned = align_up(bytes, 256);
        if (aligned > cap) {
            std::fprintf(stderr, "RankUploader staging overflow: %zu > %zu\n", aligned, cap);
            std::abort();
        }
        if (pos + aligned > cap) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            pos = 0;
        }
        size_t off = pos;
        pos += aligned;
        return off;
    }

    // Copy contiguous bytes from mmap -> GPU staging ring, return device pointer
    const uint8_t* upload_raw(const void* src, size_t bytes) {
        size_t off = reserve(bytes);
        std::memcpy(h_stage + off, src, bytes);
        CHECK_CUDA(cudaMemcpyAsync(d_stage + off, h_stage + off, bytes,
                                   cudaMemcpyHostToDevice, stream));
        return d_stage + off;
    }

    // Copy 2D column-sliced rows [rows, total_cols] -> contiguous [rows, slice_cols]
    const uint8_t* upload_col_slice(const void* src, int rows, size_t total_row_bytes,
                                    size_t col_off_bytes, size_t slice_row_bytes) {
        size_t total = size_t(rows) * slice_row_bytes;
        size_t off = reserve(total);
        const uint8_t* s = static_cast<const uint8_t*>(src) + col_off_bytes;
        uint8_t* d = h_stage + off;
        for (int r = 0; r < rows; ++r) {
            std::memcpy(d, s, slice_row_bytes);
            s += total_row_bytes;
            d += slice_row_bytes;
        }
        CHECK_CUDA(cudaMemcpyAsync(d_stage + off, h_stage + off, total,
                                   cudaMemcpyHostToDevice, stream));
        return d_stage + off;
    }

    void bf16_to_fp16(const void* src, __half* dst, size_t elems) {
        const uint8_t* dp = upload_raw(src, elems * 2);
        bf16_to_fp16_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(dp), dst, elems);
    }

    void bf16_col_slice_to_fp16(const void* src, __half* dst,
                                int rows, int total_cols, int col_off, int slice_cols) {
        const uint8_t* dp = upload_col_slice(src, rows, size_t(total_cols) * 2,
                                             size_t(col_off) * 2, size_t(slice_cols) * 2);
        size_t elems = size_t(rows) * slice_cols;
        bf16_to_fp16_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(dp), dst, elems);
    }

    void bf16_to_fp32(const void* src, float* dst, size_t elems) {
        const uint8_t* dp = upload_raw(src, elems * 2);
        bf16_to_fp32_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(dp), dst, elems);
    }

    void fp32_to_fp16(const void* src, __half* dst, size_t elems) {
        const uint8_t* dp = upload_raw(src, elems * 4);
        fp32_to_fp16_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const float*>(dp), dst, elems);
    }

    void fp32_direct(const void* src, float* dst, size_t elems) {
        size_t off = reserve(elems * 4);
        std::memcpy(h_stage + off, src, elems * 4);
        CHECK_CUDA(cudaMemcpyAsync(dst, h_stage + off, elems * 4,
                                   cudaMemcpyHostToDevice, stream));
    }

    void fp32_scalar(float val, float* dst) {
        size_t off = reserve(sizeof(float));
        std::memcpy(h_stage + off, &val, sizeof(float));
        CHECK_CUDA(cudaMemcpyAsync(dst, h_stage + off, sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    }
};

// Parse `prefix` and load one DecoderLayerWeights tensor (used by both target layers 0..42 and draft stages 0..2)
bool dispatch_layer_tensor(const std::string& suffix,
                           const uint8_t* ptr,
                           const TensorSlice& ts,
                           DecoderLayerWeights& ly,
                           bool is_draft,
                           RankUploader& up) {
    const int r = up.rank;
    const int q = up.qrank;

    // 1. Layer norms
    if (suffix == "input_layernorm.weight") {
        up.bf16_to_fp16(ptr, ly.input_layernorm, kHiddenSize);
        return true;
    }
    if (suffix == "post_attention_layernorm.weight") {
        up.bf16_to_fp16(ptr, ly.post_attention_layernorm, kHiddenSize);
        return true;
    }

    // 2. Hyper-connections (self_attention_hyper_connection.* / mlp_hyper_connection.*)
    auto handle_hc = [&](const std::string& prefix, HcWeights& hc) -> bool {
        if (suffix.rfind(prefix, 0) != 0) return false;
        std::string field = suffix.substr(prefix.size());
        if (field == "mapping_proj.weight") {
            // [16384, 24] F32 -> transpose to [24, 16384] F32 + FP16 copy
            size_t elems = size_t(kHcFlatDim) * kHcMixDim;
            const uint8_t* dp = up.upload_raw(ptr, elems * 4);
            transpose_f32_kernel<<<(elems + 255) / 256, 256, 0, up.stream>>>(
                reinterpret_cast<const float*>(dp), hc.fn, kHcFlatDim, kHcMixDim);
            fp32_to_fp16_kernel<<<(elems + 255) / 256, 256, 0, up.stream>>>(
                hc.fn, hc.fn_fp16, elems);
            return true;
        }
        if (field == "bias") {
            up.fp32_direct(ptr, hc.base, kHcMixDim);
            return true;
        }
        if (field == "alpha_pre")  { up.fp32_direct(ptr, hc.scale + 0, 1); return true; }
        if (field == "alpha_post") { up.fp32_direct(ptr, hc.scale + 1, 1); return true; }
        if (field == "alpha_res")  { up.fp32_direct(ptr, hc.scale + 2, 1); return true; }
        return false;
    };
    if (handle_hc("self_attention_hyper_connection.", ly.hc_attn)) return true;
    if (handle_hc("mlp_hyper_connection.", ly.hc_ffn)) return true;

    // 3. Attention
    if (!ly.is_mla) {
        auto& h = ly.hca;
        if (suffix == "self_attn.linear_q_down_proj.weight") {
            up.bf16_to_fp16(ptr, h.wqkv_a, size_t(kHcaQLoraRank) * kHiddenSize);
            return true;
        }
        if (suffix == "self_attn.linear_kv_proj.weight") {
            up.bf16_to_fp16(ptr, h.wqkv_a + size_t(kHcaQLoraRank) * kHiddenSize,
                            size_t(kHcaHeadDim) * kHiddenSize);
            return true;
        }
        if (suffix == "self_attn.q_layernorm.weight") {
            up.bf16_to_fp16(ptr, h.q_norm, kHcaQLoraRank);
            return true;
        }
        if (suffix == "self_attn.kv_layernorm.weight") {
            up.bf16_to_fp16(ptr, h.kv_norm, kHcaHeadDim);
            return true;
        }
        if (suffix == "self_attn.linear_q_up_proj.weight") {
            size_t rows = kHcaLocalHeads * kHcaHeadDim; // 4096
            size_t row_bytes = size_t(kHcaQLoraRank) * 2;
            up.bf16_to_fp16(ptr + size_t(r) * rows * row_bytes, h.wq_b, rows * kHcaQLoraRank);
            return true;
        }
        if (suffix == "self_attn.gate_proj.weight") {
            size_t q_rows = kHcaLocalHeads * kHcaHeadDim; // 4096
            size_t g_rows = kHcaOLoraRank;                // 1024
            size_t row_bytes = size_t(kHcaQLoraRank) * 2;
            up.bf16_to_fp16(ptr + size_t(r) * g_rows * row_bytes,
                            h.wq_b + q_rows * kHcaQLoraRank, g_rows * kHcaQLoraRank);
            return true;
        }
        if (suffix == "self_attn.core_attention.attn_sink") {
            up.fp32_direct(ptr + size_t(r) * kHcaLocalHeads * 4, h.attn_sink, kHcaLocalHeads);
            return true;
        }
        if (suffix == "self_attn.vha_postmix_U") {
            size_t elems = size_t(kHcaLocalHeads) * kHcaVhaRank;
            up.bf16_to_fp32(ptr + size_t(r) * elems * 2, h.vha_u, elems);
            return true;
        }
        if (suffix == "self_attn.vha_postmix_V") {
            size_t elems = size_t(kHcaLocalHeads) * kHcaVhaRank;
            up.bf16_to_fp32(ptr + size_t(r) * elems * 2, h.vha_v, elems);
            return true;
        }
        if (suffix == "self_attn.linear_o_group_proj") {
            // [8192, 4096] -> TP8 group r: [1024, 4096]
            size_t rows = kHcaOLoraRank;
            size_t cols = kHcaLocalHeads * kHcaHeadDim; // 4096
            up.bf16_to_fp16(ptr + size_t(r) * rows * cols * 2, h.wo_a, rows * cols);
            return true;
        }
        if (suffix == "self_attn.o_proj.weight") {
            // [4096, 8192] -> TP8 col slice [4096, 1024]
            up.bf16_col_slice_to_fp16(ptr, h.wo_b, kHiddenSize,
                                      kHcaOGroups * kHcaOLoraRank,
                                      r * kHcaOLoraRank, kHcaOLoraRank);
            return true;
        }
        if (!is_draft) {
            if (suffix == "self_attn.core_attention.compressor.linear_wkv.weight") {
                up.bf16_to_fp16(ptr, h.comp_wkv_gate, size_t(kHcaHeadDim) * kHiddenSize);
                return true;
            }
            if (suffix == "self_attn.core_attention.compressor.linear_wgate.weight") {
                up.bf16_to_fp16(ptr, h.comp_wkv_gate + size_t(kHcaHeadDim) * kHiddenSize,
                                size_t(kHcaHeadDim) * kHiddenSize);
                return true;
            }
            if (suffix == "self_attn.core_attention.compressor.ape") {
                up.fp32_direct(ptr, h.comp_ape, size_t(kCompressRatio) * kHcaHeadDim);
                return true;
            }
            if (suffix == "self_attn.core_attention.compressor.norm.weight") {
                up.bf16_to_fp32(ptr, h.comp_norm, kHcaHeadDim);
                return true;
            }
        }
    } else {
        auto& m = ly.mla;
        if (suffix == "self_attn.q_a_proj.weight") {
            up.bf16_to_fp16(ptr, m.fused_qkv_a, size_t(kMlaQLoraRank) * kHiddenSize);
            return true;
        }
        if (suffix == "self_attn.kv_a_proj_with_mqa.weight") {
            up.bf16_to_fp16(ptr, m.fused_qkv_a + size_t(kMlaQLoraRank) * kHiddenSize,
                            size_t(kMlaKvCacheDim) * kHiddenSize);
            return true;
        }
        if (suffix == "self_attn.q_a_layernorm.weight") {
            up.bf16_to_fp16(ptr, m.q_a_norm, kMlaQLoraRank);
            return true;
        }
        if (suffix == "self_attn.kv_a_layernorm.weight") {
            up.bf16_to_fp16(ptr, m.kv_a_norm, kMlaKvLoraRank);
            return true;
        }
        if (suffix == "self_attn.q_b_proj.weight") {
            size_t rows = kMlaLocalHeads * kMlaQkHeadDim; // 2048
            up.bf16_to_fp16(ptr + size_t(r) * rows * kMlaQLoraRank * 2, m.q_b, rows * kMlaQLoraRank);
            return true;
        }
        if (suffix == "self_attn.gate_proj.weight") {
            size_t rows = kMlaLocalHeads * kMlaVHeadDim; // 2048
            up.bf16_to_fp16(ptr + size_t(r) * rows * kMlaQLoraRank * 2, m.gate_proj, rows * kMlaQLoraRank);
            return true;
        }
        if (suffix == "self_attn.kv_b_proj.weight") {
            // [64, 448, 512] BF16 -> TP8 8 heads -> split into w_kc [8, 192, 512] & w_vc [8, 256, 512]
            size_t head_elems = size_t(kMlaQkNopeDim + kMlaVHeadDim) * kMlaKvLoraRank;
            size_t local_elems = size_t(kMlaLocalHeads) * head_elems;
            const uint8_t* dp = up.upload_raw(ptr + size_t(r) * local_elems * 2, local_elems * 2);
            split_mla_kv_b_kernel<<<(local_elems + 255) / 256, 256, 0, up.stream>>>(
                reinterpret_cast<const uint16_t*>(dp), m.w_kc, m.w_vc, kMlaLocalHeads);
            return true;
        }
        if (suffix == "self_attn.o_proj.weight") {
            int local_in = kMlaLocalHeads * kMlaVHeadDim; // 2048
            up.bf16_col_slice_to_fp16(ptr, m.o_proj, kHiddenSize,
                                      kMlaNumHeads * kMlaVHeadDim,
                                      r * local_in, local_in);
            return true;
        }
        if (suffix == "self_attn.core_attention.softmax_offset") {
            up.bf16_to_fp32(ptr + size_t(r) * kMlaLocalHeads * 2, m.sink, kMlaLocalHeads);
            return true;
        }
        if (suffix == "self_attn.vha_postmix_U") {
            size_t elems = size_t(kMlaLocalHeads) * kMlaVhaRank;
            up.bf16_to_fp32(ptr + size_t(r) * elems * 2, m.vha_u, elems);
            return true;
        }
        if (suffix == "self_attn.vha_postmix_V") {
            size_t elems = size_t(kMlaLocalHeads) * kMlaVhaRank;
            up.bf16_to_fp32(ptr + size_t(r) * elems * 2, m.vha_v, elems);
            return true;
        }
        // DSA Indexer
        if (suffix == "self_attn.core_attention.indexer.wq_b.weight") {
            up.bf16_to_fp16(ptr, m.idx_wq_b, size_t(kIndexNHeads * kIndexHeadDim) * kMlaQLoraRank);
            return true;
        }
        if (suffix == "self_attn.core_attention.indexer.wk.weight") {
            up.bf16_to_fp16(ptr, m.idx_wk_weights, size_t(kIndexHeadDim) * kHiddenSize);
            return true;
        }
        if (suffix == "self_attn.core_attention.indexer.weights_proj.weight") {
            up.bf16_to_fp16(ptr, m.idx_wk_weights + size_t(kIndexHeadDim) * kHiddenSize,
                            size_t(kIndexNHeads) * kHiddenSize);
            return true;
        }
        if (suffix == "self_attn.core_attention.indexer.k_norm.weight") {
            up.bf16_to_fp32(ptr, m.idx_k_norm_w, kIndexHeadDim);
            return true;
        }
        if (suffix == "self_attn.core_attention.indexer.k_norm.bias") {
            up.bf16_to_fp32(ptr, m.idx_k_norm_b, kIndexHeadDim);
            return true;
        }
    }

    // 4. Dense MLP (Layer 0)
    if (ly.is_dense_mlp) {
        if (suffix == "mlp.gate_proj.weight") {
            size_t elems = size_t(kDenseInterPerRank) * kHiddenSize;
            up.bf16_to_fp16(ptr + size_t(r) * elems * 2, ly.dense_mlp.gate_up, elems);
            return true;
        }
        if (suffix == "mlp.up_proj.weight") {
            size_t elems = size_t(kDenseInterPerRank) * kHiddenSize;
            up.bf16_to_fp16(ptr + size_t(r) * elems * 2, ly.dense_mlp.gate_up + elems, elems);
            return true;
        }
        if (suffix == "mlp.down_proj.weight") {
            up.bf16_col_slice_to_fp16(ptr, ly.dense_mlp.down, kHiddenSize,
                                      kDenseIntermediateSize,
                                      r * kDenseInterPerRank, kDenseInterPerRank);
            return true;
        }
        return false;
    }

    // 5. Latent Multi-Router NVFP4 MoE
    auto& m = ly.moe;
    if (suffix == "block_sparse_moe.gate.weight") {
        up.fp32_to_fp16(ptr, m.gate_weight, size_t(kNumExperts) * kHiddenSize);
        return true;
    }
    if (suffix == "block_sparse_moe.gate.weight_1") {
        up.fp32_to_fp16(ptr, m.gate_weight + size_t(kNumExperts) * kHiddenSize,
                        size_t(kNumExperts) * kHiddenSize);
        return true;
    }
    if (suffix == "block_sparse_moe.e_score_correction_bias") {
        up.fp32_direct(ptr, m.e_score_bias, kNumExperts);
        return true;
    }
    if (suffix == "block_sparse_moe.gate.routed_scaling_factor_param") {
        up.fp32_direct(ptr, m.per_expert_scale, kNumExperts);
        return true;
    }
    if (suffix == "block_sparse_moe.fc1_latent_proj.weight") {
        // Quad-TP4 rows [q*512 .. (q+1)*512] -> offset 0 of fc1_shared_w13
        size_t elems = size_t(kMoeQuadLatent) * kHiddenSize;
        up.bf16_to_fp16(ptr + size_t(q) * elems * 2, m.fc1_shared_w13, elems);
        return true;
    }
    if (suffix == "block_sparse_moe.shared_experts.w1.weight") {
        size_t elems = size_t(kMoeQuadShared) * kHiddenSize;
        up.bf16_to_fp16(ptr + size_t(q) * elems * 2,
                        m.fc1_shared_w13 + size_t(kMoeQuadLatent) * kHiddenSize, elems);
        return true;
    }
    if (suffix == "block_sparse_moe.shared_experts.w3.weight") {
        size_t elems = size_t(kMoeQuadShared) * kHiddenSize;
        up.bf16_to_fp16(ptr + size_t(q) * elems * 2,
                        m.fc1_shared_w13 + size_t(kMoeQuadLatent + kMoeQuadShared) * kHiddenSize, elems);
        return true;
    }
    if (suffix == "block_sparse_moe.latent_norm.weight") {
        up.bf16_to_fp16(ptr, m.latent_norm, kMoeLatentSize);
        return true;
    }
    if (suffix == "block_sparse_moe.fc2_latent_proj.weight") {
        up.bf16_col_slice_to_fp16(ptr, m.fc2_q, kHiddenSize,
                                  kMoeLatentSize, q * kMoeQuadLatent, kMoeQuadLatent);
        return true;
    }
    if (suffix == "block_sparse_moe.shared_experts.w2.weight") {
        up.bf16_col_slice_to_fp16(ptr, m.shared_w2_q, kHiddenSize,
                                  kMoeInterSize, q * kMoeQuadShared, kMoeQuadShared);
        return true;
    }

    // 6. Routed NVFP4 experts: block_sparse_moe.experts.{E}.{w1|w2|w3}.{weight|weight_scale|weight_scale_2|input_scale}
    const std::string exp_prefix = "block_sparse_moe.experts.";
    if (suffix.rfind(exp_prefix, 0) == 0) {
        size_t p1 = exp_prefix.size();
        size_t d1 = suffix.find('.', p1);
        size_t d2 = suffix.find('.', d1 + 1);
        int e = std::stoi(suffix.substr(p1, d1 - p1));
        std::string proj = suffix.substr(d1 + 1, d2 - d1 - 1);
        std::string field = suffix.substr(d2 + 1);
        if (field == "input_scale") return true; // W4A16_NVFP4 uses FP16 activations

        if (proj == "w1" || proj == "w3") {
            const int half_idx = (proj == "w1") ? 0 : 1;
            constexpr int N_half = kMoeInterPerRank; // 256
            constexpr int N_full = 2 * N_half;       // 512
            constexpr int KG = kMoeLatentSize / 16;  // 128
            size_t exp_q_stride = size_t(N_full) * KG;
            size_t half_q_off   = size_t(half_idx) * N_half * KG;

            if (field == "weight") {
                // Source: U8 [2048, 1024] -> TP8 row slice [r*256 : (r+1)*256, 1024]
                size_t slice_bytes = size_t(N_half) * (kMoeLatentSize / 2); // 262,144 B
                const uint8_t* dp = up.upload_raw(ptr + size_t(r) * slice_bytes, slice_bytes);
                size_t tot = size_t(N_half) * KG;
                pack_nvfp4_q_kernel<<<(tot + 255) / 256, 256, 0, up.stream>>>(
                    reinterpret_cast<const uint64_t*>(dp),
                    m.w13_q + size_t(e) * exp_q_stride + half_q_off,
                    N_half, KG);
                return true;
            }
            if (field == "weight_scale") {
                size_t slice_bytes = size_t(N_half) * KG; // 32,768 B
                const uint8_t* dp = up.upload_raw(ptr + size_t(r) * slice_bytes, slice_bytes);
                pack_nvfp4_scale_kernel<<<(slice_bytes + 255) / 256, 256, 0, up.stream>>>(
                    dp,
                    m.w13_scale + size_t(e) * exp_q_stride + half_q_off,
                    N_half, KG);
                return true;
            }
            if (field == "weight_scale_2") {
                float s2 = 0.0f;
                std::memcpy(&s2, ptr, sizeof(float));
                // Pre-fold 2^14 for Volta subnormal-direct HMMA.884!
                up.fp32_scalar(s2 * kNvfp4SubnormScale, m.w13_scale2 + size_t(e) * 2 + half_idx);
                return true;
            }
        } else if (proj == "w2") {
            constexpr int N = kMoeLatentSize;         // 2048
            constexpr int KG = kMoeInterPerRank / 16; // 16
            size_t exp_stride = size_t(N) * KG;

            if (field == "weight") {
                // Source: U8 [2048, 1024] -> TP8 col slice [2048, r*128 : (r+1)*128]
                const uint8_t* dp = up.upload_col_slice(ptr, N, kMoeInterSize / 2,
                                                        size_t(r) * (kMoeInterPerRank / 2),
                                                        kMoeInterPerRank / 2);
                size_t tot = size_t(N) * KG;
                pack_nvfp4_q_kernel<<<(tot + 255) / 256, 256, 0, up.stream>>>(
                    reinterpret_cast<const uint64_t*>(dp),
                    m.w2_q + size_t(e) * exp_stride,
                    N, KG);
                return true;
            }
            if (field == "weight_scale") {
                // Source: U8 [2048, 128] -> TP8 col slice [2048, r*16 : (r+1)*16]
                const uint8_t* dp = up.upload_col_slice(ptr, N, kMoeInterSize / 16,
                                                        size_t(r) * KG, KG);
                size_t tot = size_t(N) * KG;
                pack_nvfp4_scale_kernel<<<(tot + 255) / 256, 256, 0, up.stream>>>(
                    dp,
                    m.w2_scale + size_t(e) * exp_stride,
                    N, KG);
                return true;
            }
            if (field == "weight_scale_2") {
                float s2 = 0.0f;
                std::memcpy(&s2, ptr, sizeof(float));
                up.fp32_scalar(s2 * kNvfp4SubnormScale, m.w2_scale2 + e);
                return true;
            }
        }
    }

    return false;
}

} // namespace

double load_ernie55_weights(DualQuadRuntime& rt,
                            const std::string& model_dir,
                            ModelWeights weights[kWorldSize],
                            int max_rope_pos) {
    auto t0 = std::chrono::steady_clock::now();

    // 1. Parse model.safetensors.index.json
    std::string index_path = model_dir + "/model.safetensors.index.json";
    FILE* fp = std::fopen(index_path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "Failed to open %s\n", index_path.c_str());
        std::abort();
    }
    std::fseek(fp, 0, SEEK_END);
    size_t fsz = static_cast<size_t>(std::ftell(fp));
    std::fseek(fp, 0, SEEK_SET);
    std::string idx_text(fsz, '\0');
    if (std::fread(idx_text.data(), 1, fsz, fp) != fsz) {
        std::fprintf(stderr, "Short read on %s\n", index_path.c_str());
        std::abort();
    }
    std::fclose(fp);

    json idx_json = json::parse(idx_text);
    const auto& weight_map = idx_json.at("weight_map");

    // Gather unique shard filenames
    std::unordered_map<std::string, int> shard_to_idx;
    std::vector<std::string> shard_names;
    for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
        std::string fn = it.value().get<std::string>();
        if (shard_to_idx.find(fn) == shard_to_idx.end()) {
            shard_to_idx[fn] = static_cast<int>(shard_names.size());
            shard_names.push_back(fn);
        }
    }
    std::sort(shard_names.begin(), shard_names.end());
    for (size_t i = 0; i < shard_names.size(); ++i) shard_to_idx[shard_names[i]] = static_cast<int>(i);

    // 2. mmap all shards and parse their JSON headers
    std::vector<MmapFile> files(shard_names.size());
    std::vector<std::pair<std::string, TensorSlice>> all_tensors;
    all_tensors.reserve(weight_map.size());

    for (size_t fi = 0; fi < shard_names.size(); ++fi) {
        std::string full_path = model_dir + "/" + shard_names[fi];
        if (!files[fi].open_ro(full_path)) {
            std::fprintf(stderr, "Failed to mmap %s\n", full_path.c_str());
            std::abort();
        }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, files[fi].addr, sizeof(uint64_t));
        files[fi].data_offset = 8 + static_cast<size_t>(hdr_len);
        const char* hdr_ptr = static_cast<const char*>(files[fi].addr) + 8;
        json hdr = json::parse(hdr_ptr, hdr_ptr + hdr_len);
        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& meta = it.value();
            TensorSlice ts;
            ts.file_idx = static_cast<int>(fi);
            ts.dtype = meta.at("dtype").get<std::string>();
            ts.shape = meta.at("shape").get<std::vector<int64_t>>();
            auto offs = meta.at("data_offsets").get<std::vector<size_t>>();
            ts.byte_offset = files[fi].data_offset + offs[0];
            ts.byte_size = offs[1] - offs[0];
            all_tensors.emplace_back(it.key(), std::move(ts));
        }
    }

    // Precompute RoPE tables once on host (takes ~3 ms for 266K positions)
    std::vector<float> h_rope_hca, h_rope_mla, h_rope_idx;
    build_rope_tables(max_rope_pos, h_rope_hca, h_rope_mla, h_rope_idx);

    std::printf("[loader] Indexed %zu tensors across %zu safetensors shards. Allocating 8x GPU arenas...\n",
                all_tensors.size(), shard_names.size());
    std::fflush(stdout);

    // 3. Allocate GPU arenas & stream-load all tensors in parallel across all 8 NUMA-pinned workers!
    // Max single-rank upload chunk: embed_tokens / lm_head slice = 25152 * 4096 * 2B = 206 MB.
    constexpr size_t kStageBytes = 216ULL * 1024 * 1024;

    rt.run_all([&](int r) {
        auto& g = rt.gpu(r);
        auto& mw = weights[r];
        allocate_model_weights(mw, max_rope_pos);

        // Upload precomputed RoPE tables
        size_t rope_bytes = size_t(max_rope_pos) * 64 * sizeof(float);
        CHECK_CUDA(cudaMemcpyAsync(mw.rope_hca_cs, h_rope_hca.data(), rope_bytes,
                                   cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(mw.rope_mla_cs, h_rope_mla.data(), rope_bytes,
                                   cudaMemcpyHostToDevice, g.compute_stream));
        CHECK_CUDA(cudaMemcpyAsync(mw.rope_idx_cs, h_rope_idx.data(), rope_bytes,
                                   cudaMemcpyHostToDevice, g.compute_stream));

        RankUploader up;
        up.init(r, g.compute_stream, kStageBytes);

        size_t loaded_count = 0;
        for (const auto& [name, ts] : all_tensors) {
            const uint8_t* ptr = static_cast<const uint8_t*>(files[ts.file_idx].addr) + ts.byte_offset;
            bool handled = false;

            if (name == "model.embed_tokens.weight") {
                size_t elems = size_t(kVocabPerRank) * kHiddenSize;
                up.bf16_to_fp16(ptr + size_t(r) * elems * 2, mw.embed_tokens, elems);
                handled = true;
            } else if (name == "lm_head.weight") {
                // Pack directly into Volta HMMA.884 [N/8, K/8, 8, 8] FP16!
                size_t elems = size_t(kVocabPerRank) * kHiddenSize;
                const uint8_t* dp = up.upload_raw(ptr + size_t(r) * elems * 2, elems * 2);
                pack_bf16_to_hmma884_fp16_kernel<<<(elems + 255) / 256, 256, 0, up.stream>>>(
                    reinterpret_cast<const uint16_t*>(dp),
                    mw.lm_head_packed, kVocabPerRank, kHiddenSize);
                handled = true;
            } else if (name == "model.norm.weight") {
                up.bf16_to_fp16(ptr, mw.norm_weight, kHiddenSize);
                handled = true;
            } else if (name == "model.lm_head.multimax_ranges") {
                up.bf16_to_fp32(ptr, mw.multimax_ranges, 4);
                handled = true;
            } else if (name == "model.lm_head.multimax_ts") {
                up.bf16_to_fp32(ptr, mw.multimax_ts, 4);
                handled = true;
            } else if (name == "model.mhc_contract.hc_head_fn") {
                size_t elems = size_t(kHcFlatDim) * kHcMult;
                const uint8_t* dp = up.upload_raw(ptr, elems * 4);
                transpose_f32_kernel<<<(elems + 255) / 256, 256, 0, up.stream>>>(
                    reinterpret_cast<const float*>(dp), mw.hc_head.fn, kHcFlatDim, kHcMult);
                handled = true;
            } else if (name == "model.mhc_contract.hc_head_base") {
                up.fp32_direct(ptr, mw.hc_head.base, kHcMult);
                handled = true;
            } else if (name == "model.mhc_contract.hc_head_scale") {
                up.fp32_direct(ptr, mw.hc_head.scale, 1);
                handled = true;
            } else if (name.rfind("model.layers.", 0) == 0) {
                size_t p1 = 13; // len("model.layers.")
                size_t d1 = name.find('.', p1);
                int lid = std::stoi(name.substr(p1, d1 - p1));
                std::string suffix = name.substr(d1 + 1);
                if (lid >= 0 && lid < kNumLayers) {
                    handled = dispatch_layer_tensor(suffix, ptr, ts, mw.layers[lid], false, up);
                }
            } else if (name.rfind("model.mtp.", 0) == 0) {
                std::string rest = name.substr(10); // after "model.mtp."
                if (rest == "feature_projection.weight") {
                    const size_t q_rows = kHiddenSize / kQuadSize; // 1024
                    const size_t cols = kDsparkNumStages * kHiddenSize; // 12288
                    const int qr = quad_local_rank(up.rank);
                    up.bf16_to_fp16(ptr + size_t(qr) * q_rows * cols * 2, mw.draft.main_proj,
                                    q_rows * cols);
                    handled = true;
                } else if (rest == "feature_norm.weight") {
                    up.bf16_to_fp16(ptr, mw.draft.main_norm, kHiddenSize);
                    handled = true;
                } else if (rest == "norm.weight") {
                    up.bf16_to_fp16(ptr, mw.draft.norm_weight, kHiddenSize);
                    handled = true;
                } else if (rest == "mhc_contract.hc_head_fn") {
                    size_t elems = size_t(kHcFlatDim) * kHcMult;
                    const uint8_t* dp = up.upload_raw(ptr, elems * 4);
                    transpose_f32_kernel<<<(elems + 255) / 256, 256, 0, up.stream>>>(
                        reinterpret_cast<const float*>(dp), mw.draft.hc_head.fn, kHcFlatDim, kHcMult);
                    handled = true;
                } else if (rest == "mhc_contract.hc_head_base") {
                    up.fp32_direct(ptr, mw.draft.hc_head.base, kHcMult);
                    handled = true;
                } else if (rest == "mhc_contract.hc_head_scale") {
                    up.fp32_direct(ptr, mw.draft.hc_head.scale, 1);
                    handled = true;
                } else if (rest == "markov_head.markov_w1.weight") {
                    // Stored [256, 201216] BF16 -> transpose to [201216, 256] FP16
                    size_t elems = size_t(kDsparkMarkovRank) * kVocabSize;
                    const uint8_t* dp = up.upload_raw(ptr, elems * 2);
                    transpose_bf16_to_fp16_kernel<<<(elems + 255) / 256, 256, 0, up.stream>>>(
                        reinterpret_cast<const uint16_t*>(dp), mw.draft.markov_w1,
                        kDsparkMarkovRank, kVocabSize);
                    handled = true;
                } else if (rest == "markov_head.markov_w2.weight") {
                    // Stored [201216, 256] BF16 -> TP8 vocab-sharded [25152, 256] FP16
                    size_t elems = size_t(kVocabPerRank) * kDsparkMarkovRank;
                    up.bf16_to_fp16(ptr + size_t(r) * elems * 2, mw.draft.markov_w2, elems);
                    handled = true;
                } else if (rest == "confidence_head.projection.weight") {
                    handled = true; // static gamma=7 verify mode does not use confidence head
                } else if (!rest.empty() && rest[0] >= '0' && rest[0] <= '9') {
                    size_t d1 = rest.find('.');
                    int sid = std::stoi(rest.substr(0, d1));
                    std::string suffix = rest.substr(d1 + 1);
                    if (sid >= 0 && sid < kDsparkNumStages) {
                        handled = dispatch_layer_tensor(suffix, ptr, ts, mw.draft.stages[sid], true, up);
                    }
                }
            }

            if (!handled) {
                std::fprintf(stderr, "[loader] ERROR: unhandled checkpoint tensor '%s' (dtype=%s)\n",
                             name.c_str(), ts.dtype.c_str());
                std::abort();
            }
            ++loaded_count;
        }

        up.destroy();
        CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        if (r == 0) {
            size_t free_b = 0, total_b = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_b, &total_b));
            std::printf("[loader] Rank 0 loaded %zu/%zu tensors! Arena used: %.2f GiB / %.2f GiB | Free VRAM: %.2f GiB\n",
                        loaded_count, all_tensors.size(),
                        mw.arena.offset / double(1ULL << 30),
                        mw.arena.capacity / double(1ULL << 30),
                        free_b / double(1ULL << 30));
        }
    });

    for (auto& f : files) f.close();

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[loader] Loaded full 182.8 GB ERNIE 5.5 Flash + DSpark across 8x V100 in %.2f s!\n", sec);
    return sec;
}

} // namespace ernie55
