#pragma once

#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <string>

#include "common/config.h"
#include "runtime/runtime.h"

namespace ernie55 {

struct HcWeights {
    float* fn = nullptr;       // [24, 16384] FP32 (row-major, transposed from ckpt [16384, 24])
    __half* fn_fp16 = nullptr; // [24, 16384] FP16 (fast prefill projection for M >= 512)
    float* base = nullptr;     // [24] FP32
    float* scale = nullptr;    // [3] FP32: {alpha_pre, alpha_post, alpha_res}
};

struct HcHeadWeights {
    float* fn = nullptr;    // [4, 16384] FP32 (transposed from ckpt [16384, 4])
    float* base = nullptr;  // [4] FP32
    float* scale = nullptr; // [1] FP32
};

struct HcaAttnWeights {
    // Replicated
    __half* wqkv_a = nullptr;    // [1536, 4096] FP16 = [q_down (1024); kv (512)]
    __half* q_norm = nullptr;    // [1024] FP16
    __half* kv_norm = nullptr;   // [512] FP16
    // TP8 sharded (8 heads, 1 output group per GPU)
    __half* wq_b = nullptr;      // [5120, 1024] FP16 = [q_up_local (4096); gate_local (1024)]
    float* attn_sink = nullptr;  // [8] FP32
    float* vha_u = nullptr;      // [8, 16] FP32
    float* vha_v = nullptr;      // [8, 16] FP32
    __half* wo_a = nullptr;      // [1024, 4096] FP16 (1 local group!)
    __half* wo_b = nullptr;      // [4096, 1024] FP16 (col-sharded)
    // Target HCA c128 compressor only (nullptr for DSpark draft stages)
    __half* comp_wkv_gate = nullptr; // [1024, 4096] FP16 = [linear_wkv (512); linear_wgate (512)]
    float* comp_ape = nullptr;       // [128, 512] FP32
    float* comp_norm = nullptr;      // [512] FP32
};

struct MlaAttnWeights {
    // Replicated
    __half* fused_qkv_a = nullptr; // [1600, 4096] FP16 = [q_a (1024); kv_a (576)]
    __half* q_a_norm = nullptr;    // [1024] FP16
    __half* kv_a_norm = nullptr;   // [512] FP16
    // TP8 sharded (8 heads per GPU)
    __half* q_b = nullptr;         // [2048, 1024] FP16 (8 * 256)
    __half* gate_proj = nullptr;   // [2048, 1024] FP16 (8 * 256)
    __half* w_kc = nullptr;        // [8, 192, 512] FP16
    __half* w_vc = nullptr;        // [8, 256, 512] FP16
    __half* o_proj = nullptr;      // [4096, 2048] FP16 (col-sharded)
    float* sink = nullptr;         // [8] FP32
    float* vha_u = nullptr;        // [8, 16] FP32
    float* vha_v = nullptr;        // [8, 16] FP32
    // DSA Indexer (replicated)
    __half* idx_wq_b = nullptr;       // [8192, 1024] FP16 (64 * 128)
    __half* idx_wk_weights = nullptr; // [192, 4096] FP16 = [wk (128); weights_proj (64)]
    float* idx_k_norm_w = nullptr;    // [128] FP32 (LayerNorm weight)
    float* idx_k_norm_b = nullptr;    // [128] FP32 (LayerNorm bias)
};

struct DenseMlpWeights {
    // TP8 sharded (Layer 0 only)
    __half* gate_up = nullptr; // [3584, 4096] FP16 = [gate_local (1792); up_local (1792)]
    __half* down = nullptr;    // [4096, 1792] FP16 (col-sharded)
};

struct MoeWeights {
    // Router (replicated)
    __half* gate_weight = nullptr;      // [1024, 4096] FP16 = [gate.weight (512); gate.weight_1 (512)]
    float* e_score_bias = nullptr;      // [512] FP32
    float* per_expert_scale = nullptr;  // [512] FP32

    // Latent & Shared Expert (Quad-TP4: sharded 4-way within each NVLink2 Quad, ZERO QPI!)
    // Stacked [fc1_q (512); shared_w1_q (512); shared_w3_q (512)] = [1536, 4096] FP16!
    __half* fc1_shared_w13 = nullptr;   // [1536, 4096] FP16
    __half* latent_norm = nullptr;      // [2048] FP16 (replicated)
    __half* fc2_q = nullptr;            // [4096, 512] FP16 (Quad-TP4 col-sharded)
    __half* shared_w2_q = nullptr;      // [4096, 512] FP16 (Quad-TP4 col-sharded)

    // Routed NVFP4 Experts (TP8: 256 local intermediate rows per GPU)
    // Packed into Volta-native HMMA.884 layout: [E=512, N/8, K/16, 8]
    //   w13: N_local = 512 (0..255 = w1 gate, 256..511 = w3 up), K = 2048
    //        each uint64_t holds 16 NVFP4 nibbles (8 bytes) for one row across K-group of 16
    uint64_t* w13_q = nullptr;     // [512, 64, 128, 8] uint64_t = 268,435,456 B
    uint8_t*  w13_scale = nullptr; // [512, 64, 128, 8] uint8_t  =  33,554,432 B (E4M3FN)
    float*    w13_scale2 = nullptr;// [512, 2] float (pre-scaled by 16384.0f: [0]=w1, [1]=w3)

    //   w2:  N = 2048, K_local = 256
    uint64_t* w2_q = nullptr;      // [512, 256, 16, 8] uint64_t = 134,217,728 B
    uint8_t*  w2_scale = nullptr;  // [512, 256, 16, 8] uint8_t  =  16,777,216 B (E4M3FN)
    float*    w2_scale2 = nullptr; // [512] float (pre-scaled by 16384.0f)
};

struct DecoderLayerWeights {
    bool is_mla = false;
    bool is_dense_mlp = false;
    __half* input_layernorm = nullptr;          // [4096] FP16
    __half* post_attention_layernorm = nullptr; // [4096] FP16
    HcWeights hc_attn;
    HcWeights hc_ffn;
    HcaAttnWeights hca;
    MlaAttnWeights mla;
    DenseMlpWeights dense_mlp;
    MoeWeights moe;
};

struct DsparkDraftWeights {
    __half* main_proj = nullptr;      // [1024, 12288] FP16 (Quad-TP4 row-sharded: 24 MB/GPU vs 96 MB!)
    __half* main_norm = nullptr;      // [4096] FP16
    DecoderLayerWeights stages[kDsparkNumStages];
    HcHeadWeights hc_head;
    __half* norm_weight = nullptr;    // [4096] FP16
    __half* markov_w1 = nullptr;      // [201216, 256] FP16 (replicated, transposed from [256, 201216])
    __half* markov_w2 = nullptr;      // [25152, 256] FP16 (TP8 vocab-sharded!)
};

// Complete per-GPU weight set (all allocated in a single contiguous GPU arena!)
struct ModelWeights {
    GpuArena arena;

    // Root tensors
    __half* embed_tokens = nullptr;   // [25152, 4096] FP16 (TP8 vocab-sharded)
    __half* lm_head_packed = nullptr; // [25152/8, 4096/8, 8, 8] FP16 (Volta HMMA.884 packed!)
    __half* norm_weight = nullptr;    // [4096] FP16
    HcHeadWeights hc_head;
    float* multimax_ranges = nullptr; // [4] FP32 (exact BF16-rounded values)
    float* multimax_ts = nullptr;     // [4] FP32 (exact BF16-rounded values)

    // 43 Target layers
    DecoderLayerWeights layers[kNumLayers];

    // 3-Stage DSpark Draft
    DsparkDraftWeights draft;

    // Precomputed RoPE cos/sin tables on GPU (allocated in same arena)
    // HCA / Draft: YaRN base=160000, [max_pos, 64] FP32 interleaved {cos0, sin0, cos1, sin1, ...}
    float* rope_hca_cs = nullptr;
    // MLA: plain base=8000000, [max_pos, 64] FP32 interleaved {cos0, sin0, ...}
    float* rope_mla_cs = nullptr;
    // DSA Indexer: plain base=8000000, [max_pos, 64] FP32 NeoX {cos[0..31], sin[0..31]}
    float* rope_idx_cs = nullptr;
    int max_rope_pos = 0;

    void destroy() { arena.destroy(); }
};

// Load complete ERNIE 5.5 Flash + DSpark checkpoint from safetensors directory across all 8 GPUs.
// Returns elapsed load time in seconds. Aborts on missing/mismatched tensors.
double load_ernie55_weights(DualQuadRuntime& rt,
                            const std::string& model_dir,
                            ModelWeights weights[kWorldSize],
                            int max_rope_pos = kDefaultMaxContext + 4096);

} // namespace ernie55
