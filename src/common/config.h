#pragma once

#include <cstddef>
#include <cstdint>

namespace ernie55 {

// Hardware topology: 8x V100-SXM2-32GB in Dual-Quad NVLink2 (2x K4)
constexpr int kWorldSize = 8;
constexpr int kQuadSize = 4;
constexpr int kNumQuads = 2;

// ERNIE 5.5 Flash architecture constants
constexpr int kVocabSize = 201216;
constexpr int kVocabPerRank = kVocabSize / kWorldSize; // 25152 (exact, div by 128!)
constexpr int kHiddenSize = 4096;
constexpr int kNumLayers = 43;
constexpr int kFirstKDenseReplace = 1;
constexpr int kDenseIntermediateSize = 14336;
constexpr int kDenseInterPerRank = kDenseIntermediateSize / kWorldSize; // 1792

// mHC constants
constexpr int kHcMult = 4;
constexpr int kHcMixDim = (2 + kHcMult) * kHcMult; // 24
constexpr int kHcFlatDim = kHcMult * kHiddenSize;   // 16384
constexpr int kHcSinkhornIters = 20;
constexpr float kRmsNormEps = 1e-6f;
constexpr float kHcEps = 1e-6f;
constexpr float kHcPostMult = 2.0f;

// HCA attention constants (37 target layers + 3 DSpark draft stages)
constexpr int kHcaNumHeads = 64;
constexpr int kHcaLocalHeads = kHcaNumHeads / kWorldSize; // 8
constexpr int kHcaHeadDim = 512;
constexpr int kHcaQkNopeDim = 448;
constexpr int kHcaRopeDim = 64;
constexpr int kHcaQLoraRank = 1024;
constexpr int kHcaOGroups = 8;
constexpr int kHcaLocalGroups = kHcaOGroups / kWorldSize; // 1 (perfect 1:1!)
constexpr int kHcaOLoraRank = 1024;
constexpr int kHcaVhaRank = kHcaNumHeads / 4; // 16
constexpr int kSwaWindow = 128;
constexpr int kCompressRatio = 128;
constexpr float kHcaSoftmaxScale = 0.04419417382415922f; // 512^-0.5
constexpr float kHcaRopeTheta = 160000.0f; // compress_rope_theta!
constexpr float kYarnFactor = 16.0f;
constexpr int kYarnOrigSeqLen = 65536;
constexpr float kYarnBetaFast = 32.0f;
constexpr float kYarnBetaSlow = 1.0f;

// MLA + DSA attention constants (6 layers: 7, 14, 21, 28, 35, 42)
constexpr int kNumMlaLayers = 6;
constexpr int kNumHcaLayers = kNumLayers - kNumMlaLayers; // 37
constexpr int kMlaNumHeads = 64;
constexpr int kMlaLocalHeads = kMlaNumHeads / kWorldSize; // 8
constexpr int kMlaQLoraRank = 1024;
constexpr int kMlaKvLoraRank = 512;
constexpr int kMlaQkNopeDim = 192;
constexpr int kMlaQkRopeDim = 64;
constexpr int kMlaQkHeadDim = kMlaQkNopeDim + kMlaQkRopeDim; // 256
constexpr int kMlaVHeadDim = 256;
constexpr int kMlaKvCacheDim = kMlaKvLoraRank + kMlaQkRopeDim; // 576
constexpr int kMlaVhaRank = kMlaNumHeads / 4; // 16
constexpr float kMlaSoftmaxScale = 0.0625f; // 256^-0.5
constexpr float kMlaRopeTheta = 8000000.0f;

// DSA Indexer constants
constexpr int kIndexNHeads = 64;
constexpr int kIndexHeadDim = 128;
constexpr int kIndexRopeDim = 64;
constexpr int kIndexTopK = 2048;
constexpr int kMlaMaxSelected = kIndexTopK + kSwaWindow; // 2176
constexpr float kIndexWeightScale = 0.011048543456039805f; // 64^-0.5 * 128^-0.5

// Latent Multi-Router NVFP4 MoE constants
constexpr int kNumExperts = 512;
constexpr int kTopK = 10;
constexpr int kMoeLatentSize = 2048;
constexpr int kMoeInterSize = 2048;
constexpr int kMoeInterPerRank = kMoeInterSize / kWorldSize; // 256 (TP8 routed)
constexpr int kMoeQuadLatent = kMoeLatentSize / kQuadSize;   // 512 (Quad-TP4 fc1/fc2)
constexpr int kMoeQuadShared = kMoeInterSize / kQuadSize;    // 512 (Quad-TP4 shared)
constexpr int kNvfp4GroupSize = 16;
constexpr float kSituBeta = 4.0f;
constexpr float kSituLinearBeta = 25.0f;

// DSpark draft constants
constexpr int kDsparkNumStages = 3;
constexpr int kDsparkGamma = 7;
constexpr int kDsparkVerifyWidth = kDsparkGamma + 1; // 8
constexpr int kDsparkNoiseTokenId = 1024;
constexpr int kDsparkMarkovRank = 256;
constexpr int kDsparkTargetLayers[kDsparkNumStages] = {40, 41, 42};

// Special token IDs
constexpr int kPadTokenId = 0;
constexpr int kBosTokenId = 1;
constexpr int kMaskTokenId = 2; // <|ERNIE_MASK|> (also EOS)
constexpr int kImStartTokenId = 7;
constexpr int kImEndTokenId = 8; // <|ernie:im_end|> (also EOS)
constexpr int kThinkStartTokenId = 19;
constexpr int kThinkEndTokenId = 20;
constexpr int kToolCallStartTokenId = 17;
constexpr int kToolCallEndTokenId = 18;

// Lab-recommended ERNIE 5.5 Flash sampling defaults (generation_config.json)
// Greedy temperature=0 is explicitly banned across serve, bench, and parity!
constexpr float kLabDefaultTemperature = 1.0f;
constexpr float kLabDefaultTopP        = 0.95f;
constexpr float kMinAllowedTemperature = 0.01f;

// Default context, paged KV pool, & multi-user batching workspace sizing
constexpr int kDefaultMaxContext      = 524288; // Native 512K single-user + pooled multi-user KV
constexpr int kPageSize               = 128;    // Exact 1:1 match with HCA kCompressRatio = 128!
constexpr int kMaxActiveSlots         = 64;     // Up to 64 concurrent in-flight sequences
constexpr int kMaxDecodeBatch         = 64;     // Batched decode up to B = 64 (CUDA-graphed!)
constexpr int kDsparkMaxSlots         = 8;      // DSpark draft ring slots (slots 0..7)
constexpr int kMaxPrefixSnapshots     = 64;     // 64 x 5 MiB cached 128-tok HCA+Draft SWA prefix snapshots
constexpr int kHcaSwaRingSlots        = 2048;   // Legacy single-slot ring size (unit tests)
constexpr int kSlotHcaSwaRingSlots    = 256;    // Compact per-slot HCA SWA ring (>= 128 + 8)
constexpr int kHcaCompRingSlots       = 256;    // 2x128 ring (zero speculative verify collision!)
constexpr int kDraftSwaRingSlots      = 256;    // 256-slot ring for 3 DSpark stages
constexpr int kPrefillMicrobatch      = 1024;   // 2x1024 ping-pong = 2048 chunk

constexpr bool is_mla_layer(int layer_id) {
    return layer_id == 7 || layer_id == 14 || layer_id == 21 ||
           layer_id == 28 || layer_id == 35 || layer_id == 42;
}

constexpr int mla_layer_index(int layer_id) {
    // 7->0, 14->1, 21->2, 28->3, 35->4, 42->5
    return is_mla_layer(layer_id) ? (layer_id / 7 - 1) : -1;
}

constexpr int hca_layer_index(int layer_id) {
    if (is_mla_layer(layer_id)) return -1;
    return layer_id - (layer_id / 7);
}

constexpr int quad_of(int rank) { return rank / kQuadSize; }
constexpr int quad_local_rank(int rank) { return rank % kQuadSize; }
constexpr int cross_quad_peer(int rank) { return rank ^ 4; }

static_assert(kVocabSize % kWorldSize == 0);
static_assert(kVocabPerRank % 8 == 0);
static_assert(kMoeInterSize % kWorldSize == 0);
static_assert(kMoeInterPerRank % 8 == 0);
static_assert(kHcaNumHeads % kWorldSize == 0);
static_assert(kHcaOGroups == kWorldSize);

} // namespace ernie55
