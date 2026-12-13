#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/config.h"
#include "common/cuda_utils.h"
#include "kernels/hca_attn.cuh"
#include "kernels/mla_dsa_attn.cuh"
#include "runtime/runtime.h"

namespace ernie55 {

// Per-GPU static KV cache arena for a single high-throughput user session (up to max_context).
// At max_context = 262,144:
//   - 37 HCA layers:  swa_ring (74 MiB) + comp_kv (74 MiB) + comp_ring (37 MiB) = 185 MiB
//   -  6 MLA layers:  kv_cache (1728 MiB) + idx_k_cache (384 MiB)               = 2112 MiB
//   -  3 Draft stages: swa_ring (0.75 MiB)                                      = 0.75 MiB
//   Total = 2.24 GiB/GPU (fits with >5 GiB free headroom on 32 GiB V100!).
struct ModelKvCache {
    GpuArena arena;
    int max_context = 0;

    HcaLayerKvCache   hca[kNumHcaLayers];
    MlaLayerKvCache   mla[kNumMlaLayers];
    DraftLayerKvCache draft[kDsparkNumStages];

    void init(int max_ctx) {
        max_context = max_ctx;
        const int max_comp_blocks = (max_ctx + kCompressRatio - 1) / kCompressRatio + 2;

        size_t total = 0;
        auto add = [&](size_t elems, size_t elem_sz) {
            total = align_up(total, 256) + align_up(elems * elem_sz, 256);
        };
        for (int i = 0; i < kNumHcaLayers; ++i) {
            add(static_cast<size_t>(kHcaSwaRingSlots) * kHcaHeadDim, sizeof(__half));
            add(static_cast<size_t>(max_comp_blocks) * kHcaHeadDim, sizeof(__half));
            add(static_cast<size_t>(kHcaCompRingSlots) * (2 * kHcaHeadDim), sizeof(float));
        }
        for (int i = 0; i < kNumMlaLayers; ++i) {
            add(static_cast<size_t>(max_ctx) * kMlaKvCacheDim, sizeof(__half));
            add(static_cast<size_t>(max_ctx) * kIndexHeadDim, sizeof(__half));
        }
        for (int i = 0; i < kDsparkNumStages; ++i) {
            add(static_cast<size_t>(kDraftSwaRingSlots) * kHcaHeadDim, sizeof(__half));
        }
        total += 4ULL << 20;

        arena.init(total);
        for (int i = 0; i < kNumHcaLayers; ++i) {
            hca[i].swa_ring  = arena.alloc<__half>(static_cast<size_t>(kHcaSwaRingSlots) * kHcaHeadDim);
            hca[i].comp_kv   = arena.alloc<__half>(static_cast<size_t>(max_comp_blocks) * kHcaHeadDim);
            hca[i].comp_ring = arena.alloc<float>(static_cast<size_t>(kHcaCompRingSlots) * (2 * kHcaHeadDim));
        }
        for (int i = 0; i < kNumMlaLayers; ++i) {
            mla[i].kv_cache    = arena.alloc<__half>(static_cast<size_t>(max_ctx) * kMlaKvCacheDim);
            mla[i].idx_k_cache = arena.alloc<__half>(static_cast<size_t>(max_ctx) * kIndexHeadDim);
        }
        for (int i = 0; i < kDsparkNumStages; ++i) {
            draft[i].swa_ring = arena.alloc<__half>(static_cast<size_t>(kDraftSwaRingSlots) * kHcaHeadDim);
        }
    }

    void destroy() {
        arena.destroy();
        max_context = 0;
    }
};

// Host-side single-user prefix cache tracker with exact ring-buffer safety invariants.
// Guarantees 100% bit-exact HCA SWA ring, HCA c128 comp_ring, MLA KV, and DSpark Draft SWA state!
struct PrefixCacheState {
    std::vector<int32_t> tokens;     // Committed target KV tokens [0 .. L-1]
    int draft_committed_len = 0;     // Committed draft KV length (<= tokens.size())

    void clear() {
        tokens.clear();
        draft_committed_len = 0;
    }

    // Compute the maximum safe reusable prefix length K (0 <= K <= prompt.size() - 1)
    // such that HCA swa_ring[2048], HCA comp_ring[256], MLA kv_cache, AND DSpark draft swa_ring[256]
    // are 100% intact for every token from position K onward.
    int compute_safe_reuse(const std::vector<int32_t>& prompt) const {
        if (prompt.empty() || tokens.empty()) return 0;
        const int L = static_cast<int>(tokens.size());
        const int P = static_cast<int>(prompt.size());

        int lcp = 0;
        const int max_lcp = std::min(L, P - 1); // Always recompute >= 1 token for final logits/aux!
        while (lcp < max_lcp && tokens[lcp] == prompt[lcp]) ++lcp;
        if (lcp == 0) return 0;

        int K = lcp;

        // 1. HCA swa_ring[2048] holds intact tokens [max(0, L - 2048) .. L - 1].
        //    Position K needs [max(0, K - 128) .. K - 1] intact -> requires L - K <= 1920.
        if (L - K > (kHcaSwaRingSlots - kSwaWindow)) {
            return 0;
        }

        // 2. HCA comp_ring[256] holds intact tokens [max(0, L - 256) .. L - 1].
        //    The active partial block starting at block_start = (K / 128) * 128 must either be
        //    empty (K % 128 == 0) OR completely intact in comp_ring (L - block_start <= 256).
        const int block_start = (K / kCompressRatio) * kCompressRatio;
        if ((K % kCompressRatio) != 0 && (L - block_start) > kHcaCompRingSlots) {
            K = block_start;
            if (L - K > (kHcaSwaRingSlots - kSwaWindow)) return 0;
        }

        // 3. DSpark draft swa_ring[256] holds intact tokens [max(0, draft_len - 256) .. draft_len - 1].
        //    After prefilling [K .. P - 1], we need [max(0, P - 128) .. P - 1] intact in draft swa_ring.
        //    If the newly prefilled suffix (P - K) >= 128, it completely refreshes draft SWA!
        //    Otherwise, we need K's prior draft window [max(0, K - (128 - (P - K))) .. K - 1] intact.
        const int suffix_len = P - K;
        if (suffix_len < kSwaWindow) {
            const int need_from = std::max(0, P - kSwaWindow);
            const int draft_oldest = std::max(0, draft_committed_len - kDraftSwaRingSlots);
            if (draft_committed_len < K || need_from < draft_oldest) {
                // Rewind K back to P - 128 (or 0) so the prefill refreshes draft SWA cleanly,
                // snapped to a c128 boundary if comp_ring wouldn't cover it.
                K = std::max(0, P - kSwaWindow);
                if (L - K > (kHcaSwaRingSlots - kSwaWindow)) return 0;
                const int bs2 = (K / kCompressRatio) * kCompressRatio;
                if ((K % kCompressRatio) != 0 && (L - bs2) > kHcaCompRingSlots) {
                    K = bs2;
                }
            }
        }
        return K;
    }
};

} // namespace ernie55
