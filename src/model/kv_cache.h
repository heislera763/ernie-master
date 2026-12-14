#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "common/config.h"
#include "common/cuda_utils.h"
#include "runtime/runtime.h"

namespace ernie55 {

// ============================================================================
// Per-GPU Unified 128-Token Paged KV Cache + Multi-Slot Ring Buffers + Snapshots
//
// Alignment beauty: kPageSize (128) == HCA kCompressRatio (128)!
// Each physical page `p` (1.067 MiB/GPU) stores:
//   - 6 MLA layers:  128 x 576 FP16 kv_cache + 128 x 128 FP16 idx_k_cache = 1,056 KiB
//   - 37 HCA layers: 1 x 512 FP16 comp_kv vector                          =    37 KiB
// Per active slot (up to 64 slots = 27.75 MiB/slot):
//   - 37 HCA layers: swa_ring[256, 512] FP16 (9.25 MiB) + comp_ring[256, 1024] FP16 (18.5 MiB)
// DSpark Draft slots (slots 0..7):
//   - 3 Draft stages: swa_ring[256, 512] FP16 (0.75 MiB/slot)
// Prefix SWA Snapshots (32 cached prefix checkpoints = 160 MiB):
//   - 37 HCA x 128 x 512 FP16 + 3 Draft x 128 x 512 FP16 = 5.0 MiB/snapshot (< 6 us restore!)
// ============================================================================
struct ModelKvCache {
    GpuArena arena;
    int max_context       = 0;
    int max_slots         = 0;
    int num_pages         = 0;
    int max_pages_per_seq = 0;
    int max_snapshots     = 0;

    // Unified physical page pools (indexed by phys_page in [0 .. num_pages-1])
    __half* mla_kv_pool[kNumMlaLayers]      = {}; // [num_pages * 128, 576] FP16
    __half* mla_idx_k_pool[kNumMlaLayers]   = {}; // [num_pages * 128, 128] FP16
    __half* hca_comp_kv_pool[kNumHcaLayers] = {}; // [num_pages, 512] FP16

    // Per-active-slot rolling rings (indexed by slot in [0 .. max_slots-1])
    __half* hca_swa_ring[kNumHcaLayers]     = {}; // [max_slots, 256, 512] FP16
    __half* hca_comp_ring[kNumHcaLayers]    = {}; // [max_slots, 256, 1024] FP16
    __half* draft_swa_ring[kDsparkNumStages]= {}; // [kDsparkMaxSlots, 256, 512] FP16

    // Cached 128-token SWA snapshots at page boundaries for zero-recompute shared-prefix hits!
    __half* prefix_hca_snap   = nullptr; // [max_snapshots, kNumHcaLayers, 128, 512] FP16
    __half* prefix_draft_snap = nullptr; // [max_snapshots, kDsparkNumStages, 128, 512] FP16

    // Device page table [max_slots, max_pages_per_seq] + pinned host mirror
    int32_t* d_page_table = nullptr;
    int32_t* h_page_table = nullptr;

    static constexpr size_t bytes_per_page() {
        return static_cast<size_t>(kNumMlaLayers) * kPageSize * (kMlaKvCacheDim + kIndexHeadDim) * sizeof(__half)
             + static_cast<size_t>(kNumHcaLayers) * kHcaHeadDim * sizeof(__half);
    }

    static size_t fixed_ring_and_meta_bytes(int slots, int pages_per_seq, int snaps) {
        size_t tot = 0;
        auto add = [&](size_t elems, size_t sz) {
            tot = align_up(tot, 256) + align_up(elems * sz, 256);
        };
        for (int i = 0; i < kNumHcaLayers; ++i) {
            add(static_cast<size_t>(slots) * kSlotHcaSwaRingSlots * kHcaHeadDim, sizeof(__half));
            add(static_cast<size_t>(slots) * kHcaCompRingSlots * (2 * kHcaHeadDim), sizeof(__half));
        }
        for (int i = 0; i < kDsparkNumStages; ++i) {
            add(static_cast<size_t>(kDsparkMaxSlots) * kDraftSwaRingSlots * kHcaHeadDim, sizeof(__half));
        }
        add(static_cast<size_t>(snaps) * kNumHcaLayers * kSwaWindow * kHcaHeadDim, sizeof(__half));
        add(static_cast<size_t>(snaps) * kDsparkNumStages * kSwaWindow * kHcaHeadDim, sizeof(__half));
        add(static_cast<size_t>(slots) * pages_per_seq, sizeof(int32_t));
        return tot + (8ULL << 20);
    }

    void init(int max_ctx, int slots, int pages, int snaps = kMaxPrefixSnapshots) {
        max_context       = max_ctx;
        max_slots         = slots;
        num_pages         = pages;
        max_pages_per_seq = (max_ctx + kPageSize - 1) / kPageSize + 2;
        max_snapshots     = snaps;

        size_t total = fixed_ring_and_meta_bytes(max_slots, max_pages_per_seq, max_snapshots);
        for (int i = 0; i < kNumMlaLayers; ++i) {
            total = align_up(total, 256) + align_up(static_cast<size_t>(num_pages) * kPageSize * kMlaKvCacheDim * sizeof(__half), 256);
            total = align_up(total, 256) + align_up(static_cast<size_t>(num_pages) * kPageSize * kIndexHeadDim * sizeof(__half), 256);
        }
        for (int i = 0; i < kNumHcaLayers; ++i) {
            total = align_up(total, 256) + align_up(static_cast<size_t>(num_pages) * kHcaHeadDim * sizeof(__half), 256);
        }
        total += 4ULL << 20;

        arena.init(total);
        for (int i = 0; i < kNumMlaLayers; ++i) {
            mla_kv_pool[i]    = arena.alloc<__half>(static_cast<size_t>(num_pages) * kPageSize * kMlaKvCacheDim);
            mla_idx_k_pool[i] = arena.alloc<__half>(static_cast<size_t>(num_pages) * kPageSize * kIndexHeadDim);
        }
        for (int i = 0; i < kNumHcaLayers; ++i) {
            hca_comp_kv_pool[i] = arena.alloc<__half>(static_cast<size_t>(num_pages) * kHcaHeadDim);
            hca_swa_ring[i]     = arena.alloc<__half>(static_cast<size_t>(max_slots) * kSlotHcaSwaRingSlots * kHcaHeadDim);
            hca_comp_ring[i]    = arena.alloc<__half>(static_cast<size_t>(max_slots) * kHcaCompRingSlots * (2 * kHcaHeadDim));
        }
        for (int i = 0; i < kDsparkNumStages; ++i) {
            draft_swa_ring[i] = arena.alloc<__half>(static_cast<size_t>(kDsparkMaxSlots) * kDraftSwaRingSlots * kHcaHeadDim);
        }
        prefix_hca_snap   = arena.alloc<__half>(static_cast<size_t>(max_snapshots) * kNumHcaLayers * kSwaWindow * kHcaHeadDim);
        prefix_draft_snap = arena.alloc<__half>(static_cast<size_t>(max_snapshots) * kDsparkNumStages * kSwaWindow * kHcaHeadDim);
        d_page_table      = arena.alloc<int32_t>(static_cast<size_t>(max_slots) * max_pages_per_seq);
        CHECK_CUDA(cudaMemset(d_page_table, 0, static_cast<size_t>(max_slots) * max_pages_per_seq * sizeof(int32_t)));
        CHECK_CUDA(cudaHostAlloc(&h_page_table, static_cast<size_t>(max_slots) * max_pages_per_seq * sizeof(int32_t), cudaHostAllocDefault));
        std::memset(h_page_table, 0, static_cast<size_t>(max_slots) * max_pages_per_seq * sizeof(int32_t));
    }

    void destroy() {
        if (h_page_table) {
            cudaFreeHost(h_page_table);
            h_page_table = nullptr;
        }
        arena.destroy();
        max_context = max_slots = num_pages = max_pages_per_seq = max_snapshots = 0;
    }
};

// ============================================================================
// Host-Side Paged KV Allocator + 128-Token Radix Block Cache + SWA Snapshot LRU
// ============================================================================
inline uint64_t hash_kv_block_128(uint64_t parent_hash, const int32_t* toks_128) {
    uint64_t h = parent_hash ^ 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < kPageSize; ++i) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(toks_128[i])) + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        h ^= (x ^ (x >> 31)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h ? h : 1ULL;
}

class PagedKvManager {
public:
    struct CachedBlock {
        uint64_t key = 0;
        uint64_t parent_key = 0;
        int32_t  phys_page = -1;
        int32_t  snap_id = -1;      // -1 => no SWA snapshot stored at end of this block
        int32_t  child_count = 0;
        uint64_t last_used = 0;
        std::array<int32_t, kPageSize> tokens{};
    };

    struct SlotState {
        bool in_use = false;
        std::vector<int32_t> pages;       // logical block -> phys_page
        std::vector<uint64_t> block_keys; // 0 if partial/uncached, else radix key
        int committed_blocks = 0;
    };

    void init(int max_slots, int num_pages, int max_pages_per_seq, int max_snapshots) {
        max_slots_ = max_slots;
        num_pages_ = num_pages;
        max_pages_per_seq_ = max_pages_per_seq;
        max_snapshots_ = max_snapshots;
        tick_ = 1;
        slots_.assign(max_slots_, SlotState{});
        ref_count_.assign(num_pages_, 0);
        page_to_key_.assign(num_pages_, 0);
        free_pages_.clear();
        free_pages_.reserve(num_pages_);
        for (int p = num_pages_ - 1; p >= 0; --p) free_pages_.push_back(p);
        snap_owner_key_.assign(max_snapshots_, 0);
        snap_last_used_.assign(max_snapshots_, 0);
        snap_has_draft_.assign(max_snapshots_, 0);
        blocks_.clear();
    }

    struct KvUsageStats {
        int total_pages = 0;
        int active_pages = 0;   // pinned by currently running slots (ref_count > 0)
        int cached_pages = 0;   // unpinned warm prefix-cache pages (evictable!)
        int free_pages = 0;     // completely free pages
        int snapshots_used = 0; // active SWA snapshot slots
        int snapshots_max = 0;
        int active_slots = 0;
    };

    KvUsageStats usage_stats() const {
        KvUsageStats st{};
        st.total_pages = num_pages_;
        st.snapshots_max = max_snapshots_;
        for (int p = 0; p < num_pages_; ++p) {
            if (ref_count_[p] > 0) {
                ++st.active_pages;
            } else if (page_to_key_[p] != 0) {
                ++st.cached_pages;
            } else {
                ++st.free_pages;
            }
        }
        for (uint64_t k : snap_owner_key_) {
            if (k != 0) ++st.snapshots_used;
        }
        for (const auto& s : slots_) {
            if (s.in_use) ++st.active_slots;
        }
        return st;
    }

    // Recycle any superseded intermediate linear turn snapshot inside [sys_snap_blk + 1, new_end_blk)
    // so a multi-turn conversation only retains its latest turn snapshot (plus shared branching roots)!
    void recycle_prior_turn_snapshots(int slot_id, int sys_snap_blk, int new_end_blk) {
        if (slot_id < 0 || slot_id >= max_slots_) return;
        const auto& sl = slots_[slot_id];
        const int start_b = std::max(0, sys_snap_blk + 1);
        const int stop_b = std::min(new_end_blk, static_cast<int>(sl.block_keys.size()));
        for (int b = start_b; b < stop_b; ++b) {
            uint64_t key = sl.block_keys[b];
            if (key == 0) continue;
            auto it = blocks_.find(key);
            if (it == blocks_.end()) continue;
            // Keep shared branching prefixes (child_count > 1); recycle linear superseded turn snapshots!
            if (it->second.snap_id >= 0 && it->second.child_count <= 1) {
                int old_sid = it->second.snap_id;
                snap_owner_key_[old_sid] = 0;
                snap_last_used_[old_sid] = 0;
                snap_has_draft_[old_sid] = 0;
                it->second.snap_id = -1;
            }
        }
    }

    int max_slots() const { return max_slots_; }
    int num_pages() const { return num_pages_; }
    int free_or_evictable_pages() const {
        int evictable = 0;
        for (int r : ref_count_) if (r == 0) ++evictable;
        return evictable;
    }
    int active_slots() const {
        int n = 0;
        for (const auto& s : slots_) if (s.in_use) ++n;
        return n;
    }

    int acquire_slot() {
        for (int s = 0; s < max_slots_; ++s) {
            if (!slots_[s].in_use) {
                slots_[s].in_use = true;
                slots_[s].pages.clear();
                slots_[s].block_keys.clear();
                slots_[s].committed_blocks = 0;
                return s;
            }
        }
        return -1;
    }

    void release_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= max_slots_ || !slots_[slot_id].in_use) return;
        auto& sl = slots_[slot_id];
        for (int32_t p : sl.pages) {
            if (p >= 0 && p < num_pages_) {
                if (ref_count_[p] > 0) --ref_count_[p];
                if (ref_count_[p] == 0 && page_to_key_[p] == 0) {
                    free_pages_.push_back(p);
                }
            }
        }
        sl.pages.clear();
        sl.block_keys.clear();
        sl.committed_blocks = 0;
        sl.in_use = false;
    }

    void clear_unpinned_cache() {
        // Evict all blocks with ref_count == 0 (in leaf-first loops)
        bool progress = true;
        while (progress) {
            progress = false;
            for (auto it = blocks_.begin(); it != blocks_.end(); ) {
                int p = it->second.phys_page;
                if (ref_count_[p] == 0 && it->second.child_count == 0) {
                    if (it->second.snap_id >= 0) {
                        snap_owner_key_[it->second.snap_id] = 0;
                        snap_last_used_[it->second.snap_id] = 0;
                        snap_has_draft_[it->second.snap_id] = 0;
                    }
                    uint64_t pk = it->second.parent_key;
                    page_to_key_[p] = 0;
                    free_pages_.push_back(p);
                    it = blocks_.erase(it);
                    if (pk != 0) {
                        auto pit = blocks_.find(pk);
                        if (pit != blocks_.end() && pit->second.child_count > 0) --pit->second.child_count;
                    }
                    progress = true;
                } else {
                    ++it;
                }
            }
        }
    }

    // Match longest block-aligned prefix with an intact SWA snapshot (zero recompute!)
    // Also returns `out_promote_snap_blk` (>= 0) if a deeper cached prefix matched without a snapshot yet.
    int match_prefix(const std::vector<int32_t>& prompt,
                     std::vector<int32_t>& out_pages,
                     std::vector<uint64_t>& out_keys,
                     int& out_snap_id,
                     bool& out_snap_has_draft,
                     int& out_promote_snap_blk) {
        out_pages.clear();
        out_keys.clear();
        out_snap_id = -1;
        out_snap_has_draft = false;
        out_promote_snap_blk = -1;

        const int P = static_cast<int>(prompt.size());
        const int max_full_blks = (P > 1) ? ((P - 1) / kPageSize) : 0; // always keep >= 1 token for final logits!
        if (max_full_blks <= 0) return 0;

        uint64_t parent = 0;
        std::vector<int32_t> tmp_pages;
        std::vector<uint64_t> tmp_keys;
        int best_snap_blks = 0;
        int best_snap_id = -1;
        int deepest_matched = 0;

        for (int b = 0; b < max_full_blks; ++b) {
            const int32_t* ptr = prompt.data() + b * kPageSize;
            uint64_t key = hash_kv_block_128(parent, ptr);
            auto it = blocks_.find(key);
            if (it == blocks_.end() || std::memcmp(it->second.tokens.data(), ptr, kPageSize * sizeof(int32_t)) != 0) {
                break;
            }
            it->second.last_used = ++tick_;
            tmp_pages.push_back(it->second.phys_page);
            tmp_keys.push_back(key);
            deepest_matched = b + 1;
            if (it->second.snap_id >= 0) {
                best_snap_blks = b + 1;
                best_snap_id = it->second.snap_id;
                snap_last_used_[best_snap_id] = tick_;
            }
            parent = key;
        }

        if (deepest_matched > best_snap_blks) {
            out_promote_snap_blk = deepest_matched - 1;
        }
        if (best_snap_blks > 0) {
            out_pages.assign(tmp_pages.begin(), tmp_pages.begin() + best_snap_blks);
            out_keys.assign(tmp_keys.begin(), tmp_keys.begin() + best_snap_blks);
            out_snap_id = best_snap_id;
            out_snap_has_draft = (best_snap_id >= 0 && snap_has_draft_[best_snap_id] != 0);
        }
        return best_snap_blks * kPageSize;
    }

    void mark_snapshot_has_draft(int snap_id, bool has_draft) {
        if (snap_id >= 0 && snap_id < max_snapshots_) {
            snap_has_draft_[snap_id] = has_draft ? 1 : 0;
        }
    }

    // Bind matched prefix pages to an acquired slot (increments ref_counts!)
    void attach_prefix_to_slot(int slot_id,
                               const std::vector<int32_t>& pages,
                               const std::vector<uint64_t>& keys) {
        auto& sl = slots_[slot_id];
        sl.pages = pages;
        sl.block_keys = keys;
        sl.committed_blocks = static_cast<int>(pages.size());
        for (int32_t p : pages) ++ref_count_[p];
    }

    // Allocate physical pages for slot_id up to `seq_len` tokens. Returns false if pool is full.
    bool ensure_pages_for_length(int slot_id, int seq_len) {
        auto& sl = slots_[slot_id];
        int need_blks = (seq_len + kPageSize - 1) / kPageSize;
        if (need_blks > max_pages_per_seq_) return false;
        while (static_cast<int>(sl.pages.size()) < need_blks) {
            int32_t p = alloc_one_page();
            if (p < 0) return false;
            ++ref_count_[p];
            sl.pages.push_back(p);
            sl.block_keys.push_back(0);
        }
        return true;
    }

    // Register a newly completed 128-token block into the radix cache, optionally allocating a snapshot slot!
    // Returns assigned snap_id (>= 0) if caller should invoke GPU save_prefix_snapshot, else -1.
    int commit_full_block(int slot_id, int blk_idx, const int32_t* toks_128, bool want_snapshot) {
        auto& sl = slots_[slot_id];
        if (blk_idx < 0 || blk_idx >= static_cast<int>(sl.pages.size())) return -1;
        if (sl.block_keys[blk_idx] != 0) {
            // Already registered (e.g. attached prefix); optionally upgrade with snapshot if missing!
            auto it = blocks_.find(sl.block_keys[blk_idx]);
            if (it != blocks_.end()) {
                it->second.last_used = ++tick_;
                if (want_snapshot && it->second.snap_id < 0) {
                    int sid = alloc_snapshot_slot(it->second.key);
                    it->second.snap_id = sid;
                    return sid;
                }
            }
            return -1;
        }

        uint64_t parent_key = (blk_idx > 0) ? sl.block_keys[blk_idx - 1] : 0ULL;
        if (blk_idx > 0 && parent_key == 0ULL) return -1; // parent wasn't cached
        uint64_t key = hash_kv_block_128(parent_key, toks_128);
        int32_t cur_page = sl.pages[blk_idx];

        auto existing = blocks_.find(key);
        if (existing != blocks_.end()) {
            // Another concurrent request already cached this exact block! Deduplicate to its page!
            if (std::memcmp(existing->second.tokens.data(), toks_128, kPageSize * sizeof(int32_t)) == 0) {
                int32_t shared_p = existing->second.phys_page;
                if (shared_p != cur_page) {
                    ++ref_count_[shared_p];
                    if (ref_count_[cur_page] > 0) --ref_count_[cur_page];
                    if (ref_count_[cur_page] == 0 && page_to_key_[cur_page] == 0) {
                        free_pages_.push_back(cur_page);
                    }
                    sl.pages[blk_idx] = shared_p;
                }
                sl.block_keys[blk_idx] = key;
                existing->second.last_used = ++tick_;
                if (want_snapshot && existing->second.snap_id < 0) {
                    int sid = alloc_snapshot_slot(key);
                    existing->second.snap_id = sid;
                    return sid;
                }
                return -1;
            }
            // Rare hash collision with different tokens: leave uncached cleanly
            return -1;
        }

        CachedBlock cb{};
        cb.key = key;
        cb.parent_key = parent_key;
        cb.phys_page = cur_page;
        cb.snap_id = want_snapshot ? alloc_snapshot_slot(key) : -1;
        cb.child_count = 0;
        cb.last_used = ++tick_;
        std::memcpy(cb.tokens.data(), toks_128, kPageSize * sizeof(int32_t));
        blocks_.emplace(key, cb);
        page_to_key_[cur_page] = key;
        if (parent_key != 0) {
            auto pit = blocks_.find(parent_key);
            if (pit != blocks_.end()) ++pit->second.child_count;
        }
        sl.block_keys[blk_idx] = key;
        sl.committed_blocks = std::max(sl.committed_blocks, blk_idx + 1);
        return cb.snap_id;
    }

    const std::vector<int32_t>& slot_pages(int slot_id) const { return slots_[slot_id].pages; }

private:
    int32_t alloc_one_page() {
        if (!free_pages_.empty()) {
            int32_t p = free_pages_.back();
            free_pages_.pop_back();
            return p;
        }
        // Evict LRU unpinned leaf block!
        uint64_t best_key = 0;
        uint64_t oldest_tick = UINT64_MAX;
        for (const auto& kv : blocks_) {
            const auto& cb = kv.second;
            if (ref_count_[cb.phys_page] == 0 && cb.child_count == 0 && cb.last_used < oldest_tick) {
                oldest_tick = cb.last_used;
                best_key = cb.key;
            }
        }
        if (best_key == 0) return -1;
        auto it = blocks_.find(best_key);
        int32_t p = it->second.phys_page;
        uint64_t pk = it->second.parent_key;
        if (it->second.snap_id >= 0) {
            snap_owner_key_[it->second.snap_id] = 0;
            snap_last_used_[it->second.snap_id] = 0;
            snap_has_draft_[it->second.snap_id] = 0;
        }
        page_to_key_[p] = 0;
        blocks_.erase(it);
        if (pk != 0) {
            auto pit = blocks_.find(pk);
            if (pit != blocks_.end() && pit->second.child_count > 0) --pit->second.child_count;
        }
        return p;
    }

    int alloc_snapshot_slot(uint64_t owner_key) {
        if (max_snapshots_ <= 0) return -1;
        // Free slot first
        for (int i = 0; i < max_snapshots_; ++i) {
            if (snap_owner_key_[i] == 0) {
                snap_owner_key_[i] = owner_key;
                snap_last_used_[i] = ++tick_;
                snap_has_draft_[i] = 0;
                return i;
            }
        }
        // LRU evict oldest snapshot (does NOT evict its KV page!)
        int best = 0;
        uint64_t oldest = snap_last_used_[0];
        for (int i = 1; i < max_snapshots_; ++i) {
            if (snap_last_used_[i] < oldest) {
                oldest = snap_last_used_[i];
                best = i;
            }
        }
        uint64_t old_key = snap_owner_key_[best];
        auto it = blocks_.find(old_key);
        if (it != blocks_.end() && it->second.snap_id == best) {
            it->second.snap_id = -1;
        }
        snap_owner_key_[best] = owner_key;
        snap_last_used_[best] = ++tick_;
        snap_has_draft_[best] = 0;
        return best;
    }

    int max_slots_ = 0;
    int num_pages_ = 0;
    int max_pages_per_seq_ = 0;
    int max_snapshots_ = 0;
    uint64_t tick_ = 1;
    std::vector<SlotState> slots_;
    std::vector<int> ref_count_;
    std::vector<uint64_t> page_to_key_;
    std::vector<int32_t> free_pages_;
    std::vector<uint64_t> snap_owner_key_;
    std::vector<uint64_t> snap_last_used_;
    std::vector<uint8_t> snap_has_draft_;
    std::unordered_map<uint64_t, CachedBlock> blocks_;
};

} // namespace ernie55
