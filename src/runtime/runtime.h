#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "common/config.h"

namespace ernie55 {

// Max message sizes for collective staging buffers
constexpr size_t kSmallCollectiveMaxBytes = 1024 * 1024;          // 1 MB (single-launch fused up to B=64!)
constexpr size_t kLargeCollectiveMaxBytes = 32 * 1024 * 1024;     // 32 MB (2-shot NVLink + CE-DMA)
constexpr size_t kLargeSliceMaxBytes      = kLargeCollectiveMaxBytes / kQuadSize; // 8 MB per pair
constexpr int    kMaxCollectiveBlocks     = 64;                   // max CTAs per collective kernel
constexpr int    kNumPingPongSlots        = 2;
constexpr int    kDmaChunks               = 4;                    // full-duplex CE-DMA pipeline chunks

// Bump arena on a single GPU (zero runtime cudaMalloc)
struct GpuArena {
    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;

    void init(size_t bytes);
    void destroy();
    void reset() { offset = 0; }
    size_t used() const { return offset; }
    size_t save() const { return offset; }
    void restore(size_t mark) { offset = mark; }

    template <typename T>
    T* alloc(size_t count, size_t align = 256) {
        size_t off = (offset + align - 1) & ~(align - 1);
        size_t bytes = count * sizeof(T);
        if (off + bytes > capacity) {
            std::fprintf(stderr,
                         "GpuArena OOM: requested %zu bytes at off=%zu > cap=%zu\n",
                         bytes, off, capacity);
            std::abort();
        }
        offset = off + bytes;
        return reinterpret_cast<T*>(base + off);
    }
};

// Per-GPU collective staging & synchronization state (all pointers are P2P-accessible within quad)
struct CommBuffers {
    // Device buffers on THIS GPU (accessible by all 4 GPUs in same quad via NVLink2 P2P)
    // Small fused AR4/AR8/AG4 staging (2 ping-pong slots x 512 KB each)
    void* d_small_stage0[kNumPingPongSlots] = {nullptr, nullptr};
    void* d_small_stage1[kNumPingPongSlots] = {nullptr, nullptr};
    // Per-block intra-quad sync flags [2 phases][kMaxCollectiveBlocks]
    uint32_t* d_quad_flag0 = nullptr;
    uint32_t* d_quad_flag1 = nullptr;
    // Per-block monotonic epoch counters (for CUDA Graph capture/replay!)
    uint32_t* d_blk_epoch = nullptr;   // intra-quad stage0/stage1 epoch
    uint32_t* d_xquad_epoch = nullptr; // dedicated cross-quad host inbox epoch (always alternates 0/1!)

    // Large 2-shot NVLink + CE-DMA staging (2 microbatch slots x 8 MB each)
    void* d_large_local[kNumPingPongSlots] = {nullptr, nullptr};
    void* d_large_peer[kNumPingPongSlots]  = {nullptr, nullptr};
    void* d_large_full[kNumPingPongSlots]  = {nullptr, nullptr}; // 32 MB P2P mirror if input not P2P
    uint32_t* d_large_flag = nullptr; // [kMaxCollectiveBlocks]
    uint32_t* d_large_epoch = nullptr;
    uint32_t* d_rs_flag = nullptr;    // [kMaxCollectiveBlocks] dedicated to alt_stream async RS
    uint32_t* d_rs_epoch = nullptr;

    // Tiny vocab argmax / scalar reduction buffer (2 slots x 256 bytes)
    void* d_tiny_stage[kNumPingPongSlots] = {nullptr, nullptr};

    // Host NUMA-pinned mapped buffers (pointer pairs for cross-quad communication)
    // local_inbox: allocated on THIS GPU's NUMA node (peer writes via POSTED PCIe, I read locally)
    // remote_outbox: allocated on PEER GPU's NUMA node (I write via POSTED PCIe, peer reads locally)
    void* h_small_local_inbox[kNumPingPongSlots]   = {nullptr, nullptr};
    void* h_small_remote_outbox[kNumPingPongSlots] = {nullptr, nullptr};
    uint32_t* h_small_local_flag  = nullptr; // [kMaxCollectiveBlocks] on local NUMA
    uint32_t* h_small_remote_flag = nullptr; // [kMaxCollectiveBlocks] on remote NUMA

    // Large CE-DMA staging on host NUMA RAM (2 microbatch slots x 8 MB)
    void* h_large_local_inbox[kNumPingPongSlots]   = {nullptr, nullptr};
    void* h_large_remote_outbox[kNumPingPongSlots] = {nullptr, nullptr};
    std::atomic<uint32_t>* h_large_d2h_done[kNumPingPongSlots] = {nullptr, nullptr}; // host-side atomic or CUDA event

    // Tiny cross-quad host staging (2 slots x 256 bytes)
    void* h_tiny_local_inbox[kNumPingPongSlots]   = {nullptr, nullptr};
    void* h_tiny_remote_outbox[kNumPingPongSlots] = {nullptr, nullptr};
    uint32_t* h_tiny_local_flag  = nullptr;
    uint32_t* h_tiny_remote_flag = nullptr;
    uint32_t* d_tiny_epoch = nullptr;
};

struct GpuContext {
    int rank = 0;       // 0..7
    int quad = 0;       // 0 or 1
    int qrank = 0;      // 0..3 within quad
    int peer_rank = 0;  // rank ^ 4
    int numa_node = 0;  // 0 or 1

    cudaStream_t compute_stream = nullptr;
    cudaStream_t alt_stream     = nullptr;
    cudaStream_t d2h_stream     = nullptr;
    cudaStream_t h2d_stream     = nullptr;
    cublasHandle_t cublas       = nullptr;
    cublasHandle_t cublas_alt   = nullptr;

    cudaEvent_t ev_rs_ready[kNumPingPongSlots] = {nullptr, nullptr};
    cudaEvent_t ev_rs_done[kNumPingPongSlots]  = {nullptr, nullptr};
    cudaEvent_t ev_d2h_done[kNumPingPongSlots] = {nullptr, nullptr};
    cudaEvent_t ev_h2d_done[kNumPingPongSlots] = {nullptr, nullptr};
    cudaEvent_t ev_d2h_chunk[kNumPingPongSlots][kDmaChunks] = {};
    cudaEvent_t ev_h2d_chunk[kNumPingPongSlots][kDmaChunks] = {};
    cudaEvent_t ev_alt_done                    = nullptr;
    cudaEvent_t ev_alt_start                   = nullptr;

    CommBuffers comm;
    GpuArena scratch; // per-step scratch arena (reset between steps / microbatches)
};

// Peer table passed by value to collective kernels (4 GPUs in same quad)
struct QuadPeerTable {
    void* stage0[kQuadSize];
    void* stage1[kQuadSize];
    uint32_t* flag0[kQuadSize];
    uint32_t* flag1[kQuadSize];
    void* large_local[kQuadSize];
    void* large_full[kQuadSize];
    uint32_t* large_flag[kQuadSize];
    uint32_t* rs_flag[kQuadSize];
    void* tiny_stage[kQuadSize];
};

class DualQuadRuntime {
public:
    DualQuadRuntime() = default;
    ~DualQuadRuntime();

    DualQuadRuntime(const DualQuadRuntime&) = delete;
    DualQuadRuntime& operator=(const DualQuadRuntime&) = delete;

    // Initialize all 8 V100s, enable K4 NVLink2 P2P, allocate NUMA host staging, spawn 8 worker threads.
    void init(size_t scratch_arena_bytes_per_gpu = 1024ULL * 1024 * 1024);
    void destroy();

    // Run `fn(rank)` concurrently on all 8 NUMA-pinned worker threads and wait for completion.
    void run_all(const std::function<void(int)>& fn);

    // Lightweight spin barrier across all 8 worker threads (call ONLY from inside run_all).
    void host_barrier();

    // Sync compute_stream on all 8 GPUs.
    void sync_all_streams();

    // Set busy-spin mode (true during active inference, false when idle waiting for HTTP).
    void set_active_spin(bool active) { active_spin_.store(active, std::memory_order_release); }

    GpuContext& gpu(int rank) { return gpus_[rank]; }
    const GpuContext& gpu(int rank) const { return gpus_[rank]; }

    // Build peer table for a given quad & ping-pong slot (fast, pure pointer copy).
    QuadPeerTable quad_peers(int rank, int slot) const;

    // Helper: NUMA-pinned mapped host allocation (no libnuma dependency).
    static void* alloc_numa_mapped(size_t bytes, int numa_node);
    static void  free_numa_mapped(void* ptr, size_t bytes);

private:
    void worker_loop(int rank);

    bool initialized_ = false;
    GpuContext gpus_[kWorldSize];

    // Raw NUMA host slabs (1 per NUMA node) for clean teardown
    void* numa_slab_[kNumQuads] = {nullptr, nullptr};
    size_t numa_slab_bytes_[kNumQuads] = {0, 0};

    // Persistent 8-thread worker pool
    std::thread workers_[kWorldSize];
    std::atomic<bool> stop_{false};
    std::atomic<bool> active_spin_{true};
    std::atomic<uint64_t> task_epoch_{0};
    std::atomic<int> task_done_count_{0};
    const std::function<void(int)>* current_task_ = nullptr;
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;

    // Sense-reversing host barrier across the 8 workers
    std::atomic<int> bar_count_{0};
    std::atomic<uint64_t> bar_epoch_{0};
};

} // namespace ernie55
