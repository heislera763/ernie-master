#include "runtime/runtime.h"
#include "common/cuda_utils.h"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ernie55 {

namespace {
constexpr int kMpolBind = 2;
constexpr unsigned kMpolMfStrict = 1u << 0;
constexpr unsigned kMpolMfMove   = 1u << 1;

void pin_thread_to_numa(int numa_node, int local_idx) {
    cpu_set_t set;
    CPU_ZERO(&set);
    // Socket 0 (NUMA 0): CPUs 0..21, 44..65
    // Socket 1 (NUMA 1): CPUs 22..43, 66..87
    // Spread the 4 GPU threads across distinct physical cores on their local socket.
    int base_core = (numa_node == 0) ? 0 : 22;
    int core = base_core + local_idx * 4;
    CPU_SET(core, &set);
    // Also allow sibling cores in same NUMA node? No — pinning 1:1 to a dedicated
    // physical core eliminates scheduler migration jitter during spin-wait!
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}
} // namespace

void GpuArena::init(size_t bytes) {
    capacity = align_up(bytes, 4096);
    offset = 0;
    CHECK_CUDA(cudaMalloc(&base, capacity));
}

void GpuArena::destroy() {
    if (base) {
        cudaFree(base);
        base = nullptr;
    }
    capacity = 0;
    offset = 0;
}

void* DualQuadRuntime::alloc_numa_mapped(size_t bytes, int numa_node) {
    size_t aligned = align_up(bytes, 2ULL * 1024 * 1024);
    void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        std::perror("mmap");
        std::abort();
    }
    unsigned long nodemask = 1UL << numa_node;
    long rc = syscall(SYS_mbind, ptr, aligned, kMpolBind, &nodemask, 64UL,
                      kMpolMfStrict | kMpolMfMove);
    if (rc != 0) {
        std::perror("mbind (continuing with default NUMA policy)");
    }
    std::memset(ptr, 0, aligned);
    CHECK_CUDA(cudaHostRegister(ptr, aligned,
                                cudaHostRegisterMapped | cudaHostRegisterPortable));
    return ptr;
}

void DualQuadRuntime::free_numa_mapped(void* ptr, size_t bytes) {
    if (!ptr) return;
    size_t aligned = align_up(bytes, 2ULL * 1024 * 1024);
    cudaHostUnregister(ptr);
    munmap(ptr, aligned);
}

DualQuadRuntime::~DualQuadRuntime() {
    destroy();
}

void DualQuadRuntime::init(size_t scratch_arena_bytes_per_gpu) {
    if (initialized_) return;

    int dev_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_count));
    if (dev_count < kWorldSize) {
        std::fprintf(stderr, "Expected %d GPUs, found %d\n", kWorldSize, dev_count);
        std::abort();
    }

    // 1. Enable K4 NVLink2 P2P inside Quad 0 (0..3) and Quad 1 (4..7)
    for (int q = 0; q < kNumQuads; ++q) {
        int base = q * kQuadSize;
        for (int i = 0; i < kQuadSize; ++i) {
            CHECK_CUDA(cudaSetDevice(base + i));
            for (int j = 0; j < kQuadSize; ++j) {
                if (i == j) continue;
                int can_access = 0;
                CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, base + i, base + j));
                if (!can_access) {
                    std::fprintf(stderr, "NVLink P2P unavailable between GPU %d and %d\n",
                                 base + i, base + j);
                    std::abort();
                }
                cudaError_t err = cudaDeviceEnablePeerAccess(base + j, 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    CHECK_CUDA(err);
                }
                cudaGetLastError();
            }
        }
    }

    // 2. Allocate 1 contiguous NUMA-pinned mapped host slab per socket
    // Per GPU inbox layout on its local NUMA node:
    //   - 2 x 128 KB small AR8 inbox (1/4 of 512 KB)
    //   - 2 x 8 MB large CE-DMA inbox
    //   - 2 x 1024 B tiny inbox (256B Phase 1 + 256B scratch + 256B local tmp + pad)
    //   - 8 KB flags (small + tiny + padding)
    constexpr size_t kSmallInboxBytes = kSmallCollectiveMaxBytes / kQuadSize; // 128 KB
    constexpr size_t kTinyBytes = 1024;
    const size_t per_gpu_host_bytes =
        align_up(kNumPingPongSlots * kSmallInboxBytes +
                 kNumPingPongSlots * kLargeSliceMaxBytes +
                 kNumPingPongSlots * kTinyBytes + 8192,
                 4096);
    for (int q = 0; q < kNumQuads; ++q) {
        numa_slab_bytes_[q] = per_gpu_host_bytes * kQuadSize;
        numa_slab_[q] = alloc_numa_mapped(numa_slab_bytes_[q], q);
    }

    // 3. Initialize per-GPU streams, cuBLAS, comm buffers, and scratch arena
    for (int r = 0; r < kWorldSize; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        auto& g = gpus_[r];
        g.rank = r;
        g.quad = quad_of(r);
        g.qrank = quad_local_rank(r);
        g.peer_rank = cross_quad_peer(r);
        g.numa_node = g.quad;

        int lo_prio = 0, hi_prio = 0;
        CHECK_CUDA(cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio));
        CHECK_CUDA(cudaStreamCreateWithPriority(&g.compute_stream, cudaStreamNonBlocking, hi_prio));
        CHECK_CUDA(cudaStreamCreateWithPriority(&g.alt_stream, cudaStreamNonBlocking, hi_prio));
        CHECK_CUDA(cudaStreamCreateWithPriority(&g.d2h_stream, cudaStreamNonBlocking, lo_prio));
        CHECK_CUDA(cudaStreamCreateWithPriority(&g.h2d_stream, cudaStreamNonBlocking, lo_prio));

        CHECK_CUBLAS(cublasCreate(&g.cublas));
        CHECK_CUBLAS(cublasSetStream(g.cublas, g.compute_stream));
        CHECK_CUBLAS(cublasSetMathMode(g.cublas, CUBLAS_TENSOR_OP_MATH));

        CHECK_CUBLAS(cublasCreate(&g.cublas_alt));
        CHECK_CUBLAS(cublasSetStream(g.cublas_alt, g.alt_stream));
        CHECK_CUBLAS(cublasSetMathMode(g.cublas_alt, CUBLAS_TENSOR_OP_MATH));

        for (int s = 0; s < kNumPingPongSlots; ++s) {
            CHECK_CUDA(cudaEventCreateWithFlags(&g.ev_rs_ready[s], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(&g.ev_rs_done[s], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(&g.ev_d2h_done[s], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(&g.ev_h2d_done[s], cudaEventDisableTiming));
            for (int c = 0; c < kDmaChunks; ++c) {
                CHECK_CUDA(cudaEventCreateWithFlags(&g.ev_d2h_chunk[s][c], cudaEventDisableTiming));
                CHECK_CUDA(cudaEventCreateWithFlags(&g.ev_h2d_chunk[s][c], cudaEventDisableTiming));
            }
        }
        CHECK_CUDA(cudaEventCreateWithFlags(&g.ev_alt_done, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&g.ev_alt_start, cudaEventDisableTiming));

        // Device collective staging buffers
        for (int s = 0; s < kNumPingPongSlots; ++s) {
            CHECK_CUDA(cudaMalloc(&g.comm.d_small_stage0[s], kSmallCollectiveMaxBytes));
            CHECK_CUDA(cudaMalloc(&g.comm.d_small_stage1[s], kSmallCollectiveMaxBytes));
            CHECK_CUDA(cudaMalloc(&g.comm.d_large_local[s], kLargeSliceMaxBytes));
            CHECK_CUDA(cudaMalloc(&g.comm.d_large_peer[s], kLargeSliceMaxBytes));
            CHECK_CUDA(cudaMalloc(&g.comm.d_large_full[s], kLargeCollectiveMaxBytes));
            CHECK_CUDA(cudaMalloc(&g.comm.d_tiny_stage[s], kTinyBytes));
            CHECK_CUDA(cudaMemset(g.comm.d_small_stage0[s], 0, kSmallCollectiveMaxBytes));
            CHECK_CUDA(cudaMemset(g.comm.d_small_stage1[s], 0, kSmallCollectiveMaxBytes));
            CHECK_CUDA(cudaMemset(g.comm.d_tiny_stage[s], 0, kTinyBytes));
        }
        CHECK_CUDA(cudaMalloc(&g.comm.d_quad_flag0, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&g.comm.d_quad_flag1, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&g.comm.d_blk_epoch, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&g.comm.d_xquad_epoch, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&g.comm.d_large_flag, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&g.comm.d_large_epoch, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&g.comm.d_rs_flag, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&g.comm.d_rs_epoch, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&g.comm.d_tiny_epoch, sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(g.comm.d_quad_flag0, 0, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(g.comm.d_quad_flag1, 0, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(g.comm.d_blk_epoch, 0, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(g.comm.d_xquad_epoch, 0, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(g.comm.d_large_flag, 0, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(g.comm.d_large_epoch, 0, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(g.comm.d_rs_flag, 0, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(g.comm.d_rs_epoch, 0, kMaxCollectiveBlocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(g.comm.d_tiny_epoch, 0, sizeof(uint32_t)));

        // Slice local NUMA host inbox for this GPU
        uint8_t* hbase = static_cast<uint8_t*>(numa_slab_[g.quad]) +
                         static_cast<size_t>(g.qrank) * per_gpu_host_bytes;
        size_t hoff = 0;
        for (int s = 0; s < kNumPingPongSlots; ++s) {
            g.comm.h_small_local_inbox[s] = hbase + hoff;
            hoff += kSmallInboxBytes;
        }
        for (int s = 0; s < kNumPingPongSlots; ++s) {
            g.comm.h_large_local_inbox[s] = hbase + hoff;
            hoff += kLargeSliceMaxBytes;
        }
        for (int s = 0; s < kNumPingPongSlots; ++s) {
            g.comm.h_tiny_local_inbox[s] = hbase + hoff;
            hoff += kTinyBytes;
        }
        g.comm.h_small_local_flag = reinterpret_cast<uint32_t*>(hbase + hoff);
        hoff += align_up(kMaxCollectiveBlocks * sizeof(uint32_t), 256);
        g.comm.h_tiny_local_flag = reinterpret_cast<uint32_t*>(hbase + hoff);

        // Scratch arena
        if (scratch_arena_bytes_per_gpu > 0) {
            g.scratch.init(scratch_arena_bytes_per_gpu);
        }
    }

    // 4. Wire cross-quad remote outboxes (each GPU writes to peer's local inbox!)
    for (int r = 0; r < kWorldSize; ++r) {
        auto& g = gpus_[r];
        auto& p = gpus_[g.peer_rank];
        for (int s = 0; s < kNumPingPongSlots; ++s) {
            g.comm.h_small_remote_outbox[s] = p.comm.h_small_local_inbox[s];
            g.comm.h_large_remote_outbox[s] = p.comm.h_large_local_inbox[s];
            g.comm.h_tiny_remote_outbox[s]  = p.comm.h_tiny_local_inbox[s];
        }
        g.comm.h_small_remote_flag = p.comm.h_small_local_flag;
        g.comm.h_tiny_remote_flag  = p.comm.h_tiny_local_flag;
    }

    // 5. Launch 8 persistent NUMA-pinned worker threads
    stop_.store(false, std::memory_order_release);
    task_epoch_.store(0, std::memory_order_release);
    task_done_count_.store(0, std::memory_order_release);
    for (int r = 0; r < kWorldSize; ++r) {
        workers_[r] = std::thread(&DualQuadRuntime::worker_loop, this, r);
    }

    initialized_ = true;
}

void DualQuadRuntime::destroy() {
    if (!initialized_) return;
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(wake_mu_);
        task_epoch_.fetch_add(1, std::memory_order_acq_rel);
    }
    wake_cv_.notify_all();
    for (int r = 0; r < kWorldSize; ++r) {
        if (workers_[r].joinable()) workers_[r].join();
    }

    for (int r = 0; r < kWorldSize; ++r) {
        cudaSetDevice(r);
        auto& g = gpus_[r];
        g.scratch.destroy();
        for (int s = 0; s < kNumPingPongSlots; ++s) {
            cudaFree(g.comm.d_small_stage0[s]);
            cudaFree(g.comm.d_small_stage1[s]);
            cudaFree(g.comm.d_large_local[s]);
            cudaFree(g.comm.d_large_peer[s]);
            cudaFree(g.comm.d_large_full[s]);
            cudaFree(g.comm.d_tiny_stage[s]);
            cudaEventDestroy(g.ev_rs_ready[s]);
            cudaEventDestroy(g.ev_rs_done[s]);
            cudaEventDestroy(g.ev_d2h_done[s]);
            cudaEventDestroy(g.ev_h2d_done[s]);
            for (int c = 0; c < kDmaChunks; ++c) {
                cudaEventDestroy(g.ev_d2h_chunk[s][c]);
                cudaEventDestroy(g.ev_h2d_chunk[s][c]);
            }
        }
        cudaFree(g.comm.d_quad_flag0);
        cudaFree(g.comm.d_quad_flag1);
        cudaFree(g.comm.d_blk_epoch);
        cudaFree(g.comm.d_xquad_epoch);
        cudaFree(g.comm.d_large_flag);
        cudaFree(g.comm.d_large_epoch);
        cudaFree(g.comm.d_rs_flag);
        cudaFree(g.comm.d_rs_epoch);
        cudaFree(g.comm.d_tiny_epoch);
        cudaEventDestroy(g.ev_alt_done);
        cudaEventDestroy(g.ev_alt_start);
        if (g.cublas) cublasDestroy(g.cublas);
        if (g.cublas_alt) cublasDestroy(g.cublas_alt);
        if (g.compute_stream) cudaStreamDestroy(g.compute_stream);
        if (g.alt_stream) cudaStreamDestroy(g.alt_stream);
        if (g.d2h_stream) cudaStreamDestroy(g.d2h_stream);
        if (g.h2d_stream) cudaStreamDestroy(g.h2d_stream);
    }

    for (int q = 0; q < kNumQuads; ++q) {
        free_numa_mapped(numa_slab_[q], numa_slab_bytes_[q]);
        numa_slab_[q] = nullptr;
        numa_slab_bytes_[q] = 0;
    }

    initialized_ = false;
}

void DualQuadRuntime::worker_loop(int rank) {
    pin_thread_to_numa(quad_of(rank), quad_local_rank(rank));
    CHECK_CUDA(cudaSetDevice(rank));

    uint64_t seen_epoch = 0;
    while (true) {
        uint64_t cur = task_epoch_.load(std::memory_order_acquire);
        if (cur == seen_epoch) {
            if (active_spin_.load(std::memory_order_relaxed)) {
                int spins = 0;
                while ((cur = task_epoch_.load(std::memory_order_acquire)) == seen_epoch) {
                    if (++spins < 4000) {
                        __builtin_ia32_pause();
                    } else if (!active_spin_.load(std::memory_order_relaxed)) {
                        break;
                    } else {
                        std::this_thread::yield();
                    }
                }
            }
            if (cur == seen_epoch) {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [&] {
                    return task_epoch_.load(std::memory_order_acquire) != seen_epoch ||
                           stop_.load(std::memory_order_acquire);
                });
                cur = task_epoch_.load(std::memory_order_acquire);
            }
        }
        if (stop_.load(std::memory_order_acquire)) break;
        seen_epoch = cur;

        (*current_task_)(rank);

        task_done_count_.fetch_add(1, std::memory_order_release);
    }
}

void DualQuadRuntime::run_all(const std::function<void(int)>& fn) {
    current_task_ = &fn;
    task_done_count_.store(0, std::memory_order_relaxed);
    if (active_spin_.load(std::memory_order_relaxed)) {
        task_epoch_.fetch_add(1, std::memory_order_release);
        wake_cv_.notify_all();
    } else {
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            task_epoch_.fetch_add(1, std::memory_order_release);
        }
        wake_cv_.notify_all();
    }
    while (task_done_count_.load(std::memory_order_acquire) < kWorldSize) {
        __builtin_ia32_pause();
    }
    current_task_ = nullptr;
}

void DualQuadRuntime::host_barrier() {
    uint64_t epoch = bar_epoch_.load(std::memory_order_relaxed);
    if (bar_count_.fetch_add(1, std::memory_order_acq_rel) == kWorldSize - 1) {
        bar_count_.store(0, std::memory_order_relaxed);
        bar_epoch_.store(epoch + 1, std::memory_order_release);
    } else {
        while (bar_epoch_.load(std::memory_order_acquire) == epoch) {
            __builtin_ia32_pause();
        }
    }
}

void DualQuadRuntime::sync_all_streams() {
    run_all([&](int r) {
        CHECK_CUDA(cudaStreamSynchronize(gpus_[r].compute_stream));
    });
}

QuadPeerTable DualQuadRuntime::quad_peers(int rank, int slot) const {
    QuadPeerTable t{};
    int base = quad_of(rank) * kQuadSize;
    for (int i = 0; i < kQuadSize; ++i) {
        const auto& c = gpus_[base + i].comm;
        t.stage0[i]      = c.d_small_stage0[slot];
        t.stage1[i]      = c.d_small_stage1[slot];
        t.flag0[i]       = c.d_quad_flag0;
        t.flag1[i]       = c.d_quad_flag1;
        t.large_local[i] = c.d_large_local[slot];
        t.large_full[i]  = c.d_large_full[slot];
        t.large_flag[i]  = c.d_large_flag;
        t.rs_flag[i]     = c.d_rs_flag;
        t.tiny_stage[i]  = c.d_tiny_stage[slot];
    }
    return t;
}

} // namespace ernie55
