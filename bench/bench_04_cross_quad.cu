// Phase 0 Bench 4: Cross-Quad Interconnect Characterization (GPUs 0..3 <-> GPUs 4..7)
// Compares ALL 4 cross-quad transport mechanisms on dual-socket Xeon E5-2696 v4 (PCIe Gen3 x8 + QPI):
//   M1: cudaMemcpyPeerAsync (check if P2P across QPI is supported/fast)
//   M2: cudaMemcpyAsync D2H -> NUMA-pinned host -> H2D (1 pair vs 4 simultaneous pairs, uni & bidir)
//   M3a: GPU Zero-Copy mapped host (write LOCAL NUMA, remote GPU reads over QPI)
//   M3b: GPU Zero-Copy mapped host (POSTED write to REMOTE NUMA over QPI, local GPU reads LOCAL NUMA!)
//   M4: GPU local-NUMA zero-copy + 4 AVX2+F16C CPU threads summing across QPI (ZERO remote PCIe reads!)
// Plus full 8-GPU Dual-Quad AllReduce timing (64KB, 128KB, 16MB, 32MB)!
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstring>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t _err_ = (x); if (_err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err_)); exit(1); } } while(0)

static void pin_thread_cpu(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void* alloc_numa_pinned(size_t bytes, int numa_node) {
  size_t aligned = (bytes + 4095) & ~4095ULL;
  void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (ptr == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
  unsigned long nodemask = 1UL << numa_node;
  // MPOL_BIND = 2, MPOL_MF_STRICT | MPOL_MF_MOVE = 3
  long rc = syscall(SYS_mbind, ptr, aligned, 2, &nodemask, 64, 3);
  if (rc != 0) { perror("mbind"); exit(1); }
  memset(ptr, 0, aligned);
  CHECK_CUDA(cudaHostRegister(ptr, aligned, cudaHostRegisterMapped | cudaHostRegisterPortable));
  return ptr;
}

__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// GPU zero-copy bidirectional exchange + FP16->FP32->FP16 sum between pair (gpu_a, gpu_b)
__global__ void gpu_zc_pair_reduce_kernel(
    const uint4* __restrict__ my_in,
    uint4* __restrict__ my_out,
    uint4* __restrict__ write_host,      // mapped host buffer where I write my data
    const uint4* __restrict__ read_host, // mapped host buffer where I read peer's data
    uint32_t* __restrict__ write_flag,   // mapped host flag I set after write
    const uint32_t* __restrict__ read_flag, // mapped host flag I wait on before read
    uint32_t nvec, uint32_t seq) {
  uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t stride = gridDim.x * blockDim.x;
  // 1. Write my data to mapped host buffer
  for (uint32_t i = gtid; i < nvec; i += stride) {
    write_host[i] = my_in[i];
  }
  __threadfence_system();
  __syncthreads();
  // Signal per-CTA ready flag
  if (threadIdx.x == 0) {
    st_rel_sys(write_flag + blockIdx.x, seq);
    while (ld_acq_sys(read_flag + blockIdx.x) < seq) {}
  }
  __syncthreads();
  // 2. Read peer's data from mapped host buffer and add to my_in
  for (uint32_t i = gtid; i < nvec; i += stride) {
    uint4 a = my_in[i];
    uint4 b = read_host[i];
    uint4 out;
    const half2* ha = reinterpret_cast<const half2*>(&a);
    const half2* hb = reinterpret_cast<const half2*>(&b);
    half2* ho = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 fa = __half22float2(ha[k]);
      float2 fb = __half22float2(hb[k]);
      ho[k] = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
    }
    my_out[i] = out;
  }
}

// M4: GPU writes local NUMA mapped host, signals CPU, waits for CPU sum, reads local NUMA mapped host!
__global__ void gpu_cpu_relay_kernel(
    const uint4* __restrict__ my_in,
    uint4* __restrict__ my_out,
    uint4* __restrict__ local_to_cpu,
    const uint4* __restrict__ local_from_cpu,
    uint32_t* __restrict__ gpu_done_flag,
    const uint32_t* __restrict__ cpu_done_flag,
    uint32_t nvec, uint32_t seq) {
  uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t i = gtid; i < nvec; i += stride) {
    local_to_cpu[i] = my_in[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys(gpu_done_flag + blockIdx.x, seq);
    while (ld_acq_sys(cpu_done_flag + blockIdx.x) < seq) {}
  }
  __syncthreads();
  for (uint32_t i = gtid; i < nvec; i += stride) {
    my_out[i] = local_from_cpu[i];
  }
}

static inline void avx2_f16c_add(const uint16_t* a, const uint16_t* b, uint16_t* out0, uint16_t* out1, size_t n_half) {
  size_t i = 0;
  for (; i + 8 <= n_half; i += 8) {
    __m128i va = _mm_loadu_si128((const __m128i*)(a + i));
    __m128i vb = _mm_loadu_si128((const __m128i*)(b + i));
    __m256 fa = _mm256_cvtph_ps(va);
    __m256 fb = _mm256_cvtph_ps(vb);
    __m256 fs = _mm256_add_ps(fa, fb);
    __m128i vo = _mm256_cvtps_ph(fs, _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128((__m128i*)(out0 + i), vo);
    _mm_storeu_si128((__m128i*)(out1 + i), vo);
  }
}

int main() {
  int can04 = 0;
  CHECK_CUDA(cudaDeviceCanAccessPeer(&can04, 0, 4));
  printf("Cross-quad cudaDeviceCanAccessPeer(0, 4) = %d\n", can04);

  const size_t max_bytes = 64ULL * 1024 * 1024;
  uint4 *dev_in[8], *dev_out[8];
  cudaStream_t streams[8];
  for (int g = 0; g < 8; ++g) {
    CHECK_CUDA(cudaSetDevice(g));
    CHECK_CUDA(cudaStreamCreate(&streams[g]));
    CHECK_CUDA(cudaMalloc(&dev_in[g], max_bytes));
    CHECK_CUDA(cudaMalloc(&dev_out[g], max_bytes));
    half* tmp = (half*)malloc(max_bytes);
    half v = __float2half((float)(g + 1));
    for (size_t k = 0; k < max_bytes / 2; ++k) tmp[k] = v;
    CHECK_CUDA(cudaMemcpy(dev_in[g], tmp, max_bytes, cudaMemcpyHostToDevice));
    free(tmp);
  }

  // Allocate NUMA-0 pinned buffers for GPUs 0..3 and NUMA-1 pinned buffers for GPUs 4..7
  uint4 *h_send[8], *h_recv[8];
  uint32_t *h_flag_w[8], *h_flag_r[8];
  for (int g = 0; g < 8; ++g) {
    int node = (g < 4) ? 0 : 1;
    h_send[g] = (uint4*)alloc_numa_pinned(max_bytes, node);
    h_recv[g] = (uint4*)alloc_numa_pinned(max_bytes, node);
    h_flag_w[g] = (uint32_t*)alloc_numa_pinned(4096, node);
    h_flag_r[g] = (uint32_t*)alloc_numa_pinned(4096, node);
  }

  // ---- M2: cudaMemcpyAsync D2H -> pinned -> H2D (1 pair vs 4 pairs, uni & bidir) ----
  printf("\n=== M2: cudaMemcpyAsync D2H -> NUMA-pinned -> H2D ===\n");
  size_t m2_sizes[] = {16*1024, 64*1024, 256*1024, 4*1024*1024, 16*1024*1024, 64*1024*1024};
  for (size_t sz : m2_sizes) {
    int iters = (sz <= 256*1024) ? 200 : 25;
    // 1 pair unidirectional: GPU 0 -> NUMA0 host -> GPU 4
    auto run_1pair_uni = [&]() {
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaMemcpyAsync(h_send[0], dev_in[0], sz, cudaMemcpyDeviceToHost, streams[0]));
      CHECK_CUDA(cudaStreamSynchronize(streams[0]));
      CHECK_CUDA(cudaSetDevice(4));
      CHECK_CUDA(cudaMemcpyAsync(dev_out[4], h_send[0], sz, cudaMemcpyHostToDevice, streams[4]));
      CHECK_CUDA(cudaStreamSynchronize(streams[4]));
    };
    for (int w = 0; w < 5; ++w) run_1pair_uni();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run_1pair_uni();
    double us_1u = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    // 4 pairs UNIDIRECTIONAL simultaneously (PP0 -> PP1 proxy tensor!)
    auto run_4pair_uni = [&]() {
      for (int p = 0; p < 4; ++p) {
        CHECK_CUDA(cudaSetDevice(p));
        CHECK_CUDA(cudaMemcpyAsync(h_send[p], dev_in[p], sz, cudaMemcpyDeviceToHost, streams[p]));
      }
      for (int p = 0; p < 4; ++p) {
        CHECK_CUDA(cudaSetDevice(p));
        CHECK_CUDA(cudaStreamSynchronize(streams[p]));
      }
      for (int p = 0; p < 4; ++p) {
        CHECK_CUDA(cudaSetDevice(p + 4));
        CHECK_CUDA(cudaMemcpyAsync(dev_out[p + 4], h_send[p], sz, cudaMemcpyHostToDevice, streams[p + 4]));
      }
      for (int p = 0; p < 4; ++p) {
        CHECK_CUDA(cudaSetDevice(p + 4));
        CHECK_CUDA(cudaStreamSynchronize(streams[p + 4]));
      }
    };
    for (int w = 0; w < 5; ++w) run_4pair_uni();
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run_4pair_uni();
    double us_4u = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    // 4 pairs BIDIRECTIONAL simultaneously (TP8 AllReduce cross-quad stripe swap!)
    auto run_4pair_bi = [&]() {
      for (int g = 0; g < 8; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMemcpyAsync(h_send[g], dev_in[g], sz, cudaMemcpyDeviceToHost, streams[g]));
      }
      for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(streams[g])); }
      for (int g = 0; g < 8; ++g) {
        int peer = (g < 4) ? (g + 4) : (g - 4);
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMemcpyAsync(dev_out[g], h_send[peer], sz, cudaMemcpyHostToDevice, streams[g]));
      }
      for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(streams[g])); }
    };
    for (int w = 0; w < 5; ++w) run_4pair_bi();
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run_4pair_bi();
    double us_4b = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    printf("  sz=%6zu KB/pair | 1p-uni: %7.1f us (%5.2f GB/s) | 4p-uni (tot %3zuMB): %7.1f us (%5.2f GB/s) | 4p-bidir (tot %3zuMB/dir): %7.1f us (%5.2f GB/s/dir)\n",
           sz/1024, us_1u, (double)sz/(us_1u*1e3), 4*sz/(1024*1024), us_4u, 4.0*sz/(us_4u*1e3), 4*sz/(1024*1024), us_4b, 4.0*sz/(us_4b*1e3));
  }

  // ---- M3a vs M3b: GPU Zero-Copy Bidirectional Exchange + Reduce (4 simultaneous pairs!) ----
  printf("\n=== M3a (Local-Write/Remote-Read) vs M3b (POSTED Remote-Write/Local-Read) GPU Zero-Copy 4-Pair ===\n");
  size_t m3_sizes[] = {16*1024, 32*1024, 64*1024, 256*1024, 1*1024*1024, 4*1024*1024, 8*1024*1024};
  uint32_t seq3 = 1;
  for (int mode = 0; mode < 2; ++mode) {
    printf("  -- %s --\n", mode == 0 ? "M3a: Write LOCAL NUMA, Remote GPU reads over QPI" : "M3b: POSTED Write REMOTE NUMA over QPI, Local GPU reads LOCAL NUMA");
    for (size_t sz : m3_sizes) {
      uint32_t nv = sz / 16;
      int ctas = (sz <= 64*1024) ? 4 : 16;
      int iters = (sz <= 256*1024) ? 200 : 30;
      auto launch_once = [&](uint32_t sq) {
        for (int g = 0; g < 8; ++g) {
          int peer = (g < 4) ? (g + 4) : (g - 4);
          uint4 *wbuf, *rbuf;
          uint32_t *wf, *rf;
          if (mode == 0) {
            // M3a: g writes to h_send[g] (local NUMA), reads from h_send[peer] (remote NUMA)
            wbuf = h_send[g]; rbuf = h_send[peer];
            wf = h_flag_w[g]; rf = h_flag_w[peer];
          } else {
            // M3b: g writes to h_recv[peer] (REMOTE NUMA — posted write!), reads from h_recv[g] (LOCAL NUMA!)
            wbuf = h_recv[peer]; rbuf = h_recv[g];
            wf = h_flag_r[peer]; rf = h_flag_r[g];
          }
          CHECK_CUDA(cudaSetDevice(g));
          gpu_zc_pair_reduce_kernel<<<ctas, 256, 0, streams[g]>>>(
              dev_in[g], dev_out[g], wbuf, rbuf, wf, rf, nv, sq);
        }
      };
      // Warmup + verify
      for (int w = 0; w < 5; ++w) launch_once(seq3++);
      for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(streams[g])); }
      half chk;
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaMemcpy(&chk, dev_out[0], 2, cudaMemcpyDeviceToHost));
      if (fabsf(__half2float(chk) - 6.0f) > 1e-2f) { // GPU 0 (1.0) + GPU 4 (5.0) = 6.0
        fprintf(stderr, "M3 FAIL mode=%d sz=%zu got=%f\n", mode, sz, __half2float(chk)); return 1;
      }

      cudaEvent_t s0, e0;
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaEventCreate(&s0)); CHECK_CUDA(cudaEventCreate(&e0));
      CHECK_CUDA(cudaEventRecord(s0, streams[0]));
      for (int i = 0; i < iters; ++i) launch_once(seq3++);
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaEventRecord(e0, streams[0]));
      for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(streams[g])); }
      float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, s0, e0));
      double us = ms * 1000.0 / iters;
      printf("    sz=%5zu KB/pair (tot %5zu KB/dir): %7.1f us (%5.2f GB/s/dir)\n",
             sz/1024, 4*sz/1024, us, 4.0*sz/(us*1e3));
      CHECK_CUDA(cudaEventDestroy(s0)); CHECK_CUDA(cudaEventDestroy(e0));
    }
  }

  // ---- M4: GPU Local-NUMA Zero-Copy + 4 AVX2+F16C CPU Threads Summing Across QPI ----
  printf("\n=== M4: GPU Local-NUMA Posted Write + 4 AVX2+F16C CPU Relay (ZERO Remote PCIe!) ===\n");
  for (int g = 0; g < 8; ++g) { memset(h_flag_w[g], 0, 4096); memset(h_flag_r[g], 0, 4096); }
  uint32_t seq4 = 1;
  size_t m4_sizes[] = {16*1024, 32*1024, 64*1024, 256*1024, 1*1024*1024, 4*1024*1024};
  for (size_t sz : m4_sizes) {
    uint32_t nv = sz / 16;
    int ctas = (sz <= 64*1024) ? 4 : 16;
    int iters = (sz <= 256*1024) ? 200 : 30;
    int warmup = 10;
    int total = warmup + iters;
    uint32_t start_seq = seq4;

    // Launch 4 NUMA-0 CPU helper threads (one per pair p=0..3)
    std::vector<std::thread> helpers;
    for (int p = 0; p < 4; ++p) {
      helpers.emplace_back([&, p]() {
        pin_thread_cpu(p * 2 + 2); // NUMA 0 dedicated cores
        const uint16_t* a = (const uint16_t*)h_send[p];
        const uint16_t* b = (const uint16_t*)h_send[p + 4];
        uint16_t* o0 = (uint16_t*)h_recv[p];
        uint16_t* o1 = (uint16_t*)h_recv[p + 4];
        volatile uint32_t* fa = h_flag_w[p];
        volatile uint32_t* fb = h_flag_w[p + 4];
        volatile uint32_t* da = h_flag_r[p];
        volatile uint32_t* db = h_flag_r[p + 4];
        size_t nh = sz / 2;
        for (int k = 0; k < total; ++k) {
          uint32_t sq = start_seq + k;
          for (int c = 0; c < ctas; ++c) {
            while (__atomic_load_n(&fa[c], __ATOMIC_ACQUIRE) < sq) { _mm_pause(); }
            while (__atomic_load_n(&fb[c], __ATOMIC_ACQUIRE) < sq) { _mm_pause(); }
          }
          avx2_f16c_add(a, b, o0, o1, nh);
          std::atomic_thread_fence(std::memory_order_release);
          for (int c = 0; c < ctas; ++c) {
            __atomic_store_n(&da[c], sq, __ATOMIC_RELEASE);
            __atomic_store_n(&db[c], sq, __ATOMIC_RELEASE);
          }
        }
      });
    }

    for (int w = 0; w < warmup; ++w) {
      uint32_t sq = seq4++;
      for (int g = 0; g < 8; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        gpu_cpu_relay_kernel<<<ctas, 256, 0, streams[g]>>>(
            dev_in[g], dev_out[g], h_send[g], h_recv[g], h_flag_w[g], h_flag_r[g], nv, sq);
      }
    }
    for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(streams[g])); }

    cudaEvent_t s0, e0;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventCreate(&s0)); CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventRecord(s0, streams[0]));
    for (int i = 0; i < iters; ++i) {
      uint32_t sq = seq4++;
      for (int g = 0; g < 8; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        gpu_cpu_relay_kernel<<<ctas, 256, 0, streams[g]>>>(
            dev_in[g], dev_out[g], h_send[g], h_recv[g], h_flag_w[g], h_flag_r[g], nv, sq);
      }
    }
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventRecord(e0, streams[0]));
    for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(streams[g])); }
    for (auto& t : helpers) t.join();
    half chk;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMemcpy(&chk, dev_out[0], 2, cudaMemcpyDeviceToHost));
    if (fabsf(__half2float(chk) - 6.0f) > 1e-2f) {
      fprintf(stderr, "M4 FAIL sz=%zu got=%f\n", sz, __half2float(chk)); return 1;
    }
    float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, s0, e0));
    double us = ms * 1000.0 / iters;
    printf("    sz=%5zu KB/pair (tot %5zu KB/dir): %7.1f us (%5.2f GB/s/dir)\n",
           sz/1024, 4*sz/1024, us, 4.0*sz/(us*1e3));
    CHECK_CUDA(cudaEventDestroy(s0)); CHECK_CUDA(cudaEventDestroy(e0));
  }
  return 0;
}
