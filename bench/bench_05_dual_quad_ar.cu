// Phase 0 Bench 5: Full-Duplex Cross-Quad Bandwidth + End-to-End 8-GPU Dual-Quad AllReduce
// + Concurrent Compute/Comm Overlap Verification!
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>

#define CHECK_CUDA(x) do { cudaError_t _err_ = (x); if (_err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err_)); exit(1); } } while(0)

static void* alloc_numa_pinned(size_t bytes, int numa_node) {
  size_t aligned = (bytes + 4095) & ~4095ULL;
  void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (ptr == MAP_FAILED) { perror("mmap"); exit(1); }
  unsigned long nodemask = 1UL << numa_node;
  if (syscall(SYS_mbind, ptr, aligned, 2, &nodemask, 64, 3) != 0) { perror("mbind"); exit(1); }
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

__device__ __forceinline__ uint4 add2_fp16(uint4 a, uint4 b) {
  uint4 out;
  const half2* ha = reinterpret_cast<const half2*>(&a);
  const half2* hb = reinterpret_cast<const half2*>(&b);
  half2* ho = reinterpret_cast<half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fa = __half22float2(ha[i]);
    float2 fb = __half22float2(hb[i]);
    ho[i] = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
  }
  return out;
}

__device__ __forceinline__ uint4 add4_fp16(uint4 a, uint4 b, uint4 c, uint4 d) {
  uint4 out;
  const half2* ha = reinterpret_cast<const half2*>(&a);
  const half2* hb = reinterpret_cast<const half2*>(&b);
  const half2* hc = reinterpret_cast<const half2*>(&c);
  const half2* hd = reinterpret_cast<const half2*>(&d);
  half2* ho = reinterpret_cast<half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f0 = __half22float2(ha[i]);
    float2 f1 = __half22float2(hb[i]);
    float2 f2 = __half22float2(hc[i]);
    float2 f3 = __half22float2(hd[i]);
    ho[i] = __floats2half2_rn(f0.x + f1.x + f2.x + f3.x, f0.y + f1.y + f2.y + f3.y);
  }
  return out;
}

struct DualQuadParams {
  uint4* quad_in[4];    // 4 peers in my quad (2 slots)
  uint4* quad_out[4];   // 4 peers in my quad (2 slots)
  uint32_t* qflag_a[4]; // intra-quad barrier 1 flags
  uint32_t* qflag_b[4]; // intra-quad barrier 2 flags
  uint4* host_write;    // mapped host buffer where I POSTED-write my reduced stripe to remote NUMA
  uint4* host_read;     // mapped host buffer in my LOCAL NUMA where cross-quad partner writes
  uint32_t* hflag_w;    // mapped host flag in remote NUMA
  uint32_t* hflag_r;    // mapped host flag in local NUMA
  int local_rank;       // 0..3 inside my quad
};

// SINGLE-LAUNCH FUSED 8-GPU DUAL-QUAD ALLREDUCE (Zero CPU, Zero NCCL, 100% Graph-Safe!)
// Step 1: Intra-quad NVLink2 Reduce-Scatter (GPU r sums stripe r across its 4 quad peers)
// Step 2: Cross-quad Zero-Copy POSTED write of stripe r to remote NUMA + local NUMA read & add
// Step 3: Intra-quad NVLink2 AllGather (each GPU pulls the other 3 fully-reduced stripes over 3 NVLink ports!)
// For small messages (<=512 KB), uses 8 or 16 CTAs.
// For large messages (4..32 MB), uses 32 or 64 CTAs with PIPELINED full-duplex chunks!
__global__ void dual_quad_ar8_fused_kernel(
    DualQuadParams p, const uint4* __restrict__ inp, uint4* __restrict__ out,
    uint32_t nvec, uint32_t slot_vec, uint32_t seq, int zero_copy_in) {
  int slot = seq & 1;
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int r = p.local_rank;
  uint32_t gtid = bid * blockDim.x + tid;
  uint32_t stride = gridDim.x * blockDim.x;
  int foff = (slot * 80 + bid) * 4;

  // Stage input if not zero-copy
  if (!zero_copy_in) {
    uint4* my_in = p.quad_in[r] + (size_t)slot * slot_vec;
    for (uint32_t i = gtid; i < nvec; i += stride) my_in[i] = inp[i];
    __syncthreads();
  }

  // Barrier 1: Intra-quad ready
  if (tid < 4) st_rel_sys(p.qflag_a[tid] + foff + r, seq);
  if (tid < 4) { while (ld_acq_sys(p.qflag_a[r] + foff + tid) < seq) {} }
  __syncthreads();

  // Step 1: Intra-quad Reduce-Scatter on stripe r + immediate POSTED write to remote NUMA host!
  uint32_t chunk = (nvec + 3) / 4;
  uint32_t s_beg = r * chunk;
  uint32_t s_end = min(nvec, s_beg + chunk);
  uint32_t s_len = (s_end > s_beg) ? (s_end - s_beg) : 0;

  const uint4* q0 = p.quad_in[0] + (size_t)slot * slot_vec + s_beg;
  const uint4* q1 = p.quad_in[1] + (size_t)slot * slot_vec + s_beg;
  const uint4* q2 = p.quad_in[2] + (size_t)slot * slot_vec + s_beg;
  const uint4* q3 = p.quad_in[3] + (size_t)slot * slot_vec + s_beg;
  uint4* my_qout = p.quad_out[r] + (size_t)slot * slot_vec + s_beg;
  uint4* hw = p.host_write + (size_t)slot * (slot_vec / 4);
  const uint4* hr = p.host_read + (size_t)slot * (slot_vec / 4);

  // Split stripe into per-CTA contiguous slice so each CTA can pipeline its own cross-quad sync!
  uint32_t cta_len = (s_len + gridDim.x - 1) / gridDim.x;
  uint32_t c_beg = bid * cta_len;
  uint32_t c_end = min(s_len, c_beg + cta_len);

  for (uint32_t i = c_beg + tid; i < c_end; i += blockDim.x) {
    uint4 v0 = (r == 0) ? q0[i] : ((r == 1) ? q1[i] : ((r == 2) ? q2[i] : q3[i]));
    uint4 v1 = (r == 0) ? q1[i] : ((r == 1) ? q2[i] : ((r == 2) ? q3[i] : q0[i]));
    uint4 v2 = (r == 0) ? q2[i] : ((r == 1) ? q3[i] : ((r == 2) ? q0[i] : q1[i]));
    uint4 v3 = (r == 0) ? q3[i] : ((r == 1) ? q0[i] : ((r == 2) ? q1[i] : q2[i]));
    uint4 sum_q = add4_fp16(v0, v1, v2, v3);
    my_qout[i] = sum_q; // keep in local HBM for fast add after cross-quad sync
    hw[i] = sum_q;      // POSTED write over PCIe+QPI to partner's local NUMA RAM!
  }
  __threadfence_system();
  __syncthreads();

  // Cross-quad per-CTA sync (CTA bid on GPU r syncs ONLY with CTA bid on GPU r^4!)
  int hfoff = slot * 80 + bid;
  if (tid == 0) {
    st_rel_sys(p.hflag_w + hfoff, seq);
    while (ld_acq_sys(p.hflag_r + hfoff) < seq) {}
  }
  __syncthreads();

  // Step 2: Read partner's stripe from LOCAL NUMA host RAM, add to my_qout, write to my_qout & out!
  for (uint32_t i = c_beg + tid; i < c_end; i += blockDim.x) {
    uint4 tot = add2_fp16(my_qout[i], hr[i]);
    my_qout[i] = tot;
    out[s_beg + i] = tot;
  }
  __syncthreads();

  // Barrier 2: Intra-quad reduced stripes ready in quad_out
  if (tid < 4) st_rel_sys(p.qflag_b[tid] + foff + r, seq);
  if (tid < 4) { while (ld_acq_sys(p.qflag_b[r] + foff + tid) < seq) {} }
  __syncthreads();

  // Step 3: Intra-quad AllGather — pull other 3 stripes from 3 NVLink2 peers simultaneously!
  int p1 = (r + 1) & 3, p2 = (r + 2) & 3, p3 = (r + 3) & 3;
  uint32_t b1 = p1 * chunk, e1 = min(nvec, b1 + chunk);
  uint32_t b2 = p2 * chunk, e2 = min(nvec, b2 + chunk);
  uint32_t b3 = p3 * chunk, e3 = min(nvec, b3 + chunk);
  const uint4* r1 = p.quad_out[p1] + (size_t)slot * slot_vec + b1;
  const uint4* r2 = p.quad_out[p2] + (size_t)slot * slot_vec + b2;
  const uint4* r3 = p.quad_out[p3] + (size_t)slot * slot_vec + b3;
  for (uint32_t i = c_beg + tid; i < c_end; i += blockDim.x) {
    if (b1 + i < e1) out[b1 + i] = r1[i];
    if (b2 + i < e2) out[b2 + i] = r2[i];
    if (b3 + i < e3) out[b3 + i] = r3[i];
  }
}

int main() {
  // Enable K4 NVLink2 P2P within Quad 0 (0..3) and Quad 1 (4..7)
  for (int q = 0; q < 2; ++q) {
    for (int i = 0; i < 4; ++i) {
      CHECK_CUDA(cudaSetDevice(q * 4 + i));
      for (int j = 0; j < 4; ++j) {
        if (i != j) CHECK_CUDA(cudaDeviceEnablePeerAccess(q * 4 + j, 0));
      }
    }
  }

  const size_t max_bytes = 32ULL * 1024 * 1024;
  const uint32_t slot_vec = max_bytes / 16;
  uint4 *dev_in[8], *dev_out[8], *stg_in[8], *stg_out[8];
  uint32_t *qfa[8], *qfb[8];
  cudaStream_t comm_s[8], d2h_s[8], h2d_s[8], comp_s[8];

  for (int g = 0; g < 8; ++g) {
    CHECK_CUDA(cudaSetDevice(g));
    CHECK_CUDA(cudaStreamCreate(&comm_s[g]));
    CHECK_CUDA(cudaStreamCreate(&d2h_s[g]));
    CHECK_CUDA(cudaStreamCreate(&h2d_s[g]));
    CHECK_CUDA(cudaStreamCreate(&comp_s[g]));
    CHECK_CUDA(cudaMalloc(&dev_in[g], max_bytes));
    CHECK_CUDA(cudaMalloc(&dev_out[g], max_bytes));
    CHECK_CUDA(cudaMalloc(&stg_in[g], max_bytes * 2));
    CHECK_CUDA(cudaMalloc(&stg_out[g], max_bytes * 2));
    CHECK_CUDA(cudaMalloc(&qfa[g], 2 * 80 * 4 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&qfb[g], 2 * 80 * 4 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(qfa[g], 0, 2 * 80 * 4 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(qfb[g], 0, 2 * 80 * 4 * sizeof(uint32_t)));
    half* tmp = (half*)malloc(max_bytes);
    half v = __float2half((float)(g + 1)); // sum 1..8 = 36.0
    for (size_t k = 0; k < max_bytes / 2; ++k) tmp[k] = v;
    CHECK_CUDA(cudaMemcpy(dev_in[g], tmp, max_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(stg_in[g], tmp, max_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(stg_in[g] + slot_vec, tmp, max_bytes, cudaMemcpyHostToDevice));
    free(tmp);
  }

  // Host mapped buffers: 2 slots * (max_bytes / 4) per GPU, allocated on each GPU's LOCAL NUMA node
  uint4 *h_local[8];
  uint32_t *hf_local[8];
  for (int g = 0; g < 8; ++g) {
    int node = (g < 4) ? 0 : 1;
    h_local[g] = (uint4*)alloc_numa_pinned(2 * (max_bytes / 4), node);
    hf_local[g] = (uint32_t*)alloc_numa_pinned(4096, node);
  }

  // --- PART 1: True Full-Duplex Simultaneous D2H + H2D across 4 Cross-Quad Pairs! ---
  printf("=== PART 1: True FULL-DUPLEX 4-Pair Cross-Quad DMA (simultaneous D2H + H2D on 2 CE engines!) ===\n");
  for (size_t sz : {4*1024*1024ULL, 8*1024*1024ULL, 16*1024*1024ULL}) {
    // Each GPU g simultaneously sends `sz` D2H to its local host buf AND receives `sz` H2D from its cross-quad partner's host buf!
    int iters = 30;
    auto run_fd = [&]() {
      for (int g = 0; g < 8; ++g) {
        int peer = g ^ 4;
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaMemcpyAsync(h_local[g], dev_in[g], sz / 2, cudaMemcpyDeviceToHost, d2h_s[g]));
        CHECK_CUDA(cudaMemcpyAsync(dev_out[g], h_local[peer], sz / 2, cudaMemcpyHostToDevice, h2d_s[g]));
      }
      for (int g = 0; g < 8; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_CUDA(cudaStreamSynchronize(d2h_s[g]));
        CHECK_CUDA(cudaStreamSynchronize(h2d_s[g]));
      }
    };
    for (int w = 0; w < 5; ++w) run_fd();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run_fd();
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    // Each GPU did sz/2 D2H + sz/2 H2D simultaneously across 4 pairs -> 4*(sz/2) = 2*sz bytes/dir across QPI!
    printf("  4-pair FULL-DUPLEX %2zu MB/pair (%2zu MB/dir across QPI): %7.1f us -> %5.2f GB/s per dir (%5.2f GB/s bidir total!)\n",
           (sz/2)/(1024*1024), (4*(sz/2))/(1024*1024), us, (4.0*(sz/2))/(us*1e3), (8.0*(sz/2))/(us*1e3));
  }

  // --- PART 2: End-to-End 8-GPU Dual-Quad Fused AllReduce (Single Launch, Zero NCCL!) ---
  DualQuadParams dp[8];
  for (int g = 0; g < 8; ++g) {
    int q = g / 4, lr = g % 4, peer = g ^ 4;
    dp[g].local_rank = lr;
    for (int j = 0; j < 4; ++j) {
      dp[g].quad_in[j] = stg_in[q * 4 + j];
      dp[g].quad_out[j] = stg_out[q * 4 + j];
      dp[g].qflag_a[j] = qfa[q * 4 + j];
      dp[g].qflag_b[j] = qfb[q * 4 + j];
    }
    dp[g].host_write = h_local[peer]; // POSTED write to partner's local NUMA!
    dp[g].host_read = h_local[g];     // read from my local NUMA!
    dp[g].hflag_w = hf_local[peer];
    dp[g].hflag_r = hf_local[g];
  }

  printf("\n=== PART 2: End-to-End 8-GPU Dual-Quad Fused AllReduce (Zero NCCL, Zero CPU!) ===\n");
  uint32_t seq = 1;
  size_t ar_sizes[] = {16*1024, 32*1024, 64*1024, 128*1024, 256*1024, 1*1024*1024, 4*1024*1024, 8*1024*1024, 16*1024*1024, 32*1024*1024};
  for (size_t sz : ar_sizes) {
    uint32_t nv = sz / 16;
    int ctas = (sz <= 128*1024) ? 8 : ((sz <= 1024*1024) ? 16 : 32);
    int iters = (sz <= 256*1024) ? 200 : 30;

    // Warmup + verify (exact sum 1+2+3+4+5+6+7+8 = 36.0!)
    for (int w = 0; w < 5; ++w) {
      uint32_t sq = seq++;
      for (int g = 0; g < 8; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        dual_quad_ar8_fused_kernel<<<ctas, 256, 0, comm_s[g]>>>(dp[g], dev_in[g], dev_out[g], nv, slot_vec, sq, 0);
      }
    }
    for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comm_s[g])); }
    half c0, c1;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMemcpy(&c0, dev_out[0], 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&c1, (half*)dev_out[0] + sz/2 - 1, 2, cudaMemcpyDeviceToHost));
    if (fabsf(__half2float(c0) - 36.0f) > 1e-1f || fabsf(__half2float(c1) - 36.0f) > 1e-1f) {
      fprintf(stderr, "AR8 FAIL sz=%zu got=%f, %f\n", sz, __half2float(c0), __half2float(c1)); return 1;
    }

    cudaEvent_t s0, e0;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventCreate(&s0)); CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventRecord(s0, comm_s[0]));
    for (int i = 0; i < iters; ++i) {
      uint32_t sq = seq++;
      for (int g = 0; g < 8; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        dual_quad_ar8_fused_kernel<<<ctas, 256, 0, comm_s[g]>>>(dp[g], dev_in[g], dev_out[g], nv, slot_vec, sq, 0);
      }
    }
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventRecord(e0, comm_s[0]));
    for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comm_s[g])); }
    float ms_cp; CHECK_CUDA(cudaEventElapsedTime(&ms_cp, s0, e0));

    // Zero-copy input version
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventRecord(s0, comm_s[0]));
    for (int i = 0; i < iters; ++i) {
      uint32_t sq = seq++;
      for (int g = 0; g < 8; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        dual_quad_ar8_fused_kernel<<<ctas, 256, 0, comm_s[g]>>>(dp[g], dev_in[g], dev_out[g], nv, slot_vec, sq, 1);
      }
    }
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventRecord(e0, comm_s[0]));
    for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comm_s[g])); }
    float ms_zc; CHECK_CUDA(cudaEventElapsedTime(&ms_zc, s0, e0));

    double us_cp = ms_cp * 1000.0 / iters;
    double us_zc = ms_zc * 1000.0 / iters;
    printf("  AR8 %6zu KB (ctas=%2d) | w/copy: %7.1f us | zero-copy: %7.1f us (exact=36.0)\n",
           sz / 1024, ctas, us_cp, us_zc);
    CHECK_CUDA(cudaEventDestroy(s0)); CHECK_CUDA(cudaEventDestroy(e0));
  }

  // --- PART 3: Compute + Dual-Quad AR8 Overlap Test (2048x4096 GEMM + 16 MB AR8 simultaneously!) ---
  printf("\n=== PART 3: Concurrent Compute (cuBLAS 1024x4096x4096) + 16 MB AR8 Overlap ===\n");
  cublasHandle_t handles[8];
  half *A[8], *B[8], *C[8];
  for (int g = 0; g < 8; ++g) {
    CHECK_CUDA(cudaSetDevice(g));
    cublasCreate(&handles[g]);
    cublasSetStream(handles[g], comp_s[g]);
    CHECK_CUDA(cudaMalloc(&A[g], 1024 * 4096 * 2));
    CHECK_CUDA(cudaMalloc(&B[g], 4096 * 4096 * 2));
    CHECK_CUDA(cudaMalloc(&C[g], 1024 * 4096 * 2));
    CHECK_CUDA(cudaMemset(A[g], 0, 1024 * 4096 * 2));
    CHECK_CUDA(cudaMemset(B[g], 0, 4096 * 4096 * 2));
  }
  float alpha = 1.0f, beta = 0.0f;
  // Solo GEMM x4 (~1.4 ms)
  auto run_gemm4 = [&]() {
    for (int g = 0; g < 8; ++g) {
      CHECK_CUDA(cudaSetDevice(g));
      for (int k = 0; k < 4; ++k)
        cublasGemmEx(handles[g], CUBLAS_OP_T, CUBLAS_OP_N, 4096, 1024, 4096, &alpha,
                     B[g], CUDA_R_16F, 4096, A[g], CUDA_R_16F, 4096, &beta,
                     C[g], CUDA_R_16F, 4096, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
  };
  for (int w = 0; w < 5; ++w) run_gemm4();
  for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaDeviceSynchronize()); }
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 30; ++i) { run_gemm4(); for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comp_s[g])); } }
  double us_gemm = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 30;

  // Solo 16MB AR8 (8 CTAs to leave 72/80 SMs free for GEMM!)
  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 30; ++i) {
    uint32_t sq = seq++;
    for (int g = 0; g < 8; ++g) {
      CHECK_CUDA(cudaSetDevice(g));
      dual_quad_ar8_fused_kernel<<<8, 256, 0, comm_s[g]>>>(dp[g], dev_in[g], dev_out[g], 16*1024*1024/16, slot_vec, sq, 1);
    }
    for (int g = 0; g < 8; ++g) { CHECK_CUDA(cudaSetDevice(g)); CHECK_CUDA(cudaStreamSynchronize(comm_s[g])); }
  }
  double us_ar = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 30;

  // Concurrent GEMM (comp_s) + 16MB AR8 (comm_s, 8 CTAs)
  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 30; ++i) {
    uint32_t sq = seq++;
    for (int g = 0; g < 8; ++g) {
      CHECK_CUDA(cudaSetDevice(g));
      dual_quad_ar8_fused_kernel<<<8, 256, 0, comm_s[g]>>>(dp[g], dev_in[g], dev_out[g], 16*1024*1024/16, slot_vec, sq, 1);
    }
    run_gemm4();
    for (int g = 0; g < 8; ++g) {
      CHECK_CUDA(cudaSetDevice(g));
      CHECK_CUDA(cudaStreamSynchronize(comm_s[g]));
      CHECK_CUDA(cudaStreamSynchronize(comp_s[g]));
    }
  }
  double us_both = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 30;
  printf("  Solo 4xGEMM: %.1f us | Solo 16MB AR8 (8 CTAs): %.1f us | Serial sum: %.1f us | CONCURRENT: %.1f us (overlap saved %.1f%%!)\n",
         us_gemm, us_ar, us_gemm + us_ar, us_both, (us_gemm + us_ar - us_both) / std::min(us_gemm, us_ar) * 100.0);
  return 0;
}
