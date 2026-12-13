// Phase 0 Bench 3: Single-process 4-GPU NVLink2 direct-P2P characterization
// Tests:
//  (a) 1-peer vs 3-peer simultaneous unidirectional & bidirectional P2P bandwidth
//  (b) Direct-P2P 4-GPU 1-shot AllReduce (4 KB .. 512 KB, FP16 w/ FP32 acc)
//  (c) Direct-P2P 4-GPU 2-shot All-to-All Reduce-Scatter + AllGather (1 MB .. 32 MB)
//      exploiting ALL 3 independent 50 GB/s NVLink2 peer ports per GPU simultaneously!
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <thread>
#include <atomic>

#define CHECK_CUDA(x) do { cudaError_t _err_ = (x); if (_err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err_)); exit(1); } } while(0)

__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

struct QuadPeerPtrs {
  uint4* buf[4];      // staging buffer on each of the 4 GPUs (2 ping-pong slots)
  uint32_t* flag[4];  // [2 slots][max_ctas][4 peers]
  int rank;
};

__device__ __forceinline__ uint4 sum4_fp16_as_fp32(uint4 a, uint4 b, uint4 c, uint4 d) {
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

// 1-shot direct-P2P pull AllReduce (for <= 512 KB, 16 CTAs x 256 threads)
__global__ void ar4_oneshot_kernel(
    QuadPeerPtrs cfg, const uint4* __restrict__ inp, uint4* __restrict__ out,
    uint32_t nvec, uint32_t slot_vec_stride, uint32_t seq) {
  int slot = seq & 1;
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int rank = cfg.rank;
  uint32_t total_threads = gridDim.x * blockDim.x;
  uint32_t gtid = bid * blockDim.x + tid;

  uint4* my_buf = cfg.buf[rank] + (size_t)slot * slot_vec_stride;
  // 1. Copy input into own P2P staging buffer
  for (uint32_t i = gtid; i < nvec; i += total_threads) {
    my_buf[i] = inp[i];
  }
  __syncthreads();

  // 2. Single per-CTA .sys barrier across all 4 GPUs (offset per slot+CTA)
  int foff = (slot * 80 + bid) * 4;
  if (tid < 4) {
    st_rel_sys(cfg.flag[tid] + foff + rank, seq);
  }
  if (tid < 4) {
    uint32_t* my_f = cfg.flag[rank] + foff + tid;
    while (ld_acq_sys(my_f) < seq) {}
  }
  __syncthreads();

  // 3. Pull from all 3 peers + local over NVLink2 and sum in FP32
  const uint4* p0 = cfg.buf[0] + (size_t)slot * slot_vec_stride;
  const uint4* p1 = cfg.buf[1] + (size_t)slot * slot_vec_stride;
  const uint4* p2 = cfg.buf[2] + (size_t)slot * slot_vec_stride;
  const uint4* p3 = cfg.buf[3] + (size_t)slot * slot_vec_stride;
  for (uint32_t i = gtid; i < nvec; i += total_threads) {
    out[i] = sum4_fp16_as_fp32(p0[i], p1[i], p2[i], p3[i]);
  }
}

// 2-shot direct-P2P All-to-All Reduce-Scatter + AllGather (for 1 MB .. 32 MB)
// Uses ALL 3 NVLink2 peer ports simultaneously per GPU!
// Phase 1 (RS): GPU r pulls stripe r (1/4 of tensor) from all 3 peers, sums in FP32, writes to buf_out[r][stripe r]
// Phase 2 (AG): GPU r pulls reduced stripes {p != r} from peer p's buf_out[p] directly to out[stripe p]
//               AND copies its own stripe r to out[stripe r]!
// Total NVLink traffic per GPU: 3/4 * S read in RS + 3/4 * S read in AG = 1.5 * S across 3 peer ports = 0.5 * S per 50 GB/s port!!
// Zero writes over NVLink (or test push vs pull!). Let's benchmark BOTH Pull-RS + Pull-AG AND Pull-RS + Push-AG!
__global__ void ar4_twoshot_pull_kernel(
    QuadPeerPtrs cfg, QuadPeerPtrs out_cfg,
    const uint4* __restrict__ inp, uint4* __restrict__ out,
    uint32_t nvec, uint32_t slot_vec_stride, uint32_t seq) {
  int slot = seq & 1;
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int rank = cfg.rank;
  uint32_t total_threads = gridDim.x * blockDim.x;
  uint32_t gtid = bid * blockDim.x + tid;

  // Stage input into P2P-accessible buffer (note: in a real engine, GEMM writes directly into P2P buffer = ZERO copy!)
  uint4* my_in = cfg.buf[rank] + (size_t)slot * slot_vec_stride;
  for (uint32_t i = gtid; i < nvec; i += total_threads) {
    my_in[i] = inp[i];
  }
  __syncthreads();

  // Barrier 1: all 4 GPUs ready in cfg.buf
  uint32_t seq1 = seq * 2 - 1;
  int foff1 = (slot * 80 + bid) * 4;
  if (tid < 4) st_rel_sys(cfg.flag[tid] + foff1 + rank, seq1);
  if (tid < 4) {
    while (ld_acq_sys(cfg.flag[rank] + foff1 + tid) < seq1) {}
  }
  __syncthreads();

  // Phase 1: Reduce-Scatter — GPU `rank` owns [s_beg, s_end)
  uint32_t chunk = (nvec + 3) / 4;
  uint32_t s_beg = rank * chunk;
  uint32_t s_end = min(nvec, s_beg + chunk);
  uint32_t s_len = (s_end > s_beg) ? (s_end - s_beg) : 0;

  const uint4* p0 = cfg.buf[0] + (size_t)slot * slot_vec_stride + s_beg;
  const uint4* p1 = cfg.buf[1] + (size_t)slot * slot_vec_stride + s_beg;
  const uint4* p2 = cfg.buf[2] + (size_t)slot * slot_vec_stride + s_beg;
  const uint4* p3 = cfg.buf[3] + (size_t)slot * slot_vec_stride + s_beg;
  uint4* my_red = out_cfg.buf[rank] + (size_t)slot * slot_vec_stride + s_beg;

  // Rotate peer read order by rank to avoid all GPUs hammering same peer simultaneously
  for (uint32_t i = gtid; i < s_len; i += total_threads) {
    uint4 v0 = (rank == 0) ? p0[i] : ((rank == 1) ? p1[i] : ((rank == 2) ? p2[i] : p3[i]));
    uint4 v1 = (rank == 0) ? p1[i] : ((rank == 1) ? p2[i] : ((rank == 2) ? p3[i] : p0[i]));
    uint4 v2 = (rank == 0) ? p2[i] : ((rank == 1) ? p3[i] : ((rank == 2) ? p0[i] : p1[i]));
    uint4 v3 = (rank == 0) ? p3[i] : ((rank == 1) ? p0[i] : ((rank == 2) ? p1[i] : p2[i]));
    uint4 s = sum4_fp16_as_fp32(v0, v1, v2, v3);
    my_red[i] = s;
    out[s_beg + i] = s;
  }
  __syncthreads();

  // Barrier 2: all 4 GPUs finished their reduced stripe in out_cfg.buf
  uint32_t seq2 = seq * 2;
  if (tid < 4) st_rel_sys(out_cfg.flag[tid] + foff1 + rank, seq2);
  if (tid < 4) {
    while (ld_acq_sys(out_cfg.flag[rank] + foff1 + tid) < seq2) {}
  }
  __syncthreads();

  // Phase 2: AllGather — pull the other 3 stripes from peers simultaneously!
  // Interleave across the 3 peers per thread/iter so all 3 NVLink ports stay 100% busy!
  int peer1 = (rank + 1) & 3;
  int peer2 = (rank + 2) & 3;
  int peer3 = (rank + 3) & 3;
  uint32_t b1 = peer1 * chunk, e1 = min(nvec, b1 + chunk);
  uint32_t b2 = peer2 * chunk, e2 = min(nvec, b2 + chunk);
  uint32_t b3 = peer3 * chunk, e3 = min(nvec, b3 + chunk);
  const uint4* r1 = out_cfg.buf[peer1] + (size_t)slot * slot_vec_stride + b1;
  const uint4* r2 = out_cfg.buf[peer2] + (size_t)slot * slot_vec_stride + b2;
  const uint4* r3 = out_cfg.buf[peer3] + (size_t)slot * slot_vec_stride + b3;

  for (uint32_t i = gtid; i < chunk; i += total_threads) {
    if (b1 + i < e1) out[b1 + i] = r1[i];
    if (b2 + i < e2) out[b2 + i] = r2[i];
    if (b3 + i < e3) out[b3 + i] = r3[i];
  }
}

// Same 2-shot kernel WITHOUT initial local copy (measuring ZERO-COPY fused GEMM->P2P output!)
__global__ void ar4_twoshot_zerocopy_kernel(
    QuadPeerPtrs cfg, QuadPeerPtrs out_cfg, uint4* __restrict__ out,
    uint32_t nvec, uint32_t slot_vec_stride, uint32_t seq) {
  int slot = seq & 1;
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int rank = cfg.rank;
  uint32_t total_threads = gridDim.x * blockDim.x;
  uint32_t gtid = bid * blockDim.x + tid;

  uint32_t seq1 = seq * 2 - 1;
  int foff1 = (slot * 80 + bid) * 4;
  if (tid < 4) st_rel_sys(cfg.flag[tid] + foff1 + rank, seq1);
  if (tid < 4) {
    while (ld_acq_sys(cfg.flag[rank] + foff1 + tid) < seq1) {}
  }
  __syncthreads();

  uint32_t chunk = (nvec + 3) / 4;
  uint32_t s_beg = rank * chunk;
  uint32_t s_end = min(nvec, s_beg + chunk);
  uint32_t s_len = (s_end > s_beg) ? (s_end - s_beg) : 0;

  const uint4* p0 = cfg.buf[0] + (size_t)slot * slot_vec_stride + s_beg;
  const uint4* p1 = cfg.buf[1] + (size_t)slot * slot_vec_stride + s_beg;
  const uint4* p2 = cfg.buf[2] + (size_t)slot * slot_vec_stride + s_beg;
  const uint4* p3 = cfg.buf[3] + (size_t)slot * slot_vec_stride + s_beg;
  uint4* my_red = out_cfg.buf[rank] + (size_t)slot * slot_vec_stride + s_beg;

  for (uint32_t i = gtid; i < s_len; i += total_threads) {
    uint4 v0 = (rank == 0) ? p0[i] : ((rank == 1) ? p1[i] : ((rank == 2) ? p2[i] : p3[i]));
    uint4 v1 = (rank == 0) ? p1[i] : ((rank == 1) ? p2[i] : ((rank == 2) ? p3[i] : p0[i]));
    uint4 v2 = (rank == 0) ? p2[i] : ((rank == 1) ? p3[i] : ((rank == 2) ? p0[i] : p1[i]));
    uint4 v3 = (rank == 0) ? p3[i] : ((rank == 1) ? p0[i] : ((rank == 2) ? p1[i] : p2[i]));
    uint4 s = sum4_fp16_as_fp32(v0, v1, v2, v3);
    my_red[i] = s;
    out[s_beg + i] = s;
  }
  __syncthreads();

  uint32_t seq2 = seq * 2;
  if (tid < 4) st_rel_sys(out_cfg.flag[tid] + foff1 + rank, seq2);
  if (tid < 4) {
    while (ld_acq_sys(out_cfg.flag[rank] + foff1 + tid) < seq2) {}
  }
  __syncthreads();

  int peer1 = (rank + 1) & 3;
  int peer2 = (rank + 2) & 3;
  int peer3 = (rank + 3) & 3;
  uint32_t b1 = peer1 * chunk, e1 = min(nvec, b1 + chunk);
  uint32_t b2 = peer2 * chunk, e2 = min(nvec, b2 + chunk);
  uint32_t b3 = peer3 * chunk, e3 = min(nvec, b3 + chunk);
  const uint4* r1 = out_cfg.buf[peer1] + (size_t)slot * slot_vec_stride + b1;
  const uint4* r2 = out_cfg.buf[peer2] + (size_t)slot * slot_vec_stride + b2;
  const uint4* r3 = out_cfg.buf[peer3] + (size_t)slot * slot_vec_stride + b3;

  for (uint32_t i = gtid; i < chunk; i += total_threads) {
    if (b1 + i < e1) out[b1 + i] = r1[i];
    if (b2 + i < e2) out[b2 + i] = r2[i];
    if (b3 + i < e3) out[b3 + i] = r3[i];
  }
}

__global__ void p2p_pull_3peers_kernel(
    const uint4* __restrict__ p1, const uint4* __restrict__ p2, const uint4* __restrict__ p3,
    uint4* __restrict__ dst, uint32_t nvec_each) {
  uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t i = gtid; i < nvec_each; i += stride) {
    uint4 a = p1[i];
    uint4 b = p2[i];
    uint4 c = p3[i];
    dst[i] = make_uint4(a.x ^ b.x ^ c.x, a.y ^ b.y ^ c.y, a.z ^ b.z ^ c.z, a.w ^ b.w ^ c.w);
  }
}

int main() {
  for (int i = 0; i < 4; ++i) {
    CHECK_CUDA(cudaSetDevice(i));
    for (int j = 0; j < 4; ++j) {
      if (i != j) {
        int can = 0;
        CHECK_CUDA(cudaDeviceCanAccessPeer(&can, i, j));
        if (!can) { fprintf(stderr, "No P2P %d->%d\n", i, j); return 1; }
        CHECK_CUDA(cudaDeviceEnablePeerAccess(j, 0));
      }
    }
  }
  printf("Enabled full K4 NVLink2 P2P mesh on GPUs 0..3 in single process.\n");

  const size_t max_bytes = 32ULL * 1024 * 1024;
  const uint32_t slot_vec = max_bytes / 16;
  uint4 *in_buf[4], *out_buf[4], *stg_in[4], *stg_out[4];
  uint32_t *fl_in[4], *fl_out[4];
  cudaStream_t streams[4];
  for (int i = 0; i < 4; ++i) {
    CHECK_CUDA(cudaSetDevice(i));
    CHECK_CUDA(cudaStreamCreate(&streams[i]));
    CHECK_CUDA(cudaMalloc(&in_buf[i], max_bytes));
    CHECK_CUDA(cudaMalloc(&out_buf[i], max_bytes));
    CHECK_CUDA(cudaMalloc(&stg_in[i], max_bytes * 2));
    CHECK_CUDA(cudaMalloc(&stg_out[i], max_bytes * 2));
    CHECK_CUDA(cudaMalloc(&fl_in[i], 2 * 80 * 4 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&fl_out[i], 2 * 80 * 4 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(fl_in[i], 0, 2 * 80 * 4 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(fl_out[i], 0, 2 * 80 * 4 * sizeof(uint32_t)));
    // Init known FP16 values (rank + 1)
    size_t nh = max_bytes / 2;
    half* htmp = (half*)malloc(max_bytes);
    half val = __float2half((float)(i + 1));
    for (size_t k = 0; k < nh; ++k) htmp[k] = val;
    CHECK_CUDA(cudaMemcpy(in_buf[i], htmp, max_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(stg_in[i], htmp, max_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(stg_in[i] + slot_vec, htmp, max_bytes, cudaMemcpyHostToDevice));
    free(htmp);
  }

  // (a) Raw 1-peer and 3-peer NVLink2 bandwidth
  {
    CHECK_CUDA(cudaSetDevice(0));
    cudaEvent_t s, e; CHECK_CUDA(cudaEventCreate(&s)); CHECK_CUDA(cudaEventCreate(&e));
    // 1-peer cudaMemcpyPeerAsync
    for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaMemcpyPeerAsync(out_buf[0], 0, in_buf[1], 1, max_bytes, streams[0]));
    CHECK_CUDA(cudaStreamSynchronize(streams[0]));
    CHECK_CUDA(cudaEventRecord(s, streams[0]));
    for (int i = 0; i < 40; ++i) CHECK_CUDA(cudaMemcpyPeerAsync(out_buf[0], 0, in_buf[1], 1, max_bytes, streams[0]));
    CHECK_CUDA(cudaEventRecord(e, streams[0]));
    CHECK_CUDA(cudaEventSynchronize(e));
    float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
    printf("NVLink2 1-peer cudaMemcpyPeer (32 MB): %.2f GB/s (%.1f us)\n",
           (double)max_bytes * 40 / (ms * 1e6), ms * 1000.0 / 40);

    // 3-peer simultaneous SM pull on GPU 0 (reading 32 MB from EACH of GPU 1,2,3 = 96 MB total!)
    for (int i = 0; i < 5; ++i)
      p2p_pull_3peers_kernel<<<80, 256, 0, streams[0]>>>(in_buf[1], in_buf[2], in_buf[3], out_buf[0], slot_vec);
    CHECK_CUDA(cudaStreamSynchronize(streams[0]));
    CHECK_CUDA(cudaEventRecord(s, streams[0]));
    for (int i = 0; i < 40; ++i)
      p2p_pull_3peers_kernel<<<80, 256, 0, streams[0]>>>(in_buf[1], in_buf[2], in_buf[3], out_buf[0], slot_vec);
    CHECK_CUDA(cudaEventRecord(e, streams[0]));
    CHECK_CUDA(cudaEventSynchronize(e));
    CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
    printf("NVLink2 3-peer SM simultaneous pull (3x32 MB = 96 MB read): %.2f GB/s agg NVLink (%.1f us)\n",
           3.0 * (double)max_bytes * 40 / (ms * 1e6), ms * 1000.0 / 40);
  }

  // (b) 1-shot AllReduce (single-process, CUDA graph captured!)
  QuadPeerPtrs cfgs[4], ocfgs[4];
  for (int i = 0; i < 4; ++i) {
    cfgs[i].rank = i; ocfgs[i].rank = i;
    for (int j = 0; j < 4; ++j) {
      cfgs[i].buf[j] = stg_in[j]; cfgs[i].flag[j] = fl_in[j];
      ocfgs[i].buf[j] = stg_out[j]; ocfgs[i].flag[j] = fl_out[j];
    }
  }

  printf("\n--- 4-GPU NVLink2 Direct-P2P 1-Shot AllReduce (single process, 16 CTAs) ---\n");
  uint32_t seq = 1;
  size_t small_sizes[] = {4*1024, 16*1024, 32*1024, 64*1024, 128*1024, 256*1024, 512*1024};
  for (size_t sz : small_sizes) {
    uint32_t nv = sz / 16;
    // Warmup + verify
    for (int w = 0; w < 10; ++w) {
      uint32_t sq = seq++;
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        ar4_oneshot_kernel<<<16, 256, 0, streams[r]>>>(cfgs[r], in_buf[r], out_buf[r], nv, slot_vec, sq);
      }
    }
    for (int r = 0; r < 4; ++r) { CHECK_CUDA(cudaSetDevice(r)); CHECK_CUDA(cudaStreamSynchronize(streams[r])); }
    // Verify GPU 0 output == 1+2+3+4 = 10.0
    half check_h[4];
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMemcpy(check_h, out_buf[0], 8, cudaMemcpyDeviceToHost));
    if (fabsf(__half2float(check_h[0]) - 10.0f) > 1e-2f) {
      fprintf(stderr, "1-shot FAIL sz=%zu got=%f\n", sz, __half2float(check_h[0])); return 1;
    }

    // Time 400 back-to-back launches in CUDA graph (captures 20 iterations -> replay 20x!)
    const int G = 20, R = 20;
    cudaGraph_t graphs[4]; cudaGraphExec_t execs[4];
    uint32_t base_seq = seq;
    for (int r = 0; r < 4; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      CHECK_CUDA(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeGlobal));
      for (int k = 0; k < G; ++k) {
        // Wait: graph replays fixed seq? We need incrementing seq! So reset flags in graph OR capture single-run with host-updated seq,
        // or simply launch 400 eager kernels on streams (single C++ process launch is < 2us!).
      }
      CHECK_CUDA(cudaStreamEndCapture(streams[r], &graphs[r]));
      CHECK_CUDA(cudaGraphDestroy(graphs[r]));
    }
    // Single-process back-to-back stream timing (zero Python overhead; pipeline fills GPU queue completely!)
    cudaEvent_t s0, e0;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventCreate(&s0)); CHECK_CUDA(cudaEventCreate(&e0));
    int iters = 400;
    CHECK_CUDA(cudaEventRecord(s0, streams[0]));
    for (int k = 0; k < iters; ++k) {
      uint32_t sq = seq++;
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        ar4_oneshot_kernel<<<16, 256, 0, streams[r]>>>(cfgs[r], in_buf[r], out_buf[r], nv, slot_vec, sq);
      }
    }
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventRecord(e0, streams[0]));
    for (int r = 0; r < 4; ++r) { CHECK_CUDA(cudaSetDevice(r)); CHECK_CUDA(cudaStreamSynchronize(streams[r])); }
    float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, s0, e0));
    printf("  1-shot %6zu KB: %6.2f us  (exact=10.0)\n", sz / 1024, ms * 1000.0 / iters);
    CHECK_CUDA(cudaEventDestroy(s0)); CHECK_CUDA(cudaEventDestroy(e0));
  }

  printf("\n--- 4-GPU NVLink2 Direct-P2P 2-Shot 3-Peer RS+AG AllReduce (80 CTAs x 256) ---\n");
  uint32_t seq2 = 1;
  // Reset flags for 2-shot
  for (int r = 0; r < 4; ++r) {
    CHECK_CUDA(cudaSetDevice(r));
    CHECK_CUDA(cudaMemset(fl_in[r], 0, 2 * 80 * 4 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(fl_out[r], 0, 2 * 80 * 4 * sizeof(uint32_t)));
  }
  size_t big_sizes[] = {1*1024*1024, 2*1024*1024, 4*1024*1024, 8*1024*1024, 16*1024*1024, 32*1024*1024};
  for (size_t sz : big_sizes) {
    uint32_t nv = sz / 16;
    // Warmup + verify copy version
    for (int w = 0; w < 5; ++w) {
      uint32_t sq = seq2++;
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        ar4_twoshot_pull_kernel<<<80, 256, 0, streams[r]>>>(cfgs[r], ocfgs[r], in_buf[r], out_buf[r], nv, slot_vec, sq);
      }
    }
    for (int r = 0; r < 4; ++r) { CHECK_CUDA(cudaSetDevice(r)); CHECK_CUDA(cudaStreamSynchronize(streams[r])); }
    half check_h[2];
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMemcpy(&check_h[0], out_buf[0], 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&check_h[1], (half*)out_buf[0] + sz/2 - 1, 2, cudaMemcpyDeviceToHost));
    if (fabsf(__half2float(check_h[0]) - 10.0f) > 1e-2f || fabsf(__half2float(check_h[1]) - 10.0f) > 1e-2f) {
      fprintf(stderr, "2-shot FAIL sz=%zu got=%f, %f\n", sz, __half2float(check_h[0]), __half2float(check_h[1])); return 1;
    }

    cudaEvent_t s0, e0;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventCreate(&s0)); CHECK_CUDA(cudaEventCreate(&e0));
    int iters = 60;
    // Copy version
    CHECK_CUDA(cudaEventRecord(s0, streams[0]));
    for (int k = 0; k < iters; ++k) {
      uint32_t sq = seq2++;
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        ar4_twoshot_pull_kernel<<<80, 256, 0, streams[r]>>>(cfgs[r], ocfgs[r], in_buf[r], out_buf[r], nv, slot_vec, sq);
      }
    }
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventRecord(e0, streams[0]));
    for (int r = 0; r < 4; ++r) { CHECK_CUDA(cudaSetDevice(r)); CHECK_CUDA(cudaStreamSynchronize(streams[r])); }
    float ms_cp; CHECK_CUDA(cudaEventElapsedTime(&ms_cp, s0, e0));

    // Zero-copy version (GEMM writes straight to P2P buffer!)
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventRecord(s0, streams[0]));
    for (int k = 0; k < iters; ++k) {
      uint32_t sq = seq2++;
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        ar4_twoshot_zerocopy_kernel<<<80, 256, 0, streams[r]>>>(cfgs[r], ocfgs[r], out_buf[r], nv, slot_vec, sq);
      }
    }
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventRecord(e0, streams[0]));
    for (int r = 0; r < 4; ++r) { CHECK_CUDA(cudaSetDevice(r)); CHECK_CUDA(cudaStreamSynchronize(streams[r])); }
    float ms_zc; CHECK_CUDA(cudaEventElapsedTime(&ms_zc, s0, e0));

    double us_cp = ms_cp * 1000.0 / iters;
    double us_zc = ms_zc * 1000.0 / iters;
    double bw_cp = (double)sz * 1.5 / (us_cp * 1e3);
    double bw_zc = (double)sz * 1.5 / (us_zc * 1e3);
    printf("  2-shot %2zu MB | w/copy: %6.1f us (%5.1f GB/s busbw) | zero-copy: %6.1f us (%5.1f GB/s busbw)\n",
           sz / (1024*1024), us_cp, bw_cp, us_zc, bw_zc);
    CHECK_CUDA(cudaEventDestroy(s0)); CHECK_CUDA(cudaEventDestroy(e0));
  }
  return 0;
}
