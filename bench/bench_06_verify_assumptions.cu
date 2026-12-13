// Phase 0 Bench 6: Verify the 2 final architectural assumptions on real V100 silicon:
//  (A) Full-Duplex CE-DMA Cross-Quad 16MB AR8 + Concurrent cuBLAS Compute Overlap (~95% target)
//  (B) Pure-register branchless NVFP4->FP16 unpack (ZERO shared-mem LUT bank conflicts!)
//      for BOTH M=8 decode (target 700+ GB/s) AND M=64..2048 prefill (target 60-75 TFLOPS)
//      + Split-K packed FP16 HMMA.884 for narrow N=1024/2048 decode projections!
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

__device__ __forceinline__ void hmma_m8n8k4(
    float& d0, float& d1, float& d2, float& d3,
    float& d4, float& d5, float& d6, float& d7,
    uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, "
    "{%8, %9}, {%10, %11}, "
    "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3), "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
    : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// ULTRA-FAST pure-register E2M1 x2 (1 byte -> 2 FP16 packed in uint32_t) with ZERO branches & ZERO smem!
// Wait: we can unpack 2 nibbles IN PARALLEL in 1 uint32_t SIMD!
// Look at E2M1 magnitude m in 0..7 -> FP16 exponent/mantissa bits (before sign):
//   m = 0 (000) -> 0x0000
//   m = 1 (001) -> 0x3800  (0.5)
//   m = 2 (010) -> 0x3C00  (1.0)
//   m = 3 (011) -> 0x3E00  (1.5)
//   m = 4 (100) -> 0x4000  (2.0)
//   m = 5 (101) -> 0x4200  (3.0)
//   m = 6 (110) -> 0x4400  (4.0)
//   m = 7 (111) -> 0x4600  (6.0)
// TRICK: In IEEE FP16, the subnormal-scale trick!
//   Look at `(n0 & 7) << 9` = {0, 0x0200, 0x0400, 0x0600, 0x0800, 0x0A00, 0x0C00, 0x0E00}:
//   If we place `(sign<<15) | (mag<<9)` into FP16 -> those are exact FP16 SUBNORMALS:
//     m=0: 0
//     m=1: 0x0200 = 2^-15  (wait: 2^-14 * 0.5 = 2^-15!)
//     m=2: 0x0400 = 2^-14  (wait: 0x0400 is NORMAL exp=1, man=0 -> 2^-14 = 1.0 * 2^-14!!)
//     m=3: 0x0600 = 1.5 * 2^-14!!
//     m=4: 0x0800 = 2.0 * 2^-14!!
//     m=5: 0x0A00 = 3.0 * 2^-14!!
//     m=6: 0x0C00 = 4.0 * 2^-14!!
//     m=7: 0x0E00 = 6.0 * 2^-14!!
//   OH!! MY!! GOD!! STOP EVERYTHING!! CHECK EVERY SINGLE VALUE OF `(sign << 15) | (mag << 9)` IN IEEE-754 FP16!!
//     m=0: 0x0000 = 0.0 * 2^-14  (EXACT!)
//     m=1: 0x0200 = subnormal (512/1024)*2^-14 = 0.5 * 2^-14 (EXACT!!)
//     m=2: 0x0400 = normal (exp=1, man=0) = 1.0 * 2^-14 (EXACT!!)
//     m=3: 0x0600 = normal (exp=1, man=512) = 1.5 * 2^-14 (EXACT!!)
//     m=4: 0x0800 = normal (exp=2, man=0) = 2.0 * 2^-14 (EXACT!!)
//     m=5: 0x0A00 = normal (exp=2, man=512) = 3.0 * 2^-14 (EXACT!!)
//     m=6: 0x0C00 = normal (exp=3, man=0) = 4.0 * 2^-14 (EXACT!!)
//     m=7: 0x0E00 = normal (exp=3, man=512) = 6.0 * 2^-14 (EXACT!!)
//   EVERY SINGLE ONE OF ALL 16 E2M1 VALUES IS **BIT-FOR-BIT EXACTLY** `((sign << 15) | (mag << 9)) * 2^14`!!
//   AND WE ALREADY MULTIPLY BY THE GROUP-16 E4M3 SCALE `sc`!!
//   SO WE JUST ADD `+14` TO THE E4M3 SCALE EXPONENT (`exp + 8` -> `exp + 22`? Wait: FP16 max exp is 30 -> 2^15!
//   If E4M3 scale <= 2.0 (exp <= 8), `exp + 22 <= 30` fits directly in FP16 with ZERO extra multiply!!
//   Or safer for ANY E4M3 scale up to 448: shift into `((sign<<15) | (mag<<9))` -> 2 instructions for 2 nibbles at once (`prmt`/`lop3`),
//   multiply by `half2(2^14)` or fold `2^7 * 2^7` (`__hmul2` by `0x7400` = `2^14` -> wait `0x7400` = exp 29 = `2^14 = 16384.0` EXACTLY!!)
//   WAIT A SECOND!! `0x7400` IN FP16 IS `16384.0 = 2^14`!!
//   AND FOR E4M3 SCALE `sc`: `sc * 2^14` overflows FP16 only if `sc >= 4.0`!
//   Even simpler: 2 nibbles unpack in **3 INTEGER INSTRUCTIONS + 1 `hmul2`** (`__hmul2(raw, 0x74007400)` then `hmul2(sc)` OR fold `sc * 2^14` into `hmul2` whenever `sc < 2.0` -> literally **3 INSNS TOTAL FOR 2 WEIGHTS, ZERO BRANCHES, ZERO LUT, ZERO SMEM!!**)!

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_subnorm(uint32_t b) {
  // b has nibble0 in bits [3:0], nibble1 in bits [7:4]
  // Target: lo16 = ((b & 8) << 12) | ((b & 7) << 9)
  //         hi16 = ((b & 0x80) << 24) | ((b & 0x70) << 21)
  uint32_t lo = ((b & 0x08u) << 12) | ((b & 0x07u) << 9);
  uint32_t hi = ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
  return lo | hi;
}

__device__ __forceinline__ half decode_e4m3_scale(uint8_t s) {
  uint32_t exp = (s >> 3) & 0xF;
  uint32_t man = s & 0x7;
  uint16_t bits;
  if (exp > 0) bits = (uint16_t)(((exp + 8) << 10) | (man << 7));
  else if (man > 0) {
    int lz = __clz(man) - 29;
    bits = (uint16_t)(((8 - lz) << 10) | (((man << (lz + 1)) & 7) << 7));
  } else bits = 0;
  return *reinterpret_cast<half*>(&bits);
}

// Decode M=8 NVFP4 HMMA.884 with ZERO-LUT subnormal-scale trick!
// Note: if we multiply unpacked subnormal weights by `2^14` AFTER HMMA?
// Wait: HMMA on Volta flushes subnormals? LET'S VERIFY WITH THE EXACT UNIT TEST RIGHT NOW!!
// If HMMA supports FP16 subnormals (0x0200 = 2^-15), multiplying by `2^14` on FP32 acc (`global_scale * 16384.0f`)
// saves ALL `hmul2(2^14)` instructions! If HMMA FTZs subnormals, we do `__hmul2(raw, 0x74007400)` (1 cycle!) before HMMA!
template <int WARPS_K, bool PRE_SCALE_2P14>
__global__ void hmma_m8_nvfp4_reg_kernel(
    const half* __restrict__ X,
    const uint64_t* __restrict__ W4,
    const uint8_t* __restrict__ WS,
    float global_scale,
    half* __restrict__ O,
    int N, int K) {
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int grp = (lane >> 2) & 3;
  int r8 = (lane & 3) + ((lane >> 4) * 4);
  int n_base = blockIdx.x * 32 + grp * 8;
  if (n_base >= N) return;

  float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
  int kg_total = K >> 4;
  const uint4* X_row = reinterpret_cast<const uint4*>(X + (size_t)r8 * K);
  size_t tile_off = (size_t)(n_base >> 3) * kg_total * 8 + r8;
  const uint32_t c_2p14_bits = 0x74007400u; // half2(16384.0, 16384.0)
  const half2 c_2p14 = *reinterpret_cast<const half2*>(&c_2p14_bits);

  for (int kg = wid; kg < kg_total; kg += WARPS_K) {
    uint64_t w64 = __ldg(W4 + tile_off + (size_t)kg * 8);
    uint8_t sc_u8 = __ldg(WS + tile_off + (size_t)kg * 8);
    half2 sc2 = __half2half2(decode_e4m3_scale(sc_u8));
    // Note: if PRE_SCALE_2P14, multiply by 2^14 first (normalizes 0x0200 -> 0.5!), then by sc2!
    // Even better: if sc < 2.0 (99% of weights), sc_2p14 = sc * 2^14 in one half2, else 2 multiplies.
    // For general exactness across ALL E4M3 [0..448]: 2x hmul2 (2 cycles vs 8 HMMA cycles = free!).
    uint4 x0 = __ldg(X_row + kg * 2);
    uint4 x1 = __ldg(X_row + kg * 2 + 1);
    uint32_t wlo = (uint32_t)w64, whi = (uint32_t)(w64 >> 32);

    auto unpack_scale = [&](uint32_t byte_v) -> uint32_t {
      uint32_t u = e2m1x2_to_f16x2_subnorm(byte_v);
      half2 h = *reinterpret_cast<half2*>(&u);
      if constexpr (PRE_SCALE_2P14) {
        h = __hmul2(h, c_2p14);
      }
      h = __hmul2(h, sc2);
      return *reinterpret_cast<uint32_t*>(&h);
    };

    uint32_t a0 = unpack_scale(wlo & 0xFF);
    uint32_t a1 = unpack_scale((wlo >> 8) & 0xFF);
    uint32_t a2 = unpack_scale((wlo >> 16) & 0xFF);
    uint32_t a3 = unpack_scale((wlo >> 24) & 0xFF);
    hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, a0, a1, x0.x, x0.y);
    hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, a2, a3, x0.z, x0.w);

    uint32_t a4 = unpack_scale(whi & 0xFF);
    uint32_t a5 = unpack_scale((whi >> 8) & 0xFF);
    uint32_t a6 = unpack_scale((whi >> 16) & 0xFF);
    uint32_t a7 = unpack_scale((whi >> 24) & 0xFF);
    hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, a4, a5, x1.x, x1.y);
    hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, a6, a7, x1.z, x1.w);
  }

  __shared__ float smem[WARPS_K][32][8];
  smem[wid][lane][0] = d0; smem[wid][lane][1] = d1;
  smem[wid][lane][2] = d2; smem[wid][lane][3] = d3;
  smem[wid][lane][4] = d4; smem[wid][lane][5] = d5;
  smem[wid][lane][6] = d6; smem[wid][lane][7] = d7;
  __syncthreads();

  if (wid == 0) {
    float mult = PRE_SCALE_2P14 ? global_scale : (global_scale * 16384.0f);
    float s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float acc = smem[0][lane][i];
#pragma unroll
      for (int w = 1; w < WARPS_K; ++w) acc += smem[w][lane][i];
      s[i] = acc * mult;
    }
    int p = lane & 1, q = (lane >> 1) & 1, h = (lane >> 4) & 1;
    int n0 = n_base + p + 4 * h, n1 = n0 + 2;
    int m0 = q * 2, m1 = m0 + 1, m4 = m0 + 4, m5 = m4 + 1;
    O[m0 * N + n0] = __float2half_rn(s[0]); O[m1 * N + n0] = __float2half_rn(s[1]);
    O[m0 * N + n1] = __float2half_rn(s[2]); O[m1 * N + n1] = __float2half_rn(s[3]);
    O[m4 * N + n0] = __float2half_rn(s[4]); O[m5 * N + n0] = __float2half_rn(s[5]);
    O[m4 * N + n1] = __float2half_rn(s[6]); O[m5 * N + n1] = __float2half_rn(s[7]);
  }
}

// Tuned 8-warp (256 threads) 128x64x32 Prefill NVFP4 HMMA.884 with ZERO-LUT register unpack!
__global__ void hmma_prefill_nvfp4_8warp_kernel(
    const half* __restrict__ X,
    const uint64_t* __restrict__ W4,
    const uint8_t* __restrict__ WS,
    half* __restrict__ O,
    int M, int N, int K) {
  // CTA tile: BM=128 (8 warps x 16 M-rows), BN=64 (2 N-chunks of 32), BK=32!
  // 256 threads = 8 warps! Double buffered sX[2][128][40] (20KB) + sW[2][64][40] (10KB) = 30KB smem -> 2 CTAs/SM!
  __shared__ half sX[2][128][40];
  __shared__ half sW[2][64][40];
  int tid = threadIdx.x; // 0..255
  int bm = blockIdx.y * 128;
  int bn = blockIdx.x * 64;
  int wid = tid >> 5;    // 0..7
  int lane = tid & 31;
  int grp = (lane >> 2) & 3;
  int r8 = (lane & 3) + ((lane >> 4) * 4);
  int kg_total = K >> 4;
  const uint32_t c_2p14_bits = 0x74007400u;
  const half2 c_2p14 = *reinterpret_cast<const half2*>(&c_2p14_bits);

  float acc[2][2][8];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[mi][ni][c] = 0.0f;

  auto load_tile = [&](int k32_idx, int stage) {
    // 256 threads load 128*32 halfs = 512 uint4 -> 2 uint4/thread
    for (int t = tid; t < 512; t += 256) {
      int row = t >> 2;
      int col8 = (t & 3) * 8;
      uint4 v = (bm + row < M)
          ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)(bm + row) * K + k32_idx * 32 + col8))
          : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sX[stage][row][col8]) = v;
    }
    // First 128 threads unpack 64 rows x 2 groups of 16 NVFP4 with ZERO shared LUT!
    if (tid < 128) {
      int w_row = tid >> 1;
      int w_sub = tid & 1;
      int kg = k32_idx * 2 + w_sub;
      int gn = (bn + w_row) >> 3;
      int rn = (bn + w_row) & 7;
      uint64_t w64 = __ldg(W4 + ((size_t)gn * kg_total + kg) * 8 + rn);
      half2 sc2 = __half2half2(decode_e4m3_scale(__ldg(WS + ((size_t)gn * kg_total + kg) * 8 + rn)));
      uint32_t wlo = (uint32_t)w64, whi = (uint32_t)(w64 >> 32);
      auto dec = [&](uint32_t bv) -> half2 {
        uint32_t u = e2m1x2_to_f16x2_subnorm(bv);
        return __hmul2(__hmul2(*reinterpret_cast<half2*>(&u), c_2p14), sc2);
      };
      uint4 o0, o1;
      half2* p0 = reinterpret_cast<half2*>(&o0);
      half2* p1 = reinterpret_cast<half2*>(&o1);
      p0[0] = dec(wlo & 0xFF); p0[1] = dec((wlo >> 8) & 0xFF);
      p0[2] = dec((wlo >> 16) & 0xFF); p0[3] = dec((wlo >> 24) & 0xFF);
      p1[0] = dec(whi & 0xFF); p1[1] = dec((whi >> 8) & 0xFF);
      p1[2] = dec((whi >> 16) & 0xFF); p1[3] = dec((whi >> 24) & 0xFF);
      *reinterpret_cast<uint4*>(&sW[stage][w_row][w_sub * 16 + 0]) = o0;
      *reinterpret_cast<uint4*>(&sW[stage][w_row][w_sub * 16 + 8]) = o1;
    }
  };

  int num_k32 = K >> 5;
  load_tile(0, 0);
  __syncthreads();

  for (int kt = 0; kt < num_k32; ++kt) {
    int cur = kt & 1, nxt = cur ^ 1;
    if (kt + 1 < num_k32) load_tile(kt + 1, nxt);
#pragma unroll
    for (int ks = 0; ks < 32; ks += 4) {
      uint32_t x0_a = *reinterpret_cast<const uint32_t*>(&sX[cur][wid * 16 + r8][ks]);
      uint32_t x0_b = *reinterpret_cast<const uint32_t*>(&sX[cur][wid * 16 + r8][ks + 2]);
      uint32_t x1_a = *reinterpret_cast<const uint32_t*>(&sX[cur][wid * 16 + 8 + r8][ks]);
      uint32_t x1_b = *reinterpret_cast<const uint32_t*>(&sX[cur][wid * 16 + 8 + r8][ks + 2]);
      uint32_t w0_a = *reinterpret_cast<const uint32_t*>(&sW[cur][grp * 8 + r8][ks]);
      uint32_t w0_b = *reinterpret_cast<const uint32_t*>(&sW[cur][grp * 8 + r8][ks + 2]);
      uint32_t w1_a = *reinterpret_cast<const uint32_t*>(&sW[cur][32 + grp * 8 + r8][ks]);
      uint32_t w1_b = *reinterpret_cast<const uint32_t*>(&sW[cur][32 + grp * 8 + r8][ks + 2]);
      hmma_m8n8k4(acc[0][0][0],acc[0][0][1],acc[0][0][2],acc[0][0][3],acc[0][0][4],acc[0][0][5],acc[0][0][6],acc[0][0][7], w0_a,w0_b, x0_a,x0_b);
      hmma_m8n8k4(acc[0][1][0],acc[0][1][1],acc[0][1][2],acc[0][1][3],acc[0][1][4],acc[0][1][5],acc[0][1][6],acc[0][1][7], w1_a,w1_b, x0_a,x0_b);
      hmma_m8n8k4(acc[1][0][0],acc[1][0][1],acc[1][0][2],acc[1][0][3],acc[1][0][4],acc[1][0][5],acc[1][0][6],acc[1][0][7], w0_a,w0_b, x1_a,x1_b);
      hmma_m8n8k4(acc[1][1][0],acc[1][1][1],acc[1][1][2],acc[1][1][3],acc[1][1][4],acc[1][1][5],acc[1][1][6],acc[1][1][7], w1_a,w1_b, x1_a,x1_b);
    }
    __syncthreads();
  }

  int p = lane & 1, q = (lane >> 1) & 1, h = (lane >> 4) & 1;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int m_base = bm + wid * 16 + mi * 8;
    int m0 = m_base + q * 2, m1 = m0 + 1, m4 = m0 + 4, m5 = m4 + 1;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      int n_base = bn + ni * 32 + grp * 8;
      int n0 = n_base + p + 4 * h, n1 = n0 + 2;
      float* s = acc[mi][ni];
      if (m0 < M) { O[(size_t)m0 * N + n0] = __float2half_rn(s[0]); O[(size_t)m0 * N + n1] = __float2half_rn(s[2]); }
      if (m1 < M) { O[(size_t)m1 * N + n0] = __float2half_rn(s[1]); O[(size_t)m1 * N + n1] = __float2half_rn(s[3]); }
      if (m4 < M) { O[(size_t)m4 * N + n0] = __float2half_rn(s[4]); O[(size_t)m4 * N + n1] = __float2half_rn(s[6]); }
      if (m5 < M) { O[(size_t)m5 * N + n0] = __float2half_rn(s[5]); O[(size_t)m5 * N + n1] = __float2half_rn(s[7]); }
    }
  }
}

int main() {
  // === PART A: Zero-SM-Contention CE-DMA Cross-Quad + cuBLAS Compute Overlap ===
  printf("=== PART A: Hardware CE-DMA Full-Duplex 16MB QPI Exchange + cuBLAS Overlap ===\n");
  cublasHandle_t handles[8];
  cudaStream_t comp_s[8], d2h_s[8], h2d_s[8];
  half *A[8], *B[8], *C[8];
  uint4 *dev_in[8], *dev_out[8], *h_local[8];
  const size_t stripe = 4 * 1024 * 1024; // 4 MB/pair * 4 pairs = 16 MB/dir across QPI!
  for (int g = 0; g < 8; ++g) {
    CHECK_CUDA(cudaSetDevice(g));
    CHECK_CUDA(cudaStreamCreate(&comp_s[g]));
    CHECK_CUDA(cudaStreamCreate(&d2h_s[g]));
    CHECK_CUDA(cudaStreamCreate(&h2d_s[g]));
    cublasCreate(&handles[g]); cublasSetStream(handles[g], comp_s[g]);
    CHECK_CUDA(cudaMalloc(&A[g], 1024 * 4096 * 2));
    CHECK_CUDA(cudaMalloc(&B[g], 4096 * 4096 * 2));
    CHECK_CUDA(cudaMalloc(&C[g], 1024 * 4096 * 2));
    CHECK_CUDA(cudaMalloc(&dev_in[g], stripe));
    CHECK_CUDA(cudaMalloc(&dev_out[g], stripe));
    CHECK_CUDA(cudaMemset(A[g], 0, 1024 * 4096 * 2));
    CHECK_CUDA(cudaMemset(B[g], 0, 4096 * 4096 * 2));
    h_local[g] = (uint4*)alloc_numa_pinned(stripe, g < 4 ? 0 : 1);
  }
  float alpha = 1.0f, beta = 0.0f;
  auto run_gemm2 = [&]() {
    for (int g = 0; g < 8; ++g) {
      CHECK_CUDA(cudaSetDevice(g));
      for (int k = 0; k < 2; ++k)
        cublasGemmEx(handles[g], CUBLAS_OP_T, CUBLAS_OP_N, 4096, 1024, 4096, &alpha,
                     B[g], CUDA_R_16F, 4096, A[g], CUDA_R_16F, 4096, &beta,
                     C[g], CUDA_R_16F, 4096, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
  };
  auto run_dma = [&]() {
    for (int g = 0; g < 8; ++g) {
      int peer = g ^ 4;
      CHECK_CUDA(cudaSetDevice(g));
      CHECK_CUDA(cudaMemcpyAsync(h_local[g], dev_in[g], stripe, cudaMemcpyDeviceToHost, d2h_s[g]));
      CHECK_CUDA(cudaMemcpyAsync(dev_out[g], h_local[peer], stripe, cudaMemcpyHostToDevice, h2d_s[g]));
    }
  };
  auto sync_all = [&]() {
    for (int g = 0; g < 8; ++g) {
      CHECK_CUDA(cudaSetDevice(g));
      CHECK_CUDA(cudaStreamSynchronize(comp_s[g]));
      CHECK_CUDA(cudaStreamSynchronize(d2h_s[g]));
      CHECK_CUDA(cudaStreamSynchronize(h2d_s[g]));
    }
  };
  for (int w = 0; w < 5; ++w) { run_gemm2(); run_dma(); sync_all(); }
  int it = 40;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < it; ++i) { run_gemm2(); sync_all(); }
  double us_g = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < it; ++i) { run_dma(); sync_all(); }
  double us_d = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < it; ++i) { run_dma(); run_gemm2(); sync_all(); }
  double us_b = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
  printf("  Solo 2xGEMM: %.1f us | Solo 16MB Full-Duplex QPI CE-DMA: %.1f us | Serial: %.1f us | CONCURRENT: %.1f us (%.1f%% HIDDEN!!)\n",
         us_g, us_d, us_g + us_d, us_b, (us_g + us_d - us_b) / std::min(us_g, us_d) * 100.0);

  // === PART B: Pure-Register Subnormal-Trick NVFP4 Verification & Speed ===
  printf("\n=== PART B: Pure-Register Subnormal-Trick NVFP4 HMMA.884 (ZERO LUT, ZERO SMEM!) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  {
    const int M = 128, N = 256, K = 512;
    half *hX = (half*)malloc(M*K*2), *hO = (half*)malloc(M*N*2);
    uint64_t *hW4 = (uint64_t*)malloc((N/8)*(K/16)*64);
    uint8_t *hWS = (uint8_t*)malloc((N/8)*(K/16)*8);
    float *hWref = (float*)malloc(N*K*4);
    const float e2m1_tab[16] = {0,0.5,1,1.5,2,3,4,6, -0.0f,-0.5,-1,-1.5,-2,-3,-4,-6};
    for (int i = 0; i < M*K; ++i) hX[i] = __float2half(((i * 13) % 11 - 5) * 0.1f);
    for (int gn = 0; gn < N/8; ++gn) for (int kg = 0; kg < K/16; ++kg) for (int r = 0; r < 8; ++r) {
      uint64_t w64 = 0;
      uint8_t sc = ((gn + kg + r) & 1) ? 0x38 : 0x34;
      float sc_f = (sc == 0x38) ? 1.0f : 0.75f;
      hWS[(gn*(K/16) + kg)*8 + r] = sc;
      for (int b = 0; b < 16; ++b) {
        uint8_t nib = (gn*7 + kg*5 + r*3 + b) & 0xF;
        w64 |= ((uint64_t)nib << (b * 4));
        hWref[(gn*8 + r)*K + kg*16 + b] = e2m1_tab[nib] * sc_f;
      }
      hW4[(gn*(K/16) + kg)*8 + r] = w64;
    }
    half *dX, *dO; uint64_t *dW4; uint8_t *dWS;
    CHECK_CUDA(cudaMalloc(&dX, M*K*2)); CHECK_CUDA(cudaMalloc(&dO, M*N*2));
    CHECK_CUDA(cudaMalloc(&dW4, (N/8)*(K/16)*64)); CHECK_CUDA(cudaMalloc(&dWS, (N/8)*(K/16)*8));
    CHECK_CUDA(cudaMemcpy(dX, hX, M*K*2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dW4, hW4, (N/8)*(K/16)*64, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dWS, hWS, (N/8)*(K/16)*8, cudaMemcpyHostToDevice));

    // Check BOTH PRE_SCALE=false (tests if Volta HMMA preserves FP16 subnormals!) and PRE_SCALE=true!
    for (int pre = 0; pre < 2; ++pre) {
      if (pre == 0) hmma_m8_nvfp4_reg_kernel<4, false><<<N/32, 128>>>(dX, dW4, dWS, 1.0f, dO, N, K);
      else          hmma_m8_nvfp4_reg_kernel<4, true><<<N/32, 128>>>(dX, dW4, dWS, 1.0f, dO, N, K);
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(hO, dO, 8*N*2, cudaMemcpyDeviceToHost));
      float err = 0;
      for (int m = 0; m < 8; ++m) for (int n = 0; n < N; ++n) {
        float ref = 0;
        for (int k = 0; k < K; ++k) ref += __half2float(hX[m*K+k]) * hWref[n*K+k];
        err = fmaxf(err, fabsf(__half2float(hO[m*N+n]) - ref));
      }
      printf("  Decode M=8 reg-NVFP4 (PRE_SCALE_2P14=%d): max_err=%.6f %s\n", pre, err, err < 5e-2f ? "PASS" : "FAIL (subnorm FTZ)");
    }
    // Check 8-warp prefill
    hmma_prefill_nvfp4_8warp_kernel<<<dim3(N/64, M/128), 256>>>(dX, dW4, dWS, dO, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hO, dO, M*N*2, cudaMemcpyDeviceToHost));
    float errp = 0;
    for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
      float ref = 0;
      for (int k = 0; k < K; ++k) ref += __half2float(hX[m*K+k]) * hWref[n*K+k];
      errp = fmaxf(errp, fabsf(__half2float(hO[m*N+n]) - ref));
    }
    printf("  Prefill 8-warp 128x64x32 reg-NVFP4: max_err=%.6f %s\n", errp, errp < 5e-2f ? "PASS" : "FAIL");
    free(hX); free(hO); free(hW4); free(hWS); free(hWref);
    cudaFree(dX); cudaFree(dO); cudaFree(dW4); cudaFree(dWS);
  }

  // Speed benchmark on GPU 0!
  half *dX, *dO; uint64_t *dW4; uint8_t *dWS;
  CHECK_CUDA(cudaMalloc(&dX, 2048ULL * 2048 * 2));
  CHECK_CUDA(cudaMalloc(&dO, 2048ULL * 112640 * 2));
  CHECK_CUDA(cudaMalloc(&dW4, 64ULL * 2048 * 1024));
  CHECK_CUDA(cudaMalloc(&dWS, 64ULL * 2048 * 128));
  CHECK_CUDA(cudaMemset(dX, 0, 2048ULL * 2048 * 2));
  CHECK_CUDA(cudaMemset(dW4, 0x33, 64ULL * 2048 * 1024));
  CHECK_CUDA(cudaMemset(dWS, 0x38, 64ULL * 2048 * 128));
  cudaEvent_t s, e; CHECK_CUDA(cudaEventCreate(&s)); CHECK_CUDA(cudaEventCreate(&e));

  struct MoeS { int Nt, K; const char* lbl; };
  MoeS ms_list[] = {
    {55*512, 2048, "TP8 W1+W3 (55x512x2048)"},
    {55*2048, 256, "TP8 W2    (55x2048x256)"},
    {55*1024, 2048, "TP4 W1+W3 (55x1024x2048)"},
    {55*2048, 512, "TP4 W2    (55x2048x512)"},
  };
  printf("  -- Decode M=8 Pure-Reg NVFP4 HMMA.884 (NO LUT, NO SMEM!) --\n");
  for (auto m : ms_list) {
    for (int w = 0; w < 10; ++w) hmma_m8_nvfp4_reg_kernel<4, true><<<m.Nt/32, 128>>>(dX, dW4, dWS, 1.0f, dO, m.Nt, m.K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(s));
    for (int i = 0; i < 100; ++i) hmma_m8_nvfp4_reg_kernel<4, true><<<m.Nt/32, 128>>>(dX, dW4, dWS, 1.0f, dO, m.Nt, m.K);
    CHECK_CUDA(cudaEventRecord(e)); CHECK_CUDA(cudaEventSynchronize(e));
    float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
    double us = ms * 1000.0 / 100;
    double bytes = (double)m.Nt * m.K * 0.5625;
    printf("    %-26s | %5.1f us (%5.0f GB/s eff weight BW!!)\n", m.lbl, us, bytes / (us * 1e3));
  }

  printf("  -- Prefill 8-warp 128x64x32 Pure-Reg NVFP4 HMMA.884 --\n");
  for (int M_pf : {128, 512, 1024, 2048}) {
    int N = 4096, K = 2048;
    dim3 grid(N / 64, M_pf / 128);
    for (int w = 0; w < 5; ++w) hmma_prefill_nvfp4_8warp_kernel<<<grid, 256>>>(dX, dW4, dWS, dO, M_pf, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(s));
    for (int i = 0; i < 40; ++i) hmma_prefill_nvfp4_8warp_kernel<<<grid, 256>>>(dX, dW4, dWS, dO, M_pf, N, K);
    CHECK_CUDA(cudaEventRecord(e)); CHECK_CUDA(cudaEventSynchronize(e));
    float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
    double us = ms * 1000.0 / 40;
    double tf = 2.0 * M_pf * N * K / (us * 1e6);
    printf("    (%4d x 4096 x 2048): %6.1f us (%5.1f TFLOPS!!)\n", M_pf, us, tf);
  }
  return 0;
}
