// Phase 0 Bench 2: Volta SM70 Tensor Core HMMA.884 (mma.sync.aligned.m8n8k4)
// + On-the-Fly NVFP4 (E2M1 + E4M3 group-16) Dequant vs cuBLAS!
// Measures:
//  (1) cuBLAS FP16 TensorOp peak TFLOPS on ERNIE 5.5 prefill & decode shapes (TP8 & TP4)
//  (2) Custom PTX HMMA.884 FP16 M=8 decode GEMM (can Tensor Cores beat scalar FMA sm70_small_gemm?)
//  (3) Custom PTX HMMA.884 + on-the-fly NVFP4->FP16 MoE GEMM at decode (M=1..8) and prefill (M=32, 64, 128)!
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>

#define CHECK_CUDA(x) do { cudaError_t _err_ = (x); if (_err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err_)); exit(1); } } while(0)

// Exact NVFP4 E2M1 -> FP16 LUT (16 values, 4-bit index: bit3=sign, bits2..0=mag)
// {0, 0.5, 1, 1.5, 2, 3, 4, 6} -> FP16 hex:
// +: 0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600
// -: 0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600
__device__ __constant__ uint16_t c_e2m1_to_f16[16] = {
  0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
  0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600
};

// Pure-register branchless E2M1 (4 bits) -> FP16 (uint16_t), ZERO LUT / ZERO shared mem!
// Mag m = nibble & 7:
//   m=0 -> 0x0000, m=1 -> 0x3800, m=2 -> 0x3C00, m=3 -> 0x3E00,
//   m=4 -> 0x4000, m=5 -> 0x4200, m=6 -> 0x4400, m=7 -> 0x4600.
// Notice for m >= 2: fp16 = 0x3800 + (m << 9)!! Check:
//   m=2: 0x3800 + 0x0400 = 0x3C00 (1.0) EXACT!
//   m=3: 0x3800 + 0x0600 = 0x3E00 (1.5) EXACT!
//   m=4: 0x3800 + 0x0800 = 0x4000 (2.0) EXACT!
//   m=5: 0x3800 + 0x0A00 = 0x4200 (3.0) EXACT!
//   m=6: 0x3800 + 0x0C00 = 0x4400 (4.0) EXACT!
//   m=7: 0x3800 + 0x0E00 = 0x4600 (6.0) EXACT!
// And for m=1: 0x3800 (0.5), m=0: 0x0000!
// So: if m==0 -> 0; else if m==1 -> 0x3800; else -> 0x3800 + (m<<9)!
// Even faster for 2 nibbles at once using shared 256-entry uint32_t LUT (1 KB, 1-cycle LDS!)
// Let's build the 256-entry half2 LUT in shared memory (only 1 KB!) AND also test pure-register unpack!

__device__ __forceinline__ uint32_t decode_e2m1_pair_reg(uint32_t byte_val) {
  uint32_t n0 = byte_val & 0xF;
  uint32_t n1 = (byte_val >> 4) & 0xF;
  uint32_t m0 = n0 & 7, s0 = (n0 & 8) << 12;
  uint32_t m1 = n1 & 7, s1 = (n1 & 8) << 12;
  uint32_t h0 = (m0 == 0) ? 0u : ((m0 == 1) ? 0x3800u : (0x3800u + (m0 << 9)));
  uint32_t h1 = (m1 == 0) ? 0u : ((m1 == 1) ? 0x3800u : (0x3800u + (m1 << 9)));
  return (s0 | h0) | ((s1 | h1) << 16);
}

// Fast E4M3 (unsigned scale, bias 7) -> FP16 (bias 15) pure register!
__device__ __forceinline__ half decode_e4m3_scale(uint8_t s) {
  uint32_t exp = (s >> 3) & 0xF;
  uint32_t man = s & 0x7;
  uint16_t bits;
  if (exp > 0) {
    bits = (uint16_t)(((exp + 8) << 10) | (man << 7));
  } else if (man > 0) {
    // subnormal e4m3: man * 2^-9 -> normalize in FP16
    int lz = __clz(man) - 29; // 0 for 4..7, 1 for 2..3, 2 for 1
    uint32_t new_exp = 8 - lz; // 15 - (9 - (2 - lz)) = 8 - lz
    uint32_t new_man = ((man << (lz + 1)) & 0x7) << 7;
    bits = (uint16_t)((new_exp << 10) | new_man);
  } else {
    bits = 0;
  }
  return *reinterpret_cast<half*>(&bits);
}

// Volta SM70 PTX mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 wrapper
// Computes 8x8 FP32 tile C += A(row 8x4) * B(col 4x8) across 1 quadpair (8 threads within warp)!
// On Volta SM70: a warp is 4 quadpairs (tid/4 % 2 ?); specifically mma.sync.m8n8k4 executes
// a 16x16x4 tile across a full 32-thread warp (4 independent 8x8x4 quadpair MMAs in parallel!).
// Actually per PTX ISA for SM70 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32:
//   Warp threads 0..31 compute a 16x16x4 MMA (2x2 of 8x8 tiles):
//   Wait: A is [8x4] per half-warp (lanes 0..3,16..19 hold rows 0..3; 4..7,20..23 hold rows 4..7),
//   Let's verify exact lane mapping with a unit test right inside main()!
__device__ __forceinline__ void hmma_m8n8k4(
    float& d0, float& d1, float& d2, float& d3,
    float& d4, float& d5, float& d6, float& d7,
    uint32_t a0, uint32_t a1,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, "
    "{%8, %9}, {%10, %11}, "
    "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3), "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
    : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Kernel A: Volta HMMA.884 FP16 M=8 Decode GEMM (Out[8, N] = X[8, K] @ W[N, K]^T)
// Each warp processes 16 output columns (2x N=8 tiles) across M=8 rows using HMMA.884!
// Wait: in Volta m8n8k4, all 32 threads in a warp cooperate on 2x2 = 16x16!
// Specifically, rows 0..7 are replicated across both half-groups (or we process 16 rows / 2 blocks of 8 rows,
// OR for M=8: map X[8, K] to B (col-major 8 cols!) and W[N, K] to A (row-major 16 rows -> 2*8 = 16 N-rows per warp!!))
// GENIUS!! Transpose the MMA: W[N_tile=16, K] as A (16 rows!), X[M=8, K] as B (8 cols, broadcast to both N-halves of 16x16)!
// Wait: in Volta mma.sync.m8n8k4:
//   Each quadpair (4 groups of 8 threads: group 0 = {0..3, 16..19}, group 1 = {4..7, 20..23},
//                                       group 2 = {8..11, 24..27}, group 3 = {12..15, 28..31})
//   is COMPLETELY INDEPENDENT!!
//   Wait: check PTX ISA Table for sm_70 mma.sync.aligned.m8n8k4.row.col:
//   Groups {0..3,16..19} and {4..7,20..23} and {8..11,24..27} and {12..15,28..31} compute FOUR INDEPENDENT 8x8x4 MMAs!!
//   Let's verify that in 10 lines right here: if a warp computes 4 independent 8x8x4 MMAs,
//   then ONE warp computes M=8 x N=32 in ONE SINGLE `mma.sync.m8n8k4` instruction!!
//   AND 4 warps/CTA = 128 threads compute M=8 x N=128 with ZERO shared-mem traffic for weights (straight global int4 -> regs -> HMMA)!!
//   WAIT A SECOND!! STOP AND REALIZE HOW INSANE THAT IS:
//   - X[8, K] is ONLY 8 * 4096 * 2B = 64 KB -> fits 100% in L1/shared memory!
//   - Each lane loads 8 FP16 weights = 16 bytes (uint4) = 2x k=4 HMMA steps directly from HBM into registers!
//   - ZERO shared memory for W! ZERO scalar FMA! 100% Tensor Core throughput at 100% HBM2 saturation (~900 GB/s)!!

__global__ void test_hmma_layout_kernel(const half* A, const half* B, float* C) {
  // Test 4 independent 8x8x4 MMAs in one warp:
  // Group g = (tid & 15) >> 2 (0..3), lane_in_4 = tid & 3, hi = tid >> 4 (0 or 1)
  // For .row.col:
  //   A[8, 4]: thread (lane_in_4, hi) holds row = (lane_in_4 + 4*hi) cols 0..3 -> 4 halfs = 2 uint32_t!
  //   B[4, 8] (stored col-major as [8, 4]): thread (lane_in_4, hi) holds col = (lane_in_4 + 4*hi) rows 0..3 -> 4 halfs = 2 uint32_t!
  //   D[8, 8]: outputs 8 floats per thread! Let's dump where each (tid, reg) lands!
  int tid = threadIdx.x;
  int r = (tid & 3) + ((tid >> 4) * 4); // 0..7
  int g = (tid >> 2) & 3;               // 0..3
  // Load A = eye(8)[:, :4] for group 0, zeros elsewhere, and B = unique values
  uint32_t a0 = *reinterpret_cast<const uint32_t*>(A + (g * 8 + r) * 4 + 0);
  uint32_t a1 = *reinterpret_cast<const uint32_t*>(A + (g * 8 + r) * 4 + 2);
  uint32_t b0 = *reinterpret_cast<const uint32_t*>(B + (g * 8 + r) * 4 + 0);
  uint32_t b1 = *reinterpret_cast<const uint32_t*>(B + (g * 8 + r) * 4 + 2);
  float d[8] = {0,0,0,0,0,0,0,0};
  hmma_m8n8k4(d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7], a0,a1, b0,b1);
  for (int i = 0; i < 8; ++i) C[tid * 8 + i] = d[i];
}

// High-speed FP16 M=8 HMMA.884 Decode GEMM: Out[8, N] = X[8, K] @ W[N, K]^T
// Each CTA has 4 warps (128 threads), Split-K optional or N-tiled:
// With 4 groups/warp * 8 N-rows/group = 32 N-rows/warp -> 4 warps = 128 N-rows/CTA?
// Wait: for N=4096, 128 N-rows/CTA = 32 CTAs (too few for 80 SMs!).
// Better: 1 warp = 32 N-rows (4 groups x 8 N-rows), OR 2 warps = 64 N-rows/CTA with Split-K (4 or 8 CTAs per N-tile)!
// Even better: 1 warp per CTA? No, 4 warps/CTA cooperating on K (split-K INSIDE CTA via shared memory reduction -> ZERO atomicAdd, 128 CTAs for N=4096!!)!
// Let's compute: 1 warp = 32 N-rows (4 groups x 8 N-rows).
// With 4 warps/CTA ALL doing the SAME 32 N-rows across 4 K-slices (k_warp = warp_id * 16, step 64):
//   - For N=4096: 4096 / 32 = 128 CTAs! (1.6 waves on 80 SMs, 4 warps/CTA = 160 active warps, or 256 CTAs w/ 16 N-rows!)
//   - Wait: for N=2048 -> 64 CTAs; for N=1024 -> 32 CTAs (so 2-way or 4-way K-split across CTAs or 16 N-rows/CTA!)
//   Let's make N_PER_CTA = 32 (1 warp handles 32 N-rows across 4 groups; 4 warps split K inside CTA and reduce in smem -> ZERO global atomics!)
//   Wait: each thread loads uint4 (8 halfs = 2 k=4 steps) from W (coalesced across 8 threads of a group? No, 8 threads hold 8 DIFFERENT rows of W ->
//   wait: 8 threads x 16 bytes = 128 bytes across 8 rows (strided by K bytes = 8 cache lines per step, fine on HBM2 if 8-row-packed or K-tiled!).
//   EVEN BETTER: pack W in memory as [N/8, K/8, 8, 8] (Volta HMMA native 8x8 tile layout!!) — WE OWN THE ENGINE AND WEIGHT LOADER!!
//   In native [N/8, K/8, 8, 8] layout, 8 threads reading 16B each read ONE CONTIGUOUS 128-BYTE CACHE LINE = 100.0% HBM2 COALESCING!!

// First benchmark BOTH row-major W[N, K] AND native-packed W[N/8, K/8, 8, 8] for M=8 FP16 HMMA.884!
template <int WARPS_K, bool PACKED_W>
__global__ void hmma_m8_fp16_kernel(
    const half* __restrict__ X, // [8, K] row-major
    const half* __restrict__ W, // [N, K] row-major OR [N/8, K/8, 8, 8] packed
    half* __restrict__ O,       // [8, N] row-major
    int N, int K) {
  // 1 CTA computes 32 N-rows (4 groups of 8 N-rows), split across WARPS_K warps in K!
  int tid = threadIdx.x;
  int wid = tid >> 5;       // 0..WARPS_K-1
  int lane = tid & 31;
  int grp = (lane >> 2) & 3; // 0..3 -> 4 independent 8x8x4 MMAs -> 32 N-rows!
  int r8 = (lane & 3) + ((lane >> 4) * 4); // 0..7 (both M-row for X and local N-row for W!)
  int n_base = blockIdx.x * 32 + grp * 8;
  if (n_base >= N) return;

  // Each thread holds d[0..7] = 8 outputs of the 8x8 tile (W[8,K] @ X[8,K]^T -> [N8, M8])
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;

  // Stage X[8, K] in shared memory in chunks of K_CHUNK = 256? No, X[8, K] is tiny (64 KB), stays in L1/L2!
  // Let's stream directly with __ldg from L2/L1!
  int k_blocks = K >> 3; // number of k=8 steps
  const uint4* X_row = reinterpret_cast<const uint4*>(X + (size_t)r8 * K);
  const uint4* W_row = PACKED_W
      ? reinterpret_cast<const uint4*>(W + ((size_t)(n_base >> 3) * k_blocks) * 64 + r8 * 8)
      : reinterpret_cast<const uint4*>(W + (size_t)(n_base + r8) * K);

  for (int kb = wid; kb < k_blocks; kb += WARPS_K) {
    uint4 xv = __ldg(X_row + kb);
    uint4 wv = PACKED_W ? __ldg(W_row + (size_t)kb * 8) : __ldg(W_row + kb);
    // Step 1: k = 0..3 (xv.x, xv.y and wv.x, wv.y)
    hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, wv.x, wv.y, xv.x, xv.y);
    // Step 2: k = 4..7 (xv.z, xv.w and wv.z, wv.w)
    hmma_m8n8k4(d0, d1, d2, d3, d4, d5, d6, d7, wv.z, wv.w, xv.z, xv.w);
  }

  // Reduce across WARPS_K warps in shared memory: [WARPS_K][32 lanes][8 floats]
  __shared__ float smem[WARPS_K][32][8];
  smem[wid][lane][0] = d0; smem[wid][lane][1] = d1;
  smem[wid][lane][2] = d2; smem[wid][lane][3] = d3;
  smem[wid][lane][4] = d4; smem[wid][lane][5] = d5;
  smem[wid][lane][6] = d6; smem[wid][lane][7] = d7;
  __syncthreads();

  if (wid == 0) {
    float s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float acc = smem[0][lane][i];
#pragma unroll
      for (int w = 1; w < WARPS_K; ++w) acc += smem[w][lane][i];
      s[i] = acc;
    }
    // Volta mma.sync.m8n8k4.row.col.f32.f16.f16.f32 output D[8x8] mapping for lane:
    // Let's map exact (row_a, col_b) for each of the 8 registers!
    // Per PTX ISA 9.7.13.4.1 (m8n8k4.row.col):
    //   lane_in_group = (lane & 3) + ((lane >> 4) << 2) in 0..7
    //   row_a (0..7) = (lane & 1) + ((lane >> 4) * 4) + (reg_pair_row_bit * 2)
    //   Actually exact mapping:
    //   For thread t in quadpair: p = t & 1, q = (t >> 1) & 1, h = (t >> 4) & 1:
    //   c0,c1 -> row = (p + 4*h),     col = (q*2 + 0, q*2 + 1)
    //   c2,c3 -> row = (p + 2 + 4*h), col = (q*2 + 0, q*2 + 1)
    //   c4,c5 -> row = (p + 4*h),     col = (q*2 + 4, q*2 + 5)
    //   c6,c7 -> row = (p + 2 + 4*h), col = (q*2 + 4, q*2 + 5)
    int p = lane & 1;
    int q = (lane >> 1) & 1;
    int h = (lane >> 4) & 1;
    int n0 = n_base + p + 4 * h;
    int n1 = n0 + 2;
    int m0 = q * 2;
    int m1 = m0 + 1;
    int m4 = m0 + 4;
    int m5 = m4 + 1;
    O[m0 * N + n0] = __float2half_rn(s[0]);
    O[m1 * N + n0] = __float2half_rn(s[1]);
    O[m0 * N + n1] = __float2half_rn(s[2]);
    O[m1 * N + n1] = __float2half_rn(s[3]);
    O[m4 * N + n0] = __float2half_rn(s[4]);
    O[m5 * N + n0] = __float2half_rn(s[5]);
    O[m4 * N + n1] = __float2half_rn(s[6]);
    O[m5 * N + n1] = __float2half_rn(s[7]);
  }
}

// Kernel B: Volta HMMA.884 On-the-Fly NVFP4 (E2M1 + E4M3 group-16) Decode GEMM (M=8)
// Native Volta NVFP4 weight layout: [N/8, K/16, 8 rows x 8 bytes (=16 nibbles)] + scales [N/8, K/16, 8 bytes]!
// Look at that coalescing:
//   8 threads in a group read 8 bytes each = 64 bytes contiguous (half cache line) for 16 K-elements!
//   PLUS 1 uint8_t scale per thread (8 bytes total for the group!) — ZERO wasted bandwidth!
//   Wait: 16 K-elements = 4x `hmma_m8n8k4` instructions per weight load + 1 scale multiply!
//   And we can apply the group-16 scale AFTER the 4 HMMA steps on FP32 accumulators? NO — wait:
//   if we multiply the 8 unpacked FP16 weights by `half2(scale, scale)` BEFORE HMMA (only 4 `hmul2` instructions!),
//   then the HMMA accumulates directly into `d0..d7` with ZERO extra FP32 accumulators!!
//   4 `hmul2` + 4 LUT loads (from 1 KB shared LUT!) + 4 `hmma_m8n8k4` per 16 K-elements!
template <int WARPS_K>
__global__ void hmma_m8_nvfp4_kernel(
    const half* __restrict__ X,        // [8, K] FP16
    const uint64_t* __restrict__ W4,   // [N/8, K/16, 8] uint64_t (each uint64_t = 16 FP4 weights for 1 row!)
    const uint8_t* __restrict__ WS,    // [N/8, K/16, 8] E4M3 group-16 scales
    float global_scale,
    half* __restrict__ O,              // [8, N] FP16
    int N, int K) {
  __shared__ uint32_t s_lut[256]; // 1 KB byte -> half2 LUT!
  int tid = threadIdx.x;
  for (int i = tid; i < 256; i += blockDim.x) {
    s_lut[i] = decode_e2m1_pair_reg(i);
  }
  __syncthreads();

  int wid = tid >> 5;
  int lane = tid & 31;
  int grp = (lane >> 2) & 3;
  int r8 = (lane & 3) + ((lane >> 4) * 4);
  int n_base = blockIdx.x * 32 + grp * 8;
  if (n_base >= N) return;

  float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
  int kg_total = K >> 4; // K / 16 groups
  const uint4* X_row = reinterpret_cast<const uint4*>(X + (size_t)r8 * K);
  size_t tile_off = (size_t)(n_base >> 3) * kg_total * 8 + r8;

  for (int kg = wid; kg < kg_total; kg += WARPS_K) {
    uint64_t w64 = __ldg(W4 + tile_off + (size_t)kg * 8);
    uint8_t sc_u8 = __ldg(WS + tile_off + (size_t)kg * 8);
    half sc_h = decode_e4m3_scale(sc_u8);
    half2 sc2 = __half2half2(sc_h);

    // Load X[r8, kg*16 .. kg*16+15] = 2x uint4 (32 bytes)
    uint4 x0 = __ldg(X_row + kg * 2);
    uint4 x1 = __ldg(X_row + kg * 2 + 1);

    uint32_t wlo = (uint32_t)w64;
    uint32_t whi = (uint32_t)(w64 >> 32);

    // Unpack 4 pairs -> 8 halfs, scale by sc2, run 2 HMMA steps
    uint32_t u0 = s_lut[wlo & 0xFF];
    uint32_t u1 = s_lut[(wlo >> 8) & 0xFF];
    uint32_t u2 = s_lut[(wlo >> 16) & 0xFF];
    uint32_t u3 = s_lut[(wlo >> 24) & 0xFF];
    half2 h0 = __hmul2(*reinterpret_cast<half2*>(&u0), sc2);
    half2 h1 = __hmul2(*reinterpret_cast<half2*>(&u1), sc2);
    half2 h2 = __hmul2(*reinterpret_cast<half2*>(&u2), sc2);
    half2 h3 = __hmul2(*reinterpret_cast<half2*>(&u3), sc2);
    hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1), x0.x, x0.y);
    hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3), x0.z, x0.w);

    uint32_t u4 = s_lut[whi & 0xFF];
    uint32_t u5 = s_lut[(whi >> 8) & 0xFF];
    uint32_t u6 = s_lut[(whi >> 16) & 0xFF];
    uint32_t u7 = s_lut[(whi >> 24) & 0xFF];
    half2 h4 = __hmul2(*reinterpret_cast<half2*>(&u4), sc2);
    half2 h5 = __hmul2(*reinterpret_cast<half2*>(&u5), sc2);
    half2 h6 = __hmul2(*reinterpret_cast<half2*>(&u6), sc2);
    half2 h7 = __hmul2(*reinterpret_cast<half2*>(&u7), sc2);
    hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, *reinterpret_cast<uint32_t*>(&h4), *reinterpret_cast<uint32_t*>(&h5), x1.x, x1.y);
    hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, *reinterpret_cast<uint32_t*>(&h6), *reinterpret_cast<uint32_t*>(&h7), x1.z, x1.w);
  }

  __shared__ float smem[WARPS_K][32][8];
  smem[wid][lane][0] = d0; smem[wid][lane][1] = d1;
  smem[wid][lane][2] = d2; smem[wid][lane][3] = d3;
  smem[wid][lane][4] = d4; smem[wid][lane][5] = d5;
  smem[wid][lane][6] = d6; smem[wid][lane][7] = d7;
  __syncthreads();

  if (wid == 0) {
    float s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float acc = smem[0][lane][i];
#pragma unroll
      for (int w = 1; w < WARPS_K; ++w) acc += smem[w][lane][i];
      s[i] = acc * global_scale;
    }
    int p = lane & 1, q = (lane >> 1) & 1, h = (lane >> 4) & 1;
    int n0 = n_base + p + 4 * h, n1 = n0 + 2;
    int m0 = q * 2, m1 = m0 + 1, m4 = m0 + 4, m5 = m4 + 1;
    O[m0 * N + n0] = __float2half_rn(s[0]);
    O[m1 * N + n0] = __float2half_rn(s[1]);
    O[m0 * N + n1] = __float2half_rn(s[2]);
    O[m1 * N + n1] = __float2half_rn(s[3]);
    O[m4 * N + n0] = __float2half_rn(s[4]);
    O[m5 * N + n0] = __float2half_rn(s[5]);
    O[m4 * N + n1] = __float2half_rn(s[6]);
    O[m5 * N + n1] = __float2half_rn(s[7]);
  }
}

// Kernel C: Volta HMMA.884 Tiled NVFP4 Prefill GEMM (M=64, N=2048, K=2048 -> simulating an expert!)
// CTA tile: BM=32, BN=64, BK=32 (4 warps: 2x2 warp grid, each warp computes 16x32 = 2x4 of 8x8 tiles!)
// Wait: 1 warp = 4 groups = 4 independent 8x8 tiles -> 16x16 per warp in 1 instruction?
// Even simpler: 4 warps, each warp owns 16 M-rows x 32 N-cols = 8x 8x8 tiles (2 M-tiles x 4 N-tiles):
// Wait: a warp's 4 groups can compute 4 N-tiles (32 cols) for 1 M-tile (8 rows) in ONE mma instruction!
// So 2 M-tiles x 4 N-tiles = 2 `hmma_m8n8k4` instructions per k=4!
// Let's make CTA = 4 warps (128 threads), BM=64 (4 warps x 16 M-rows), BN=64 (2 N-chunks of 32 cols each):
//   Wait: per warp: 2 M-tiles (16 rows) x 2 N-chunks (64 cols) = 4 HMMA tiles per k=4!
//   Wait: X tile in smem [64, 32] FP16 = 4 KB! W4 unpacked to smem [64, 32] FP16 = 4 KB! (Double buffered = 16 KB!)
//   Arithmetic intensity per CTA: 64 * 64 * 32 * 2 = 262,144 FLOPs per (4KB X + 2.25KB W4 = 6.25KB) = 42 FLOPs/byte!
//   That's DEEP in the compute-bound regime — let's see what TFLOPS we hit on V100 SM70!
__global__ void hmma_prefill_nvfp4_kernel(
    const half* __restrict__ X,        // [M, K] FP16
    const uint64_t* __restrict__ W4,   // [N/8, K/16, 8] uint64_t
    const uint8_t* __restrict__ WS,    // [N/8, K/16, 8] E4M3
    half* __restrict__ O,              // [M, N] FP16
    int M, int N, int K) {
  __shared__ uint32_t s_lut[256];
  __shared__ half sX[2][64][40];  // 80-byte stride: 16-byte aligned for uint4 & bank-conflict-free
  __shared__ half sW[2][64][40];  // unpacked FP16 W tile [64, 32]
  int tid = threadIdx.x; // 0..127 (4 warps)
  for (int i = tid; i < 256; i += 128) s_lut[i] = decode_e2m1_pair_reg(i);

  int bm = blockIdx.y * 64;
  int bn = blockIdx.x * 64;
  int wid = tid >> 5;
  int lane = tid & 31;
  int grp = (lane >> 2) & 3;
  int r8 = (lane & 3) + ((lane >> 4) * 4);
  int kg_total = K >> 4; // K/16

  // Accumulators: 2 M-tiles (wid*16 + 0, wid*16 + 8) x 2 N-chunks (chunk 0 = cols 0..31 via 4 groups, chunk 1 = cols 32..63 via 4 groups)
  float acc[2][2][8];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[mi][ni][c] = 0.0f;

  auto load_tile = [&](int k32_idx, int stage) {
    // 128 threads load sX[stage][64][32]: 64*32 halfs = 2048 halfs = 256 uint4 -> 2 uint4/thread
    for (int t = tid; t < 256; t += 128) {
      int row = t >> 2;      // 0..63
      int col8 = (t & 3) * 8; // 0,8,16,24
      uint4 v = (bm + row < M)
          ? *reinterpret_cast<const uint4*>(X + (size_t)(bm + row) * K + k32_idx * 32 + col8)
          : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sX[stage][row][col8]) = v;
    }
    // 128 threads unpack 64 rows x 2 groups of 16 NVFP4 = 128 groups -> 1 group per thread!!
    int w_row = tid >> 1;      // 0..63
    int w_sub = tid & 1;       // 0 or 1 (which 16-elem group in k32)
    int kg = k32_idx * 2 + w_sub;
    int gn = (bn + w_row) >> 3;
    int rn = (bn + w_row) & 7;
    uint64_t w64 = __ldg(W4 + ((size_t)gn * kg_total + kg) * 8 + rn);
    half2 sc2 = __half2half2(decode_e4m3_scale(__ldg(WS + ((size_t)gn * kg_total + kg) * 8 + rn)));
    uint32_t wlo = (uint32_t)w64, whi = (uint32_t)(w64 >> 32);
    half2* dst = reinterpret_cast<half2*>(&sW[stage][w_row][w_sub * 16]);
    uint32_t u0 = s_lut[wlo & 0xFF], u1 = s_lut[(wlo >> 8) & 0xFF], u2 = s_lut[(wlo >> 16) & 0xFF], u3 = s_lut[(wlo >> 24) & 0xFF];
    uint32_t u4 = s_lut[whi & 0xFF], u5 = s_lut[(whi >> 8) & 0xFF], u6 = s_lut[(whi >> 16) & 0xFF], u7 = s_lut[(whi >> 24) & 0xFF];
    dst[0] = __hmul2(*reinterpret_cast<half2*>(&u0), sc2);
    dst[1] = __hmul2(*reinterpret_cast<half2*>(&u1), sc2);
    dst[2] = __hmul2(*reinterpret_cast<half2*>(&u2), sc2);
    dst[3] = __hmul2(*reinterpret_cast<half2*>(&u3), sc2);
    dst[4] = __hmul2(*reinterpret_cast<half2*>(&u4), sc2);
    dst[5] = __hmul2(*reinterpret_cast<half2*>(&u5), sc2);
    dst[6] = __hmul2(*reinterpret_cast<half2*>(&u6), sc2);
    dst[7] = __hmul2(*reinterpret_cast<half2*>(&u7), sc2);
  };

  __syncthreads();
  int num_k32 = K >> 5;
  load_tile(0, 0);
  __syncthreads();

  for (int kt = 0; kt < num_k32; ++kt) {
    int cur = kt & 1;
    int nxt = cur ^ 1;
    if (kt + 1 < num_k32) load_tile(kt + 1, nxt);

    // Compute 8 steps of k=4 inside sX[cur] and sW[cur]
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
  CHECK_CUDA(cudaSetDevice(0));
  cublasHandle_t handle;
  cublasCreate(&handle);

  // First verify our exact HMMA.884 FP16 M=8 correctness!
  {
    const int M = 8, N = 256, K = 512;
    half *hX = (half*)malloc(M*K*2), *hW = (half*)malloc(N*K*2), *hO = (half*)malloc(M*N*2);
    for (int i = 0; i < M*K; ++i) hX[i] = __float2half(((i * 17) % 19 - 9) * 0.05f);
    for (int i = 0; i < N*K; ++i) hW[i] = __float2half(((i * 31) % 23 - 11) * 0.05f);
    half *dX, *dW, *dO;
    CHECK_CUDA(cudaMalloc(&dX, M*K*2)); CHECK_CUDA(cudaMalloc(&dW, N*K*2)); CHECK_CUDA(cudaMalloc(&dO, M*N*2));
    CHECK_CUDA(cudaMemcpy(dX, hX, M*K*2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dW, hW, N*K*2, cudaMemcpyHostToDevice));
    hmma_m8_fp16_kernel<4, false><<<N/32, 128>>>(dX, dW, dO, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hO, dO, M*N*2, cudaMemcpyDeviceToHost));
    float max_err = 0;
    for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
      float ref = 0;
      for (int k = 0; k < K; ++k) ref += __half2float(hX[m*K+k]) * __half2float(hW[n*K+k]);
      max_err = fmaxf(max_err, fabsf(__half2float(hO[m*N+n]) - ref));
    }
    printf("HMMA.884 M=8 FP16 verification (8x256x512): max_err = %.6f %s\n", max_err, max_err < 1e-2f ? "PASS" : "FAIL!");
    if (max_err >= 1e-2f) return 1;
    free(hX); free(hW); free(hO); cudaFree(dX); cudaFree(dW); cudaFree(dO);
  }

  // Verify NVFP4 HMMA.884 decode & prefill correctness!
  {
    const int M = 64, N = 256, K = 512;
    half *hX = (half*)malloc(M*K*2), *hO = (half*)malloc(M*N*2);
    uint64_t *hW4 = (uint64_t*)malloc((N/8)*(K/16)*8*8);
    uint8_t *hWS = (uint8_t*)malloc((N/8)*(K/16)*8);
    float *hWref = (float*)malloc(N*K*4);
    const float e2m1_tab[16] = {0,0.5,1,1.5,2,3,4,6, -0.0f,-0.5,-1,-1.5,-2,-3,-4,-6};
    for (int i = 0; i < M*K; ++i) hX[i] = __float2half(((i * 13) % 11 - 5) * 0.1f);
    for (int gn = 0; gn < N/8; ++gn) {
      for (int kg = 0; kg < K/16; ++kg) {
        for (int r = 0; r < 8; ++r) {
          uint64_t w64 = 0;
          uint8_t sc = 0x38; // e4m3: exp=7 (bias 7 -> 2^0 = 1.0), man=0 -> 1.0! Try 0x30 (0.5) & 0x38 (1.0)
          sc = ((gn + kg + r) & 1) ? 0x38 : 0x34; // 1.0 or 0.75 (exp=6, man=4 -> 1.5 * 2^-1 = 0.75)
          float sc_f = (sc == 0x38) ? 1.0f : 0.75f;
          hWS[(gn*(K/16) + kg)*8 + r] = sc;
          for (int b = 0; b < 16; ++b) {
            uint8_t nib = (gn*7 + kg*5 + r*3 + b) & 0xF;
            w64 |= ((uint64_t)nib << (b * 4));
            hWref[(gn*8 + r)*K + kg*16 + b] = e2m1_tab[nib] * sc_f;
          }
          hW4[(gn*(K/16) + kg)*8 + r] = w64;
        }
      }
    }
    half *dX, *dO; uint64_t *dW4; uint8_t *dWS;
    CHECK_CUDA(cudaMalloc(&dX, M*K*2)); CHECK_CUDA(cudaMalloc(&dO, M*N*2));
    CHECK_CUDA(cudaMalloc(&dW4, (N/8)*(K/16)*64)); CHECK_CUDA(cudaMalloc(&dWS, (N/8)*(K/16)*8));
    CHECK_CUDA(cudaMemcpy(dX, hX, M*K*2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dW4, hW4, (N/8)*(K/16)*64, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dWS, hWS, (N/8)*(K/16)*8, cudaMemcpyHostToDevice));

    // Check decode M=8
    hmma_m8_nvfp4_kernel<4><<<N/32, 128>>>(dX, dW4, dWS, 1.0f, dO, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hO, dO, 8*N*2, cudaMemcpyDeviceToHost));
    float err_d = 0;
    for (int m = 0; m < 8; ++m) for (int n = 0; n < N; ++n) {
      float ref = 0;
      for (int k = 0; k < K; ++k) ref += __half2float(hX[m*K+k]) * hWref[n*K+k];
      err_d = fmaxf(err_d, fabsf(__half2float(hO[m*N+n]) - ref));
    }
    printf("HMMA.884 M=8 NVFP4 verification (8x256x512): max_err = %.6f %s\n", err_d, err_d < 5e-2f ? "PASS" : "FAIL!");
    if (err_d >= 5e-2f) return 1;

    // Check prefill M=64
    hmma_prefill_nvfp4_kernel<<<dim3(N/64, M/64), 128>>>(dX, dW4, dWS, dO, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hO, dO, M*N*2, cudaMemcpyDeviceToHost));
    float err_p = 0;
    for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
      float ref = 0;
      for (int k = 0; k < K; ++k) ref += __half2float(hX[m*K+k]) * hWref[n*K+k];
      err_p = fmaxf(err_p, fabsf(__half2float(hO[m*N+n]) - ref));
    }
    printf("HMMA.884 M=64 NVFP4 prefill verification (64x256x512): max_err = %.6f %s\n", err_p, err_p < 5e-2f ? "PASS" : "FAIL!");
    if (err_p >= 5e-2f) return 1;
    free(hX); free(hO); free(hW4); free(hWS); free(hWref);
    cudaFree(dX); cudaFree(dO); cudaFree(dW4); cudaFree(dWS);
  }

  cudaEvent_t ev_s, ev_e;
  CHECK_CUDA(cudaEventCreate(&ev_s)); CHECK_CUDA(cudaEventCreate(&ev_e));

  // --- BENCH 2A: Decode M=8 FP16: cuBLAS vs HMMA.884 (row-major & native packed!) ---
  printf("\n=== BENCH 2A: Decode M=8 FP16 (cuBLAS vs HMMA.884 row-major vs HMMA.884 packed) ===\n");
  struct Shape { int M, N, K; const char* lbl; };
  Shape dec_shapes[] = {
    {8, 4096, 4096, "o_proj / dense"},
    {8, 4096, 2048, "TP4 wo_b / shared_down"},
    {8, 4096, 1024, "TP8 wo_b / MLA gate"},
    {8, 2048, 4096, "fc1 / shared_gu"},
    {8, 1024, 4096, "wq_a / wo_a (1 grp)"},
    {8, 5120, 1024, "TP8 HCA wq_b"},
    {8, 10240, 1024, "TP4 HCA wq_b"},
    {8, 25152, 4096, "TP8 lm_head"},
    {8, 50304, 4096, "TP4 lm_head"},
  };
  half *dX, *dW, *dO;
  CHECK_CUDA(cudaMalloc(&dX, 2048ULL * 4096 * 2));
  CHECK_CUDA(cudaMalloc(&dW, 50304ULL * 4096 * 2));
  CHECK_CUDA(cudaMalloc(&dO, 2048ULL * 50304 * 2));
  CHECK_CUDA(cudaMemset(dX, 0, 2048ULL * 4096 * 2));
  CHECK_CUDA(cudaMemset(dW, 0, 50304ULL * 4096 * 2));

  float alpha = 1.0f, beta = 0.0f;
  for (auto s : dec_shapes) {
    int iters = 200;
    for (int w = 0; w < 10; ++w)
      cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                   dW, CUDA_R_16F, s.K, dX, CUDA_R_16F, s.K, &beta,
                   dO, CUDA_R_16F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev_s));
    for (int i = 0; i < iters; ++i)
      cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                   dW, CUDA_R_16F, s.K, dX, CUDA_R_16F, s.K, &beta,
                   dO, CUDA_R_16F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    CHECK_CUDA(cudaEventRecord(ev_e)); CHECK_CUDA(cudaEventSynchronize(ev_e));
    float ms_cb; CHECK_CUDA(cudaEventElapsedTime(&ms_cb, ev_s, ev_e));
    double us_cb = ms_cb * 1000.0 / iters;

    // HMMA.884 row-major W
    for (int w = 0; w < 10; ++w) hmma_m8_fp16_kernel<4, false><<<s.N/32, 128>>>(dX, dW, dO, s.N, s.K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev_s));
    for (int i = 0; i < iters; ++i) hmma_m8_fp16_kernel<4, false><<<s.N/32, 128>>>(dX, dW, dO, s.N, s.K);
    CHECK_CUDA(cudaEventRecord(ev_e)); CHECK_CUDA(cudaEventSynchronize(ev_e));
    float ms_hr; CHECK_CUDA(cudaEventElapsedTime(&ms_hr, ev_s, ev_e));
    double us_hr = ms_hr * 1000.0 / iters;

    // HMMA.884 packed W [N/8, K/8, 8, 8]
    for (int w = 0; w < 10; ++w) hmma_m8_fp16_kernel<4, true><<<s.N/32, 128>>>(dX, dW, dO, s.N, s.K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev_s));
    for (int i = 0; i < iters; ++i) hmma_m8_fp16_kernel<4, true><<<s.N/32, 128>>>(dX, dW, dO, s.N, s.K);
    CHECK_CUDA(cudaEventRecord(ev_e)); CHECK_CUDA(cudaEventSynchronize(ev_e));
    float ms_hp; CHECK_CUDA(cudaEventElapsedTime(&ms_hp, ev_s, ev_e));
    double us_hp = ms_hp * 1000.0 / iters;

    double w_bytes = (double)s.N * s.K * 2.0;
    printf("  (%d,%5d,%4d) %-23s | cuBLAS: %5.1fus | HMMA-row: %5.1fus (%5.0f GB/s) | HMMA-pack: %5.1fus (%5.0f GB/s)\n",
           s.M, s.N, s.K, s.lbl, us_cb, us_hr, w_bytes/(us_hr*1e3), us_hp, w_bytes/(us_hp*1e3));
  }

  // --- BENCH 2B: Decode M=8 NVFP4 HMMA.884 (W4A16 on-the-fly dequant!) ---
  printf("\n=== BENCH 2B: Decode M=8 NVFP4 On-the-Fly HMMA.884 (per expert / batched) ===\n");
  uint64_t *dW4; uint8_t *dWS;
  CHECK_CUDA(cudaMalloc(&dW4, 64ULL * 2048 * 1024)); // 128 MB NVFP4 weights
  CHECK_CUDA(cudaMalloc(&dWS, 64ULL * 2048 * 128));
  CHECK_CUDA(cudaMemset(dW4, 0x33, 64ULL * 2048 * 1024));
  CHECK_CUDA(cudaMemset(dWS, 0x38, 64ULL * 2048 * 128));
  // Simulate 55 unique experts stacked as N_eff = 55 * N_local (exact single-launch MoE work per layer!)
  struct MoeShape { int N_tot, K; const char* lbl; };
  MoeShape moe_dec[] = {
    {55 * 512, 2048, "TP8 MoE W1+W3 (55 exp x 512x2048)"},
    {55 * 2048, 256, "TP8 MoE W2    (55 exp x 2048x256)"},
    {55 * 1024, 2048, "TP4 MoE W1+W3 (55 exp x 1024x2048)"},
    {55 * 2048, 512, "TP4 MoE W2    (55 exp x 2048x512)"},
  };
  for (auto s : moe_dec) {
    int iters = 100;
    for (int w = 0; w < 10; ++w) hmma_m8_nvfp4_kernel<4><<<s.N_tot/32, 128>>>(dX, dW4, dWS, 1.0f, dO, s.N_tot, s.K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev_s));
    for (int i = 0; i < iters; ++i) hmma_m8_nvfp4_kernel<4><<<s.N_tot/32, 128>>>(dX, dW4, dWS, 1.0f, dO, s.N_tot, s.K);
    CHECK_CUDA(cudaEventRecord(ev_e)); CHECK_CUDA(cudaEventSynchronize(ev_e));
    float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, ev_s, ev_e));
    double us = ms * 1000.0 / iters;
    double bytes = (double)s.N_tot * s.K * 0.5625;
    printf("  %-36s | %6.1f us (%5.0f GB/s eff weight BW!)\n", s.lbl, us, bytes / (us * 1e3));
  }

  // --- BENCH 2C: Prefill Dense FP16 (cuBLAS) vs Prefill NVFP4 HMMA.884 TFLOPS! ---
  printf("\n=== BENCH 2C: Prefill Peak TFLOPS (cuBLAS FP16 vs Custom NVFP4 HMMA.884!) ===\n");
  Shape pf_shapes[] = {
    {2048, 4096, 4096, "FP16 dense 2048x4096x4096"},
    {2048, 10240, 1024, "FP16 TP4 wq_b 2048x10240x1024"},
    {2048, 5120, 1024, "FP16 TP8 wq_b 2048x5120x1024"},
    {1024, 4096, 4096, "FP16 dense 1024x4096x4096"},
  };
  for (auto s : pf_shapes) {
    int iters = 50;
    for (int w = 0; w < 5; ++w)
      cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                   dW, CUDA_R_16F, s.K, dX, CUDA_R_16F, s.K, &beta,
                   dO, CUDA_R_16F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev_s));
    for (int i = 0; i < iters; ++i)
      cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                   dW, CUDA_R_16F, s.K, dX, CUDA_R_16F, s.K, &beta,
                   dO, CUDA_R_16F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    CHECK_CUDA(cudaEventRecord(ev_e)); CHECK_CUDA(cudaEventSynchronize(ev_e));
    float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, ev_s, ev_e));
    double us = ms * 1000.0 / iters;
    double tflops = 2.0 * s.M * s.N * s.K / (us * 1e6);
    printf("  cuBLAS %-32s: %6.1f us (%5.1f TFLOPS)\n", s.lbl, us, tflops);
  }

  for (int M_pf : {64, 128, 512, 2048}) {
    int N = 4096, K = 2048;
    int iters = (M_pf <= 128) ? 100 : 30;
    dim3 grid(N / 64, M_pf / 64);
    for (int w = 0; w < 5; ++w) hmma_prefill_nvfp4_kernel<<<grid, 128>>>(dX, dW4, dWS, dO, M_pf, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev_s));
    for (int i = 0; i < iters; ++i) hmma_prefill_nvfp4_kernel<<<grid, 128>>>(dX, dW4, dWS, dO, M_pf, N, K);
    CHECK_CUDA(cudaEventRecord(ev_e)); CHECK_CUDA(cudaEventSynchronize(ev_e));
    float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, ev_s, ev_e));
    double us = ms * 1000.0 / iters;
    double tflops = 2.0 * M_pf * N * K / (us * 1e6);
    printf("  NVFP4 HMMA.884 (%4d x 4096 x 2048): %6.1f us (%5.1f TFLOPS!)\n", M_pf, us, tflops);
  }
  return 0;
}
