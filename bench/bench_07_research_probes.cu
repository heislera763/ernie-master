#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

__device__ __forceinline__ void hmma_m8n8k4(
    float& d0, float& d1, float& d2, float& d3,
    float& d4, float& d5, float& d6, float& d7,
    uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3),"+f"(d4),"+f"(d5),"+f"(d6),"+f"(d7)
        : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
}

// Baseline: current rowmajor_kquad_hmma_kernel from gemm_fp16.cu
template <int WARPS_K>
__global__ void baseline_kquad_hmma(const __half* __restrict__ X, const __half* __restrict__ W,
                                    __half* __restrict__ Y, int M, int N, int K) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = blockIdx.x * 8, n_row = n_base + r8;
    if (n_base >= N) return;
    const int K_v = K >> 3;
    const bool valid_m = (r8 < M), valid_n = (n_row < N);
    const uint4* X_ptr = reinterpret_cast<const uint4*>(X + size_t(valid_m ? r8 : 0) * K);
    const uint4* W_ptr = reinterpret_cast<const uint4*>(W + size_t(valid_n ? n_row : 0) * K);
    float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
    int kv = wid * 4 + grp;
    const int step = WARPS_K * 4;
    for (; kv + step < K_v; kv += step * 2) {
        uint4 w0 = valid_n ? __ldg(W_ptr + kv) : make_uint4(0,0,0,0);
        uint4 x0 = valid_m ? __ldg(X_ptr + kv) : make_uint4(0,0,0,0);
        uint4 w1 = valid_n ? __ldg(W_ptr + kv + step) : make_uint4(0,0,0,0);
        uint4 x1 = valid_m ? __ldg(X_ptr + kv + step) : make_uint4(0,0,0,0);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, w0.x,w0.y, x0.x,x0.y);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, w0.z,w0.w, x0.z,x0.w);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, w1.x,w1.y, x1.x,x1.y);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, w1.z,w1.w, x1.z,x1.w);
    }
    if (kv < K_v) {
        uint4 w0 = valid_n ? __ldg(W_ptr + kv) : make_uint4(0,0,0,0);
        uint4 x0 = valid_m ? __ldg(X_ptr + kv) : make_uint4(0,0,0,0);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, w0.x,w0.y, x0.x,x0.y);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, w0.z,w0.w, x0.z,x0.w);
    }
    float d[8] = {d0,d1,d2,d3,d4,d5,d6,d7};
    for (int i=0;i<8;++i) { d[i]+=__shfl_xor_sync(0xffffffffu,d[i],4); d[i]+=__shfl_xor_sync(0xffffffffu,d[i],8); }
    __shared__ float sm[WARPS_K][8][8];
    if (grp==0) for (int i=0;i<8;++i) sm[wid][r8][i] = d[i];
    __syncthreads();
    if (wid==0 && grp==0) {
        int p=lane&1, q=(lane>>1)&1, h=(lane>>4)&1;
        int n0=n_base+p+4*h, n1=n0+2;
        int mi[8]={q*2,q*2+1,q*2,q*2+1,q*2+4,q*2+5,q*2+4,q*2+5};
        int ni[8]={n0,n0,n1,n1,n0,n0,n1,n1};
        for (int i=0;i<8;++i) if (mi[i]<M && ni[i]<N) {
            float a=sm[0][r8][i]; for (int w=1;w<WARPS_K;++w) a+=sm[w][r8][i];
            Y[size_t(mi[i])*N + ni[i]] = __float2half_rn(a);
        }
    }
}

// Candidate 1: Coalesced Warp-Per-Row FP16->FP32 GEMV with Smem-Cached X Tile!
// 100% 512B coalesced per-warp reads along contiguous K of ONE row (zero row-buffer thrashing!),
// zero weight packing, zero extra VRAM, exact FP32 accumulation!
template <int M_MAX, int WARPS_N, int WARPS_K>
__global__ void coalesced_smemx_gemv_kernel(
    const __half* __restrict__ X, // [M, K]
    const __half* __restrict__ W, // [N, K]
    __half* __restrict__ Y,       // [M, N]
    int M, int N, int K) {
    // Block has WARPS_N * WARPS_K warps. Each (wn, wk) warp handles row (blockIdx.x * WARPS_N + wn), K slice wk!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wn = wid / WARPS_K;
    const int wk = wid % WARPS_K;
    const int n = blockIdx.x * WARPS_N + wn;
    const int nthreads = WARPS_N * WARPS_K * 32;

    // Tile K in chunks of 512 FP16 (64 uint4s -> 8*512*2B = 8 KB smem for M=8!)
    constexpr int kTileVecs = 64; // 512 FP16
    __shared__ uint4 sX[M_MAX][kTileVecs];

    float acc[M_MAX];
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    const int K_vecs = K >> 3;
    const uint4* w_row = (n < N) ? reinterpret_cast<const uint4*>(W + size_t(n) * K) : nullptr;

    for (int kb = 0; kb < K_vecs; kb += kTileVecs) {
        int chunk = min(kTileVecs, K_vecs - kb);
        // Cooperatively load X[0..M-1, kb..kb+chunk-1] into smem
        int total_ld = M * chunk;
        for (int idx = tid; idx < total_ld; idx += nthreads) {
            int m = idx / chunk;
            int c = idx % chunk;
            sX[m][c] = __ldg(reinterpret_cast<const uint4*>(X + size_t(m) * K) + kb + c);
        }
        __syncthreads();

        if (w_row) {
            for (int c = wk * 32 + lane; c < chunk; c += WARPS_K * 32) {
                uint4 wv = __ldg(w_row + kb + c);
                const __half2* wh = reinterpret_cast<const __half2*>(&wv);
                float2 wf0 = __half22float2(wh[0]);
                float2 wf1 = __half22float2(wh[1]);
                float2 wf2 = __half22float2(wh[2]);
                float2 wf3 = __half22float2(wh[3]);
#pragma unroll
                for (int m = 0; m < M_MAX; ++m) {
                    if (m < M) {
                        uint4 xv = sX[m][c];
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        float2 xf0 = __half22float2(xh[0]);
                        float2 xf1 = __half22float2(xh[1]);
                        float2 xf2 = __half22float2(xh[2]);
                        float2 xf3 = __half22float2(xh[3]);
                        acc[m] = fmaf(wf0.x, xf0.x, acc[m]);
                        acc[m] = fmaf(wf0.y, xf0.y, acc[m]);
                        acc[m] = fmaf(wf1.x, xf1.x, acc[m]);
                        acc[m] = fmaf(wf1.y, xf1.y, acc[m]);
                        acc[m] = fmaf(wf2.x, xf2.x, acc[m]);
                        acc[m] = fmaf(wf2.y, xf2.y, acc[m]);
                        acc[m] = fmaf(wf3.x, xf3.x, acc[m]);
                        acc[m] = fmaf(wf3.y, xf3.y, acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (n >= N) return;
    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(mask, acc[m], off);
        }
    }
    if constexpr (WARPS_K == 1) {
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) Y[size_t(m) * N + n] = __float2half_rn(acc[m]);
            }
        }
    } else {
        __shared__ float s_red[WARPS_N][WARPS_K][M_MAX];
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M_MAX; ++m) s_red[wn][wk][m] = acc[m];
        }
        __syncthreads();
        if (wk == 0 && lane < M) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < WARPS_K; ++k) sum += s_red[wn][k][lane];
            Y[size_t(lane) * N + n] = __float2half_rn(sum);
        }
    }
}

// Candidate 2: Pure L2/ldg Coalesced Warp-Per-Row (no smem barrier overhead at all! 2x unrolled uint4)
template <int M_MAX, int WARPS_N>
__global__ void coalesced_ldg_gemv_kernel(
    const __half* __restrict__ X, const __half* __restrict__ W,
    __half* __restrict__ Y, int M, int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS_N + wid;
    if (n >= N) return;
    const int K_vecs = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(n) * K);
    float acc[M_MAX];
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;
    for (int kv = lane; kv < K_vecs; kv += 32) {
        uint4 wv = __ldg(w_row + kv);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]);
        float2 wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]);
        float2 wf3 = __half22float2(wh[3]);
#pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + size_t(m) * K) + kv);
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]);
                float2 xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]);
                float2 xf3 = __half22float2(xh[3]);
                acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[m]));
                acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[m]));
                acc[m] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[m]));
                acc[m] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[m]));
            }
        }
    }
    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
            for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(mask, acc[m], off);
            if (lane == 0) Y[size_t(m) * N + n] = __float2half_rn(acc[m]);
        }
    }
}

// Candidate 3: Coalesced 2-row-per-warp + half2 FMA? No, FP32 acc with 2 warps/row via L2/ldg!
template <int M_MAX, int WARPS_N, int WARPS_K>
__global__ void coalesced_ldg_splitk_gemv_kernel(
    const __half* __restrict__ X, const __half* __restrict__ W,
    __half* __restrict__ Y, int M, int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = wid / WARPS_K;
    const int wk = wid % WARPS_K;
    const int n = blockIdx.x * WARPS_N + wn;
    if (n >= N) return;
    const int K_vecs = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(n) * K);
    float acc[M_MAX];
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;
    for (int kv = wk * 32 + lane; kv < K_vecs; kv += WARPS_K * 32) {
        uint4 wv = __ldg(w_row + kv);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]);
        float2 wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]);
        float2 wf3 = __half22float2(wh[3]);
#pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + size_t(m) * K) + kv);
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]);
                float2 xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]);
                float2 xf3 = __half22float2(xh[3]);
                acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[m]));
                acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[m]));
                acc[m] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[m]));
                acc[m] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[m]));
            }
        }
    }
    unsigned mask = 0xffffffffu;
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
            for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(mask, acc[m], off);
        }
    }
    __shared__ float s_red[WARPS_N][WARPS_K][M_MAX];
    if (lane == 0) {
        for (int m = 0; m < M_MAX; ++m) s_red[wn][wk][m] = acc[m];
    }
    __syncthreads();
    if (wk == 0 && lane < M) {
        float sum = 0.0f;
        for (int k = 0; k < WARPS_K; ++k) sum += s_red[wn][k][lane];
        Y[size_t(lane) * N + n] = __float2half_rn(sum);
    }
}

// Candidate 4: Fast 1-pass coalesced mHC pre with hc.fn_fp16 (reads residual ONCE per split across all 24 channels!)
// Grid: (32 splits of 512 K-elems), Block: 256 threads (8 warps = 3 rows of fn per warp -> 24 rows total!)
// Wait: 32 splits x 256 threads = 8192 threads, reads 0.785 MB fn_fp16 ONCE and 256 KB residual ONCE!
__global__ void fast_mhc_proj_fp16_kernel(
    const __half* __restrict__ residual, // [T, 16384]
    const __half* __restrict__ fn_fp16,  // [24, 16384]
    float* __restrict__ partials,        // [32, T, 25]
    int T) {
    const int split = blockIdx.x; // 0..31 (512 K-elems per split = 64 uint4s!)
    const int tid = threadIdx.x;  // 0..255 (8 warps)
    const int wid = tid >> 5;     // 0..7 -> each warp handles 3 of 24 fn rows!
    const int lane = tid & 31;    // 0..31 -> 2 uint4s (16 elems) per lane = 512 elems exact!
    constexpr int kSplitVecs = 64; // 512 / 8
    const int kv_base = split * kSplitVecs;

    // Cache residual[0..T-1, split] ONCE in shared memory: 8 * 64 * 16B = 8 KB!
    __shared__ uint4 sR[8][kSplitVecs];
    const int total_ld = T * kSplitVecs;
    for (int idx = tid; idx < total_ld; idx += 256) {
        int t = idx / kSplitVecs;
        int c = idx % kSplitVecs;
        sR[t][c] = __ldg(reinterpret_cast<const uint4*>(residual + size_t(t) * 16384) + kv_base + c);
    }
    __syncthreads();

    // Warp 0 also computes sum_sq for each token from sR (ZERO extra HBM read!)
    float sq[8] = {};
    if (wid == 0) {
        for (int t = 0; t < T; ++t) {
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint4 rv = sR[t][lane + u * 32];
                const __half2* rh = reinterpret_cast<const __half2*>(&rv);
                for (int j = 0; j < 4; ++j) { float2 f = __half22float2(rh[j]); s += f.x*f.x + f.y*f.y; }
            }
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
            sq[t] = s;
        }
        if (lane == 0) {
            for (int t = 0; t < T; ++t) partials[(size_t(split) * 8 + t) * 25 + 24] = sq[t];
        }
    }

    // Each warp handles 3 output rows of fn_fp16 (8 warps x 3 = 24 exact!)
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        int ch = wid * 3 + r;
        const uint4* w_ptr = reinterpret_cast<const uint4*>(fn_fp16 + size_t(ch) * 16384) + kv_base;
        uint4 w0 = __ldg(w_ptr + lane);
        uint4 w1 = __ldg(w_ptr + lane + 32);
        const __half2* wh0 = reinterpret_cast<const __half2*>(&w0);
        const __half2* wh1 = reinterpret_cast<const __half2*>(&w1);
        float2 wf0[4], wf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { wf0[j] = __half22float2(wh0[j]); wf1[j] = __half22float2(wh1[j]); }

        float acc[8] = {};
        for (int t = 0; t < T; ++t) {
            uint4 r0 = sR[t][lane];
            uint4 r1 = sR[t][lane + 32];
            const __half2* rh0 = reinterpret_cast<const __half2*>(&r0);
            const __half2* rh1 = reinterpret_cast<const __half2*>(&r1);
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 rf0 = __half22float2(rh0[j]);
                float2 rf1 = __half22float2(rh1[j]);
                a = fmaf(wf0[j].x, rf0.x, fmaf(wf0[j].y, rf0.y, a));
                a = fmaf(wf1[j].x, rf1.x, fmaf(wf1[j].y, rf1.y, a));
            }
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
            acc[t] = a;
        }
        if (lane == 0) {
            for (int t = 0; t < T; ++t) partials[(size_t(split) * 8 + t) * 25 + ch] = acc[t];
        }
    }
}

int main() {
    CK(cudaSetDevice(0));
    cublasHandle_t cb; cublasCreate(&cb);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    const int maxN = 5120, maxK = 16384;
    __half *dX, *dW, *dY, *dYref;
    float *dPart;
    CK(cudaMalloc(&dX, 8 * maxK * 2));
    CK(cudaMalloc(&dW, size_t(maxN) * maxK * 2));
    CK(cudaMalloc(&dY, 8 * maxN * 2));
    CK(cudaMalloc(&dYref, 8 * maxN * 2));
    CK(cudaMalloc(&dPart, 32 * 8 * 25 * 4));

    std::vector<__half> hX(8 * maxK), hW(size_t(maxN) * maxK);
    for (size_t i = 0; i < hX.size(); ++i) hX[i] = __float2half_rn(((int(i*17)%29)-14) * 0.02f);
    for (size_t i = 0; i < hW.size(); ++i) hW[i] = __float2half_rn(((int(i*31)%23)-11) * 0.01f);
    CK(cudaMemcpy(dX, hX.data(), hX.size()*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW, hW.data(), hW.size()*2, cudaMemcpyHostToDevice));

    auto bench = [&](auto fn, int iters=200) -> double {
        for (int i=0;i<20;++i) fn();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int i=0;i<iters;++i) fn();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms=0; CK(cudaEventElapsedTime(&ms, e0, e1));
        return (ms * 1000.0) / iters;
    };

    struct Shape { const char* name; int M, N, K; };
    Shape shapes[] = {
        {"router   [1024x4096] M=8", 8, 1024, 4096},
        {"wo_a     [1024x4096] M=8", 8, 1024, 4096},
        {"wqkv_a   [1536x4096] M=8", 8, 1536, 4096},
        {"fc1_q    [ 512x4096] M=8", 8,  512, 4096},
        {"wq_b     [5120x1024] M=8", 8, 5120, 1024},
        {"wo_b     [4096x1024] M=8", 8, 4096, 1024},
        {"fc2_q    [4096x 512] M=8", 8, 4096,  512},
        {"router   [1024x4096] M=1", 1, 1024, 4096},
    };

    printf("=== DENSE DECODE GEMV PROBE (GPU 0, stock 877 MHz HBM2) ===\n");
    printf("%-26s | %8s | %8s | %8s | %8s | %8s | %8s\n",
           "Shape", "BaseHMMA", "cuBLAS", "SmemX_1K", "SmemX_2K", "Ldg_1K", "Ldg_2K");
    for (auto s : shapes) {
        double bytes = double(s.N) * s.K * 2.0 + double(s.M) * (s.K + s.N) * 2.0;
        double t_base = bench([&]{
            int blk = (s.N + 7) / 8;
            if (s.K >= 2048) baseline_kquad_hmma<8><<<blk, 256>>>(dX, dW, dYref, s.M, s.N, s.K);
            else             baseline_kquad_hmma<4><<<blk, 128>>>(dX, dW, dYref, s.M, s.N, s.K);
        });
        float alpha=1.f, beta=0.f;
        double t_cb = bench([&]{
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                         dW, CUDA_R_16F, s.K, dX, CUDA_R_16F, s.K, &beta,
                         dY, CUDA_R_16F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        });
        double t_sx1 = bench([&]{
            coalesced_smemx_gemv_kernel<8, 4, 1><<<(s.N+3)/4, 128>>>(dX, dW, dY, s.M, s.N, s.K);
        });
        double t_sx2 = bench([&]{
            coalesced_smemx_gemv_kernel<8, 2, 2><<<(s.N+1)/2, 128>>>(dX, dW, dY, s.M, s.N, s.K);
        });
        double t_ld1 = bench([&]{
            coalesced_ldg_gemv_kernel<8, 4><<<(s.N+3)/4, 128>>>(dX, dW, dY, s.M, s.N, s.K);
        });
        double t_ld2 = bench([&]{
            coalesced_ldg_splitk_gemv_kernel<8, 2, 2><<<(s.N+1)/2, 128>>>(dX, dW, dY, s.M, s.N, s.K);
        });
        // Verify accuracy of t_ld2 vs t_base
        std::vector<__half> hy(s.M * s.N), hr(s.M * s.N);
        CK(cudaMemcpy(hy.data(), dY, s.M*s.N*2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hr.data(), dYref, s.M*s.N*2, cudaMemcpyDeviceToHost));
        float maxd = 0;
        for (int i=0;i<s.M*s.N;++i) maxd = fmaxf(maxd, fabsf(__half2float(hy[i]) - __half2float(hr[i])));

        double best = fmin(fmin(t_sx1, t_sx2), fmin(t_ld1, t_ld2));
        double bw_base = (bytes / (t_base * 1e-6)) / 1e9;
        double bw_best = (bytes / (best * 1e-6)) / 1e9;
        printf("%-26s | %6.1fus | %6.1fus | %6.1fus | %6.1fus | %6.1fus | %6.1fus | %.0f->%.0f GB/s (%.2fx, err=%.1e)\n",
               s.name, t_base, t_cb, t_sx1, t_sx2, t_ld1, t_ld2, bw_base, bw_best, t_base/best, maxd);
    }

    double t_mhc = bench([&]{
        fast_mhc_proj_fp16_kernel<<<32, 256>>>(dX, dW, dPart, 8);
    });
    printf("\n=== FAST mHC PROJ (hc.fn_fp16 0.785MB, M=8) ===\n  fast_mhc_proj_fp16: %.2f us (vs ~12-15 us FP32 split-K baseline!)\n", t_mhc);
    return 0;
}
