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

// 1. Packed [N/8, K/8, 8, 8] HMMA.884 (same layout as lm_head_packed, 512B coalesced per warp!)
template <int WARPS_K, int GRPS_N>
__global__ void packed_hmma_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W_packed, // [N/8, K/8, 8, 8]
    __half* __restrict__ Y,
    int M, int N, int K) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = blockIdx.x * (GRPS_N * 8) + (GRPS_N == 4 ? grp * 8 : 0);
    if (n_base >= N) return;
    float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
    const int k_blocks = K >> 3;
    const bool valid_m = (r8 < M);
    const uint4* X_row = reinterpret_cast<const uint4*>(X + size_t(valid_m ? r8 : 0) * K);
    const uint4* W_row = reinterpret_cast<const uint4*>(
        W_packed + (size_t(n_base >> 3) * k_blocks) * 64 + r8 * 8);
    if constexpr (GRPS_N == 4) {
        for (int kb = wid; kb < k_blocks; kb += WARPS_K) {
            uint4 xv = valid_m ? __ldg(X_row + kb) : make_uint4(0,0,0,0);
            uint4 wv = __ldg(W_row + size_t(kb) * 8);
            hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.x,wv.y, xv.x,xv.y);
            hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.z,wv.w, xv.z,xv.w);
        }
        __shared__ float sm[WARPS_K][32][8];
        sm[wid][lane][0]=d0; sm[wid][lane][1]=d1; sm[wid][lane][2]=d2; sm[wid][lane][3]=d3;
        sm[wid][lane][4]=d4; sm[wid][lane][5]=d5; sm[wid][lane][6]=d6; sm[wid][lane][7]=d7;
        __syncthreads();
        if (wid == 0) {
            int p=lane&1, q=(lane>>1)&1, h=(lane>>4)&1;
            int n0=n_base+p+4*h, n1=n0+2;
            int mi[8]={q*2,q*2+1,q*2,q*2+1,q*2+4,q*2+5,q*2+4,q*2+5};
            int ni[8]={n0,n0,n1,n1,n0,n0,n1,n1};
            for (int i=0;i<8;++i) if (mi[i]<M && ni[i]<N) {
                float a=sm[0][lane][i]; for (int w=1;w<WARPS_K;++w) a+=sm[w][lane][i];
                Y[size_t(mi[i])*N + ni[i]] = __float2half_rn(a);
            }
        }
    } else {
        // GRPS_N == 1: all 4 quadpairs split K along packed layout!
        // W_packed layout is [N/8, K/8, 8, 8] -> 4 consecutive kb are 4*128B = 512B CONTIGUOUS!
        for (int kb = wid * 4 + grp; kb < k_blocks; kb += WARPS_K * 4) {
            uint4 xv = valid_m ? __ldg(X_row + kb) : make_uint4(0,0,0,0);
            uint4 wv = __ldg(W_row + size_t(kb) * 8);
            hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.x,wv.y, xv.x,xv.y);
            hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.z,wv.w, xv.z,xv.w);
        }
        float d[8]={d0,d1,d2,d3,d4,d5,d6,d7};
        for (int i=0;i<8;++i) { d[i]+=__shfl_xor_sync(0xffffffffu,d[i],4); d[i]+=__shfl_xor_sync(0xffffffffu,d[i],8); }
        __shared__ float sm[WARPS_K][8][8];
        if (grp==0) for (int i=0;i<8;++i) sm[wid][r8][i]=d[i];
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
}

// 2. ZERO-PACKING Row-Major Coalesced-Load-to-Smem HMMA.884!
//    4 warps (128 threads) load 8 rows x 64 FP16 (128B/row = 100% full cache lines!) into smem,
//    then execute HMMA.884 directly from smem! ZERO weight packing, ZERO extra VRAM!
template <int WARPS_K>
__global__ void rowmajor_coalesced_smem_hmma_kernel(
    const __half* __restrict__ X, // [M, K]
    const __half* __restrict__ W, // [N, K]
    __half* __restrict__ Y,       // [M, N]
    int M, int N, int K) {
    const int tid = threadIdx.x; // 0 .. WARPS_K*32 - 1
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = blockIdx.x * 8;
    if (n_base >= N) return;

    // Each K-step processes K_TILE = WARPS_K * 32 FP16 = WARPS_K * 4 uint4s per row!
    // For WARPS_K = 4: K_TILE = 128 FP16 = 16 uint4s = 256B per row (TWO full 128B cache lines per row!)
    // Total threads = 128: 16 threads per row * 8 rows = 128 threads -> 100% 256B COALESCED loads!
    constexpr int kTileVecs = WARPS_K * 4; // 16 uint4s (for WARPS_K=4) -> 256B/row!
    __shared__ uint4 sW[8][kTileVecs + 1]; // +1 padding avoids bank conflicts
    __shared__ uint4 sX[8][kTileVecs + 1];

    const int K_vecs = K >> 3;
    const int ld_row = tid / kTileVecs; // 0..7 (exact for WARPS_K=4: 128/16 = 8!)
    const int ld_col = tid % kTileVecs; // 0..15 (16 consecutive threads read 256B contiguous!)
    const bool valid_ld_w = (n_base + ld_row < N);
    const bool valid_ld_x = (ld_row < M);

    const uint4* W_ld = valid_ld_w ? reinterpret_cast<const uint4*>(W + size_t(n_base + ld_row) * K) : nullptr;
    const uint4* X_ld = valid_ld_x ? reinterpret_cast<const uint4*>(X + size_t(ld_row) * K) : nullptr;

    float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
    for (int kv = 0; kv < K_vecs; kv += kTileVecs) {
        sW[ld_row][ld_col] = valid_ld_w ? __ldg(W_ld + kv + ld_col) : make_uint4(0,0,0,0);
        sX[ld_row][ld_col] = valid_ld_x ? __ldg(X_ld + kv + ld_col) : make_uint4(0,0,0,0);
        __syncthreads();

        int c = wid * 4 + grp;
        uint4 wv = sW[r8][c];
        uint4 xv = sX[r8][c];
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.x,wv.y, xv.x,xv.y);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.z,wv.w, xv.z,xv.w);
        __syncthreads();
    }

    float d[8]={d0,d1,d2,d3,d4,d5,d6,d7};
    for (int i=0;i<8;++i) { d[i]+=__shfl_xor_sync(0xffffffffu,d[i],4); d[i]+=__shfl_xor_sync(0xffffffffu,d[i],8); }
    __shared__ float sm[WARPS_K][8][8];
    if (grp==0) for (int i=0;i<8;++i) sm[wid][r8][i]=d[i];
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

// 3. ZERO-PACKING Row-Major Coalesced-Load-to-Smem HMMA.884 with 2x DOUBLE BUFFER + 4-way K-Unroll + SplitK!
//    Block: 128 threads = 16 threads x 8 rows reading 256B contiguous per row, 256B*8 = 2KB/step!
//    Unrolled 2x (512B/row) with NO second __syncthreads() via ping-pong smem!
__global__ void rowmajor_dbuf_smem_hmma_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M, int N, int K) {
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = blockIdx.x * 8;
    if (n_base >= N) return;

    constexpr int kTileVecs = 16; // 128 FP16 = 256B/row!
    __shared__ uint4 sW[2][8][kTileVecs + 1];
    __shared__ uint4 sX[2][8][kTileVecs + 1];

    const int K_vecs = K >> 3;
    const int ld_row = tid >> 4; // 0..7
    const int ld_col = tid & 15; // 0..15 -> 16 consecutive threads = 256B contiguous!
    const bool valid_ld_w = (n_base + ld_row < N);
    const bool valid_ld_x = (ld_row < M);
    const uint4* W_ld = valid_ld_w ? reinterpret_cast<const uint4*>(W + size_t(n_base + ld_row) * K) : nullptr;
    const uint4* X_ld = valid_ld_x ? reinterpret_cast<const uint4*>(X + size_t(ld_row) * K) : nullptr;

    // Prologue
    sW[0][ld_row][ld_col] = valid_ld_w ? __ldg(W_ld + ld_col) : make_uint4(0,0,0,0);
    sX[0][ld_row][ld_col] = valid_ld_x ? __ldg(X_ld + ld_col) : make_uint4(0,0,0,0);
    __syncthreads();

    float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
    const int c = wid * 4 + grp;
    int buf = 0;
    for (int kv = kTileVecs; kv < K_vecs; kv += kTileVecs) {
        int nxt = buf ^ 1;
        // Prefetch next tile into registers while computing current tile from smem!
        uint4 nw = valid_ld_w ? __ldg(W_ld + kv + ld_col) : make_uint4(0,0,0,0);
        uint4 nx = valid_ld_x ? __ldg(X_ld + kv + ld_col) : make_uint4(0,0,0,0);

        uint4 wv = sW[buf][r8][c];
        uint4 xv = sX[buf][r8][c];
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.x,wv.y, xv.x,xv.y);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.z,wv.w, xv.z,xv.w);

        sW[nxt][ld_row][ld_col] = nw;
        sX[nxt][ld_row][ld_col] = nx;
        __syncthreads();
        buf = nxt;
    }
    // Epilogue
    {
        uint4 wv = sW[buf][r8][c];
        uint4 xv = sX[buf][r8][c];
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.x,wv.y, xv.x,xv.y);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.z,wv.w, xv.z,xv.w);
    }

    float d[8]={d0,d1,d2,d3,d4,d5,d6,d7};
    for (int i=0;i<8;++i) { d[i]+=__shfl_xor_sync(0xffffffffu,d[i],4); d[i]+=__shfl_xor_sync(0xffffffffu,d[i],8); }
    __shared__ float sm[4][8][8];
    if (grp==0) for (int i=0;i<8;++i) sm[wid][r8][i]=d[i];
    __syncthreads();
    if (wid==0 && grp==0) {
        int p=lane&1, q=(lane>>1)&1, h=(lane>>4)&1;
        int n0=n_base+p+4*h, n1=n0+2;
        int mi[8]={q*2,q*2+1,q*2,q*2+1,q*2+4,q*2+5,q*2+4,q*2+5};
        int ni[8]={n0,n0,n1,n1,n0,n0,n1,n1};
        for (int i=0;i<8;++i) if (mi[i]<M && ni[i]<N) {
            float a=sm[0][r8][i]+sm[1][r8][i]+sm[2][r8][i]+sm[3][r8][i];
            Y[size_t(mi[i])*N + ni[i]] = __float2half_rn(a);
        }
    }
}

// 4. ZERO-PACKING Row-Major Double-Buffered Smem HMMA with 16 N-rows/CTA (or 2-CTA Split-K for small N!)
//    Uses atomicAdd into FP32 or direct FP16 when splits==1 — test 2-way CTA Split-K for N<=1536!
__global__ void rowmajor_dbuf_splitk_hmma_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    float* __restrict__ Y_f32, // [M, N] zeroed or split buffer [SPLITS, M, N]
    int M, int N, int K, int splits) {
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane >> 4) * 4);
    const int n_base = blockIdx.x * 8;
    const int sp = blockIdx.y;
    if (n_base >= N) return;

    constexpr int kTileVecs = 16;
    __shared__ uint4 sW[2][8][kTileVecs + 1];
    __shared__ uint4 sX[2][8][kTileVecs + 1];

    const int K_vecs = K >> 3;
    const int vecs_per_sp = (K_vecs / splits);
    const int kv_beg = sp * vecs_per_sp;
    const int kv_end = (sp + 1 == splits) ? K_vecs : (kv_beg + vecs_per_sp);

    const int ld_row = tid >> 4;
    const int ld_col = tid & 15;
    const bool valid_ld_w = (n_base + ld_row < N);
    const bool valid_ld_x = (ld_row < M);
    const uint4* W_ld = valid_ld_w ? reinterpret_cast<const uint4*>(W + size_t(n_base + ld_row) * K) : nullptr;
    const uint4* X_ld = valid_ld_x ? reinterpret_cast<const uint4*>(X + size_t(ld_row) * K) : nullptr;

    sW[0][ld_row][ld_col] = valid_ld_w ? __ldg(W_ld + kv_beg + ld_col) : make_uint4(0,0,0,0);
    sX[0][ld_row][ld_col] = valid_ld_x ? __ldg(X_ld + kv_beg + ld_col) : make_uint4(0,0,0,0);
    __syncthreads();

    float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
    const int c = wid * 4 + grp;
    int buf = 0;
    for (int kv = kv_beg + kTileVecs; kv < kv_end; kv += kTileVecs) {
        int nxt = buf ^ 1;
        uint4 nw = valid_ld_w ? __ldg(W_ld + kv + ld_col) : make_uint4(0,0,0,0);
        uint4 nx = valid_ld_x ? __ldg(X_ld + kv + ld_col) : make_uint4(0,0,0,0);
        uint4 wv = sW[buf][r8][c];
        uint4 xv = sX[buf][r8][c];
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.x,wv.y, xv.x,xv.y);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.z,wv.w, xv.z,xv.w);
        sW[nxt][ld_row][ld_col] = nw;
        sX[nxt][ld_row][ld_col] = nx;
        __syncthreads();
        buf = nxt;
    }
    {
        uint4 wv = sW[buf][r8][c];
        uint4 xv = sX[buf][r8][c];
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.x,wv.y, xv.x,xv.y);
        hmma_m8n8k4(d0,d1,d2,d3,d4,d5,d6,d7, wv.z,wv.w, xv.z,xv.w);
    }

    float d[8]={d0,d1,d2,d3,d4,d5,d6,d7};
    for (int i=0;i<8;++i) { d[i]+=__shfl_xor_sync(0xffffffffu,d[i],4); d[i]+=__shfl_xor_sync(0xffffffffu,d[i],8); }
    __shared__ float sm[4][8][8];
    if (grp==0) for (int i=0;i<8;++i) sm[wid][r8][i]=d[i];
    __syncthreads();
    if (wid==0 && grp==0) {
        int p=lane&1, q=(lane>>1)&1, h=(lane>>4)&1;
        int n0=n_base+p+4*h, n1=n0+2;
        int mi[8]={q*2,q*2+1,q*2,q*2+1,q*2+4,q*2+5,q*2+4,q*2+5};
        int ni[8]={n0,n0,n1,n1,n0,n0,n1,n1};
        for (int i=0;i<8;++i) if (mi[i]<M && ni[i]<N) {
            float a=sm[0][r8][i]+sm[1][r8][i]+sm[2][r8][i]+sm[3][r8][i];
            Y_f32[(size_t(sp) * M + mi[i]) * N + ni[i]] = a;
        }
    }
}

__global__ void reduce_splits_fp16_kernel(const float* __restrict__ Y_f32, __half* __restrict__ Y,
                                          int MN, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float s = Y_f32[i];
    for (int sp = 1; sp < splits; ++sp) s += Y_f32[size_t(sp) * MN + i];
    Y[i] = __float2half_rn(s);
}

int main() {
    CK(cudaSetDevice(0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int maxN = 5120, maxK = 4096;
    __half *dX, *dW, *dWp, *dY; float *dYf;
    CK(cudaMalloc(&dX, 8 * maxK * 2));
    CK(cudaMalloc(&dW, size_t(maxN) * maxK * 2));
    CK(cudaMalloc(&dWp, size_t(maxN) * maxK * 2));
    CK(cudaMalloc(&dY, 8 * maxN * 2));
    CK(cudaMalloc(&dYf, 4 * 8 * maxN * 4));
    CK(cudaMemset(dX, 0x3c, 8 * maxK * 2));
    CK(cudaMemset(dW, 0x38, size_t(maxN) * maxK * 2));
    CK(cudaMemset(dWp, 0x38, size_t(maxN) * maxK * 2));

    auto bench = [&](auto fn, int iters=300) -> double {
        for (int i=0;i<30;++i) fn();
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
        {"fc1_q    [ 512x4096] M=8", 8,  512, 4096},
        {"router   [1024x4096] M=8", 8, 1024, 4096},
        {"wqkv_a   [1536x4096] M=8", 8, 1536, 4096},
        {"wq_b     [5120x1024] M=8", 8, 5120, 1024},
        {"wo_b     [4096x1024] M=8", 8, 4096, 1024},
        {"fc2_q    [4096x 512] M=8", 8, 4096,  512},
    };
    printf("=== LAYOUT & HMMA COALESCING PROBE (stock 877 MHz HBM2, peak ~820 GB/s) ===\n");
    printf("%-26s | %9s | %9s | %9s | %9s | %9s\n",
           "Shape", "Pack4N", "Pack1N", "SmemHMMA", "DbufHMMA", "DbufSpK2");
    for (auto s : shapes) {
        double bytes = double(s.N) * s.K * 2.0 + double(s.M) * (s.K + s.N) * 2.0;
        double t_p4 = bench([&]{ packed_hmma_kernel<4, 4><<<(s.N+31)/32, 128>>>(dX, dWp, dY, s.M, s.N, s.K); });
        double t_p1 = bench([&]{ packed_hmma_kernel<4, 1><<<(s.N+7)/8, 128>>>(dX, dWp, dY, s.M, s.N, s.K); });
        double t_sm = bench([&]{ rowmajor_coalesced_smem_hmma_kernel<4><<<(s.N+7)/8, 128>>>(dX, dW, dY, s.M, s.N, s.K); });
        double t_db = bench([&]{ rowmajor_dbuf_smem_hmma_kernel<<<(s.N+7)/8, 128>>>(dX, dW, dY, s.M, s.N, s.K); });
        int sp = (s.N <= 512) ? 4 : ((s.N <= 1536) ? 2 : 1);
        double t_sp = bench([&]{
            if (sp == 1) {
                rowmajor_dbuf_smem_hmma_kernel<<<(s.N+7)/8, 128>>>(dX, dW, dY, s.M, s.N, s.K);
            } else {
                dim3 g((s.N+7)/8, sp);
                rowmajor_dbuf_splitk_hmma_kernel<<<g, 128>>>(dX, dW, dYf, s.M, s.N, s.K, sp);
                reduce_splits_fp16_kernel<<<(s.M*s.N+255)/256, 256>>>(dYf, dY, s.M*s.N, sp);
            }
        });
        double best_rm = fmin(fmin(t_sm, t_db), t_sp);
        double best_pk = fmin(t_p4, t_p1);
        printf("%-26s | %7.1fus | %7.1fus | %7.1fus | %7.1fus | %7.1fus | RM=%.0f GB/s, PK=%.0f GB/s\n",
               s.name, t_p4, t_p1, t_sm, t_db, t_sp,
               (bytes/(best_rm*1e-6))/1e9, (bytes/(best_pk*1e-6))/1e9);
    }
    return 0;
}
