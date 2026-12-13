// Phase 0 Bench 1: Volta GV100 HBM2 streaming read/write/copy + L2 cache bandwidth.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

#define CHECK_CUDA(x) do { cudaError_t _err_ = (x); if (_err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err_)); exit(1); } } while(0)

__global__ void stream_read_kernel(const uint4* __restrict__ src, uint64_t n, uint64_t* __restrict__ sink) {
  uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (uint64_t i = idx; i < n; i += stride) {
    uint4 v = __ldg(src + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xdeadbeefU && idx == 0) *sink = acc;
}

__global__ void stream_copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, uint64_t n) {
  uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t i = idx; i < n; i += stride) {
    dst[i] = __ldg(src + i);
  }
}

__global__ void l2_read_kernel(const uint4* __restrict__ src, uint32_t n_vec, int reps, uint64_t* __restrict__ sink) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t stride = gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (int r = 0; r < reps; ++r) {
    for (uint32_t i = idx; i < n_vec; i += stride) {
      uint4 v = src[i];
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (acc == 0xdeadbeefU && idx == 0) *sink = acc;
}

int main() {
  CHECK_CUDA(cudaSetDevice(0));
  cudaDeviceProp p;
  CHECK_CUDA(cudaGetDeviceProperties(&p, 0));
  printf("GPU 0: %s, SMs=%d, smem/SM=%zuKB, L2=%dKB, memBus=%dbit\n",
         p.name, p.multiProcessorCount, p.sharedMemPerMultiprocessor / 1024,
         p.l2CacheSize / 1024, p.memoryBusWidth);

  const size_t bytes = 512ULL * 1024 * 1024;
  const uint64_t nvec = bytes / 16;
  uint4 *a, *b;
  uint64_t *sink;
  CHECK_CUDA(cudaMalloc(&a, bytes));
  CHECK_CUDA(cudaMalloc(&b, bytes));
  CHECK_CUDA(cudaMalloc(&sink, 8));
  CHECK_CUDA(cudaMemset(a, 1, bytes));
  CHECK_CUDA(cudaMemset(b, 0, bytes));

  cudaEvent_t s, e;
  CHECK_CUDA(cudaEventCreate(&s));
  CHECK_CUDA(cudaEventCreate(&e));

  // Warmup
  for (int i = 0; i < 10; ++i) stream_read_kernel<<<640, 256>>>(a, nvec, sink);
  CHECK_CUDA(cudaDeviceSynchronize());

  int iters = 50;
  CHECK_CUDA(cudaEventRecord(s));
  for (int i = 0; i < iters; ++i) stream_read_kernel<<<640, 256>>>(a, nvec, sink);
  CHECK_CUDA(cudaEventRecord(e));
  CHECK_CUDA(cudaEventSynchronize(e));
  float ms = 0;
  CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
  printf("HBM2 Streaming Read  (512 MB): %.2f GB/s (%.3f ms)\n",
         (double)bytes * iters / (ms * 1e6), ms / iters);

  for (int i = 0; i < 10; ++i) stream_copy_kernel<<<640, 256>>>(a, b, nvec);
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaEventRecord(s));
  for (int i = 0; i < iters; ++i) stream_copy_kernel<<<640, 256>>>(a, b, nvec);
  CHECK_CUDA(cudaEventRecord(e));
  CHECK_CUDA(cudaEventSynchronize(e));
  CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
  printf("HBM2 Streaming Copy  (512 MB R+W): %.2f GB/s (%.3f ms)\n",
         2.0 * (double)bytes * iters / (ms * 1e6), ms / iters);

  // L2 cache resident (4 MB < 6 MB L2)
  const uint32_t l2_bytes = 4 * 1024 * 1024;
  const uint32_t l2_vec = l2_bytes / 16;
  const int reps = 200;
  l2_read_kernel<<<320, 256>>>(a, l2_vec, 10, sink);
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaEventRecord(s));
  l2_read_kernel<<<320, 256>>>(a, l2_vec, reps, sink);
  CHECK_CUDA(cudaEventRecord(e));
  CHECK_CUDA(cudaEventSynchronize(e));
  CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
  printf("L2 Cache Read (4 MB x %d): %.2f GB/s (%.3f ms)\n",
         reps, (double)l2_bytes * reps / (ms * 1e6), ms);

  // Also test cudaMemcpyDeviceToDevice
  CHECK_CUDA(cudaEventRecord(s));
  for (int i = 0; i < iters; ++i) CHECK_CUDA(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice));
  CHECK_CUDA(cudaEventRecord(e));
  CHECK_CUDA(cudaEventSynchronize(e));
  CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
  printf("cudaMemcpy D2D (512 MB R+W): %.2f GB/s (%.3f ms)\n",
         2.0 * (double)bytes * iters / (ms * 1e6), ms / iters);

  return 0;
}
