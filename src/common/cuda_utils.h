#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t _err_ = (call);                                           \
        if (_err_ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",            \
                         __FILE__, __LINE__, #call,                           \
                         cudaGetErrorString(_err_));                          \
            std::abort();                                                     \
        }                                                                     \
    } while (0)

#define CHECK_CUBLAS(call)                                                    \
    do {                                                                      \
        cublasStatus_t _st_ = (call);                                         \
        if (_st_ != CUBLAS_STATUS_SUCCESS) {                                  \
            std::fprintf(stderr, "cuBLAS error at %s:%d (%s): status=%d\n",   \
                         __FILE__, __LINE__, #call, static_cast<int>(_st_));  \
            std::abort();                                                     \
        }                                                                     \
    } while (0)

namespace ernie55 {

inline size_t align_up(size_t n, size_t align) {
    return (n + align - 1) & ~(align - 1);
}

// Host BF16 -> FP32
inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Host FP32 -> FP16 (IEEE round-to-nearest-even)
inline uint16_t f32_to_f16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

#ifdef __CUDACC__
// Device BF16 bits -> FP32 -> FP16
__device__ __forceinline__ __half bf16_bits_to_half(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __float2half_rn(__uint_as_float(u));
}

__device__ __forceinline__ float bf16_bits_to_float_dev(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

// Device FP8 E4M3FN byte -> FP32 (exact, including subnormals)
__device__ __forceinline__ float e4m3_to_float(uint8_t byte) {
    uint32_t sign = (byte >> 7) & 1u;
    uint32_t exp  = (byte >> 3) & 0xFu;
    uint32_t mant = byte & 0x7u;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign << 31;
        } else {
            // Subnormal: mant * 2^-9
            float v = static_cast<float>(mant) * (1.0f / 512.0f);
            return sign ? -v : v;
        }
    } else {
        f32 = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
    }
    return __uint_as_float(f32);
}

// Volta SWAR subnormal-direct NVFP4 nibble pair -> 2x FP16 (scaled by 2^-14!)
// Proven bit-exact inside sm_70 HMMA.884 in bench_06_verify_assumptions.cu!
__device__ __forceinline__ uint32_t unpack_nvfp4_pair_subnorm(uint32_t byte) {
    uint32_t p = byte | (byte << 12);
    return ((p << 12) & 0x80008000u) | ((p << 9) & 0x0E000E00u);
}

// 100% branchless, zero-memory, bit-exact E4M3FN (unsigned, bias 7) * 2^7 -> FP16 (bias 15)!
// Multiplying E4M3 scale by 2^7 = 128 maps [2^-9 .. 448] -> [0.25 .. 57344] (100% normal FP16,
// ZERO overflow even at E4M3 max 448, and ZERO subnormal loss when multiplied with 2^-14 E2M1!).
// Residual factor folded into weight_scale_2 is 2^14 / 2^7 = 128.0f!
__device__ __forceinline__ __half decode_e4m3_scale_x128(uint32_t s) {
    uint32_t norm_bits = (s << 7) + 0x3C00u;
    uint32_t sub_bits =
        static_cast<uint32_t>((0x3F3E3D3C3A383400ULL >> ((s & 7u) << 3)) & 0xFFu) << 8;
    uint16_t bits = static_cast<uint16_t>((s >= 8u) ? norm_bits : sub_bits);
    __half out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}
#endif // __CUDACC__

// Scale factor folded into weight_scale_2 when combining unpack_nvfp4_pair_subnorm (2^-14)
// and decode_e4m3_scale_x128 (2^+7): 2^14 * 2^-7 = 128.0f!
constexpr float kNvfp4SubnormScale = 128.0f;

} // namespace ernie55
