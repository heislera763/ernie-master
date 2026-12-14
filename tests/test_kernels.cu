#include "common/config.h"
#include "common/cuda_utils.h"
#include "kernels/gemm_fp16.cuh"
#include "kernels/hca_attn.cuh"
#include "kernels/mhc_norm_act.cuh"
#include "kernels/mla_dsa_attn.cuh"
#include "kernels/moe_nvfp4.cuh"
#include "runtime/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace ernie55;

namespace {

float bench_ms(cudaStream_t stream, int warmup, int iters, const std::function<void()>& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    return ms / iters;
}

float host_e4m3(uint8_t b) {
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t man = b & 0x7u;
    if (exp == 0) return static_cast<float>(man) * (1.0f / 512.0f);
    uint32_t u = ((exp + 120u) << 23) | (man << 20);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float host_e2m1(uint8_t nib) {
    static constexpr float kTab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kTab[nib & 7];
    return (nib & 8) ? -v : v;
}

float host_situ(float gate, float up) {
    float g = kSituBeta * std::tanh(gate / kSituBeta) / (1.0f + std::exp(-gate));
    float u = kSituLinearBeta * std::tanh(up / kSituLinearBeta);
    return g * u;
}

} // namespace

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cublasHandle_t cublas;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUBLAS(cublasSetStream(cublas, stream));
    CHECK_CUBLAS(cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH));

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // ------------------------------------------------------------------------
    // TEST 1: Row-Major Small-M FP16 + Packed HMMA.884 lm_head + multimax
    // ------------------------------------------------------------------------
    {
        const int M = 8, N = 4096, K = 4096;
        std::vector<__half> hX(M * K), hW(N * K);
        for (auto& v : hX) v = __float2half_rn(dist(rng));
        for (auto& v : hW) v = __float2half_rn(dist(rng));
        __half *dX, *dW, *dY;
        CHECK_CUDA(cudaMalloc(&dX, M * K * 2));
        CHECK_CUDA(cudaMalloc(&dW, N * K * 2));
        CHECK_CUDA(cudaMalloc(&dY, M * N * 2));
        CHECK_CUDA(cudaMemcpy(dX, hX.data(), M * K * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dW, hW.data(), N * K * 2, cudaMemcpyHostToDevice));

        linear_fp16_out_fp16(dX, dW, dY, M, N, K, cublas, stream, false);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__half> hY(M * N);
        CHECK_CUDA(cudaMemcpy(hY.data(), dY, M * N * 2, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < 32; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += double(__half2float(hX[m * K + k])) * __half2float(hW[n * K + k]);
                max_err = std::max(max_err, std::fabs(__half2float(hY[m * N + n]) - float(ref)));
            }
        }
        float ms = bench_ms(stream, 10, 100, [&] {
            linear_fp16_out_fp16(dX, dW, dY, M, N, K, cublas, stream, false);
        });
        double gbps = (double(N) * K * 2 / 1e9) / (ms / 1e3);
        std::printf("[PASS] RowMajor M=8 [4096x4096]: max_err=%.5f | %.2f us | %.1f GB/s\n",
                    max_err, ms * 1e3, gbps);
        if (max_err > 0.05f) std::abort();
        cudaFree(dX); cudaFree(dW); cudaFree(dY);
    }

    // Packed lm_head M=8 [25152, 4096] with fused multimax
    {
        const int M = 8, N = kVocabPerRank, K = kHiddenSize;
        std::vector<__half> hX(M * K), hW(size_t(N) * K), hWp(size_t(N) * K);
        for (auto& v : hX) v = __float2half_rn(dist(rng) * 0.25f);
        for (auto& v : hW) v = __float2half_rn(dist(rng) * 0.25f);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                int nb = r >> 3, nr = r & 7, kb = c >> 3, kr = c & 7;
                hWp[(((size_t(nb) * (K >> 3) + kb) * 8 + nr) * 8) + kr] = hW[size_t(r) * K + c];
            }
        }
        __half *dX, *dWp, *dOut;
        float *dR, *dT;
        float hR[4] = {15.625f, 15.9375f, 8.75f, 0.375f};
        float hT[4] = {-0.133789f, 0.279297f, -0.0981445f, -0.0300293f};
        CHECK_CUDA(cudaMalloc(&dX, M * K * 2));
        CHECK_CUDA(cudaMalloc(&dWp, size_t(N) * K * 2));
        CHECK_CUDA(cudaMalloc(&dOut, size_t(M) * N * 2));
        CHECK_CUDA(cudaMalloc(&dR, 16));
        CHECK_CUDA(cudaMalloc(&dT, 16));
        CHECK_CUDA(cudaMemcpy(dX, hX.data(), M * K * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dWp, hWp.data(), size_t(N) * K * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dR, hR, 16, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dT, hT, 16, cudaMemcpyHostToDevice));

        lm_head_packed_fp16(dX, dWp, nullptr, nullptr, dOut, nullptr, M, N, K, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__half> hOut(size_t(M) * N);
        CHECK_CUDA(cudaMemcpy(hOut.data(), dOut, size_t(M) * N * 2, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < 32; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += double(__half2float(hX[m * K + k])) * __half2float(hW[size_t(n) * K + k]);
                max_err = std::max(max_err, std::fabs(__half2float(hOut[size_t(m) * N + n]) - float(ref)));
            }
        }
        float ms = bench_ms(stream, 10, 100, [&] {
            lm_head_packed_fp16(dX, dWp, dR, dT, dOut, nullptr, M, N, K, stream);
        });
        double gbps = (double(N) * K * 2 / 1e9) / (ms / 1e3);
        std::printf("[PASS] Packed HMMA.884 lm_head+multimax M=8 [25152x4096]: max_err=%.5f | %.2f us | %.1f GB/s\n",
                    max_err, ms * 1e3, gbps);
        if (max_err > 0.02f) std::abort();

        // Also verify & benchmark Batched lm_head_packed_fp16 at M=16, 32, 64!
        for (int Mb : {16, 32, 64}) {
            std::vector<__half> hXb(Mb * K);
            for (auto& v : hXb) v = __float2half_rn(dist(rng) * 0.25f);
            __half *dXb, *dOutb;
            CHECK_CUDA(cudaMalloc(&dXb, size_t(Mb) * K * 2));
            CHECK_CUDA(cudaMalloc(&dOutb, size_t(Mb) * N * 2));
            CHECK_CUDA(cudaMemcpy(dXb, hXb.data(), size_t(Mb) * K * 2, cudaMemcpyHostToDevice));
            lm_head_packed_fp16(dXb, dWp, nullptr, nullptr, dOutb, nullptr, Mb, N, K, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<__half> hOutb(size_t(Mb) * N);
            CHECK_CUDA(cudaMemcpy(hOutb.data(), dOutb, size_t(Mb) * N * 2, cudaMemcpyDeviceToHost));
            float berr = 0.0f;
            for (int m : {0, Mb / 2, Mb - 1}) {
                for (int n = 0; n < 16; ++n) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += double(__half2float(hXb[m * K + k])) * __half2float(hW[size_t(n) * K + k]);
                    berr = std::max(berr, std::fabs(__half2float(hOutb[size_t(m) * N + n]) - float(ref)));
                }
            }
            float bms = bench_ms(stream, 5, 50, [&] {
                lm_head_packed_fp16(dXb, dWp, dR, dT, dOutb, nullptr, Mb, N, K, stream);
            });
            std::printf("[PASS] Batched Packed lm_head+multimax M=%2d: max_err=%.5f | %.1f us (%.2f us/row)\n",
                        Mb, berr, bms * 1e3, bms * 1e3 / Mb);
            if (berr > 0.02f) std::abort();
            cudaFree(dXb); cudaFree(dOutb);
        }
        cudaFree(dX); cudaFree(dWp); cudaFree(dOut); cudaFree(dR); cudaFree(dT);
    }

    // ------------------------------------------------------------------------
    // TEST 2: NVFP4 MoE (Decode M=8 AND Prefill T=1024) — Exact Numerics + Speed!
    // ------------------------------------------------------------------------
    {
        GpuArena arena;
        arena.init(512ULL * 1024 * 1024);
        MoeScratch sc = alloc_moe_scratch(arena, 1024);

        // Allocate synthetic 1-layer MoE weights (512 experts, TP8 layout)
        MoeWeights mw{};
        constexpr int w13_n = 2 * kMoeInterPerRank; // 512
        constexpr int w13_kg = kMoeLatentSize / 16; // 128
        constexpr int w2_n = kMoeLatentSize;        // 2048
        constexpr int w2_kg = kMoeInterPerRank / 16;// 16
        mw.w13_q      = arena.alloc<uint64_t>(size_t(kNumExperts) * w13_n * w13_kg);
        mw.w13_scale  = arena.alloc<uint8_t>(size_t(kNumExperts) * w13_n * w13_kg);
        mw.w13_scale2 = arena.alloc<float>(size_t(kNumExperts) * 2);
        mw.w2_q       = arena.alloc<uint64_t>(size_t(kNumExperts) * w2_n * w2_kg);
        mw.w2_scale   = arena.alloc<uint8_t>(size_t(kNumExperts) * w2_n * w2_kg);
        mw.w2_scale2  = arena.alloc<float>(kNumExperts);

        // Fill expert 0..7 with real random NVFP4 data (rest same pattern for speed benchmark)
        const int test_E = 16;
        std::vector<uint64_t> hw13_q(size_t(test_E) * w13_n * w13_kg);
        std::vector<uint8_t>  hw13_s(size_t(test_E) * w13_n * w13_kg);
        std::vector<float>    hw13_s2(size_t(kNumExperts) * 2, 0.005f * kNvfp4SubnormScale);
        std::vector<uint64_t> hw2_q(size_t(test_E) * w2_n * w2_kg);
        std::vector<uint8_t>  hw2_s(size_t(test_E) * w2_n * w2_kg);
        std::vector<float>    hw2_s2(kNumExperts, 0.005f * kNvfp4SubnormScale);

        std::uniform_int_distribution<uint32_t> nib_d(0, 255);
        // Include full realistic E4M3 scale range [0x01 .. 0x60] including subnormals!
        std::uniform_int_distribution<uint32_t> sc_d(1, 0x58);
        for (size_t i = 0; i < hw13_q.size(); ++i) {
            uint64_t v = 0;
            for (int b = 0; b < 8; ++b) v |= uint64_t(nib_d(rng)) << (b * 8);
            hw13_q[i] = v;
            hw13_s[i] = static_cast<uint8_t>(sc_d(rng));
        }
        for (size_t i = 0; i < hw2_q.size(); ++i) {
            uint64_t v = 0;
            for (int b = 0; b < 8; ++b) v |= uint64_t(nib_d(rng)) << (b * 8);
            hw2_q[i] = v;
            hw2_s[i] = static_cast<uint8_t>(sc_d(rng));
        }
        // Broadcast across all 512 experts
        for (int e = 0; e < kNumExperts; e += test_E) {
            CHECK_CUDA(cudaMemcpy(mw.w13_q + size_t(e) * w13_n * w13_kg, hw13_q.data(), hw13_q.size() * 8, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(mw.w13_scale + size_t(e) * w13_n * w13_kg, hw13_s.data(), hw13_s.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(mw.w2_q + size_t(e) * w2_n * w2_kg, hw2_q.data(), hw2_q.size() * 8, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(mw.w2_scale + size_t(e) * w2_n * w2_kg, hw2_s.data(), hw2_s.size(), cudaMemcpyHostToDevice));
        }
        CHECK_CUDA(cudaMemcpy(mw.w13_scale2, hw13_s2.data(), hw13_s2.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(mw.w2_scale2, hw2_s2.data(), hw2_s2.size() * 4, cudaMemcpyHostToDevice));

        // Verify Decode M=8 exactness vs CPU FP64!
        const int M_dec = 8;
        std::vector<__half> hLat(M_dec * kMoeLatentSize);
        for (auto& v : hLat) v = __float2half_rn(dist(rng));
        std::vector<int32_t> hIds(M_dec * kTopK);
        std::vector<float> hW(M_dec * kTopK);
        for (int m = 0; m < M_dec; ++m) {
            for (int k = 0; k < kTopK; ++k) {
                hIds[m * kTopK + k] = (m * 2 + k) % test_E;
                hW[m * kTopK + k] = 0.25f + 0.05f * k;
            }
        }
        __half* dLat = arena.alloc<__half>(1024ULL * kMoeLatentSize);
        __half* dOut = arena.alloc<__half>(1024ULL * kMoeLatentSize);
        CHECK_CUDA(cudaMemcpy(dLat, hLat.data(), hLat.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(sc.topk_ids, hIds.data(), hIds.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(sc.topk_weights, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));

        moe_nvfp4_forward(dLat, sc.topk_weights, sc.topk_ids, mw, sc, dOut, M_dec, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__half> hOut(M_dec * kMoeLatentSize);
        CHECK_CUDA(cudaMemcpy(hOut.data(), dOut, hOut.size() * 2, cudaMemcpyDeviceToHost));

        // CPU reference for token 0, first 16 output dims
        auto cpu_moe_ref = [&](int tok, int out_d) -> double {
            double total = 0.0;
            for (int k = 0; k < kTopK; ++k) {
                int e = hIds[tok * kTopK + k];
                float rw = hW[tok * kTopK + k];
                double inter[kMoeInterPerRank];
                for (int r = 0; r < kMoeInterPerRank; ++r) {
                    int nb1 = r >> 3, nr1 = r & 7;
                    int nb3 = (kMoeInterPerRank + r) >> 3, nr3 = (kMoeInterPerRank + r) & 7;
                    double g = 0.0, u = 0.0;
                    for (int kg = 0; kg < w13_kg; ++kg) {
                        uint64_t q1 = hw13_q[(size_t(e) * w13_n * w13_kg) + (size_t(nb1) * w13_kg + kg) * 8 + nr1];
                        float s1 = host_e4m3(hw13_s[(size_t(e) * w13_n * w13_kg) + (size_t(nb1) * w13_kg + kg) * 8 + nr1]);
                        uint64_t q3 = hw13_q[(size_t(e) * w13_n * w13_kg) + (size_t(nb3) * w13_kg + kg) * 8 + nr3];
                        float s3 = host_e4m3(hw13_s[(size_t(e) * w13_n * w13_kg) + (size_t(nb3) * w13_kg + kg) * 8 + nr3]);
                        for (int i = 0; i < 16; ++i) {
                            double xv = __half2float(hLat[tok * kMoeLatentSize + kg * 16 + i]);
                            uint8_t n1 = (q1 >> (i * 4)) & 0xFu;
                            uint8_t n3 = (q3 >> (i * 4)) & 0xFu;
                            g += xv * host_e2m1(n1) * s1;
                            u += xv * host_e2m1(n3) * s3;
                        }
                    }
                    g *= 0.005;
                    u *= 0.005;
                    inter[r] = __half2float(__float2half_rn(host_situ(float(g), float(u))));
                }
                int nb2 = out_d >> 3, nr2 = out_d & 7;
                double acc = 0.0;
                for (int kg = 0; kg < w2_kg; ++kg) {
                    uint64_t q2 = hw2_q[(size_t(e) * w2_n * w2_kg) + (size_t(nb2) * w2_kg + kg) * 8 + nr2];
                    float s2 = host_e4m3(hw2_s[(size_t(e) * w2_n * w2_kg) + (size_t(nb2) * w2_kg + kg) * 8 + nr2]);
                    for (int i = 0; i < 16; ++i) {
                        uint8_t n2 = (q2 >> (i * 4)) & 0xFu;
                        acc += inter[kg * 16 + i] * host_e2m1(n2) * s2;
                    }
                }
                total += acc * 0.005 * rw;
            }
            return total;
        };

        float max_dec_err = 0.0f;
        for (int d = 0; d < 16; ++d) {
            double ref = cpu_moe_ref(0, d);
            float got = __half2float(hOut[d]);
            max_dec_err = std::max(max_dec_err, std::fabs(got - float(ref)));
        }

        // Benchmark realistic Decode M=8 (~55 unique experts across 512!)
        std::uniform_int_distribution<int> exp_d(0, kNumExperts - 1);
        for (int i = 0; i < M_dec * kTopK; ++i) hIds[i] = exp_d(rng);
        CHECK_CUDA(cudaMemcpy(sc.topk_ids, hIds.data(), hIds.size() * 4, cudaMemcpyHostToDevice));
        float ms_dec = bench_ms(stream, 10, 100, [&] {
            moe_nvfp4_forward(dLat, sc.topk_weights, sc.topk_ids, mw, sc, dOut, M_dec, stream);
        });
        std::printf("[PASS] NVFP4 MoE Decode M=8 (TP8, ~55 unique experts): max_err=%.5f | %.2f us/layer!\n",
                    max_dec_err, ms_dec * 1e3);
        if (max_dec_err > 0.05f) std::abort();

        // Verify & Benchmark Batched Decode NVFP4 MoE (M = 16, 32, 64 — K-Quadpair TILE_M=8!)
        for (int Mb : {16, 32, 64}) {
            std::vector<int32_t> hIdsB(Mb * kTopK);
            std::vector<float> hWB(Mb * kTopK, 0.3f);
            for (int k = 0; k < kTopK; ++k) {
                hIdsB[k] = k % test_E;
                hWB[k] = 0.25f + 0.05f * k;
                hIds[k] = hIdsB[k];
                hW[k] = hWB[k];
            }
            for (int i = kTopK; i < Mb * kTopK; ++i) hIdsB[i] = exp_d(rng);
            CHECK_CUDA(cudaMemcpy(sc.topk_ids, hIdsB.data(), hIdsB.size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(sc.topk_weights, hWB.data(), hWB.size() * 4, cudaMemcpyHostToDevice));
            moe_nvfp4_forward(dLat, sc.topk_weights, sc.topk_ids, mw, sc, dOut, Mb, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(hOut.data(), dOut, kMoeLatentSize * 2, cudaMemcpyDeviceToHost));
            float berr = 0.0f;
            for (int d = 0; d < 16; ++d) {
                double ref = cpu_moe_ref(0, d);
                berr = std::max(berr, std::fabs(__half2float(hOut[d]) - float(ref)));
            }
            float bms = bench_ms(stream, 10, 50, [&] {
                moe_nvfp4_forward(dLat, sc.topk_weights, sc.topk_ids, mw, sc, dOut, Mb, stream);
            });
            std::printf("[PASS] NVFP4 MoE Batched M=%2d (TP8, K-Quadpair TILE_M=8): max_err=%.5f | %.1f us/layer (x42 = %.2f ms)!\n",
                        Mb, berr, bms * 1e3, bms * 42.0);
            if (berr > 0.05f) std::abort();
        }

        // Verify & Benchmark Prefill T=1024!
        const int T_pf = 1024;
        std::vector<int32_t> hIdsPf(T_pf * kTopK);
        std::vector<float> hWPf(T_pf * kTopK, 0.3f);
        // Put token 0 with exact same routing as hIds[0..9] to cross-check prefill vs decode!
        for (int k = 0; k < kTopK; ++k) {
            hIdsPf[k] = k % test_E;
            hWPf[k] = 0.25f + 0.05f * k;
            hIds[k] = hIdsPf[k];
            hW[k] = hWPf[k];
        }
        for (int i = kTopK; i < T_pf * kTopK; ++i) hIdsPf[i] = exp_d(rng);
        CHECK_CUDA(cudaMemcpy(sc.topk_ids, hIdsPf.data(), hIdsPf.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(sc.topk_weights, hWPf.data(), hWPf.size() * 4, cudaMemcpyHostToDevice));

        moe_nvfp4_forward(dLat, sc.topk_weights, sc.topk_ids, mw, sc, dOut, T_pf, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(hOut.data(), dOut, kMoeLatentSize * 2, cudaMemcpyDeviceToHost));
        float max_pf_err = 0.0f;
        for (int d = 0; d < 16; ++d) {
            double ref = cpu_moe_ref(0, d);
            float got = __half2float(hOut[d]);
            max_pf_err = std::max(max_pf_err, std::fabs(got - float(ref)));
        }
        float ms_pf = bench_ms(stream, 5, 30, [&] {
            moe_nvfp4_forward(dLat, sc.topk_weights, sc.topk_ids, mw, sc, dOut, T_pf, stream);
        });
        // FLOPs: 1024 * 10 * (2 * 2048 * 512 + 2 * 256 * 2048) = 10240 * 3.1457M = 32.21 GFLOP
        double tflops = (double(T_pf) * kTopK * 2.0 * (2048.0 * 512.0 + 256.0 * 2048.0) / 1e12) / (ms_pf / 1e3);
        std::printf("[PASS] NVFP4 MoE Prefill T=1024 (TP8, 512 experts): max_err=%.5f | %.2f ms/layer | %.1f TFLOPS/GPU!\n",
                    max_pf_err, ms_pf, tflops);
        if (max_pf_err > 0.05f) std::abort();

        arena.destroy();
    }

    // ------------------------------------------------------------------------
    // TEST 3: HCA Dual-Bank Attention (Decode Split-K vs Prefill Grouped-32 vs CPU Ref!)
    // ------------------------------------------------------------------------
    {
        GpuArena arena;
        arena.init(256ULL * 1024 * 1024);
        HcaScratch sc = alloc_hca_scratch(arena);
        HcaLayerKvCache kv{};
        kv.swa_ring = arena.alloc<__half>(size_t(kHcaSwaRingSlots) * 512);
        kv.comp_kv  = arena.alloc<__half>(2048ULL * 512);
        kv.comp_ring = arena.alloc<float>(size_t(kHcaCompRingSlots) * 1024);

        const int L = 300; // tests BOTH SWA=128 AND c128 (2 blocks)!
        std::vector<__half> hSwa(size_t(kHcaSwaRingSlots) * 512);
        std::vector<__half> hComp(2048ULL * 512);
        for (auto& v : hSwa) v = __float2half_rn(dist(rng) * 0.5f);
        for (auto& v : hComp) v = __float2half_rn(dist(rng) * 0.5f);
        CHECK_CUDA(cudaMemcpy(kv.swa_ring, hSwa.data(), hSwa.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(kv.comp_kv, hComp.data(), hComp.size() * 2, cudaMemcpyHostToDevice));

        float hSink[8] = {0.2f, -0.5f, 1.1f, -0.3f, 0.7f, 0.0f, -1.2f, 0.4f};
        float* dSink = arena.alloc<float>(8);
        CHECK_CUDA(cudaMemcpy(dSink, hSink, 32, cudaMemcpyHostToDevice));

        const int T = 64;
        std::vector<__half> hQ(T * 8 * 512);
        std::vector<int32_t> hPos(T);
        for (auto& v : hQ) v = __float2half_rn(dist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) hPos[t] = L + t;
        __half* dQ = arena.alloc<__half>(T * 8 * 512);
        __half* dO_pf = arena.alloc<__half>(T * 8 * 512);
        __half* dO_dec = arena.alloc<__half>(T * 8 * 512);
        int32_t* dPos = arena.alloc<int32_t>(T);
        CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dPos, hPos.data(), T * 4, cudaMemcpyHostToDevice));

        // Run Grouped-32 Prefill (T=64) AND Split-K Decode (T=8 slice) and cross-check vs CPU!
        hca_attention_forward(dQ, kv, dSink, dPos, T, L, dO_pf, sc, cublas, stream);
        hca_attention_forward(dQ, kv, dSink, dPos, 8, -1, dO_dec, sc, cublas, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<__half> hOpf(8 * 8 * 512), hOdec(8 * 8 * 512);
        CHECK_CUDA(cudaMemcpy(hOpf.data(), dO_pf, hOpf.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hOdec.data(), dO_dec, hOdec.size() * 2, cudaMemcpyDeviceToHost));

        float max_diff = 0.0f;
        for (size_t i = 0; i < hOpf.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(__half2float(hOpf[i]) - __half2float(hOdec[i])));
        }
        // Also check token 0 head 0 vs exact CPU FP64!
        float max_cpu_err = 0.0f;
        {
            int pos = hPos[0], seq = pos + 1;
            int n_swa = std::min(seq, kSwaWindow);
            int swa_start = seq - n_swa;
            int n_comp = seq / 128;
            std::vector<double> scs;
            std::vector<const __half*> ptrs;
            for (int i = 0; i < n_swa; ++i) {
                const __half* kp = &hSwa[((swa_start + i) & (kHcaSwaRingSlots - 1)) * 512];
                double dot = 0.0;
                for (int d = 0; d < 512; ++d) dot += double(__half2float(hQ[d])) * __half2float(kp[d]);
                scs.push_back(dot * kHcaSoftmaxScale);
                ptrs.push_back(kp);
            }
            for (int b = 0; b < n_comp; ++b) {
                const __half* kp = &hComp[b * 512];
                double dot = 0.0;
                for (int d = 0; d < 512; ++d) dot += double(__half2float(hQ[d])) * __half2float(kp[d]);
                scs.push_back(dot * kHcaSoftmaxScale);
                ptrs.push_back(kp);
            }
            double mx = hSink[0];
            for (double s : scs) mx = std::max(mx, s);
            double den = std::exp(hSink[0] - mx);
            std::vector<double> out(512, 0.0);
            for (size_t j = 0; j < scs.size(); ++j) {
                double p = std::exp(scs[j] - mx);
                den += p;
                for (int d = 0; d < 512; ++d) out[d] += p * __half2float(ptrs[j][d]);
            }
            for (int d = 0; d < 512; ++d) {
                max_cpu_err = std::max(max_cpu_err, std::fabs(__half2float(hOdec[d]) - float(out[d] / den)));
            }
        }

        // Benchmark Decode M=8 @ 262K context (2048 c128 + 128 SWA = 2176 keys)!
        for (int t = 0; t < 8; ++t) hPos[t] = 262130 + t;
        CHECK_CUDA(cudaMemcpy(dPos, hPos.data(), 32, cudaMemcpyHostToDevice));
        float ms_hca_dec = bench_ms(stream, 10, 100, [&] {
            hca_attention_forward(dQ, kv, dSink, dPos, 8, -1, dO_dec, sc, cublas, stream);
        });
        std::printf("[PASS] HCA Attn: pf_vs_dec=%.5f | cpu_err=%.5f | Decode M=8 @262K: %.2f us/layer!\n",
                    max_diff, max_cpu_err, ms_hca_dec * 1e3);
        if (max_diff > 0.01f || max_cpu_err > 0.01f) std::abort();
        arena.destroy();
    }

    // ------------------------------------------------------------------------
    // TEST 4: MLA Sparse Attention (Decode M=8 @ 2176 selected keys + Prefill T=1024)
    // ------------------------------------------------------------------------
    {
        GpuArena arena;
        arena.init(512ULL * 1024 * 1024);
        MlaScratch sc = alloc_mla_scratch(arena, 1024, 16384);
        MlaLayerKvCache kv{};
        kv.kv_cache    = arena.alloc<__half>(16384ULL * 576);
        kv.idx_k_cache = arena.alloc<__half>(16384ULL * 128);

        std::vector<__half> hKv(4096ULL * 576);
        for (auto& v : hKv) v = __float2half_rn(dist(rng) * 0.5f);
        CHECK_CUDA(cudaMemcpy(kv.kv_cache, hKv.data(), hKv.size() * 2, cudaMemcpyHostToDevice));

        const int T = 8;
        std::vector<__half> hQ(T * 8 * 576);
        for (auto& v : hQ) v = __float2half_rn(dist(rng) * 0.5f);
        std::vector<int32_t> hSel(T * kMlaMaxSelected);
        std::vector<int32_t> hLen(T, kMlaMaxSelected);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < kMlaMaxSelected; ++i) hSel[t * kMlaMaxSelected + i] = (i * 13 + t) % 4096;
        }
        float hSink[8] = {0.5f, -0.2f, 0.8f, 0.1f, -0.4f, 0.3f, 0.0f, -0.9f};
        __half* dQ = arena.alloc<__half>(1024ULL * 8 * 576);
        __half* dO = arena.alloc<__half>(1024ULL * 8 * 512);
        float* dSink = arena.alloc<float>(8);
        CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(sc.sel_ids, hSel.data(), hSel.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(sc.sel_lens, hLen.data(), hLen.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dSink, hSink, 32, cudaMemcpyHostToDevice));

        mla_sparse_attention_forward(dQ, kv.kv_cache, sc.sel_ids, sc.sel_lens, dSink, dO, sc, T, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__half> hO(T * 8 * 512);
        CHECK_CUDA(cudaMemcpy(hO.data(), dO, hO.size() * 2, cudaMemcpyDeviceToHost));

        // CPU FP64 check on token 0, head 0
        double mx = hSink[0];
        std::vector<double> scs(kMlaMaxSelected);
        for (int i = 0; i < kMlaMaxSelected; ++i) {
            int slot = hSel[i];
            double dot = 0.0;
            for (int d = 0; d < 576; ++d) dot += double(__half2float(hQ[d])) * __half2float(hKv[slot * 576 + d]);
            scs[i] = dot * kMlaSoftmaxScale;
            mx = std::max(mx, scs[i]);
        }
        double den = std::exp(hSink[0] - mx);
        std::vector<double> out(512, 0.0);
        for (int i = 0; i < kMlaMaxSelected; ++i) {
            int slot = hSel[i];
            double p = std::exp(scs[i] - mx);
            den += p;
            for (int d = 0; d < 512; ++d) out[d] += p * __half2float(hKv[slot * 576 + d]);
        }
        float max_err = 0.0f;
        for (int d = 0; d < 512; ++d) {
            max_err = std::max(max_err, std::fabs(__half2float(hO[d]) - float(out[d] / den)));
        }

        float ms_mla_dec = bench_ms(stream, 10, 100, [&] {
            mla_sparse_attention_forward(dQ, kv.kv_cache, sc.sel_ids, sc.sel_lens, dSink, dO, sc, T, stream);
        });
        std::printf("[PASS] MLA Sparse Attn Decode M=8 (2176 keys): cpu_err=%.5f | %.2f us/layer!\n",
                    max_err, ms_mla_dec * 1e3);
        if (max_err > 0.01f) std::abort();
        arena.destroy();
    }

    // ------------------------------------------------------------------------
    // TEST 5: mHC Pre+Norm (Sinkhorn 20-iter, eps_outside_sqrt=true), mHC Post, & mHC Head
    // ------------------------------------------------------------------------
    {
        GpuArena arena;
        arena.init(64ULL * 1024 * 1024);
        const int T = 8;
        std::vector<__half> hRes(T * 4 * kHiddenSize);
        std::vector<float>  hFn(24 * 16384), hBase(24), hScale(3);
        std::vector<__half> hFn16(24 * 16384), hNormW(kHiddenSize);
        for (auto& v : hRes)   v = __float2half_rn(dist(rng) * 0.5f);
        for (size_t i = 0; i < hFn.size(); ++i) { hFn[i] = dist(rng) * 0.05f; hFn16[i] = __float2half_rn(hFn[i]); }
        for (int i = 0; i < 24; ++i) hBase[i] = dist(rng) * 0.2f;
        hScale = {0.1f, 0.15f, 0.2f};
        for (auto& v : hNormW) v = __float2half_rn(0.8f + 0.4f * dist(rng));

        HcWeights hc{};
        hc.fn = arena.alloc<float>(24 * 16384);
        hc.fn_fp16 = arena.alloc<__half>(24 * 16384);
        hc.base = arena.alloc<float>(24);
        hc.scale = arena.alloc<float>(3);
        __half* dRes = arena.alloc<__half>(T * 4 * kHiddenSize);
        __half* dNormW = arena.alloc<__half>(kHiddenSize);
        __half* dNormOut = arena.alloc<__half>(T * kHiddenSize);
        __half* dPostOut = arena.alloc<__half>(T * 4 * kHiddenSize);
        float* dPost = arena.alloc<float>(T * 4);
        float* dComb = arena.alloc<float>(T * 16);
        float* dMix = arena.alloc<float>(T * 24);
        float* dSq = arena.alloc<float>(T);
        float* dPart = arena.alloc<float>(T * 16 * 25);
        CHECK_CUDA(cudaMemcpy(hc.fn, hFn.data(), hFn.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(hc.fn_fp16, hFn16.data(), hFn16.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(hc.base, hBase.data(), 24 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(hc.scale, hScale.data(), 12, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dRes, hRes.data(), hRes.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dNormW, hNormW.data(), hNormW.size() * 2, cudaMemcpyHostToDevice));

        mhc_pre_and_norm(dRes, hc, dNormW, dNormOut, dPost, dComb, dMix, dSq, dPart, T, cublas, stream);
        mhc_post(dNormOut, dRes, dPost, dComb, dPostOut, T, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<__half> hNormOut(T * kHiddenSize), hPostOut(T * 4 * kHiddenSize);
        std::vector<float> hPost(T * 4), hComb(T * 16);
        CHECK_CUDA(cudaMemcpy(hNormOut.data(), dNormOut, hNormOut.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hPostOut.data(), dPostOut, hPostOut.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hPost.data(), dPost, hPost.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hComb.data(), dComb, hComb.size() * 4, cudaMemcpyDeviceToHost));

        // Exact CPU FP64 reference for token 0
        double sq = 0.0;
        for (int i = 0; i < 16384; ++i) { double v = __half2float(hRes[i]); sq += v * v; }
        double r = std::sqrt(sq / 16384.0) + kHcEps; // eps_outside_sqrt = true!
        double mix[24];
        for (int j = 0; j < 24; ++j) {
            double s = 0.0;
            for (int i = 0; i < 16384; ++i) s += double(__half2float(hRes[i])) * hFn[j * 16384 + i];
            mix[j] = s / r;
        }
        double pre[4], post[4], M[4][4];
        for (int i = 0; i < 4; ++i) {
            pre[i]  = 1.0 / (1.0 + std::exp(-(mix[i] * hScale[0] + hBase[i])));
            post[i] = 2.0 / (1.0 + std::exp(-(mix[4 + i] * hScale[1] + hBase[4 + i])));
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                M[i][j] = std::exp(mix[8 + i * 4 + j] * hScale[2] + hBase[8 + i * 4 + j]);
        for (int it = 0; it < kHcSinkhornIters; ++it) {
            for (int i = 0; i < 4; ++i) {
                double sr = M[i][0] + M[i][1] + M[i][2] + M[i][3] + kHcEps;
                for (int j = 0; j < 4; ++j) M[i][j] /= sr;
            }
            for (int j = 0; j < 4; ++j) {
                double sc = M[0][j] + M[1][j] + M[2][j] + M[3][j] + kHcEps;
                for (int i = 0; i < 4; ++i) M[i][j] /= sc;
            }
        }
        std::vector<double> x0(kHiddenSize, 0.0);
        double xsq = 0.0;
        for (int d = 0; d < kHiddenSize; ++d) {
            for (int s = 0; s < 4; ++s) x0[d] += pre[s] * __half2float(hRes[s * kHiddenSize + d]);
            xsq += x0[d] * x0[d];
        }
        double xinv = 1.0 / std::sqrt(xsq / kHiddenSize + kRmsNormEps);
        float max_mhc_err = 0.0f;
        for (int d = 0; d < kHiddenSize; ++d) {
            double ref_n = x0[d] * xinv * __half2float(hNormW[d]);
            max_mhc_err = std::max(max_mhc_err, std::fabs(__half2float(hNormOut[d]) - float(ref_n)));
        }
        for (int i = 0; i < 4; ++i) {
            max_mhc_err = std::max(max_mhc_err, std::fabs(hPost[i] - float(post[i])));
            for (int j = 0; j < 4; ++j)
                max_mhc_err = std::max(max_mhc_err, std::fabs(hComb[i * 4 + j] - float(M[i][j])));
        }
        // Check mHC post output
        for (int i = 0; i < 4; ++i) {
            for (int d = 0; d < 64; ++d) {
                double ref = post[i] * __half2float(hNormOut[d]);
                for (int j = 0; j < 4; ++j) ref += M[j][i] * __half2float(hRes[j * kHiddenSize + d]);
                max_mhc_err = std::max(max_mhc_err, std::fabs(__half2float(hPostOut[i * kHiddenSize + d]) - float(ref)));
            }
        }

        // Also check mhc_contract_head_and_norm!
        HcHeadWeights head{};
        head.fn = arena.alloc<float>(4 * 16384);
        head.base = arena.alloc<float>(4);
        head.scale = arena.alloc<float>(1);
        CHECK_CUDA(cudaMemcpy(head.fn, hFn.data(), 4 * 16384 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(head.base, hBase.data(), 4 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(head.scale, hScale.data(), 4, cudaMemcpyHostToDevice));
        mhc_contract_head_and_norm(dRes, head, dNormW, dNormOut, T, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(hNormOut.data(), dNormOut, kHiddenSize * 2, cudaMemcpyDeviceToHost));
        float max_head_err = 0.0f;
        for (int d = 0; d < kHiddenSize; ++d) {
            double ref_n = x0[d] * xinv * __half2float(hNormW[d]); // same pre[0..3] as first 4 rows of hc!
            max_head_err = std::max(max_head_err, std::fabs(__half2float(hNormOut[d]) - float(ref_n)));
        }

        float ms_mhc = bench_ms(stream, 10, 100, [&] {
            mhc_pre_and_norm(dRes, hc, dNormW, dNormOut, dPost, dComb, dMix, dSq, dPart, T, cublas, stream);
            mhc_post(dNormOut, dRes, dPost, dComb, dPostOut, T, stream);
        });
        std::printf("[PASS] mHC Pre+Post+Head (M=8): mhc_err=%.5f | head_err=%.5f | %.2f us!\n",
                    max_mhc_err, max_head_err, ms_mhc * 1e3);
        if (max_mhc_err > 0.01f || max_head_err > 0.01f) std::abort();
        arena.destroy();
    }

    // ------------------------------------------------------------------------
    // TEST 6: Multi-Router Top-10 + HCA c128 Compressor + DSpark Draft Attention
    // ------------------------------------------------------------------------
    {
        GpuArena arena;
        arena.init(64ULL * 1024 * 1024);

        // 6a. Multi-Router Top-10
        const int T = 8;
        std::vector<float> hLog(T * 1024), hBias(512), hScale(512);
        for (auto& v : hLog) v = dist(rng) * 4.0f;
        for (auto& v : hBias) v = dist(rng) * 0.5f;
        for (auto& v : hScale) v = 0.8f + 0.4f * dist(rng);
        float* dLog = arena.alloc<float>(T * 1024);
        float* dBias = arena.alloc<float>(512);
        float* dScale = arena.alloc<float>(512);
        float* dTw = arena.alloc<float>(T * kTopK);
        int32_t* dTi = arena.alloc<int32_t>(T * kTopK);
        CHECK_CUDA(cudaMemcpy(dLog, hLog.data(), hLog.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dBias, hBias.data(), 512 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dScale, hScale.data(), 512 * 4, cudaMemcpyHostToDevice));
        multi_router_topk(dLog, dBias, dScale, dTw, dTi, T, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> hTw(T * kTopK);
        std::vector<int32_t> hTi(T * kTopK);
        CHECK_CUDA(cudaMemcpy(hTw.data(), dTw, hTw.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hTi.data(), dTi, hTi.size() * 4, cudaMemcpyDeviceToHost));

        float max_r_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> sc(512);
            std::vector<float> raw(512);
            for (int e = 0; e < 512; ++e) {
                float s = 1.0f / (1.0f + std::exp(-hLog[t * 1024 + e]))
                        + 1.0f / (1.0f + std::exp(-hLog[t * 1024 + 512 + e]));
                raw[e] = s;
                sc[e] = {s + hBias[e], -e};
            }
            std::sort(sc.begin(), sc.end(), std::greater<>());
            float den = 0.0f;
            for (int k = 0; k < kTopK; ++k) den += raw[-sc[k].second];
            for (int k = 0; k < kTopK; ++k) {
                int eid = -sc[k].second;
                if (hTi[t * kTopK + k] != eid) { std::printf("Router ID mismatch!\n"); std::abort(); }
                float ref_w = (raw[eid] / den) * hScale[eid];
                max_r_err = std::max(max_r_err, std::fabs(hTw[t * kTopK + k] - ref_w));
            }
        }

        // 6b. HCA c128 Compressor exact check across T=384 (3 full blocks, tests ring wrap + non-zero RoPE!)
        HcaLayerKvCache kv{};
        kv.swa_ring = arena.alloc<__half>(kHcaSwaRingSlots * 512);
        kv.comp_kv  = arena.alloc<__half>(16 * 512);
        kv.comp_ring = arena.alloc<float>(kHcaCompRingSlots * 1024);
        const int T_c = 384;
        std::vector<float> hKvScore(T_c * 1024), hApe(128 * 512), hCNorm(512), hRope(512 * 64);
        for (auto& v : hKvScore) v = dist(rng);
        for (auto& v : hApe) v = dist(rng) * 0.2f;
        for (auto& v : hCNorm) v = 0.8f + 0.3f * dist(rng);
        for (int p = 0; p < 512; ++p)
            for (int j = 0; j < 32; ++j) {
                double th = p * std::pow(160000.0, -2.0 * j / 64.0);
                hRope[p * 64 + j * 2 + 0] = float(std::cos(th));
                hRope[p * 64 + j * 2 + 1] = float(std::sin(th));
            }
        std::vector<int32_t> hPosC(T_c);
        for (int i = 0; i < T_c; ++i) hPosC[i] = i;
        float* dKvScore = arena.alloc<float>(T_c * 1024);
        float* dApe = arena.alloc<float>(128 * 512);
        float* dCNorm = arena.alloc<float>(512);
        float* dRope = arena.alloc<float>(512 * 64);
        int32_t* dPosC = arena.alloc<int32_t>(T_c);
        CHECK_CUDA(cudaMemcpy(dKvScore, hKvScore.data(), hKvScore.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dApe, hApe.data(), hApe.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dCNorm, hCNorm.data(), 512 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dRope, hRope.data(), hRope.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dPosC, hPosC.data(), T_c * 4, cudaMemcpyHostToDevice));
        hca_c128_compress_and_store(dKvScore, dApe, dCNorm, dRope, dPosC, kv, T_c, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__half> hCompOut(3 * 512);
        CHECK_CUDA(cudaMemcpy(hCompOut.data(), kv.comp_kv, 3 * 512 * 2, cudaMemcpyDeviceToHost));

        // Exact CPU FP64 c128 reference across ALL 3 blocks (RoPE pos = 0, 128, 256)
        float max_c128_err = 0.0f;
        for (int blk = 0; blk < 3; ++blk) {
            int b_off = blk * 128;
            std::vector<double> pooled(512, 0.0);
            for (int d = 0; d < 512; ++d) {
                double mx = -1e30;
                for (int t = 0; t < 128; ++t) mx = std::max(mx, double(hKvScore[(b_off + t) * 1024 + 512 + d] + hApe[t * 512 + d]));
                double num = 0.0, den = 0.0;
                for (int t = 0; t < 128; ++t) {
                    double w = std::exp(double(hKvScore[(b_off + t) * 1024 + 512 + d] + hApe[t * 512 + d]) - mx);
                    num += w * hKvScore[(b_off + t) * 1024 + d];
                    den += w;
                }
                pooled[d] = num / den;
            }
            double csq = 0.0;
            for (int d = 0; d < 512; ++d) csq += pooled[d] * pooled[d];
            double cinv = 1.0 / std::sqrt(csq / 512.0 + kRmsNormEps);
            for (int d = 0; d < 512; ++d) pooled[d] = pooled[d] * cinv * hCNorm[d];
            // Apply interleaved RoPE at pos = b_off on last 64 dims [448..511]
            for (int j = 0; j < 32; ++j) {
                double c = hRope[b_off * 64 + j * 2 + 0], s = hRope[b_off * 64 + j * 2 + 1];
                double x0 = pooled[448 + j * 2], x1 = pooled[448 + j * 2 + 1];
                pooled[448 + j * 2 + 0] = x0 * c - x1 * s;
                pooled[448 + j * 2 + 1] = x0 * s + x1 * c;
            }
            for (int d = 0; d < 512; ++d) {
                max_c128_err = std::max(max_c128_err, std::fabs(__half2float(hCompOut[blk * 512 + d]) - float(pooled[d])));
            }
        }

        // 6c. DSpark Draft Attention (M=7 bidirectional + ctx_len=100 committed SWA)
        DraftLayerKvCache dkv{};
        dkv.swa_ring = arena.alloc<__half>(kDraftSwaRingSlots * 512);
        std::vector<__half> hDSwa(kDraftSwaRingSlots * 512), hDQ(7 * 8 * 512), hDBkv(7 * 512);
        for (auto& v : hDSwa) v = __float2half_rn(dist(rng) * 0.4f);
        for (auto& v : hDQ)   v = __float2half_rn(dist(rng) * 0.4f);
        for (auto& v : hDBkv) v = __float2half_rn(dist(rng) * 0.4f);
        float hDSink[8] = {0.1f, -0.3f, 0.5f, 0.2f, -0.1f, 0.0f, 0.4f, -0.2f};
        int32_t hCtxLen = 100;
        __half* dDQ = arena.alloc<__half>(7 * 8 * 512);
        __half* dDBkv = arena.alloc<__half>(7 * 512);
        __half* dDO = arena.alloc<__half>(7 * 8 * 512);
        float* dDSink = arena.alloc<float>(8);
        int32_t* dCtxLen = arena.alloc<int32_t>(1);
        CHECK_CUDA(cudaMemcpy(dkv.swa_ring, hDSwa.data(), hDSwa.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dDQ, hDQ.data(), hDQ.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dDBkv, hDBkv.data(), hDBkv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dDSink, hDSink, 32, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dCtxLen, &hCtxLen, 4, cudaMemcpyHostToDevice));
        dspark_draft_attention_forward(dDQ, dkv, dDBkv, dDSink, dCtxLen, 7, dDO, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__half> hDO(7 * 8 * 512);
        CHECK_CUDA(cudaMemcpy(hDO.data(), dDO, hDO.size() * 2, cudaMemcpyDeviceToHost));
        // CPU check query 3, head 0 (attends to ctx[0..99] + ALL 7 block_kv[0..6]!)
        std::vector<double> ds(107);
        double dmx = hDSink[0];
        for (int j = 0; j < 107; ++j) {
            const __half* kp = (j < 100) ? &hDSwa[j * 512] : &hDBkv[(j - 100) * 512];
            double dot = 0.0;
            for (int d = 0; d < 512; ++d) dot += double(__half2float(hDQ[(3 * 8 + 0) * 512 + d])) * __half2float(kp[d]);
            ds[j] = dot * kHcaSoftmaxScale;
            dmx = std::max(dmx, ds[j]);
        }
        double dden = std::exp(hDSink[0] - dmx);
        std::vector<double> dout(512, 0.0);
        for (int j = 0; j < 107; ++j) {
            const __half* kp = (j < 100) ? &hDSwa[j * 512] : &hDBkv[(j - 100) * 512];
            double p = std::exp(ds[j] - dmx);
            dden += p;
            for (int d = 0; d < 512; ++d) dout[d] += p * __half2float(kp[d]);
        }
        float max_draft_err = 0.0f;
        for (int d = 0; d < 512; ++d)
            max_draft_err = std::max(max_draft_err, std::fabs(__half2float(hDO[(3 * 8 + 0) * 512 + d]) - float(dout[d] / dden)));

        std::printf("[PASS] MultiRouter=%.6f | HCA c128=%.5f | DSpark DraftAttn=%.5f!\n",
                    max_r_err, max_c128_err, max_draft_err);
        if (max_r_err > 1e-4f || max_c128_err > 0.01f || max_draft_err > 0.01f) std::abort();
        arena.destroy();
    }

    // ------------------------------------------------------------------------
    // TEST 7: Batched mHC & Skinny GEMM Scaling Probe + Paged HCA Correctness
    // ------------------------------------------------------------------------
    {
        GpuArena arena;
        arena.init(192ULL * 1024 * 1024);

        // 7a. mHC post+pre_norm correctness (T=16 64-CTA & T=32 cuBLAS vs T=8 reference) + timing at T=8, 16, 32, 64!
        HcWeights hc{};
        hc.fn      = arena.alloc<float>(24 * 16384);
        hc.fn_fp16 = arena.alloc<__half>(24 * 16384);
        hc.base    = arena.alloc<float>(24);
        hc.scale   = arena.alloc<float>(3);
        __half* dX       = arena.alloc<__half>(64 * 4096);
        __half* dResIn   = arena.alloc<__half>(64 * 16384);
        __half* dResOut1 = arena.alloc<__half>(64 * 16384);
        __half* dResOut2 = arena.alloc<__half>(64 * 16384);
        __half* dNormW   = arena.alloc<__half>(4096);
        __half* dNormO1  = arena.alloc<__half>(64 * 4096);
        __half* dNormO2  = arena.alloc<__half>(64 * 4096);
        float*  dPost1   = arena.alloc<float>(64 * 4);
        float*  dComb1   = arena.alloc<float>(64 * 16);
        float*  dPost2   = arena.alloc<float>(64 * 4);
        float*  dComb2   = arena.alloc<float>(64 * 16);
        float*  dPart64  = arena.alloc<float>(64 * 64 * 25);
        float*  dMix     = arena.alloc<float>(64 * 24);
        float*  dSq      = arena.alloc<float>(64);

        std::vector<__half> hX(64 * 4096), hRes(64 * 16384), hFn16(24 * 16384), hNW(4096);
        std::vector<float> hPost(64 * 4), hComb(64 * 16), hBase(24), hScale = {0.1f, 0.1f, 0.1f};
        for (auto& v : hX)    v = __float2half_rn(dist(rng) * 0.3f);
        for (auto& v : hRes)  v = __float2half_rn(dist(rng) * 0.3f);
        for (auto& v : hFn16) v = __float2half_rn(dist(rng) * 0.05f);
        for (auto& v : hNW)   v = __float2half_rn(0.8f + 0.3f * dist(rng));
        for (auto& v : hPost) v = 0.5f + 0.2f * dist(rng);
        for (auto& v : hComb) v = 0.25f + 0.05f * dist(rng);
        for (auto& v : hBase) v = dist(rng) * 0.1f;
        CHECK_CUDA(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dResIn, hRes.data(), hRes.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(hc.fn_fp16, hFn16.data(), hFn16.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dNormW, hNW.data(), hNW.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(hc.base, hBase.data(), 24 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(hc.scale, hScale.data(), 3 * 4, cudaMemcpyHostToDevice));

        // Compare T=16 (64-CTA batched) vs two T=8 reference runs, and T=32 (cuBLAS) vs four T=8 runs!
        for (int T_chk : {16, 32}) {
            CHECK_CUDA(cudaMemcpy(dPost1, hPost.data(), T_chk * 4 * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dComb1, hComb.data(), T_chk * 16 * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dPost2, hPost.data(), T_chk * 4 * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dComb2, hComb.data(), T_chk * 16 * 4, cudaMemcpyHostToDevice));
            mhc_post_and_pre_norm(dX, dResIn, dResOut1, dPost1, dComb1, hc, dNormW,
                                  dNormO1, dPart64, nullptr, 0, T_chk, true, stream, dMix, dSq, cublas);
            for (int off = 0; off < T_chk; off += 8) {
                mhc_post_and_pre_norm(dX + off * 4096, dResIn + off * 16384, dResOut2 + off * 16384,
                                      dPost2 + off * 4, dComb2 + off * 16, hc, dNormW,
                                      dNormO2 + off * 4096, dPart64, nullptr, 0, 8, true, stream, dMix, dSq, cublas);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<__half> o1(T_chk * 4096), o2(T_chk * 4096);
            CHECK_CUDA(cudaMemcpy(o1.data(), dNormO1, o1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o2.data(), dNormO2, o2.size() * 2, cudaMemcpyDeviceToHost));
            float merr = 0.0f;
            for (size_t i = 0; i < o1.size(); ++i) merr = std::max(merr, std::fabs(__half2float(o1[i]) - __half2float(o2[i])));
            std::printf("[PASS] mhc_post_and_pre_norm T=%2d parity vs T=8 ref: max_err=%.6f\n", T_chk, merr);
            if (merr > 0.01f) std::abort();
        }

        for (int T : {8, 16, 32, 64}) {
            float us = bench_ms(stream, 10, 80, [&] {
                mhc_post_and_pre_norm(dX, dResIn, dResOut1, dPost1, dComb1, hc, dNormW,
                                      dNormO1, dPart64, nullptr, 0, T, true, stream, dMix, dSq, cublas);
            }) * 1e3f;
            std::printf("[PROBE] mhc_post_and_pre_norm T=%2d: %6.2f us (x86 = %5.2f ms)\n", T, us, us * 86e-3f);
        }

        // 7b. Skinny FP16 linear shapes used in ERNIE 5.5 decode (sum weighted by layer count!)
        __half* dW = arena.alloc<__half>(5120ULL * 4096);
        __half* dA = arena.alloc<__half>(64ULL * 4096);
        __half* dY = arena.alloc<__half>(64ULL * 5120);
        struct Shape { const char* name; int N; int K; int mult; };
        Shape shapes[] = {
            {"fc1_local  (512x4096)",   512, 4096, 42},
            {"sh_gu     (1024x4096)",  1024, 4096, 42},
            {"gate_w    (1024x4096)",  1024, 4096, 42},
            {"wo_a      (1024x4096)",  1024, 4096, 37},
            {"comp_wkv  (1024x4096)",  1024, 4096, 37},
            {"wqkv_a    (1536x4096)",  1536, 4096, 37},
            {"wq_b      (4096x1024)",  4096, 1024, 37},
            {"wo_b      (4096x1024)",  4096, 1024, 37},
            {"sh_w2+fc2 (4096x 512)",  4096,  512, 84},
        };
        for (int M : {8, 16, 32, 64}) {
            float tot_ms = 0.0f;
            for (const auto& s : shapes) {
                float us = bench_ms(stream, 5, 40, [&] {
                    linear_fp16_out_fp16(dA, dW, dY, M, s.N, s.K, cublas, stream, false);
                }) * 1e3f;
                tot_ms += us * s.mult * 1e-3f;
            }
            std::printf("[PROBE] All ~395 skinny FP16 GEMMs M=%2d: total = %5.2f ms/step!\n", M, tot_ms);
        }

        // 7c. Paged HCA Attention vs Flat HCA Reference (shuffled physical pages across 2 slots!)
        const int S_len = 540; // 4 compressed blocks + 28 tail tokens
        HcaLayerKvCache flat_kv{};
        flat_kv.swa_ring = arena.alloc<__half>(kHcaSwaRingSlots * 512);
        flat_kv.comp_kv  = arena.alloc<__half>(16 * 512);
        HcaPagedKv paged_kv{};
        paged_kv.swa_ring   = arena.alloc<__half>(4ULL * kSlotHcaSwaRingSlots * 512);
        paged_kv.comp_kv    = arena.alloc<__half>(16 * 512);
        int32_t* dPt = arena.alloc<int32_t>(4 * 8);
        paged_kv.page_table = dPt;
        paged_kv.pt_stride  = 8;

        std::vector<__half> hSwa(kSlotHcaSwaRingSlots * 512), hComp(4 * 512), hQ(2 * 8 * 512);
        for (auto& v : hSwa)  v = __float2half_rn(dist(rng) * 0.4f);
        for (auto& v : hComp) v = __float2half_rn(dist(rng) * 0.4f);
        for (auto& v : hQ)    v = __float2half_rn(dist(rng) * 0.4f);
        float hSink[8] = {0.2f, -0.1f, 0.3f, 0.0f, -0.2f, 0.4f, 0.1f, -0.3f};

        // Put flat KV cleanly (replicated mod 256 across 2048-slot flat ring), and put slot 2's 4 compressed blocks into SHUFFLED physical pages {9, 3, 12, 5}!
        std::vector<__half> hFlatSwa(kHcaSwaRingSlots * 512);
        for (int p = 0; p < kHcaSwaRingSlots; ++p) {
            std::memcpy(hFlatSwa.data() + static_cast<size_t>(p) * 512,
                        hSwa.data() + static_cast<size_t>(p & (kSlotHcaSwaRingSlots - 1)) * 512,
                        512 * sizeof(__half));
        }
        CHECK_CUDA(cudaMemcpy(flat_kv.swa_ring, hFlatSwa.data(), kHcaSwaRingSlots * 512 * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(flat_kv.comp_kv, hComp.data(), 4 * 512 * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(paged_kv.swa_ring + 2ULL * kSlotHcaSwaRingSlots * 512,
                              hSwa.data(), kSlotHcaSwaRingSlots * 512 * 2, cudaMemcpyHostToDevice));
        int32_t phys[4] = {9, 3, 12, 5};
        std::vector<int32_t> hPt(4 * 8, 0);
        for (int b = 0; b < 4; ++b) {
            hPt[2 * 8 + b] = phys[b];
            CHECK_CUDA(cudaMemcpy(paged_kv.comp_kv + static_cast<size_t>(phys[b]) * 512,
                                  hComp.data() + b * 512, 512 * 2, cudaMemcpyHostToDevice));
        }
        CHECK_CUDA(cudaMemcpy(dPt, hPt.data(), hPt.size() * 4, cudaMemcpyHostToDevice));

        __half* dQ = arena.alloc<__half>(2 * 8 * 512);
        __half* dO_flat = arena.alloc<__half>(2 * 8 * 512);
        __half* dO_paged = arena.alloc<__half>(2 * 8 * 512);
        float* dSink = arena.alloc<float>(8);
        int32_t* dPos = arena.alloc<int32_t>(2);
        int32_t* dSlt = arena.alloc<int32_t>(2);
        int32_t hPos[2] = {S_len - 1, S_len - 1};
        int32_t hSlt[2] = {2, -1}; // row 0 valid slot 2, row 1 padded dummy slot -1!
        CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dSink, hSink, 32, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dPos, hPos, 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dSlt, hSlt, 8, cudaMemcpyHostToDevice));

        HcaScratch hsc = alloc_hca_scratch(arena);
        hca_attention_forward(dQ, flat_kv, dSink, dPos, 1, -1, dO_flat, hsc, cublas, stream);
        hca_attention_forward_paged(dQ, paged_kv, dSink, dSlt, dPos, 2, nullptr, 0, dO_paged, hsc, cublas, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__half> hOf(8 * 512), hOp(2 * 8 * 512);
        CHECK_CUDA(cudaMemcpy(hOf.data(), dO_flat, 8 * 512 * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hOp.data(), dO_paged, 2 * 8 * 512 * 2, cudaMemcpyDeviceToHost));
        float max_pg_err = 0.0f;
        for (int i = 0; i < 8 * 512; ++i) {
            max_pg_err = std::max(max_pg_err, std::fabs(__half2float(hOf[i]) - __half2float(hOp[i])));
        }
        std::printf("[PASS] Paged HCA vs Flat Reference (shuffled pages {9,3,12,5} + dummy slot=-1): max_err=%.6f!\n",
                    max_pg_err);
        if (max_pg_err > 1e-3f) std::abort();

        // 7d. Paged HCA Prefill Wrap-Safety Regression (Chunk 1: len=1024 > 256 ring; Chunk 2: len=540 @ pos0=1024 + tail!)
        {
            const int N1 = 1024, N2 = 540, Ntot = N1 + N2;
            const int n_blks = Ntot / 128; // 12 blocks
            std::vector<__half> hAllKv(static_cast<size_t>(Ntot) * 512);
            std::vector<__half> hAllQ(static_cast<size_t>(Ntot) * 8 * 512);
            std::vector<__half> hAllComp(static_cast<size_t>(n_blks) * 512);
            for (auto& v : hAllKv)   v = __float2half_rn(dist(rng) * 0.4f);
            for (auto& v : hAllQ)    v = __float2half_rn(dist(rng) * 0.4f);
            for (auto& v : hAllComp) v = __float2half_rn(dist(rng) * 0.4f);

            // Flat reference (2048-slot ring holds all 1564 tokens simultaneously with zero wrap!)
            CHECK_CUDA(cudaMemcpy(flat_kv.swa_ring, hAllKv.data(), static_cast<size_t>(Ntot) * 512 * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(flat_kv.comp_kv, hAllComp.data(), static_cast<size_t>(n_blks) * 512 * 2, cudaMemcpyHostToDevice));

            // Paged slot 1 with 12 shuffled physical pages in [0..15]
            int32_t pt1[16] = {15, 2, 11, 4, 8, 1, 14, 6, 10, 3, 13, 0, 7, 5, 9, 12};
            std::vector<int32_t> hPt2(4 * 16, 0);
            for (int b = 0; b < n_blks; ++b) {
                hPt2[1 * 16 + b] = pt1[b];
                CHECK_CUDA(cudaMemcpy(paged_kv.comp_kv + static_cast<size_t>(pt1[b]) * 512,
                                      hAllComp.data() + static_cast<size_t>(b) * 512, 512 * 2, cudaMemcpyHostToDevice));
            }
            int32_t* dPt2 = arena.alloc<int32_t>(4 * 16);
            CHECK_CUDA(cudaMemcpy(dPt2, hPt2.data(), hPt2.size() * 4, cudaMemcpyHostToDevice));
            HcaPagedKv pkv2 = paged_kv;
            pkv2.page_table = dPt2;
            pkv2.pt_stride  = 16;
            CHECK_CUDA(cudaMemset(pkv2.swa_ring, 0, 4ULL * kSlotHcaSwaRingSlots * 512 * 2));

            __half* dQ1 = arena.alloc<__half>(static_cast<size_t>(N1) * 8 * 512);
            __half* dOf1 = arena.alloc<__half>(static_cast<size_t>(N1) * 8 * 512);
            __half* dOp1 = arena.alloc<__half>(static_cast<size_t>(N1) * 8 * 512);
            int32_t* dPos1 = arena.alloc<int32_t>(N1);
            int32_t* dSlt1 = arena.alloc<int32_t>(N1);

            auto check_chunk = [&](int pos0, int len) -> float {
                std::vector<int32_t> hp(len), hs(len, 1);
                for (int i = 0; i < len; ++i) hp[i] = pos0 + i;
                CHECK_CUDA(cudaMemcpy(dPos1, hp.data(), len * 4, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dSlt1, hs.data(), len * 4, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dQ1, hAllQ.data() + static_cast<size_t>(pos0) * 8 * 512,
                                      static_cast<size_t>(len) * 8 * 512 * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(hsc.prefill_kv, hAllKv.data() + static_cast<size_t>(pos0) * 512,
                                      static_cast<size_t>(len) * 512 * 2, cudaMemcpyHostToDevice));
                PrefillSeqSpan sp{1, 0, len, pos0};
                hca_attention_forward(dQ1, flat_kv, dSink, dPos1, len, pos0, dOf1, hsc, cublas, stream);
                hca_attention_forward_paged(dQ1, pkv2, dSink, dSlt1, dPos1, len, &sp, 1, dOp1, hsc, cublas, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<__half> hf(static_cast<size_t>(len) * 8 * 512), hp_out(static_cast<size_t>(len) * 8 * 512);
                CHECK_CUDA(cudaMemcpy(hf.data(), dOf1, hf.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hp_out.data(), dOp1, hp_out.size() * 2, cudaMemcpyDeviceToHost));
                float me = 0.0f;
                for (size_t i = 0; i < hf.size(); ++i) {
                    me = std::max(me, std::fabs(__half2float(hf[i]) - __half2float(hp_out[i])));
                }
                return me;
            };

            float err_c1 = check_chunk(0, N1);
            float err_c2 = check_chunk(N1, N2);
            // Also verify post-prefill slot_swa holds exact trailing 256 tokens [Ntot-256 .. Ntot-1]!
            std::vector<__half> hRingGot(kSlotHcaSwaRingSlots * 512);
            CHECK_CUDA(cudaMemcpy(hRingGot.data(), pkv2.swa_ring + 1ULL * kSlotHcaSwaRingSlots * 512,
                                  hRingGot.size() * 2, cudaMemcpyDeviceToHost));
            float err_ring = 0.0f;
            for (int p = Ntot - kSlotHcaSwaRingSlots; p < Ntot; ++p) {
                int ridx = p & (kSlotHcaSwaRingSlots - 1);
                for (int d = 0; d < 512; ++d) {
                    err_ring = std::max(err_ring, std::fabs(
                        __half2float(hRingGot[static_cast<size_t>(ridx) * 512 + d]) -
                        __half2float(hAllKv[static_cast<size_t>(p) * 512 + d])));
                }
            }
            std::printf("[PASS] Paged HCA Prefill Wrap-Safety (C1 len=1024: %.6f | C2 len=540+tail: %.6f | post-SWA: %.6f)!\n",
                        err_c1, err_c2, err_ring);
            if (err_c1 > 1e-3f || err_c2 > 1e-3f || err_ring > 0.0f) std::abort();
        }
        arena.destroy();
    }

    CHECK_CUBLAS(cublasDestroy(cublas));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("ALL VOLTA SM70 KERNEL TESTS PASSED!\n");
    return 0;
}
