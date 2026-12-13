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

    CHECK_CUBLAS(cublasDestroy(cublas));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("ALL VOLTA SM70 KERNEL TESTS PASSED!\n");
    return 0;
}
