#include "comm/collectives.cuh"
#include "common/cuda_utils.h"
#include "kernels/sampler_gpu.cuh"
#include "runtime/runtime.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace ernie55;

namespace {

__global__ void fill_half_kernel(__half* dst, size_t n, float val) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(val);
}

__global__ void fill_2d_pattern_kernel(__half* dst, int rows, int cols, int qrank) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t tot = static_cast<size_t>(rows) * cols;
    if (i < tot) {
        int r = static_cast<int>(i / cols);
        dst[i] = __float2half_rn(static_cast<float>(qrank * 10 + (r % 7)));
    }
}

__global__ void fill_vocab_logits_kernel(__half* dst, int rows, int local_vocab, int rank) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t tot = static_cast<size_t>(rows) * local_vocab;
    if (i < tot) {
        int r = static_cast<int>(i / local_vocab);
        int c = static_cast<int>(i % local_vocab);
        int g = rank * local_vocab + c;
        // Put unique winner for row r at global token (r * 29311 + 12345) % kVocabSize
        int target = (r * 29311 + 12345) % kVocabSize;
        dst[i] = __float2half_rn(g == target ? 42.5f : -1.0f + 0.0001f * (c & 255));
    }
}

__global__ void fill_int32_kernel(int32_t* dst, size_t n, int32_t rank) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = rank * 1000000 + static_cast<int32_t>(i & 65535);
}

} // namespace

int main() {
    DualQuadRuntime rt;
    rt.init(128ULL * 1024 * 1024);
    std::printf("DualQuadRuntime initialized on %d V100 GPUs!\n", kWorldSize);

    // 1. Test Quad AR4 small + large
    for (size_t bytes : {size_t(32768), size_t(65536), size_t(4 * 1024 * 1024), size_t(16 * 1024 * 1024)}) {
        size_t count = bytes / sizeof(__half);
        __half* bufs[kWorldSize];
        rt.run_all([&](int r) {
            rt.gpu(r).scratch.reset();
            bufs[r] = rt.gpu(r).scratch.alloc<__half>(count);
            fill_half_kernel<<<(count + 255) / 256, 256, 0, rt.gpu(r).compute_stream>>>(
                bufs[r], count, static_cast<float>(r + 1));
            quad_allreduce_fp16(rt, r, bufs[r], count, 0, rt.gpu(r).compute_stream);
            CHECK_CUDA(cudaStreamSynchronize(rt.gpu(r).compute_stream));
            std::vector<__half> h(std::min<size_t>(count, 1024));
            CHECK_CUDA(cudaMemcpy(h.data(), bufs[r], h.size() * 2, cudaMemcpyDeviceToHost));
            float expected = (r < 4) ? 10.0f : 26.0f; // 1+2+3+4=10, 5+6+7+8=26
            for (size_t i = 0; i < h.size(); ++i) {
                if (std::fabs(__half2float(h[i]) - expected) > 1e-2f) {
                    std::fprintf(stderr, "Quad AR4 FAIL rank=%d bytes=%zu got=%f exp=%f\n",
                                 r, bytes, __half2float(h[i]), expected);
                    std::abort();
                }
            }
        });
        // Benchmark
        constexpr int kIters = 100;
        auto t0 = std::chrono::high_resolution_clock::now();
        rt.run_all([&](int r) {
            for (int it = 0; it < kIters; ++it) {
                quad_allreduce_fp16(rt, r, bufs[r], count, it & 1, rt.gpu(r).compute_stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(rt.gpu(r).compute_stream));
        });
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
        double busbw = (bytes * 1.5 / 1e9) / (us / 1e6);
        std::printf("[PASS] Quad AR4 %8zu B: %7.2f us  (busbw = %6.2f GB/s)\n", bytes, us, busbw);
    }

    // 2. Test Quad 2D AllGather (fc1 [8, 512] -> [8, 2048] and [1024, 512] -> [1024, 2048])
    for (int rows : {8, 1024}) {
        int local_cols = 512;
        rt.run_all([&](int r) {
            rt.gpu(r).scratch.reset();
            __half* in = rt.gpu(r).scratch.alloc<__half>(static_cast<size_t>(rows) * local_cols);
            __half* out = rt.gpu(r).scratch.alloc<__half>(static_cast<size_t>(rows) * local_cols * 4);
            size_t n = static_cast<size_t>(rows) * local_cols;
            fill_2d_pattern_kernel<<<(n + 255) / 256, 256, 0, rt.gpu(r).compute_stream>>>(
                in, rows, local_cols, quad_local_rank(r));
            quad_allgather_2d_fp16(rt, r, in, out, rows, local_cols, 0, rt.gpu(r).compute_stream);
            CHECK_CUDA(cudaStreamSynchronize(rt.gpu(r).compute_stream));
            std::vector<__half> h(static_cast<size_t>(rows) * local_cols * 4);
            CHECK_CUDA(cudaMemcpy(h.data(), out, h.size() * 2, cudaMemcpyDeviceToHost));
            for (int row = 0; row < rows; row += std::max(1, rows / 16)) {
                for (int q = 0; q < 4; ++q) {
                    float exp = static_cast<float>(q * 10 + (row % 7));
                    float got = __half2float(h[static_cast<size_t>(row) * 2048 + q * 512 + 13]);
                    if (std::fabs(got - exp) > 1e-2f) {
                        std::fprintf(stderr, "Quad AG4 FAIL rows=%d r=%d row=%d q=%d got=%f exp=%f\n",
                                     rows, r, row, q, got, exp);
                        std::abort();
                    }
                }
            }
        });
        std::printf("[PASS] Quad 2D AG4 rows=%d [rows, 512] -> [rows, 2048]\n", rows);
    }

    // 3. Test Dual-Quad AR8 small + large + 2-microbatch ping-pong!
    for (size_t bytes : {size_t(32768), size_t(65536), size_t(131072), size_t(8 * 1024 * 1024), size_t(16 * 1024 * 1024)}) {
        size_t count = bytes / sizeof(__half);
        __half* bufs[kWorldSize];
        rt.run_all([&](int r) {
            rt.gpu(r).scratch.reset();
            bufs[r] = rt.gpu(r).scratch.alloc<__half>(count);
            fill_half_kernel<<<(count + 255) / 256, 256, 0, rt.gpu(r).compute_stream>>>(
                bufs[r], count, static_cast<float>(r + 1));
            dual_quad_allreduce_fp16(rt, r, bufs[r], count, 0);
            CHECK_CUDA(cudaStreamSynchronize(rt.gpu(r).compute_stream));
            std::vector<__half> h(std::min<size_t>(count, 1024));
            CHECK_CUDA(cudaMemcpy(h.data(), bufs[r], h.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h.size(); ++i) {
                if (std::fabs(__half2float(h[i]) - 36.0f) > 1e-2f) {
                    std::fprintf(stderr, "Dual-Quad AR8 FAIL rank=%d bytes=%zu got=%f exp=36.0\n",
                                 r, bytes, __half2float(h[i]));
                    std::abort();
                }
            }
        });
        constexpr int kIters = 100;
        auto t0 = std::chrono::high_resolution_clock::now();
        rt.run_all([&](int r) {
            for (int it = 0; it < kIters; ++it) {
                dual_quad_allreduce_fp16(rt, r, bufs[r], count, it & 1);
            }
            CHECK_CUDA(cudaStreamSynchronize(rt.gpu(r).compute_stream));
        });
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
        std::printf("[PASS] Dual-Quad AR8 %8zu B: %7.2f us\n", bytes, us);
    }

    // 4. Test CUDA Graph capture & 1000x replay of interleaved AR4 + AG4 + AR8 + Vocab Argmax!
    {
        __half* ar_buf[kWorldSize];
        __half* ag_in[kWorldSize];
        __half* ag_out[kWorldSize];
        __half* logits[kWorldSize];
        int32_t* argmax_out[kWorldSize];
        cudaGraphExec_t execs[kWorldSize];

        rt.run_all([&](int r) {
            auto& g = rt.gpu(r);
            g.scratch.reset();
            ar_buf[r] = g.scratch.alloc<__half>(32768); // 64 KB
            ag_in[r]  = g.scratch.alloc<__half>(8 * 512);
            ag_out[r] = g.scratch.alloc<__half>(8 * 2048);
            logits[r] = g.scratch.alloc<__half>(8 * kVocabPerRank);
            argmax_out[r] = g.scratch.alloc<int32_t>(8);

            fill_half_kernel<<<32768 / 256, 256, 0, g.compute_stream>>>(ar_buf[r], 32768, 1.0f);
            fill_vocab_logits_kernel<<<(8 * kVocabPerRank + 255) / 256, 256, 0, g.compute_stream>>>(
                logits[r], 8, kVocabPerRank, r);
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));

            cudaGraph_t graph;
            CHECK_CUDA(cudaStreamBeginCapture(g.compute_stream, cudaStreamCaptureModeRelaxed));
            quad_allreduce_fp16_small(rt, r, ar_buf[r], 32768, g.compute_stream);
            quad_allgather_2d_fp16_small(rt, r, ag_in[r], ag_out[r], 8, 512, g.compute_stream);
            dual_quad_allreduce_fp16_small(rt, r, ar_buf[r], 32768, g.compute_stream);
            dual_quad_argmax_fp16(rt, r, logits[r], 8, kVocabPerRank, argmax_out[r], g.compute_stream);
            CHECK_CUDA(cudaStreamEndCapture(g.compute_stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&execs[r], graph, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(graph));
        });

        constexpr int kReplays = 500;
        auto t0 = std::chrono::high_resolution_clock::now();
        rt.run_all([&](int r) {
            auto& g = rt.gpu(r);
            for (int it = 0; it < kReplays; ++it) {
                CHECK_CUDA(cudaGraphLaunch(execs[r], g.compute_stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            int32_t h_ids[8];
            CHECK_CUDA(cudaMemcpy(h_ids, argmax_out[r], sizeof(h_ids), cudaMemcpyDeviceToHost));
            for (int row = 0; row < 8; ++row) {
                int exp = (row * 29311 + 12345) % kVocabSize;
                if (h_ids[row] != exp) {
                    std::fprintf(stderr, "CUDA Graph Vocab Argmax FAIL r=%d row=%d got=%d exp=%d\n",
                                 r, row, h_ids[row], exp);
                    std::abort();
                }
            }
            CHECK_CUDA(cudaGraphExecDestroy(execs[r]));
        });
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kReplays;
        std::printf("[PASS] CUDA Graph 500x replay (AR4 + AG4 + AR8 + VocabArgmax): %.2f us/replay!\n", us);
    }

    // 5. Test 8-GPU Small AllGather (DSA M=8: 2176 int32 = 8,704 B/rank, CUDA-Graph safe!)
    {
        size_t slice_elems = kMlaMaxSelected; // 2176 int32 = 8,704 B
        size_t slice_bytes = slice_elems * sizeof(int32_t);
        int32_t* in_p[kWorldSize];
        int32_t* out_p[kWorldSize];
        rt.run_all([&](int r) {
            auto& g = rt.gpu(r);
            g.scratch.reset();
            in_p[r] = g.scratch.alloc<int32_t>(slice_elems);
            out_p[r] = g.scratch.alloc<int32_t>(slice_elems * kWorldSize);
            fill_int32_kernel<<<(slice_elems + 255) / 256, 256, 0, g.compute_stream>>>(in_p[r], slice_elems, r);
            dual_quad_allgather_small_bytes(rt, r, in_p[r], out_p[r], slice_bytes, g.compute_stream);
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            std::vector<int32_t> h(slice_elems * kWorldSize);
            CHECK_CUDA(cudaMemcpy(h.data(), out_p[r], h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int src = 0; src < kWorldSize; ++src) {
                for (int idx : {0, 17, 1023, 2175}) {
                    int32_t exp = src * 1000000 + (idx & 65535);
                    int32_t got = h[src * slice_elems + idx];
                    if (got != exp) {
                        std::fprintf(stderr, "Small AllGather8 FAIL r=%d src=%d idx=%d got=%d exp=%d\n",
                                     r, src, idx, got, exp);
                        std::abort();
                    }
                }
            }
        });
        constexpr int kIters = 100;
        auto t0 = std::chrono::high_resolution_clock::now();
        rt.run_all([&](int r) {
            for (int it = 0; it < kIters; ++it) {
                dual_quad_allgather_small_bytes(rt, r, in_p[r], out_p[r], slice_bytes, rt.gpu(r).compute_stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(rt.gpu(r).compute_stream));
        });
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
        std::printf("[PASS] Dual-Quad Small AllGather8 (DSA 8704 B/rank): %.2f us!\n", us);
    }

    // 6. Test 8-GPU Large AllGather bytes (e.g. DSA top-k indices 8 MB = 1 MB/rank)
    {
        size_t slice_elems = 256 * 1024; // 1 MB per rank
        rt.run_all([&](int r) {
            auto& g = rt.gpu(r);
            g.scratch.reset();
            int32_t* in = g.scratch.alloc<int32_t>(slice_elems);
            int32_t* out = g.scratch.alloc<int32_t>(slice_elems * kWorldSize);
            fill_int32_kernel<<<(slice_elems + 255) / 256, 256, 0, g.compute_stream>>>(in, slice_elems, r);
            dual_quad_allgather_bytes(rt, r, in, out, slice_elems * sizeof(int32_t), 0);
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            std::vector<int32_t> h(slice_elems * kWorldSize);
            CHECK_CUDA(cudaMemcpy(h.data(), out, h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int src = 0; src < kWorldSize; ++src) {
                for (int idx : {0, 17, 65535, 200000}) {
                    int32_t exp = src * 1000000 + (idx & 65535);
                    int32_t got = h[src * slice_elems + idx];
                    if (got != exp) {
                        std::fprintf(stderr, "AllGather8 FAIL r=%d src=%d idx=%d got=%d exp=%d\n",
                                     r, src, idx, got, exp);
                        std::abort();
                    }
                }
            }
        });
        std::printf("[PASS] Dual-Quad 8-GPU AllGather 8 MB (1 MB/rank)\n");
    }

    // 7. Test 100% GPU Distributed Stochastic Sampler + 4-Pass Radix top_p/top_k + DSpark Lossless Verify!
    {
        // Construct skewed logits across all 8 GPUs:
        //   token A (rank 0, gid=17):   logit = 10.0  (~52.2% at T=1)
        //   token B (rank 3, gid=75500):logit = 9.7   (~38.7% at T=1)
        //   token C (rank 6, gid=151000):logit = 8.1  (~7.8%  at T=1)
        //   token D (rank 5, gid=126000):logit = 6.3  (~1.3%  at T=1)
        //   all others: logit = -10.0
        // With top_p=0.95 -> MUST keep {A, B, C} (0.522+0.387=0.909 < 0.95, +0.078=0.987 >= 0.95) and ZERO D!
        // With top_k=2    -> MUST keep {A, B} ONLY!
        constexpr int32_t kTokA = 17;
        constexpr int32_t kTokB = 3 * kVocabPerRank + 44;
        constexpr int32_t kTokC = 6 * kVocabPerRank + 88;
        constexpr int32_t kTokD = 5 * kVocabPerRank + 123;

        SamplerScratch ssc[kWorldSize];
        __half* d_tlog[kWorldSize];
        float*  d_tprobs[kWorldSize];
        float*  d_dlog[kWorldSize];
        int32_t* d_dtoks[kWorldSize];
        int32_t* d_fb[kWorldSize];

        std::vector<__half> h_row(kVocabSize, __float2half_rn(-10.0f));
        h_row[kTokA] = __float2half_rn(10.0f);
        h_row[kTokB] = __float2half_rn(9.7f);
        h_row[kTokC] = __float2half_rn(8.1f);
        h_row[kTokD] = __float2half_rn(6.3f);

        rt.run_all([&](int r) {
            auto& g = rt.gpu(r);
            g.scratch.reset();
            ssc[r] = alloc_sampler_scratch(g.scratch);
            d_tlog[r]   = g.scratch.alloc<__half>(static_cast<size_t>(kDsparkVerifyWidth) * kVocabPerRank);
            d_tprobs[r] = g.scratch.alloc<float>(static_cast<size_t>(kDsparkVerifyWidth) * kVocabPerRank);
            d_dlog[r]   = g.scratch.alloc<float>(static_cast<size_t>(kDsparkGamma) * kVocabPerRank);
            d_dtoks[r]  = g.scratch.alloc<int32_t>(kDsparkGamma);
            d_fb[r]     = g.scratch.alloc<int32_t>(1);
            gpu_sampler_reset_freq(ssc[r], 0, g.compute_stream);
            for (int row = 0; row < kDsparkVerifyWidth; ++row) {
                CHECK_CUDA(cudaMemcpyAsync(d_tlog[r] + static_cast<size_t>(row) * kVocabPerRank,
                                           h_row.data() + static_cast<size_t>(r) * kVocabPerRank,
                                           kVocabPerRank * sizeof(__half), cudaMemcpyHostToDevice, g.compute_stream));
            }
            int32_t fb = kTokA;
            CHECK_CUDA(cudaMemcpyAsync(d_fb[r], &fb, 4, cudaMemcpyHostToDevice, g.compute_stream));
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });

        // 7a. Verify top_p=0.95 exact support ({A, B, C} ONLY, zero D, zero noise) & distribution!
        GpuSamplingConfig cfg_p{};
        cfg_p.inv_temp = 1.0f;
        cfg_p.top_p = 0.95f;
        cfg_p.do_topp = true;
        int cntA = 0, cntB = 0, cntC = 0, cntOther = 0;
        for (int it = 0; it < 200; ++it) {
            int32_t out_toks[kWorldSize];
            rt.run_all([&](int r) {
                auto& g = rt.gpu(r);
                gpu_sample_single_row(rt, r, ssc[r], d_tlog[r], nullptr, d_tprobs[r],
                                      cfg_p, 12345ULL, static_cast<uint64_t>(it + 1),
                                      d_fb[r], ssc[r].d_tok_out, g.compute_stream);
                CHECK_CUDA(cudaMemcpyAsync(&out_toks[r], ssc[r].d_tok_out, 4, cudaMemcpyDeviceToHost, g.compute_stream));
                CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            });
            for (int r = 1; r < kWorldSize; ++r) {
                if (out_toks[r] != out_toks[0]) {
                    std::fprintf(stderr, "GPU sampler rank mismatch: r0=%d r%d=%d\n", out_toks[0], r, out_toks[r]);
                    std::abort();
                }
            }
            if (out_toks[0] == kTokA) ++cntA;
            else if (out_toks[0] == kTokB) ++cntB;
            else if (out_toks[0] == kTokC) ++cntC;
            else ++cntOther;
        }
        if (cntOther != 0 || cntA < 60 || cntB < 40 || cntC < 2) {
            int32_t h_tok = -1;
            CHECK_CUDA(cudaSetDevice(0));
            CHECK_CUDA(cudaMemcpy(&h_tok, ssc[0].d_tok_out, 4, cudaMemcpyDeviceToHost));
            std::fprintf(stderr, "GPU sampler top_p=0.95 FAIL: A=%d B=%d C=%d other=%d | last_tok=%d\n",
                         cntA, cntB, cntC, cntOther, h_tok);
            std::abort();
        }
        std::printf("[PASS] GPU Sampler top_p=0.95 exact support across 8 GPUs (A=%d B=%d C=%d other=%d / 200)\n",
                    cntA, cntB, cntC, cntOther);

        // 7b. Verify top_k=2 exact support ({A, B} ONLY!)
        GpuSamplingConfig cfg_k{};
        cfg_k.inv_temp = 1.0f;
        cfg_k.top_k = 2;
        cfg_k.do_topk = true;
        cntA = cntB = cntOther = 0;
        for (int it = 0; it < 100; ++it) {
            int32_t out_tok = -1;
            rt.run_all([&](int r) {
                auto& g = rt.gpu(r);
                gpu_sample_single_row(rt, r, ssc[r], d_tlog[r], nullptr, d_tprobs[r],
                                      cfg_k, 9999ULL, static_cast<uint64_t>(it + 1),
                                      d_fb[r], ssc[r].d_tok_out, g.compute_stream);
                if (r == 0) CHECK_CUDA(cudaMemcpyAsync(&out_tok, ssc[r].d_tok_out, 4, cudaMemcpyDeviceToHost, g.compute_stream));
                CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            });
            if (out_tok == kTokA) ++cntA;
            else if (out_tok == kTokB) ++cntB;
            else ++cntOther;
        }
        if (cntOther != 0 || cntA < 25 || cntB < 15) {
            std::fprintf(stderr, "GPU sampler top_k=2 FAIL: A=%d B=%d other=%d\n", cntA, cntB, cntOther);
            std::abort();
        }
        std::printf("[PASS] GPU Sampler top_k=2 exact support across 8 GPUs (A=%d B=%d other=%d / 100)\n",
                    cntA, cntB, cntOther);

        // 7c. Verify DSpark lossless verification:
        //     Case 1: draft == target (no top_p) -> MUST accept ALL 7/7 draft tokens!
        //     Case 2: draft proposes token D (zeroed by top_p=0.95) -> MUST reject at step 0 & sample bonus in {A,B,C}!
        std::vector<float> h_drow(kVocabSize, -10.0f);
        h_drow[kTokA] = 10.0f; h_drow[kTokB] = 9.7f; h_drow[kTokC] = 8.1f; h_drow[kTokD] = 6.3f;
        int32_t h_draft_good[kDsparkGamma] = {kTokA, kTokB, kTokA, kTokC, kTokB, kTokA, kTokB};
        int32_t h_draft_bad[kDsparkGamma]  = {kTokD, kTokA, kTokA, kTokA, kTokA, kTokA, kTokA};

        GpuSamplingConfig cfg_exact{};
        cfg_exact.inv_temp = 1.0f;
        int32_t pack[9] = {};
        rt.run_all([&](int r) {
            auto& g = rt.gpu(r);
            for (int s = 0; s < kDsparkGamma; ++s) {
                CHECK_CUDA(cudaMemcpyAsync(d_dlog[r] + static_cast<size_t>(s) * kVocabPerRank,
                                           h_drow.data() + static_cast<size_t>(r) * kVocabPerRank,
                                           kVocabPerRank * sizeof(float), cudaMemcpyHostToDevice, g.compute_stream));
            }
            CHECK_CUDA(cudaMemcpyAsync(d_dtoks[r], h_draft_good, kDsparkGamma * 4, cudaMemcpyHostToDevice, g.compute_stream));
            gpu_dspark_verify_and_sample(rt, r, ssc[r], d_tlog[r], d_dlog[r], d_dtoks[r], d_tprobs[r],
                                         cfg_exact, 777ULL, 1ULL, ssc[r].d_verify_pack, g.compute_stream);
            if (r == 0) CHECK_CUDA(cudaMemcpyAsync(pack, ssc[r].d_verify_pack, 9 * 4, cudaMemcpyDeviceToHost, g.compute_stream));
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
        if (pack[0] != kDsparkGamma) {
            std::fprintf(stderr, "GPU DSpark identical-dist verify FAIL: accepted=%d (expected 7)\n", pack[0]);
            std::abort();
        }

        // Case 2: draft[0] = kTokD (prob 0 under top_p=0.95) -> MUST accept 0 & resample from {A,B,C}!
        rt.run_all([&](int r) {
            auto& g = rt.gpu(r);
            for (int s = 0; s < kDsparkGamma; ++s) {
                CHECK_CUDA(cudaMemcpyAsync(d_dlog[r] + static_cast<size_t>(s) * kVocabPerRank,
                                           h_drow.data() + static_cast<size_t>(r) * kVocabPerRank,
                                           kVocabPerRank * sizeof(float), cudaMemcpyHostToDevice, g.compute_stream));
            }
            CHECK_CUDA(cudaMemcpyAsync(d_dtoks[r], h_draft_bad, kDsparkGamma * 4, cudaMemcpyHostToDevice, g.compute_stream));
            gpu_dspark_verify_and_sample(rt, r, ssc[r], d_tlog[r], d_dlog[r], d_dtoks[r], d_tprobs[r],
                                         cfg_p, 888ULL, 2ULL, ssc[r].d_verify_pack, g.compute_stream);
            if (r == 0) CHECK_CUDA(cudaMemcpyAsync(pack, ssc[r].d_verify_pack, 9 * 4, cudaMemcpyDeviceToHost, g.compute_stream));
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
        if (pack[0] != 0 || (pack[1] != kTokA && pack[1] != kTokB && pack[1] != kTokC)) {
            std::fprintf(stderr, "GPU DSpark rejection verify FAIL: acc=%d bonus=%d\n", pack[0], pack[1]);
            std::abort();
        }

        // 7d. Benchmark full 8-row target + 7-row draft GPU DSpark verification with top_p=0.95!
        constexpr int kBenchIters = 100;
        auto t0 = std::chrono::high_resolution_clock::now();
        rt.run_all([&](int r) {
            auto& g = rt.gpu(r);
            for (int it = 0; it < kBenchIters; ++it) {
                gpu_dspark_verify_and_sample(rt, r, ssc[r], d_tlog[r], d_dlog[r], d_dtoks[r], d_tprobs[r],
                                             cfg_p, 777ULL, static_cast<uint64_t>(it + 10),
                                             ssc[r].d_verify_pack, g.compute_stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
        });
        auto t1 = std::chrono::high_resolution_clock::now();
        double ver_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kBenchIters;
        std::printf("[PASS] GPU DSpark M=8 Verify + Fast 1-AllGather top_p=0.95 + Rejection: %.1f us!\n", ver_us);

        // 7e. Verify & benchmark B=32 and B=64 heterogeneous batched GPU stochastic sampler!
        for (int B : {32, 64}) {
            __half* d_blog[kWorldSize];
            std::vector<RowSampleParam> h_params(B);
            for (int b = 0; b < B; ++b) {
                RowSampleParam p{};
                p.inv_temp = 1.0f;
                p.top_p = (b % 2 == 0) ? 0.95f : 1.0f;
                p.top_k = (b % 2 == 1) ? 2 : -1;
                p.min_p = 0.0f;
                p.rep_penalty = 1.0f;
                p.slot_id = b;
                p.seed = 54321ULL + static_cast<uint64_t>(b) * 17ULL;
                p.step_ctr = 1ULL;
                p.flags = (b % 2 == 0) ? kSampFlagTopP : kSampFlagTopK;
                h_params[b] = p;
            }
            int32_t out_all[kWorldSize][kMaxDecodeBatch];
            rt.run_all([&](int r) {
                auto& g = rt.gpu(r);
                d_blog[r] = g.scratch.alloc<__half>(static_cast<size_t>(B) * kVocabPerRank);
                for (int b = 0; b < B; ++b) {
                    CHECK_CUDA(cudaMemcpyAsync(d_blog[r] + static_cast<size_t>(b) * kVocabPerRank,
                                               h_row.data() + static_cast<size_t>(r) * kVocabPerRank,
                                               kVocabPerRank * sizeof(__half), cudaMemcpyHostToDevice, g.compute_stream));
                }
                CHECK_CUDA(cudaMemcpyAsync(ssc[r].d_row_params, h_params.data(),
                                           B * sizeof(RowSampleParam), cudaMemcpyHostToDevice, g.compute_stream));
                gpu_sample_batch(rt, r, ssc[r], d_blog[r], nullptr, ssc[r].d_row_params, B, ssc[r].d_tok_out, g.compute_stream);
                CHECK_CUDA(cudaMemcpyAsync(out_all[r], ssc[r].d_tok_out, B * 4, cudaMemcpyDeviceToHost, g.compute_stream));
                CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            });
            for (int b = 0; b < B; ++b) {
                int32_t tok0 = out_all[0][b];
                for (int r = 1; r < kWorldSize; ++r) {
                    if (out_all[r][b] != tok0) {
                        std::fprintf(stderr, "Batched sampler rank mismatch B=%d row=%d: r0=%d r%d=%d\n", B, b, tok0, r, out_all[r][b]);
                        std::abort();
                    }
                }
                bool ok = (b % 2 == 0)
                              ? (tok0 == kTokA || tok0 == kTokB || tok0 == kTokC)
                              : (tok0 == kTokA || tok0 == kTokB);
                if (!ok) {
                    std::fprintf(stderr, "Batched sampler support violation B=%d row=%d tok=%d\n", B, b, tok0);
                    std::abort();
                }
            }
            auto tb0 = std::chrono::high_resolution_clock::now();
            rt.run_all([&](int r) {
                auto& g = rt.gpu(r);
                for (int it = 0; it < kBenchIters; ++it) {
                    gpu_sample_batch(rt, r, ssc[r], d_blog[r], nullptr, ssc[r].d_row_params, B, ssc[r].d_tok_out, g.compute_stream);
                }
                CHECK_CUDA(cudaStreamSynchronize(g.compute_stream));
            });
            auto tb1 = std::chrono::high_resolution_clock::now();
            double bus = std::chrono::duration<double, std::micro>(tb1 - tb0).count() / kBenchIters;
            std::printf("[PASS] Batched GPU Sampler B=%d (heterogeneous top_p=0.95 / top_k=2): %.1f us (%.2f us/row)!\n",
                        B, bus, bus / B);
        }
    }

    rt.destroy();
    std::printf("ALL RUNTIME & COLLECTIVE TESTS PASSED!\n");
    return 0;
}
