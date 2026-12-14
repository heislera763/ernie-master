# 01. Engineering Philosophy & Methodology

> **Core Thesis:** Generic LLM serving engines pay a massive structural tax for supporting hundreds of models, arbitrary quantization schemes, dynamic Python dispatch, and conservative black-box collectives. When you own a specific cluster and care deeply about one specific model, throwing away the generic abstraction stack and aligning **mathematics, memory layout, precision, and interconnect physics** directly to the silicon yields 3×–5× real-world speedups — often turning "impossible" or "awkward" hardware topologies into monsters.

This document captures the **7 core invariants** that governed `ernie55-volta`. Keep these invariants intact when adapting to Quad DGX Spark, even when the underlying kernels, precision formats, and collective transport change completely.

---

## 1. Surgical Single-Model Specialization

`ernie55-volta` does not try to be vLLM or SGLang. Every model dimension is a `constexpr` known at compile time (`src/common/config.h`):

- `hidden_size = 4096`, `num_layers = 43`, `hc_mult = 4`
- `37` HCA (`c128`, `D = 512`, `H = 64`) layers + `6` MLA+DSA (`kv_lora = 512`, `qk_rope = 64`, `top_k = 2048`) layers
- `512` routed NVFP4 experts (`top_k = 10`, `latent = 2048`, `inter = 2048`) + `1` shared expert
- `3`-stage DSpark draft (`gamma = 7`, `verify_width = 8`, `markov_rank = 256`)

**Why this matters:**
- Kernels specialize register tiling, shared-memory layouts, warp reductions, and unroll factors to exact ERNIE 5.5 shapes (`512`, `576`, `1024`, `2048`, `4096`).
- Weight loaders repack tensors **once at startup** into the exact hardware-native layout required by the fast path — zero runtime transposes, zero layout shims, zero dynamic shape dispatch.
- The entire production engine — tokenizer, chat template, safetensors loader, all custom CUDA kernels, distributed runtime, continuous-batching scheduler, paged radix KV cache, DSpark speculative decoding, and concurrent HTTP/1.1 + SSE server — lives in **~16k lines of readable C++20/CUDA**.

---

## 2. Phase 0 First: Measure the Silicon, Never Trust Datasheets

Every major architectural decision in `ernie55-volta` started as a **standalone 100–300 line CUDA microbenchmark** under [`bench/`](../bench/) **before** writing a single line of model code:

- `bench_01_hbm.cu` — Measured actual HBM2 read (`1,026 GB/s`) and copy (`944 GB/s`) bandwidth.
- `bench_02_hmma_nvfp4.cu` — Verified Volta `HMMA.884` subnormal-direct NVFP4 behavior (proving IEEE FP16 subnormals survived MMA intact, saving instructions in every inner loop) and measured packed FP16 GEMM (`97.4%` of HBM2 peak).
- `bench_03_nvlink_quad.cu` — Measured 1-peer vs 3-peer NVLink2 SM pull (`136.6 GB/s/GPU`) and proved 1-shot P2P AllReduce beat NCCL by >3× on small messages.
- `bench_04_cross_quad.cu` & `bench_05_dual_quad_ar.cu` — Proved POSTED remote-NUMA zero-copy writes beat H2D/D2H for `<= 512 KB`, while full-duplex Copy Engine DMA hit `18.78 GB/s/dir` for large prefill transfers.
- `bench_06_verify_assumptions.cu` — Proved Copy Engine DMA overlapped **96.6%** behind Tensor Core GEMMs with near-zero SM contention.
- `bench_07_research_probes.cu` & `bench_08_collective_probes.cu` — Tested specific hypotheses from the theoretical research papers before touching the engine.

**The rule to preserve on Quad DGX Spark:**
Never design a multi-node RoCEv2 engine off marketing numbers (`"200GbE"`, `"1 PFLOP FP4"`). Measure actual single-port vs dual-port ConnectX-7 RoCEv2 latency & sustained bandwidth, actual LPDDR5X bandwidth, actual SM_121 FP4/FP8/BF16 GEMM speed at exact ERNIE 5.5 shapes (`M = 1, 8, 16, 32, 64, 1024`), and actual Grace↔Blackwell unified-memory coherency costs **first**.

---

## 3. Zero Python, Zero Framework Overhead, Zero Runtime Allocation

In low-latency decode (`13–25 ms/step` across 43 layers = `~300–500 µs/layer`) and high-concurrency serving (`B = 32..64`), Python GIL / PyTorch tensor allocation / dynamic dispatch overhead quickly dwarfs actual GPU compute.

Our invariants:
1. **Static Pre-Allocated Arenas (`GpuArena`):** All weights, KV pages, activation buffers, ping-pong microbatch buffers, and communication scratch buffers are allocated **once at startup**. Zero `cudaMalloc` / `cudaFree` during serving.
2. **CUDA Graphs on the Decode Hot Path:** Every decode bucket (`B = 1, 2, 4, 8, 16, 24, 32, 48, 64` plus DSpark verify/draft/inject graphs) is captured or minimized to near-zero launch overhead. *(On multi-node RoCEv2, how CUDA Graphs interact with RDMA posting is a first-class Phase-0 question — see doc 04.)*
3. **Native C++20 Frontend:** Tokenizer (BPE + PCRE2), exact ERNIE chat template renderer, streaming `<think>` / `<tool_call>` parser, and multi-threaded keep-alive HTTP/1.1 + SSE server all run natively in the same binary with sub-millisecond overhead.

---

## 4. Exact Mathematical Parity Before Optimization

Speed without mathematical correctness is worthless — especially on an architecture as intricate as ERNIE 5.5 Flash (where `mHC`'s `eps_outside_sqrt`, interleaved vs NeoX RoPE, inverse RoPE, `c128` block-start RoPE positions, `attn_sink`, Walsh-Hadamard DSA, `SiTU`, and `Multimax` each break silently if off by a single detail).

Our discipline:
1. **CPU FP64 Reference Tests (`tests/test_kernels.cu`):** Every single custom kernel (NVFP4 MoE, HCA decode/prefill/paged, HCA `c128` compressor, MLA+DSA, mHC, Multi-Router, DSpark Draft, packed `lm_head+multimax`) has an independent CPU FP64 ground-truth check asserting tight error bounds (`< 1e-3` to `1e-4`).
2. **End-to-End Logit & Token Parity (`ernie55_volta parity`):** Cross-check first-token logits and multi-step outputs against an unmodified upstream reference before enabling any aggressive fusion, precision narrowing, or collective trick.
3. **Chat Template Token-for-Token Parity (`tests/test_tokenizer.cpp`):** Verify 100% identical token IDs against the checkpoint's official `encoding_ernie.py` across system/user/assistant/tool/reasoning/edge cases.
4. **Regression Tests for Every Real Bug Found:** Whenever a subtle serving bug surfaces (e.g., our HCA prefill 256-slot SWA ring wrap at `sp.len > 256`), immediately codify a bit-exact regression test in `tests/test_kernels.cu` so it can never return.

---

## 5. Honest Theory-to-Silicon Transfer

The [`research/`](../research/) directory contains 6 serious mathematical papers on GPU inference geometry, precision/data movement, distributed softmax feedback, and arithmetic tensor geometry.

Our rule for using theory (directly echoing `research/START-HERE.md`):
- Ask at every expensive memory or network boundary: ***"What is the least information the next consumer must recover, and by when?"***
- Separate **measured**, **derived**, and **hypothetical** claims strictly.
- Always compare a research-inspired idea against the **strongest legal baseline** (including simple fusion or overlap) and try to **disprove it** with a small probe before rewriting the engine.
- Record **rejected ideas** explicitly. On Volta, several theoretically valid ideas failed empirical probes (e.g., narrow cross-quad wire quantization hurt numerical cancellation; ATG multilinear bounds don't apply to softmax), while 5 pillars delivered huge, clean, verified wins. Some of those rejected ideas deserve a **fresh look** on Quad DGX Spark's 273 GB/s LPDDR5X + switched RoCEv2 fabric — verified by new probes, never assumed!

---

## 6. Continuous Batching & Shared-Prefix Serving as First-Class Citizens

Single-user speed (`B = 1` with DSpark) is exciting for interactive chat, while **multi-user / agent-swarm throughput (`B = 16..64`)** is what unlocks bulk workloads:

- **128-Token Paged KV Pool (`src/model/kv_cache.h`):** Aligns 1:1 with ERNIE 5.5's `c128` HCA compression blocks so every physical page owns exact compressed + MLA + DSA state with zero fragmentation.
- **Radix Prefix Cache + SWA Snapshots + Prior-Turn Recycling:** Concurrent agents sharing system prompts / rubrics / tool schemas deduplicate KV pages automatically (CoW refcounting) and skip redundant prefill via fast 128-token SWA snapshots (`< 6 µs` restore).
- **Cold-Prefix Leader Coalescing:** When 32 identical-system-prompt agents arrive cold simultaneously, the scheduler lets one leader prefill the shared prefix chunk first so the other 31 immediately attach as cache hits instead of computing the same prefix 32×.
- **Single-AllGather GPU Stochastic Sampler (`src/kernels/sampler_gpu.cu`):** Instead of multi-round distributed radix top-p across ranks, each rank computes exact local softmax sum `Z_r` and local top-64 candidates, then performs **ONE compact AllGather** across ranks to sample exactly from the top-`64 × world_size` global candidates with exact full-vocab normalization.

---

## 7. Lab-Recommended Sampling Policy Everywhere

Greedy decoding (`temperature = 0`) distorts both output quality and speculative decoding acceptance rates, and hides real stochastic sampling bottlenecks.

- **Default & Enforced Policy:** ERNIE 5.5 Flash's lab-recommended settings (`generation_config.json`) are **`temperature = 1.0`, `top_p = 0.95`**.
- **Rule:** Keep `temperature <= 0` banned across serving and throughput benchmarks (only use deterministic argmax internally inside isolated numerical parity tests where comparing raw logits). Measure and optimize speculative verification, rejection sampling, and batched throughput under **real `T = 1.0, top_p = 0.95` sampling**.
