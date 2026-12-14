# 03. Guided Walkthrough of the Reference Engine (`ernie55-volta`)

This document maps every file in the working `ernie55-volta` codebase so your agent can immediately distinguish **portable infrastructure to reuse** from **Volta / Dual-Quad specifics to replace**.

---

## 1. Subsystem Portability Map

| Path | Role in `ernie55-volta` | Portability to Quad DGX Spark |
|---|---|---|
| [`src/tokenizer/`](../src/tokenizer/) | Native C++20 BPE (`tokenizer.json` + PCRE2), exact ERNIE 5.5 chat template renderer (`11/11` verified parity), streaming `<think>` & `<tool_call>` parser | **~100% Portable** (keep as-is!) |
| [`src/server/`](../src/server/) | Concurrent keep-alive HTTP/1.1 + non-blocking SSE server, lab sampling enforcement (`T=1.0, top_p=0.95`), `/health` & `/metrics` live KV telemetry | **~100% Portable** (runs on Rank 0 coordinator) |
| [`src/model/kv_cache.h`](../src/model/kv_cache.h) | Host-side 128-token paged KV allocator (`PagedKvManager`), radix prefix tree, CoW page refcounting, 64-slot SWA snapshot LRU, prior-turn snapshot recycling | **~95% Portable** (adjust GPU tensor dtypes/sizing; logic is hardware-agnostic!) |
| [`src/main.cpp`](../src/main.cpp) | CLI modes: `serve`, `bench`, `bench-batch`, `parity`, `profile` | **High Portability** (adapt multi-node launch / rank flags) |
| [`src/common/config.h`](../src/common/config.h) | Compile-time ERNIE 5.5 constants & sharding assertions | **Edit Topology Constants** (`kWorldSize: 8 → 4`, remove `kQuadSize` Dual-Quad split, update `kHcaLocalGroups: 1 → 2`, `kVocabPerRank`, etc.) |
| [`src/model/ernie55_model.{h,cu}`](../src/model/ernie55_model.cu) | Continuous-batching scheduler, cold-prefix leader coalescing, packed chunked prefill, decode bucket dispatch, layer execution & DSpark state machine | **Reuse Scheduler & Layer Graph; Re-Architect Collective/Graph Wiring** for 4-node RoCEv2 + `kHcaLocalGroups = 2` |
| [`src/weights/`](../src/weights/) | Parallel `mmap` safetensors loader + Volta `HMMA.884` weight packer | **Replace Packing & Dtype Path** (keep safetensors name mapping & ERNIE tensor splitting; replace `BF16→FP16` and `[N/8, K/16, 8]` Volta pack with SM_121 native BF16/FP8/NVFP4 layouts) |
| [`src/kernels/`](../src/kernels/) | Pure SM70 CUDA kernels (`hmma.m8n8k4` FP16/NVFP4, mHC, HCA, MLA+DSA, 1-AllGather sampler) | **Replace Compute Cores; Keep Algorithmic Structure** (replace `hmma.m8n8k4` PTX + software NVFP4 unpack with Blackwell SM_121 native Tensor Core kernels / CUTLASS / cuBLASLt; **keep** the 1-AllGather top-64 sampler algorithm, paged HCA flat-staging prefill pattern, c128 direct-reduce pattern, and mHC/SiTU/Multimax math!) |
| [`src/runtime/`](../src/runtime/) | Single-process 8-thread NUMA worker pool, host spin-barrier, `GpuArena`, CUDA Graph cache | **Replace Process Model** (single-process 8-thread → 4-node distributed runtime; **keep** `GpuArena` zero-runtime-malloc discipline!) |
| [`src/comm/`](../src/comm/) | Zero-NCCL NVLink2 Quad P2P + PCIe/QPI host-bounce CE-DMA collectives | **Replace Completely** with 4-node ConnectX-7 RoCEv2 RDMA collectives (raw `libibverbs` / one-shot RDMA / NCCL — decide after Phase-0 probes!) |
| [`bench/`](../bench/) | Phase-0 hardware microbenchmarks (`bench_01`..`bench_08`) | **Use as Template** to build Quad DGX Spark Phase-0 probes first |
| [`tests/`](../tests/) | Unit & CPU FP64 parity harnesses (`test_kernels`, `test_tokenizer`, `test_loader`, `test_runtime_comm`) | **Keep & Extend** — every new SM_121 kernel should pass the same FP64 CPU reference checks |

---

## 2. Highlights of What Made `ernie55-volta` Fast

1. **Five Research-Driven Pillars (commit `9f7fa65`):**
   - **Pillar 1 (Fused mHC + Direct P2P):** Fused 64-CTA `mhc_post_and_pre_norm` eliminated an entire residual pass per sublayer (`-67 MB/step` HBM traffic); residual ping-pong avoided extra copies.
   - **Pillar 2 (VHA PostMix + Inverse RoPE Fusion):** Fused `vha_apply_v_inv_rope_fp16` eliminated 40 standalone inverse-RoPE kernel launches per forward pass.
   - **Pillar 3 (Critical-Path Branch Hiding on `alt_stream`):** Hid HCA `kv_norm_rope` behind `q_up`, HCA `gate_local` + deferred `c128` `comp_wkv_gate` behind `VHA-AR`, MLA `q_b + absorb + rope` behind 8-GPU query-sharded DSA indexer, MLA `gate_proj` behind `VHA-AR`, MoE router+topk behind `fc1`, and the **entire shared expert (`w13 + SiTU + w2`) behind the routed MoE AllReduce**.
   - **Pillar 4 (Precision & Narrow Reductions):** Kept exact FP32 accumulation on cross-quad MoE latent wires (after cancellation auditing proved narrow wire quantization drifted), paired with a 32-byte scalar `sum_sq` reduction for local-quarter `latent_norm`.
   - **Pillar 5 (DSpark Overhead Elimination):** GPU-driven single-sync `dspark_kv_inject` CUDA graph + fast fused gated `wo_a` epilogue.

2. **Continuous Batching `B = 1..64` (commits `84b7ca4` & `821494e`):**
   - **Single-AllGather GPU Stochastic Sampler (`src/kernels/sampler_gpu.cu`):** Collapsed 4-round distributed radix top-p (`1,370 µs`) into ONE compact AllGather of per-rank top-64 candidates + exact local `Z` (`115–125 µs` at `B = 32..64`, `5.8×` faster on DSpark verify). **This is an even bigger win across multi-microsecond RoCEv2 links!**
   - **Batched K-Quadpair NVFP4 MoE (`src/kernels/moe_nvfp4.cu`):** Switched from token-major M=1..8 decoding to expert-major batched `TILE_M = 8` for `B = 9..64`, reading each active expert's weights once across all tokens routed to it.
   - **128-Token Paged Radix KV + 64 SWA Snapshots + Prior-Turn Recycling (`src/model/kv_cache.h`):** Dedicated physical pages align 1:1 with `c128` blocks; shared prompts deduplicate across all 64 concurrent slots with zero extra KV VRAM.

3. **Why Prefill Appears Slower at 64 Active Workers:**
   - Look at the continuous-batching scheduler loop in [`src/model/ernie55_model.cu`](../src/model/ernie55_model.cu) (around lines 1840–2300): when 64 workers hammer the server concurrently, once slots fill up, the GPU spends most of its time stepping the saturated `B = 64` decode batch and interleaving packed prefill chunks (`<= 2,048` tokens).
   - Individual request prefill latency (TTFT) stretches while waiting for decode steps and shared chunk slots, **even though aggregate decode throughput reaches `1,050–1,450 out tok/s`**.
   - Scheduling knobs (chunked prefill token budget, prefill-vs-decode priority ratio, Cold-Prefix Leader Coalescing) are all centralized cleanly in that single scheduler loop if you want to tune the TTFT-vs-aggregate-throughput curve on DGX Spark.

---

## 3. Hard-Won Bugs Already Killed (Keep These Fixes!)

Don't re-discover these the hard way when rewriting kernels for SM_121:

1. **HCA Prefill 256-Slot SWA Ring Wrap (`src/kernels/hca_attn.cu`, `34f59b1`):**
   - *Trap:* Writing a `1,024`-token prefill span directly into a `256`-slot per-slot `swa_ring` wraps 4× and overwrites tokens `0..767` **before** Grouped-32 prefill attention reads them — silently wiping out system prompts and early tool schemas!
   - *Fix already in `hca_attn.cu`:* Stage prefill KV into a flat contiguous `1 MiB` `sc.prefill_kv` buffer (`ring_mask = -1`), read `pos >= span_pos0` from `prefill_kv` and `pos < span_pos0` from intact prior `slot_swa`, then commit only the trailing `min(256, span_len)` tokens into `slot_swa` right after Grouped-32 attention (and before any `< 32`-token split-K tail). Verified to `0.000000` max error in `TEST 7d` of [`tests/test_kernels.cu`](../tests/test_kernels.cu).
2. **Ping-Pong Async Host DMA Race (`src/model/ernie55_model.{h,cu}`, `34f59b1`):**
   - *Trap:* Reusing a single pinned host buffer (`h_tokens`, `h_pos`, `h_slots`) across ping-pong microbatches `s = 0` and `s = 1` races on `cudaMemcpyAsync`! Always allocate `kNumPingPongSlots * max_T` and offset by `s * kPrefillMicrobatch`.
3. **Cold-Prefix Stampede Under Concurrency (`src/model/ernie55_model.cu`):**
   - *Trap:* If 32–64 agents start simultaneously with the same 2K–8K system prompt, admitting all 32 cold prefills the same prefix 32× and wastes KV pages. Keeping Cold-Prefix Leader Coalescing (`inflight_cold_leaders`) cuts cold swarm prefill work by an order of magnitude.
4. **HCA `c128` Compressor Ring Wrap (`src/kernels/hca_attn.cu`):**
   - *Pattern to preserve:* For spans `> 128` tokens, run only the first 128 tokens through `comp_ring` (combining with any prior partial block), reduce all interior completed 128-token blocks directly in parallel from flat `kv_score`, then persist only the trailing `<= 128` tokens to `comp_ring`.
5. **DSpark `comp_ring` Size = `256` (`2 × 128`), NOT `128`:**
   - During speculative verification (`M = 8`), tokens can cross a 128-token boundary and later be rejected; a 256-slot `comp_ring` ensures unaccepted speculative tokens never clobber the previous uncommitted block.
