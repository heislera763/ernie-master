# 04. Quad DGX Spark Adaptation Map (What Needs Changing — Without Over-Prescribing Design)

> **Goal of This Document:** Map the exact physical differences between **8× V100 Dual-Quad** and **4× NVIDIA DGX Spark (GB10, `sm_121`) over switched ConnectX-7 RDMA / RoCEv2**, identify every place where the bottleneck profile **inverts**, lay out the **open architectural tradeoffs** your agent should evaluate, and define the **Phase-0 probes** to run before writing engine code.
>
> **Deliberately Not Pre-Designed:** Your Gemini 4 Neon agent should make the final architectural decisions *after* measuring your actual 4-Spark hardware and switch fabric — not from guesswork.

---

## 1. The Fundamental Bottleneck Inversion

Do **not** blindly port Volta/Dual-Quad heuristics to Quad DGX Spark. Almost every hardware ratio flips sign:

| Dimension | Reference (`ernie55-volta`: 8× V100-SXM2-32GB) | Target (Quad DGX Spark: 4× GB10) | Engineering Consequence |
|---|---|---|---|
| **GPU Architecture** | Volta `sm_70` (80 SMs/GPU × 8 = 640 SMs), FP16 Tensor Cores only (`hmma.m8n8k4`) | Blackwell **`sm_121`** (48 SMs/GPU × 4 = 192 SMs), **5th-Gen Tensor Cores with native hardware `BF16`, `FP8`, and `NVFP4`** (~500 dense / ~1,000 sparse FP4 TOPS per Spark) | Software NVFP4→FP16 register unpacking and `hmma.m8n8k4` disappear completely. Compute is no longer scarce — **memory BW and network latency are**. |
| **Memory Capacity** | 32 GiB/GPU × 8 = **256 GiB** (tight: 23.5 GiB weights → only **6.7 GiB** KV/GPU) | **128 GB unified LPDDR5X/node × 4 = 512 GB** (~45–48 GB weights/node at TP4 → **~65–70+ GB free/node for KV!**) | **VRAM scarcity vanishes.** Native **1M context** and huge concurrent batch KV pools fit comfortably with room to spare for weight replication if beneficial! |
| **Memory Bandwidth** | ~900–1,026 GB/s per GPU (**~7.2–8.2 TB/s** aggregate across 8 GPUs) | **273 GB/s per node** (256-bit LPDDR5X) → **~1.09 TB/s aggregate** across 4 Sparks (**~7.3× lower aggregate memory BW!**) | **THE #1 LOCAL WALL.** Every redundant byte read from LPDDR5X hurts **7× more** than on V100. Ridge point (compute / BW) is huge (~1,800–3,600 ops/byte in FP4). |
| **CPU ↔ GPU Path** | Discrete x86_64 host + PCIe Gen3 x8/x16 discrete GPUs | **20-core Grace ARMv9.2 CPU + GB10 GPU share coherent 128 GB LPDDR5X via NVLink-C2C** | Zero-copy unified metadata/control buffers and direct NIC/CPU/GPU sharing of physical memory — but cache coherency / GPU L2 flush latency must be measured! |
| **Multi-GPU Fabric** | Single host, **asymmetric Dual-Quad**: sub-µs NVLink2 `K4` inside quads (`136 GB/s/GPU`) + PCIe/QPI bounce across quads (`18.8 GB/s/dir`, `~17–37 µs`) | **4 separate hosts**, **symmetric switched ConnectX-7 RDMA / RoCEv2** (200GbE QSFP ports backed by dual PCIe Gen5 x4 paths → practical BW depends on single vs dual-port utilization & switch PFC/ECN; multi-µs hop latency floor) | **THE #2 WALL.** No "free" intra-node NVLink tier exists — **every collective crosses the RoCEv2 switch**. Collective count, small-message hop latency, and bytes-on-wire dominate decode step time! |

### Quick First-Principles Sanity Math (Why Measuring Phase 0 Matters)
- **Active weights per token in ERNIE 5.5 Flash** (10/512 NVFP4 experts + shared + dense attention + `lm_head`): roughly `~6–10 GB` of raw active weights read across the cluster per decode step depending on non-expert precision (BF16 vs FP8) and expert reuse.
- At **`1.09 TB/s` aggregate LPDDR5X** across 4 Sparks (`~850–950 GB/s` achievable sustained):
  - **Single-user `B = 1` without DSpark** hits a hard LPDDR5X bandwidth ceiling quickly — **which makes DSpark (`gamma = 7`, `M = 8` verify) extraordinarily high-value for `B = 1`**, because verifying 8 tokens reads the active weights **once** while exploiting Blackwell's massive idle FP4 compute!
  - **Batched serving (`B = 16..64+`)** amortizes every single dense weight read across `B` sequences and every routed expert read across all tokens hitting that expert (`B × 10 / 512`), turning the huge FP4 ridge point into **massive aggregate throughput**!
- Meanwhile, across **43 layers**, if each layer executes 3–4 unhidden RoCEv2 AllReduces (`~130–172` collectives/step):
  - At `15 µs` per collective → `2.0–2.6 ms` pure network overhead.
  - At `80 µs` per collective (unoptimized NCCL / un-tuned switch) → `10–14 ms` pure network overhead!
  - That single contrast shows why **Phase-0 RoCEv2 benchmarking + minimizing/hiding collectives** is make-or-break.

---

## 2. Concrete Adaptation Axes (What Needs Changing + Open Tradeoffs)

Below are the **7 specific subsystems/decisions** that must change from `ernie55-volta`. For each, we state what breaks or changes, and the **open design questions** for Gemini 4 Neon to resolve after Phase-0 measurements.

### Axis 1: Build System & ISA (`sm_70` x86_64 → `sm_121` ARM64)
- **What breaks:** `CMakeLists.txt` pins `sm_70`, x86 `-march=native`, and CUDA 12.9 Volta flags. All inline PTX `mma.sync.aligned.m8n8k4` (`hmma_m8n8k4`) in `gemm_fp16.cu`, `moe_nvfp4.cu`, `hca_attn.cu`, and `mla_dsa_attn.cu` is Volta-only.
- **What changes:** Target `sm_121` / `sm_121a` (Blackwell GB10) on ARMv9.2 (`aarch64`) with current CUDA Toolkit / CUTLASS / cuBLASLt.
- **Open questions to measure:**
  - Native `cuBLASLt` / `CUTLASS` SM120/SM121 FP4 & FP8 GEMM performance vs custom persistent Blackwell kernels at ERNIE's skinny decode shapes (`M = 1, 8, 16, 32, 64`).
  - Attention kernels (`HCA` `D = 512` dual-bank + `attn_sink`, `MLA` `D = 576/512` sparse `2,176` keys): FlashAttention-style Blackwell MMA (`mma.sync` / `tcgen05` / WMMA / CUTLASS) vs Volta's hand-written `m8n8k4`.

### Axis 2: Precision Policy — Native `BF16` + `NVFP4` + Optional Non-Expert `FP8`
- **What breaks:** `ernie55-volta` downcast all BF16 non-experts to `FP16` because V100 has no BF16 Tensor Cores.
- **What changes:**
  - Use native **`BF16`** as the clean lossless baseline (matching ERNIE 5.5's exact checkpoint dtype — eliminates FP16 overflow/underflow quirks!).
  - Routed experts are already stored as **ModelOpt `W4A16_NVFP4`** (group-16 E2M1 + E4M3 scales) — Blackwell executes native hardware NVFP4 Tensor Cores!
- **Open tradeoffs to benchmark & parity-check:**
  - **Routed MoE precision:** Native hardware **`W4A4` (dynamic group-16 FP4 activation quantization)** vs **`W4A8`** vs **`W4A16` (BF16 activations)** across `M = 1, 8, 16, 32, 64, 1024`. At `B = 1..8`, LPDDR5X weight reads dominate (so `W4A16` vs `W4A4` may have similar decode speed, while `W4A4` shines in prefill and large-batch decode!). Measure BOTH speed AND logit parity!
  - **Non-expert weight compression (`17.97 GiB` BF16):** Reading 18 GB of BF16 non-experts at `273 GB/s × 4` costs ~16 ms/step alone if unsharded/uncompressed! Evaluating selective **blockwise `FP8` (e.g., block-128 FP8)** on large dense linear projections (`wq_b`, `wo_a`, `wo_b`, `fc1/fc2`, `shared`, `lm_head`, Layer 0 MLP) cuts dense weight traffic **2×** — while keeping sensitive small layers (`mHC`, norms, router gates, attention sinks, `c128` compressor) in lossless `BF16`/`FP32`. Gate any FP8 conversion strictly on cosine/logit parity against BF16!
  - **KV Cache Precision:** With ~65+ GB/node free, lossless **`BF16` KV** easily fits huge context (including native 1M!), though **`FP8` KV** can still double attention bandwidth on long-context decode (`273 GB/s`!). Measure attention latency at 32K / 128K / 512K / 1M before deciding.

### Axis 3: World Size `8 → 4` & ERNIE 5.5 Sharding Changes
- **What breaks (`src/common/config.h` `static_assert`s!):**
  - `kWorldSize`: `8 → 4` (no `kQuadSize` / `kNumQuads` hierarchy).
  - `kVocabPerRank`: `201,216 / 4 = 50,304` (exact, divisible by 128).
  - `kDenseInterPerRank` (Layer 0): `14,336 / 4 = 3,584`.
  - `kHcaLocalHeads`: `64 / 4 = 16` heads/node.
  - **`kHcaLocalGroups` (`wo_a`):** `8 / 4 = 2` output groups/node! *(In `ernie55-volta`, `8/8 = 1` collapsed `wo_a` into a single GEMM. On 4 Sparks, each node owns **2 independent `[T, 4096] × [1024, 4096]^T` groups** producing `[T, 2048]` local `o_lora`, gated by `2048` local gate dims, followed by `wo_b [4096, 2048]`!)*
  - `kMlaLocalHeads`: `64 / 4 = 16` heads/node.
- **Open parallelism tradeoffs (THE central design choice for Gemini 4 Neon!):**
  1. **Routed MoE: `TP=4` vs `EP=4` vs Hybrid:**
     - `TP=4`: Every node holds `1/4` of all 512 experts (`512` inter rows/node), runs **1 AllReduce in the `2048`-dim latent space** per MoE layer (`4 KB/tok` in BF16!), has **zero load imbalance**, and keeps weight layout uniform.
     - `EP=4` (`128` experts/node): Replaces latent AllReduce with All-to-All dispatch & combine in the `2048`-dim latent space. With `top_k = 10` across 4 nodes, a single token hits all 4 nodes `~94.4%` of the time unless co-selected expert replication/placement changes locality (see Paper 1 in `research/`!), and suffers load skew at small `B`, while reading 4× fewer unique expert headers per token! **Measure & model both on your actual RoCEv2 latencies and LPDDR5X BW!**
  2. **`fc1_latent_proj`, `fc2_latent_proj`, and `shared_experts`:**
     - On Dual-Quad, sharding these 4-way within each NVLink2 quad saved VRAM and avoided QPI.
     - On 4-node RoCEv2, **sharding `fc1` adds an extra network AllGather (`+42` RoCEv2 round-trips/step!)**, whereas **replicating `fc1`** (only `~16 MB/layer × 42 = 0.67 GB` total in BF16 — trivial in 128 GB!) eliminates **42 network collectives completely**!
     - Compare the exact trade-off: **extra LPDDR5X read bytes** (replicated) vs **extra RoCEv2 latency** (sharded) for `fc1`, `fc2`, `shared_experts`, and `draft.main_proj`!
  3. **Counting & Minimizing RoCEv2 Sync Points Per Layer:**
     - Audit every single collective per layer (`VHA-AR` `[T, 16, 512]`, `wo_b/o_proj` `[T, 4096]`, MoE `routed` `[T, 2048]`, `fc2+shared` `[T, 4096]`, plus `DSA` indexer `int32` AllGather and 1-AllGather sampler). Every saved or overlapped RoCEv2 hop multiplies by `43` layers!

### Axis 4: Multi-Node Distributed Runtime & RoCEv2 Collective Transport
- **What breaks:** `src/runtime/runtime.{h,cu}` (1 process, 8 NUMA threads) and `src/comm/collectives.{cuh,cu}` (CUDA P2P + host-RAM bounce) only work inside a single host.
- **What changes:** Move to a **4-node SPMD process model** (e.g., Rank 0 runs the HTTP/SSE server + continuous-batching scheduler and broadcasts compact step descriptors `[tokens, pos, slots, page_updates]` to Ranks 1..3 over low-latency RDMA/TCP, while all 4 ranks execute symmetric GPU compute + collectives).
- **Open transport & overlap questions to benchmark in Phase 0:**
  - **Raw `libibverbs` / `rdma-core` (one-shot flat 3-peer RDMA Write / Write-with-Imm) vs `NCCL` over RoCEv2 vs `NVSHMEM` / `UCX`:** On 4 nodes connected via a 200GbE RoCEv2 switch, measure small-message (`4 KB .. 256 KB` decode) latency AND large-message (`1 MB .. 32 MB` prefill) sustainable throughput! One-shot custom RoCEv2 verbs often slash small-message decode latency dramatically compared to generic multi-node ring/tree NCCL.
  - **Dual PCIe Gen5 x4 ConnectX-7 paths:** Verify how your switch cabling and OS interfaces map to the onboard ConnectX-7 dual PCIe Gen5 x4 links (single 200GbE port vs dual-port striping/bonding, actual practical ceiling ~100–200 Gbps/node). Check switch **PFC (Priority Flow Control)**, **ECN**, and **MTU (4096 / 9000)** — misconfigured RoCEv2 switch flow control causes silent packet drops and catastrophic tail latency!
  - **Grace Unified Memory + RDMA / GPUDirect (`DMA-BUF`):** Because Grace CPU and GB10 GPU share coherent LPDDR5X, benchmark whether registering unified/GPU-accessible memory directly with `ibv_reg_mr` (or `ibv_reg_dmabuf_mr`) achieves zero-copy NIC↔GPU RDMA — and measure the exact cache-coherency / memory-fence overhead between Blackwell SMs and ConnectX-7 DMA!
  - **CUDA Graphs vs RDMA Collectives:** Decide between (a) segmented CUDA Graphs separated by ultra-fast host-posted `ibv_post_send` + busy-poll CQ, (b) GPU-initiated / GPUDirect Async (`DOCA GPUNetIO` / `NVSHMEM`) inside full-layer CUDA Graphs, or (c) persistent-kernel / host-stream overlap. **Measure host launch + CQ poll overhead vs GPU-initiated overhead first!**
  - **Overlap Hiding (Paper 1 `eq:swap` + Ping-Pong Prefill):** Because ConnectX-7 NIC DMA runs asynchronously without occupying Blackwell SMs, **2-microbatch ping-pong prefill** (Compute MB `B` on SMs while NIC transfers MB `A` over RoCEv2) and **decode branch hiding** (running `shared_expert` / `gate` / `q_up` concurrently with RoCEv2 AllReduce!) are even more valuable than on V100!

### Axis 5: Context Length, KV Pool & Prefix Cache Scaling
- **What changes:** On 8× V100, we squeezed 569K pooled KV tokens into `6.69 GiB/GPU`. On 4× DGX Spark (`~65–70+ GB/node` free after weights), you can easily allocate **native `1,048,576` (`1M`) single-user context AND multi-million-token pooled KV capacity** with `64–256+` prefix snapshot slots!
- **Preserve:** Keep the 128-token paged KV layout (exact 1:1 with HCA `c128`), radix prefix cache, SWA snapshot save/restore, prior-turn snapshot recycling, and the **HCA prefill flat-KV staging fix** (`34f59b1`)!

### Axis 6: Single-User (`DSpark`) vs High-Batch (`B = 16..64+`) Operating Regimes
- **DSpark at `B = 1`:** On 273 GB/s LPDDR5X, DSpark (`gamma = 7`, `M = 8` target verify) is potentially a **massive single-user multiplier** — verify the exact step-time ratio `T(M=8) / T(M=1)` on your Sparks! If `T(M=8) ≈ 1.15× T(M=1)` while accepting `3.3–4.5` tokens/step under `T = 1.0, top_p = 0.95`, single-user decode jumps **~3×**!
- **Batched Serving (`B = 16..64+`):** Keep the continuous-batching scheduler, discrete decode batch buckets, expert-major batched NVFP4 MoE, and the **1-AllGather GPU stochastic sampler (`src/kernels/sampler_gpu.cu`)** — at `4` ranks × `64` top candidates = `256` global candidates, the entire cluster's sampling collective at `B = 64` is only a few kilobytes in **one** RoCEv2 round-trip!
- **Scheduler Tuning:** Benchmark mixed prefill+decode workloads at `B = 8, 16, 32, 64` to find the sweet spot for chunked prefill size and prefill-vs-decode interleaving on your 4-Spark fabric.

### Axis 7: Power, Thermals & Reproducibility Discipline
- Document sustained clocks, GPU temperatures, and switch link error counters (`ethtool -S` / `perfquery` / `rdma statistic`) alongside every benchmark.
- Keep `temperature = 1.0, top_p = 0.95` enforced across all serving & benchmark modes.

---

## 3. Mandatory Phase-0 Hardware Probe Suite (Build & Run Before Designing)

Before finalizing the Quad DGX Spark architecture, have Gemini 4 Neon write and run these **7 small standalone microbenchmarks** (modeled after [`bench/`](../bench/)) on your live 4-Spark cluster:

1. **`probe_01_mem_bw.cu`:** Per-node LPDDR5X streaming Read, Write, Copy, and Strided/Gather bandwidth (checking `cudaMalloc` vs `cudaMallocManaged` vs pinned host allocations on Grace+GB10).
2. **`probe_02_sm121_gemm.cu`:** Exact ERNIE 5.5 shapes (`4096×4096`, `5120×1024`, `50304×4096`, MoE `512×2048` & `2048×512` across 10 active experts) comparing **`BF16`**, **`FP8`**, **`W4A16_NVFP4`**, and **`W4A4_NVFP4`** across `M = 1, 8, 16, 32, 64, 512, 1024` (measure both TFLOPS and achieved LPDDR5X GB/s!).
3. **`probe_03_unified_coherency.cu`:** Latency and bandwidth of Grace CPU ↔ Blackwell GPU shared-buffer flag polling, zero-copy metadata reads, and cache-coherent NIC buffer visibility.
4. **`probe_04_roce_p2p.cu`:** 4-node switched ConnectX-7 RoCEv2 point-to-point & 3-peer simultaneous ping-pong latency and unidirectional/bidirectional bandwidth across `64 B, 4 KB, 16 KB, 64 KB, 256 KB, 1 MB, 4 MB, 16 MB, 32 MB` — comparing `libibverbs` (CPU-pinned vs GPU/DMA-BUF) vs `NCCL`, and checking single-port vs dual-port ConnectX-7 behavior + switch PFC/ECN counters!
5. **`probe_05_roce_allreduce.cu`:** 4-node AllReduce & AllGather & All-to-All latency across exact ERNIE 5.5 payloads:
   - `16 KB` (`M=1` / `M=2` latent), `32 KB` (`M=8` latent `2048` BF16), `64 KB` (`M=8` hidden `4096` BF16), `128 KB` (`VHA` `M=8`), `256 KB`–`512 KB` (`B=64` hidden/latent), `8–16 MB` (prefill `T=1024`).
6. **`probe_06_rdma_compute_overlap.cu`:** Measure how much of a `1 MB..16 MB` RoCEv2 transfer AND a `32 KB..256 KB` decode AllReduce hides cleanly behind concurrent SM_121 Tensor Core GEMMs (both LPDDR5X bandwidth contention and SM contention!).
7. **`probe_07_graph_vs_verbs.cu`:** Measure exact step overhead of segmented CUDA Graphs + host `ibv_post_send`/poll vs non-graphed launch vs GPUDirect Async / NVSHMEM across 43 synthetic layers.

Once those 7 numbers are on the table, the optimal Quad DGX Spark design will practically fall straight out of the physics!
