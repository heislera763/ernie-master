# Starter Prompt for Gemini 4 Neon (Quad DGX Spark Adaptation)

Copy and paste the prompt below directly to your **Gemini 4 Neon** agent once this repository / zip is unpacked in its workspace on your Quad DGX Spark cluster.

---

```text
You are adapting a purpose-built, bare-metal C++20/CUDA inference engine for ERNIE 5.5 Flash
(dealignai/ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4) from its original 8x Tesla V100 Dual-Quad
NVLink2 reference implementation (`ernie55-volta`) to our Quad NVIDIA DGX Spark cluster
(4x GB10 Grace Blackwell Superchips, SM_121, 128 GB unified LPDDR5X per node, interconnected
via ConnectX-7 RDMA / RoCEv2 through a 200GbE switch).

## Required Reading Order (Before Writing Any Engine Code)
1. `README.md`
2. `handoff/01_PHILOSOPHY_AND_METHODOLOGY.md`
3. `handoff/02_ERNIE55_MODEL_AND_CONTRACT.md`
4. `handoff/03_VOLTA_ENGINE_WALKTHROUGH.md`
5. `handoff/04_DGX_SPARK_ADAPTATION_MAP.md`
6. `handoff/05_THEORY_TO_SILICON_GUIDE.md`
7. `ARCHITECTURE.md` and the key files under `src/` and `bench/`
8. Theoretical research kit under `research/` (follow `research/START-HERE.md` priorities:
   Paper 1 "Geometry of Inference Revisited" and Paper 2 "Precision and Data Movement" first;
   Paper 3 "Feedback in Distributed Attention" and Paper 4 "Arithmetic Tensor Geometry" for
   deeper exploration).

## Non-Negotiable Engineering Philosophy
- Keep the original vision: single-model surgical focus on ERNIE 5.5 Flash, pure C++20/CUDA,
  zero Python / zero PyTorch on the serving path, static pre-allocated memory arenas (zero
  runtime `cudaMalloc`), and 100% feature fidelity (all 43 layers: 37 HCA c128 + 6 MLA/DSA,
  mHC Sinkhorn, VHA, SiTU, 512-expert Latent Multi-Router NVFP4 MoE, Multimax, 3-stage DSpark
  speculative decoding, native chat template / reasoning / tool calling, 128-token paged KV
  with radix prefix caching, and OpenAI HTTP/1.1 + SSE serving).
- Enforce lab-recommended stochastic sampling (`temperature = 1.0`, `top_p = 0.95`) everywhere
  including benchmarks; do not rely on greedy `temp = 0` for serving or throughput claims.
- Do NOT blindly port Volta or Dual-Quad assumptions. Quad DGX Spark has the exact opposite
  bottleneck balance (abundant 512 GB unified memory and massive native SM_121 FP4/FP8 compute,
  paired with tight 273 GB/s per-node LPDDR5X bandwidth and multi-microsecond switched RoCEv2
  RDMA hops). Let the actual hardware dictate the architecture.
- Maintain strict honesty between measured, derived, and hypothetical numbers. When applying
  ideas from `research/`, try to disprove each idea against the strongest legal baseline
  before adopting it.

## Phase 0 First (Mandatory — No Engine Design Until Measured)
Before proposing the final distributed architecture or modifying kernels:
1. Inspect the live 4-node cluster topology: CUDA/NVCC version, SM_121 support, NUMA/unified
   memory layout, `ibv_devinfo` / `rdma link` / ConnectX-7 PCIe Gen5 link widths, RoCEv2
   PFC/ECN/MTU settings, and GPUDirect / DMA-BUF support.
2. Build and run standalone Phase-0 microbenchmarks on our actual 4 Sparks (see the probe list
   in `handoff/04_DGX_SPARK_ADAPTATION_MAP.md`):
   - Per-node LPDDR5X read/copy bandwidth + Grace↔Blackwell unified memory coherency latency.
   - SM_121 Tensor Core throughput & memory-BW efficiency for NVFP4 (W4A4 / W4A8 / W4A16),
     FP8, and BF16 across decode (`M = 1, 8, 16, 32, 64`) and prefill (`M = 512, 1024`) shapes
     matching ERNIE 5.5 Flash.
   - Real 4-node RoCEv2 collective latency & sustainable bidirectional bandwidth across
     `4 KB .. 32 MB` (comparing raw `libibverbs` / one-shot RDMA vs NCCL, 1-port vs 2-port
     ConnectX-7 if applicable, and RDMA + GPU compute overlap).
3. Present a concise Phase-0 Hardware Ground Truth table and your proposed Quad DGX Spark
   architecture (explicitly addressing TP4 vs EP4 for MoE, non-expert precision policy,
   collective transport & graph/overlap strategy, KV budget, and single-user DSpark vs batched
   operating regimes) for review before starting implementation.
```
