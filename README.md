# ERNIE 5.5 Flash Bare-Metal Engine — Quad DGX Spark Handoff

> **Purpose:** Complete engineering handoff, philosophy, theoretical research kit, and working bare-metal C++20/CUDA reference codebase (`ernie55-volta`) for adapting a surgical single-model **ERNIE 5.5 Flash** inference engine to a **Quad NVIDIA DGX Spark (4× GB10 Grace Blackwell, `sm_121`) cluster connected via RDMA / RoCEv2 on a 200GbE switch**.
>
> **Important Scope Note:** This package deliberately **does not do the Quad DGX Spark design work for you.** It lays out the original engineering philosophy, exact ERNIE 5.5 mathematical & API contract, what our reference engine does on 8× V100 Dual-Quad NVLink2, the theoretical research papers that guided our optimizations, and a structured map of **what changes and what tradeoffs to measure first** on Quad DGX Spark over switched RoCEv2.

---

## Target Model

This engine is purpose-built for **ERNIE 5.5 Flash** (`Ernie5_5_MoeForCausalLM` — 43-layer hybrid MoE, 512 routed experts / 10 active + shared expert, 37 HCA `c128` + 6 MLA/DSA layers, mHC, VHA, SiTU, Multimax, 3-stage DSpark speculative decoding, native 1M context):

- **Exact checkpoint we run:** [`dealignai/ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4) (`~170.3 GiB`, 74 safetensors shards — ModelOpt `W4A16_NVFP4` group-16 routed experts + lossless `BF16` non-experts)
- **Upstream base model:** [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16)
- **Sibling MXFP4 variant (optional comparison):** [`dealignai/ERNIE-5.5-Flash-Preview-UNCENSORED-MXFP4`](https://huggingface.co/dealignai/ERNIE-5.5-Flash-Preview-UNCENSORED-MXFP4)

*(Per DealignAI's model card: credit [DealignAI](https://huggingface.co/dealignai) and link back to the model repository when hosting or building derivatives.)*

---

## Reference Numbers Achieved on 8× Tesla V100-SXM2-32GB

Why build a bare-metal single-model engine from scratch instead of fighting a generic Python inference stack? On 8× 2017-era Volta GPUs split across an awkward Dual-Quad NVLink2 + PCIe Gen3 x8/QPI topology (`250 W` cap, `999 MHz` HBM2 OC, lab-recommended stochastic sampling `T = 1.0, top_p = 0.95`, `reasoning_effort = high`):

| Regime | Measured Result (`ernie55-volta`) | Notes |
|---|---|---|
| **Single-User Decode (`B = 1`, DSpark `gamma = 7`)** | **127–151 tok/s** (stochastic `T=1.0`); **211–232 tok/s** @ 32K–131K high-accept | ~3.5×–4× faster than Python/SGLang PP2×TP4 on the same hardware |
| **Pure Batched Decode CUDA Graph (`B = 32` / `B = 64`)** | **~1,000 tok/s** (`B = 32`) / **1,402–1,451 tok/s** (`B = 64`) | Continuous batching + single-AllGather GPU stochastic sampler (`125 µs` at `B = 64`) |
| **End-to-End 64-Worker Serving (Mixed Prefill + Decode)** | **~1,050+ aggregate output tok/s**; **~8,585 total tok/s** w/ shared prefix | 128-token paged KV + radix prefix cache + Cold-Prefix Leader Coalescing |
| **Footprint** | **~16k LOC** pure C++20/CUDA, zero Python, zero PyTorch, zero NCCL | Single static GPU arena, zero runtime `cudaMalloc`, native BPE + HTTP/1.1 SSE |

> **Why prefill feels slower at 64 active workers:** Once 64 concurrent slots are actively decoding, every continuous-batching iteration spends most of its GPU cycles stepping the saturated `B = 64` decode batch and interleaving chunked prefill slices (`2 × 1,024` tokens) for newly arriving prompts. Individual prompt TTFT stretches under saturation, while aggregate cluster output climbs above **1,050–1,450 tok/s** because weight reads amortize across all 64 sequences. On Quad DGX Spark (where LPDDR5X is `273 GB/s` per node but FP4 Tensor Core compute is enormous), this batching effect is **even stronger** — see [`handoff/04_DGX_SPARK_ADAPTATION_MAP.md`](handoff/04_DGX_SPARK_ADAPTATION_MAP.md).

---

## Package Layout & Recommended Reading Order

Hand this entire repository (or zip) directly to your **Gemini 4 Neon** agent along with [`AGENT_PROMPT.md`](AGENT_PROMPT.md).

| Order | File / Directory | What It Covers |
|---|---|---|
| **0** | [`AGENT_PROMPT.md`](AGENT_PROMPT.md) | Copy-paste starter prompt for Gemini 4 Neon (enforces Phase-0 microbenchmarking before any design or coding) |
| **1** | [`handoff/01_PHILOSOPHY_AND_METHODOLOGY.md`](handoff/01_PHILOSOPHY_AND_METHODOLOGY.md) | The 7 core engineering invariants: single-model surgical focus, measure-first discipline, zero-Python/zero-malloc runtime, parity oracles, theory honesty, lab sampling policy |
| **2** | [`handoff/02_ERNIE55_MODEL_AND_CONTRACT.md`](handoff/02_ERNIE55_MODEL_AND_CONTRACT.md) | Complete ERNIE 5.5 Flash mathematical specification, checkpoint layout, subtle implementation traps, chat template, tool calling, reasoning modes, and sampling contract |
| **3** | [`handoff/03_VOLTA_ENGINE_WALKTHROUGH.md`](handoff/03_VOLTA_ENGINE_WALKTHROUGH.md) | Guided tour of every subsystem in `src/`, `bench/`, and `tests/`; what is portable vs Volta-specific; hard-won bugs already solved |
| **4** | [`handoff/04_DGX_SPARK_ADAPTATION_MAP.md`](handoff/04_DGX_SPARK_ADAPTATION_MAP.md) | Hardware bottleneck inversion (8× V100 → 4× GB10 `sm_121` + switched ConnectX-7 RoCEv2), open architectural tradeoffs, and Phase-0 hardware probes to run first |
| **5** | [`handoff/05_THEORY_TO_SILICON_GUIDE.md`](handoff/05_THEORY_TO_SILICON_GUIDE.md) | How the 6 theoretical research papers mapped onto our 5 optimization pillars, what got disproved/rejected, and which theorems gain *more* leverage on Quad DGX Spark |
| **6** | [`ARCHITECTURE.md`](ARCHITECTURE.md) + [`src/`](src/) + [`bench/`](bench/) + [`tests/`](tests/) | The complete, working, verified `ernie55-volta` reference engine (pure C++20/CUDA, `34f59b1`) |
| **7** | [`research/`](research/) | Complete theoretical research kit: all 6 PDFs + LaTeX sources + standalone CPU C probes + `START-HERE.md` + `EXPERIMENTS.md` |

---

## Quick Verification of the Included Research Probes (No GPU Needed)

The theoretical research kit includes standalone C11 CPU verification tools that compile and run on any Linux box (x86_64 or ARM64/Grace):

```bash
cd research && sh check.sh
```
