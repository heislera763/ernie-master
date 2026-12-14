# 05. Theory-to-Silicon Guide (How the Research Kit Applies to Quad DGX Spark)

This repository includes the full theoretical research kit under [`research/`](../research/) (6 papers + LaTeX sources + standalone CPU C probes). Start with [`research/START-HERE.md`](../research/START-HERE.md) and [`research/EXPERIMENTS.md`](../research/EXPERIMENTS.md) for the papers' own methodology.

This guide bridges **theory → what actually worked vs failed on 8× V100 → which theoretical lenses gain even MORE leverage on Quad DGX Spark (4× GB10 over switched RoCEv2)**.

---

## 1. Reading Priorities & Inventory (`research/research/papers/`)

| Priority | Paper | Core Question |
|---|---|---|
| **1 (Immediate Eng.)** | [`Geometry-of-Inference-Revised.pdf`](../research/research/papers/Geometry-of-Inference-Revised.pdf) | Layout co-design across forks/joins, critical-path swapping/overlap (`eq:swap`), exposed vs hidden communication, and co-selected routed expert placement |
| **2 (Immediate Eng.)** | [`Precision-and-Data-Movement.pdf`](../research/research/papers/Precision-and-Data-Movement.pdf) | Separating accumulator, stored, and wire precision; sum-only transfer encodings; cross-rank numerical cancellation vs bandwidth reduction |
| **3 (Context-Split)** | [`Feedback-in-Distributed-Attention.pdf`](../research/research/papers/Feedback-in-Distributed-Attention.pdf) | Distributed softmax communication lower bounds and projection-before-transport when a single context is split across ranks |
| **4 (Exploratory)** | [`Arithmetic-Tensor-Certificates.pdf`](../research/research/papers/Arithmetic-Tensor-Certificates.pdf) | Algebraic/geometric lower bounds & obstruction certificates for multilinear tensor factorizations (strictly non-softmax linear/bilinear forms) |
| **Background** | [`Pricing-Tensor-Factorizations.pdf`](../research/research/papers/Pricing-Tensor-Factorizations.pdf), [`Cancellation-in-Linear-Attention.pdf`](../research/research/papers/Cancellation-in-Linear-Attention.pdf) | Supporting cost pricing and cancellation mechanics |

---

## 2. Scorecard: What Worked vs What Was Rejected on 8× V100

Our 5-pillar prototype (`9f7fa65`) applied these papers rigorously with isolated CUDA-Graph ablations (`ernie55_volta profile`, `bench_07`, `bench_08`):

### What Worked (Verified Wall-Clock Wins Kept in `main`)
1. **Paper 1 (Appendix C — Fork/Join Layout Co-Design + Fusion):**
   - Fused `mhc_post_and_pre_norm` eliminated an entire `[T, 4, 4096]` HBM round-trip at every sublayer boundary (`-67 MB/step`).
   - Fused `vha_apply_v_inv_rope_fp16` eliminated 40 standalone inverse-RoPE passes.
   - Single-AllGather top-64 sampler (`sampler_gpu.cu`) eliminated 3 cross-quad synchronization rounds (`1,370 → 115–238 µs`).
2. **Paper 1 (§7.2 `eq:swap` — Critical-Path Branch Hiding):**
   - Swapping independent branches onto `alt_stream` cleanly hid HCA `kv_norm_rope`, HCA `gate_local` + deferred `c128` `comp_wkv_gate`, MLA `q_b/absorb/rope` behind 8-GPU DSA, MLA `gate_proj`, MoE `router+topk`, and the **entire shared expert (`w13 + SiTU + w2`) behind the MoE latent AllReduce** — cutting `M = 8` verify step latency by ~10% (`22.19 → 20.10 ms`) and `M = 1` decode by `+11.4%`.
3. **Paper 1 (Proposition 1) + Paper 2 (§5 — Least-Information Boundary & Cancellation Audit):**
   - Replaced redundant full-vector syncs before `latent_norm` with a **32-byte scalar `sum_sq` reduction** + local-slice RMSNorm!
   - Audited cross-quad MoE partial cancellation directly on real ERNIE 5.5 activations before deciding wire precision — keeping **exact FP32** on the cross-quad `routed_f32` wire when narrow quantization risked drift.

### What Was Rejected / Disproved on 8× V100 (And Why)
- **Narrow-precision (`FP8`/`INT8`) cross-quad MoE wire:** Cross-quad partial sums exhibited non-trivial cancellation on real activations; because `M = 8` latent payloads were only `32–64 KB` (latency-bound, not bandwidth-bound on QPI), halving wire bytes saved almost zero microseconds while hurting accuracy.
- **Context-Sharded Distributed Softmax Feedback (Paper 3):** Every GPU already held the full sequence KV for its own attention heads under TP8 (`569K` pooled KV tokens), so softmax never crossed a link — no communication to save.
- **Arithmetic Tensor Geometry Factorization (Paper 4):** Applies strictly to unnormalized multilinear/bilinear forms, NOT softmax attention (explicitly noted in `research/START-HERE.md`). We kept it strictly as a negative filter.
- **Co-Selected Expert Replication (Paper 1 §7 / `EXPERIMENTS.md` §4):** Under Dual-Quad TP8, every GPU already held `1/8` of all 512 experts and communicated only in the `2048`-dim latent space (no remote expert dispatch), plus 32 GB VRAM had zero room to duplicate experts.

---

## 3. Why These Same Papers Get *More* Interesting on Quad DGX Spark

Because Quad DGX Spark flips the physics to **273 GB/s LPDDR5X + multi-microsecond switched RoCEv2 + 512 GB abundant memory**, re-evaluate every paper against the new bottlenecks:

### 3.1 Paper 1 (*Geometry of Inference Revisited*) — Highest Immediate Leverage
1. **Critical-Path Hiding Behind RoCEv2 (`§7.2 eq:swap`):**
   - A ConnectX-7 RoCEv2 AllReduce sits in the **multi-microsecond to tens-of-microseconds** range (`~5–30 µs` for decode, `~100–800 µs` for prefill) and uses NIC DMA, **not** Blackwell SMs!
   - Every independent compute branch you schedule concurrently with a RoCEv2 collective (`shared_expert` behind `routed` AR, `gate_proj` behind `VHA` AR, `q_up` behind `kv_norm_rope`, and **2-microbatch ping-pong prefill** overlapping MB `A` RDMA behind MB `B` FP4/FP8 Tensor Cores) directly deletes exposed network latency!
2. **Fork/Join Layout Co-Design (`Appendix C`) for FP4 / FP8 / BF16 Transitions:**
   - On Blackwell `sm_121`, switching between `BF16` activations, dynamic group-16 `NVFP4` quantization, and `FP8` scales at every operator boundary can silently double LPDDR5X traffic if done in separate passes!
   - Co-design producer epilogues with consumer input formats (e.g., fuse RMSNorm/SiTU directly with dynamic FP4/FP8 quantization + scale emission when feeding an FP4/FP8 GEMM so the intermediate never round-trips through 273 GB/s LPDDR5X!).
3. **Co-Selected Routed Expert Placement & Replication (`EXPERIMENTS.md` §4) — Re-Opened by 128 GB/Node!**
   - On V100, VRAM was too tight to even consider expert replication. On Quad DGX Spark (`~65+ GB/node` spare memory!), if your Phase-0 probes make `EP=4` attractive at high batch `B = 32..64`, **you actually have memory headroom to test co-selected hot expert replication**!
   - Remember Paper 1's key warning: *replicating one member of a frequently co-routed pair saves zero remote dispatches* (`R ⊆ S` is required!). Always replay real ERNIE 5.5 routing traces (`EXPERIMENTS.md` §4) before committing to EP vs TP!

### 3.2 Paper 2 (*Precision and Data Movement*) — Twin Leverage (LPDDR5X + RoCEv2)
Ask Paper 2's core question — *"what is the least precision the next consumer actually needs?"* — at **two** boundaries that are both tight on DGX Spark:
1. **The 273 GB/s LPDDR5X Wall:**
   - Separating **stored weight precision** (`NVFP4` routed experts, optional blockwise `FP8` dense non-experts) from **accumulator precision** (`FP32` Tensor Core accumulators) and **residual/norm precision** (`BF16`/`FP32` for mHC, norms, sinks).
   - Testing whether `mHC` residual (`[T, 4, 4096]`) or `KV` cache (`HCA` + `MLA`) benefits from narrower storage at long context, gated strictly by parity checks!
2. **The RoCEv2 Wire (`§5` Sum-Only Transfer + `research/probes/sum_only.c`):**
   - At `B = 32..64` batched decode (`[64, 4096] BF16 = 512 KB`, `[64, 2048] BF16 = 256 KB`) and prefill (`[1024, 4096] = 8 MB`), RoCEv2 transfers become **bandwidth-bound**, NOT just latency-bound!
   - Re-run a cancellation audit on ERNIE 5.5's 4-rank partial sums (`wo_b`, `o_proj`, `routed`, `VHA`). Where cancellation is mild (e.g., VHA or well-conditioned post-projection sums), encoding a narrower sum-only wire representation in the producer epilogue (`FP8` or block-scaled `INT8`) can cut **RoCEv2 payload bytes in half** — whereas where cancellation is severe, keep exact `BF16`/`FP32`! Let the probe decide.

### 3.3 Paper 3 (*Feedback in Distributed Attention*) — Only If Context-Parallelizing 1M Context
- With `~65+ GB/node` free, standard `TP=4` already holds the full 1M-token KV cache for each rank's 16 local heads with zero cross-node attention communication.
- Paper 3 only enters the picture if you later build a specialized **single-request 1M-context prefill/decode Context Parallelism (`CP=4`)** mode where a single prompt's sequence dimension is split across all 4 Sparks to accelerate extreme-context TTFT.

### 3.4 Paper 4 (*Arithmetic Tensor Geometry*) — Disciplined Exploratory Lens
- Do not waste time trying to apply ATG certificates to softmax attention.
- Use [`research/research/ATG-Research-Kit/`](../research/research/ATG-Research-Kit/) strictly as an exploratory filter if investigating algebraic contractions inside **linear/bilinear** ERNIE sub-operators (such as `mHC` 4-stream projections, `VHA` rank-16 cross-head mixing, or `c128` linear score projections) — always demanding a constructive baseline faster than standard Tensor Core GEMMs before writing production code.
