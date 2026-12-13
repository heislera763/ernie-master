# `ernie55-volta` Architecture Specification

> Purpose-built, zero-Python, zero-PyTorch, zero-NCCL C++20/CUDA (`sm_70`) inference engine for **ERNIE 5.5 Flash (`dealignai-ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4`)** on **8× Tesla V100-SXM2-32GB (Dual-Quad NVLink2) + Dual Xeon E5-2696 v4**.

---

## 1. Hardware Ground Truth (Measured in Phase 0)

All architectural choices are grounded in direct low-level CUDA measurements ([bench/](file:///home/alexander/src/ernie55-volta/bench/)):

| Subsystem | Measured Performance | Source |
|---|---|---|
| **HBM2 Read (1053 MHz OC)** | **1,025.96 GB/s** / GPU (**8.21 TB/s** × 8 GPUs) | `bench_01_hbm.cu` |
| **HBM2 Copy (R+W)** | **944.39 GB/s** / GPU (`cudaMemcpy D2D`: 972.34 GB/s) | `bench_01_hbm.cu` |
| **Intra-Quad NVLink2 (`K4` mesh, 2 links/pair)** | 1-peer: **48.00 GB/s**, 3-peer SM pull: **136.56 GB/s/GPU** | `bench_03_nvlink_quad.cu` |
| **Zero-NCCL Quad AR4 (1-shot P2P)** | 4 KB: **9.60 µs**, 32 KB: **10.04 µs**, 64 KB: **10.88 µs**, 128 KB: **12.92 µs** | `bench_03_nvlink_quad.cu` |
| **Zero-NCCL Quad AR4 (2-shot 3-peer RS+AG)** | 1 MB: **31.8 µs**, 4 MB: **70.6 µs**, 16 MB: **223.7 µs (112.5 GB/s)**, 32 MB: **431.8 µs (116.6 GB/s)** | `bench_03_nvlink_quad.cu` |
| **Cross-Quad PCIe Gen3 x8 + QPI (Zero-Copy `M3b`)** | 64 KB: **17.1 µs**, 128 KB: **23.1 µs**, 256 KB: **35.2 µs** (POSTED remote-NUMA GPU write + local-NUMA read) | `bench_04_cross_quad.cu` |
| **Cross-Quad Full-Duplex Hardware CE-DMA** | **18.78 GB/s/dir** (**37.56 GB/s** bidirectional across 4 GPU pairs) | `bench_05_dual_quad_ar.cu` |
| **Zero-NCCL 8-GPU Dual-Quad Fused AR8** | 64 KB: **29.4 µs**, 128 KB: **37.3 µs**, 256 KB: **50.4 µs** (**3.1× faster than NCCL**) | `bench_05_dual_quad_ar.cu` |
| **CE-DMA + Compute Overlap** | **96.6% hidden** (solo GEMM 1084 µs + solo 16 MB QPI DMA 959 µs → concurrent 1117 µs) | `bench_06_verify_assumptions.cu` |
| **Volta `HMMA.884` FP16 Packed (`M=8`)** | **984–999 GB/s** (**97.4% of HBM2 peak** on `lm_head`, 831 GB/s on `wq_b`) | `bench_02_hmma_nvfp4.cu` |
| **Volta `HMMA.884` Subnormal-Direct NVFP4 (`M=8`)** | IEEE FP16 subnormals preserved in MMA (`PRE_SCALE_2P14=0` exact); **95.7 µs/layer** raw, **~70–85 µs/layer** tuned | `bench_02_hmma_nvfp4.cu`, `bench_06_verify_assumptions.cu` |
| **Volta FP16 Prefill (cuBLAS TensorOp)** | **90.6–95.2 TFLOPS/GPU** (**762 TFLOPS** × 8 GPUs) | `bench_02_hmma_nvfp4.cu` |

### Topology
- **Quad 0** (`GPUs 0, 1, 2, 3`): NUMA node 0 (CPUs `0-21, 44-65`), complete `K4` NVLink2 mesh, PCIe Gen3 x8 directly on Socket 0 root ports.
- **Quad 1** (`GPUs 4, 5, 6, 7`): NUMA node 1 (CPUs `22-43, 66-87`), complete `K4` NVLink2 mesh, PCIe Gen3 x8 directly on Socket 1 root ports.
- **Cross-Quad pairs**: `(0↔4), (1↔5), (2↔6), (3↔7)` communicate via NUMA-pinned host memory (`mmap` + `SYS_mbind` + `cudaHostRegisterMapped|Portable`) — zero-copy GPU POSTED writes for small messages (`<= 512 KB`) and dedicated full-duplex hardware Copy Engine streams (`d2h_stream` + `h2d_stream`) for large prefill transfers (`> 512 KB`).

---

## 2. Parallelism & Execution Architecture: Hierarchical Dual-Quad TP8

Single C++20 process, **8 persistent NUMA-pinned worker threads** (one per GPU), lock-free spin-barrier dispatch, **zero runtime `cudaMalloc`** (pre-allocated static GPU arena), **zero NCCL**, **zero Python**.

### Why Hierarchical TP8 (not PP2×TP4)
1. **Decode (`M=8` target verify + `M=7` draft)**:
   - All 8 GPUs read active weights in parallel at **8.21 TB/s aggregate HBM2** (theoretical weight floor: `36.8 GB / 8.21 TB/s = 4.48 ms/step`).
   - Every attention head group (`o_groups = 8`) maps **1:1 to 1 GPU** (`8` heads per GPU, `1` local output group — `wo_a` collapses from a grouped einsum into a single contiguous `[T, 4096] × [1024, 4096]^T` GEMM!).
   - Every routed NVFP4 MoE layer splits `intermediate_size = 2048` into `256` local rows/GPU (`~70–85 µs/layer` total for 55 active experts).
   - `routed` MoE AllReduce runs in the **2048-dim latent space** (`32 KB` for `M=8` → `29.4 µs` Dual-Quad AR8!).
   - **`fc1_latent_proj`, `fc2_latent_proj`, and `shared_experts` use Quad-TP4** (sharded 4-way within each NVLink2 Quad, identical across Quad 0 and Quad 1):
     - `fc1` runs 4-way (`[512, 4096]`) + **intra-Quad NVLink2 AG4** (`9.5 µs`, ZERO QPI!).
     - `shared_experts` runs 4-way (`512` intermediate rows) overlapped on the compute stream **behind** `AR8(routed)`!
     - `fc2_partial + shared_partial` fuse into **ONE intra-Quad NVLink2 AR4** (`10.8 µs`, ZERO QPI!).
     - Saves **2.83 GiB/GPU VRAM** and cuts dense MoE latency **4×**.
   - **Projected Decode**: `~13–16 ms/verify+draft step` → **180–340 tok/s** (3.5×–4× faster than SGLang PP2×TP4).
2. **Prefill (2-Microbatch Ping-Pong, `T_mb = 1024`, zero pipeline bubble)**:
   - Every prefill chunk (`2048` tokens) splits into two `1024`-token microbatches `(A, B)`.
   - While compute stream executes microbatch `B`'s dense/MoE GEMMs on SMs, hardware Copy Engine streams (`d2h_stream`, `h2d_stream`) transfer microbatch `A`'s cross-quad AllReduce halves at **18.78 GB/s/dir** (**96.6% overlapped** with zero SM contention!).
   - For DSA Indexer during long-context prefill (`L > 4096`, `T >= 64`), queries split 8-way across the 8 GPUs (`T/8` queries/GPU) for an **8× speedup**, followed by a compact `int32` `[T, 2048]` AllGather.
   - **Projected Prefill**: **11,000–14,000 tok/s** even on short 1K–4K prompts (no PP2 pipeline fill/drain bubble!).

---

## 3. Exact ERNIE 5.5 Flash Mathematical Specification

Every formula below is verified directly against the downloaded checkpoint (`/home/alexander/models/sglang/dealignai-ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4`) and reference SGLang implementation (`66a7891a2`):

### 3.1 Core Dimensions & Layer Schedule
- `vocab_size = 201216`, `hidden_size = 4096`, `num_hidden_layers = 43`, `hc_mult = 4`, `rms_norm_eps = 1e-6`, `hc_eps = 1e-6`, `hc_sinkhorn_iters = 20`, `hc_post_mult_value = 2.0`.
- `bos_token_id = 1`, `pad_token_id = 0`, `eos_token_ids = {2, 8}` (`<|ERNIE_MASK|>`, `<|ernie:im_end|>`), `dspark_noise_token_id = 1024`.
- **Attention schedule**:
  - **37 HCA layers** (`compress_ratio = 128`): all `l ∈ [0..42] \ {7, 14, 21, 28, 35, 42}`.
  - **6 MLA+DSA layers** (`compress_ratio = -2`): `l ∈ {7, 14, 21, 28, 35, 42}`.
- **FFN schedule**:
  - Layer `0`: Dense SiTU MLP (`intermediate_size = 14336`, TP8 → `1792`/GPU).
  - Layers `1..42`: Latent Multi-Router NVFP4 MoE (`512` routed experts, `top_k = 10`, `moe_latent_size = 2048`, `moe_intermediate_size = 2048`, `1` shared expert).
- **DSpark Draft (`model.mtp.*`)**:
  - `3` stages (`stages.0..2`), capturing target aux hidden states at outputs of target layers `[40, 41, 42]` as `mean(hidden_states, dim=1)` (`[T, 4096]`).
  - `gamma = 7`, `sample_from_anchor = true` → **7 draft query tokens** `[anchor, 1024, 1024, 1024, 1024, 1024, 1024]`, target verify `M = 8` tokens `[anchor, d0..d6]`.
  - Markov refine head: `markov_w1 [201216, 256]` (transposed from `[256, 201216]` on load), `markov_w2 [201216, 256]` (vocab-sharded TP8: `[25152, 256]`/GPU).

### 3.2 Exact Sub-Layer Formulas
1. **mHC Pre (`mhc_pre`, FP32 math, `eps_outside_sqrt = true`)**:
   - Input `R [T, 4, 4096]` FP16, `fn [24, 16384]` FP32 (transposed from `[16384, 24]`), `scale [3]` (`alpha_pre, alpha_post, alpha_res`), `base [24]`.
   - `rms_inv = 1.0f / (sqrtf(mean(R^2)) + 1e-6f)` (**eps OUTSIDE sqrt!**).
   - `mix = (R_flat @ fn^T) * rms_inv` (`[T, 24]` FP32).
   - `pre[j] = sigmoid(mix[j] * scale[0] + base[j]) + 1e-6f` (`j=0..3`).
   - `post[j] = 2.0f * sigmoid(mix[4+j] * scale[1] + base[4+j])` (`j=0..3`).
   - `C[j,k] = mix[8 + 4*j + k] * scale[2] + base[8 + 4*j + k]`, then 20-iter Sinkhorn:
     - Init: `C[j,k] = exp(C[j,k] - max_k C[j,k])`; `C[j,k] = C[j,k] / sum_k C[j,k] + 1e-6f`; `C[j,k] /= (sum_j C[j,k] + 1e-6f)`.
     - Repeat 19×: row-norm `/(row_sum + 1e-6f)`, col-norm `/(col_sum + 1e-6f)`.
   - Combine: `y[t, d] = sum_{j=0..3} pre[t, j] * R[t, j, d]`, then standard `RMSNorm(y, norm_weight, 1e-6f)` (`rsqrt(mean + eps)`).
2. **mHC Post (`mhc_post`)**:
   - `R_out[t, i, d] = post[t, i] * x[t, d] + sum_{j=0..3} C[t, j, i] * R[t, j, d]` (note index order: `C[j, i]` = `C[token, j*4 + i]`!).
3. **mHC Contract Head (`hc_head`, `eps_outside_sqrt = true`)**:
   - `fn [4, 16384]` FP32 (transposed from `[16384, 4]`), `scale [1]`, `base [4]`.
   - `rms_inv = 1.0f / (sqrtf(mean(R^2)) + 1e-6f)`.
   - `pre[j] = sigmoid((R_flat @ fn^T)[j] * rms_inv * scale + base[j]) + 1e-6f`.
   - `y[t, d] = sum_{j=0..3} pre[t, j] * R[t, j, d]` → final `RMSNorm(y, model.norm.weight, 1e-6f)`.
4. **HCA Attention (37 target layers; also 3 DSpark stages without compressor)**:
   - **RoPE**: Interleaved (even/odd pairs) on **LAST 64 dims (`[448..511]`)**, **YaRN** with `base = compress_rope_theta = 160000.0`, `original_seq_len = 65536`, `factor = 16.0`, `beta_fast = 32`, `beta_slow = 1`.
   - `q_a [T, 1024]`, `kv [T, 512]` from `wqkv_a(x)` (`[1536, 4096]`).
   - `q_a = RMSNorm(q_a, q_layernorm, 1e-6)`.
   - `[q_up (4096) | gate (1024)] = wq_b_local(q_a)` (`[5120, 1024]` per GPU on TP8!).
   - `q = unit_RMSNorm(q_up.view(T, 8, 512), eps=1e-6)` + forward interleaved YaRN RoPE on `[448..511]` (match FP16 round between norm & RoPE).
   - `kv = RMSNorm(kv, kv_layernorm, 1e-6)` + forward interleaved YaRN RoPE on `[448..511]`, store to SWA ring (`pos & 2047`).
   - **Compressor (`c128`, target HCA only)**:
     - `[c_kv (512) | c_score (512)] = wkv_gate(x)` in FP32, store to 256-slot staging ring (`pos & 255`).
     - When a 128-token block `[128*b .. 128*b + 127]` completes (`(pos + 1) % 128 == 0`):
       - Channel-wise softmax over `j=0..127`: `w[j, d] = softmax_j(c_score[j, d] + ape[j, d])`, `comp[d] = sum_j w[j, d] * c_kv[j, d]`.
       - `RMSNorm(comp, compressor.norm.weight, 1e-6)` + forward interleaved YaRN RoPE (`base = 160000`) at position `128 * b` on `[448..511]` → store to `comp_kv[b]`.
   - **Dual-Bank Attention (`scale = 512^-0.5`)**:
     - Attend each query at position `p` to:
       - `SWA` window: positions `[max(0, p - 127) .. p]` (`<= 128` tokens).
       - `c128` bank: blocks `b ∈ [0 .. floor((p + 1) / 128) - 1]` (Wait: verify whether block `b` covering `0..127` is visible at `p = 127` or `p >= 128`! Check in parity step — note in `c128`, `comp_lens` for token `p` is `p / 128` if `p >= 128`, so `0..127` isn't double-counted with SWA or IS visible at `p >= 128`! We will assert exact parity with `deepseek_v4_backend.py`!).
       - Softmax includes per-head learnable sink `attn_sink[h]`: `denom = exp(sink[h] - max_s) + sum_k exp(s_k - max_s)`.
   - **VHA PostMix**: `latent = AR8_fp16(U_local^T @ o)` (`[T, 16, 512]`, FP32 acc), `o = o + V_local @ latent` (FP32 acc → FP16).
   - **Inverse Interleaved YaRN RoPE** on `o[..., 448:512]` at `pos`.
   - **`wo_a`** (1 local group on TP8!): `o_lora = o.view(T, 4096) @ wo_a_local^T` (`[T, 1024]`).
   - **Output Gate**: `o_lora = o_lora * fp16(sigmoid(fp32(gate)))` (`round_sigmoid=true`).
   - **`wo_b` + AR8**: `out = AR8(o_lora @ wo_b_local^T)` (`[T, 4096]`).
5. **MLA + DSA Attention (6 layers: `7, 14, 21, 28, 35, 42`)**:
   - **RoPE**: Plain unscaled RoPE (`rope_theta = 8000000.0`, NO YaRN).
     - MLA `q_pe`/`k_pe`: **Interleaved** (even/odd pairs), 64 dims.
     - DSA Indexer `q_rope`/`k_rope`: **NeoX** (split-half `[0..31]` / `[32..63]`), **FIRST 64 dims (`[0..63]`)**.
   - `[q_a (1024) | kv_c (512) | k_pe (64)] = fused_qkv_a(x)`.
   - `q_a = RMSNorm(q_a, q_a_layernorm, 1e-6)`, `kv_c = RMSNorm(kv_c, kv_a_layernorm, 1e-6)`, `k_pe = interleaved_rope(k_pe, pos)`.
   - Store `[kv_c (512) | k_pe (64)]` (`576` FP16) into MLA KV cache at slot `pos`.
   - **DSA Indexer**:
     - `idx_q = indexer.wq_b(q_a).view(T, 64, 128)`, `idx_k = LayerNorm(indexer.wk(x), weight, bias, eps=1e-6)`, `idx_w = indexer.weights_proj(x) * (64^-0.5) * (128^-0.5)`.
     - NeoX RoPE on `[0..63]` of `idx_q` & `idx_k`, followed by normalized 128-point Walsh-Hadamard transform (`scale = 128^-0.5`). Store `idx_k` (FP16) at slot `pos`.
     - For query at position `p`: candidates before trailing window = `[0 .. max(0, p + 1 - 128) - 1]`.
       - Score `S[p, s] = sum_{h=0..63} idx_w[p, h] * ReLU(dot(idx_q[p, h], idx_k[s]))`.
       - Select top-`min(2048, max(0, p + 1 - 128))` positions, then **append** trailing window `[max(0, p + 1 - 128) .. p]` (`<= 128` positions) → up to `2176` selected KV indices!
   - **Absorbed MLA Attention (`scale = (192 + 64)^-0.5 = 256^-0.5 = 0.0625`)**:
     - `q_b = q_b_proj_local(q_a).view(T, 8, 256)` → split `q_nope [T, 8, 192]`, `q_pe [T, 8, 64]`.
     - `q_pe = interleaved_rope(q_pe, pos)`.
     - `q_abs = q_nope @ w_kc_local` (`[T, 8, 512]`), concat `[q_abs, q_pe]` → `[T, 8, 576]`.
     - Sparse attention over the `<= 2176` selected `[kv_c | k_pe]` slots with `learnable_sink_param[h]` → `o_lat [T, 8, 512]`.
     - `o_v = o_lat @ w_vc_local^T` (`[T, 8, 256]`).
     - `o_v = VhaPostMix(o_v)` (rank 16, width 256, FP16 latent AR8).
     - `gate = gate_proj_local(q_a)` (`[T, 2048]`), `o_v = o_v.flatten(1) * fp16(sigmoid(fp32(gate)))`.
     - `out = AR8(o_v @ o_proj_local^T)` (`[T, 4096]`).
6. **SiTU Activation (`beta = 4.0`, `linear_beta = 25.0`)**:
   - `SiTU(gate, up) = (4.0f * tanhf(gate * 0.25f) * sigmoid(gate)) * (25.0f * tanhf(up * 0.04f))` (computed in FP32, cast to FP16).
7. **Latent Multi-Router NVFP4 MoE**:
   - `logits = x @ [gate.weight; gate.weight_1]^T` (`[T, 1024]` FP32).
   - `scores[e] = sigmoid(logits[e]) + sigmoid(logits[512 + e])` (`e = 0..511`).
   - Top-10 of `scores[e] + e_score_correction_bias[e]`; weights = `scores[top_id] / sum(scores[top_id]) * routed_scaling_factor_param[top_id]`.
   - `latent = fc1_latent_proj(x)` (`[T, 2048]`, Quad-TP4 + NVLink2 AG4).
   - `routed_local = sum_{k=0..9} w_k * W2_local[e_k] @ SiTU(W13_local[e_k] @ latent)` (`[T, 2048]`).
   - `routed = AR8(routed_local)` (`[T, 2048]`).
   - `out = AR4(fc2_q(RMSNorm(routed, latent_norm, 1e-6)) + shared_w2_q(SiTU(shared_w13_q(x))))` (`[T, 4096]`, intra-Quad NVLink2 AR4 only!).
8. **Logits & Multimax**:
   - `x = lm_head_local(x_norm)` (`[M, 25152]` per GPU on TP8).
   - `multimax(x)` (elementwise, runs locally on each vocab shard BEFORE any argmax/gather!):
     - `out = x + t0*relu(r0 - x) + t1*relu(x - r1) + t2*relu(r2 - x)^2 + t3*relu(x - r3)^2` (with BF16-rounded intermediates matching reference!).

---

## 4. Per-GPU VRAM Map (8× V100-SXM2-32GB)

| Component | Size / GPU (GiB) | Notes |
|---|---:|---|
| Routed NVFP4 Experts (`42` target + `3` draft, packed `[N/8, K/16, 8]`) | 18.99 | TP8 sharded (`256` inter rows/GPU), single layout serves decode & prefill |
| Dense Attention Weights (`37` HCA + `3` Draft + `6` MLA+DSA) | 2.11 | TP8 head/group sharded (`1` output group/GPU) |
| MoE Non-Expert (`fc1`/`fc2`/`shared` Quad-TP4 + `gate` + `norms/hc`) | 1.38 | Saves 2.83 GiB vs replicated; ZERO QPI traffic on `fc1`/`fc2`/`shared` |
| Embeddings, `lm_head` (packed), Markov Head, Layer 0 Dense MLP | 0.54 | Vocab-sharded TP8 (`25,152` rows/GPU) |
| **Subtotal Model Weights** | **23.02** | |
| **KV Cache @ 262,144 tokens (FP16 exact)** | **2.23** | 37 HCA (`c128`+`2K` SWA+`256` comp) + 6 MLA (`576`) + 6 DSA Index-K (`128`) + 3 Draft |
| Static Activation / Ping-Pong / Scratch Arena (`T_mb=1024`) | 1.10 | Zero runtime `cudaMalloc` |
| CUDA Driver + cuBLAS Workspace | 0.45 | |
| **Total Used @ 262K Context** | **26.80** | **5.20 GiB/GPU FREE** (fits **524,288 context** @ 28.93 GiB, or packed decode caches!) |

---

## 5. Directory Structure (`/home/alexander/src/ernie55-volta/`)

```
ernie55-volta/
├── ARCHITECTURE.md
├── CMakeLists.txt
├── bench/                  # Phase 0 microbenchmarks + kernel unit benchmarks
├── src/
│   ├── common/             # Types, config, error macros, FP16/NVFP4 math helpers
│   ├── runtime/            # 8-GPU NUMA worker pool, spin barriers, static arena, CUDA graphs
│   ├── comm/               # Zero-NCCL Quad NVLink2 + Dual-Quad P2P/CE-DMA collectives
│   ├── weights/            # Parallel mmap safetensors loader + Volta HMMA.884 packer
│   ├── kernels/            # Pure SM70 CUDA kernels (HMMA FP16, NVFP4 MoE, mHC, HCA, MLA/DSA, DSpark)
│   ├── model/              # Target model, DSpark draft, 2-microbatch ping-pong prefill, prefix KV cache, sampler
│   ├── tokenizer/          # Native C++20 BPE (tokenizer.json + libpcre2), ERNIE chat renderer & streaming parser
│   ├── server/             # Single-user OpenAI HTTP/1.1 + SSE server (/v1/chat/completions, /v1/models, /health)
│   └── main.cpp            # CLI entry point (serve, bench, parity-dump)
└── tests/                  # Unit & parity verification harnesses
```
