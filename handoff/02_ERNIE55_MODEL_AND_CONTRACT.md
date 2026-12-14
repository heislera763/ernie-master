# 02. ERNIE 5.5 Flash Model & Exact Feature Contract

This document captures the exact model checkpoint, weight format, mathematical subtleties, and API/template contract required for **100% fidelity** on ERNIE 5.5 Flash.

---

## 1. Checkpoint Links & Quantization Layout

- **Production Target Checkpoint:** [`dealignai/ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4)
- **Upstream Base Model:** [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16)
- **Sibling MXFP4 Checkpoint (reference):** [`dealignai/ERNIE-5.5-Flash-Preview-UNCENSORED-MXFP4`](https://huggingface.co/dealignai/ERNIE-5.5-Flash-Preview-UNCENSORED-MXFP4)

### On-Disk Weight Structure (~170.3 GiB across 74 safetensors shards)

| Weight Class | On-Disk Dtype | Details |
|---|---|---|
| **Routed MoE Experts** (`42` target layers + `3` DSpark stages; `512` experts/layer) | **ModelOpt `W4A16_NVFP4`** | `64,512` main + `4,608` DSpark tensors. Packed `uint8` (2 × FP4 E2M1 nibbles/byte), group-16 `FP8 E4M3FN` block scales (`weight_scale`), and per-tensor FP32 `weight_scale_2`. Effective weight formula: `w = e2m1(nibble) * e4m3(scale) * scale_2`. |
| **All Non-Expert Weights** (`17.97 GiB` total) | **Lossless `BF16`** (and `FP32` for small norms/sinks/mHC/APE/scales) | Embeddings, `lm_head`, Layer 0 dense SiTU MLP, all 37 HCA + 6 MLA+DSA attention weights, VHA `U`/`V`, `c128` compressor, MoE router gates, `fc1_latent_proj`, `fc2_latent_proj`, `shared_experts`, `mHC` projections, DSpark `main_proj` & `markov_w1/w2`. |

> **DGX Spark Advantage:** On Volta `sm_70`, we had to downcast lossless `BF16` non-experts to `FP16` and software-unpack `NVFP4` nibbles into `FP16` in registers. On Blackwell GB10 (`sm_121`), **both `BF16` and `NVFP4` are native hardware types** (and `FP8` is also native if you choose to compress large dense non-experts to save 273 GB/s LPDDR5X bandwidth!).

---

## 2. Architecture Summary & Subtle Implementation Traps

Full tensor shapes and layer formulas live in [`ARCHITECTURE.md`](../ARCHITECTURE.md) and [`src/common/config.h`](../src/common/config.h). Below are the **high-risk ERNIE 5.5 Flash subtleties** that silently corrupt logits if misimplemented:

### 2.1 Hyper-Connections (`mHC`, `hc_mult = 4`)
- Residual stream is 4-stream: `R [T, 4, 4096]` (`16,384` flat elements/token).
- **`eps_outside_sqrt = true`** on `mhc_pre` and `hc_head`: `rms_inv = 1.0f / (sqrtf(mean(R^2)) + 1e-6f)` — **NOT** `rsqrt(mean + eps)`!
- **20-iteration Sinkhorn** normalization on the `4 × 4` residual mixing matrix `C`, initialized via row-wise softmax + `1e-6f` additive floor, followed by 19 alternating row/col normalizations with `+ 1e-6f`.
- **Index transpose trap in `mhc_post`:** `R_out[t, i, d] = post[t, i] * x[t, d] + sum_j C[t, j, i] * R[t, j, d]` (note `C[j, i]`, NOT `C[i, j]`).
- Keep `mHC` Sinkhorn math in **FP32** (`hc.fn` matmul can use BF16/FP16 for large `T`, but Sinkhorn & mixing weights must stay FP32).

### 2.2 Hybrid Attention Schedule (43 Layers)
- **37 HCA (`c128`) layers:** all `l ∈ [0..42] \ {7, 14, 21, 28, 35, 42}`.
- **6 MLA + DSA layers:** `l ∈ {7, 14, 21, 28, 35, 42}` (`mla_layer_index = l/7 - 1`).

#### HCA Attention Subtleties (37 target layers + 3 DSpark stages)
1. **RoPE Variant:** **Interleaved** (adjacent even/odd pairs) **YaRN** (`base = 160000.0`, `original_seq_len = 65536`, `factor = 16.0`, `beta_fast = 32`, `beta_slow = 1`) applied to the **LAST 64 dims (`[448..511]`)** of `D = 512`.
2. **Q Unit-RMSNorm:** `q_up [T, 64, 512]` applies **unit-weight** RMSNorm (`eps = 1e-6`), rounds to working dtype (`BF16`/`FP16`), then applies forward interleaved YaRN RoPE on `[448..511]`.
3. **c128 Compressor (target HCA only):**
   - `[c_kv (512) | c_score (512)] = comp_wkv_gate(x)` in FP32.
   - Whenever a 128-token block `[128*b .. 128*b + 127]` completes (`(pos + 1) % 128 == 0`), channel-wise softmax over `j = 0..127` with additive positional bias `comp_ape[j, d]`, followed by `RMSNorm(comp, comp_norm, 1e-6)` and **forward interleaved YaRN RoPE at block-start position `128 * b`** on `[448..511]`.
4. **Dual-Bank Attention (`scale = 512^-0.5`) + Learnable Sink:**
   - Query at `pos` attends to SWA window `[max(0, pos - 127) .. pos]` (`<= 128` tokens) **plus** compressed blocks `0 .. floor((pos + 1) / 128) - 1`, with per-head `attn_sink[h]` included directly in softmax `max` and `denom` (`exp(sink[h] - max_s)`).
5. **VHA PostMix + INVERSE RoPE + Grouped `wo_a`:**
   - Cross-head low-rank mix (`rank = 16` across all `64` heads): `latent = AllReduce(U_local^T @ o)` (`[T, 16, 512]`), `o = o + V_local @ latent`.
   - **INVERSE interleaved YaRN RoPE** applied in-place to `o[..., 448:512]` at `pos`! (Easy to miss; breaks attention output completely if omitted or applied before VHA.)
   - `wo_a` has **`o_groups = 8`** head groups (`8` heads = `4096` dims per group → `1024` LoRA dims per group).
     - *TP8 note:* On 8 GPUs, `8 / 8 = 1` group/GPU (single dense GEMM).
     - *TP4 (Quad DGX Spark) note:* On 4 GPUs, each GPU owns **`2` groups** (`16` heads = `2 × [T, 4096] × [1024, 4096]^T` batched/grouped GEMM, producing `[T, 2048]` local `o_lora`, gated by `2048` local gate values, then `wo_b` `[4096, 2048]`!).
   - Output gate uses `round_sigmoid = true`: compute `sigmoid(fp32(gate))`, round to BF16/FP16, then multiply `o_lora`.

#### MLA + DSA Attention Subtleties (6 layers)
1. **TWO DIFFERENT RoPE LAYOUTS in the same layer (both plain unscaled `base = 8,000,000.0`, NO YaRN!):**
   - MLA `q_pe` / `k_pe` (64 dims): **Interleaved** (even/odd pairs).
   - DSA Indexer `idx_q` / `idx_k` (**FIRST 64 dims `[0..63]`** of 128): **NeoX** (split-half `[0..31]` / `[32..63]`), followed immediately by a **normalized 128-point Walsh-Hadamard transform** (`scale = 128^-0.5`).
2. **DSA Indexer Selection:**
   - `idx_k` uses **LayerNorm** (mean-subtracted + weight + bias, NOT RMSNorm!).
   - `idx_w` scales by `64^-0.5 * 128^-0.5`.
   - Score `S[p, s] = sum_{h=0..63} idx_w[p, h] * ReLU(dot(idx_q[p, h], idx_k[s]))` over prefix `[0 .. max(0, p + 1 - 128) - 1]`.
   - Select top-`2048` prefix indices, then **append** trailing `<= 128` SWA tokens `[max(0, p + 1 - 128) .. p]` → up to **`2,176`** selected keys per query.
3. **Absorbed MLA (`scale = 256^-0.5 = 0.0625`):**
   - `q_abs = q_nope @ w_kc` (`[T, H_local, 512]`), concat `[q_abs, q_pe]` (`576`), sparse attention over `<= 2,176` cached `[kv_c (512) | k_pe (64)]` slots with `learnable_sink_param[h]`, then unabsorb `o_v = o_lat @ w_vc^T` (`[T, H_local, 256]`), then VHA PostMix (`rank = 16`, width `256`), then `round_sigmoid` gate, then `o_proj` + AllReduce.

### 2.3 FFN: SiTU + Latent Multi-Router NVFP4 MoE
- **SiTU Activation** (`beta = 4.0`, `linear_beta = 25.0`):
  `SiTU(g, u) = (4.0 * tanh(g * 0.25) * sigmoid(g)) * (25.0 * tanh(u * 0.04))` in FP32, cast to working dtype.
- **Layer 0:** Dense SiTU MLP (`intermediate_size = 14336`).
- **Layers 1..42:** Latent Multi-Router MoE:
  - Dual router logits `[T, 1024]` FP32 → `score[e] = sigmoid(l[e]) + sigmoid(l[512 + e])` for `e = 0..511`.
  - Top-10 selected by `score[e] + e_score_correction_bias[e]`; weights = `(score[e] / sum_topk(score)) * routed_scaling_factor_param[e]`.
  - **Latent Bottleneck (`2048` dims, half of `4096`!):**
    - `latent = fc1_latent_proj(x)` (`4096 → 2048`)
    - Routed experts operate strictly in `2048 → 2048 → 2048` (`w13`, `SiTU`, `w2`)
    - `routed_norm = RMSNorm(routed, latent_norm, 1e-6)`
    - `out = fc2_latent_proj(routed_norm) + shared_expert(x)` (`2048 → 4096`)

### 2.4 Logits (`Multimax`) & Speculative Decoding (`DSpark`)
- **Multimax** (elementwise piecewise quadratic on logits, runs locally per vocab shard before any gather/argmax):
  `y = x + t0 * relu(r0 - x) + t1 * relu(x - r1) + t2 * relu(r2 - x)^2 + t3 * relu(x - r3)^2` (with BF16-rounded `r`/`t` constants — see `src/kernels/gemm_fp16.cu` and `src/weights/safetensors_loader.cu`).
- **DSpark (`model.mtp.*`):**
  - Captures auxiliary hidden states from outputs of target layers `[40, 41, 42]` as `mean(R, dim=hc_mult)` (`[T, 4096]`), concatenates (`[T, 12288]`), projects via `main_proj` (`12288 → 4096`) + `main_norm`, and injects into 3 draft HCA stages (`256`-slot SWA ring each, NO `c128` compressor).
  - Draft block size `gamma = 7`: queries `[anchor, 1024, 1024, 1024, 1024, 1024, 1024]` attend bidirectionally to committed `<= 128` SWA + all 7 block KVs simultaneously, then pass through a rank-256 Markov refine head (`markov_w1`, `markov_w2`) to emit 7 draft tokens, verified by target in one `M = 8` forward pass!

---

## 3. Chat Template, Reasoning, Tool Calling & Sampling Contract

All chat-template formatting and streaming parsers are already implemented and **11/11 token-for-token verified** against the checkpoint's official `encoding_ernie.py` / `decoding_ernie.py` in [`src/tokenizer/`](../src/tokenizer/):

- **Special Token IDs:** `bos = 1`, `pad = 0`, `eos = {2 (<|ERNIE_MASK|>, 8 (<|ernie:im_end|>)}`, `im_start = 7`, `think_start = 19`, `think_end = 20`, `tool_call_start = 17`, `tool_call_end = 18`, `dspark_noise = 1024`.
- **Reasoning Levels:** `off`, `low`, `medium`, `high` via `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`, or `options.thinking_mode`).
- **Tool Calling:** Full OpenAI `tools` schema rendering, `developer → system` role normalization, `parallel_tool_calls`, and streaming `<tool_call>` JSON parser (`src/tokenizer/tokenizer.cpp`).
- **Lab-Recommended Sampling (Enforced):**
  - Default **`temperature = 1.0`, `top_p = 0.95`**.
  - Reject or override `temperature <= 0` in serving and throughput benchmarks.
  - OpenAI-compatible HTTP/1.1 + SSE endpoints: `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `GET /metrics`.
