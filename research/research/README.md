# Ranked research guide for the GPU agent

The priority here is the chance of finding a useful change in a low-level engine. No performance measurements of this engine are available in the papers. The strongest mathematical result and the most immediately actionable engineering result are different.

## 1. Start with the actual dependency chain

**[The Geometry of Inference Revisited](papers/Geometry-of-Inference-Revised.pdf#page=12)** · §§7.1–7.4, pp. 12–15 · [Appendix C, p. 21](papers/Geometry-of-Inference-Revised.pdf#page=21)

This is the broadest engineering lead. A kernel can run faster without releasing the next token any earlier. Follow one activation from the last producer write to the first dependent read. Include queues, fences, shared links and extra consumers.

- **Single GPU or fused kernels.** Read Appendix C first. Find a fork at which two readers independently undo a layout choice. Test whether selecting orientations jointly, or absorbing a permutation in fixed weights, removes either conversion. Check that the scales and tail elements follow the same mapping. Try the [layout probe](../probes/README.md#layout-search).
- **Unequal interconnects.** Use §7.2 to identify which direction is exposed. If a transfer finishes before the other input to its consumer arrives, reducing that transfer alone may save no dependent latency. Check steady-state contention separately.
- **Routed experts.** Read §7.3 before ranking replicas by frequency. If a token crosses once per destination group, replicating every selected expert behind that boundary can remove a send that several individually popular replicas leave intact.

**Bring back** one producer, one consumer, one removable operation and a calculation of how much of it is exposed. If the engine already coalesces it, identify the next remaining cost.

## 2. Look for an avoidable rounding or materialization boundary

**[Precision and Data Movement in Linear Attention](papers/Precision-and-Data-Movement.pdf#page=16)** · §9, pp. 16–17 · [§§5–6, pp. 7–11](papers/Precision-and-Data-Movement.pdf#page=7)

The portable insight is to price the result the consumer actually needs. In §9.2, halving the score count still produces a 1,024-byte packet under the specified recovery contract. A different case saves 256 bytes per query but needs 168 uses just to break even on a 42 KiB setup transfer over that same link.

Find a wide partial sum written to narrow storage, read back, then combined. Check whether the first cast can move after cancellation, whether the reduction can stay in registers, and only then whether a new format earns its packing cost. Use the [sum-only probe](../probes/README.md#sum-only-transfer). If the next operation independently weights the partials, the simple sum-only codec is inapplicable.

**Bring back** the actual types at accumulation, spill, wire and final consumption, plus a counterexample or error budget. The theorem's specific bit counts apply only to its constructions.

## 3. Promote this to first place for context-sharded softmax

**[Feedback in Distributed Attention](papers/Feedback-in-Distributed-Attention.pdf#page=10)** · §6, p. 10 first · [§§2–3.2, pp. 2–4](papers/Feedback-in-Distributed-Attention.pdf#page=2)

Check who owns the context, the projection weights and the final output. If the projection blocks for a candidate head group have independent column spaces, grouping gives no exact value-coordinate saving in the paper's model. Stop that branch there. If overlap exists, compare the saved reply bytes with feedback, extra projection traffic and the exposed round trip. The worked example leaves only 1.005 μs for extra overhead at its assumed rates.

**Bring back** an actual rank or a justified structural argument and a break-even calculation. A numerical approximation needs its own quality budget. Ordinary head sharding alone does not establish the required context split.

## 4. Highest priority for exploratory mathematics

**[Arithmetic Tensor Geometry as a Test for Inference Algorithms](papers/Arithmetic-Tensor-Certificates.pdf#page=1)** · pp. 1–4 and [pp. 9–10](papers/Arithmetic-Tensor-Certificates.pdf#page=9)

Read the two rows of Table 1 together. At width 512, a planar witness excludes nine ordinary score channels even though the other two displayed tests give no positive bound. At width 4,096 under another precision allocation, the grouped matrix argument forces 128 where that planar witness forces five. This is a reason to keep both methods.

The most transferable research question is whether the same representation can satisfy all the consumer requirements that appear affordable one at a time. Write down which indices must agree, which arguments can mix locally and which errors are allowed. Only use the [checker](ATG-Research-Kit/README.md) if §2 matches the operator. A softmax, adaptive codec or empirical tolerance on a few traces generally requires a separate derivation.

**Bring back** either a valid exclusion, a more general engineering hypothesis, or the first mismatched assumption. Label these outcomes distinctly. Read the proof on pp. 6–9 if adapting the grouped bound.

## Background only

- [Cancellation in Linear Attention](papers/Cancellation-in-Linear-Attention.pdf#page=7), §5, pp. 7–8. Open when a reduced-width two-path approximation relies on large cancelling intermediates.
- [Pricing Unequal Tensor Factorizations](papers/Pricing-Tensor-Factorizations.pdf#page=3), §§3–4, p. 3. Open when two algebraic branches have different per-term costs. Its dense transposition example has a restricted cost model.

## Full-text sources and tools

The LaTeX files are searchable plain text. Use the table to locate the corresponding proofs and code after choosing a lead.

| When it is useful | Paper | Source and tools |
| --- | --- | --- |
| Unequal links, shared bottlenecks, layouts or experts | [The Geometry of Inference Revisited](papers/Geometry-of-Inference-Revised.pdf), §§7–8 and Appendix C, then §2 | [Text](layout/Geometry-of-Inference-Revised.tex) and [layout probe](../probes/README.md#layout-search) |
| Separate computation, memory, rounding and communication | [Precision and Data Movement in Linear Attention](papers/Precision-and-Data-Movement.pdf), §9, then §§3–6 | [Text](Precision-Supplement/Precision-and-Data-Movement.tex) and [price calculator](Precision-Supplement/README.md) |
| Sharded softmax and projected output | [Feedback in Distributed Attention](papers/Feedback-in-Distributed-Attention.pdf), §6, then §§2–3 | [Text](Inference-Research-Sources/Feedback-in-Distributed-Attention.tex) and [partition checks](Inference-Research-Sources/README.md) |
| Three competing ways to evaluate an unnormalized numerator | [Arithmetic Tensor Geometry as a Test for Inference Algorithms](papers/Arithmetic-Tensor-Certificates.pdf), §§1–4, then pp. 9–10 | [Text](ATG-Research-Kit/Arithmetic-Tensor-Certificates.tex), [offline calculator](ATG-Research-Kit/ATG-Calculator.html), [C verifier](ATG-Research-Kit/README.md) |
| Background on what a narrower hybrid can cost | [Cancellation in Linear Attention](papers/Cancellation-in-Linear-Attention.pdf), §§2–5 | [Text](Inference-Research-Sources/Cancellation-in-Linear-Attention.tex) and [coefficient checks](Inference-Research-Sources/README.md) |

## Reproduction

From the package root run `sh check.sh`. It builds in temporary directories and runs the two handoff probes, three earlier example programs, the precision supplement and the C verifier tests. For optional checks on the offline calculator follow [its own instructions](ATG-Research-Kit/README.md). Its command-line comparison uses Node.js and a DOM substitute.

The papers and tools are research material. The ATG result uses a [mathematics preprint](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex). No claim of historical priority, formal proof verification or universal advantage is intended. The C tests check stated examples and arithmetic only.
