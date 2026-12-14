# GPU inference engine review

**Assignment for the agent with access to the private engine**

Find a change to the representation of an intermediate result that could remove work from a real inference path. The most interesting outcome is a code-specific idea the papers did not anticipate. If the engine already implements the useful ideas, show where and explain what still limits it.

This is an exploratory review. Begin with the local source and any existing traces. Keep private code and data local. Return a proposed experiment and the smallest patch outline. The handoff itself requests no changes to the engine, external uploads or live GPU runs.

## Reading priorities

**Start with one token and two papers.** Read the sections below alongside the producer and consumer code. Use the [ranked research guide](research/README.md) for page references, checks and stopping conditions. Skip the proof sections unless the proposed optimization depends on them.

1. **[The Geometry of Inference Revisited](research/papers/Geometry-of-Inference-Revised.pdf#page=12)** is the first engineering read. Use §§7.1–7.4 to find exposed communication or duplicated dispatches. On a single GPU, jump straight to Appendix C on p. 21 and trace a layout through a fork and join.
2. **[Precision and Data Movement in Linear Attention](research/papers/Precision-and-Data-Movement.pdf#page=16)** is the first numerical read. Start with §9. Identify one place where accumulator precision, stored precision and transmitted precision could differ. Read §§5–6 only after identifying the consumer.

**Change the order when the code warrants it.** If multiple devices split a context and one owner consumes the projected result, start with [Feedback in Distributed Attention, §6](research/papers/Feedback-in-Distributed-Attention.pdf#page=10). If the engine actually uses an unnormalized multilinear path, prioritize [Arithmetic Tensor Geometry as a Test for Inference Algorithms, §§2–4](research/papers/Arithmetic-Tensor-Certificates.pdf#page=2) for the research question. The two remaining notes are background.

## First pass

1. Identify the actual operator, hardware targets, execution model, precision policy and ownership of persistent state. Distinguish single-stream decode from prefill and batched serving. A dual-island topology is a useful stress case if the engine supports it. Derive the topology from available evidence.
2. Trace one dependent token from the producer of a large intermediate to its last consumer. Include pointer offsets, strides, casts, stores, peer copies, readiness flags, fences and any later reuse. Cite the relevant file paths and symbols. Mark any timing you cannot establish as unknown.
3. Ask at each expensive boundary **what is the least information the next consumer must recover, and by when?** A tensor used only for a sum, a tensor used later with arbitrary weights, and a tensor used to update persistent state have different answers.
4. Pick the most plausible route below. Compare against the best existing route, including fusion or relocation if legal. Try to disprove the new idea before suggesting implementation.

| Evidence in the engine | First experiment | Where to look |
| --- | --- | --- |
| A permutation, swizzle or pack reappears at a fork or residual join | Choose producer and consumer layouts together across a small graph | [Layout probe](probes/README.md#layout-search) |
| Wide partials spill or cross a link before an additive reduction | Compare encoding in the producer epilogue with encoding after a narrow store | [Sum-only probe](probes/README.md#sum-only-transfer) |
| Context is split and a single owner consumes projected attention | Test whether projection before transport actually removes independent coordinates | [Experiment 3](EXPERIMENTS.md#3-context-sharded-softmax) |
| Several selected experts live behind the same slow boundary | Count distinct remote destinations per token and replay sets of replicas | [Experiment 4](EXPERIMENTS.md#4-routed-experts) |
| The engine really computes a multilinear numerator or a bilinear state update | Compare contraction order, state refresh and channel lower bounds | [Experiment 5](EXPERIMENTS.md#5-linear-or-recurrent-state) |

## What to return

- **Lead finding.** Give the current producer → representation → consumer chain, with source locations. State what can safely disappear or change. Include a competing explanation for why it might be slow.
- **Up to three ideas, ranked.** For each research-inspired idea, tie a paper section to a code symbol and name the assumption that makes the transfer plausible. Give the mechanism, preconditions, strongest control, a resource calculation and one result that would kill it. Include one idea inferred from the engine itself if the evidence warrants it. Do not force a research connection.
- **One experiment worth running.** Identify the exact switch point, reference path, proposed data layout or pseudocode, correctness oracle, workload sweep, timing boundary and rollback. Report effects on bytes, arithmetic, synchronization and live state separately.
- **Rejected ideas.** Name any theorem or proposed optimization invalidated by the engine's semantics. Explain why. If no idea survives, give the smallest additional measurement that would resolve the main uncertainty.

## Local materials

Run `sh check.sh probes` for the two new CPU examples or `sh check.sh` for all C examples. The complete checks need a POSIX environment with a C11 compiler supporting 128-bit integers, libm, mktemp and diff. No GPU, model, service or network connection is needed. The [research index](research/README.md) identifies the relevant paper sections, text sources and tools.

The papers are theoretical drafts. They establish results under particular assumptions. They contain no measurements of the private engine. In particular the arithmetic tensor checker cannot certify a general softmax implementation, a model-quality tradeoff or a GPU speedup.
