# Experiments to adapt to the engine

These are candidate investigations. Choose by source evidence. A change that helps a steady stream of independent requests may delay the next token of a single sequence.

## 1. Move the conversion across a fork

Follow an actual path such as projection → split → two consumers → residual join. Check whether a producer’s output can be written directly in the order used by a downstream vector load, tile or quantizer. Test carrying that order through an intervening elementwise operation. When the permutation affects a persistent tensor, account for every future reader and writer. For fixed weights, a matching offline permutation of their contracted axis can sometimes absorb an activation permutation.

**Try first.** Trace a single tile with uniquely tagged elements from the producer’s registers through shared or device memory and on to the consuming lanes. Include nonmultiple dimensions, partial tiles, tails, strides, per-block scales and zero points. A bijection on values may still break the scale lookup. Use [the layout solver](probes/README.md#layout-search) only for compatible binary choices. Otherwise enumerate the few legal variants directly.

**Model.** Removing a separately materialized conversion of B bytes can remove B logical reads and B logical writes. Device-memory traffic depends on cache residency, transaction shape and fusion. Check whether the new producer adds register spills, barriers, uncoalesced loads or a longer dependency chain. In a persistent loop, replace the conceptual launch boundary with the real queue, flag or fence.

**Control.** Compare the best fused consumer with the best fused producer and inspect any existing prepacked weight layout. Drop the idea if the proposed conversion is already free, already shared across readers or off the limiting path with ample memory headroom.

## 2. Preserve cancellation until the consumer contract is known

Locate a split reduction, partial projection or expert sum. Track where a wide accumulator first becomes a narrower stored value. If a remote contribution still needs its own gate, first ask whether that gate can be applied by the sender with the same semantics. Only a final sum with no independent readers qualifies for the [residue example](probes/README.md#sum-only-transfer).

**Try first.** Compare direct wide accumulation, the current narrowed store, direct encoding in the epilogue, and encoding after the store. Add +A and −A to two partials while keeping the reference sum fixed. Sweep A, quantization ties, wrap boundaries, number of contributors, scale changes and real traces. Include exact adversarial cases in addition to average error. Enforce the engine’s acceptance policy before any timing comparison.

**Control.** A reduction that can remain in wide registers until its last addition avoids transport coding entirely. If a proof of the final range needs another global pass or the consumer needs the individual addends, price that work or abandon this codec. A cheaper alternative may simply be to move the cast past the last cancellation.

## 3. Context-sharded softmax

Start by checking whether context is actually sharded. For a single output owner, inspect the output projection blocks W_h and dimensions d_h. For a head group G, the exact number of coordinates in the combined output subspace is rank of the horizontal concatenation of W_h. Compare with the sum of individual ranks. With full independent columns there is no exact value-coordinate saving from grouping. Shared keys and values do not by themselves establish shared output directions. Approximate numerical rank introduces a separate error contract.

**Baseline.** Reduce stable per-head summaries across fast local peers before sending one summary per head across the slow boundary. For a nonempty shard with maximum score m, keep mass l = Σ exp(score − m) and numerator z = Σ exp(score − m) value. To merge two shards, set M = max(m₁,m₂), rescale both l and z by exp(m_i − M), and add. Divide only at the end. Treat an empty shard as an identity before subtracting maxima. Follow the engine’s convention for a globally masked row. Check whether this hierarchical reduction already exists.

**If projection overlap is real.** Exchange masses, obtain relative normalization within a group, project remotely into a common basis, combine terms there, and return basis coordinates. Nested groupings matter on a reduction tree. Compare a two-site simultaneous exchange of log masses against a return trip carrying normalization ratios. Time the earliest start of the projected work. The exact-real communication theorem assumes independent open summaries, a fixed smooth protocol, bounded feedback and a single root. Stable summaries, metadata, extra owners, shared prefixes or a different protocol can change the physical count.

**Killer control.** The synthetic 96-head case in *Feedback in Distributed Attention*, §6, saves 10,240 return bytes for 380 additional feedback bytes, while its extra dense projection block occupies 168 MiB at two bytes per coefficient. With 10 and 20 decimal GB/s in the respective directions, just 1.005 μs of exposed overhead consumes the nominal saving. Check actual weight residency and compare full-column-rank projections, concurrent ordinary reductions and local projection. These figures come from a worked example with assumed rates.

## 4. Routed experts

First inspect the routing and combine code. If an activation is sent once per distinct remote group and copied locally, let R be the selected experts within one remote group for one token. Replicating a local set S removes that group’s ingress dispatch exactly when R is nonempty and R is contained in S, assuming the scheduler serves all eligible routes locally. Replicating only one member of a frequently co-routed pair can save zero dispatches.

**Small replay.** Six tokens have remote sets {A,B}, {A,B}, {A,B}, {C}, {D}, {}. All four experts cost the same memory. Replicating A alone eliminates zero sends. Replicating A and B eliminates three. A greedy singleton-gain policy may choose C and D, eliminating two. This pattern does not apply to a transport that already sends one independent message per expert. Count return traffic separately.

**Try first.** Extract a trace of destination sets without the token text. Replay candidate sets per directed bottleneck using measured payloads and actual memory limits. Test equal-byte hotness placement, co-selection placement and the unmodified engine on a held-out trace. Include duplicate weight storage, local load imbalance, batch fragmentation, workspace pressure and capacity left for the KV cache. A freed link can move the bottleneck to a single expert’s compute queue.

## 5. Linear or recurrent state

If the target really is VᵀKq, compare ordinary scores, full retained VᵀK, delayed updates and any split path. Charge the state’s construction, refresh, read traffic and actual reuse before invalidation. With a changing prefix, a retained state may need an update after every token. For a gated or decayed recurrence, derive the update and state precision separately. Restrict any theorem application to a matching suboperation.

The ATG test concerns a sum of three types of factorization of the scalar response wᵀVᵀKq. Identify the branches by the pairs (q,K)(V,w), (q,V)(K,w) and (q,w)(K,V). Establish the combined coefficient grid, permitted modular error and Frobenius tolerance. Without all of these, treat the geometry as a source of questions. Its geometric distances are proof parameters, never link latencies. See [the tool guide](research/ATG-Research-Kit/README.md).

**Try to generalize.** Write the target as independent shared indices, then describe the proposed local maps that realize each branch. A nominal shape does not establish such a factorization. Check a pinned index, ordinary rank and a constructive baseline before investing in a geometric witness. A valid rejection removes an entire proposed family. A surviving family still needs an implementation. The tool’s model is intentionally narrow.

## Evidence to return

Use one row for each operation or transfer that differs. Report source references and mark measured, derived and hypothetical values distinctly.

| Boundary or operation | Producer → consumer | Required result and reuse | Bytes per direction or memory tier | Work, conversion and dependencies | What exposes the saving? |
| --- | --- | --- | --- | --- | --- |
| Current path | | | | | |
| Best legal baseline | | | | | |
| Candidate | | | | | |

For a serialized resource sum work sharing that resource. For independent concurrent resources compare service demands by their maximum. Preserve release times and precedence. Do not count a shared uplink independently for every device. Use measured sustainable rates as a model with uncertainty. Avoid adding the cost of work already hidden by overlap. A simple serial break-even estimate is extra setup cost divided by net exposed saving per use, valid only when the latter is positive and the setup remains reusable.

If profiling is later authorized, separate cold initialization, time to first output, dependent decode latency and saturated throughput. Hold the inputs, precision contract, graph capture or persistent execution mode, clocks and placement fixed for each comparison. Report repeatability and tails alongside the median. A critical-path gain that disappears on the held-out workload should be reported as such.
