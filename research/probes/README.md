# Two small CPU experiments

Run these from the `probes` directory. Both use plain C11. Run `sh ../check.sh probes` for the supplied checks.

## Layout search

A local change to the layout of an activation may eliminate a transpose on one path and create two conversions elsewhere. The exact small-graph solver lets you ask where a conversion belongs when only two orientations are legal per node. It implements the binary model in Appendix C of *The Geometry of Inference Revisited* by enumerating assignments in Gray order.

```sh
cc -O2 -std=c11 -Wall -Wextra -pedantic layout.c -o layout
./layout < fork.layout
./layout < fixed.layout
```

In the first graph, two downstream mismatches cost two units each. Paying three units once at the shared boundary brings the minimum to three. In the second, a hard constraint fixes the shared producer, and the minimum returns to four. The units are arbitrary. These examples demonstrate when two locally sensible decisions can be jointly expensive.

**Input.** The first line gives the number of vertices and edges. Each remaining row gives `u v required_xor cost`. Lines may have a trailing # comment. Vertex 0 always has orientation zero. Use an edge from 0 with cost −1 to fix any other vertex to either orientation. A parity of 0 prefers equal orientations. A parity of 1 prefers opposite orientations. A mismatch incurs the specified cost, with −1 making a mismatch illegal. Vertex numbers begin at zero. Output edge numbers begin at one, counting only data rows after the header.

**Mapping.** Make a vertex for each binary choice such as native versus lane-permuted tile order. Map each allowed kernel pair to its compatibility rule. Charge a paid edge once for the actual operation, using one additive unit throughout, such as bytes crossing one bottleneck. A reusable conversion may need a shared intermediate vertex. Avoid charging it again per reader. Use integer weights no larger than 10^12. Confirm a kernel can consume each proposed orientation without changing block-scale indexing, strides, aliasing, output layout or numerical semantics.

**Limits.** Up to 22 vertices including vertex 0, 1,024 edges, 511 bytes per line including line termination. Time grows exponentially with free binary choices. The solver checks all 2^(n−1) assignments even with hard constraints. It returns 0 for a solution, 1 for inconsistent hard constraints and 2 for bad input or an internal error. A two-choice model with parity costs cannot express arbitrary asymmetric kernels or more than two layouts. The default all-zero comparison is illustrative. Price the engine's actual starting assignment. Elapsed time requires a separate schedule.

## Sum-only transfer

```sh
cc -O2 -std=c11 -Wall -Wextra -pedantic sum_only.c -o sum_only
./sum_only
```

A producer has computed x = 4096 and another y = −4095.625 exactly. The consumer needs their sum, 0.375. Rounding to binary16 first turns y into −4096. The subsequently encoded sum is zero. Instead, directly round each wide value to the nearest multiple of 1/256, using ties to even. Send the low 12 bits of the resulting integer. The receiver adds the codes modulo 4096, interprets the result as a centered signed integer, then divides by 256. This recovers 0.375 exactly in this example.

For K addends and quantization step Δ, the rounding error of the sum is at most KΔ/2. A sufficient condition for a centered b-bit residue to decode without a wrap error is

```text
|true sum| + KΔ/2 < 2^(b−1) Δ.
```

The probe uses K = 2, Δ = 1/256, b = 12 and integer ticks of 1/1024. It tests 2,060,478 input pairs whose sum stays within the safe range. The largest direct error is four ticks. A deliberate violation maps +8 to −8. This ambiguity is undetectable from the code alone. If the producer cannot establish a safe final range or an independent guard before destructive encoding, keep the wide path. Input error from the original accumulation needs its own budget.

The source uses 32-bit C variables to model 12-bit symbols and simulates binary16 rounding only on the tested input range. It does no physical packing. Two contiguous 12-bit symbols occupy three bytes before padding. One symbol in a 16-bit lane saves nothing against FP16 traffic. Always compare plain FP32, a fused ordinary reduction, and an ordinary quantizer with equal error and actual transfer sizes. Count packing, range metadata, extra registers, fallback frequency and consumer decode.

This experiment transfers only to additive consumers with a known final range. Intermediate nonlinearities, per-source scaling after encoding, independent reads, separate gradient-like uses or arbitrary later multipliers can invalidate it. Its b denotes wire bits. The ATG checker uses b for an unrelated fractional grid exponent.
