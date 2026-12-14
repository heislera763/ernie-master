# Representation choices in distributed inference

Research drafts and exact example checks, 13 December 2026

The common question is whether changing which quantities a program represents can change the best attainable use of constrained resources. Both studies specify a target, an admissible class of algorithms, a lower bound and an explicit algorithm. The two targets are different. Results on the linear numerator do not imply a precision law for softmax.

## Reading order

1. **Feedback in Distributed Attention** studies exact recovery of a projected softmax output after context shards have produced local summaries. Start with Sections 1–3 for the representation and assumptions, Section 5 for the counterexamples and Section 6 for the experimental design. Section 4 derives the throughput program. Appendix A treats a formal finite-field analogue.
2. **Cancellation in Linear Attention** studies simultaneous restrictions on score and summary dimensions in a linear numerator. Section 3 gives matching precision bounds at reciprocal score fractions. Section 4 proves an obstruction to generalizing by simple interpolation. Section 5 compares direct tensor pricing with the support argument and explains the limits of both.

## What survived adversarial review

| Question | Finding | Scope or failure test |
|---|---|---|
| Can a planner solve each edge independently? | The minimizers can violate the required refinement relation. | Fixed tree, independent open summaries and limited feedback. Additional routes or side information require a new model. |
| Can a nonlinear protocol bypass grouping? | The smooth converse extracts a compatible set of groups even if the protocol never names them. | Exact recovery with a fixed finite schedule. A separate counting proof treats sufficiently large finite fields. |
| Is scheduling alone responsible for improvement? | Example II isolates the effect of an intermediate representation. Example III isolates the effect of mixing. | Synthetic service periods. Exposed overhead can erase the entire saving. |
| Does grouping always save coordinates? | Direct sums of head subspaces give no savings. | A useful negative control. Verify numerical rank and the cost of basis changes in any implementation. |
| Is a mixed linear factorization automatically preferable? | A positive additive price gives the cheaper pure route a matching bound up to rounding. | Investigate simultaneous resource limits before investing in a mixed kernel. |
| Can a score and a summary branch both shrink at exact equality? | The kernel argument excludes this over a field. Approximation and modular correctness with intermediate denominators change the answer. | The specified two-branch model excludes arbitrary circuits. |
| Does one precision bound address both forms of error? | A shared sequence of dimensions gives sharp bounds in two arithmetic models when the score width divides the token count. | Real errors are coefficient errors. Denominator exponents do not specify arithmetic formats or packet lengths. |
| Can the recurrence be used at all widths? | At three tokens and three features with two score channels, it allows five summary channels. The actual limiting minimum is seven. | A determinant obstruction rules out five and six. A construction attains seven in the limit. |
| Does arithmetic tensor geometry add anything? | Comparing small errors with divisibility led to the shared precision question and construction. The direct rectangular bound is vacuous at an informative test point. | The proofs use classical tools. Priority, exclusive dependence on a new theorem and measured performance gains remain unestablished. |

## Reproduce the example checks

Use a C11 compiler. Run these commands in the extracted directory. The text files contain the expected outputs. None of the programs uses a GPU, network connection or external library.

```sh
set -eu
for program in attention_check linear_check hierarchy_check
do
    cc -std=c11 -O2 -Wall -Wextra -pedantic "$program.c" -o "$program"
    "./$program" > "$program.actual"
    diff -u "$program.txt" "$program.actual"
done
```

- `attention_check.c` enumerates four-head partitions and compatible pairs, and uses cardinality representatives for the symmetric eight-head case. It checks rational mixtures and supporting inequalities. It assumes the proved nesting condition.
- `linear_check.c` tests coefficient identities, squared norms, two projections and modular residuals in the two smallest constructions. In the source, J names the projector and p indexes the power of two being tested.
- `hierarchy_check.c` tests every matrix unit at four shapes in both arithmetic models. Across the eight runs this gives 778 basis evaluations. It checks the residual locations and amplitudes, summary subspace restriction, squared error and, where applicable, modular agreement. Each test uses small fixed dimensions to keep signed integer intermediates in range.

The programs check the examples. The claims about arbitrary algorithms and all dimensions depend on the proofs.

## Build the papers

The two LaTeX sources are self-contained. They use pdfLaTeX, Latin Modern, the AMS packages, geometry, booktabs, microtype, TikZ and hyperref. All diagrams are drawn in LaTeX. The bibliographies are inline.

```sh
set -eu
for paper in Feedback-in-Distributed-Attention Cancellation-in-Linear-Attention
do
    for pass in 1 2 3
    do
        pdflatex -halt-on-error -interaction=nonstopmode "$paper.tex"
    done
done
```

## Next decisive comparisons

For communication, allow the competing planner all feasible placements, concurrent transmission and the same query batching. Reject any proposal whose exposed work exceeds its saved service. Report single-stream latency and saturated completion period separately.

For arithmetic, the first unresolved question is whether the cost of amplification can be linked to a realistic finite-precision error or memory bound under specified rounding, rescaling and reuse. Compare both pure contraction orders and an equally provisioned approximation. The proofs here allow arbitrary exact linear maps inside each branch. A practical result needs their implementation costs.
