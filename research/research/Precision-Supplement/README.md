# Precision and Data Movement in Linear Attention

Theoretical study, December 13, 2026

This directory contains the complete LaTeX source of the paper, a C11 calculator, four C11 checks, and expected text outputs. The paper derives its support inequalities and defines the construction, so the earlier study is optional reading. No GPU, model checkpoint or network is required.

## Try the calculator

```sh
cc -std=c11 -O2 -Wall -Wextra -pedantic price.c -o price
./price 512 128 2 32 2 16 18
```

Arguments in order

| Parameter | Interpretation |
|---|---|
| N | Token count |
| d | Feature dimension |
| g | Tokens per score channel, with g dividing N |
| m | Leading block side, giving h = d² − m² summary channels |
| L | Number of construction levels, with m g^L ≤ d |
| p | Target exponent in the modular model, divisible by L |
| j | Target absolute error 2^(-j) in the real model |

The last two arguments specify separate arithmetic experiments. Neither is an input datatype. The calculator reports saturation minima only where the theorems apply. With padding or too few score channels to apply the summary theorem, the affected bit counts are upper bounds from the explicit construction. The real product and read counts refer to the separated evaluation model. The shared cache line reports a dimension under a reconstruction requirement. Different address schedules, fusion and storage formats need separate treatment.

Reproduce the fixed-width comparison in Table 2 with

```sh
./price 128 128 2 32 1 16 18
./price 128 128 2 32 2 16 18
```

Reproduce the separate interfaces in Table 3 with

```sh
./price 512 128 2 64 1 16 18
./price 512 128 2 32 2 16 18
./price 512 128 2 8 4 16 18
```

The calculator reports bits. Divide by 8 for bytes or 8,192 for KiB. For each comparison, include only the operations actually paid by the chosen placement. For instance, a reusable summary sent once and a score packet per query have different frequencies. Actual transfer sizes may include alignment, metadata and padding.

## Reproduce every check

On a Unix-like system with a C11 compiler, a POSIX shell, mktemp and diff, run

```sh
sh check.sh
```

The script builds temporary executables and compares their output against the files in expected. Set CC to select another compiler. The C sources can also be compiled individually with the command shown in each file.

| Program | What the check establishes |
|---|---|
| work_check.c | Checks the rank-one decoder basis, sparse elimination and a reconstructed dense response. Evaluates the work and state formulas. |
| rounding_check.c | Uses integer arithmetic for binary ties to even, the six restricted sweeps, earlier lower-bound probes and the final failing precision in 138 cases. |
| smith_check.c | Checks cache and score image sizes for the construction using disjoint supports. Exhaustively distinguishes the smallest example. |
| summary_check.c | Checks normalized output ranks over the binary field in both orientations. Enumerates all input parities of a short-context counterexample. |
| price.c | Prints analytic costs for a specified construction. The test uses the first command above. |

The rounding sweep fixes exact input values even at very small tested precisions. At the pass point and its immediate predecessor the inputs are representable. Its 19-bit example is for a subset with a restricted range. Proposition 1 covers the full unit-ball input model with precision-dependent probes. There the two-level example at error 2^(-18) needs 29 significant bits for separate floating-point rounding. The 21-bit code assumes access to the accurate values before that rounding. Sending a residue of an already damaged value does not repair the lost precision.

The tests check examples and arithmetic. They do not prove the results for arbitrary encoders or measure hardware performance.

## Rebuild the manuscript

Use pdfLaTeX with Latin Modern, geometry, AMS packages, booktabs, microtype, TikZ and hyperref. All references and the figure are inline.

```sh
for pass in 1 2 3
do
    pdflatex -halt-on-error -interaction=nonstopmode Precision-and-Data-Movement.tex
done
```
