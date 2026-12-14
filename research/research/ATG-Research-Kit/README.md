# Arithmetic Tensor Geometry as a Test for Inference Algorithms

This package reproduces the two lower bounds in the accompanying paper. It runs offline. It needs neither a GPU nor model weights.

## Fastest way to use it

Open **ATG-Calculator.html** in a browser with JavaScript and BigInt support. Select the first paper witness. Keep the 512-feature example and switch ordinary scores from 9 to 10. With 9 the planar test rules out every allowed choice of factors. With 10 the displayed tests leave the question open. Return to 9 and select the same witness with centers on the edges. That looser geometric estimate misses the exclusion.

Select the 4,096-feature example. At 127 ordinary scores the grouped matrix test excludes the proposal. At 128 it reaches equality. This is a useful reminder to run the competing tests.

A positive decision is always **excluded under the assumptions**. An unresolved decision permits further investigation. Each witness depends only on dimensions, arithmetic allowances and a few proof parameters. The calculator reports certified lower bounds, so a stronger witness may exist. If the geometric method is inapplicable to your operation, skip it.

## Which operation is being tested?

The target is the coefficient tensor of the scalar wᵀVᵀKq for arbitrary K and V with N rows and d columns, and arbitrary q and w of length d. The candidate is a sum of products of bilinear forms in three pairings.

| Width | First factor | Second factor |
| --- | --- | --- |
| r | q, K | V, w |
| t | q, V | K, w |
| h | q, w | K, V |

The combined coefficient array Z must lie on the grid 2⁻ᵇ. Discard integer multiples of 2^Q coefficientwise. The remaining Frobenius error may be at most 1/E times the target norm. The scaled residue uses Q+b bits. This is a specification on the entire coefficient array. Neither Q nor b alone specifies a packet size, a kernel precision or an output error on a particular model. Nonlinear decoding, softmax and a restricted workload can change the question.

## Command line and tests

Build with a C11 compiler supporting signed 128-bit integers, such as GCC or Clang on x86-64 Linux. Only the C standard library and libm are needed.

```sh
cc -O2 -std=c11 -Wall -Wextra atgcheck.c -lm -o atgcheck
./atgcheck
./atgcheck 4096 512 9 4096 512 2 62 256 40 11 35 6 38
./atgcheck 4096 4096 4 4096 4096 7 57 256 40 11 34 6 37
./atgcheck 4096 4096 127 4096 4096 7 57 256
sh test.sh
```

The command takes N d r t h b Q E, optionally followed by x y o l k. All inputs are integers. N and d are positive, E is at least 2. These and all widths are capped at 1,048,576. At least one of r, t, h must be nonzero. The ranges for b and Q are 0 through 4,096 and 1 through 4,096, respectively. The last five arguments select a rectangle of width x and height 2y, hub o and summary centers l and k on the horizontal midline. Use 1 ≤ x ≤ 1,000, 1 ≤ y ≤ 500, 0 ≤ o ≤ x, 0 ≤ l ≤ k ≤ x. All other positions are fixed in Section 4.

With the last five inputs omitted, the proposal search uses x=100 and tries 100 half-heights and integer midline positions. Its best rectangle can differ from the one printed in the paper. The search is deliberately finite. The C output includes an explicit command to check the chosen placement. The program returns status 0 for either modeled outcome and 2 on invalid arguments. Read the RESULT line to distinguish the two.

The test script compiles a fresh binary and checks 20 valid cases and 14 invalid argument lists. Optional commands for undefined-behavior checks and the JavaScript comparison follow. The latter uses Node.js with a small DOM substitute and a previously compiled ./atgcheck.

```sh
CFLAGS="-O1 -fsanitize=undefined -fno-sanitize-recover=all" sh test.sh
node check-calculator.cjs
```

## What is verified?

- The pinned cut uses a conservative upper bound of 2/E on the term ε divided by the square root of 1−ε². This slightly weakens the formula in Section 5.
- The grouped test uses exact integer cross-products for every divisor of d in the theorem's range. The C program stops at the first exclusion. The calculator computes the maximum lower bound over the divisors.
- The planar test uses a scale of 2^20 and rational branch weights with denominator 2^28. Repeated directed squaring encloses logarithms. Integer bisection encloses distances. The displayed margin in the C program is an exact lower bound in units of 2^−40 when the gap and θ are positive. Floating-point weights need only suggest a good rational distribution.
- The calculator tests other ordinary widths by bisection on its selected rectangle. A rejection at one width also rules out every smaller width by padding with zero terms. Finite precision can make the lower bound conservative.
- The included checks test arithmetic and controls. They do not formally verify the mathematical proofs or the underlying preprint.

## Rebuilding the manuscript

The single LaTeX source uses Latin Modern, amsmath, amsthm, booktabs, microtype, TikZ, geometry and hyperref. Compile twice for references.

```sh
pdflatex -halt-on-error Arithmetic-Tensor-Certificates.tex
pdflatex -halt-on-error Arithmetic-Tensor-Certificates.tex
```

The external theorem source is OpenAI's [Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex), source blob 0a77d073455e0aad605714aed0fc009598b633a6. The paper identifies the precise results used. The tool implements this particular application. It does not attempt to compute a spectral functional on an arbitrary input tensor.

