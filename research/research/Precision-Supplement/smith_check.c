/*
 * Exact image sizes for the canonical score branch, modulo 2^(p+b).
 * cc -std=c11 -O2 -Wall -Wextra -pedantic smith_check.c -o smith_check
 *
 * Each nonzero Smith entry 2^e contributes p+b-e bits to the image.
 * The verifier exploits disjoint supports rather than forming dense
 * flattenings. For the smallest instance it also enumerates all inputs.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { MAX_D = 128, MAX_N = 512, SIZE = MAX_D * MAX_N };
typedef uint32_t Z;

static void check(int ok, const char *what)
{
    if (!ok) {
        fprintf(stderr, "Failed %s\n", what);
        exit(EXIT_FAILURE);
    }
}

/* Zero-based placement of feature i in token group t. */
static int place(int t, int i, int d, int g, int m)
{
    int block = i / m;
    return (t*g + block%g)*d + (block/g)*m + i%m;
}

/* For N=d=g=2 and b=p=1, each coordinate takes four residues.
 * The coefficients C[k][q][v][w] below are those of 2^b U.
 * Each signature contains all responses on opposing unit inputs.
 * Multilinearity makes equal signatures equivalent for every operand. */
static void exhaust(Z C[4][2][4][2], int kb, int vb, int wire)
{
    Z seen[3][256] = {{0}};
    int count[3] = {0};
    for (int x = 0; x < 256; ++x) {
        Z sig[3] = {0};
        for (int i = 0; i < 4; ++i)
            for (int q = 0; q < 2; ++q)
                for (int w = 0; w < 2; ++w) {
                    Z k = 0, v = 0;
                    for (int j = 0; j < 4; ++j) {
                        Z operand = (x >> (2*j)) & 3;
                        k += operand*C[j][q][i][w];
                        v += operand*C[i][q][j][w];
                    }
                    sig[0] = (sig[0] << 2) | (k & 3);
                    sig[1] = (sig[1] << 2) | (v & 3);
                    if (q == 1) sig[2] = (sig[2] << 2) | (k & 3);
                }
        for (int a = 0; a < 3; ++a) {
            int j = 0;
            while (j < count[a] && seen[a][j] != sig[a]) ++j;
            if (j == count[a]) seen[a][count[a]++] = sig[a];
        }
    }
    check(count[0] == (1 << kb) && count[1] == (1 << vb)
          && count[2] == (1 << wire), "exhaustive enumeration");
    printf("Exhaustive classes K=%d V=%d wire=%d\n", count[0], count[1], count[2]);
}

static void verify(int n, int g, int m, int L, int b)
{
    check(n > 0 && n <= MAX_N && g >= 2 && n%g == 0, "token count");
    check(m > 0 && L >= 1 && L <= 7 && b >= 1 && b <= 32/(L+1), "precision");
    int d = m, r = n/g, p = L*b, bits = p+b;
    for (int j = 0; j < L; ++j) {
        check(d <= MAX_D/g, "feature count");
        d *= g;
    }
    Z C[4][2][4][2] = {{{{0}}}};
    int tiny = n == 2 && d == 2 && p == 1;
    int used[SIZE] = {0}, kbits[SIZE] = {0}, vbits[SIZE] = {0};
    int score = 0, wire = 0;
    for (int t = 0; t < r; ++t) {
        int pos[MAX_D], unit = 0, tail = 0;
        for (int i = 0; i < d; ++i) {
            int a = place(t,i,d,g,m);
            check(a >= 0 && a < n*d && !used[a], "disjoint placements");
            used[a] = 1;
            pos[i] = a;
        }
        /* Injectivity of (t,i) -> pos[i] makes every column of each
         * single-operand flattening have at most one nonzero. Thus the
         * minimum valuation in each nonempty row gives its Smith entry. */
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                int k = pos[i], v = pos[j];
                Z c = i < m ? (Z)1 << b : 1;
                if (tiny) C[k][i][v][j] = c;
                int width = bits;
                while (!(c & 1)) { c >>= 1; --width; }
                if (width > kbits[k]) kbits[k] = width;
                if (width > vbits[v]) vbits[v] = width;
                if (width == bits) {
                    unit = 1;
                    if (i == m) tail = 1;
                }
            }
        /* (K,q) vs (V,w) is one outer product per disjoint group,
         * since c is independent of j. A unit gives one full-width
         * Smith entry, also after restricting the query to e_m. */
        check(unit && tail, "full and restricted unit pivots");
        score += unit*bits;
        wire += tail*bits;
    }
    int kb = 0, vb = 0;
    for (int i = 0; i < n*d; ++i) {
        kb += kbits[i];
        vb += vbits[i];
    }
    check(kb == r*d*bits-r*m*b && vb == r*d*bits, "separate cache bits");
    check(kb+vb == 2*r*d*bits-r*m*b, "combined cache bits");
    check(score == r*bits && wire == score, "score and tail query bits");
    printf("N=%d d=%d g=%d L=%d p=%d b=%d K=%d V=%d total=%d wire=%d bits\n",
           n,d,g,L,p,b,kb,vb,kb+vb,wire);
    if (tiny) exhaust(C,kb,vb,wire);
}

int main(void)
{
    verify(2,2,1,1,1);
    verify(6,3,2,2,3);
    verify(4,2,1,3,2);
    for (int L = 1; L <= 4; L *= 2)
        verify(128,2,128 >> L,L,16/L);
    for (int L = 1; L <= 4; L *= 2)
        verify(512,2,128 >> L,L,16/L);
    return EXIT_SUCCESS;
}
