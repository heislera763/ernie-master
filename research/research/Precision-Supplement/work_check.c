/*
 * Exact sparse checks for the separated linear-attention decoder.
 * cc -std=c11 -O2 -Wall -Wextra -pedantic work_check.c -o work_check
 * All coordinates start at zero. Only O(d) auxiliary space is needed.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { D = 128 };
typedef int64_t Z;

static void check(int ok, const char *test)
{
    if (!ok) {
        fprintf(stderr, "Failed %s\n", test);
        exit(EXIT_FAILURE);
    }
}

/* Free positions of one test summary matrix, and the query vector. */
static Z entry(int i, int j) { return (19*i + 17*j + i*j) % 29 - 14; }
static Z query(int i) { return (11*i + 3) % 23 - 11; }

static void verify(int n, int d, int g, int m, int L, int b)
{
    check(n >= d && d <= D && n <= D && g >= 2 && n%g == 0, "sizes");
    check(m > 0 && L >= 1 && b > 0 && b*L <= 16, "precision");
    int blocks = 1;
    for (int a = 0; a < L; ++a) blocks *= g;
    int active = blocks*m, t = active/g, r = n/g;
    check(active <= d, "active features");
    Z wt[D], dense[D] = {0}, out[D] = {0};
    for (int a = 0; a < blocks; ++a) {
        int depth = 0;
        for (int z = a; z; z /= g) ++depth;
        wt[a] = INT64_C(1) << (b*depth);
    }

    /* For each free position there is one basis element u v^T.
     * Unit pivots come first, corrected diagonal-block pivots second.
     * After deleting the leading block we test triangularity explicitly. */
    int products = 0;
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j) {
            int a = i/m, c = j/m;
            if (!a && !c) {
                Z h = 0;
                for (int z = 1; z < blocks; ++z)
                    h -= wt[z]*entry(z*m+i,z*m+j);
                dense[j] += h*query(i);
                continue;
            }
            dense[j] += entry(i,j)*query(i);
            int corrected = a == c && a < blocks;
            int len = 1 + corrected;
            int row[2] = {i,i%m}, col[2] = {j,j%m};
            Z u[2] = {1,1}, v[2] = {1,corrected ? -wt[a] : 0};
            int pivots = 0;
            Z pairing = 0;
            for (int x = 0; x < len; ++x)
                for (int y = 0; y < len; ++y) {
                    int f = row[x]/m, h = col[y]/m;
                    Z val = u[x]*v[y];
                    /* Every term pairs with at most the same H[i%m,j%m]. */
                    if (f == h && f < blocks) pairing += wt[f]*val;
                    if (!f && !h) continue;
                    if (row[x] == i && col[y] == j) {
                        check(val == 1, "unit diagonal");
                        ++pivots;
                    } else check(corrected && f != h, "triangularity");
                }
            check(pivots == 1 && pairing == 0, "pivot and orthogonality");

            /* Back substitution cancels the two cross-block entries. */
            Z coeff = entry(i,j);
            if (a > 0 && a < blocks && !c) coeff += wt[a]*entry(i,a*m+j);
            if (c > 0 && c < blocks && !a) coeff -= entry(c*m+i,j);
            Z dot = 0;
            for (int x = 0; x < len; ++x) dot += u[x]*query(row[x]);
            Z term = coeff*dot;  /* one variable-by-variable product */
            ++products;
            for (int y = 0; y < len; ++y) out[col[y]] += term*v[y];
        }
    for (int j = 0; j < d; ++j) check(out[j] == dense[j], "dense response");
    check(products == d*d-m*m, "summary dimension");

    /* Every score group uses the first t features of g different tokens.
     * A group needs g*t terms to form a score and g*t to apply it. */
    int score_reads = 2*r*active;
    check(score_reads == 2*n*t, "score support");
    int joint = 2*n*t + d*d-t*t;
    check(joint <= score_reads + products, "joint state bound");
    printf("%3d %3d %3d %3d %2d %2d %2d %3d %6d %6d %7d %6d\n",
           n,d,r,m,L,L*b,b,t,products,score_reads,score_reads+products,joint);
}

int main(void)
{
    puts("  N   d   r   m  L  p  b   t      h  score   total  joint");
    verify(12,11,3,1,2,4);
    verify(24,19,2,2,3,4);
    verify(128,128,2,32,1,16);
    verify(128,128,2,32,2,8);
    return EXIT_SUCCESS;
}
