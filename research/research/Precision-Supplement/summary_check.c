/*
 * Isolated summary checks for the multilevel linear-attention construction.
 * cc -std=c11 -O2 -Wall -Wextra -pedantic summary_check.c -o summary_check
 *
 * Outside the leading m by m block, the summary equals T-U.  The remaining
 * entries follow by applying the adjoint of I-P.  Retain each integral
 * coordinate at p bits and each rescaled coordinate at p+b bits.  Full
 * row rank mod 2 gives a unit minor, hence a right inverse at every lift.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { MAX_INPUT = 256 };
typedef struct { int d, g, m, r, b, swap; } Shape;

static void check(int ok)
{
    if (!ok) {
        fputs("Summary check failed\n", stderr);
        exit(EXIT_FAILURE);
    }
}

static int pos(Shape z, int channel, int feature)
{
    int block = feature/z.m;
    return (channel*z.g + block%z.g)*z.d + (block/z.g)*z.m + feature%z.m;
}

/* One bit per normalized output coefficient.  swap exchanges the factor
 * carrying the denominator.  All indices start at zero. */
static uint64_t image(Shape z, const int *k, const int *v, int *extra)
{
    uint64_t bits = 0;
    int d = z.d;
    *extra = 0;
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j) {
            if (i < z.m && j < z.m) continue;
            int e = (z.swap ? j : i) < z.m ? 0 : z.b;
            int t = 0, u = 0;
            for (int a = 0; a < z.r*z.g; ++a)
                t += k[a*d+i]*v[a*d+j];
            for (int a = 0; a < z.r; ++a)
                u += k[pos(z,a,i)]*v[pos(z,a,j)];
            bits = (bits << 1) | ((unsigned)(t*(1 << e)-u) & 1u);
            *extra += e;
        }
    return bits;
}

static void verify(int g, int m, int L, int b)
{
    int d = m;
    for (int h = 0; h < L; ++h) d *= g;
    int r = d+1, p = L*b, size = r*g*d, s = d*d-m*m;
    check(size <= MAX_INPUT && s < 64 && b > 0 && b <= 12);
    int expected = p*s+b*d*(d-m);
    for (int swap = 0; swap < 2; ++swap) {
        Shape z = {d,g,m,r,b,swap};
        int fixed[MAX_INPUT] = {0}, varying[MAX_INPUT] = {0};
        uint64_t pivot[64] = {0};
        int rank = 0;
        /* Set the first d rows of the gathered operand to the identity. */
        for (int i = 0; i < d; ++i) fixed[pos(z,i,i)] = 1;
        for (int x = 0; x < size; ++x) {
            int extra;
            varying[x] = 1;
            uint64_t col = swap ? image(z,varying,fixed,&extra)
                                : image(z,fixed,varying,&extra);
            varying[x] = 0;
            check(p*s+extra == expected);
            for (int j = 0; j < s; ++j)
                if ((col >> j) & 1u) {
                    if (!pivot[j]) { pivot[j] = col; ++rank; break; }
                    col ^= pivot[j];
                }
        }
        check(rank == s);
    }
    printf("N=%d d=%d r=%d L=%d p=%d rank=%d both orientations, %d bits\n",
           g*r,d,r,L,p,s,expected);
}

static void short_context(void)
{
    /* Exhaust every mod-2 pair for d=N=3, r=1, b=p=1.  The normalized
     * tail rows reduce to a single outer product.  Every normalized
     * parity pattern permits at most 2^6 choices of higher bits. */
    Shape z = {3,3,1,1,1,0};
    int k[9], v[9], seen[256] = {0}, count = 0, extra;
    for (unsigned x = 0; x < (1u << 18); ++x) {
        for (int j = 0; j < 9; ++j) {
            k[j] = (x >> j) & 1u;
            v[j] = (x >> (j+9)) & 1u;
        }
        uint64_t tag = image(z,k,v,&extra);
        if (!seen[tag]) { seen[tag] = 1; ++count; }
    }
    check(extra == 6 && count <= 88);
    printf("N=d=3 r=1: %d/256 parity patterns, <=13 bits vs 14 at full rank\n",
           count);
}

int main(void)
{
    verify(2,1,1,8);
    verify(2,2,1,4);
    verify(2,1,2,5);
    verify(2,2,2,3);
    verify(3,2,1,4);
    short_context();
    return EXIT_SUCCESS;
}
