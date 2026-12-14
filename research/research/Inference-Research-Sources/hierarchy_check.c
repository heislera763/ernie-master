/*
 * Check the multilevel construction of Cancellation in Linear Attention.
 * The cases in main use integer numerators for both delta=2^b and 2^(-b).
 * All matrix units are tested, including padding and cross-block entries.
 * cc -std=c11 -O2 -Wall -Wextra -pedantic hierarchy_check.c -o hierarchy_check
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { D = 12, OUT = 72 };
typedef int64_t Z;
typedef Z In[D][D];
typedef Z Out[OUT][OUT];

static void require(int ok, const char *what)
{
    if (!ok) {
        fprintf(stderr, "Failure in %s\n", what);
        exit(EXIT_FAILURE);
    }
}

static Z power(Z a, int e)
{
    Z v = 1;
    while (e-- > 0) v *= a;
    return v;
}

/* T and U use a common multiplier num. Blocks start at zero in this code.
 * Each outer loop is one A_i X B_i^T with disjoint token supports. */
static void apply(int d, int n, int g, int blocks, int m, Z num, Z den,
                  In x, Out target, Out score)
{
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                target[t*d+i][t*d+j] = num*x[i][j];

    for (int t = 0; t < n; t += g)
        for (int i = 0; i < blocks*m; ++i) {
            int a = i/m;
            int row = (t+a%g)*d + (a/g)*m + i%m;
            for (int j = 0; j < blocks*m; ++j) {
                int c = j/m;
                int col = (t+c%g)*d + (c/g)*m + j%m;
                score[row][col] += (a ? den : num)*x[i][j];
            }
        }
}

static void verify(int d, int n, int g, int levels, int b, int modular)
{
    int blocks = (int)power(g,levels), m = d/blocks;
    Z num = modular ? power(2,b) : 1, den = modular ? 1 : power(2,b);
    Z scale = power(den,levels), tail = num*power(num,levels);
    Z sumsq = 0;
    require(n%g == 0 && n*d <= OUT && d <= D && m >= 1, "dimensions");

    for (int a = 0; a < d; ++a)
        for (int c = 0; c < d; ++c) {
            In x = {{0}}, complement = {{0}};
            Out t = {{0}}, u = {{0}}, tc = {{0}}, uc = {{0}};
            x[a][c] = complement[a][c] = scale;
            if (a < m && c < m)
                for (int i = 0; i < blocks; ++i) {
                    int depth = 0;
                    for (int z = i; z; z /= g) ++depth;
                    complement[i*m+a][i*m+c] -=
                        power(num,depth)*power(den,levels-depth);
                }
            /* All images of I-P have the leading block zero.
             * The other d*d-m*m units map to themselves. */
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < m; ++j)
                    require(!complement[i][j], "summary dimension");
            apply(d,n,g,blocks,m,num,den,x,t,u);
            apply(d,n,g,blocks,m,num,den,complement,tc,uc);
            for (int i = 0; i < n*d; ++i)
                for (int j = 0; j < n*d; ++j) {
                    Z e = t[i][j] - u[i][j] - (tc[i][j]-uc[i][j]);
                    int k = i%d/m;
                    int omitted = k >= blocks/g && k < blocks;
                    int hit = i/d == j/d && omitted &&
                              i%d-k*m == a && j%d-k*m == c && a < m && c < m;
                    require(e == (hit ? tail : 0), "residual on a matrix unit");
                    if (modular)
                        require(e % (num*power(2,levels*b)) == 0, "residue");
                    sumsq += e*e;
                }
        }
    require(sumsq == n*m*m*(blocks-blocks/g)*tail*tail, "squared error");
    printf("Passed N=%d d=%d r=%d s=%d L=%d delta=2^%d, %d matrix units\n",
           n,d,n/g,d*d-m*m,levels,modular?b:-b,d*d);
}

int main(void)
{
    for (int modular = 0; modular <= 1; ++modular) {
        verify(9,6,2,2,2,modular);
        verify(10,6,3,2,3,modular);
        verify(8,4,2,3,2,modular);
        verify(12,6,2,2,4,modular);
    }
    return EXIT_SUCCESS;
}
