/*
 * Exact checks of two linear-attention factorizations, N = d = 2 or 3.
 * cc -std=c11 -O2 -Wall -Wextra -pedantic linear_check.c -o linear_check
 *
 * All indices start at zero.  With r = d-1 and delta = u/v, C(h) has
 * entries C[i,0] = h[i], C[r,i+1] = delta*h[i] for 0 <= i < r.
 * T(X) = I_d (x) X, S = (T-U)(I-J), J projects onto the image of C.
 * The oblique J reads h from column zero.  The orthogonal J minimizes
 * Frobenius distance to C(h).  Every comparison uses integer numerators.
 * Bounds on the loop in main keep all intermediate results in range.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int64_t Z;
typedef Z Matrix[9][9];

static void require(int ok, const char *test)
{
    if (!ok) {
        fprintf(stderr, "Check failed for %s\n", test);
        exit(EXIT_FAILURE);
    }
}

/* Return u*T(x) and u*U(x).  Each i contributes one A_i x B_i^T.
 * A_i places rows 0,...,r-1 in token i and row r, scaled by v/u,
 * in token r at feature i. B_i maps columns 0 and i+1 to the first
 * feature of tokens i and r respectively. */
static void evaluate(int d, Z u, Z v, Matrix x, Matrix target, Matrix score)
{
    int r = d - 1;
    for (int k = 0; k < d; ++k)
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b)
                target[k*d+a][k*d+b] = u*x[a][b];

    for (int i = 0; i < r; ++i) {
        for (int a = 0; a < d; ++a) {
            int row = a < r ? i*d+a : r*d+i;
            Z factor = a < r ? u : v;
            score[row][i*d] += factor*x[a][0];
            score[row][r*d] += factor*x[a][i+1];
        }
    }
}

static void verify(int d, Z u, Z v, int orthogonal)
{
    int r = d - 1;
    Z den = orthogonal ? u*u + v*v : v; /* denominator of J */
    Z scale = u*den;
    Z target2 = 0, score2 = 0, error2 = 0;

    /* Test all matrix units, r independent kernel vectors and one dense X. */
    for (int k = 0; k <= d*d+r; ++k) {
        Matrix x = {{0}}, residual = {{0}};
        Matrix t = {{0}}, a = {{0}}, t0 = {{0}}, a0 = {{0}};
        if (k < d*d)
            x[k/d][k%d] = 1;
        else if (k < d*d+r) {
            int i = k - d*d;
            x[i][0] = v;
            x[r][i+1] = u; /* v*C(e_i) */
        } else {
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    x[i][j] = 5*i - 7*j + 3;
        }

        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                residual[i][j] = den*x[i][j];
        for (int i = 0; i < r; ++i) {
            Z h = orthogonal ? v*x[i][0] + u*x[r][i+1] : x[i][0];
            residual[i][0] -= v*h;
            residual[r][i+1] -= u*h;
        }
        evaluate(d, u, v, x, t, a);
        evaluate(d, u, v, residual, t0, a0);
        if (k == r*d)
            require(a[r*d][0] == v, "coefficient 1/delta on the score branch");

        for (int i = 0; i < d*d; ++i) {
            for (int j = 0; j < d*d; ++j) {
                Z T = den*t[i][j], U = den*a[i][j], S = t0[i][j] - a0[i][j];
                Z E = T - U - S;
                if (k < d*d) {
                    target2 += T*T;
                    score2 += U*U;
                    error2 += E*E;
                } else if (k < d*d+r)
                    require(S == 0, "S annihilates C, so rank(S) <= d*d-r");
                if (v == 1 && !orthogonal)
                    require(E % (scale*u) == 0, "integral sum agrees modulo u");
            }
        }
    }

    /* Unscaled squared norms are d^3, 2r(r+1/delta^2), and
     * d*r*delta^2 divided by (1+delta^2) only for orthogonal J. */
    require(target2 == d*d*d*scale*scale, "target norm");
    require(score2 == 2*r*(r*u*u + v*v)*den*den, "score branch growth");
    require(error2 == d*r*u*u*u*u*(orthogonal ? den : 1), "coefficient error");
}

int main(void)
{
    for (int d = 2; d <= 3; ++d) {
        for (int p = 1; p <= 8; ++p) {
            Z power = (Z)1 << p;
            verify(d, 1, power, 0);
            verify(d, 1, power, 1);
            verify(d, power, 1, 0);
        }
        printf("Passed N=d=%d, r=%d, s=%d for p=1,...,8\n",
               d, d-1, d*d-d+1);
    }
    return EXIT_SUCCESS;
}
