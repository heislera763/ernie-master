/* Binary rounding and wrapped transmission on a family of dyadic inputs.
 * Build with cc -std=c11 -O2 -Wall -Wextra -pedantic rounding_check.c -o rounding_check
 *
 * In the hierarchy of Cancellation in Linear Attention take N=g=2, r=m=1,
 * d=2^L, delta=2^-b, T=1/tau=2^(Lb). Indices here start at one.
 * q=w=e_2. All K,V entries vanish except
 *   K[1,2]=i/(2T),          V[1,2]=1/2,
 *   K[2,1]=3/8+j/2^(b+2),   V[2,1]=1/2-1/T.
 * With T<=i<=3T/2 and 0<=j<=7, each input has Euclidean norm at most 1.
 * P_delta(q w^T)=0, so the two exact scalar branches sum to the target h.
 * x = 2^b K[2,1] V[2,1], h = i/(4T), y = h-x.
 * Both |x| and |y| lie in [2^(b-3),2^(b-2)). Every test below uses
 * integer units tau/4. The inputs and the two unrounded branches are exact.
 * The ordinary path rounds each branch and the final sum, with no range
 * limit. The wrapped path quantizes the EXACT branches before reducing.
 * This checks selected examples only. Neither path times a GPU.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int64_t Int;

static Int nearest(Int z, Int step)  /* round to a grid, ties to even */
{
    Int a = llabs(z), q = a/step, r = a%step;
    q += 2*r > step || (2*r == step && q%2);
    return (z < 0 ? -q : q)*step;
}

static Int rn(Int z, int bits)
{
    Int step = 1;
    while (llabs(z) >= (step << bits)) step *= 2;
    return nearest(z,step);
}

static Int residue(Int z, Int mod)
{
    Int rem = (nearest(z,4)/4)%mod;
    return rem < 0 ? rem+mod : rem;
}

static void test(int L, int b)
{
    const Int T = INT64_C(1) << (L*b), mod = 2*T;
    const int p = (L+1)*b-2;
    Int worst[32] = {0}, wrap = 0;
    for (Int j = 0; j < 8; ++j) {
        Int x = (3*(INT64_C(1) << (b-1))+j)*(T/2-1);
        for (Int h = T; h <= 3*T/2; ++h) {
            Int y = h-x;
            for (int k = 1; k <= p; ++k) {
                Int error = llabs(rn(rn(x,k)+rn(y,k),k)-h);
                if (error > worst[k]) worst[k] = error;
            }
            Int w = (residue(x,mod)+residue(y,mod))%mod;
            if (w >= T) w -= mod;
            Int error = llabs(4*w-h);
            if (error > wrap) wrap = error;
        }
    }
    for (int k = 1; k < p; ++k)
        if (worst[k] <= 4) exit(EXIT_FAILURE);
    if (worst[p] > 4 || wrap > 4) exit(EXIT_FAILURE);
    printf("%d %d %3d %6d %7lld %5lld %6d %6lld\n", L,b,L*b,p,
           (long long)worst[p-1],(long long)worst[p],L*b+1,(long long)wrap);
}

/* Test the two finite lower-bound witnesses, in units of eta.
 * For P=j+b-1 the small change to V_21 adds exactly 13 eta to x.
 * Unlike the sweep above, these probes depend on the tested precision. */
static void lower_witness(int j, int L)
{
    const int b = (j+L)/L;
    Int h = (INT64_C(1) << (j-2))+2;
    for (int P = j-2; P < j+b; ++P) {
        Int x = 169*(INT64_C(1) << (j+b-8)) + (P == j+b-1 ? 13 : 0);
        Int estimate = rn(rn(x,P)+rn(h-x,P),P);
        if (llabs(estimate-h) <= 1 || (P == j+b-1 && estimate != h-2))
            exit(EXIT_FAILURE);
    }
    printf("Finite witness j=%d L=%d b=%d excludes P<%d (including ties)\n",
           j,L,b,j+b);
}

/* Last failing precision in Proposition 1, in units of eta/(64*Q).
 * The first feature of depth L coincides with feature m+1 only at L=1.
 * ceil_strict(eta/c) is computed in the appropriate binary binade.
 * Limit P to 29 so the scaled score fits in a signed 64-bit word. */
static void sharp(int j, int L)
{
    const int b = (j+L)/L, P = j+b, c = (L == 1 ? 27 : 13);
    const int exponent = (L == 1 ? 1 : 2);
    if (j < 12 || L < 1 || j < L+8 || P > 29) exit(EXIT_FAILURE);
    Int Q = INT64_C(1) << (P-1-exponent), scale = 64*Q;
    Int V = scale/c+1, z = c*V, R = scale >> (L*b+6-j);
    Int x = (1183*(INT64_C(1) << (P-11))-46)*scale + scale/2;
    Int y = z-R-x;
    Int ref = rn(rn(x,P)+rn(y,P),P);
    Int next = rn(rn(x,P+1)+rn(y,P+1),P+1);
    if (V < (INT64_C(1) << (P-1)) || V >= (INT64_C(1) << P)
        || z <= scale || z-R <= 0 || z-R >= scale || ref != 0
        || llabs(next-z)>scale)
        exit(EXIT_FAILURE);
}

int main(void)
{
    puts("Worst absolute errors are in units of tau/4. Passing limit is 4.");
    puts("p is the minimum tested significand length. Wire is bits per residue.");
    puts("L b  Lb      p err_p-1 err_p   wire   wrap");
    for (int L = 1; L <= 2; ++L)
        for (int b = 5; b <= 9; b += 2)
            test(L,b);
    lower_witness(10,1);
    lower_witness(18,2);
    lower_witness(10,11);
    int count = 0;
    for (int j = 12; j <= 27; ++j)
        for (int L = 1; L <= j-8; ++L)
            if (j+(j+L)/L <= 29) {
                sharp(j,L);
                ++count;
            }
    printf("Last failing precision verified in %d dyadic cases, including j=18 L=2 P=28\n",count);
    return EXIT_SUCCESS;
}
