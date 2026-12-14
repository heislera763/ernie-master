/*
 * Analytic counts for the explicit construction in Precision and Data
 * Movement in Linear Attention. Each line names the consumer being priced.
 * No timing library, GPU, model weights or floating-point approximation.
 *
 * cc -O2 -std=c11 -Wall -Wextra -pedantic price.c -o price
 * ./price 512 128 2 32 2 16 18
 */
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int64_t I;

static void usage(void)
{
    fputs("Usage: price N d g m L p j\n"
          "  N tokens, d features, g tokens per group, m leading block size\n"
          "  L levels, p bits in the final residue, target real error 2^(-j)\n"
          "  g>=2 divides N, m*g^L<=d, p divisible by L\n"
          "  N,d<=1000000, p,j<=4096; use positive decimal integers\n",
          stderr);
    exit(EXIT_FAILURE);
}

static I parse(const char *s, I limit)
{
    char *end;
    errno = 0;
    long x = strtol(s,&end,10);
    if (end == s || *end || errno || x <= 0 || x > limit) usage();
    return x;
}

static void row(const char *name, I value)
{
    printf("%-57s %12" PRId64 "\n",name,value);
}

int main(int argc, char **argv)
{
    if (argc != 8) usage();
    I N = parse(argv[1],1000000), d = parse(argv[2],1000000);
    I g = parse(argv[3],N), m = parse(argv[4],d);
    I L = parse(argv[5],20), p = parse(argv[6],4096), j = parse(argv[7],4096);
    if (g < 2 || N%g || p%L) usage();
    I active = m;
    for (I i = 0; i < L; ++i) {
        if (active > d/g) usage();
        active *= g;
    }
    I r = N/g, b = p/L, t = active/g, h = d*d-m*m, B = (j+L)/L;
    puts("Static shape and one-query costs");
    row("Score channels",r);
    row("Summary channels",h);
    row("Operand features used per token",t);
    row("Separated variable products (or real scalar records)",2*N*t+h);
    row("Direct score products",2*N*d);
    row("Products after preparing the full summary",d*d);
    if (N >= d) row("Joint real coordinates at vanishing error",d*d+2*N*t-t*t);
    puts("\nDyadic real construction with separately rounded outputs");
    row("Exponent in delta=2^(-b*)",B);
    if (j >= 12 && j >= L+8)
        row("Exact minimum significant bits at branch rounding",j+B+1);
    else row("Sufficient significant bits at branch rounding",j+B+2);
    row("Sufficient residue bits per sender for sum only",j+3);
    puts("\nExact residue model with lifted operands and isolated consumers");
    row("Denominator exponent",b);
    row("Ordinary score message in bits",N*p);
    row("Ordinary full summary in bits",d*d*p);
    if (active != d) puts("Padding present. Counts below are construction upper bounds.");
    row("Separate lifted K and V caches together in bits",2*r*active*(p+b)-r*m*b);
    row("Separate canonical K and V caches together in bits",2*r*active*p);
    row("Worst case score link in bits",r*(p+b));
    if (r <= d) puts("Short context. Summary count below is a construction upper bound.");
    row("Isolated summary in bits",p*h+b*active*(active-m));
    puts("\nSeparate interfaces. Do not sum these rows as a runtime estimate.");
    return EXIT_SUCCESS;
}
