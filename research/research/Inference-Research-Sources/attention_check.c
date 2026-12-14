/*
 * Exact verification of three attention examples on a two-edge chain.
 * Build with cc -std=c11 -O2 -Wall -Wextra -pedantic attention_check.c -o attention_check
 * No input, hardware timing, or external libraries are required.
 *
 * Each plan specifies one head partition on the edge nearest the root and
 * one on the edge nearest the leaf. Each leaf-edge group must lie wholly
 * inside a root-edge group. The verifier tests the finite optimization
 * after this constraint has been imposed. It does not assume that an
 * independently optimal pair of edge partitions is realizable.
 */
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

enum { H = 4, WIDE = 8, MAX_PARTITIONS = 15, MAX_PLANS = 225 };

typedef struct {
    int size;
    unsigned block[WIDE];     /* bit sets, bit 0 represents head A */
} Partition;

typedef struct {
    int near, far;            /* indices in part[] */
    int x, y;                 /* loads of the near and far servers */
} Plan;

typedef struct {
    int first, second;
    long long a, b;           /* query counts of the two plans */
    long long work;           /* maximum total server work over a+b queries */
} Batch;

static Partition part[MAX_PARTITIONS + WIDE];
static int count;
static const unsigned A = 1u, B = 2u, C = 4u, D = 8u;

static void check(int ok, const char *what)
{
    if (!ok) {
        fprintf(stderr, "Verification failed for %s\n", what);
        exit(EXIT_FAILURE);
    }
}

/* Insert each head into any existing group, or start a new last group.
 * Ordering groups by their first member avoids duplicates. */
static void enumerate(Partition p, int head)
{
    if (head == H) {
        check(count < MAX_PARTITIONS, "partition capacity");
        part[count++] = p;
        return;
    }
    for (int k = 0; k <= p.size; ++k) {
        Partition next = p;
        if (k == p.size)
            ++next.size;
        next.block[k] |= 1u << head;
        enumerate(next, head + 1);
    }
}

static int refines(Partition child, Partition parent)
{
    for (int j = 0; j < child.size; ++j) {
        unsigned g = child.block[j];
        int contained = 0;
        for (int i = 0; i < parent.size; ++i)
            if ((g & parent.block[i]) == g)
                contained = 1;
        if (!contained)
            return 0;
    }
    return 1;
}

static void show_partition(int id)
{
    Partition p = part[id];
    for (int i = 0; i < p.size; ++i) {
        if (i)
            putchar('|');
        for (int j = 0; j < WIDE; ++j)
            if (p.block[i] & (1u << j))
                putchar("ABCDEFGH"[j]);
    }
}

/* Group ranks are dimensions of unions of coordinate subspaces.
 * An overlapping block contributes its dimension exactly once. */
static int graph_rank(unsigned g)
{
    return 4 * ((g & (A | B)) != 0) + 4 * ((g & (A | C)) != 0)
         + 4 * ((g & (B | C)) != 0) + 5 * ((g & (A | D)) != 0);
}

static int shared_rank(unsigned g)
{
    int private_dims = 0;
    for (int i = 0; i < H; ++i)
        if (g & (1u << i))
            private_dims += 16;
    return 8 * (g != 0) + 40 * ((g & (A | B)) != 0)
         + 40 * ((g & (C | D)) != 0) + private_dims;
}

static int feedback(int id)
{
    return H - part[id].size;
}

static int reply(int id, int (*rank)(unsigned))
{
    int total = H;                 /* one mass per head */
    for (int j = 0; j < part[id].size; ++j)
        total += rank(part[id].block[j]);
    return total;
}

static void verify_frontier(int (*rank)(unsigned), const int expected[H])
{
    printf("Minimum summed group ranks for k = 1 through 4   ");
    for (int k = 1; k <= H; ++k) {
        int best = INT_MAX;
        for (int i = 0; i < count; ++i) {
            if (part[i].size != k)
                continue;
            int f = reply(i, rank) - H;
            if (f < best)
                best = f;
        }
        check(best == expected[k - 1], "fixed-cardinality minimum");
        printf(" %d", best);
    }
    putchar('\n');
}

static void example_one(void)
{
    puts("\nI. Incompatible independent budgets");
    verify_frontier(graph_rank, (int[]){17, 22, 29, 34});
    int near_min = INT_MAX, far_min = INT_MAX, near_id = -1, far_id = -1;
    for (int i = 0; i < count; ++i) {
        if (feedback(i) > 2)
            continue;
        for (int j = 0; j < count; ++j) {
            if (feedback(j) > 1 || !refines(part[j], part[i]))
                continue;
            int n = reply(i, graph_rank), f = reply(j, graph_rank);
            if (n <= 26 && f < far_min) {
                far_min = f;
                near_id = i;
                far_id = j;
            }
            if (f <= 33 && n < near_min)
                near_min = n;
        }
    }
    check(far_min == 34 && near_min == 29, "joint budget limits");
    printf("Near reply <= 26 requires far reply >= %d. Attained by ", far_min);
    show_partition(near_id);
    printf(" then ");
    show_partition(far_id);
    printf(".\nFar reply <= 33 requires near reply >= %d.\n", near_min);
}

static long long gcd(long long a, long long b)
{
    while (b) {
        long long r = a % b;
        a = b;
        b = r;
    }
    return a;
}

static int better(Batch candidate, Batch incumbent)
{
    return candidate.work * (incumbent.a + incumbent.b)
         < incumbent.work * (candidate.a + candidate.b);
}

static Batch make_batch(const Plan *p, int i, int j, long long a, long long b)
{
    long long x = a * p[i].x + b * p[j].x;
    long long y = a * p[i].y + b * p[j].y;
    return (Batch){i, j, a, b, x > y ? x : y};
}

/* A minimum of max(x,y) in the convex hull of the load pairs occurs
 * on the lower boundary. It suffices to check each plan and every
 * segment crossing x=y. Integer counts give exact rational comparisons. */
static Batch optimize(const Plan *p, int n, int allow_mixing)
{
    check(n > 0, "nonempty plan family");
    Batch best = make_batch(p, 0, 0, 1, 0);
    for (int i = 0; i < n; ++i) {
        Batch single = make_batch(p, i, i, 1, 0);
        /* Break ties between pure plans by minimizing total work. */
        if (better(single, best) ||
            (single.work == best.work &&
             p[i].x + p[i].y < p[best.first].x + p[best.first].y))
            best = single;
    }
    if (!allow_mixing)
        return best;
    for (int i = 0; i < n; ++i) {
        long long di = p[i].x - p[i].y;
        for (int j = i + 1; j < n; ++j) {
            long long dj = p[j].x - p[j].y;
            if (di * dj >= 0)
                continue;
            long long g = gcd(llabs(di), llabs(dj));
            Batch pair = make_batch(p, i, j, llabs(dj) / g, llabs(di) / g);
            if (better(pair, best))
                best = pair;
        }
    }
    return best;
}

static void show_plan(Plan p, long long copies)
{
    printf("    %lld x [", copies);
    show_partition(p.near);
    printf(", ");
    show_partition(p.far);
    printf("]  loads (%d, %d)\n", p.x, p.y);
}

static void report(const char *name, const Plan *p, Batch z,
                   long long expected_num, long long expected_den)
{
    long long n = z.a + z.b;
    check(z.work * expected_den == n * expected_num, name);
    long long g = gcd(z.work, n);
    printf("%s    %lld", name, z.work / g);
    if (n / g != 1)
        printf("/%lld", n / g);
    printf("    (%.6f per query)\n", (double)z.work / (double)n);
    show_plan(p[z.first], z.a);
    if (z.b)
        show_plan(p[z.second], z.b);
}

static int endpoint(int i)
{
    return part[i].size == 1 || part[i].size == H;
}

static void example_two(void)
{
    puts("\nII. Two independent servers sharing both directions per edge");
    verify_frontier(shared_rank, (int[]){152, 160, 208, 256});
    Plan all[MAX_PLANS], nested[MAX_PLANS], ends[MAX_PLANS];
    int n = 0, m = 0, e = 0;
    for (int i = 0; i < count; ++i) {
        int x = 80 * feedback(i) + reply(i, shared_rank);
        for (int j = 0; j < count; ++j) {
            int y = 2 * feedback(j) + 2 * reply(j, shared_rank);
            Plan plan = {i, j, x, y};
            all[n++] = plan;
            if (!refines(part[j], part[i]))
                continue;
            nested[m++] = plan;
            if (endpoint(i) && endpoint(j))
                ends[e++] = plan;
        }
    }
    check(n == 225 && m == 60 && e == 3, "plan counts");
    /* This weighted lower bound is preserved by every mixture. */
    for (int i = 0; i < m; ++i)
        check(7 * nested[i].x + 36 * nested[i].y >= 14220,
              "case II supporting line");
    printf("Plans   %d unrestricted, %d nested, %d nested endpoints\n", n, m, e);
    puts("Each bracket shows the near partition followed by the far partition.");
    report("Independent relaxation (infeasible)", all, optimize(all, n, 1), 318, 1);
    report("Best pure nested plan", nested, optimize(nested, m, 0), 332, 1);
    report("Best endpoint mixture", ends, optimize(ends, e, 1), 4740, 13);
    report("Best nested mixture", nested, optimize(nested, m, 1), 14220, 43);
}

/* With eight heads of equal width, each group has rank min(32,8*size).
 * This is concave in group size. Moving members from smaller groups to
 * the largest one, leaving singletons, never increases the summed rank.
 * Therefore a partition with k groups has minimal rank at group sizes
 * 9-k,1,...,1. These representatives refine one another, so considering
 * all k_near <= k_far is sufficient even for mixtures. */
static void example_three(void)
{
    puts("\nIII. Eight equal-width heads with output dimension 32");
    Plan all[WIDE * WIDE], nested[WIDE * WIDE], ends[3];
    int n = 0, m = 0, e = 0;
    int x[WIDE], y[WIDE];
    for (int i = 0; i < WIDE; ++i) {
        int k = i + 1;
        int large = WIDE + 1 - k;
        Partition p = {k, {0}};
        p.block[0] = (1u << large) - 1u;
        for (int j = 1; j < k; ++j)
            p.block[j] = 1u << (large + j - 1);
        part[count + i] = p;
        int b = WIDE - k;
        int c = WIDE + 8 * (k - 1) + (large >= 4 ? 32 : 8 * large);
        x[i] = 17 * b + c;
        y[i] = b + 2 * c;
    }
    for (int i = 0; i < WIDE; ++i)
        for (int j = 0; j < WIDE; ++j) {
            Plan plan = {count + i, count + j, x[i], y[j]};
            all[n++] = plan;
            check(refines(part[plan.far], part[plan.near]) == (i <= j),
                  "nested representatives");
            if (i > j)
                continue;
            nested[m++] = plan;
            if ((i == 0 || i == WIDE - 1) && (j == 0 || j == WIDE - 1))
                ends[e++] = plan;
        }
    check(n == 64 && m == 36 && e == 3, "cardinality pair counts");
    for (int i = 0; i < m; ++i)
        check(19 * nested[i].x + 29 * nested[i].y >= 5544,
              "case III supporting line");
    printf("Cardinality pairs   %d unrestricted, %d nested, %d nested endpoints\n", n, m, e);
    report("Independent relaxation (infeasible)", all, optimize(all, n, 1), 87, 1);
    report("Best pure nested plan", nested, optimize(nested, m, 0), 132, 1);
    report("Best endpoint mixture", ends, optimize(ends, e, 1), 231, 2);
    report("Best nested mixture", nested, optimize(nested, m, 1), 231, 2);
}

int main(void)
{
    enumerate((Partition){0}, 0);
    check(count == 15, "partition count");
    printf("Checked %d partitions on heads A, B, C, D.\n", count);
    example_one();
    example_two();
    example_three();
    puts("\nAll exact checks passed.");
    return EXIT_SUCCESS;
}
