#!/bin/sh
# Build a fresh checker and replay the paper's examples. Run with sh test.sh.
set -eu
export LC_ALL=C
cd "$(dirname "$0")"
build=$(mktemp -d "${TMPDIR:-/tmp}/atgcheck.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
trap 'exit 1' HUP INT TERM
bin=$build/atgcheck
# CFLAGS is intentionally split so callers can add sanitizers.
"${CC:-cc}" -std=c11 -Wall -Wextra ${CFLAGS:--O2} atgcheck.c -lm -o "$bin"

fail() {
    printf 'FAIL  %s\n%s\n' "$1" "$report" >&2
    exit 1
}

# Expected results, in order, are pinning, grouped contraction and planar.
# In the middle column a positive integer specifies the first excluding g.
check() {
    name=$1 pin=$2 group=$3 plane=$4 floor=$5
    shift 5
    report=$("$bin" "$@" 2>&1) || fail "$name"
    printf '%s\n' "$report" | awk -v pin="$pin" -v group="$group" \
        -v plane="$plane" -v lower="$floor" '
        /^Pinning:/ { p = ($NF == (pin ? "EXCLUDED" : "unresolved")) }
        /^Grouped contraction:/ {
            g = ($0 == "Grouped contraction: " (group ? "EXCLUDED (g=" group ")" : "unresolved"))
        }
        /^Planar margin lower bound:/ {
            split($5, f, "/")
            m = (f[2] == 1099511627776 && f[1] / f[2] > lower)
        }
        /^Planar test:/ { z = ($3 == (plane ? "EXCLUDED" : "unresolved")) }
        /^RESULT:/ { r = ($2 == ((pin || group || plane) ? "EXCLUDED" : "UNRESOLVED")) }
        END { exit !(p && g && z && r && (!plane || m)) }
    ' || fail "$name"
    printf 'PASS  %s\n' "$name"
}

invalid() {
    status=0
    report=$("$bin" "$@" 2>&1) || status=$?
    [ "$status" -eq 2 ] || fail "expected usage error for $*"
    case "$report" in Usage:*) ;; *) fail "missing usage for $*" ;; esac
}

# A missed exclusion at the next integer makes no feasibility claim.
check 'default search'           0 0 1 0      # no arguments
check 'width 512, r=0'           0 0 1 0      4096 512 0 4096 512 2 62 256 40 11 35 6 38
check 'first witness, r=9'       0 0 1 0.2658 4096 512 9 4096 512 2 62 256 40 11 35 6 38
check 'width 512, r=10'          0 0 0 0      4096 512 10 4096 512 2 62 256 40 11 35 6 38
check 'second witness, r=4'      0 4 1 0.9852 4096 4096 4 4096 4096 7 57 256 40 11 34 6 37
check 'width 4096, r=5'          0 4 0 0      4096 4096 5 4096 4096 7 57 256 40 11 34 6 37
check 'grouped bound, r=127'     0 4 0 0      4096 4096 127 4096 4096 7 57 256 40 11 34 6 37
check 'grouped equality, r=128'  0 0 0 0      4096 4096 128 4096 4096 7 57 256 40 11 34 6 37
check 'pinned example'           1 0 1 0      4096 256 4 4096 1 6 32 64

# Isolate all three hypotheses of the grouped theorem at their boundaries.
check 'grouped, d below 256'     1 0 1 0      256 255 1 0 0 0 64 256
check 'grouped, E below 256'     1 0 1 0      256 256 1 0 0 0 64 255
check 'grouped, Q=L'             1 0 1 0      256 256 1 0 0 0 15 256
check 'grouped, Q=L+1'           1 1 1 0      256 256 1 0 0 0 16 256

# Exact constructions in each order. The last pair uses blocks with rows
# (1, 2^Q) and (2^-Q, 1), giving relative residual 2^-Q / sqrt(2).
check 'ordinary, r=N'            0 0 0 0      4096 512 4096 0 0 2 62 256
check 'reversed, t=Nd^2'         0 0 0 0      8 16 0 2048 0 0 64 256
check 'summary, h=d^2'           0 0 0 0      4096 512 0 0 262144 2 62 256
check 'wrapped blocks, Q=8'      0 0 0 0      64 512 32 0 0 8 8 256
check 'wrapped blocks, Q=32'     0 0 0 0      4096 4096 2048 0 0 32 32 256

# Exercise maximal argument sizes, wide products and coincident centers.
check 'maximal dimensions'       0 0 0 0      1048576 1048576 1048576 1048576 0 4096 4096 1048576 1000 500 0 500 500
check 'coincident sites'         0 0 0 0      1 1 0 0 1 0 1 2 1 1 1 1 1

invalid 1
invalid 0 8 1 0 0 0 8 256
invalid 8 0 1 0 0 0 8 256
invalid 8 8 0 0 0 0 8 256
invalid 8 8 -1 0 0 0 8 256
invalid 8 8 1 0 0 0 0 256
invalid 8 8 1 0 0 0 8 1
invalid 8 8 1 0 0 0 8 256x
invalid 8 8 1 0 0 4097 8 256
invalid 8 8 1 0 0 0 4097 256
invalid 1048577 8 1 0 0 0 8 256
invalid 8 8 1 0 0 0 8 256 40 11 41 6 38
invalid 8 8 1 0 0 0 8 256 40 11 35 38 6
invalid 8 8 1 0 0 0 8 256 40 501 35 6 38
printf 'PASS  invalid arguments\n'
