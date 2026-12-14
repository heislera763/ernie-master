#!/bin/sh
# Run from any working directory with sh path/to/check.sh [probes|all].
set -eu
export LC_ALL=C
cd "$(dirname "$0")"
case "${1:-all}" in probes|all) ;; *) echo 'Usage: sh check.sh [probes|all]' >&2; exit 2 ;; esac
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
trap 'exit 1' HUP INT TERM
compile() {
    "${CC:-cc}" -std=c11 -O2 -Wall -Wextra -pedantic "$1.c" -o "$build/$1"
}
(
    cd probes
    compile sum_only
    compile layout
    "$build/sum_only" > "$build/sum_only.actual"
    diff -u sum_only.expected "$build/sum_only.actual"
    for casefile in fork fixed; do
        "$build/layout" < "$casefile.layout" > "$build/$casefile.actual"
        diff -u "$casefile.expected" "$build/$casefile.actual"
    done
    status=0
    printf '2 2\n0 1 1 -1\n0 1 0 -1\n' | "$build/layout" > "$build/impossible" || status=$?
    test "$status" = 1
    grep -q 'infeasible hard constraints' "$build/impossible"
    status=0
    printf '2 1\n0 2 1 100\n' | "$build/layout" > /dev/null 2>&1 || status=$?
    test "$status" = 2
)
echo 'PASS  layout and sum-only probes'
test "${1:-all}" = probes && exit 0
(
    cd research/Inference-Research-Sources
    for f in attention_check linear_check hierarchy_check; do
        compile "$f"
        "$build/$f" > "$build/$f.actual"
        diff -u "$f.txt" "$build/$f.actual"
        echo "PASS  $f"
    done
)
sh research/Precision-Supplement/check.sh
sh research/ATG-Research-Kit/test.sh
echo 'PASS  all C example checks'
