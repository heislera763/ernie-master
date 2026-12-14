#!/bin/sh
set -eu
cd "$(dirname "$0")"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
for program in work_check smith_check summary_check rounding_check price
do
    "${CC:-cc}" -O2 -std=c11 -Wall -Wextra -pedantic "$program.c" -o "$build/$program"
    if test "$program" = price; then
        "$build/$program" 512 128 2 32 2 16 18 > "$build/$program.txt"
    else
        "$build/$program" > "$build/$program.txt"
    fi
    diff -u "expected/$program.txt" "$build/$program.txt"
    printf '%s passed\n' "$program"
done
