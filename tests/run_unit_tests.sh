#!/usr/bin/env bash
# ============================================================================
# tests/run_unit_tests.sh — standalone C unit tests for Pure assembly modules.
# Compiles in /tmp, runs in the FOREGROUND, auto-cleans artifacts (per
# AGENTS.md: no long-lived host processes, no custom mocks).
# Usage: ./tests/run_unit_tests.sh [optional_path]
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

if [ ! -x ./bin/blockvector ]; then
    make build-v2 >/dev/null 2>&1 || { echo "UNIT RUNNER FAIL: build-v2"; exit 1; }
fi

overall=0
targets=()
if [ $# -ge 1 ]; then
    targets=("$1")
else
    while IFS= read -r t; do targets+=("$t"); done < <(find src -name '*_test.c' | sort)
fi

for c in "${targets[@]}"; do
    base="$(basename "$c" _test.c)"
    dir="$(dirname "$c")"
    [ -f "$dir/$base.asm" ] || continue
    echo "=== $c ==="
    nasm -f elf64 -Isrc/include/ "$dir/$base.asm" -o "/tmp/$base.o" || { overall=1; continue; }
    extra_objs=""
    for tramp in "$dir/${base}_tramp.asm"; do
        [ -e "$tramp" ] || continue
        tbase="$(basename "$tramp" .asm)"
        nasm -f elf64 -Isrc/include/ "$tramp" -o "/tmp/$tbase.o" || { overall=1; continue 2; }
        extra_objs="$extra_objs /tmp/$tbase.o"
    done
    if [ -f "$dir/${base}_test.deps" ]; then
        while IFS= read -r dep; do
            [ -n "$dep" ] || continue
            dbase="$(basename "$dep" .asm)"
            nasm -f elf64 -Isrc/include/ "$dep" -o "/tmp/$dbase.o" \
                || { overall=1; continue 2; }
            extra_objs="$extra_objs /tmp/$dbase.o"
        done < "$dir/${base}_test.deps"
    fi
    gcc -no-pie -Wall -Wextra "$c" "/tmp/$base.o" $extra_objs -lm -o "/tmp/${base}_test" \
        || { overall=1; rm -f "/tmp/$base.o"; continue; }
    "/tmp/${base}_test" || overall=1
    rm -f "/tmp/$base.o" "/tmp/${base}_test" $extra_objs

done

[ "$overall" -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "SOME UNIT TESTS FAILED"
exit "$overall"
