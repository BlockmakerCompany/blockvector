#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — tests/v2/run_v2_tests.sh
# Master harness. Every integration, syscall and binary-audit test in this
# suite runs inside Docker (see `make docker-test-v2` / tests/v2/Dockerfile),
# but each script also works directly on a host with nasm/binutils/strace.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

if [ ! -x ./bin/blockvector ]; then
    echo "bin/blockvector missing -> building (make build-v2)"
    make build-v2 >/dev/null || { echo "HARNESS FAIL: build-v2 failed"; exit 1; }
fi

overall=0
for t in tests/v2/test_*.sh; do
    echo "=== $t ==="
    if bash "$t"; then
        :
    else
        overall=1
        echo ">>> FAILED: $t"
    fi
done

if [ "$overall" -eq 0 ]; then
    echo "ALL V2 TESTS PASSED"
else
    echo "SOME V2 TESTS FAILED"
fi
exit "$overall"
