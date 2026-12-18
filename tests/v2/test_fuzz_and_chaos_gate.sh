#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T6.2.1: guard-paged fuzz campaign + chaos/perf gate.
# Runs the real Assembly parsers under ASan/UBSan with guard pages, then the
# deterministic SIGKILL / tombstone / RST chaos scenarios and the p50/p99/RSS
# SLA check against the real engine binary.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

fail() { echo "T6.2.1 FAIL: $1"; exit 1; }
[ -x ./bin/blockvector ] || fail "binary ./bin/blockvector missing (run make build-v2)"

FUZZ_ITERS=${T621_FUZZ_ITERS:-100000}
# CI-sized working set: the 100k x 1536 acceptance profile is memory-bandwidth
# bound and is run explicitly by `make test-chaos-perf` on calibrated hardware.
GATE_VECTORS=${T621_VECTORS:-10000}
GATE_QUERIES=${T621_QUERIES:-1000}
GATE_MUTATIONS=${T621_MUTATIONS:-1000}
GATE_RST=${T621_RST:-50}

make fuzz-smoke FUZZ_ITERS="$FUZZ_ITERS" || fail "guard-paged fuzz campaign"
python3 tests/v2/chaos_perf/run_gate.py --vectors "$GATE_VECTORS" \
    --queries "$GATE_QUERIES" --mutations "$GATE_MUTATIONS" --rst "$GATE_RST" \
    || fail "chaos / performance gate"

echo "T6.2.1 PASS: guard-paged fuzz + chaos + performance SLA"
