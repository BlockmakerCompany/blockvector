#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — Story 3.2 driver: deterministic SIGKILL recovery,
# fixed-stride CRC32 replay, torn-tail truncation and interior-corruption
# abort (exit 4). The Python harness spawns short-lived foreground engines and
# always kills them, so no host process outlives the test.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T3.2 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_recovery.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

python3 tests/v2/test_sigkill_recovery.py "$BIN" "$tmp" || fail "recovery acceptance failed"

echo "T3.2 PASS: SIGKILL recovery, CRC32 replay, torn-tail truncation"
