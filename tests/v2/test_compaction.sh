#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — Story 3.3 driver: online compaction, tombstone
# reclamation and hot snapshots. The Python harness spawns short-lived
# foreground engines and always kills them, so no host process outlives it.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T3.3 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_compact.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

python3 tests/v2/test_compaction.py "$BIN" "$tmp" || fail "compaction acceptance failed"

echo "T3.3 PASS: online compaction, hot snapshot, threshold auto-mode"
