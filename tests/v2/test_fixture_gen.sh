#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.9.2 driver: fixture generator bounds check.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."
python3 tests/v2/test_fixture_gen.py || { echo "T2.9.2 FAIL: generator check failed"; exit 1; }
echo "T2.9.2 PASS (driver)"
