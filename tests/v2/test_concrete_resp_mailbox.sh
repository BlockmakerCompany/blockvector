#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T7.3.1 driver: configurable response mailbox.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

[ -x ./bin/blockvector ] || { echo "T7.3.1 FAIL: binary missing (make build-v2)"; exit 1; }
python3 tests/v2/test_concrete_resp_mailbox.py || { echo "T7.3.1 FAIL"; exit 1; }
