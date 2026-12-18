#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T5.4.1 driver: structured JSON logs, live level
# filtering via SIGHUP and blocked-pipe non-blocking proof.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

[ -x ./bin/blockvector ] || { echo "T5.4.1 FAIL: binary missing (make build-v2)"; exit 1; }
python3 tests/v2/test_async_json_logs.py || { echo "T5.4.1 FAIL"; exit 1; }
echo "T5.4.1 PASS (driver)"
