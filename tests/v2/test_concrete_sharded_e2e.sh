#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T7.3.2 driver: 3-shard shared-nothing scatter-gather.
# Boots three short foreground engine processes on one Concrete slab.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

[ -x ./bin/blockvector ] || { echo "T7.3.2 FAIL: binary missing (make build-v2)"; exit 1; }
python3 tests/v2/test_concrete_sharded_e2e.py || { echo "T7.3.2 FAIL"; exit 1; }
