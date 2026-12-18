#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T7.1.1 driver: shared-nothing sharding.
# Boots two shard instances on the host as short foreground processes, routes
# vectors by CRC32C owner, asserts 421 + X-Owner-Shard on foreign writes and
# audits both WALs plus the exit-1 / exit-4 topology guillotines.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

[ -x ./bin/blockvector ] || { echo "T7.1.1 FAIL: binary missing (make build-v2)"; exit 1; }
python3 tests/v2/test_sharding_guard.py || { echo "T7.1.1 FAIL"; exit 1; }
