#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T5.2.1 driver: Concrete SHM telemetry producer.
# The concrete 2.0.0 sidecar (compose) owns the shared /dev/shm slab; the
# python harness boots the engine, asserts the "BVM2" slot contract, the
# OFFSET_DIRTY bit, the PORT+1 wake-up, the SIGTERM DRAINING transition and
# the exit-5 geometry guillotine.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

[ -x ./bin/blockvector ] || { echo "T5.2.1 FAIL: binary missing (make build-v2)"; exit 1; }
python3 tests/v2/test_concrete_telemetry.py || { echo "T5.2.1 FAIL"; exit 1; }
