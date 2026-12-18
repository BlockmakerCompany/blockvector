#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T7.2.1 driver: Concrete SHM data plane ingress.
# The python harness boots the engine as a short foreground process, drives
# the "BVC2" command block through a real mmap of the slab, and audits WAL +
# /v1/search state. No HTTP/TCP is used for ingestion.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

[ -x ./bin/blockvector ] || { echo "T7.2.1 FAIL: binary missing (make build-v2)"; exit 1; }
python3 tests/v2/test_concrete_data_rx.py || { echo "T7.2.1 FAIL"; exit 1; }
