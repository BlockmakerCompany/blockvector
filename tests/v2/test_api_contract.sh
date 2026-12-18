#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.7.1 driver: boots the engine on a pseudo-random
# dataset, runs the v1.0.0 API contract check, kills the server on EXIT.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
PORT=${T2_PORT:-8081}
fail() { echo "T2.7.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_api.XXXXXX")
head -c 15360000 /dev/urandom > "$tmp/ds.bin"     # 10000 x 1536 random int8s

env BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
    BLOCKVECTOR_PORT=":$PORT" "$BIN" >/dev/null 2>&1 &
pid=$!
trap 'kill -9 "$pid" 2>/dev/null || true; rm -rf "$tmp"' EXIT

ready=0
for _ in $(seq 1 50); do
    if python3 -c "import socket; socket.create_connection(('127.0.0.1', $PORT), 0.2)" 2>/dev/null; then
        ready=1; break
    fi
    sleep 0.1
done
[ "$ready" -eq 1 ] || fail "engine never accepted connections on :$PORT"

python3 tests/v2/test_api_contract.py "$PORT" || fail "API contract failed"
echo "T2.7.1 PASS (driver)"
