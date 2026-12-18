#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.5.1 driver: boots the engine, runs the python cage
# suite (test_tcp_cage.py), and kills the server on EXIT (no orphans).
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
PORT=${T2_PORT:-8080}
fail() { echo "T2.5.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_cage.XXXXXX")
head -c 15728640 /dev/zero > "$tmp/ds.bin"

env BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
    BLOCKVECTOR_PORT=":$PORT" "$BIN" >/dev/null 2>&1 &
pid=$!
trap 'kill -9 "$pid" 2>/dev/null || true; rm -rf "$tmp"' EXIT

# wait until the reactor plane accepts connections
ready=0
for _ in $(seq 1 50); do
    if python3 -c "import socket; socket.create_connection(('127.0.0.1', $PORT), 0.2)" 2>/dev/null; then
        ready=1; break
    fi
    sleep 0.1
done
[ "$ready" -eq 1 ] || fail "engine never accepted connections on :$PORT"

python3 tests/v2/test_tcp_cage.py "$PORT" || fail "python cage suite failed"
echo "T2.5.1 PASS (driver)"
