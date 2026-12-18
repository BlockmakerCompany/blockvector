#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - Story 4.2 driver: Slowloris / oversized header /
# keep-alive idle / body-drip guards, then the fd baseline check.
# Short-lived foreground engine, dynamic port, EXIT trap cleanup.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T4.2.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

free_port() {
    python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'
}

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_wd.XXXXXX")
pid=""
cleanup() {
    [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null || true
    rm -rf "$tmp"
}
trap cleanup EXIT

head -c $((1000 * 1536)) /dev/zero > "$tmp/ds.bin"
PORT=$(free_port)
BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
    BLOCKVECTOR_PORT=":$PORT" \
    BLOCKVECTOR_HEADER_TIMEOUT_MS=1000 BLOCKVECTOR_BODY_TIMEOUT_MS=1500 \
    BLOCKVECTOR_IDLE_TIMEOUT_MS=500 \
    "$BIN" >"$tmp/server.log" 2>&1 &
pid=$!

for _ in $(seq 1 100); do
    if python3 -c "import socket; socket.create_connection(('127.0.0.1', $PORT), 0.2)" \
            2>/dev/null; then
        break
    fi
    kill -0 "$pid" 2>/dev/null || fail "engine died during boot"
    sleep 0.05
done

python3 tests/v2/test_slowloris_guards.py "$PORT" "$pid" || fail "watchdog guards"
echo "T4.2.1 PASS (driver)"
