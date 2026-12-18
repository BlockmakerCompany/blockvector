#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - Story 4.4 driver: SIGHUP runtime.env reload with
# atomic rollback, keep-alive survival and zero-allocation audit.
# Short-lived foreground engine, dynamic port, EXIT trap cleanup.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T4.4.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

free_port() {
    python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'
}

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_hup.XXXXXX")
pid=""
cleanup() {
    [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null || true
    rm -rf "$tmp"
}
trap cleanup EXIT

CONFIG="$tmp/runtime.env"
: > "$CONFIG"
PORT=$(free_port)
BLOCKVECTOR_DIMENSIONS=32 BLOCKVECTOR_MAX_VECTORS=100 \
    BLOCKVECTOR_FILENAME="$tmp/store.bin" BLOCKVECTOR_PORT=":$PORT" \
    BLOCKVECTOR_CONFIG_FILE="$CONFIG" BLOCKVECTOR_IDLE_TIMEOUT_MS=60000 \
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

python3 tests/v2/test_hot_reload.py "$PORT" "$pid" "$CONFIG" || fail "reload sequence"
kill -0 "$pid" 2>/dev/null || fail "engine died during reload"
grep -q "hot reload applied" "$tmp/server.log" || fail "no commit log entry"
grep -q "hot reload rejected" "$tmp/server.log" || fail "no rollback log entry"
echo "T4.4.1 PASS (driver)"
