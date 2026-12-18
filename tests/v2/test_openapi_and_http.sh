#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T6.1.1 driver: boots a live store and a read-only
# snapshot, then runs the OpenAPI + HTTP/1.1 semantics audit.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T6.1.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

free_port() {
    python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'
}

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_api.XXXXXX")
pids=""
cleanup() {
    for pid in $pids; do kill -9 "$pid" 2>/dev/null || true; done
    rm -rf "$tmp"
}
trap cleanup EXIT

wait_ready() {
    local port="$1" pid="$2"
    for _ in $(seq 1 100); do
        if python3 -c "import socket; socket.create_connection(('127.0.0.1', $port), 0.2)" \
                2>/dev/null; then
            return 0
        fi
        kill -0 "$pid" 2>/dev/null || return 1
        sleep 0.05
    done
    return 1
}

RW_PORT=$(free_port)
RO_PORT=$(free_port)
head -c $((10000 * 1536)) /dev/zero > "$tmp/rw.bin"
head -c $((600 * 1536)) /dev/zero > "$tmp/ro.bin"

BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_MAX_VECTORS=32 \
    BLOCKVECTOR_FILENAME="$tmp/rw.bin" BLOCKVECTOR_PORT=":$RW_PORT" \
    "$BIN" >"$tmp/rw.log" 2>&1 &
rw_pid=$!
pids="$rw_pid"

BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/ro.bin" \
    BLOCKVECTOR_PORT=":$RO_PORT" "$BIN" >"$tmp/ro.log" 2>&1 &
ro_pid=$!
pids="$pids $ro_pid"

wait_ready "$RW_PORT" "$rw_pid" || fail "live engine never listened on :$RW_PORT"
wait_ready "$RO_PORT" "$ro_pid" || fail "read-only engine never listened on :$RO_PORT"

python3 tests/v2/test_openapi_and_http.py "$RW_PORT" "$RO_PORT" \
    || fail "OpenAPI / HTTP semantics audit failed"

echo "T6.1.1 PASS (driver)"
