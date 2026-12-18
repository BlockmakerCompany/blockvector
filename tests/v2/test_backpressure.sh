#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - Story 4.1 driver: three-tier backpressure matrix.
#   A) read-only 153.6MB snapshot, MAX_CONNS=16 / MAX_INFLIGHT=4
#      -> admission 503 overflow, compute 429 saturation
#   B) live store, MAX_VECTORS=4 -> slab-full 503 on the 5th write
#   C) live store, huge MIN_FREE_BYTES -> disk watermark 503 on the 1st write
# Every engine is a short-lived foreground process killed by the EXIT trap
# and every port is assigned dynamically (port 0 probe).
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T4.1.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

free_port() {
    python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'
}

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_bp.XXXXXX")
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

# --- A. admission + compute saturation --------------------------------------
head -c $((100000 * 1536)) /dev/zero > "$tmp/big.bin"
A_PORT=$(free_port)
BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/big.bin" \
    BLOCKVECTOR_PORT=":$A_PORT" BLOCKVECTOR_MAX_CONNS=16 \
    BLOCKVECTOR_MAX_INFLIGHT=4 "$BIN" >"$tmp/a.log" 2>&1 &
a_pid=$!
pids="$a_pid"
wait_ready "$A_PORT" "$a_pid" || fail "engine A never listened"
python3 tests/v2/test_backpressure.py conn "$A_PORT" || fail "admission ceiling"
python3 tests/v2/test_backpressure.py compute "$A_PORT" || fail "compute ceiling"
kill -9 "$a_pid" 2>/dev/null || true

# --- B. slab full -----------------------------------------------------------
B_PORT=$(free_port)
BLOCKVECTOR_DIMENSIONS=32 BLOCKVECTOR_MAX_VECTORS=4 \
    BLOCKVECTOR_FILENAME="$tmp/small.bin" BLOCKVECTOR_PORT=":$B_PORT" \
    "$BIN" >"$tmp/b.log" 2>&1 &
b_pid=$!
pids="$pids $b_pid"
wait_ready "$B_PORT" "$b_pid" || fail "engine B never listened"
python3 tests/v2/test_backpressure.py storage "$B_PORT" || fail "slab-full guard"
kill -9 "$b_pid" 2>/dev/null || true

# --- C. disk watermark ------------------------------------------------------
C_PORT=$(free_port)
BLOCKVECTOR_DIMENSIONS=32 BLOCKVECTOR_MAX_VECTORS=100 \
    BLOCKVECTOR_MIN_FREE_BYTES=1099511627776 \
    BLOCKVECTOR_FILENAME="$tmp/disk.bin" BLOCKVECTOR_PORT=":$C_PORT" \
    "$BIN" >"$tmp/c.log" 2>&1 &
c_pid=$!
pids="$pids $c_pid"
wait_ready "$C_PORT" "$c_pid" || fail "engine C never listened"
python3 tests/v2/test_backpressure.py watermark "$C_PORT" || fail "disk watermark guard"

echo "T4.1.1 PASS: admission 503, compute 429, slab/disk 503 with reads intact"
