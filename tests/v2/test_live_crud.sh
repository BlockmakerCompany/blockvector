#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — Story 3.1 driver: fixed-stride append-only WAL +
# live CRUD (POST /v1/vectors, DELETE /v1/vectors/<id>) with tombstone-aware
# search, zero-heap audit and the read-only 503 guard.
#
# Host processes are short-lived foreground engines killed by the EXIT trap;
# the port is assigned dinamically (port 0 probe) so no fixed host port is
# ever reserved.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T3.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

free_port() {
    python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'
}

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

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_live.XXXXXX")
pids=""
cleanup() {
    for pid in $pids; do kill -9 "$pid" 2>/dev/null || true; done
    rm -rf "$tmp"
}
trap cleanup EXIT

# --- 1. live writable store: 502-frame WAL + CRUD + tombstones --------------
LIVE_PORT=$(free_port)
BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_MAX_VECTORS=600 \
    BLOCKVECTOR_FILENAME="$tmp/ds.bin" BLOCKVECTOR_PORT=":$LIVE_PORT" \
    "$BIN" >"$tmp/live.log" 2>&1 &
live_pid=$!
pids="$live_pid"
wait_ready "$LIVE_PORT" "$live_pid" || fail "live engine never listened on :$LIVE_PORT"
python3 tests/v2/test_live_crud.py "$LIVE_PORT" "$tmp" \
    || fail "live CRUD/WAL acceptance failed"
kill -9 "$live_pid" 2>/dev/null || true

# --- 2. read-only deployment (BLOCKVECTOR_MAX_VECTORS unset) -> 503 --------
RO_PORT=$(free_port)
head -c $((600 * 1536)) /dev/zero > "$tmp/ro.bin"
BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/ro.bin" \
    BLOCKVECTOR_PORT=":$RO_PORT" "$BIN" >"$tmp/ro.log" 2>&1 &
ro_pid=$!
pids="$pids $ro_pid"
wait_ready "$RO_PORT" "$ro_pid" || fail "read-only engine never listened"
BV_CHECK_READONLY=1 L2="$tmp" python3 - "$RO_PORT" <<'PY' || fail "read-only guard failed"
import json, os, socket, sys
port = int(sys.argv[1])
body = json.dumps({"id": 1, "vector": [0.0] * 32}).encode()
head = (f"POST /v1/vectors HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
        f"Content-Length: {len(body)}\r\n\r\n").encode()
s = socket.create_connection(("127.0.0.1", port), 5)
s.sendall(head + body)
raw = b""
while True:
    part = s.recv(65536)
    if not part:
        break
    raw += part
s.close()
status = int(raw.split(b"\r\n")[0].split()[1])
assert status == 503, f"expected 503, got {status}"
PY
kill -9 "$ro_pid" 2>/dev/null || true

# --- 3. zero-heap audit: a full live boot + scan never calls brk -----------
TRACE="$tmp/brk.log"
BLOCKVECTOR_DIMENSIONS=32 BLOCKVECTOR_MAX_VECTORS=8 \
    BLOCKVECTOR_FILENAME="$tmp/bench.bin" BLOCKVECTOR_BENCH_QUERIES=1 \
    strace -f -o "$TRACE" -e trace=brk "$BIN" >/dev/null 2>&1 \
    || fail "strace bench boot failed"
if grep -q "brk(" "$TRACE"; then
    fail "sys_brk used at runtime: $(grep -m1 'brk(' "$TRACE")"
fi
[ -f "$tmp/bench.bin.wal" ] || fail "live bench boot did not create its WAL"

echo "T3.1 PASS: 502-frame CRC32C WAL, live upsert/overwrite/delete, tombstones, zero brk"
