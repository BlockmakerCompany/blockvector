#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - Story 4.3 driver: SIGTERM drain with 50 in-flight
# writes, probe transition, clean exit and WAL replay after a restart.
# Short-lived foreground engines, dynamic ports, EXIT trap cleanup.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T4.3.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

free_port() {
    python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'
}

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_drain.XXXXXX")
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

DS="$tmp/store.bin"
engine_pid=""
boot_engine() {                        # $1 = port; sets engine_pid (child of this shell)
    BLOCKVECTOR_DIMENSIONS=32 BLOCKVECTOR_MAX_VECTORS=1000 \
        BLOCKVECTOR_FILENAME="$DS" BLOCKVECTOR_PORT=":$1" \
        "$BIN" >"$tmp/engine-$1.log" 2>&1 &
    engine_pid=$!
}

# --- 1. drain under SIGTERM ------------------------------------------------
P1=$(free_port)
boot_engine "$P1"
pid=$engine_pid
pids="$pid"
wait_ready "$P1" "$pid" || fail "engine never listened on :$P1"
python3 tests/v2/test_graceful_drain.py drain "$P1" "$pid" "$DS.wal" \
    || fail "drain sequence"
wait "$pid"
rc=$?
[ "$rc" -eq 0 ] || fail "drain exit code $rc (must be 0)"

# --- 2. restart on the same store: replay the drained WAL -------------------
P2=$(free_port)
boot_engine "$P2"
pid=$engine_pid
pids="$pids $pid"
wait_ready "$P2" "$pid" || fail "restarted engine never listened"
python3 tests/v2/test_graceful_drain.py verify "$P2" || fail "WAL replay"
kill -9 "$pid" 2>/dev/null || true

echo "T4.3.1 PASS: graceful drain, probes differentiated, WAL durable + replayed"
