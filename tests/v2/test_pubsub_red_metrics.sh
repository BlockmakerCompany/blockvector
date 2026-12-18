#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T5.1.1 driver: `none` mode is syscall-silent, `pubsub`
# mode honors the RED JSON contract on the REAL La Roca PubSub 2.0.0 broker,
# and an unreachable broker never stalls searches nor leaks fds.
#
# The integration stack (tests/docker-compose.test.yml) provides the broker
# at BLOCKVECTOR_PUBSUB_ADDR; on a plain host run the broker assertions are
# skipped with an explicit note (same convention as T2.8.1).
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
PUBSUB=${BLOCKVECTOR_PUBSUB_ADDR:--}
PORT_NONE=${T511_PORT_NONE:-8092}
PORT_PUB=${T511_PORT_PUB:-8093}
PORT_OUT=${T511_PORT_OUT:-8094}
fail() { echo "T5.1.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_red.XXXXXX")
head -c 15728640 /dev/zero > "$tmp/ds.bin"
pids=()
cleanup() {
    for p in "${pids[@]:-}"; do kill -9 "$p" 2>/dev/null || true; done
    rm -rf "$tmp"
}
trap cleanup EXIT

boot() {  # boot <port> <extra env...>
    local port=$1; shift
    env BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
        BLOCKVECTOR_PORT=":$port" "$@" "$BIN" >/dev/null 2>&1 &
    pids+=($!)
}

wait_port() {
    local port=$1
    for _ in $(seq 1 100); do
        if python3 -c "import socket; socket.create_connection(('127.0.0.1', $port), 0.2)" 2>/dev/null; then
            return 0
        fi
        sleep 0.05
    done
    return 1
}

chip() {  # chip <port> <count>: fire valid searches
    python3 - "$1" "$2" <<'EOF'
import socket, sys
port, n = int(sys.argv[1]), int(sys.argv[2])
body = b'{"query":[' + b",".join([b"0.5"] * 1536) + b'],"top_k":5}'
head = (b"POST /v1/search HTTP/1.1\r\nHost: bv\r\nContent-Length: "
        + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n")
for _ in range(n):
    s = socket.create_connection(("127.0.0.1", port), 5)
    s.sendall(head + body)
    buf = b""
    while True:
        c = s.recv(65536)
        if not c: break
        buf += c
    s.close()
    assert b"200" in buf.split(b"\r\n")[0], buf[:80]
EOF
}

# --- 1. none mode: zero outbound sockets, zero /proc or /dev/shm access ------
strace -f -e trace=socket,connect,openat -o "$tmp/none.trace" \
    env BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
    BLOCKVECTOR_PORT=":$PORT_NONE" BLOCKVECTOR_TELEMETRY_MODE=none \
    "$BIN" >/dev/null 2>&1 &
trace_pid=$!
pids+=($trace_pid)
wait_port "$PORT_NONE" || fail "none-mode engine never listened"
chip "$PORT_NONE" 200 || fail "none-mode searches failed"
eng_pid=$(pgrep -P "$trace_pid" | head -1)
kill -TERM "$eng_pid" 2>/dev/null
wait "$trace_pid" 2>/dev/null
grep -q "connect(" "$tmp/none.trace" && fail "none mode opened an outbound socket"
for p in /proc/self/statm /proc/self/fd /dev/shm; do
    grep -q "$p" "$tmp/none.trace" && fail "none mode touched $p"
done
echo "T5.1.1 none-mode PASS: no connect(), no /proc or /dev/shm access"

# --- 2. pubsub mode: RED JSON contract on the real broker ------------------
pub_env=()
[ "$PUBSUB" = "-" ] || pub_env=(BLOCKVECTOR_PUBSUB_ADDR="$PUBSUB")
boot "$PORT_PUB" BLOCKVECTOR_TELEMETRY_MODE=pubsub \
    "${pub_env[@]}" BLOCKVECTOR_METRICS_INTERVAL=100 BLOCKVECTOR_NODE_ID=7
python3 tests/v2/test_pubsub_red_metrics.py contract "$PORT_PUB" "$PUBSUB" \
    || fail "RED JSON contract failed"
kill -TERM "${pids[-1]}" 2>/dev/null; wait "${pids[-1]}" 2>/dev/null

# --- 3. broker outage: searches keep succeeding, no fd leak ----------------
boot "$PORT_OUT" BLOCKVECTOR_TELEMETRY_MODE=pubsub \
    BLOCKVECTOR_PUBSUB_ADDR=127.0.0.1:1 BLOCKVECTOR_METRICS_INTERVAL=50
T511_PID=${pids[-1]} python3 tests/v2/test_pubsub_red_metrics.py outage "$PORT_OUT" \
    || fail "broker-outage isolation failed"
kill -TERM "${pids[-1]}" 2>/dev/null; wait "${pids[-1]}" 2>/dev/null

echo "T5.1.1 PASS: none silent, RED JSON verified, outage isolated"
