#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.5.2 Multi-Reactor SO_REUSEPORT Distribution
# Action : boot the engine, inspect /proc/net/tcp for multiple LISTEN sockets
#          on cfg_port (no ss dependency), then fire 2,000 connections from
#          50 concurrent client threads (sequential within each thread).
# Assert : multiple independent reactor sockets listen on the same port; the
#          engine stays alive (zero EADDRINUSE -> it would have exited 1);
#          all 2,000 connections complete with a valid HTTP status.
# Cleanup: the engine is killed on EXIT via trap (no orphaned processes).
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
PORT=${T2_PORT:-8080}
fail() { echo "T2.5.2 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_reuseport.XXXXXX")
head -c 15728640 /dev/zero > "$tmp/ds.bin"

env BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
    BLOCKVECTOR_PORT=":$PORT" "$BIN" >/dev/null 2>&1 &
pid=$!
trap 'kill -9 "$pid" 2>/dev/null || true; rm -rf "$tmp"' EXIT
sleep 0.5
kill -0 "$pid" 2>/dev/null || fail "engine died at boot (bind conflict = EADDRINUSE path)"

# --- multiple listening sockets on the same port (SO_REUSEPORT reactors) ----
porthex=$(printf '%04X' "$PORT")
listeners=$(awk -v p=":$porthex" '$4 == "0A" && $2 ~ p { n++ } END { print n+0 }' /proc/net/tcp)
[ "${listeners:-0}" -ge 2 ] || fail "expected >= 2 listening sockets on :$PORT (SO_REUSEPORT), got $listeners"
echo "T2.5.2: $listeners independent reactor sockets listening on :$PORT"

# --- 2,000 connections across 50 threads ------------------------------------
python3 - "$PORT" <<'PYEOF'
import socket
import sys
import threading

port = int(sys.argv[1])
errors = []
lock = threading.Lock()

def worker(n):
    for _ in range(40):                       # 50 threads x 40 = 2000
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=5)
            s.sendall(b"GET /v1/health/live HTTP/1.1\r\nHost: t\r\n\r\n")
            resp = s.recv(65536)
            s.close()
            if not resp.startswith(b"HTTP/1.1 200"):
                with lock:
                    errors.append(resp.split(b"\r\n", 1)[0])
        except OSError as exc:
            with lock:
                errors.append(repr(exc))

threads = [threading.Thread(target=worker, args=(i,)) for i in range(50)]
for t in threads: t.start()
for t in threads: t.join()
assert not errors, f"{len(errors)} failing connections, first: {errors[0]}"
print(f"T2.5.2: 2000 connections completed cleanly on port {port}")
PYEOF
[ $? -eq 0 ] || fail "connection sweep failed"

kill -0 "$pid" 2>/dev/null || fail "engine died under load"
echo "T2.5.2 PASS: $listeners SO_REUSEPORT reactors, 2000 connections clean, zero EADDRINUSE"
