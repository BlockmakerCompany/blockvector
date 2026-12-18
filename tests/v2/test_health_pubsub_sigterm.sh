#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.8.1 driver: health probes, 1,000-search load,
# metrics published to the REAL La Roca PubSub broker (docker compose),
# zero dynamic allocation, and graceful SIGTERM teardown < 50ms.
#
# Allocation audit: the engine is zero-libc, so /proc/<pid>/maps must never
# contain a [heap] segment (brk was never called) and the full map set must
# be byte-identical across the load (no mmap after the single dataset map).
# A strace -e brk,mmap audit was rejected because ptrace stops serialize
# every reactor syscall and collapse throughput by ~100x.
#
# When BLOCKVECTOR_PUBSUB_ADDR is unset (plain host run) the broker
# read-back is skipped with an explicit note; compose runs assert it.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
PORT=${T2_PORT:-8082}
PUBSUB=${BLOCKVECTOR_PUBSUB_ADDR:--}
fail() { echo "T2.8.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_hs.XXXXXX")
head -c 15728640 /dev/zero > "$tmp/ds.bin"

export BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/ds.bin"
export BLOCKVECTOR_PORT=":$PORT"
"$BIN" >/dev/null 2>&1 &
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

grep -q "\[heap\]" "/proc/$pid/maps" && fail "brk-created [heap] segment found"
md5sum "/proc/$pid/maps" > "$tmp/maps_before"

# probes + 1,000 searches (+ broker read-back when a broker is configured)
python3 tests/v2/test_sigterm_health.py "$PORT" "$PUBSUB" \
    || { echo "T2.8.1 DIAG: engine state=$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null) \
tasks=$(ls "/proc/$pid/task" 2>/dev/null | wc -l) alive=$(kill -0 "$pid" 2>/dev/null && echo yes || echo no)";
          fail "health probes / load / metrics frame failed"; }

sleep 0.4
grep -q "\[heap\]" "/proc/$pid/maps" && fail "brk-created [heap] segment found"
md5sum "/proc/$pid/maps" > "$tmp/maps_after"
cmp -s "$tmp/maps_before" "$tmp/maps_after" || fail "address space changed during load (mmap post-boot)"

# --- graceful SIGTERM: exit 0 in < 50ms ------------------------------------
t0=$(date +%s%N)
kill -TERM "$pid"
wait "$pid"
rc=$?
t1=$(date +%s%N)
ms=$(( (t1 - t0) / 1000000 ))
trap - EXIT
rm -rf "$tmp"
[ "$rc" -eq 0 ] || fail "SIGTERM exit code $rc"
[ "$ms" -lt 50 ] || fail "teardown took ${ms}ms (budget 50)"
echo "T2.8.1 PASS: probes + 1000 searches clean, zero allocations, SIGTERM exit 0 in ${ms}ms"
