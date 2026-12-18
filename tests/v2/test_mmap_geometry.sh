#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.2.1 Corrupt Geometry Rejection (tests/v2)
# Action : Create a 1,537-byte dummy file with BLOCKVECTOR_DIMENSIONS=1536 and
#          boot the binary; also exercise the empty-file and open-fault paths.
# Assert : Process terminates immediately with exit code 2 and zero open
#          sockets (no socket() call is ever traced).
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T2.2.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

run_expect_2() {
    local desc="$1"; shift
    set +e
    out=$(strace -f -e trace=socket,bind,openat,fstat,mmap,close "$@" "$BIN" 2>&1)
    rc=$?
    set -e
    [ "$rc" -eq 2 ] || fail "$desc: expected exit 2, got $rc"
    if echo "$out" | grep -q "socket("; then
        fail "$desc: socket() traced — must exit before any socket is opened"
    fi
}

# --- 1) 1537-byte file vs DIMENSIONS=1536: remainder != 0 --------------------
head -c 1537 /dev/zero > "$tmp/dummy.bin"
run_expect_2 "1537-byte file" env BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/dummy.bin"
echo "$out" | grep -q "geometry fault" || fail "expected geometry fault message on STDERR"

# --- 2) Empty file (st_size == 0) -------------------------------------------
: > "$tmp/empty.bin"
run_expect_2 "empty file" env BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/empty.bin"
echo "$out" | grep -q "st_size == 0" || fail "expected st_size==0 fault message"

# --- 3) Nonexistent file ------------------------------------------------------
run_expect_2 "missing file" env BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/does-not-exist.bin"

# --- 4) Exact multiple passes the guard and reaches the serving plane --------
# The engine now serves forever on a valid dataset; BENCH_QUERIES=1 gives a
# deterministic clean exit (exit 0) that still exercises the full boot chain.
head -c 1536 /dev/zero > "$tmp/one.bin"
set +e
BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/one.bin" \
    BLOCKVECTOR_BENCH_QUERIES=1 "$BIN" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" -eq 0 ] || fail "1-vector dataset expected boot OK (exit 0), got $rc"

echo "T2.2.1 PASS: corrupt/empty/missing datasets exit 2 with zero sockets; valid geometry boots"
