#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.1.2 Environment Override & Invalid Dimension Guard
# Action : BLOCKVECTOR_DIMENSIONS=1500 ./bin/blockvector (not multiple of 32),
#          then BLOCKVECTOR_DIMENSIONS=1536 with BLOCKVECTOR_PORT=:9090.
# Assert : invalid dimension exits immediately with status 1 (and a STDERR
#          fault message); valid configuration binds TCP :9090 (strace audit).
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T2.1.2 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

# --- 1) Non-multiple-of-32 dimensions must hard-exit with status 1 ----------
set +e
out=$(BLOCKVECTOR_DIMENSIONS=1500 "$BIN" 2>&1)
rc=$?
set -e
[ "$rc" -eq 1 ] || fail "DIMENSIONS=1500 expected exit 1, got $rc"
echo "$out" | grep -q "BLOCKVECTOR_DIMENSIONS" \
    || fail "expected .rodata fault message on STDERR, got: $out"

# --- 2) Non-numeric dimensions must hard-exit with status 1 -----------------
set +e
BLOCKVECTOR_DIMENSIONS=abc "$BIN" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" -eq 1 ] || fail "DIMENSIONS=abc expected exit 1, got $rc"

# --- 3) Zero dimensions must hard-exit with status 1 ------------------------
set +e
BLOCKVECTOR_DIMENSIONS=0 "$BIN" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" -eq 1 ] || fail "DIMENSIONS=0 expected exit 1, got $rc"

# --- 4) Oversized dimensions (> 4096) must hard-exit with status 1 ----------
set +e
BLOCKVECTOR_DIMENSIONS=4128 "$BIN" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" -eq 1 ] || fail "DIMENSIONS=4128 expected exit 1, got $rc"

# --- 5) Invalid port must hard-exit with status 1 ---------------------------
set +e
BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_PORT=:99999 "$BIN" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" -eq 1 ] || fail "PORT=:99999 expected exit 1, got $rc"

# --- 6) Valid config: parse env, bind TCP :9090 (strace syscall audit) ------
tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_env.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
# Self-provision the dataset: the engine must never depend on legacy blobs
# sitting in the repo root (they are purged/not shipped since Story 2.9).
head -c 1536 /dev/zero > "$tmp/ds.bin"      # 1 vector x 1536 dims
trace=$(mktemp "${TMPDIR:-/tmp}/bv_trace.XXXXXX")
set +e
BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_PORT=:9090 BLOCKVECTOR_BENCH_QUERIES=1 \
    BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
    strace -f -e trace=socket,bind,close -o "$trace" "$BIN" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" -eq 0 ] || fail "valid config expected exit 0, got $rc"
grep -q "socket(AF_INET, SOCK_STREAM" "$trace" \
    || fail "expected AF_INET/SOCK_STREAM socket() call"
grep -q "sin_port=htons(9090)" "$trace" \
    || fail "expected bind to port 9090 (cfg_port_net), trace: $(cat "$trace")"
rm -f "$trace"

echo "T2.1.2 PASS: envp overrides honored; invalid dimensions/ports exit 1; valid config binds :9090"
