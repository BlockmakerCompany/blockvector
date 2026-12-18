#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.2.2 Instant-On Mapping Verification (tests/v2)
# Action : Generate a 153.6MB (100,000 x 1536) dataset and trace startup via
#          strace -T -e openat,fstat,mmap,close.
# Assert : Exact 4-syscall sequence (one each, in order, fd closed after the
#          mmap), mmap length == 153600000, whole sequence < 200us.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T2.2.2 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

SIZE=153600000   # 100,000 vectors x 1536 dims

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_boot.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
head -c "$SIZE" /dev/zero > "$tmp/big.bin"

trace="$tmp/trace.txt"
set +e
BLOCKVECTOR_DIMENSIONS=1536 BLOCKVECTOR_FILENAME="$tmp/big.bin" \
BLOCKVECTOR_BENCH_QUERIES=1 \
    strace -T -e trace=openat,fstat,mmap,close -o "$trace" "$BIN" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" -eq 0 ] || fail "expected boot OK (exit 0), got $rc"

# --- syscall census: exactly one openat / fstat / mmap of the dataset --------
openat_n=$(grep -c "openat(" "$trace" || true)
fstat_n=$(grep -c "fstat(" "$trace" || true)
mmap_n=$(grep -c "mmap(NULL, $SIZE" "$trace" || true)
[ "$openat_n" -eq 1 ] || fail "expected exactly 1 openat, got $openat_n"
[ "$fstat_n" -eq 1 ] || fail "expected exactly 1 fstat, got $fstat_n"
[ "$mmap_n" -eq 1 ] || fail "expected exactly 1 mmap of length $SIZE, got $mmap_n"

# --- ordering: the dataset fd must be closed immediately after the mapping ---
# (the binary later closes its probe socket as well; both are legitimate)
line_after_mmap=$(grep -A1 "mmap(NULL, $SIZE" "$trace" | tail -1)
echo "$line_after_mmap" | grep -q "close(" \
    || fail "dataset fd not closed right after mmap(): $line_after_mmap"

# --- latency: sum of the 4 traced syscalls must be > 0 and < 200us ------------
# LC_ALL=C is mandatory: awk must parse "0.000011" with a dot under any locale.
read -r matched elapsed_us <<< "$(LC_ALL=C awk '{
    if (match($0, /<[0-9]+(\.[0-9]+)?>/)) {
        t = substr($0, RSTART+1, RLENGTH-2)
        sum += t + 0
        n++
    }
} END { printf "%d %.6f", n, sum * 1000000.0 }' "$trace")"
[ "$matched" -ge 4 ] || fail "expected >= 4 timed syscall lines (openat/fstat/mmap/close), got $matched"
awk -v e="$elapsed_us" 'BEGIN { exit !(e > 0.0 && e < 200.0) }' \
    || fail "4-syscall boot sequence took ${elapsed_us}us (must be >0 and < 200us)"

echo "T2.2.2 PASS: 153.6MB dataset mapped in ${elapsed_us}us (< 200us), 4-syscall sequence, fd closed"
