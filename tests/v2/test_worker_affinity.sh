#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.4.1 Thread Pinning & Zero-Migration Check (tests/v2)
# Action : Boot the engine on a multi-core container and inspect
#          /proc/<pid>/task/*/status (Cpus_allowed_list and
#          nonvoluntary_ctxt_switches); fire 5,000 queries via the boot bench
#          hook (BLOCKVECTOR_BENCH_QUERIES) and trace clone() under strace.
# Assert : Exactly W tasks exist (master + W-1 workers); every task is pinned
#          to a distinct core; zero new threads are spawned across 5,000
#          queries (clone count == W-1 total, no clone3).
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T2.4.1 FAIL: $1"; exit 1; }
[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

NPROC=$(nproc)
W=$(( NPROC > 64 ? 64 : NPROC ))      # MAX_WORKERS cap
echo "T2.4.1: host reports $NPROC hardware threads -> W=$W"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_workers.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
head -c 15728640 /dev/zero > "$tmp/ds.bin"          # 10,240 x 1536

run_bench() {   # $1 = query count
    env BLOCKVECTOR_BENCH_QUERIES="$1" \
        BLOCKVECTOR_DIMENSIONS=1536 \
        BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
        "$@"
}

# ---------------------------------------------------------------------------
# Phase 1: live /proc audit — task set, pinning, migration counters
# ---------------------------------------------------------------------------
env BLOCKVECTOR_BENCH_QUERIES=5000 \
    BLOCKVECTOR_DIMENSIONS=1536 \
    BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
    "$BIN" >/dev/null 2>&1 &
pid=$!
sleep 0.5

[ -d "/proc/$pid/task" ] || fail "engine not alive 0.5s after boot"
task_list=$(ls "/proc/$pid/task")
task_n=$(echo "$task_list" | wc -l)
[ "$task_n" -eq "$W" ] || fail "expected exactly $W tasks, got $task_n"

masks=""
nonvol_max=0
for t in $task_list; do
    status="/proc/$pid/task/$t/status"
    m=$(awk '/^Cpus_allowed_list/{print $2}' "$status")
    # a pinned task must expose a single-core mask (range "N" or "N-N")
    case "$m" in
        *-*) [ "$(echo "$m" | cut -d- -f1)" = "$(echo "$m" | cut -d- -f2)" ] \
            || fail "task $t not pinned to a single core: '$m'" ;;
    esac
    masks="$masks $m"
    nv=$(awk '/^nonvoluntary_ctxt_switches/{print $2}' "$status")
    [ "${nv:-0}" -lt 1000 ] || fail "task $t shows $nv nonvoluntary ctxt switches (migration/mispin)"
    [ "$nv" -gt "$nonvol_max" ] && nonvol_max=$nv || true
done
distinct=$(echo $masks | tr ' ' '\n' | sort -u | wc -l)
[ "$distinct" -eq "$W" ] || fail "cores not distinct across tasks: $(echo $masks)"

wait "$pid" || fail "engine exited non-zero under bench load"
echo "T2.4.1: $W tasks pinned to distinct cores (max nonvoluntary=$nonvol_max), 5000 queries clean"

# ---------------------------------------------------------------------------
# Phase 2: zero thread-spawn across 5,000 queries (strace census)
# ---------------------------------------------------------------------------
strace -f -e trace=clone,clone3 -o "$tmp/trace.txt" \
    env BLOCKVECTOR_BENCH_QUERIES=5000 \
    BLOCKVECTOR_DIMENSIONS=1536 \
    BLOCKVECTOR_FILENAME="$tmp/ds.bin" \
    "$BIN" >/dev/null 2>&1

clones=$(grep -c "clone(" "$tmp/trace.txt" || true)
clone3=$(grep -c "clone3(" "$tmp/trace.txt" || true)
expected=$(( W - 1 ))
[ "$clones" -eq "$expected" ] || fail "expected $expected clone() calls (W-1, boot only), got $clones"
[ "$clone3" -eq 0 ] || fail "unexpected clone3() calls: $clone3"

echo "T2.4.1 PASS: W=$W tasks, distinct pins, $clones clone() at boot only, zero spawns across 5000 queries"
