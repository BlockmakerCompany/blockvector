#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.1.1 Static Zero-Libc ELF Audit (tests/v2)
# Action : Inspect ./bin/blockvector with ldd and readelf -d.
# Assert : ldd outputs "not a dynamic executable"; zero NEEDED shared libs.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=./bin/blockvector
fail() { echo "T2.1.1 FAIL: $1"; exit 1; }

[ -x "$BIN" ] || fail "binary $BIN missing (run make build-v2)"

ldd_out=$(LC_ALL=C ldd "$BIN" 2>&1 || true)
# Locale/toolchain-independent assertion: a zero-libc static binary carries
# no PT_INTERP program header (no dynamic loader), regardless of musl/glibc.
if readelf -l "$BIN" 2>/dev/null | grep -q "INTERP"; then
    fail "PT_INTERP present: binary requests a dynamic loader"
fi

# ldd wording differs between glibc ("not a dynamic executable") and musl
# ("Not a valid dynamic program"); accept either, case-insensitive.
echo "$ldd_out" | grep -Eiq "not a dynamic executable|not a valid dynamic program" \
    || fail "ldd does not report a static binary: $ldd_out"

if readelf -d "$BIN" | grep -q "NEEDED"; then
    readelf -d "$BIN"
    fail "dynamic NEEDED shared library entries found"
fi

# Bonus hardening: the binary must be a static PIE-less ELF EXEC, not DYN.
if [ "$(readelf -h "$BIN" | awk '/Type:/{print $2}')" = "DYN" ]; then
    fail "unexpected ELF type DYN"
fi

echo "T2.1.1 PASS: static zero-libc ELF (ldd clean, no NEEDED entries)"
