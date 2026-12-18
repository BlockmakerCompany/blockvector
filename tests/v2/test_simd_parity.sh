#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 — T2.3.1 Mathematical Parity & Saturation Bounds driver
# Compiles tests/v2/test_simd_parity.c against kernel_avx2.o (pure NASM,
# static, no GOT/PLT) plus the callee-saved sentinel trampoline, then runs it.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

fail() { echo "T2.3.1 FAIL: $1"; exit 1; }

[ -f build/v2/simd/kernel_avx2.o ] || fail "kernel_avx2.o missing (run make build-v2)"

command -v gcc >/dev/null 2>&1 || fail "gcc not available in this environment"

mkdir -p build/v2/tests
nasm -f elf64 -Isrc/include/ src/simd/kernel_avx2_tramp.asm -o build/v2/tests/kernel_avx2_tramp.o

gcc -O2 -Wall src/simd/kernel_avx2_test.c \
    build/v2/simd/kernel_avx2.o \
    build/v2/tests/kernel_avx2_tramp.o \
    -o build/v2/tests/test_simd_parity

build/v2/tests/test_simd_parity
