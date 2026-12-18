#!/usr/bin/env python3
"""
BlockVector v2.0.0 — T2.9.2: test fixture generator bounds check.

Invokes tests/v2/fixtures/gen_vectors.py and asserts:
  * exact file size (count * dims bytes),
  * determinism: identical bytes across runs with the same seed,
  * zero 0x80 (-128) bytes (int8 negation-overflow guard),
  * non-determinism across different seeds.

Usage: test_fixture_gen.py
"""
import os
import subprocess
import sys
import tempfile

GEN = os.path.join(os.path.dirname(__file__), "fixtures", "gen_vectors.py")


def generate(tmp: str, seed: int, count: int = 1000, dims: int = 1536) -> str:
    out = os.path.join(tmp, f"ds_seed{seed}.bin")
    subprocess.run(
        [sys.executable, GEN, "--count", str(count), "--dims", str(dims),
         "--seed", str(seed), "--out", out],
        check=True, timeout=120,
    )
    return out


def main() -> int:
    expected = 1000 * 1536
    with tempfile.TemporaryDirectory() as tmp:
        out1 = generate(tmp, seed=42)
        size = os.path.getsize(out1)
        assert size == expected, f"size {size} != {expected}"
        with open(out1, "rb") as f:
            blob1 = f.read()
        assert b"\x80" not in blob1, "0x80 (-128) byte found in fixture"

        # determinism with the same seed
        out2 = generate(tmp, seed=42)
        with open(out2, "rb") as f:
            blob2 = f.read()
        assert blob1 == blob2, "same seed produced different bytes"

        # different seed must differ
        out3 = generate(tmp, seed=43)
        with open(out3, "rb") as f:
            blob3 = f.read()
        assert blob1 != blob3, "different seed produced identical bytes"

    print("T2.9.2 PASS: gen_vectors exact size, deterministic, zero 0x80 bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
