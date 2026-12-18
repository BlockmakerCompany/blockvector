#!/usr/bin/env python3
"""
BlockVector v2.0.0 — test-only synthetic fixture generator.

Emits a deterministic little-endian int8 dataset of `count` vectors of
`dims` bytes each for the integration/benchmark harness. Production
deployments boot an empty WAL/store instead (Epic 3), so this generator
is NEVER shipped in the runtime container.

Constraints:
  * bytes are int8 in [-127, +127] — the -128 byte (0x80) is forbidden:
    a saturated int8 negation would overflow in the SIMD lanes;
  * deterministic: same --seed -> identical file (Mersenne Twister via
    random.Random + randbytes, with 0x80 mapped to 0x7f).

Example:
    python3 tests/v2/fixtures/gen_vectors.py --count 1000 --dims 1536 \
        --seed 42 --out /tmp/test.bin
"""
import argparse
import random
import sys

# 64KB staging window: matches the engine's RX/flush granularity.
CHUNK_BYTES = 1 << 20  # 1MB write chunks


def generate(count: int, dims: int, seed: int, out: str) -> int:
    total = count * dims
    rng = random.Random(seed)
    written = 0
    with open(out, "wb") as f:
        while written < total:
            n = min(CHUNK_BYTES, total - written)
            chunk = rng.randbytes(n).replace(b"\x80", b"\x7f")
            f.write(chunk)
            written += n
    return written


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=100000,
                   help="number of vectors (default 100000)")
    p.add_argument("--dims", type=int, default=1536,
                   help="bytes per vector, multiple of 32 (default 1536)")
    p.add_argument("--seed", type=int, default=42,
                   help="Mersenne Twister seed for determinism (default 42)")
    p.add_argument("--out", required=True, help="output .bin path")
    args = p.parse_args()

    if args.count <= 0 or args.dims <= 0:
        p.error("--count and --dims must be positive")
    if args.dims % 32 != 0:
        p.error("--dims must be a multiple of 32 (AVX2 lane width)")

    written = generate(args.count, args.dims, args.seed, args.out)
    print(f"gen_vectors: wrote {written} bytes "
          f"({args.count} x {args.dims}, seed {args.seed}) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
