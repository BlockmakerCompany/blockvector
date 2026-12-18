# Concrete Integration Guide

BlockVector v2.0.0 speaks Concrete 2.0.0 natively: the same 4 KB
`/dev/shm/concrete.data` slab carries the telemetry slot, the zero-copy data
plane (ingest + search) and the per-shard response mailboxes. This document is
the wire contract for producers and consumers.

- **Telemetry (`"BVM2"`)** - BlockVector publishes its RED snapshot into one
  64-byte block; a Concrete-aware monitor reads it. See Story 5.2.
- **Data plane (`"BVC2"`)** - a co-located process writes raw `int8` vectors
  plus a 64-byte command descriptor; BlockVector executes `UPSERT`, `DELETE`
  and `SEARCH` without HTTP, TCP or JSON. See Stories 7.2 / 7.3.
- **Sharding** - with `BLOCKVECTOR_SHARD_COUNT > 1` every instance owns a
  deterministic subset of the id space (`CRC32C(id) % N`). See Story 7.1.

---

## 1. Prerequisites

1. A running Concrete 2.0.0 agent that owns the slab:
   ```bash
   CONCRETE_PORT=9090 CONCRETE_SHM=/dev/shm/concrete.data ./concrete
   ```
2. The BlockVector binary (`make build`) in a directory writable for the
   dataset + WAL.
3. Linux with AVX2. The slab is 4096 bytes = 64 blocks of 64 bytes; every
   process that touches it must map the same file (`CONCRETE_SHM`).

> BlockVector and Concrete must run on the same machine (or share the slab
> through the Concrete mesh). The slab is plain shared memory: no sockets are
> needed for the data itself, only for the UDP wake-up on `CONCRETE_PORT + 1`.

---

## 2. Quick start (single node, data plane + telemetry)

```bash
# 1) Concrete agent owns the slab and its UDP trigger port
CONCRETE_PORT=9090 CONCRETE_SHM=/dev/shm/concrete.data ./concrete &

# 2) BlockVector: live store, BVM2 telemetry in block 1, BVC2 data plane
BLOCKVECTOR_DIMENSIONS=1536 \
BLOCKVECTOR_FILENAME=/tmp/ds.bin \
BLOCKVECTOR_MAX_VECTORS=100000 \
BLOCKVECTOR_TELEMETRY_MODE=concrete \
BLOCKVECTOR_CONCRETE_DATA_ENABLED=1 \
CONCRETE_SHM=/dev/shm/concrete.data CONCRETE_PORT=9090 \
./bin/blockvector &

curl http://localhost:8080/v1/health/ready
```

With the defaults above the block map is:

| Block | Owner | Contents |
|-------|-------|----------|
| 0 | shared | `OFFSET_DIRTY` bitmap (qword at `shm+8`) |
| 1 | BlockVector telemetry | `"BVM2"` RED snapshot |
| 2 | BlockVector data plane | `"BVC2"` command descriptor |
| 3..26 | BlockVector data plane | raw `int8` payload window (24 x 64 B) |
| 27..29 | BlockVector data plane | response mailbox of shard 0 |
| 30..47 | - | free (La Roca Grid reserves 48..63) |

---

## 3. The SHM slab and the block map

The slab is addressed in 64-byte blocks. `OFFSET_DIRTY` lives in the first
qword of Block 0's payload area (`shm + 8`): bit *n* says "block *n*
changed". Block 0 itself is never assigned to a producer.

Reserved ranges, validated at boot (`src/concrete/concrete_geom.asm`):

| Range | Variable | Default |
|-------|----------|---------|
| dirty bitmap | - | Block 0 |
| telemetry slot | `BLOCKVECTOR_CONCRETE_BLOCK` | `1` (only when telemetry mode is `concrete`) |
| command block | `BLOCKVECTOR_CONCRETE_CMD_BLOCK` | `2` |
| payload window | `BLOCKVECTOR_CONCRETE_PAYLOAD_BASE` + `_BLOCKS` | `3` + `24` |
| response region | `BLOCKVECTOR_CONCRETE_RESP_BASE` + `_BLOCKS` x `SHARD_COUNT` | `27` + `3` x 1 |

Every range must be inside `1..47` (`1..63` with
`BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS=1`) and strictly disjoint from every
other range. Any collision, block 0 usage or ceiling breach aborts the boot
with **exit code 5** and a diagnostic on stderr - before serving traffic.

Worked examples:

| Topology | CMD | PAYLOAD | RESP region | Result |
|----------|-----|---------|-------------|--------|
| 1 shard, defaults | 2 | 3..26 | 27..29 | fits |
| 7 shards, defaults | 2 | 3..26 | 27..47 | exactly fills the app ceiling |
| 12 shards, grid opt-in | 2 | 3..26 | 27..62 | needs `ALLOW_GRID_BLOCKS=1` |
| 13 shards, grid opt-in | 2 | 3..26 | 27..65 | **exit 5** (beyond block 63) |

`BLOCKVECTOR_CONCRETE_PAYLOAD_BLOCKS` trades chunk size for dimension range:
`dimensions` up to `PAYLOAD_BLOCKS * 64` fit in one chunk; larger vectors are
split into `ceil(dimensions / (PAYLOAD_BLOCKS * 64))` chunks (max 64).

---

## 4. Configuration reference

All variables are optional. Values outside the documented range abort boot
with exit 1 (parse) or exit 5 (geometry).

| Variable | Range / values | Default | Meaning |
|----------|----------------|---------|---------|
| `CONCRETE_SHM` | path | `/dev/shm/concrete.data` | slab file |
| `CONCRETE_PORT` | 1..65534 | `9090` | wake-up datagrams go to `PORT+1` |
| `BLOCKVECTOR_CONCRETE_DATA_ENABLED` | `0`/`1` | `0` | arms the 1 ms scanner timer |
| `BLOCKVECTOR_CONCRETE_CMD_BLOCK` | 0..63 | `2` | command descriptor block |
| `BLOCKVECTOR_CONCRETE_PAYLOAD_BASE` | 0..63 | `3` | first payload block |
| `BLOCKVECTOR_CONCRETE_PAYLOAD_BLOCKS` | 1..48 | `24` | payload blocks per chunk |
| `BLOCKVECTOR_CONCRETE_RESP_BASE` | 0..63 | `27` | first response block |
| `BLOCKVECTOR_CONCRETE_RESP_BLOCKS` | 1..16 | `3` | blocks owned per shard |
| `BLOCKVECTOR_CONCRETE_BLOCK` | 0..63 | `1` | BVM2 telemetry block |
| `BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS` | `0`/`1` | `0` | allow blocks 48..63 |
| `BLOCKVECTOR_SHARD_COUNT` | 1..16 | `1` | total shards |
| `BLOCKVECTOR_SHARD_ID` | 0..count-1 | `0` | this instance |
| `BLOCKVECTOR_TELEMETRY_MODE` | `none`/`pubsub`/`concrete` | `none` | BVM2 producer |
| `BLOCKVECTOR_DIMENSIONS` | 32..4096, multiple of 32 | `1536` | vector width |

---

## 5. Producing commands (`"BVC2"`)

Write the payload first, then the 64-byte descriptor at
`shm_base + CMD_BLOCK * 64`. The engine reads the descriptor with a stabilized
AVX2 double read, so a torn write is simply retried on the next tick.

| Offset | Size | Field | Notes |
|--------|------|-------|-------|
| +0 | u32 | `cmd_crc32` | CRC32C over bytes `[+4 .. +63]` |
| +4 | u32 | `magic` | `"BVC2"` (`0x32435642` LE) |
| +8 | u64 | `req_id` | non-zero, different from the previous one |
| +16 | u8 | `op_code` | `1` UPSERT, `2` DELETE, `3` SEARCH |
| +17 | u8 | `target_shard` | `0xFF` = AUTO, or `0..15` |
| +18 | u8 | `top_k` | SEARCH only |
| +19 | u8 | `chunk_idx` | 0-based |
| +20 | u8 | `chunk_count` | `ceil(dimensions / chunk bytes)` |
| +21 | u8 | `flags` | reserved, `0` |
| +22 | u16 | `chunk_byte_len` | payload bytes of this chunk |
| +24 | u64 | `vector_id` | UPSERT/DELETE key; `0` on SEARCH |
| +32 | u32 | `payload_crc32` | CRC32C of the chunk window |
| +36 | u32 | `full_vec_crc32` | CRC32C of the assembled vector |
| +40 | 24 B | reserved | zero |

Rules enforced by the scanner:

- `magic == "BVC2"`, `req_id != 0` and `req_id !=` the last consumed id.
- `cmd_crc32` matches the hardware CRC32C of `[+4..+63]`.
- `op_code` is 1..3; `target_shard` is `0xFF` or `0..15`.
- `chunk_count` is exactly `ceil(dimensions / (PAYLOAD_BLOCKS * 64))`,
  `chunk_idx < chunk_count` and `chunk_byte_len` is the exact size of that
  chunk (`min(remaining, PAYLOAD_BLOCKS * 64)`).
- UPSERT/SEARCH payloads must not contain the `-128` lane (`0x80`); it is
  rejected because the AVX2 kernel works on signed int8.
- DELETE needs no payload (chunk fields are ignored, `vector_id != 0`).

### Python producer

```python
import mmap, os, struct

def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 & (-(crc & 1)))
    return crc ^ 0xFFFFFFFF

fd = os.open("/dev/shm/concrete.data", os.O_RDWR)
slab = mmap.mmap(fd, 4096)
req = 0

def bvc2(op, vector_id=0, top_k=0, target=0xFF, chunk_idx=0, chunk_count=1,
         chunk_len=0, payload_crc=0, full_crc=0):
    global req
    req += 1
    block = bytearray(64)
    block[4:8] = b"BVC2"
    struct.pack_into("<Q", block, 8, req)     # req_id
    block[16], block[17], block[18] = op, target, top_k
    block[19], block[20] = chunk_idx, chunk_count
    struct.pack_into("<H", block, 22, chunk_len)
    struct.pack_into("<Q", block, 24, vector_id)
    struct.pack_into("<I", block, 32, payload_crc)
    struct.pack_into("<I", block, 36, full_crc)
    struct.pack_into("<I", block, 0, crc32c(bytes(block[4:])))
    slab[2 * 64:3 * 64] = block                # CMD_BLOCK=2
    return req

payload = bytes(127 if i == 5 else 0 for i in range(1536))
slab[3 * 64:3 * 64 + 1536] = payload           # PAYLOAD_BASE=3
req = bvc2(1, vector_id=42, chunk_len=1536,
           payload_crc=crc32c(payload), full_crc=crc32c(payload))
```

---

## 6. Reading responses

Shard `S` owns `RESP_BLOCKS * 64` bytes at:
`(RESP_BASE + S * RESP_BLOCKS) * 64`.

Capacity is derived from the geometry:

| `RESP_BLOCKS` | bytes | `MAX_SHM_TOPK` = blocks*4 - 1 |
|---------------|-------|------------------------------|
| 1 | 64 | 3 |
| 2 | 128 | 7 |
| 3 (default) | 192 | 11 |
| 4 | 256 | 15 |
| 8 | 512 | 31 |
| 16 | 1024 | 63 |

Header (16 bytes, always 16-byte aligned):

| Offset | Size | Field |
|--------|------|-------|
| +0 | u32 | `resp_crc32` over `[+4 .. RESP_BLOCKS*64)` |
| +4 | u8 | `status` |
| +5 | u8 | `shard_id` |
| +6 | u8 | `hit_count` |
| +7 | u8 | echoed `op_code` |
| +8 | u64 | echoed `req_id` |

Status codes: `0` OK, `1` NOT_FOUND, `2` BAD_REQUEST, `3` CAPACITY_EXCEEDED,
`4` CHUNK_ACK.

Mutation body (`UPSERT` / `DELETE`): `+16` `committed_lsn` u64, `+24`
`vector_id` u64, `+32` `live_vectors` u32, zero padded.

Search body: `hit_count` entries of 16 bytes `{vector_id u64, score i32,
reserved u32}`, sorted strictly descending by score, zero padded.

The producer commits with an anti-torn sequence: body `SFENCE`, CRC field,
`SFENCE`, then one atomic `LOCK OR` of the exact `RESP_BLOCKS`-bit mask into
`OFFSET_DIRTY`, followed by a 1-byte UDP datagram (`"!"`) to
`127.0.0.1:(CONCRETE_PORT + 1)`. A reader that validates `resp_crc32` and
`req_id` always sees a complete snapshot.

### Python consumer

```python
resp_off = (27 + shard * 3) * 64          # RESP_BASE + shard * RESP_BLOCKS
resp_blocks = 3
crc, status, shard_id, hits, op = struct.unpack_from("<IBBBB", slab, resp_off)
req_id = struct.unpack_from("<Q", slab, resp_off + 8)[0]
assert crc == crc32c(slab[resp_off + 4:resp_off + resp_blocks * 64])
hits_list = [struct.unpack_from("<QiI", slab, resp_off + 16 + i * 16)
             for i in range(hits)]       # [(vector_id, score, reserved), ...]
```

---

## 7. Multi-chunk transfers

A chunk is `PAYLOAD_BLOCKS * 64` bytes (1536 B with defaults). For
`dimensions = 3072` there are 2 chunks:

1. Chunk 0: `chunk_idx=0`, `chunk_count=2`, `chunk_byte_len=1536`, a **fresh
   `req_id`**, `full_vec_crc32` over the complete 3072-byte vector.
   The mailbox answers `status=4` (CHUNK_ACK).
2. Chunk 1: `chunk_idx=1`, same `chunk_count`, `chunk_byte_len=1536`, another
   fresh `req_id`. The engine stages it at `chunk_idx * chunk bytes`, verifies
   `full_vec_crc32` and dispatches.

Each chunk has its own `req_id`: the engine assembles by `chunk_idx`, so
chunks may even arrive out of order.

---

## 8. Out-of-order mesh healing

Concrete replicates each 64-byte block as an independent UDP datagram, so the
command block can land before the trailing payload blocks. When the payload
CRC32C does not match, BlockVector keeps the request pending and retries on
every 1 ms tick for up to **50 ticks (50 ms)**; once the payload completes the
operation executes exactly once. After 50 ticks the request is answered with
`status=2 (BAD_REQUEST)` and its `req_id` is consumed so it can never execute
later.

---

## 9. Sharding semantics

`owner = CRC32C(struct.pack("<Q", vector_id)) % SHARD_COUNT` over the 8
little-endian id bytes (hardware CRC32C, seed `0xFFFFFFFF`, final complement).

- `target_shard = 0xFF`:
  - UPSERT / DELETE: only the owner instance writes to its WAL/index and
    answers. Non-owners return in registers: zero syscalls.
  - SEARCH: every shard scans its own dataset and writes its own mailbox;
    the client merges the per-shard Top-K.
- `target_shard = 0..15`: only that shard executes.

The same ownership rule guards the HTTP plane: `POST /v1/vectors` and
`DELETE /v1/vectors/{id}` answer `421 Misdirected Request` with
`X-Owner-Shard: <n>` and the JSON envelope
`{"error":{"code":"MISDIRECTED_SHARD",...}}` when the id belongs to another
shard, without touching the WAL.

On restart, recovery aborts with **exit 4** if any persisted WAL frame or live
snapshot slot belongs to a foreign shard (a swapped `SHARD_ID` can never
silently split-brain the data).

Sharded deployment tip: run one BlockVector process per shard with its own
`BLOCKVECTOR_FILENAME` (dataset + WAL) but a shared slab; give each shard the
same `SHARD_COUNT` and its own `SHARD_ID`.

---

## 10. Coexistence with `"BVM2"` telemetry

Telemetry (`BLOCKVECTOR_TELEMETRY_MODE=concrete`) and the data plane can be
enabled together: they only need disjoint blocks. The telemetry slot is
validated only when telemetry mode is `concrete`, so a data-plane-only
deployment leaves block 1 free. `OFFSET_DIRTY` is shared: telemetry sets its
own bit with `LOCK BTS`, the mailbox sets its `RESP_BLOCKS` bits with one
`LOCK OR`.

---

## 11. Verifying an integration

```bash
make unit-tests            # sharding_test.c: CRC32C parity + distribution
make test-v2               # includes the Concrete data-plane integration suite
bash tests/v2/test_sharding_guard.sh        # T7.1.1
bash tests/v2/test_concrete_data_rx.sh      # T7.2.1
bash tests/v2/test_concrete_resp_mailbox.sh # T7.3.1
bash tests/v2/test_concrete_sharded_e2e.sh  # T7.3.2 (3 shards, ground truth)
```

---

## 12. Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| boot exits 5 | block ranges overlap, block 0 used, or a range exceeds 47 (63 needs `ALLOW_GRID_BLOCKS=1`) |
| command ignored forever | `req_id` reused, magic wrong, command CRC mismatch, or chunk geometry inconsistent with `BLOCKVECTOR_DIMENSIONS` |
| `status=2` right after a command | payload CRC never matched for 50 ticks (payload blocks missing), a `-128` lane, a bad `top_k` (0 or `> RESP_BLOCKS*4-1`), or a bad full-vector CRC |
| `status=1` | DELETE of an id that is absent (or owned by another shard) |
| `status=3` | in-flight query ceiling reached (`BLOCKVECTOR_MAX_INFLIGHT`) |
| HTTP mutation answers 421 | the id belongs to another shard; route it to `X-Owner-Shard` |
| restart exits 4 | the dataset/WAL contains vectors of another shard: fix `BLOCKVECTOR_SHARD_ID` (never delete the WAL to "fix" it) |
| no UDP wake-up | nothing listens on `CONCRETE_PORT + 1`, or the response never committed |
