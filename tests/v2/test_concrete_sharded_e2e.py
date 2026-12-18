#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T7.3.2: 3-shard shared-nothing scatter-gather E2E.

Boots three BlockVector processes (SHARD_COUNT=3, SHARD_ID=0,1,2) on one
shared Concrete slab, ingests 600 random int8 vectors via "BVC2" OP_UPSERT
(AUTO hash routing), deletes 30 via OP_DELETE and runs 50 OP_SEARCH
(top_k=10, target_shard=0xFF) merging the three CRC32C-verified mailbox
windows (27..29, 30..32, 33..35).

Asserts: each vector lives on exactly one shard (sum of live == 570), the
per-shard WALs hold strictly their owned subset, deleted ids never appear,
and the merged Top-10 matches an exact int32 dot-product ground truth.
"""
import json
import mmap
import os
import random
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

BIN = "./bin/blockvector"
DIMS = 1536
SHARDS = 3
PORT_BASE = int(os.environ.get("T732_PORT", "8150"))
CONCRETE_PORT = int(os.environ.get("T732_CONCRETE_PORT", "9104"))
SHM_SIZE = 4096
CMD_BLOCK = 2
PAYLOAD_BASE = 3
RESP_BASE = 27
RESP_BLOCKS = 3
VECTORS = 600
DELETES = 30
SEARCHES = 50
TOPK = 10


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 & (-(crc & 1)))
    return crc ^ 0xFFFFFFFF


def owner_of(vec_id):
    return crc32c(struct.pack("<Q", vec_id)) % SHARDS


def boot_env(idx, filename, shm):
    env = dict(os.environ)
    env.update({
        "BLOCKVECTOR_DIMENSIONS": str(DIMS),
        "BLOCKVECTOR_FILENAME": filename,
        "BLOCKVECTOR_PORT": f":{PORT_BASE + idx}",
        "BLOCKVECTOR_MAX_VECTORS": "600",
        "BLOCKVECTOR_SHARD_COUNT": str(SHARDS),
        "BLOCKVECTOR_SHARD_ID": str(idx),
        "BLOCKVECTOR_CONCRETE_DATA_ENABLED": "1",
        "BLOCKVECTOR_CONCRETE_RESP_BASE": str(RESP_BASE),
        "BLOCKVECTOR_CONCRETE_RESP_BLOCKS": str(RESP_BLOCKS),
        "CONCRETE_SHM": shm,
        "CONCRETE_PORT": str(CONCRETE_PORT),
    })
    return env


def wait_up(port):
    for _ in range(300):
        try:
            s = socket.create_connection(("127.0.0.1", port), 1)
            s.close()
            return
        except OSError:
            time.sleep(0.05)
    raise SystemExit(f"shard on :{port} never listened")


class Slab:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDWR)
        self.mm = mmap.mmap(self.fd, SHM_SIZE)
        self.req = 0

    def close(self):
        self.mm.close()
        os.close(self.fd)

    def write_payload(self, payload):
        self.mm[PAYLOAD_BASE * 64:PAYLOAD_BASE * 64 + len(payload)] = payload

    def send(self, op, vector_id=0, top_k=0, payload_crc=0, full_crc=0,
             chunk_len=0):
        self.req += 1
        block = bytearray(64)
        block[4:8] = b"BVC2"
        struct.pack_into("<Q", block, 8, self.req)
        block[16] = op
        block[17] = 0xFF
        block[18] = top_k
        block[20] = 1
        struct.pack_into("<H", block, 22, chunk_len)
        struct.pack_into("<Q", block, 24, vector_id)
        struct.pack_into("<I", block, 32, payload_crc)
        struct.pack_into("<I", block, 36, full_crc)
        struct.pack_into("<I", block, 0, crc32c(bytes(block[4:])))
        self.mm[CMD_BLOCK * 64:(CMD_BLOCK + 1) * 64] = block
        return self.req

    def resp(self, shard):
        off = (RESP_BASE + shard * RESP_BLOCKS) * 64
        raw = bytes(self.mm[off:off + RESP_BLOCKS * 64])
        crc, status, shard_id, hits, op = struct.unpack_from("<IBBBB", raw, 0)
        req = struct.unpack_from("<Q", raw, 8)[0]
        if req == 0:
            return None
        assert crc == crc32c(raw[4:]), f"shard {shard} mailbox CRC"
        out = {"status": status, "shard": shard_id, "hits": hits, "op": op,
               "req": req, "entries": []}
        if op == 3:
            out["entries"] = [struct.unpack_from("<QiI", raw, 16 + i * 16)
                              for i in range(hits)]
        else:
            out["lsn"] = struct.unpack_from("<Q", raw, 16)[0]
            out["vector_id"] = struct.unpack_from("<Q", raw, 24)[0]
            out["live"] = struct.unpack_from("<I", raw, 32)[0]
        return out

    def wait(self, req, shards, timeout=5.0):
        got = {}
        deadline = time.time() + timeout
        while time.time() < deadline and len(got) < len(shards):
            for shard in shards:
                if shard in got:
                    continue
                r = self.resp(shard)
                if r and r["req"] == req:
                    got[shard] = r
            if len(got) < len(shards):
                time.sleep(0.001)
        assert len(got) == len(shards), f"req {req}: missing {set(shards) - set(got)}"
        return got


def dot(a, b) -> int:
    return sum(x * y for x, y in zip(a, b))


def payload_of(vals) -> bytes:
    return bytes(v & 0xFF for v in vals)


def wal_ids(path):
    stride = 32 + DIMS
    blob = open(path, "rb").read()
    assert len(blob) % stride == 0
    ups, dels = set(), set()
    for off in range(0, len(blob), stride):
        crc, opcode = struct.unpack_from("<IB", blob, off)
        vid = struct.unpack_from("<Q", blob, off + 16)[0]
        assert crc == crc32c(blob[off + 4:off + stride]), "WAL CRC"
        if opcode == 1:
            ups.add(vid)
        elif opcode == 2:
            dels.add(vid)
    return ups, dels


def main():
    rng = random.Random(20261218)
    tmp = tempfile.mkdtemp(prefix="bv732_")
    shm = os.path.join(tmp, "concrete.data")
    with open(shm, "wb") as f:
        f.truncate(SHM_SIZE)
    ds = [os.path.join(tmp, f"shard{i}.bin") for i in range(SHARDS)]
    procs = [subprocess.Popen([BIN], env=boot_env(i, ds[i], shm),
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
             for i in range(SHARDS)]
    try:
        for i in range(SHARDS):
            wait_up(PORT_BASE + i)
        slab = Slab(shm)
        vectors = {}
        live = [0] * SHARDS
        for vec_id in range(1, VECTORS + 1):
            vals = [rng.randrange(-127, 128) for _ in range(DIMS)]
            payload = payload_of(vals)
            vectors[vec_id] = vals
            slab.write_payload(payload)
            req = slab.send(1, vector_id=vec_id, chunk_len=DIMS,
                            payload_crc=crc32c(payload),
                            full_crc=crc32c(payload))
            r = slab.wait(req, [owner_of(vec_id)])[owner_of(vec_id)]
            assert r["status"] == 0 and r["vector_id"] == vec_id, r
            live[owner_of(vec_id)] = r["live"]
        assert sum(live) == VECTORS, live

        deleted = sorted(vectors)[:DELETES]
        for vec_id in deleted:
            req = slab.send(2, vector_id=vec_id)
            r = slab.wait(req, [owner_of(vec_id)])[owner_of(vec_id)]
            assert r["status"] == 0, r
            live[owner_of(vec_id)] = r["live"]
        assert sum(live) == VECTORS - DELETES, live

        survivors = {i: v for i, v in vectors.items() if i not in deleted}
        seen = set()
        for _ in range(SEARCHES):
            qvals = [rng.randrange(-127, 128) for _ in range(DIMS)]
            query = payload_of(qvals)
            slab.write_payload(query)
            req = slab.send(3, top_k=TOPK, chunk_len=DIMS,
                            payload_crc=crc32c(query),
                            full_crc=crc32c(query))
            got = slab.wait(req, list(range(SHARDS)))
            merged = []
            for shard in range(SHARDS):
                r = got[shard]
                assert r["status"] == 0 and r["shard"] == shard, r
                scores = [e[1] for e in r["entries"]]
                assert scores == sorted(scores, reverse=True), scores
                merged.extend(r["entries"])
            merged.sort(key=lambda e: -e[1])
            top = merged[:TOPK]
            assert len(top) == TOPK, len(merged)
            ids = [e[0] for e in top]
            assert len(set(ids)) == TOPK, "duplicate id across shards"
            assert not (set(ids) & set(deleted)), "deleted id returned"
            seen |= set(ids)

            # --- exact int32 ground truth ------------------------------
            truth = sorted((dot(qvals, v), i) for i, v in survivors.items())
            truth.reverse()
            want_scores = sorted((s for s, _ in truth[:TOPK]), reverse=True)
            assert sorted((e[1] for e in top), reverse=True) == want_scores, (
                sorted((e[1] for e in top), reverse=True), want_scores)
            gt = {i: s for s, i in truth}
            for vec_id, score, _reserved in top:
                assert gt[vec_id] == score, (vec_id, score, gt[vec_id])

        # --- per-shard WAL ownership ---------------------------------
        all_ups = set()
        for shard in range(SHARDS):
            ups, dels = wal_ids(ds[shard] + ".wal")
            assert all(owner_of(v) == shard for v in ups), f"foreign id in shard {shard}"
            assert not (all_ups & ups), f"shard {shard} duplicates another shard"
            assert dels == {v for v in deleted if owner_of(v) == shard}, dels
            all_ups |= ups
        assert all_ups == set(vectors), len(all_ups)
        assert len(all_ups - set(deleted)) == VECTORS - DELETES
        slab.close()
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
        for proc in procs:
            assert proc.wait(timeout=20) == 0

    print(f"T7.3.2 PASS: {SHARDS}-shard scatter-gather, live sum "
          f"{VECTORS - DELETES}, {SEARCHES} merged Top-{TOPK} vs exact int32 "
          "ground truth, WAL ownership disjoint")
    return 0


if __name__ == "__main__":
    sys.exit(main())
