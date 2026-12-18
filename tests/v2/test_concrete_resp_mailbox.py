#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T7.3.1: configurable per-shard response mailbox.

For RESP_BLOCKS = 1, 3 (default) and 4: boot the engine, ingest 20 vectors
through the SHM data plane, then exercise the exact capacity boundary
(top_k == MAX_SHM_TOPK passes, top_k == MAX+1 answers status=2) and audit
the committed mailbox: exact multi-bit OFFSET_DIRTY mask
((1 << RESP_BLOCKS) - 1) << 27, a valid CRC32C across every RESP_BLOCKS*64
byte, descending hits, and the 1-byte UDP wake-up on CONCRETE_PORT + 1.
"""
import json
import mmap
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

BIN = "./bin/blockvector"
DIMS = 1536
PORT = int(os.environ.get("T731_PORT", "8143"))
BASE_PORT = int(os.environ.get("T731_CONCRETE_PORT", "9102"))
SHM_SIZE = 4096
CMD_BLOCK = 2
PAYLOAD_BASE = 3
RESP_BASE = 27


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 & (-(crc & 1)))
    return crc ^ 0xFFFFFFFF


def payload_for(at):
    return bytes(127 if i == at else (i % 127) for i in range(DIMS))


def boot(filename, shm, resp_blocks):
    env = dict(os.environ)
    env.update({
        "BLOCKVECTOR_DIMENSIONS": str(DIMS),
        "BLOCKVECTOR_FILENAME": filename,
        "BLOCKVECTOR_PORT": f":{PORT}",
        "BLOCKVECTOR_MAX_VECTORS": "100",
        "BLOCKVECTOR_CONCRETE_DATA_ENABLED": "1",
        "BLOCKVECTOR_CONCRETE_RESP_BLOCKS": str(resp_blocks),
        "CONCRETE_SHM": shm,
        "CONCRETE_PORT": str(BASE_PORT),
    })
    return subprocess.Popen([BIN], env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def wait_up(port):
    for _ in range(200):
        try:
            s = socket.create_connection(("127.0.0.1", port), 1)
            s.close()
            return
        except OSError:
            time.sleep(0.05)
    raise SystemExit("engine never listened")


class Mailbox:
    def __init__(self, path, resp_blocks):
        self.blocks = resp_blocks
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

    def resp(self):
        off = RESP_BASE * 64
        raw = bytes(self.mm[off:off + self.blocks * 64])
        crc, status, shard, hits, op = struct.unpack_from("<IBBBB", raw, 0)
        req = struct.unpack_from("<Q", raw, 8)[0]
        if req == 0:
            return None
        assert crc == crc32c(raw[4:]), "mailbox CRC32C mismatch"
        entries = [struct.unpack_from("<QiI", raw, 16 + i * 16)
                   for i in range(hits)]
        return {"status": status, "shard": shard, "hits": hits, "op": op,
                "req": req, "entries": entries}

    def wait(self, req, timeout=2.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self.resp()
            if r and r["req"] == req:
                return r
            time.sleep(0.002)
        raise AssertionError(f"no mailbox response for req {req}")

    def dirty(self):
        return struct.unpack_from("<Q", self.mm, 8)[0]


def run_config(tmp, resp_blocks):
    tag = f"b{resp_blocks}"
    ds = os.path.join(tmp, f"{tag}.bin")
    shm = os.path.join(tmp, f"{tag}.data")
    max_topk = resp_blocks * 4 - 1
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", BASE_PORT + 1))
    probe.settimeout(5)
    proc = boot(ds, shm, resp_blocks)
    try:
        wait_up(PORT)
        mb = Mailbox(shm, resp_blocks)
        for i in range(20):
            payload = payload_for(i)
            mb.write_payload(payload)
            req = mb.send(1, vector_id=i + 1, chunk_len=DIMS,
                          payload_crc=crc32c(payload), full_crc=crc32c(payload))
            r = mb.wait(req)
            assert r["status"] == 0, r
        assert probe.recvfrom(16)[0] == b"!"

        # --- exact capacity boundary -----------------------------------
        for top_k, want_status in ((max_topk, 0), (max_topk + 1, 2)):
            payload = payload_for(0)
            mb.write_payload(payload)
            req = mb.send(3, top_k=top_k, chunk_len=DIMS,
                          payload_crc=crc32c(payload), full_crc=crc32c(payload))
            r = mb.wait(req)
            assert r["status"] == want_status, (top_k, r)
            if want_status == 0:
                assert r["hits"] == top_k, r
                scores = [e[1] for e in r["entries"]]
                assert scores == sorted(scores, reverse=True), scores
                assert r["entries"][0][0] == 1, r["entries"]
            else:
                assert r["hits"] == 0, r

        want_mask = ((1 << resp_blocks) - 1) << RESP_BASE
        assert mb.dirty() == want_mask, (hex(mb.dirty()), hex(want_mask))
        assert probe.recvfrom(16)[0] == b"!"
        mb.close()
    finally:
        probe.close()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 0


def main():
    tmp = tempfile.mkdtemp(prefix="bv731_")
    for blocks in (1, 3, 4):
        run_config(tmp, blocks)
    print("T7.3.1 PASS: RESP_BLOCKS capacity bounds, exact OFFSET_DIRTY mask, "
          "mailbox CRC32C, UDP wake-up")
    return 0


if __name__ == "__main__":
    sys.exit(main())
