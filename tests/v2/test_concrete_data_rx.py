#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T7.2.1: Concrete SHM zero-copy command & vector ingress.

Maps /dev/shm/concrete.data from Python and drives the "BVC2" command block
directly (no HTTP, no JSON, no TCP): 100 single-chunk 1536d upserts, 10
deletes, a 2-chunk 3072d upsert, a delayed-payload write healed by the 1ms
retry window, a -128 lane rejection and a top_k=0 search rejection. State is
verified through POST /v1/search and a field-by-field WAL audit. Overlapping
block maps must abort at boot with exit 5.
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
DIMS_CHUNKED = 3072
PORT = int(os.environ.get("T721_PORT", "8141"))
BASE_PORT = int(os.environ.get("T721_CONCRETE_PORT", "9100"))
SHM_SIZE = 4096
CMD_BLOCK = 2
PAYLOAD_BASE = 3
PAYLOAD_BLOCKS = 24
CHUNK_BYTES = PAYLOAD_BLOCKS * 64
RESP_BASE = 27
RESP_BLOCKS = 3


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 & (-(crc & 1)))
    return crc ^ 0xFFFFFFFF


def one_hot_int8(dim, at, dims=DIMS):
    return bytes(127 if i == at else (i % 127) for i in range(dims))


def boot_env(filename, extra=None, dims=DIMS):
    env = dict(os.environ)
    env.update({
        "BLOCKVECTOR_DIMENSIONS": str(dims),
        "BLOCKVECTOR_FILENAME": filename,
        "BLOCKVECTOR_PORT": f":{PORT}",
        "BLOCKVECTOR_MAX_VECTORS": "200",
    })
    env.update(extra or {})
    return env


def wait_up(port):
    for _ in range(200):
        try:
            s = socket.create_connection(("127.0.0.1", port), 1)
            s.close()
            return
        except OSError:
            time.sleep(0.05)
    raise SystemExit(f"engine on :{port} never listened")


def search(port, vec, top_k=5):
    body = json.dumps({"query": vec, "top_k": top_k}).encode()
    s = socket.create_connection(("127.0.0.1", port), 5)
    s.sendall(b"POST /v1/search HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n"
              b"Content-Length: %d\r\n\r\n" % len(body) + body)
    data = b""
    while True:
        part = s.recv(1 << 20)
        if not part:
            break
        data += part
    s.close()
    head, _, payload = data.partition(b"\r\n\r\n")
    assert b"200" in head.split(b"\r\n")[0], head[:80]
    return json.loads(payload)["results"]


def expect_exit(env, want, timeout=10):
    p = subprocess.run([BIN], env=env, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=timeout)
    assert p.returncode == want, f"exit {p.returncode}, want {want}"


class Shm:
    """"BVC2" producer / mailbox reader over one Concrete slab."""

    def __init__(self, path):
        self.fd = os.open(path, os.O_RDWR)
        size = os.fstat(self.fd).st_size
        assert size == SHM_SIZE, size
        self.mm = mmap.mmap(self.fd, size)
        self.req = 0

    def close(self):
        self.mm.close()
        os.close(self.fd)

    def write_payload(self, payload):
        self.mm[PAYLOAD_BASE * 64:PAYLOAD_BASE * 64 + len(payload)] = payload

    def send(self, op, vector_id=0, top_k=0, target=0xFF, chunk_idx=0,
             chunk_count=1, chunk_len=0, payload_crc=0, full_crc=0):
        self.req += 1
        block = bytearray(64)
        block[4:8] = b"BVC2"
        struct.pack_into("<Q", block, 8, self.req)
        block[16] = op
        block[17] = target
        block[18] = top_k
        block[19] = chunk_idx
        block[20] = chunk_count
        struct.pack_into("<H", block, 22, chunk_len)
        struct.pack_into("<Q", block, 24, vector_id)
        struct.pack_into("<I", block, 32, payload_crc)
        struct.pack_into("<I", block, 36, full_crc)
        struct.pack_into("<I", block, 0, crc32c(bytes(block[4:])))
        self.mm[CMD_BLOCK * 64:(CMD_BLOCK + 1) * 64] = block
        return self.req

    def resp(self, shard=0):
        off = (RESP_BASE + shard * RESP_BLOCKS) * 64
        raw = bytes(self.mm[off:off + RESP_BLOCKS * 64])
        crc, status, shard_id, hits, op, req = struct.unpack_from("<IBBBBI", raw, 0)
        req = struct.unpack_from("<Q", raw, 8)[0]
        if req == 0:
            return None
        assert crc == crc32c(raw[4:]), "mailbox CRC32C mismatch"
        out = {"status": status, "shard": shard_id, "hits": hits, "op": op,
               "req": req, "raw": raw}
        if op == 3:
            out["entries"] = [
                struct.unpack_from("<QiI", raw, 16 + i * 16)
                for i in range(hits)]
        else:
            out["lsn"] = struct.unpack_from("<Q", raw, 16)[0]
            out["vector_id"] = struct.unpack_from("<Q", raw, 24)[0]
            out["live"] = struct.unpack_from("<I", raw, 32)[0]
        return out

    def wait_resp(self, req, shard=0, timeout=2.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self.resp(shard)
            if r and r["req"] == req:
                return r
            time.sleep(0.002)
        raise AssertionError(f"no mailbox response for req {req}")


def wal_frames(path, dims=DIMS):
    stride = 32 + dims
    blob = open(path, "rb").read()
    assert len(blob) % stride == 0, f"torn WAL {len(blob)} % {stride}"
    out = []
    for off in range(0, len(blob), stride):
        crc, opcode, flags, plen, lsn, vid, reserved = struct.unpack_from(
            "<IBBHQQQ", blob, off)
        assert crc == crc32c(blob[off + 4:off + stride]), "WAL CRC32C mismatch"
        out.append((opcode, vid, lsn))
    return out


def wait_wal(path, frames, timeout=2.0, dims=DIMS):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if os.path.exists(path) and os.path.getsize(path) == frames * (32 + dims):
            return
        time.sleep(0.002)
    raise AssertionError(f"WAL never reached {frames} frames")


def phase_single_chunk(tmp):
    ds = os.path.join(tmp, "single.bin")
    shm = os.path.join(tmp, "single.data")
    wal = ds + ".wal"
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", BASE_PORT + 1))
    probe.settimeout(5)
    proc = subprocess.Popen([BIN], env=boot_env(ds, {
        "BLOCKVECTOR_CONCRETE_DATA_ENABLED": "1",
        "CONCRETE_SHM": shm, "CONCRETE_PORT": str(BASE_PORT),
    }), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_up(PORT)
        shm_c = Shm(shm)

        # --- 100 single-chunk upserts -----------------------------------
        latencies = []
        for i in range(100):
            payload = one_hot_int8(DIMS, i)
            shm_c.write_payload(payload)
            t0 = time.perf_counter()
            req = shm_c.send(1, vector_id=i + 1, chunk_len=DIMS,
                             payload_crc=crc32c(payload),
                             full_crc=crc32c(payload))
            r = shm_c.wait_resp(req)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            assert r["status"] == 0 and r["op"] == 1, r
            assert r["vector_id"] == i + 1 and r["live"] == i + 1, r
            assert r["lsn"] == i + 1, r
        latencies.sort()
        print(f"  SHM upsert round-trip: p50 {latencies[50]:.2f}ms "
              f"max {latencies[-1]:.2f}ms")
        assert latencies[50] < 100.0, latencies[50]  # no stall, not a perf SLA
        maps = open(f"/proc/{proc.pid}/maps").read()
        assert "[heap]" not in maps, "sys_brk was called by the data plane"
        wake = probe.recvfrom(16)[0]
        assert wake == b"!", wake

        # --- 10 deletes + one absent id --------------------------------
        for i in range(10):
            req = shm_c.send(2, vector_id=i + 1)
            r = shm_c.wait_resp(req)
            assert r["status"] == 0 and r["op"] == 2, r
            assert r["vector_id"] == i + 1, r
        req = shm_c.send(2, vector_id=9999)
        r = shm_c.wait_resp(req)
        assert r["status"] == 1, r            # NOT_FOUND

        # --- delayed payload (CMD block first, payload 8ms later) ------
        payload = one_hot_int8(DIMS, 500)
        frames_before = len(wal_frames(wal))
        req = shm_c.send(1, vector_id=500, chunk_len=DIMS,
                         payload_crc=crc32c(payload),
                         full_crc=crc32c(payload))
        time.sleep(0.008)
        shm_c.write_payload(payload)
        r = shm_c.wait_resp(req, timeout=3.0)
        assert r["status"] == 0 and r["vector_id"] == 500, r
        assert len(wal_frames(wal)) == frames_before + 1

        # --- permanent rejects: -128 lane and top_k=0 ------------------
        bad = bytearray(one_hot_int8(DIMS, 3))
        bad[7] = 0x80
        shm_c.write_payload(bytes(bad))
        req = shm_c.send(1, vector_id=777, chunk_len=DIMS,
                         payload_crc=crc32c(bytes(bad)),
                         full_crc=crc32c(bytes(bad)))
        r = shm_c.wait_resp(req)
        assert r["status"] == 2, r
        payload = one_hot_int8(DIMS, 4)
        shm_c.write_payload(payload)
        req = shm_c.send(3, top_k=0, chunk_len=DIMS,
                         payload_crc=crc32c(payload), full_crc=crc32c(payload))
        r = shm_c.wait_resp(req)
        assert r["status"] == 2 and r["hits"] == 0, r

        # --- exact query through the HTTP plane ------------------------
        vec = [0.0] * DIMS
        vec[50] = 1.0
        hits = search(PORT, vec, top_k=3)
        assert hits[0]["score"] == 16129, hits
        assert hits[0]["index"] == 50, hits     # id 51 owns slot 50

        frames = wal_frames(wal)
        upserts = [f for f in frames if f[0] == 1]
        deletes = [f for f in frames if f[0] == 2]
        assert len(upserts) == 101, len(upserts)
        assert len(deletes) == 10, len(deletes)   # the absent id never appended
        assert 777 not in {f[1] for f in upserts}
        shm_c.close()
    finally:
        probe.close()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 0


def phase_two_chunks(tmp):
    ds = os.path.join(tmp, "chunked.bin")
    shm = os.path.join(tmp, "chunked.data")
    proc = subprocess.Popen([BIN], env=boot_env(ds, {
        "BLOCKVECTOR_CONCRETE_DATA_ENABLED": "1",
        "CONCRETE_SHM": shm, "CONCRETE_PORT": str(BASE_PORT + 2),
    }, dims=DIMS_CHUNKED), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_up(PORT)
        shm_c = Shm(shm)
        full = one_hot_int8(DIMS_CHUNKED, 2000, dims=DIMS_CHUNKED)
        for idx in range(2):
            chunk = full[idx * CHUNK_BYTES:(idx + 1) * CHUNK_BYTES]
            shm_c.write_payload(chunk)
            req = shm_c.send(1, vector_id=42, chunk_idx=idx, chunk_count=2,
                             chunk_len=len(chunk), payload_crc=crc32c(chunk),
                             full_crc=crc32c(full))
            r = shm_c.wait_resp(req)
            if idx == 0:
                assert r["status"] == 4, r        # CHUNK_ACK
            else:
                assert r["status"] == 0 and r["vector_id"] == 42, r
        vec = [0.0] * DIMS_CHUNKED
        vec[2000] = 1.0
        hits = search(PORT, vec, top_k=1)
        assert hits and hits[0]["score"] == 16129, hits
        frames = wal_frames(ds + ".wal", dims=DIMS_CHUNKED)
        assert len(frames) == 1 and frames[0][1] == 42, frames
        shm_c.close()
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 0


def geometry_guillotine(tmp):
    ds = os.path.join(tmp, "guard.bin")
    base = {"BLOCKVECTOR_CONCRETE_DATA_ENABLED": "1",
            "CONCRETE_SHM": os.path.join(tmp, "guard.data"),
            "CONCRETE_PORT": str(BASE_PORT + 4)}
    for extra in (
        {"BLOCKVECTOR_CONCRETE_CMD_BLOCK": "0"},
        {"BLOCKVECTOR_CONCRETE_PAYLOAD_BASE": "2"},        # overlaps CMD
        {"BLOCKVECTOR_CONCRETE_RESP_BASE": "3"},           # overlaps payload
        {"BLOCKVECTOR_CONCRETE_RESP_BASE": "45",
         "BLOCKVECTOR_SHARD_COUNT": "2"},                  # 45..50 > 47
        {"BLOCKVECTOR_TELEMETRY_MODE": "concrete",
         "BLOCKVECTOR_CONCRETE_CMD_BLOCK": "1"},           # overlaps BVM2
    ):
        expect_exit(boot_env(ds, {**base, **extra}), 5)

    # Grid blocks are legal with the explicit opt-in: boots and drains.
    proc = subprocess.Popen([BIN], env=boot_env(ds, {
        **base, "BLOCKVECTOR_CONCRETE_RESP_BASE": "45",
        "BLOCKVECTOR_SHARD_COUNT": "2",
        "BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS": "1"}),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.4)
    assert proc.poll() is None, "grid-opt-in geometry must boot"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=15) == 0


def main():
    tmp = tempfile.mkdtemp(prefix="bv721_")
    geometry_guillotine(tmp)
    phase_single_chunk(tmp)
    phase_two_chunks(tmp)
    print("T7.2.1 PASS: BVC2 ingress, chunking, delayed-block healing, "
          "-128 reject, WAL audit, geometry exit 5")
    return 0


if __name__ == "__main__":
    sys.exit(main())
