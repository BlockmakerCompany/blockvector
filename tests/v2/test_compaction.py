#!/usr/bin/env python3
"""Story 3.3 online compaction, tombstone reclamation & hot snapshot checks.

Scenarios against the real engine binary:
  * admin compaction reclaims tombstones, empties the WAL and commits the
    snapshot header (count / checkpoint LSN / CRC32C)
  * surviving vectors keep exact scores, deleted ids never reappear
  * after SIGKILL the restart replays only frames newer than the checkpoint
  * read-only deployments answer 503 on POST /v1/admin/compact
  * BLOCKVECTOR_COMPACT_THRESHOLD triggers background compaction

Usage: test_compaction.py <binary> <data-dir>
"""
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time

DIMS = 2048
MAX_VECTORS = 4096
STRIDE = 32 + DIMS
EXACT_SCORE = 127 * 127
SNAP_MAGIC = 0x44564B42


def crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 & (-(crc & 1)))
    return crc ^ 0xFFFFFFFF


def expect(cond, message):
    if not cond:
        raise AssertionError(message)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def request(port, method, path, body=b""):
    head = (
        f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
        f"Connection: close\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode()
    sock = socket.create_connection(("127.0.0.1", port), 5)
    sock.sendall(head + body)
    chunks = []
    while True:
        part = sock.recv(1 << 20)
        if not part:
            break
        chunks.append(part)
    sock.close()
    raw = b"".join(chunks)
    status_line, _, rest = raw.partition(b"\r\n")
    _, _, payload = rest.partition(b"\r\n\r\n")
    return int(status_line.split()[1]), payload


def one_hot(dim):
    v = [0.0] * DIMS
    v[dim] = 1.0
    return v


def put(port, vec_id):
    body = json.dumps({"id": vec_id, "vector": one_hot(vec_id)}).encode()
    status, payload = request(port, "POST", "/v1/vectors", body)
    expect(status == 201, f"upsert {vec_id}: {status} {payload}")


def delete(port, vec_id):
    status, payload = request(port, "DELETE", f"/v1/vectors/{vec_id}")
    expect(status == 200, f"delete {vec_id}: {status} {payload}")


def search(port, dim, top_k=5):
    body = json.dumps({"query": one_hot(dim), "top_k": top_k}).encode()
    status, payload = request(port, "POST", "/v1/search", body)
    expect(status == 200, (status, payload))
    return json.loads(payload)["results"]


def expect_exact(port, dim, slot=None):
    hits = search(port, dim)
    match = [h for h in hits if h["score"] == EXACT_SCORE]
    if slot is None:
        expect(len(match) == 1, f"one-hot {dim}: expected exactly one exact hit, got {hits}")
        return match[0]["index"]
    expect(match and match[0]["index"] == slot,
           f"one-hot {dim}: expected slot {slot}, got {hits}")


def expect_absent(port, dim):
    expect(all(h["score"] != EXACT_SCORE for h in search(port, dim)),
           f"deleted one-hot {dim} still scores exactly")


class Engine:
    """Short-lived foreground engine; always killed in the test body."""

    def __init__(self, binary, data_dir, extra_env=None):
        self.port = free_port()
        env = dict(os.environ)
        env.update({
            "BLOCKVECTOR_DIMENSIONS": str(DIMS),
            "BLOCKVECTOR_MAX_VECTORS": str(MAX_VECTORS),
            "BLOCKVECTOR_FILENAME": os.path.join(data_dir, "ds.bin"),
            "BLOCKVECTOR_PORT": f":{self.port}",
        })
        env.update(extra_env or {})
        self.log = open(os.path.join(data_dir, "engine.log"), "ab")
        self.proc = subprocess.Popen([binary], env=env,
                                    stdout=self.log, stderr=self.log)

    def wait_ready(self, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise AssertionError(f"engine died with {self.proc.returncode}")
            try:
                socket.create_connection(("127.0.0.1", self.port), 0.2).close()
                return
            except OSError:
                time.sleep(0.05)
        raise AssertionError("engine never listened")

    def kill(self):
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait()
        self.log.close()


def read_header(data_dir):
    with open(os.path.join(data_dir, "ds.bin"), "rb") as f:
        raw = f.read(64)
    crc, magic, version, dims, count, ckpt, flags = struct.unpack_from(
        "<IIIIQQI", raw, 0)
    expect(magic == SNAP_MAGIC and version == 2 and dims == DIMS,
           f"bad snapshot header identity: {raw.hex()}")
    expect(crc == crc32c(raw[4:64]), "snapshot header CRC32C mismatch")
    return count, ckpt, flags


def wal_size(data_dir):
    return os.path.getsize(os.path.join(data_dir, "ds.bin.wal"))


def main():
    binary, data_dir = sys.argv[1], sys.argv[2]

    # --- 1. manual compaction: 300 upserts, 150 deletes ---------------------
    eng = Engine(binary, data_dir)
    try:
        eng.wait_ready()
        for i in range(1, 301):
            put(eng.port, i)
        for i in range(1, 151):
            delete(eng.port, i)
        status, payload = request(eng.port, "POST", "/v1/admin/compact")
        expect(status == 200, f"compact: {status} {payload}")
        doc = json.loads(payload)
        expect(doc == {"status": "compacted", "vectors": 150,
                       "reclaimed": 150, "lsn": 450}, f"compact body: {doc}")
        expect(wal_size(data_dir) == 0, "WAL must be empty after a snapshot")
        count, ckpt, _ = read_header(data_dir)
        expect(count == 150 and ckpt == 450, f"header {count}/{ckpt}")
        for i in range(151, 301):
            expect_exact(eng.port, i, slot=i - 151)
        for i in range(1, 151):
            expect_absent(eng.port, i)

        # --- 2. post-snapshot churn, then SIGKILL ---------------------------
        for i in range(301, 401):
            put(eng.port, i)
        for i in range(151, 201):
            delete(eng.port, i)
        expect(wal_size(data_dir) == 150 * STRIDE, "WAL since the checkpoint")
    finally:
        eng.kill()

    eng = Engine(binary, data_dir)
    try:
        eng.wait_ready()
        expect(wal_size(data_dir) == 150 * STRIDE, "no spurious truncation")
        for i in range(201, 401):
            expect_exact(eng.port, i)
        for i in range(151, 201):
            expect_absent(eng.port, i)
    finally:
        eng.kill()

    # --- 3. read-only deployment rejects compaction with 503 ---------------
    ro_dir = os.path.join(data_dir, "ro")
    os.makedirs(ro_dir, exist_ok=True)
    with open(os.path.join(ro_dir, "ro.bin"), "wb") as f:
        f.write(b"\x00" * (DIMS * 4))
    ro = Engine.__new__(Engine)
    ro_port = free_port()
    env = dict(os.environ)
    env.update({"BLOCKVECTOR_DIMENSIONS": str(DIMS),
                "BLOCKVECTOR_FILENAME": os.path.join(ro_dir, "ro.bin"),
                "BLOCKVECTOR_PORT": f":{ro_port}"})
    log = open(os.path.join(ro_dir, "engine.log"), "ab")
    proc = subprocess.Popen([binary], env=env, stdout=log, stderr=log)
    try:
        ro.port, ro.proc, ro.log = ro_port, proc, log
        ro.wait_ready()
        status, _ = request(ro_port, "POST", "/v1/admin/compact")
        expect(status == 503, f"read-only compact: {status}")
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        log.close()

    # --- 4. threshold-driven background compaction --------------------------
    auto_dir = os.path.join(data_dir, "auto")
    os.makedirs(auto_dir, exist_ok=True)
    eng = Engine(binary, auto_dir, {"BLOCKVECTOR_COMPACT_THRESHOLD": "10"})
    try:
        eng.wait_ready()
        for i in range(1, 21):
            put(eng.port, i)
        for i in range(1, 19):
            delete(eng.port, i)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if wal_size(auto_dir) == 0 and read_header(auto_dir)[0] == 2:
                break
            time.sleep(0.02)
        count, ckpt, _ = read_header(auto_dir)
        expect(count == 2 and ckpt > 0, f"auto compaction never ran: {count}/{ckpt}")
        expect(wal_size(auto_dir) == 0, "auto compaction must drop the WAL")
        for i in (19, 20):
            expect_exact(eng.port, i)
        for i in (1, 18):
            expect_absent(eng.port, i)
    finally:
        eng.kill()

    # --- 5. compaction under concurrent search load ------------------------
    # The stop-the-world gate must never let a scan observe a half-compacted
    # slab: every concurrent search still finds the exact vector.
    import threading
    load_dir = os.path.join(data_dir, "load")
    os.makedirs(load_dir, exist_ok=True)
    eng = Engine(binary, load_dir)
    try:
        eng.wait_ready()
        for i in range(1, 101):
            put(eng.port, i)
        stop = threading.Event()
        failures = []

        def searcher():
            while not stop.is_set():
                try:
                    hits = search(eng.port, 50, top_k=5)
                    if not any(h["score"] == EXACT_SCORE for h in hits):
                        failures.append(f"lost vector 50: {hits}")
                except Exception as exc:          # noqa: BLE001 - report all
                    failures.append(repr(exc))

        threads = [threading.Thread(target=searcher, daemon=True)
                   for _ in range(4)]
        try:
            for t in threads:
                t.start()
            for rnd in range(4):                   # churn then compact, 4 times
                for vec_id in range(rnd * 10 + 1, rnd * 10 + 11):
                    delete(eng.port, vec_id)
                status, payload = request(eng.port, "POST", "/v1/admin/compact")
                expect(status == 200, f"concurrent compact: {status} {payload}")
        finally:
            stop.set()
            for t in threads:
                t.join(timeout=10)
        expect(not failures, f"concurrent search failures: {failures[:3]}")
    finally:
        eng.kill()

    print("T3.3 PASS: tombstone reclamation, hot snapshot, checkpoint replay, "
          "auto threshold, compaction under live search load")


if __name__ == "__main__":
    main()
