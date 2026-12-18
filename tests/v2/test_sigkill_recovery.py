#!/usr/bin/env python3
"""Story 3.2 SIGKILL crash recovery + fixed-stride CRC32 replay acceptance.

Drives the real engine binary through four boots:
  1. 2,000 upserts + 200 deletes, then SIGKILL and a 25-byte torn tail.
  2. Restart: the tail is truncated to exactly 2,200 frames, every surviving
     vector is queryable with its exact score and no deleted id reappears.
     Ends with SIGTERM -> clean exit code 0.
  3. A full-sized tail frame with one flipped payload byte is discarded.
  4. An interior frame with a flipped byte aborts the boot with exit code 4.

Usage: test_sigkill_recovery.py <binary> <data-dir>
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
UPSERTS = 2000
DELETES = 200
STRIDE = 32 + DIMS
FRAMES = UPSERTS + DELETES
EXACT_SCORE = 127 * 127


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def expect(cond, message):
    if not cond:
        raise AssertionError(message)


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


def search(port, vector, top_k=5):
    body = json.dumps({"query": vector, "top_k": top_k}).encode()
    status, payload = request(port, "POST", "/v1/search", body)
    expect(status == 200, (status, payload))
    return json.loads(payload)["results"]


class Engine:
    """Short-lived foreground engine; always killed in close()."""

    def __init__(self, binary, data_dir):
        self.port = free_port()
        env = dict(os.environ)
        env.update({
            "BLOCKVECTOR_DIMENSIONS": str(DIMS),
            "BLOCKVECTOR_MAX_VECTORS": str(MAX_VECTORS),
            "BLOCKVECTOR_FILENAME": os.path.join(data_dir, "ds.bin"),
            "BLOCKVECTOR_PORT": f":{self.port}",
        })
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

    def sigkill(self):
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait()
        self.log.close()

    def sigterm(self, timeout=5.0):
        self.proc.send_signal(signal.SIGTERM)
        code = self.proc.wait(timeout)
        self.log.close()
        return code


def wal_size(data_dir):
    return os.path.getsize(os.path.join(data_dir, "ds.bin.wal"))


def main():
    binary, data_dir = sys.argv[1], sys.argv[2]
    wal = os.path.join(data_dir, "ds.bin.wal")

    # --- Boot 1: populate, delete, SIGKILL, then a torn 25-byte tail --------
    eng = Engine(binary, data_dir)
    try:
        eng.wait_ready()
        for i in range(1, UPSERTS + 1):
            body = json.dumps({"id": i, "vector": one_hot(i)}).encode()
            status, payload = request(eng.port, "POST", "/v1/vectors", body)
            expect(status == 201, f"upsert {i}: {status} {payload}")
            expect(json.loads(payload)["lsn"] == i, f"upsert {i}: lsn")
        for i in range(1, DELETES + 1):
            status, _ = request(eng.port, "DELETE", f"/v1/vectors/{i}")
            expect(status == 200, f"delete {i}: {status}")
        expect(wal_size(data_dir) == FRAMES * STRIDE, "WAL must hold every frame")
    finally:
        eng.sigkill()
    with open(wal, "ab") as f:
        f.write(b"\xab" * 25)                      # torn tail write

    # --- Boot 2: tail truncated, full replay, exact scores -------------------
    eng = Engine(binary, data_dir)
    try:
        eng.wait_ready()
        expect(wal_size(data_dir) == FRAMES * STRIDE,
               f"torn tail survived: {wal_size(data_dir)}")
        for k in range(1, UPSERTS + 1):
            hits = search(eng.port, one_hot(k), top_k=1)
            if k <= DELETES:
                expect(all(r["index"] != k - 1 for r in hits),
                       f"deleted id {k} reappeared at slot {k - 1}")
            else:
                expect(hits and hits[0]["index"] == k - 1,
                       f"id {k}: expected slot {k - 1}, got {hits}")
                expect(hits[0]["score"] == EXACT_SCORE,
                       f"id {k}: score {hits[0]['score']} != {EXACT_SCORE}")
    finally:
        code = eng.sigterm()
    expect(code == 0, f"SIGTERM exit code {code} != 0")

    # --- Boot 3: a full-sized tail frame with a flipped bit is discarded ----
    blob = bytearray(open(wal, "rb").read())
    expect(len(blob) == FRAMES * STRIDE, "WAL size before corruption")
    blob[-1] ^= 0x01                               # last frame (delete id 200)
    open(wal, "wb").write(blob)

    eng = Engine(binary, data_dir)
    try:
        eng.wait_ready()
        expect(wal_size(data_dir) == (FRAMES - 1) * STRIDE,
               f"corrupt tail not truncated: {wal_size(data_dir)}")
        # The discarded DELETE never happened: id 200 is live again.
        hits = search(eng.port, one_hot(DELETES), top_k=1)
        expect(hits and hits[0]["index"] == DELETES - 1
               and hits[0]["score"] == EXACT_SCORE,
               f"id {DELETES} must survive the discarded delete: {hits}")
    finally:
        eng.sigkill()

    # --- Boot 4: interior corruption is fatal (exit code 4) -----------------
    blob = bytearray(open(wal, "rb").read())
    blob[10 * STRIDE + 100] ^= 0x01                # interior frame payload
    open(wal, "wb").write(blob)

    eng = Engine(binary, data_dir)
    code = eng.proc.wait(10)
    eng.log.close()
    expect(code == 4, f"interior corruption exit code {code} != 4")

    print(f"T3.2 PASS: {FRAMES}-frame replay, torn tails truncated, "
          "interior corruption exits 4")


if __name__ == "__main__":
    main()
