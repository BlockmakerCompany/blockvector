#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T4.3.1: rolling drain & WAL durability under SIGTERM.

  drain  : 50 in-flight POST /v1/vectors (partial bodies), SIGTERM, probes
           (ready 503 / live 200), refused ingress, 50 x 201 with
           Connection: close, clean exit, WAL = 50 CRC32C-valid UPSERT frames.
  verify : after restart the replayed WAL serves /v1/search again.

Usage: test_graceful_drain.py drain <port> <pid> <wal_path>
       test_graceful_drain.py verify <port>
"""
import json
import os
import signal
import socket
import struct
import sys
import time

DIMS = 32
WRITES = 50


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 & (-(crc & 1)))
    return crc ^ 0xFFFFFFFF


def read_all(sock, timeout=10):
    sock.settimeout(timeout)
    buf = b""
    while True:
        try:
            part = sock.recv(65536)
        except socket.timeout:
            break
        if not part:
            break
        buf += part
    return buf


def status(raw):
    return raw.split(b"\r\n", 1)[0]


def fd_count(pid):
    return len(os.listdir(f"/proc/{pid}/fd"))


def wait_accepted(pid, expected, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if fd_count(pid) >= expected:
            return
        time.sleep(0.01)
    raise AssertionError(f"server accepted {fd_count(pid)} fds, expected {expected}")


def process_exited(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(") ", 1)[1]
    except (FileNotFoundError, ProcessLookupError):
        return True
    return fields[0] == "Z"              # zombie: exit_group already ran


def drain(port, pid, wal_path):
    vec = [0.25] * DIMS
    baseline = fd_count(pid)
    socks = []
    for i in range(1, WRITES + 1):
        body = json.dumps({"id": i, "vector": vec}).encode()
        hdr = (
            "POST /v1/vectors HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode()
        s = socket.create_connection(("127.0.0.1", port), 5)
        s.sendall(hdr + body[:10])       # header complete, body dripping
        socks.append((s, body[10:]))
    time.sleep(0.1)

    probes = {}
    for path in ("/v1/health/ready", "/v1/health/live"):
        probes[path] = socket.create_connection(("127.0.0.1", port), 5)
    wait_accepted(pid, baseline + WRITES + len(probes))  # no backlog race
    os.kill(pid, signal.SIGTERM)
    t0 = time.time()
    time.sleep(0.05)                     # let the handler publish the flag

    for path, p in probes.items():
        p.sendall(f"GET {path} HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n\r\n".encode())
    ready_raw = read_all(probes["/v1/health/ready"], 3)
    live_raw = read_all(probes["/v1/health/live"], 3)
    assert b"503" in status(ready_raw), status(ready_raw)
    assert b"200" in status(live_raw), status(live_raw)

    refused = False
    deadline = time.time() + 2
    while time.time() < deadline:
        try:
            c = socket.create_connection(("127.0.0.1", port), 0.2)
            c.close()
        except OSError:
            refused = True
            break
        time.sleep(0.05)
    assert refused, "listener still accepting during drain"

    for s, rest in socks:
        s.sendall(rest)
    completed = 0
    failures = []
    for idx, (s, _) in enumerate(socks, 1):
        try:
            raw = read_all(s, 10)
        except OSError as exc:
            failures.append((idx, repr(exc)))
            s.close()
            continue
        if b"201" in status(raw):
            assert b"Connection: close" in raw, raw[:200]
            completed += 1
        else:
            failures.append((idx, status(raw)))
        s.close()
    assert completed == WRITES, f"{completed}/{WRITES} writes completed: {failures}"

    deadline = time.time() + 15
    while time.time() < deadline:
        if process_exited(pid):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("engine did not exit after the drain")
    elapsed = time.time() - t0

    data = open(wal_path, "rb").read()
    stride = 32 + DIMS
    assert len(data) == WRITES * stride, (len(data), WRITES * stride)
    ids = []
    for off in range(0, len(data), stride):
        frame = data[off:off + stride]
        assert struct.unpack_from("<I", frame, 0)[0] == crc32c(frame[4:])
        assert frame[4] == 1            # WAL_OP_UPSERT
        ids.append(struct.unpack_from("<Q", frame, 16)[0])
    assert sorted(ids) == list(range(1, WRITES + 1)), ids
    print(f"T4.3.1 drain PASS: {WRITES}/{WRITES} writes 201, ready 503 / live 200, "
          f"refused ingress, exit in {elapsed:.2f}s, WAL intact")


def verify(port):
    body = json.dumps({"query": [0.25] * DIMS, "top_k": 5}).encode()
    s = socket.create_connection(("127.0.0.1", port), 5)
    s.sendall(
        b"POST /v1/search HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
    )
    raw = read_all(s)
    s.close()
    assert b"200" in status(raw), status(raw)
    doc = json.loads(raw.partition(b"\r\n\r\n")[2])
    assert len(doc["results"]) == 5, doc
    print("T4.3.1 verify PASS: restarted engine replayed the drained WAL")


if __name__ == "__main__":
    if sys.argv[1] == "drain":
        drain(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        verify(int(sys.argv[2]))
