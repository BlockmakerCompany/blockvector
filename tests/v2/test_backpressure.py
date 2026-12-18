#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T4.1.1: three-tier backpressure matrix.

  conn     : MAX_CONNS admission ceiling -> exact 503 overflow, full recovery
  compute  : MAX_INFLIGHT saturation    -> 429 + Retry-After, no hung socket
  storage  : slab-full / disk watermark -> 503 on writes, 200 on reads

Usage: test_backpressure.py <phase> <port>
"""
import json
import select
import socket
import sys
import threading
import time

DIMS = 1536


def read_all(sock):
    buf = b""
    while True:
        part = sock.recv(1 << 20)
        if not part:
            return buf
        buf += part


def split(raw):
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("ascii", "replace").split("\r\n")
    headers = {}
    for line in lines[1:]:
        k, _, v = line.partition(":")
        headers[k.strip().lower()] = v.strip()
    return lines[0], headers, body


def request(port, method, path, body=b"", timeout=5):
    head = (
        f"{method} {path} HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode()
    s = socket.create_connection(("127.0.0.1", port), timeout)
    s.sendall(head + body)
    raw = read_all(s)
    s.close()
    return split(raw)


def search_body():
    return json.dumps({"query": [0.5] * DIMS, "top_k": 5}).encode()


def phase_conn(port):
    held = [socket.create_connection(("127.0.0.1", port), 5) for _ in range(24)]
    time.sleep(0.3)
    rejected, admitted, other = 0, 0, []
    for s in held:
        s.setblocking(False)
    readable, _, _ = select.select(held, [], [], 0.5)
    for s in held:
        if s not in readable:
            admitted += 1                 # held open by the server, no bytes
            continue
        raw = s.recv(4096)
        if not raw:
            other.append("closed-without-response")
            continue
        status, headers, _ = split(raw)
        if "503" in status:
            rejected += 1
            assert headers.get("retry-after") == "1", headers
        else:
            other.append(status)
    for s in held:
        s.close()
    assert not other, f"unexpected admission answers: {other}"
    assert admitted == 16, f"admitted {admitted} != MAX_CONNS 16"
    assert rejected == 8, f"rejected {rejected} != 24 - 16"
    time.sleep(0.3)  # let the reactors reap the FINs and release every slot

    # every slot must be returned: a fresh burst of MAX_CONNS is fully admitted
    held = [socket.create_connection(("127.0.0.1", port), 5) for _ in range(16)]
    time.sleep(0.2)
    readable, _, _ = select.select(held, [], [], 0.5)
    for s in readable:
        raise AssertionError(f"leaked admission slot: {s.recv(4096)[:40]!r}")
    for s in held:
        s.close()
    print("T4.1.1 conn PASS: 16 admitted / 8 x 503 Retry-After / slots recovered")


def phase_compute(port):
    clients = 12
    saw_429 = 0
    for _attempt in range(3):
        results = []
        barrier = threading.Barrier(clients)
        lock = threading.Lock()

        def fire():
            s = socket.create_connection(("127.0.0.1", port), 10)
            head = (
                "POST /v1/search HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n"
                f"Content-Length: {len(search_body())}\r\n\r\n"
            ).encode()
            barrier.wait()
            s.sendall(head + search_body())
            raw = read_all(s)
            s.close()
            status, headers, _ = split(raw)
            with lock:
                results.append((status, headers))

        threads = [threading.Thread(target=fire) for _ in range(clients)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
            assert not t.is_alive(), "hung search socket"
        codes = [int(st.split()[1]) for st, _ in results]
        assert len(codes) == clients, codes
        assert all(c in (200, 429) for c in codes), codes
        for st, headers in results:
            if "429" in st:
                assert headers.get("retry-after") == "1", headers
        saw_429 = max(saw_429, codes.count(429))
        if saw_429:
            break
    assert saw_429, "compute ceiling never triggered under a 12-way burst"
    # saturation must release: a follow-up search succeeds
    status, _, _ = request(port, "POST", "/v1/search", search_body(), timeout=10)
    assert "200" in status, status
    print(f"T4.1.1 compute PASS: {saw_429} x 429 under a {clients}-way burst, no hung socket")


def phase_storage(port, expect_slab_full):
    if expect_slab_full:
        for i in range(4):
            body = json.dumps({"id": i, "vector": [0.0] * 32}).encode()
            status, _, _ = request(port, "POST", "/v1/vectors", body)
            assert "201" in status, (i, status)
    body = json.dumps({"id": 99, "vector": [0.0] * 32}).encode()
    status, headers, _ = request(port, "POST", "/v1/vectors", body)
    assert "503" in status, status
    assert headers.get("retry-after") == "1", headers
    status, _, _ = request(port, "POST", "/v1/search",
                           json.dumps({"query": [0.0] * 32, "top_k": 1}).encode())
    assert "200" in status, f"reads must keep serving: {status}"
    print(f"T4.1.1 storage PASS ({'slab-full' if expect_slab_full else 'disk-watermark'}): "
          "write 503 + Retry-After, read 200")


def main():
    phase, port = sys.argv[1], int(sys.argv[2])
    if phase == "conn":
        phase_conn(port)
    elif phase == "compute":
        phase_compute(port)
    elif phase == "storage":
        phase_storage(port, True)
    elif phase == "watermark":
        phase_storage(port, False)
    else:
        raise SystemExit(f"unknown phase {phase}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
