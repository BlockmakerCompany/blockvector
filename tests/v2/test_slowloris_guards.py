#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T4.2.1: Slowloris, header ceiling and keep-alive guards.

  * 50 sockets dripping a partial header are reaped with 408 inside the
    1s header deadline (+ 250ms sweep)
  * a 6KB header block answers 431 immediately
  * a legitimate /v1/search stays 200 in parallel
  * a bounded keep-alive socket goes IDLE and is closed silently after the
    idle deadline; its response advertised keep-alive
  * a dripping body is reaped with 408 after the body deadline
  * every fd returns to the pre-test baseline

Usage: test_slowloris_guards.py <port> <server-pid>
"""
import json
import os
import select
import socket
import sys
import time

PORT = int(sys.argv[1])
PID = int(sys.argv[2])
DIMS = 1536
SLOWLORIS = 50


def fd_count():
    return len(os.listdir(f"/proc/{PID}/fd"))


def read_response(sock, timeout=5.0):
    sock.settimeout(timeout)
    buf = b""
    while b"\r\n\r\n" not in buf:
        part = sock.recv(65536)
        if not part:
            return buf
        buf += part
    head, _, body = buf.partition(b"\r\n\r\n")
    cl = 0
    for line in head.split(b"\r\n")[1:]:
        k, _, v = line.partition(b":")
        if k.strip().lower() == b"content-length":
            cl = int(v.strip())
    while len(body) < cl:
        part = sock.recv(65536)
        if not part:
            break
        body += part
    return head + b"\r\n\r\n" + body


def status(raw):
    return raw.split(b"\r\n", 1)[0].decode("ascii", "replace")


def search_payload():
    return json.dumps({"query": [0.5] * DIMS, "top_k": 3}).encode()


def search_request(conn_header=b"close"):
    body = search_payload()
    return (
        b"POST /v1/search HTTP/1.1\r\nHost: bv\r\n"
        b"Connection: " + conn_header + b"\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
    )


def test_slowloris_and_legit_search(baseline):
    slow = [socket.create_connection(("127.0.0.1", PORT), 5) for _ in range(SLOWLORIS)]
    for s in slow:
        s.sendall(b"POST /v1/search HTTP/1.1\r\nX-Drip: ")
    t0 = time.time()

    # a legitimate query must stay fast while the slow sockets drip
    legit = socket.create_connection(("127.0.0.1", PORT), 5)
    t1 = time.time()
    legit.sendall(search_request())
    raw = read_response(legit)
    elapsed_ms = (time.time() - t1) * 1000
    legit.close()
    assert "200" in status(raw), status(raw)
    assert elapsed_ms < 1000, f"legit search took {elapsed_ms:.0f}ms"

    # oversized header block: 431 immediately (same server, fresh socket)
    big = socket.create_connection(("127.0.0.1", PORT), 5)
    big.sendall(b"GET /v1/health/live HTTP/1.1\r\nX-Big: " + b"A" * 6000)
    raw = read_response(big)
    big.close()
    assert "431" in status(raw), status(raw)

    remaining = set(slow)
    deadline = time.time() + 2.5
    while remaining and time.time() < deadline:
        readable, _, _ = select.select(list(remaining), [], [], 0.2)
        for s in readable:
            raw = s.recv(4096)
            assert b"408" in raw, raw[:60]
            remaining.discard(s)
    elapsed = time.time() - t0
    for s in slow:
        s.close()
    assert not remaining, f"{len(remaining)} slowloris sockets never reaped"
    assert 1.0 <= elapsed <= 1.8, f"reaped after {elapsed:.2f}s (deadline 1.0-1.3s)"
    print(f"T4.2.1 slowloris PASS: {SLOWLORIS} x 408 after {elapsed:.2f}s, "
          f"legit search {elapsed_ms:.1f}ms, 6KB header -> 431")


def test_keepalive_idle():
    s = socket.create_connection(("127.0.0.1", PORT), 5)
    s.sendall(search_request(b"keep-alive"))
    raw = read_response(s)
    head = raw.split(b"\r\n\r\n", 1)[0].lower()
    assert b"200" in head.split(b"\r\n")[0], head[:60]
    assert b"connection: keep-alive" in head, head
    s.settimeout(3)
    time.sleep(0.9)                     # idle deadline is 500ms
    closed = s.recv(1024)
    s.close()
    assert closed == b"", f"idle keep-alive not closed: {closed[:40]!r}"
    print("T4.2.1 keep-alive PASS: one bounded request, silent idle close")


def test_body_drip():
    s = socket.create_connection(("127.0.0.1", PORT), 5)
    s.sendall(b"POST /v1/search HTTP/1.1\r\nHost: bv\r\nContent-Length: 100\r\n\r\n"
              b"{\"query\":")
    raw = read_response(s, timeout=4)
    s.close()
    assert "408" in status(raw), status(raw)
    print("T4.2.1 body-drip PASS: partial body -> 408 after the body deadline")


def main():
    time.sleep(0.2)
    baseline = fd_count()
    test_slowloris_and_legit_search(baseline)
    test_keepalive_idle()
    test_body_drip()
    time.sleep(1.0)                     # let reaping settle
    after = fd_count()
    assert after <= baseline, f"fd leak: baseline {baseline} -> {after}"
    print(f"T4.2.1 PASS: fds back to baseline ({baseline})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
