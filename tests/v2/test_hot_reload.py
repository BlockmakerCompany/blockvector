#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T4.4.1: live SIGHUP reload and atomic rollback.

  * an existing keep-alive socket survives both SIGHUP signals
  * BLOCKVECTOR_MAX_CONNS=4 takes effect (5th connection -> 503)
  * BLOCKVECTOR_MAX_CONNS=9999 is rejected: the old limit 4 stays active
  * zero dynamic allocation (no [heap], /proc maps unchanged)

Usage: test_hot_reload.py <port> <pid> <runtime.env path>
"""
import hashlib
import json
import os
import signal
import socket
import sys
import time

PORT = int(sys.argv[1])
PID = int(sys.argv[2])
CONFIG = sys.argv[3]
DIMS = 32


def read_all(sock, timeout=5):
    sock.settimeout(timeout)
    buf = b""
    while True:
        try:
            part = sock.recv(65536)
        except socket.timeout:
            return buf
        if not part:
            return buf
        buf += part


def read_response(sock):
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
    return raw.split(b"\r\n", 1)[0]


def search_request(conn=b"keep-alive"):
    body = json.dumps({"query": [0.5] * DIMS, "top_k": 3}).encode()
    return (
        b"POST /v1/search HTTP/1.1\r\nHost: bv\r\nConnection: " + conn +
        b"\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
    )


def maps_digest():
    with open(f"/proc/{PID}/maps", "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def require_no_heap():
    with open(f"/proc/{PID}/maps") as f:
        assert "[heap]" not in f.read(), "brk-created heap appeared"


def write_config(text):
    with open(CONFIG, "w") as f:
        f.write(text)
    os.kill(PID, signal.SIGHUP)
    time.sleep(0.25)                     # reload is < 10ms; settle the commit


def probe_new_conn():
    """Returns the status of one extra connection, or None if admitted."""
    s = socket.create_connection(("127.0.0.1", PORT), 2)
    s.settimeout(0.6)
    try:
        raw = s.recv(4096)
    except socket.timeout:
        raw = b""
    s.close()
    return status(raw) if raw else None


def main():
    require_no_heap()
    before = maps_digest()

    ka = socket.create_connection(("127.0.0.1", PORT), 5)
    ka.sendall(search_request())
    raw = read_response(ka)
    assert b"200" in status(raw), status(raw)
    assert b"Connection: keep-alive" in raw.split(b"\r\n\r\n")[0], raw[:200]

    # --- valid reload: MAX_CONNS 240 -> 4 -----------------------------------
    write_config("BLOCKVECTOR_MAX_CONNS=4\nBLOCKVECTOR_LOG_LEVEL=DEBUG\n")
    held = [socket.create_connection(("127.0.0.1", PORT), 2) for _ in range(3)]
    time.sleep(0.1)
    extra = probe_new_conn()
    assert extra is not None and b"503" in extra, f"MAX_CONNS=4 not applied: {extra}"

    # --- the keep-alive socket survives the reload -------------------------
    ka.sendall(search_request())
    raw = read_response(ka)
    assert b"200" in status(raw), status(raw)

    # --- invalid reload: 9999 exceeds the 256-slot cage -> rollback --------
    write_config("BLOCKVECTOR_MAX_CONNS=9999\n")
    extra = probe_new_conn()
    assert extra is not None and b"503" in extra, f"invalid reload changed state: {extra}"
    ka.sendall(search_request())
    raw = read_response(ka)
    assert b"200" in status(raw), status(raw)

    for s in held:
        s.close()
    ka.close()

    require_no_heap()
    assert maps_digest() == before, "address space changed across SIGHUP"
    print("T4.4.1 PASS: live reload applied, invalid value rolled back, "
          "keep-alive survived, zero allocation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
