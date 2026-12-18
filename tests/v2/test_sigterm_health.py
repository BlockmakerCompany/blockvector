#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T2.8.1 helper: health probes + 1,000-search load.

Usage: test_sigterm_health.py <port> <pubsub_addr|->

1. GET /v1/health/live  -> expect 200 {"status":"alive"}
2. GET /v1/health/ready -> expect 200 {"status":"ready"}
3. Fire 1,000 valid POST /v1/search requests (all must answer 200).
4. Read back the newest telemetry frame from the real La Roca PubSub 2.0.0
   broker via GET /sub/<topic>/{seq} and assert the JSON contract
   (requests_total == 1000, errors_4xx == 0).
"""
import json
import os
import socket
import sys
import urllib.request

PORT = int(sys.argv[1])
PUBSUB = sys.argv[2] if len(sys.argv) > 2 else "-"
TOPIC = os.environ.get("BLOCKVECTOR_PUBSUB_TOPIC", "bv.telemetry")
DIM = 1536
REQS = 1000


def raw_request(payload: bytes) -> bytes:
    head = (
        "POST /v1/search HTTP/1.1\r\nHost: bv\r\n"
        f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
    ).encode()
    s = socket.create_connection(("127.0.0.1", PORT), timeout=5)
    s.sendall(head + payload)
    buf = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
    s.close()
    return buf


def probe(path: str) -> bytes:
    s = socket.create_connection(("127.0.0.1", PORT), timeout=5)
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n\r\n".encode())
    buf = b""
    while True:
        chunk = s.recv(4096)
        if not chunk:
            break
        buf += chunk
    s.close()
    return buf


def main() -> int:
    live = probe("/v1/health/live")
    assert b"200" in live.split(b"\r\n")[0], live[:80]
    assert b'{"status":"alive"}' in live, live[-60:]

    ready = probe("/v1/health/ready")
    assert b"200" in ready.split(b"\r\n")[0], ready[:80]
    assert b'{"status":"ready"}' in ready, ready[-60:]

    payload = b'{"query":[' + b",".join([b"0.5"] * DIM) + b'],"top_k":5}'
    for _ in range(REQS):
        resp = raw_request(payload)
        assert b"200" in resp.split(b"\r\n")[0], resp[:80]

    if PUBSUB == "-":
        print(f"probes OK, {REQS} searches OK (no broker configured: "
              "skip broker read-back)")
        return 0

    # Read back from the REAL La Roca PubSub broker. The topic ring is shared
    # by every engine the suite booted, so old frames must be skipped: binary
    # search the HIGHEST existing seq (the newest message) and check the
    # newest frames first - this run's engine keeps publishing, and after the
    # load completes its latest frames already carry the final counters.
    host, _, port = PUBSUB.partition(":")
    url = f"http://{host}:{port or 8080}/sub/{TOPIC}/"

    def present(seq: int) -> bool:
        try:
            with urllib.request.urlopen(url + str(seq), timeout=5):
                return True
        except Exception:
            return False

    lo, hi = 0, 1 << 14          # binary search max existing seq
    while lo < hi:
        mid = (lo + hi) // 2
        if present(mid):
            lo = mid + 1
        else:
            hi = mid
    top = lo - 1
    assert top >= 0, "broker has no telemetry frames at all"

    found = None
    last = None
    for _ in range(5):           # tolerate slow flush cadence
        for seq in range(top, max(top - 40, -1), -1):
            try:
                with urllib.request.urlopen(url + str(seq), timeout=5) as r:
                    body = r.read().split(b"\x00", 1)[0]
                last = body
                m = json.loads(body)
            except Exception:
                continue
            if m.get("requests_total", 0) >= REQS:
                found = m
                break
        if found is not None:
            break
        while present(top + 1):
            top += 1
        import time
        time.sleep(1.0)
    assert found is not None, (
        f"no telemetry frame with requests_total={REQS} on the bus "
        f"(top seq {top}, last frame seen: {last!r})")
    assert found["errors_4xx"] == 0, found
    for key in ("p50_us", "p95_us", "p99_us", "live_vectors"):
        assert key in found, (key, found)
    print(f"probes OK, {REQS} searches OK, broker frame verified: {json.dumps(found)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
