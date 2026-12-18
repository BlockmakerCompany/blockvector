#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T5.1.1: RED telemetry contract against La Roca PubSub
2.0.0 and broker-outage isolation.

Usage:
  test_pubsub_red_metrics.py contract <port> <pubsub_addr|->
  test_pubsub_red_metrics.py outage   <port>

contract: fires 1,000 valid + 50 malformed searches, then reads the newest
frames from the REAL broker (GET /sub/<topic>/<seq>) and validates the JSON:
requests_total == 1050, errors_4xx == 50, p50 <= p95 <= p99.
outage:   fires 500 searches while the publisher cannot connect; every
request must answer 200 and the fd table must stay flat (no leak).
"""
import json
import os
import socket
import sys
import time
import urllib.request

DIM = 1536
TOPIC = os.environ.get("BLOCKVECTOR_PUBSUB_TOPIC", "bv.telemetry")
VALID = b'{"query":[' + b",".join([b"0.5"] * DIM) + b'],"top_k":5}'
MALFORMED = b'{"query":[1.0],"top_k":5}'


def raw_request(port: int, payload: bytes) -> bytes:
    head = (
        "POST /v1/search HTTP/1.1\r\nHost: bv\r\n"
        f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
    ).encode()
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall(head + payload)
    buf = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
    s.close()
    return buf


def search(port: int, payload: bytes, want: bytes = b"200") -> None:
    """One request; retries connect refusals so readiness never costs an
    empty HTTP connection (which the watchdog could reap as a 408)."""
    for attempt in range(200):
        try:
            resp = raw_request(port, payload)
            break
        except (ConnectionRefusedError, ConnectionResetError):
            if attempt == 199:
                raise
            time.sleep(0.05)
    status = resp.split(b"\r\n")[0]
    assert want in status, (payload[:32], status)


def fd_count(pid: int) -> int:
    return len(os.listdir(f"/proc/{pid}/fd"))


def contract(port: int, pubsub: str) -> int:
    for _ in range(1000):
        search(port, VALID)
    for _ in range(50):
        search(port, MALFORMED, b"400")

    if pubsub == "-":
        print("1050 searches OK (no broker configured: skip read-back)")
        return 0

    host, _, bport = pubsub.partition(":")
    url = f"http://{host}:{bport or 8080}/sub/{TOPIC}/"

    def present(seq: int) -> bool:
        try:
            with urllib.request.urlopen(url + str(seq), timeout=5):
                return True
        except Exception:
            return False

    lo, hi = 0, 1 << 14          # binary search the newest existing seq
    while lo < hi:
        mid = (lo + hi) // 2
        if present(mid):
            lo = mid + 1
        else:
            hi = mid
    top = lo - 1
    assert top >= 0, "broker has no frames at all"

    found = None
    for _ in range(5):            # tolerate the flush cadence
        for seq in range(top, max(top - 40, -1), -1):
            try:
                with urllib.request.urlopen(url + str(seq), timeout=5) as r:
                    body = r.read().split(b"\x00", 1)[0]
                m = json.loads(body)
            except Exception:
                continue
            if m.get("requests_total") == 1050:
                found = m
                break
        if found:
            break
        while present(top + 1):
            top += 1
        time.sleep(0.2)
    assert found is not None, f"no frame with requests_total=1050 (top seq {top})"
    assert found["errors_4xx"] == 50, found
    assert found["p50_us"] <= found["p95_us"] <= found["p99_us"], found
    for key in ("ts_ms", "node_id", "state", "errors_5xx", "rss_bytes",
                "open_fds", "active_conns", "inflight_queries",
                "committed_lsn", "live_vectors"):
        assert key in found, (key, found)
    print(f"1050 searches OK, broker JSON verified: {json.dumps(found)}")
    return 0


def outage(port: int) -> int:
    search(port, VALID)          # readiness: first real request
    pid = int(os.environ["T511_PID"])
    before = fd_count(pid)
    for _ in range(500):
        search(port, VALID)
    time.sleep(0.5)
    after = fd_count(pid)
    assert after <= before + 2, f"fd leak across broker outage: {before} -> {after}"
    print(f"500 searches OK with broker down, fds {before} -> {after}")
    return 0


def main() -> int:
    mode = sys.argv[1]
    if mode == "contract":
        return contract(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "-")
    if mode == "outage":
        return outage(int(sys.argv[2]))
    raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    sys.exit(main())
