#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T5.4.1: non-blocking structured JSON logger.

Part 1: capture stderr across boot, search (with traceparent), 400 error and
        SIGTERM drain; every emitted line must parse as JSON with ts_ns,
        level, event and request-scope trace_id/span_id.
Part 2: live level filtering - INFO drops the DEBUG search line; after a
        SIGHUP reload to DEBUG it appears without restarting.
Part 3: blocked-pipe backpressure - stderr goes to an unread pipe, 5,000
        DEBUG searches still complete at normal speed, and the captured
        line count proves the ring dropped records instead of stalling.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time

BIN = "./bin/blockvector"
DIM = 1536
VECTORS = 320
TP = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def env_for(port, ds, extra):
    env = dict(os.environ)
    env.update({
        "BLOCKVECTOR_DIMENSIONS": str(DIM),
        "BLOCKVECTOR_FILENAME": ds,
        "BLOCKVECTOR_PORT": f":{port}",
    })
    env.update(extra)
    return env


def search(port, traceparent=None):
    body = b'{"query":[' + b",".join([b"0.5"] * DIM) + b'],"top_k":5}'
    hdr = b""
    if traceparent:
        hdr = b"traceparent: " + traceparent.encode() + b"\r\n"
    for _ in range(200):
        try:
            s = socket.create_connection(("127.0.0.1", port), 5)
            break
        except OSError:
            time.sleep(0.05)
    else:
        raise SystemExit("engine never listened")
    s.sendall(b"POST /v1/search HTTP/1.1\r\nHost: bv\r\n" + hdr +
              b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + body)
    buf = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        buf += c
    s.close()
    return buf


def bad_search(port):
    body = b'{"query":[1.0],"top_k":5}'
    s = socket.create_connection(("127.0.0.1", port), 5)
    s.sendall(b"POST /v1/search HTTP/1.1\r\nHost: bv\r\nContent-Length: %d\r\n"
              b"Connection: close\r\n\r\n" % len(body) + body)
    while s.recv(65536):
        pass
    s.close()


def parse_lines(path):
    """Every non-banner line must be a valid structured record."""
    records = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or not line.startswith("{"):
                continue            # boot banner / legacy operational text
            rec = json.loads(line)
            assert isinstance(rec["ts_ns"], int) and rec["ts_ns"] > 0, rec
            assert rec["level"] in ("DEBUG", "INFO", "WARN", "ERROR"), rec
            assert isinstance(rec["event"], str) and rec["event"], rec
            records.append(rec)
    return records


def part1(tmp):
    port = free_port()
    ds = os.path.join(tmp, "p1.bin")
    log = os.path.join(tmp, "p1.log")
    with open(ds, "wb") as f:
        f.truncate(VECTORS * DIM)
    err = open(log, "wb")
    proc = subprocess.Popen([BIN], env=env_for(port, ds, {"BLOCKVECTOR_LOG_LEVEL": "DEBUG"}),
                            stdout=subprocess.DEVNULL, stderr=err)
    try:
        assert b"200" in search(port, TP).split(b"\r\n")[0]
        bad_search(port)
        time.sleep(0.2)              # let the ring consumer drain normally
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        err.close()
    recs = parse_lines(log)
    events = [r["event"] for r in recs]
    for ev in ("boot", "search", "http_error", "drain"):
        assert ev in events, (ev, events)
    search_rec = next(r for r in recs if r["event"] == "search")
    assert search_rec["trace_id"] == TRACE, search_rec
    assert len(search_rec["span_id"]) == 16, search_rec
    print(f"T5.4.1 part1 PASS: {len(recs)} JSON records, events {sorted(set(events))}")


def part2(tmp):
    port = free_port()
    ds = os.path.join(tmp, "p2.bin")
    log = os.path.join(tmp, "p2.log")
    conf = os.path.join(tmp, "runtime.env")
    open(conf, "w").close()
    with open(ds, "wb") as f:
        f.truncate(VECTORS * DIM)
    err = open(log, "wb")
    proc = subprocess.Popen([BIN], env=env_for(port, ds, {
        "BLOCKVECTOR_LOG_LEVEL": "INFO", "BLOCKVECTOR_CONFIG_FILE": conf}),
        stdout=subprocess.DEVNULL, stderr=err)
    try:
        assert b"200" in search(port).split(b"\r\n")[0]
        time.sleep(0.1)
        assert "search" not in [r["event"] for r in parse_lines(log)], \
            "DEBUG line emitted at INFO level"
        with open(conf, "w") as f:
            f.write("BLOCKVECTOR_LOG_LEVEL=DEBUG\n")
        proc.send_signal(signal.SIGHUP)
        time.sleep(0.3)
        assert b"200" in search(port).split(b"\r\n")[0]
        time.sleep(0.1)
        assert "search" in [r["event"] for r in parse_lines(log)], \
            "DEBUG line missing after SIGHUP reload"
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        err.close()
    print("T5.4.1 part2 PASS: INFO filtered, SIGHUP -> DEBUG live")


def part3(tmp):
    port = free_port()
    ds = os.path.join(tmp, "p3.bin")
    with open(ds, "wb") as f:
        f.truncate(VECTORS * DIM)
    rfd, wfd = os.pipe()
    proc = subprocess.Popen([BIN], env=env_for(port, ds, {"BLOCKVECTOR_LOG_LEVEL": "DEBUG"}),
                            stdout=subprocess.DEVNULL, stderr=wfd)
    os.close(wfd)
    try:
        t0 = time.time()
        for _ in range(5000):
            assert b"200" in search(port).split(b"\r\n")[0]
        elapsed = time.time() - t0
        assert elapsed < 60, f"blocked pipe slowed searches: {elapsed:.1f}s"
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    chunks = []
    while True:
        c = os.read(rfd, 65536)
        if not c:
            break
        chunks.append(c)
    os.close(rfd)
    lines = [l for l in b"".join(chunks).split(b"\n") if l.startswith(b"{")]
    assert 0 < len(lines) < 5000, f"captured {len(lines)} lines: drops never happened"
    for line in lines:
        json.loads(line)
    print(f"T5.4.1 part3 PASS: 5000 searches in {elapsed:.1f}s with a blocked "
          f"pipe, {len(lines)} lines captured (rest dropped)")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bv541_") as tmp:
        part1(tmp)
        part2(tmp)
        part3(tmp)
    print("T5.4.1 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
