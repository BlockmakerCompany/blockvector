#!/usr/bin/env python3
# ============================================================================
# BlockVector v2.0.0 — T2.5.1 Fragmented TCP Payload & Oversized Cage Rejection
# Action : valid 18KB POST /v1/search JSON split across 10 send() calls with
#          1ms delays; then a 70KB payload; then legacy POST /search.
# Assert : fragmented /v1/search -> 200 OK; 70KB -> 400; legacy -> 404.
# Usage  : test_tcp_cage.py <port>   (engine must already be listening)
# ============================================================================
import json
import socket
import sys
import time


def read_response(sock, timeout=5.0):
    sock.settimeout(timeout)
    chunks = []
    try:
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    except socket.timeout:
        pass
    return b"".join(chunks)


def fragmented_request(port, path, body, parts, delay):
    blob = (
        f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode() + body
    step = len(blob) // parts
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    reset = False
    try:
        for i in range(parts):
            chunk = blob[i * step:(i + 1) * step] if i < parts - 1 else blob[(i + 1) * step - len(blob):]
            if i == parts - 1:
                chunk = blob[i * step:]
            s.sendall(chunk)
            time.sleep(delay)
    except (BrokenPipeError, ConnectionResetError):
        # deterministic rejection: the engine answered 400 and closed while
        # the client was still sending (expected for oversized payloads)
        reset = True
    resp = read_response(s)
    s.close()
    status = resp.split(b"\r\n", 1)[0] if resp else b"<no response>"
    return status, reset


def main():
    port = int(sys.argv[1])
    # manual formatting so the body stays ~18KB after serialization
    items = ",".join(f"{-99.0 + (i % 198):.8f}" for i in range(1536))
    body = ('{"query":[' + items + '],"top_k":5}').encode()
    json.loads(body)                       # prove it is valid JSON
    assert len(body) > 17000, f"expected an 18KB-ish body, got {len(body)}"

    # 1) fragmented valid /v1/search -> 200
    status, _ = fragmented_request(port, "/v1/search", body, 10, 0.001)
    assert status.startswith(b"HTTP/1.1 200"), f"fragmented /v1/search: {status!r}"
    print(f"fragmented 18KB /v1/search -> {status.decode()}")

    # 2) 70KB payload -> deterministic 400 (or RST during the oversized send)
    big = b"x" * 70000
    status, reset = fragmented_request(port, "/v1/search", big, 3, 0.001)
    assert status.startswith(b"HTTP/1.1 400") or reset, f"70KB payload: {status!r} reset={reset}"
    print(f"70KB payload -> {status.decode()}" + (" (reset mid-send)" if reset else ""))

    # 3) legacy /search (no /v1) -> 404
    status, _ = fragmented_request(port, "/search", body, 2, 0.001)
    assert status.startswith(b"HTTP/1.1 404"), f"legacy /search: {status!r}"
    print(f"legacy /search -> {status.decode()}")

    # 4) malformed method line -> 400
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall(b"%%%% /v1/search HTTP/1.1\r\n\r\n")
    status = read_response(s).split(b"\r\n", 1)[0]
    s.close()
    assert status.startswith(b"HTTP/1.1 400"), f"malformed method: {status!r}"
    print(f"malformed method line -> {status.decode()}")

    print("T2.5.1 PASS: cage reassembly + ceiling rejection + /v1 routing")


if __name__ == "__main__":
    main()
