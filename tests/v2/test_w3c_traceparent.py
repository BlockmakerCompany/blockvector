#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T5.3.1: W3C Trace Context propagation & fallback matrix.

(a) valid traceparent        -> response echoes trace-id, mints a new span-id
(b) uppercase TRACEPARENT:  -> same as (a)
(c) header absent           -> fresh root context 00-<32>-<16>-01
(d) all-zero trace-id       -> treated as malformed, fresh root context
(e) uppercase hex value     -> malformed, fresh root context (not echoed)
(f) 400 error response      -> static error writer also carries traceparent
"""
import re
import socket
import sys

PORT = int(sys.argv[1])
DIM = 1536
VALID_TP = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
PAT = re.compile(rb"traceparent: (00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2})\r\n")

fails = 0


def request(path="/v1/search", headers=b"", body=None):
    if body is None:
        body = b'{"query":[' + b",".join([b"0.5"] * DIM) + b'],"top_k":5}'
    if not headers:
        headers = b""
    req = (b"POST " + path.encode() + b" HTTP/1.1\r\nHost: bv\r\n"
           + headers
           + b"Content-Length: " + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n"
           + body)
    s = socket.create_connection(("127.0.0.1", PORT), timeout=5)
    s.sendall(req)
    buf = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        buf += c
    s.close()
    return buf


def trace_of(resp):
    m = PAT.search(resp.split(b"\r\n\r\n")[0] + b"\r\n")
    return m.group(1).decode() if m else None


def check(name, cond, detail=""):
    global fails
    if not cond:
        fails += 1
        print(f"T5.3.1 FAIL [{name}]: {detail}")


def main():
    resp = request(headers=f"traceparent: {VALID_TP}\r\n".encode())
    tp = trace_of(resp) or ""
    check("valid-status", b"200" in resp.split(b"\r\n")[0], resp[:60])
    check("valid-trace", tp.startswith(f"00-{TRACE}-"), tp)
    span = tp.split("-")[2] if tp.count("-") == 3 else ""
    check("valid-span", len(span) == 16 and span != "00f067aa0ba902b7"
          and span != "0" * 16 and re.fullmatch("[0-9a-f]{16}", span), span)
    check("valid-flags", tp.endswith("-01"), tp)

    resp = request(headers=f"TRACEPARENT: {VALID_TP}\r\n".encode())
    tp2 = trace_of(resp) or ""
    check("upper-header", tp2.startswith(f"00-{TRACE}-"), tp2)
    check("upper-header-new-span", tp2.split("-")[2] != span, tp2)

    resp = request()
    tp3 = trace_of(resp) or ""
    check("absent-root", re.fullmatch("00-[0-9a-f]{32}-[0-9a-f]{16}-01", tp3) is not None, tp3)
    check("absent-nonzero", tp3.split("-")[1] != "0" * 32, tp3)

    resp = request(headers=b"traceparent: 00-00000000000000000000000000000000-00f067aa0ba902b7-01\r\n")
    tp4 = trace_of(resp) or ""
    check("zero-trace-root", re.fullmatch("00-[0-9a-f]{32}-[0-9a-f]{16}-01", tp4) is not None
          and tp4.split("-")[1] != "0" * 32, tp4)

    upper = "00-4BF92F3577B34DA6A3CE929D0E0E4736-00F067AA0BA902B7-01"
    resp = request(headers=f"traceparent: {upper}\r\n".encode())
    tp5 = trace_of(resp) or ""
    check("upper-value-root", tp5.split("-")[1] != TRACE
          and re.fullmatch("00-[0-9a-f]{32}-[0-9a-f]{16}-01", tp5) is not None, tp5)

    malformed = b'{"query":[1.0],"top_k":5}'
    resp = request(headers=f"traceparent: {VALID_TP}\r\n".encode(), body=malformed)
    tp6 = trace_of(resp) or ""
    check("error-status", b"400" in resp.split(b"\r\n")[0], resp[:60])
    check("error-trace", tp6.startswith(f"00-{TRACE}-"), tp6)

    if fails:
        print(f"T5.3.1: {fails} failures")
        return 1
    print("T5.3.1 PASS: valid/uppercase/absent/zero/upper-hex + 400 propagation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
