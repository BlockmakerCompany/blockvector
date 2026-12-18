#!/usr/bin/env python3
"""
BlockVector v2.0.0 — T2.7.1: v1.0.0 contract drop-in compatibility.

Fires POST /v1/search with top_k=5 and validates the exact v1.0.0 response
schema with strict json.loads(): keys/types, descending scores, exact
Content-Length, and the latency_ms X.XX fixed-point stamp.

Usage: test_api_contract.py <port>
"""
import json
import re
import socket
import sys

PORT = int(sys.argv[1])
DIM = 1536
TOPK = 5


def http_post(payload: bytes) -> bytes:
    """Send one POST /v1/search and read the full response until close."""
    head = (
        "POST /v1/search HTTP/1.1\r\n"
        "Host: blockvector\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Connection: close\r\n\r\n"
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


def split_response(buf: bytes):
    head, _, body = buf.partition(b"\r\n\r\n")
    lines = head.decode("ascii", "replace").split("\r\n")
    headers = {}
    for line in lines[1:]:
        k, _, v = line.partition(":")
        headers[k.strip().lower()] = v.strip()
    return lines[0], headers, body


def main() -> int:
    payload = json.dumps({"query": [0.25] * DIM, "top_k": TOPK}).encode()
    buf = http_post(payload)
    status, headers, body = split_response(buf)
    assert "200" in status, f"status line: {status!r}"

    cl = int(headers["content-length"])
    assert cl == len(body), f"Content-Length {cl} != body bytes {len(body)}"
    assert headers.get("content-type") == "application/json", headers

    # strict schema check
    doc = json.loads(body)
    assert set(doc.keys()) == {"results", "latency_ms", "message"}, doc.keys()
    assert doc["message"] == "Success", doc["message"]
    assert len(doc["results"]) == TOPK, len(doc["results"])
    scores = []
    for r in doc["results"]:
        assert set(r.keys()) == {"index", "score"}, r.keys()
        assert isinstance(r["index"], int) and not isinstance(r["index"], bool)
        assert isinstance(r["score"], int) and not isinstance(r["score"], bool)
        assert 0 <= r["index"] < 10000, r["index"]     # dataset = 10k vectors
        scores.append(r["score"])
    assert scores == sorted(scores, reverse=True), scores  # descending

    # fixed-point latency stamp: <int>.<2dec> in the raw body
    m = re.search(rb'"latency_ms":(\d+\.\d{2})', body)
    assert m, "latency_ms not in X.XX format"
    assert float(m.group(1)) > 0.0, "latency_ms must be positive"

    # a second request must also serialize cleanly (buffer reuse check)
    payload2 = json.dumps({"query": [0.5] * DIM, "top_k": 3}).encode()
    buf2 = http_post(payload2)
    status2, headers2, body2 = split_response(buf2)
    assert "200" in status2, status2
    doc2 = json.loads(body2)
    assert len(doc2["results"]) == 3, len(doc2["results"])
    assert int(headers2["content-length"]) == len(body2)

    print("T2.7.1 PASS: v1.0.0 contract intact (schema, ordering, "
          "Content-Length, latency X.XX)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
