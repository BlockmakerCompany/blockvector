#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T6.1.1: OpenAPI 3.1 contract & HTTP/1.1 semantics audit.

Validates openapi/v1.yaml (openapi-spec-validator when available, structural
checks otherwise), then drives the live engine over raw TCP:
  * missing Host and non-1.1 request lines -> 400 JSON envelope
  * valid path + wrong verb -> 405 with the exact Allow header
  * unknown path -> 404, malformed body -> 400, read-only write -> 503
  * every error body parses as {"error":{"code","message","trace_id"}}
  * Connection: keep-alive is honored across two requests on one socket

Usage: test_openapi_and_http.py <rw-port> <ro-port> [openapi.yaml]
"""
import json
import re
import socket
import sys

TRACE_RE = re.compile(r"^[0-9a-f]{32}$")


def http_request(port, method, path, body=b"", host=True, version="1.1",
                 connection="close", extra_headers=()):
    head = f"{method} {path} HTTP/{version}\r\n"
    if host:
        head += "Host: blockvector\r\n"
    if connection:
        head += f"Connection: {connection}\r\n"
    for h in extra_headers:
        head += h + "\r\n"
    head += f"Content-Length: {len(body)}\r\n\r\n"
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall(head.encode() + body)
    raw = read_response(s)
    s.close()
    return raw


def read_response(sock):
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(65536)
        if not chunk:
            return buf
        buf += chunk
    head, _, body = buf.partition(b"\r\n\r\n")
    cl = 0
    for line in head.split(b"\r\n")[1:]:
        k, _, v = line.partition(b":")
        if k.strip().lower() == b"content-length":
            cl = int(v.strip())
    while len(body) < cl:
        chunk = sock.recv(65536)
        if not chunk:
            break
        body += chunk
    return head + b"\r\n\r\n" + body


def split(raw):
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    status = int(lines[0].split()[1]) if lines and len(lines[0].split()) > 1 else 0
    headers = {}
    for line in lines[1:]:
        k, _, v = line.partition(b":")
        headers[k.strip().lower().decode()] = v.strip().decode()
    return status, headers, body


def expect_envelope(raw, status, allow=None, retry=False):
    st, hdrs, body = split(raw)
    assert st == status, (st, status, raw[:120])
    assert hdrs.get("content-type") == "application/json", hdrs
    assert int(hdrs["content-length"]) == len(body), (hdrs, len(body))
    assert b"\x00" not in body, body
    doc = json.loads(body)
    assert set(doc) == {"error"}, doc
    err = doc["error"]
    assert set(err) == {"code", "message", "trace_id"}, err
    assert isinstance(err["code"], str) and err["code"], err
    assert isinstance(err["message"], str) and err["message"], err
    assert TRACE_RE.fullmatch(err["trace_id"]), err
    if allow is not None:
        assert hdrs.get("allow") == allow, (hdrs.get("allow"), allow)
    if retry:
        assert int(hdrs.get("retry-after", "0")) >= 1, hdrs
    return err


def check_openapi(path):
    text = open(path, encoding="utf-8").read()
    doc = None
    try:
        import yaml
        doc = yaml.safe_load(text)
    except ImportError:
        doc = None
    if doc is not None:
        try:
            from openapi_spec_validator import validate
            validate(doc)
            print("OpenAPI 3.1: openapi-spec-validator clean")
        except ImportError:
            assert doc["openapi"].startswith("3.1."), doc.get("openapi")
            assert doc["info"]["title"] and doc["info"]["version"], doc["info"]
            for p, item in doc["paths"].items():
                for verb, op in item.items():
                    if verb.startswith("x-") or verb == "parameters":
                        continue
                    assert op.get("responses"), (p, verb)
                    for code, resp in op["responses"].items():
                        assert "$ref" in resp or "description" in resp, (p, verb, code)
            print("OpenAPI 3.1: structural checks clean (validator unavailable)")
        except Exception as exc:  # validator import worked but spec failed
            raise AssertionError(f"OpenAPI validation failed: {exc}")
    else:
        assert "openapi: 3.1." in text, "spec must declare OpenAPI 3.1"
        for token in ("/v1/search:", "/v1/vectors:", "/v1/admin/compact:",
                      "/v1/health/live:", "/v1/health/ready:"):
            assert token in text, token
        print("OpenAPI 3.1: textual checks clean (PyYAML unavailable)")


def check_contract_matrix(path):
    import yaml
    doc = yaml.safe_load(open(path, encoding="utf-8"))
    expect = {
        ("/v1/search", "post"): {"200", "400", "408", "429", "431", "503"},
        ("/v1/vectors", "post"): {"201", "400", "408", "429", "431", "503"},
        ("/v1/vectors/{id}", "delete"): {"200", "400", "404", "408", "429", "503"},
        ("/v1/admin/compact", "post"): {"200", "409", "503"},
        ("/v1/health/live", "get"): {"200"},
        ("/v1/health/ready", "get"): {"200", "503"},
    }
    for (p, verb), codes in expect.items():
        got = set(doc["paths"][p][verb]["responses"])
        assert got == codes, (p, verb, got, codes)
    err = doc["components"]["schemas"]["ErrorEnvelope"]
    assert "trace_id" in err["properties"]["error"]["properties"]
    print("OpenAPI 3.1: endpoint/status matrix matches the engine surface")


def main():
    rw, ro = int(sys.argv[1]), int(sys.argv[2])
    spec = sys.argv[3] if len(sys.argv) > 3 else "openapi/v1.yaml"
    check_openapi(spec)
    check_contract_matrix(spec)

    # 400: Host required, HTTP/1.1 required, malformed method token
    expect_envelope(http_request(rw, "POST", "/v1/search", host=False), 400)
    expect_envelope(http_request(rw, "POST", "/v1/search", version="1.0"), 400)
    expect_envelope(http_request(rw, "BREW", "/v1/search"), 400)

    # 405: exact Allow per path, never a silent 404
    expect_envelope(http_request(rw, "GET", "/v1/search"), 405, allow="POST")
    expect_envelope(http_request(rw, "PUT", "/v1/vectors/7"), 405,
                    allow="POST, DELETE")
    expect_envelope(http_request(rw, "GET", "/v1/vectors"), 405, allow="POST")
    expect_envelope(http_request(rw, "POST", "/v1/health/live"), 405, allow="GET")
    expect_envelope(http_request(rw, "DELETE", "/v1/search"), 405, allow="POST")

    # 404 / 400 on the routed surface
    expect_envelope(http_request(rw, "POST", "/v1/nope"), 404)
    expect_envelope(http_request(rw, "DELETE", "/v1/vectors/not-a-number"), 404)
    expect_envelope(http_request(rw, "POST", "/v1/search",
                                 b'{"query":[1],"top_k":5}'), 400)

    # 503: read-only deployment rejects a write through the same envelope
    expect_envelope(http_request(ro, "POST", "/v1/vectors",
                                 b'{"id":1,"vector":[0.0]}'), 503, retry=True)
    expect_envelope(http_request(ro, "POST", "/v1/admin/compact"), 503)

    # 200 sanity + Connection: keep-alive honored across two requests
    st, hdrs, body = split(http_request(rw, "GET", "/v1/health/live"))
    assert st == 200 and json.loads(body) == {"status": "alive"}, (st, body)

    s = socket.create_connection(("127.0.0.1", rw), timeout=5)
    s.sendall(b"GET /v1/nope HTTP/1.1\r\nHost: bv\r\nConnection: keep-alive\r\n\r\n")
    first = read_response(s)
    st, hdrs, _ = split(first)
    assert st == 404 and hdrs.get("connection") == "keep-alive", (st, hdrs)
    s.sendall(b"GET /v1/health/live HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n\r\n")
    second = read_response(s)
    s.close()
    st, _, body = split(second)
    assert st == 200 and json.loads(body) == {"status": "alive"}, (st, body)

    print("T6.1.1 PASS: OpenAPI 3.1 valid, Host/405/Allow/envelope/keep-alive")


if __name__ == "__main__":
    main()
