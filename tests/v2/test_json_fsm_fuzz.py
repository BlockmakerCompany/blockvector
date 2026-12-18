#!/usr/bin/env python3
# ============================================================================
# BlockVector v2.0.0 — T2.6.1 Adversarial Fuzz & Grammar Matrix
# Action : fire valid payloads (compact, pretty-printed, scientific notation,
#          exponent +) and ~49 malformed ones against POST /v1/search.
# Assert : all valid -> 200 OK; all malformed -> 400; zero crashes.
# Usage  : test_json_fsm_fuzz.py <port>
# ============================================================================
import socket
import sys

D = 1536


def fire(port, raw_body, chunked=False):
    blob = (f"POST /v1/search HTTP/1.1\r\nHost: t\r\n"
            f"Content-Length: {len(raw_body)}\r\n\r\n").encode() + raw_body
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    if chunked:
        half = len(blob) // 2
        s.sendall(blob[:half])
        s.sendall(blob[half:])
    else:
        s.sendall(blob)
    resp = b""
    try:
        while True:
            d = s.recv(65536)
            if not d:
                break
            resp += d
    except (socket.timeout, ConnectionResetError, BrokenPipeError):
        pass
    s.close()
    return resp.split(b"\r\n", 1)[0] if resp else b"<none>"


def main():
    port = int(sys.argv[1])
    valid_q = ",".join(f"{-99.0 + (i % 198):.4f}" for i in range(D))
    e_items = ",".join(["1.5", "-2.25e0", "3", "-0.125E-1"] +
                       [f"{(i % 9)}.5e1" for i in range(D - 4)])
    neg_e = ",".join(["-1.25e-3"] + [f"{(i % 5)}.0" for i in range(D - 1)])

    valid = [
        ("compact", f'{{"query":[{valid_q}],"top_k":5}}'.encode()),
        ("pretty", ('{\n\t"query": [\n ' +
                    ",\n ".join(f"{(i % 9)}.5" for i in range(D)) +
                    "\n ],\n\t\"top_k\": 100 }").encode()),
        ("scientific-e0", f'{{"query":[{e_items}],"top_k":1}}'.encode()),
        ("negative-exponent", f'{{"query":[{neg_e}],"top_k":100}}'.encode()),
    ]
    short = ",".join("1" for _ in range(D - 1))
    long_ = ",".join("1" for _ in range(D + 1))
    good = ",".join("1" for _ in range(D))
    malformed = [
        ("1535-dims", f'{{"query":[{short}],"top_k":5}}'),
        ("1537-dims", f'{{"query":[{long_}],"top_k":5}}'),
        ("swapped-keys", '{"top_k":5,"query":[1,2,3]}'),
        ("duplicate-query", '{"query":[1],"query":[2],"top_k":5}'),
        ("duplicate-topk", f'{{"query":[{good}],"top_k":5,"top_k":5}}'),
        ("extra-field", f'{{"query":[{good}],"top_k":5,"x":1}}'),
        ("trailing-garbage", f'{{"query":[{good}],"top_k":5}} xx'),
        ("topk-0", f'{{"query":[{good}],"top_k":0}}'),
        ("topk-101", f'{{"query":[{good}],"top_k":101}}'),
        ("topk-999", f'{{"query":[{good}],"top_k":999}}'),
        ("topk-negative", f'{{"query":[{good}],"top_k":-5}}'),
        ("topk-float", f'{{"query":[{good}],"top_k":5.5}}'),
        ("topk-string", f'{{"query":[{good}],"top_k":"5"}}'),
        ("topk-missing", f'{{"query":[{good}]}}'),
        ("query-string", '{"query":"abc","top_k":5}'),
        ("query-number", '{"query":42,"top_k":5}'),
        ("query-missing", '{"top_k":5}'),
        ("query-not-array", '{"query":{},"top_k":5}'),
        ("query-null", '{"query":null,"top_k":5}'),
        ("nan-literal", '{"query":[NaN,1],"top_k":5}'),
        ("infinity-literal", '{"query":[Infinity],"top_k":5}'),
        ("letters", '{"query":[abc],"top_k":5}'),
        ("truncated-bracket", '{"query":[1,2,3,"top_k":5}'),
        ("missing-close-brace", f'{{"query":[{good}],"top_k":5'),
        ("missing-open-brace", f'"query":[{good}],"top_k":5}}'),
        ("empty-body", ''),
        ("empty-object", '{}'),
        ("only-array", f'[{good}]'),
        ("leading-plus", '{"query":[+1,2],"top_k":5}'),
        ("leading-dot", '{"query":[.5,2],"top_k":5}'),
        ("trailing-dot", '{"query":[1.,2],"top_k":5}'),
        ("double-dot", '{"query":[1..2],"top_k":5}'),
        ("double-comma", '{"query":[1,,2],"top_k":5}'),
        ("trailing-comma", '{"query":[1,2,],"top_k":5}'),
        ("exp-no-digits", '{"query":[1e,2],"top_k":5}'),
        ("exp-two-digits", '{"query":[1e12,2],"top_k":5}'),
        ("exp-huge", '{"query":[1e999,2],"top_k":5}'),
        ("double-exp", '{"query":[1e2e3],"top_k":5}'),
        ("hex-literal", '{"query":[0x10],"top_k":5}'),
        ("case-query", '{"Query":[1],"top_k":5}'),
        ("case-topk", '{"query":[1],"Top_k":5}'),
        ("nul-byte", '{"query":[1\x002],"top_k":5}'),
        ("colon-space-in-key", '{"query" :[1],"top_k":5}'),
        ("key-in-array", '{"query":[1,"a"],"top_k":5}'),
        ("nested-array", '{"query":[[1]],"top_k":5}'),
        ("unclosed-string", '{"query":"[1],","top_k":5}'),
        ("bom-prefix", '﻿{"query":[1],"top_k":5}'),
        ("space-before-value-key", '{ "query":[1],"top_k":5}'),
        ("topk-then-query-nested", '{"query":{"a":1},"top_k":5}'),
    ]

    ok = 0
    for name, body in valid:
        st = fire(port, body)
        assert st.startswith(b"HTTP/1.1 200"), f"valid {name}: {st!r}"
        ok += 1
    st = fire(port, valid[0][1], chunked=True)
    assert st.startswith(b"HTTP/1.1 200"), f"valid chunked: {st!r}"
    ok += 1

    bad = 0
    for name, body in malformed:
        st = fire(port, body.encode())
        assert st.startswith(b"HTTP/1.1 400"), f"malformed {name}: {st!r}"
        bad += 1

    print(f"T2.6.1 PASS: {ok} valid -> 200, {bad} malformed -> 400, zero crashes")


if __name__ == "__main__":
    main()
