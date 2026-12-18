#!/usr/bin/env python3
"""Story 3.1 live CRUD + fixed-stride WAL acceptance checks.

Verifies against a live writable store (BLOCKVECTOR_MAX_VECTORS > 0):
  * 500 ordered upserts + 1 overwrite + 1 delete -> exactly 502 WAL frames
  * frame layout [crc32c u32 | opcode u8 | flags u8 | len u16 | lsn u64 |
    id u64 | reserved u64 | payload] with stride = 32 + dimensions
  * every frame CRC32C (Castagnoli) matches its bytes
  * overwritten/deleted slots are invisible to /v1/search (tombstone skip)
  * malformed bodies answer 400 and never append a frame
  * missing ids answer 404, read-only deployments answer 503

Usage: test_live_crud.py <port> <data-dir>
"""
import json
import os
import socket
import struct
import sys

DIMS = 1536
UPSERTS = 500
OVERWRITE_ID = 42
DELETE_ID = 99
FRAMES = UPSERTS + 2
STRIDE = 32 + DIMS


def crc32c(data: bytes) -> int:
    """Reflected CRC32C (poly 0x82F63B78), init/final 0xFFFFFFFF."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 & (-(crc & 1)))
    return crc ^ 0xFFFFFFFF


def request(port, method, path, body=b""):
    head = (
        f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
        f"Connection: close\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode()
    sock = socket.create_connection(("127.0.0.1", port), 5)
    sock.sendall(head + body)
    chunks = []
    while True:
        part = sock.recv(1 << 20)
        if not part:
            break
        chunks.append(part)
    sock.close()
    raw = b"".join(chunks)
    status_line, _, rest = raw.partition(b"\r\n")
    _, _, payload = rest.partition(b"\r\n\r\n")
    return int(status_line.split()[1]), payload


def post_vector(port, vec_id, vector):
    body = json.dumps({"id": vec_id, "vector": vector}).encode()
    status, payload = request(port, "POST", "/v1/vectors", body)
    return status, payload


def search(port, vector, top_k=5):
    body = json.dumps({"query": vector, "top_k": top_k}).encode()
    status, payload = request(port, "POST", "/v1/search", body)
    assert status == 200, (status, payload)
    return json.loads(payload)["results"]


def one_hot(dim):
    v = [0.0] * DIMS
    v[dim] = 1.0
    return v


def expect(cond, message):
    if not cond:
        raise AssertionError(message)


def one_hot_payload(dim):
    """Quantized payload of one_hot(dim): 127 at dim, zeros elsewhere."""
    return bytes(127 if j == dim else 0 for j in range(DIMS))


def check_frames(wal):
    expect(os.path.getsize(wal) == FRAMES * STRIDE,
           f"WAL size {os.path.getsize(wal)} != {FRAMES * STRIDE}")
    blob = open(wal, "rb").read()
    for i in range(FRAMES):
        frame = blob[i * STRIDE:(i + 1) * STRIDE]
        crc, opcode, flags, plen, lsn, vid, reserved = struct.unpack_from(
            "<IBBHQQQ", frame, 0)
        expect(flags == 0 and reserved == 0, f"frame {i}: header flags")
        expect(lsn == i + 1, f"frame {i}: lsn {lsn} != {i + 1}")
        expect(crc == crc32c(frame[4:]), f"frame {i}: CRC32C mismatch")
        if i < UPSERTS:
            expect(opcode == 0x01, f"frame {i}: not UPSERT")
            expect(plen == DIMS, f"frame {i}: payload_len {plen}")
            expect(vid == i + 1, f"frame {i}: id {vid} != {i + 1}")
            expect(frame[32:] == one_hot_payload(i + 1),
                   f"frame {i}: payload must be e_{i + 1}")
        elif i == UPSERTS:
            expect(opcode == 0x01 and vid == OVERWRITE_ID,
                   f"frame {i}: overwrite header")
            expect(plen == DIMS, f"frame {i}: overwrite payload_len")
            expect(frame[32 + 1000] == 127, f"frame {i}: e_1000 payload")
        else:
            expect(opcode == 0x02 and vid == DELETE_ID,
                   f"frame {i}: delete header")
            expect(plen == 0 and frame[32:] == bytes(DIMS),
                   f"frame {i}: delete payload must be zero")


def main():
    port = int(sys.argv[1])
    data_dir = sys.argv[2]
    wal = os.path.join(data_dir, "ds.bin.wal")

    # --- 500 ordered upserts: SeqLSN 1..500, unique one-hot payloads --------
    for i in range(UPSERTS):
        status, payload = post_vector(port, i + 1, one_hot(i + 1))
        expect(status == 201, f"upsert {i + 1}: {status} {payload}")
        doc = json.loads(payload)
        expect(doc == {"id": i + 1, "lsn": i + 1, "status": "persisted"},
               f"upsert {i + 1}: {doc}")

    hits = search(port, one_hot(1), top_k=1)
    expect(hits and hits[0]["index"] == 0, "e_1 top-1 must be slot 0")

    # --- malformed bodies never reach the WAL -------------------------------
    before = os.path.getsize(wal)
    for bad in (b'{"id":1}', b'{"id":1,"vector":[1,2,3]}', b"not json",
                b'{"vector":[1],"id":1}', b'{"id":1,"vector":[]}', b""):
        status, _ = request(port, "POST", "/v1/vectors", bad)
        expect(status == 400, f"malformed body accepted: {bad[:14]}")
    expect(os.path.getsize(wal) == before, "malformed body appended a frame")

    # --- overwrite id 42 with e_1000 -> slot 500; slot 41 tombstoned --------
    status, payload = post_vector(port, OVERWRITE_ID, one_hot(1000))
    expect(status == 201 and json.loads(payload)["lsn"] == UPSERTS + 1,
           f"overwrite: {status} {payload}")
    hits = search(port, one_hot(1000), top_k=1)
    expect(hits and hits[0]["index"] == UPSERTS, "overwrite must own slot 500")
    hits = search(port, one_hot(OVERWRITE_ID))
    expect(all(r["index"] != OVERWRITE_ID - 1 for r in hits),
           "superseded slot 41 is visible")

    # --- delete id 99 (slot 98) --------------------------------------------
    status, payload = request(port, "DELETE", f"/v1/vectors/{DELETE_ID}")
    expect(status == 200 and json.loads(payload)["lsn"] == FRAMES,
           f"delete: {status} {payload}")
    expect(json.loads(payload)["status"] == "deleted", "status must be deleted")
    hits = search(port, one_hot(DELETE_ID))
    expect(all(r["index"] != DELETE_ID - 1 for r in hits),
           "deleted slot 98 is visible")

    # --- idempotency / error surface ---------------------------------------
    status, _ = request(port, "DELETE", f"/v1/vectors/{DELETE_ID}")
    expect(status == 404, "second delete must answer 404")
    status, _ = request(port, "DELETE", "/v1/vectors/12x")
    expect(status == 400, "trailing id garbage must answer 400")
    status, _ = request(port, "DELETE", "/v1/vectors/not-a-number")
    expect(status == 404, "non-numeric path must answer 404")
    if os.environ.get("BV_CHECK_READONLY") == "1":
        status, _ = post_vector(port, 1, one_hot(0))
        expect(status == 503, "read-only deployment must answer 503")

    check_frames(wal)
    print(f"T3.1 PASS: {FRAMES} CRC32C WAL frames, tombstones, 400/404/503")


if __name__ == "__main__":
    main()
