#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T7.1.1: shared-nothing partition routing & 421 guard.

Boots two BlockVector instances (SHARD_COUNT=2, SHARD_ID=0 and 1), routes
200 vectors to their CRC32C hash owner, verifies that every foreign-shard
HTTP mutation answers 421 Misdirected Request with X-Owner-Shard and the
Story 6.1 JSON envelope while leaving the WAL untouched, then inspects each
shard's WAL: strictly its owned subset, zero overlap. Finally the topology
guillotines: SHARD_ID == SHARD_COUNT exits 1, and replaying shard 0's
persisted state under SHARD_ID=1 aborts with exit 4.
"""
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

BIN = "./bin/blockvector"
DIMS = 32
STRIDE = 32 + DIMS
MAX_VECTORS = 600
ID_COUNT = 200
DELETE_COUNT = 10
PORT_A = int(os.environ.get("T711_PORT_A", "8131"))
PORT_B = int(os.environ.get("T711_PORT_B", "8132"))


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 & (-(crc & 1)))
    return crc ^ 0xFFFFFFFF


def owner_of(vec_id: int, count: int = 2) -> int:
    return crc32c(struct.pack("<Q", vec_id)) % count


def boot(port, filename, shard_id, extra=None):
    env = dict(os.environ)
    env.update({
        "BLOCKVECTOR_DIMENSIONS": str(DIMS),
        "BLOCKVECTOR_FILENAME": filename,
        "BLOCKVECTOR_PORT": f":{port}",
        "BLOCKVECTOR_MAX_VECTORS": str(MAX_VECTORS),
        "BLOCKVECTOR_SHARD_COUNT": "2",
        "BLOCKVECTOR_SHARD_ID": str(shard_id),
        "BLOCKVECTOR_LOG_OUTPUT": "stderr",
    })
    env.update(extra or {})
    return subprocess.Popen([BIN], env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def wait_up(port):
    for _ in range(200):
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=1)
            s.close()
            return
        except OSError:
            time.sleep(0.05)
    raise SystemExit(f"shard on :{port} never listened")


def request(port, method, path, body=b""):
    head = (f"{method} {path} HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n"
            f"Content-Length: {len(body)}\r\n\r\n").encode()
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
    head_raw, _, payload = raw.partition(b"\r\n\r\n")
    lines = head_raw.split(b"\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(b":")
        headers[name.strip().lower().decode()] = value.strip().decode()
    return status, headers, payload


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    return proc.wait(timeout=15)


def wal_frames(path):
    frames = []
    blob = open(path, "rb").read()
    assert len(blob) % STRIDE == 0, f"torn WAL {len(blob)} % {STRIDE}"
    for off in range(0, len(blob), STRIDE):
        crc, opcode, flags, plen, lsn, vid, reserved = struct.unpack_from(
            "<IBBHQQQ", blob, off)
        frame = blob[off:off + STRIDE]
        assert crc == crc32c(frame[4:]), f"frame at {off}: CRC32C mismatch"
        assert flags == 0 and reserved == 0, f"frame at {off}: header"
        frames.append((opcode, vid))
    return frames


def expect(cond, message):
    if not cond:
        raise AssertionError(message)


def main():
    tmp = tempfile.mkdtemp(prefix="bv711_")
    ds = [os.path.join(tmp, "shard0.bin"), os.path.join(tmp, "shard1.bin")]
    ports = [PORT_A, PORT_B]
    procs = [boot(ports[0], ds[0], 0), boot(ports[1], ds[1], 1)]
    try:
        for p in ports:
            wait_up(p)
        vector = [1.0] * DIMS
        owned = {0: 0, 1: 0}
        for vec_id in range(1, ID_COUNT + 1):
            owner = owner_of(vec_id)
            body = json.dumps({"id": vec_id, "vector": vector}).encode()
            status, _, payload = request(ports[owner], "POST", "/v1/vectors", body)
            expect(status == 201, f"owner upsert {vec_id}: {status} {payload}")
            owned[owner] += 1

        # --- foreign-shard guillotine on upsert and delete -------------------
        for vec_id in range(1, 51):
            owner = owner_of(vec_id)
            other = 1 - owner
            wal = ds[other] + ".wal"
            before = os.path.getsize(wal) if os.path.exists(wal) else 0
            body = json.dumps({"id": vec_id, "vector": vector}).encode()
            status, headers, payload = request(ports[other], "POST", "/v1/vectors", body)
            expect(status == 421, f"misdirected upsert {vec_id}: {status} {payload}")
            expect(headers.get("x-owner-shard") == str(owner),
                   f"X-Owner-Shard {headers.get('x-owner-shard')} != {owner}")
            doc = json.loads(payload)
            expect(doc["error"]["code"] == "MISDIRECTED_SHARD", doc)
            expect(len(doc["error"]["trace_id"]) == 32, doc)
            after = os.path.getsize(wal) if os.path.exists(wal) else 0
            expect(after == before, f"misdirected upsert touched WAL {before}->{after}")

        for vec_id in range(1, DELETE_COUNT + 1):
            owner = owner_of(vec_id)
            other = 1 - owner
            status, headers, payload = request(
                ports[other], "DELETE", f"/v1/vectors/{vec_id}")
            expect(status == 421, f"misdirected delete {vec_id}: {status} {payload}")
            expect(headers.get("x-owner-shard") == str(owner), headers)
            expect(json.loads(payload)["error"]["code"] == "MISDIRECTED_SHARD", payload)
            status, _, payload = request(ports[owner], "DELETE", f"/v1/vectors/{vec_id}")
            expect(status == 200, f"owner delete {vec_id}: {status} {payload}")
    finally:
        for proc in procs:
            stop(proc)

    # --- each shard persisted strictly its owned subset ---------------------
    seen = set()
    for shard in (0, 1):
        frames = wal_frames(ds[shard] + ".wal")
        upserts = {vid for op, vid in frames if op == 0x01}
        deletes = {vid for op, vid in frames if op == 0x02}
        expect(len(upserts) == owned[shard],
               f"shard {shard}: {len(upserts)} upserts != {owned[shard]}")
        expect(all(owner_of(v) == shard for v in upserts),
               f"shard {shard}: foreign id in its WAL")
        expect(deletes == set(range(1, DELETE_COUNT + 1)) & upserts,
               f"shard {shard}: delete set {deletes}")
        expect(not (seen & upserts), f"shard {shard}: ids overlap another shard")
        seen |= upserts
    expect(len(seen) == ID_COUNT, f"cluster kept {len(seen)}/{ID_COUNT}")

    # --- topology guillotines ----------------------------------------------
    env = dict(os.environ)
    env.update({"BLOCKVECTOR_DIMENSIONS": str(DIMS),
                "BLOCKVECTOR_FILENAME": os.path.join(tmp, "guard.bin"),
                "BLOCKVECTOR_PORT": f":{PORT_A + 10}",
                "BLOCKVECTOR_MAX_VECTORS": "10",
                "BLOCKVECTOR_SHARD_COUNT": "2",
                "BLOCKVECTOR_SHARD_ID": "2"})
    p = subprocess.run([BIN], env=env, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=10)
    expect(p.returncode == 1, f"SHARD_ID == SHARD_COUNT exited {p.returncode}, want 1")

    foreign = boot(PORT_A + 11, ds[0], 1)
    code = foreign.wait(timeout=15)
    expect(code == 4, f"foreign replay exited {code}, want 4")

    # --- snapshot path: compact shard 0, then boot it under SHARD_ID=1 ----
    owner = boot(PORT_A + 12, ds[0], 0)
    try:
        wait_up(PORT_A + 12)
        status, _, payload = request(PORT_A + 12, "POST", "/v1/admin/compact")
        expect(status == 200, f"compact: {status} {payload}")
    finally:
        expect(stop(owner) == 0, "owner shard failed to stop")
    expect(os.path.getsize(ds[0] + ".wal") == 0, "compaction kept the WAL")
    foreign = boot(PORT_A + 13, ds[0], 1)
    code = foreign.wait(timeout=15)
    expect(code == 4, f"foreign snapshot rebuild exited {code}, want 4")

    print("T7.1.1 PASS: deterministic CRC32C sharding, 421 + X-Owner-Shard, "
          "WAL partition disjoint, exit 1/4 topology guards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
