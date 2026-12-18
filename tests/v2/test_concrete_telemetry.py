#!/usr/bin/env python3
"""
BlockVector v2.0.0 - T5.2.1: Concrete SHM "BVM2" telemetry producer.

Boots the engine with BLOCKVECTOR_TELEMETRY_MODE=concrete against a real
4096-byte Concrete slab (the concrete 2.0.0 sidecar owns /dev/shm in the
compose stack), drives 100 upserts + 500 searches, unpacks block 7 and
OFFSET_DIRTY, observes the 1-byte UDP wake-up on 127.0.0.1:9091 (the probe is
an observation instrument; the slab itself is the real Concrete artifact),
then sends SIGTERM and checks the DRAINING transition. Boundary configs must
exit 5 before serving.

CONCRETE_SHM from the environment selects the slab (compose mounts the shared
/dev/shm); a private temp file is used otherwise.
"""
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

BIN = "./bin/blockvector"
PORT = int(os.environ.get("T521_PORT", "8097"))
DIM = 1536
BLOCK = 7
NODE = 3
WAKE_PORT = 9091
BASE_PORT = 9090


def boot_env(extra, filename):
    env = dict(os.environ)
    env.update({
        "BLOCKVECTOR_DIMENSIONS": str(DIM),
        "BLOCKVECTOR_FILENAME": filename,
        "BLOCKVECTOR_PORT": f":{PORT}",
        "BLOCKVECTOR_METRICS_INTERVAL": "50",
    })
    env.update(extra)
    return env


def connect():
    for _ in range(200):
        try:
            return socket.create_connection(("127.0.0.1", PORT), timeout=5)
        except OSError:
            time.sleep(0.05)
    raise SystemExit("engine never listened")


def search():
    body = b'{"query":[' + b",".join([b"0.5"] * DIM) + b'],"top_k":5}'
    s = connect()
    s.sendall(b"POST /v1/search HTTP/1.1\r\nHost: bv\r\nContent-Length: %d\r\n"
              b"Connection: close\r\n\r\n" % len(body) + body)
    buf = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        buf += c
    s.close()
    assert b"200" in buf.split(b"\r\n")[0], buf[:80]


def upsert(vec_id):
    body = (b'{"id":%d,"vector":[' % vec_id
            + b",".join([b"0.5"] * DIM) + b"]}")
    s = connect()
    s.sendall(b"POST /v1/vectors HTTP/1.1\r\nHost: bv\r\nContent-Length: %d\r\n"
              b"Connection: close\r\n\r\n" % len(body) + body)
    buf = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        buf += c
    s.close()
    assert b"201" in buf.split(b"\r\n")[0], buf[:120]


def read_slab(path):
    with open(path, "rb") as f:
        return f.read(4096)


def wait_slot(path, want_requests):
    for _ in range(100):
        data = read_slab(path)
        slot = data[BLOCK * 64:(BLOCK + 1) * 64]
        if slot[0:4] == b"BVM2" and struct.unpack("<Q", slot[16:24])[0] >= want_requests:
            return data
        time.sleep(0.05)
    raise AssertionError("BVM2 slot never reached the expected request count")


def expect_exit(env, want, timeout=5):
    p = subprocess.run([BIN], env=env, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=timeout)
    assert p.returncode == want, f"exit {p.returncode}, want {want}"


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="bv521_")
    ds = os.path.join(tmp, "store.bin")
    shm = os.environ.get("CONCRETE_SHM") or os.path.join(tmp, "concrete.data")

    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", WAKE_PORT))
    probe.settimeout(5)

    env = boot_env({
        "BLOCKVECTOR_TELEMETRY_MODE": "concrete",
        "BLOCKVECTOR_MAX_VECTORS": "1000",
        "BLOCKVECTOR_NODE_ID": str(NODE),
        "BLOCKVECTOR_CONCRETE_BLOCK": str(BLOCK),
        "CONCRETE_SHM": shm,
        "CONCRETE_PORT": str(BASE_PORT),
    }, ds)
    proc = subprocess.Popen([BIN], env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        for i in range(100):
            upsert(1000 + i)
        for _ in range(500):
            search()
        data = wait_slot(shm, 600)
        slot = data[BLOCK * 64:(BLOCK + 1) * 64]
        magic = slot[0:4]
        node = slot[4]
        state = slot[5]
        util = struct.unpack("<H", slot[6:8])[0]
        reqs = struct.unpack("<Q", slot[16:24])[0]
        p50, p95, p99 = struct.unpack("<III", slot[32:44])
        lsn = struct.unpack("<Q", slot[48:56])[0]
        live = struct.unpack("<I", slot[56:60])[0]
        dirty = struct.unpack("<Q", data[8:16])[0]
        assert magic == b"BVM2", magic
        assert node == NODE, node
        assert state & 0x01, state
        assert util <= 1000, util
        assert reqs >= 600, reqs
        assert p50 <= p95 <= p99, (p50, p95, p99)
        assert lsn > 0, lsn
        assert live == 100, live
        assert (dirty >> BLOCK) & 1, hex(dirty)
        assert data[0:8] == b"\x00" * 8, data[0:8]
        assert data[16:64] == b"\x00" * 48, data[16:64]
        wake = probe.recvfrom(16)
        assert wake[0] == b"!", wake
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
        assert proc.returncode == 0, proc.returncode
        slot = read_slab(shm)[BLOCK * 64:(BLOCK + 1) * 64]
        assert slot[5] == 0x02, f"post-SIGTERM state_flags {slot[5]:#x}"
    finally:
        if proc.poll() is None:
            proc.kill()
        probe.close()

    # --- Boot geometry guillotine (exit 5 before serving) -------------------
    private = os.path.join(tmp, "guard.data")
    base = {"BLOCKVECTOR_DIMENSIONS": str(DIM),
            "BLOCKVECTOR_FILENAME": os.path.join(tmp, "guard.bin"),
            "BLOCKVECTOR_PORT": f":{PORT + 1}",
            "BLOCKVECTOR_TELEMETRY_MODE": "concrete",
            "BLOCKVECTOR_MAX_VECTORS": "1000",
            "CONCRETE_SHM": private, "CONCRETE_PORT": str(BASE_PORT)}
    for name, extra in (
        ("block-0", {"BLOCKVECTOR_CONCRETE_BLOCK": "0"}),
        ("block-48", {"BLOCKVECTOR_CONCRETE_BLOCK": "48"}),
        ("block-64", {"BLOCKVECTOR_CONCRETE_BLOCK": "64"}),
    ):
        expect_exit(boot_env({**base, **extra}, base["BLOCKVECTOR_FILENAME"]), 5)
    with open(private, "wb") as f:
        f.truncate(3000)
    expect_exit(boot_env(base, base["BLOCKVECTOR_FILENAME"]), 5)
    os.unlink(private)               # a fresh slab for the opt-in boot below

    # Grid blocks are allowed only with the explicit opt-in and keep serving.
    p = subprocess.Popen([BIN], env=boot_env(
        {**base, "BLOCKVECTOR_CONCRETE_BLOCK": "48",
         "BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS": "1"},
        base["BLOCKVECTOR_FILENAME"]), stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    time.sleep(0.3)
    assert p.poll() is None, "grid block 48 with opt-in must boot"
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) == 0

    print("T5.2.1 PASS: BVM2 slot, dirty bit, UDP wake-up, DRAINING, "
          "geometry guillotine exit 5")
    return 0


if __name__ == "__main__":
    sys.exit(main())
