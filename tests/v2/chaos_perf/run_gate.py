#!/usr/bin/env python3
"""
BlockVector v2.0.0 - Story 6.2 deterministic chaos & performance gate.

Runs the real engine binary (no mocks) through:
  1. performance SLA: p50 <= 2.5ms, p99 <= 7.0ms, anonymous RSS <= 36MB and
     zero sys_brk calls over a steady-state query window;
  2. SIGKILL during live upserts + compaction followed by WAL recovery of
     every acknowledged vector;
  3. 50% tombstone churn + online compaction under concurrent search load;
  4. abrupt TCP RST storms and mutated HTTP inputs over live sockets.

Usage:
  run_gate.py [--queries N] [--mutations N] [--rst N] [--vectors N] [--no-sla]
"""
import argparse
import json
import os
import random
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

DIM = 1536
BIN = os.environ.get("BLOCKVECTOR_BIN", "./bin/blockvector")
MAX_ANON_RSS = 36 * 1024 * 1024


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def read_response(sock):
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(65536)
        if not chunk:
            return 0, {}, buf
        buf += chunk
    head, _, body = buf.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    status = int(lines[0].split()[1]) if len(lines[0].split()) > 1 else 0
    headers = {}
    for line in lines[1:]:
        k, _, v = line.partition(b":")
        headers[k.strip().lower().decode()] = v.strip().decode()
    cl = int(headers.get("content-length", "0"))
    while len(body) < cl:
        chunk = sock.recv(65536)
        if not chunk:
            break
        body += chunk
    return status, headers, body


def request(port, method, path, body=b"", timeout=5, sock=None):
    own = sock is None
    if own:
        sock = socket.create_connection(("127.0.0.1", port), timeout)
    head = (f"{method} {path} HTTP/1.1\r\nHost: bv\r\nConnection: close\r\n"
            f"Content-Length: {len(body)}\r\n\r\n").encode()
    sock.sendall(head + body)
    status, headers, payload = read_response(sock)
    if own:
        sock.close()
    return status, headers, payload


class Engine:
    """Short-lived foreground engine; always stopped in finally blocks."""

    def __init__(self, filename, max_vectors=None, extra_env=None,
                 trace_brk=False, cpus=None):
        self.filename = filename
        self.port = free_port()
        self.max_vectors = max_vectors
        self.extra_env = extra_env or {}
        self.trace_brk = trace_brk
        self.cpus = cpus
        self.proc = None
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".log")
        self.brk_log = tempfile.NamedTemporaryFile(delete=False, suffix=".brk")
        self.brk_log.close()

    def start(self):
        env = dict(os.environ)
        env.update({"BLOCKVECTOR_DIMENSIONS": str(DIM),
                    "BLOCKVECTOR_FILENAME": self.filename,
                    "BLOCKVECTOR_PORT": f":{self.port}"})
        if self.max_vectors is not None:
            env["BLOCKVECTOR_MAX_VECTORS"] = str(self.max_vectors)
        env.update(self.extra_env)
        cmd = [BIN]
        if self.trace_brk:
            cmd = ["strace", "-f", "-e", "trace=brk", "-o", self.brk_log.name] + cmd
        if self.cpus:
            cmd = ["taskset", "-c", self.cpus] + cmd
        self.proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                                    stderr=self.log, start_new_session=True)
        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", self.port), 0.2).close()
                return self
            except OSError:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"engine exited {self.proc.returncode}: "
                                       f"{open(self.log.name).read()[-500:]}")
                time.sleep(0.05)
        raise RuntimeError("engine never listened")

    def _signal_group(self, sig):
        """Signal the whole session: strace/taskset wrappers have children."""
        if not self.proc:
            return
        try:
            os.killpg(self.proc.pid, sig)
        except ProcessLookupError:
            pass

    def kill(self, sig=signal.SIGKILL):
        if self.proc and self.proc.poll() is None:
            self._signal_group(sig)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self._signal_group(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._signal_group(signal.SIGKILL)
                self.proc.wait(timeout=5)
        self.log.close()
        try:
            os.unlink(self.log.name)
        except OSError:
            pass

    def brk_calls(self):
        try:
            text = open(self.brk_log.name, errors="replace").read()
        except OSError:
            return 0
        return sum(1 for line in text.splitlines() if "brk(" in line)

    def cleanup_brk_log(self):
        try:
            os.unlink(self.brk_log.name)
        except OSError:
            pass


def first_child(pid):
    """Return the direct child of pid (strace execs the engine as a child)."""
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat = open(f"/proc/{entry}/stat", errors="replace").read()
        except OSError:
            continue
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
        if ppid == pid:
            return int(entry)
    return pid


def rss_values(pid):
    vm = anon = 0
    with open(f"/proc/{pid}/status", errors="replace") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                vm = int(line.split()[1]) * 1024
            elif line.startswith("RssAnon:"):
                anon = int(line.split()[1]) * 1024
    return vm, anon


def has_heap(pid):
    try:
        with open(f"/proc/{pid}/maps", errors="replace") as f:
            return any("[heap]" in line for line in f)
    except OSError:
        return False


def percentile(sorted_ns, q):
    if not sorted_ns:
        return 0.0
    idx = min(len(sorted_ns) - 1, int(q * (len(sorted_ns) - 1)))
    return sorted_ns[idx] / 1e6


def perf_gate(tmp, vectors, queries, no_sla, cpus=None):
    ds = os.path.join(tmp, "perf.bin")
    with open(ds, "wb") as f:
        f.truncate(vectors * DIM)
    if cpus is None and (os.path.exists("/usr/bin/taskset") or subprocess.run(
            ["which", "taskset"], capture_output=True).returncode == 0):
        avail = sorted(os.sched_getaffinity(0))
        cpus = ",".join(str(c) for c in avail[:4])
    eng = Engine(ds, trace_brk=True, cpus=cpus).start()
    try:
        body = (b'{"query":[' + b",".join([b"0.5"] * DIM) +
                b'],"top_k":10}')
        head = (b"POST /v1/search HTTP/1.1\r\nHost: bv\r\n"
                b"Connection: keep-alive\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n")
        sock = socket.create_connection(("127.0.0.1", eng.port), 5)

        def query():
            nonlocal sock
            sock.sendall(head + body)
            st, hdrs, _ = read_response(sock)
            if st != 200 or hdrs.get("connection") != "keep-alive":
                sock.close()
                sock = socket.create_connection(("127.0.0.1", eng.port), 5)
            return st

        for _ in range(50):                       # warm-up
            assert query() == 200
        lat = []
        for _ in range(queries):
            t0 = time.perf_counter_ns()
            st = query()
            t1 = time.perf_counter_ns()
            assert st == 200, st
            lat.append(t1 - t0)
        sock.close()
        target = first_child(eng.proc.pid) if eng.trace_brk else eng.proc.pid
        vm, anon = rss_values(target)
        p50, p99 = percentile(sorted(lat), 0.50), percentile(sorted(lat), 0.99)
        brk = eng.brk_calls()
        heap = has_heap(target)
        print(f"PERF: queries={queries} p50={p50:.3f}ms p99={p99:.3f}ms "
              f"rss={vm/1048576:.1f}MB anon={anon/1048576:.1f}MB brk={brk} heap={heap}")
        if not no_sla:
            assert p50 <= 2.5, f"p50 {p50:.3f}ms > 2.5ms"
            assert p99 <= 7.0, f"p99 {p99:.3f}ms > 7.0ms"
            assert anon <= MAX_ANON_RSS, f"anonymous RSS {anon} > {MAX_ANON_RSS}"
            assert brk == 0, f"{brk} sys_brk calls"
            assert not heap, "[heap] mapping present"
    finally:
        eng.stop()
        eng.cleanup_brk_log()


def chaos_sigkill(tmp):
    ds = os.path.join(tmp, "kill.bin")
    acked = []
    stop = threading.Event()

    def writer(port):
        n = 1
        body_vec = b",".join([b"0.25"] * DIM)
        while not stop.is_set() and n <= 900:
            body = b'{"id":' + str(n).encode() + b',"vector":[' + body_vec + b"]}"
            try:
                st, _, _ = request(port, "POST", "/v1/vectors", body, timeout=2)
                if st == 201:
                    acked.append(n)
            except OSError:
                return
            n += 1

    def compactor(port):
        while not stop.is_set():
            try:
                request(port, "POST", "/v1/admin/compact", timeout=5)
            except OSError:
                return
            time.sleep(0.05)

    eng = Engine(ds, max_vectors=1000,
                 extra_env={"BLOCKVECTOR_WAL_SYNC": "always"}).start()
    workers = [threading.Thread(target=writer, args=(eng.port,), daemon=True),
               threading.Thread(target=compactor, args=(eng.port,), daemon=True)]
    try:
        for w in workers:
            w.start()
        time.sleep(0.6)
        eng.kill(signal.SIGKILL)
        eng.proc.wait(timeout=5)
        stop.set()
        for w in workers:
            w.join(timeout=5)
        assert acked, "no acknowledged upsert before SIGKILL"
        eng2 = Engine(ds, max_vectors=1000).start()
        try:
            for vec_id in acked:
                st, _, _ = request(eng2.port, "DELETE", f"/v1/vectors/{vec_id}")
                assert st == 200, f"lost acknowledged id {vec_id}: {st}"
        finally:
            eng2.stop()
        print(f"CHAOS: SIGKILL preserved {len(acked)}/{len(acked)} acknowledged vectors")
    finally:
        stop.set()
        eng.stop()


def chaos_compaction(tmp):
    ds = os.path.join(tmp, "churn.bin")
    eng = Engine(ds, max_vectors=512).start()
    errors = []
    stop = threading.Event()

    def searcher(port):
        body = (b'{"query":[' + b",".join([b"0.0"] * (150 - 1)) + b",1.0," +
                b",".join([b"0.0"] * (DIM - 150)) + b'],"top_k":5}')
        while not stop.is_set():
            try:
                st, _, payload = request(port, "POST", "/v1/search", body, timeout=5)
                if st != 200:
                    errors.append(st)
                else:
                    json.loads(payload)
            except OSError as exc:
                errors.append(repr(exc))
                return

    def one_hot(i):
        return b",".join([b"1.0" if j == i else b"0.0" for j in range(DIM)])

    try:
        for i in range(1, 201):
            body = b'{"id":' + str(i).encode() + b',"vector":[' + one_hot(i) + b"]}"
            st, _, _ = request(eng.port, "POST", "/v1/vectors", body)
            assert st == 201, (i, st)
        for i in range(1, 101):
            st, _, _ = request(eng.port, "DELETE", f"/v1/vectors/{i}")
            assert st == 200, (i, st)
        th = threading.Thread(target=searcher, args=(eng.port,), daemon=True)
        th.start()
        time.sleep(0.1)
        st, _, _ = request(eng.port, "POST", "/v1/admin/compact")
        assert st in (200, 409), st
        time.sleep(0.1)
        stop.set()
        th.join(timeout=5)
        assert not errors, errors[:5]
        body = (b'{"query":[' + one_hot(150) + b'],"top_k":5}')
        st, _, payload = request(eng.port, "POST", "/v1/search", body)
        assert st == 200, st
        hits = json.loads(payload)["results"]
        assert any(h["score"] == 127 * 127 for h in hits), hits
        print(f"CHAOS: tombstone churn + compaction under search load (compact {st})")
    finally:
        stop.set()
        eng.stop()


def mutate(seed, rng):
    data = bytearray(seed)
    for _ in range(1 + rng.randrange(8)):
        if not data:
            break
        pos = rng.randrange(len(data))
        op = rng.randrange(5)
        if op == 0:
            data[pos] ^= 1 << rng.randrange(8)
        elif op == 1:
            data[pos] = rng.randrange(256)
        elif op == 2:
            data[pos:pos] = bytes([rng.randrange(256)])
        elif op == 3:
            del data[pos]
        else:
            other = rng.randrange(len(data))
            data[pos], data[other] = data[other], data[pos]
    return bytes(data)


def chaos_rst_and_fuzz(tmp, rst, mutations):
    ds = os.path.join(tmp, "rst.bin")
    with open(ds, "wb") as f:
        f.truncate(1000 * DIM)
    eng = Engine(ds).start()
    try:
        for _ in range(rst):
            s = socket.create_connection(("127.0.0.1", eng.port), 2)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            s.sendall(b"POST /v1/search HTTP/1.1\r\nHost: bv\r\nContent-Length: 900\r\n\r\npartial")
            s.close()
        rng = random.Random(0xB10C)
        seeds = [
            b"POST /v1/search HTTP/1.1\r\nHost: bv\r\nContent-Length: 3\r\n\r\n{}",
            b"GET /v1/health/live HTTP/1.1\r\nHost: bv\r\n\r\n",
            b"DELETE /v1/vectors/7 HTTP/1.1\r\nHost: bv\r\n\r\n",
            b"PUT /v1/vectors HTTP/1.1\r\nHost: bv\r\n\r\n",
        ]
        served = 0
        for _ in range(mutations):
            raw = mutate(rng.choice(seeds), rng)
            if b"\r\n\r\n" not in raw:
                raw += b"\r\n\r\n"       # bound the server's header wait
            try:
                s = socket.create_connection(("127.0.0.1", eng.port), 0.5)
                s.settimeout(0.2)
                s.sendall(raw)
                s.shutdown(socket.SHUT_WR)  # EOF also unblocks a body wait
                try:
                    s.recv(4096)
                except OSError:
                    pass
                s.close()
                served += 1
            except OSError:
                pass
        st, _, _ = request(eng.port, "GET", "/v1/health/live")
        assert st == 200, f"engine unhealthy after RST/fuzz storm: {st}"
        print(f"CHAOS: {rst} RSTs + {served}/{mutations} mutated inputs, engine healthy")
    finally:
        eng.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=10000)
    ap.add_argument("--vectors", type=int, default=100000)
    ap.add_argument("--mutations", type=int, default=10000)
    ap.add_argument("--rst", type=int, default=200)
    ap.add_argument("--no-sla", action="store_true")
    ap.add_argument("--cpus", default=None, help="taskset CPU list (default: first 4)")
    args = ap.parse_args()

    if not os.path.exists(BIN):
        sys.exit(f"binary {BIN} missing (run make build-v2)")
    tmp = tempfile.mkdtemp(prefix="bv_gate.")
    try:
        perf_gate(tmp, args.vectors, args.queries, args.no_sla, args.cpus)
        chaos_sigkill(tmp)
        chaos_compaction(tmp)
        chaos_rst_and_fuzz(tmp, args.rst, args.mutations)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    if args.no_sla:
        print("T6.2.1 GATE COMPLETE: chaos clean; performance SLA reported, not enforced")
    else:
        print("T6.2.1 GATE PASS: fuzz + chaos + performance SLA")


if __name__ == "__main__":
    main()
