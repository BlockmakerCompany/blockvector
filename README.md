# 🧊 BlockVector

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Language](https://img.shields.io/badge/Language-Pure%20NASM%20Assembly-654FF0)
![Platform](https://img.shields.io/badge/Architecture-x86__64-red)
![Latency](https://img.shields.io/badge/Latency-Sub--7ms-green)
![Dependencies](https://img.shields.io/badge/Runtime%20deps-Zero-black)
![Company](https://img.shields.io/badge/Backed%20By-BlockMaker%20S.R.L.-black)
[![Docker Hub](https://img.shields.io/badge/Docker%20Hub-Images-blue?logo=docker&logoColor=white)](https://hub.docker.com/r/blockmaker/blockvector)

**BlockVector** is a high-performance, bare-metal vector search engine engineered
for extreme low-latency environments. Built from the ground up by **BlockMaker
Company** in 100% hand-written x86_64 Assembly (NASM/AVX2), it redefines how
high-dimensional embeddings are processed at the edge: zero libc, zero heap,
zero runtime, one static ELF.

While traditional vector databases rely on heavy abstractions and massive memory
overhead, **BlockVector** talks directly to the silicon. It is designed for
engineers who refuse to trade precision for performance.

> **Performance first:** Sub-7ms search latency for 100,000+ vectors of 1536
> dimensions on standard consumer hardware. No fluff. Just raw compute.

---

## 🚀 Quick Start

### Build from source

```bash
# nasm + GNU ld only (no Go, no libc, no interpreter)
make build            # -> bin/blockvector (static zero-libc ELF)

# Optional: pure-module unit tests and the full integration suite
make unit-tests
make test-v2
make docker-test-v2   # the same suite inside Alpine
```

### Run it

```bash
# Live writable store: the engine creates the dataset + WAL itself
BLOCKVECTOR_DIMENSIONS=1536 \
BLOCKVECTOR_MAX_VECTORS=100000 \
BLOCKVECTOR_FILENAME=/tmp/blockvector.bin \
BLOCKVECTOR_PORT=:8080 \
./bin/blockvector
```

```bash
curl http://localhost:8080/v1/health/live        # {"status":"alive"}
curl http://localhost:8080/v1/health/ready       # {"status":"ready"}

# Write a vector (id + 1536 floats)
curl -X POST http://localhost:8080/v1/vectors \
     -H 'Content-Type: application/json' \
     -d '{"id":42,"vector":[0.1, -0.2, /* ... 1536 values ... */]}'

# Parallel Top-K search
curl -X POST http://localhost:8080/v1/search \
     -H 'Content-Type: application/json' \
     -d '{"query":[0.1, -0.2, /* ... 1536 values ... */],"top_k":5}'

# Delete by id
curl -X DELETE http://localhost:8080/v1/vectors/42
```

Read-only deployments (`BLOCKVECTOR_MAX_VECTORS` unset) map a pre-built
dataset instead and never write:

```bash
make setup    # deterministic 100k x 1536 int8 fixture in ./data (test data)
BLOCKVECTOR_FILENAME=data/blockvector.bin ./bin/blockvector
```

### Docker

```bash
docker build -t blockvector .
docker run -p 8080:8080 -v "$(pwd)/data:/app/data" \
  -e BLOCKVECTOR_FILENAME=/app/data/blockvector.bin \
  -e BLOCKVECTOR_MAX_VECTORS=100000 blockvector

# or the compose stack
make run-server       # deployments/docker-compose.yaml
```

### Kubernetes (Helm)

The chart lives in [`charts/blockvector`](charts/blockvector) and can deploy
BlockVector together with optional **Concrete** (SHM data plane + telemetry)
and **La Roca PubSub** (metrics broker) add-ons:

```bash
helm install bv charts/blockvector \
  --set concrete.enabled=true \
  --set concrete.dataPlane.enabled=true \
  --set telemetry.mode=concrete
```

Swap `telemetry.mode` for `pubsub` and add `--set pubsub.enabled=true` to
deploy the PubSub broker add-on instead.

See [`charts/blockvector/README.md`](charts/blockvector/README.md) for values
and [`CONCRETE_INTEGRATION.md`](CONCRETE_INTEGRATION.md) for the SHM wire
contract.

---

## 📑 Table of Contents
* [🚀 Quick Start](#-quick-start)
* [📊 v2.0.0 Status](#-v200-status)
* [🛰 Core Technologies](#-core-technologies)
* [⚡ Performance Metrics](#-performance-metrics)
* [🔌 API Usage](#-api-usage)
* [⚙️ Configuration](#️-configuration)
* [🧩 Integrations](#-integrations)
* [🏗️ Internal Architecture](#️-internal-architecture)
* [🚀 Roadmap](#-roadmap)

---

## 📊 v2.0.0 Status

BlockVector v2.0.0 is the **bare-metal purge**: the Go runtime and the v1.0.0 Go
engine were removed from the repository. The engine is now a single static ELF
built with `nasm` + `ld`.

| Epic | Scope | Status |
|------|-------|--------|
| 2 | Boot, AVX2 kernel, pinned worker pool, reactors, JSON FSM, Top-K serializer, telemetry, packaging | ✅ |
| 2.10 | ARM64 NEON instruction mirror | ⏳ |
| 3 | WAL + live CRUD, SIGKILL recovery, online compaction | ✅ |
| 4 | Backpressure, watchdog timeouts, graceful drain, SIGHUP hot reload | ✅ |
| 5 | RED metrics (PubSub / Concrete), W3C trace context, async JSON logs | ✅ |
| 6 | OpenAPI 3.1, HTTP semantics, fuzzing + chaos gate, signed reproducible releases | ✅ |
| 7 | Shared-nothing sharding, Concrete SHM data plane, per-shard response mailbox | ✅ |

The detailed story-by-story evidence lives in [`ROADMAP.md`](ROADMAP.md).

---

## 🛰 Core Technologies

* **Hand-optimized AVX2 engine:** pure x86_64 assembly. `VPMOVSXBW` + `VPMADDWD`
  drive 32-way parallel int8 arithmetic per cycle.
* **Int8 scalar quantization:** `float32` queries are normalized by `max_abs`
  and packed into `int8` with a fused AVX2 pass, cutting the footprint 4x
  without losing semantic direction.
* **Instant-on (mmap):** the dataset is mapped with raw `openat`/`fstat`/`mmap`
  syscalls - constant startup cost regardless of dataset size, zero copies.
* **Lock-free multi-core scaling:** one pinned reactor per core, `SO_REUSEPORT`
  listeners, `LOCK XADD` chunk claiming, per-core min-heaps and a final merge.
* **Zero-allocation serving:** every buffer (RX cage, worker heaps, JSON
  scratchpads, WAL staging, SHM mailboxes) lives in static `.bss`; `sys_brk` is
  never called.
* **Durable by construction:** fixed-stride append-only WAL with CRC32C,
  SIGKILL recovery, online compaction and hot SIGHUP reload.
* **Native La Roca integration:** PubSub RED telemetry, `"BVM2"` Concrete slots
  and the zero-copy `"BVC2"` SHM data plane with shared-nothing sharding.

---

## ⚡ Performance Metrics

The reference v1.0.0 benchmark on *11th Gen Intel® Core™ i5-1135G7* with
100,000 vectors x 1536 dimensions:

| Implementation | Data Type | Latency (Top-5) | Memory Efficiency |
| :--- | :--- | :--- | :--- |
| Standard Go (Single-threaded) | `float32` | ~169.0 ms | 614 MB (RSS) |
| Standard Go (Multi-threaded) | `int8` | ~107.0 ms | 153 MB (RSS) |
| **BlockVector (AVX2 + Parallel)** | **`int8`** | **~6.6 ms** | **153 MB (mmap)** |

The v2.0.0 assembly engine keeps that envelope: the CI performance gate
(`tests/v2/chaos_perf/run_gate.py`) measures ~1.2ms p50 for 10,000 x 1536 on a
4-core consumer host and ~5.9ms p50 for 100,000 vectors (memory-bandwidth
bound: 153.6MB scanned per query), with gated p99, anonymous RSS and zero
`sys_brk`.

**Why is BlockVector so much faster?**

* **SIMD saturation:** 256-bit lanes process 32 int8 elements per instruction.
* **Pairwise multiply-add:** `VPMADDWD` folds 16-bit products in one step.
* **Zero-copy memory:** the dataset is `mmap`ed, never copied into a heap.
* **Cache-line alignment:** every hot structure is 64-byte aligned, avoiding
  false sharing across reactors.

---

## 🔌 API Usage

All routes are under `/v1`. Requests must be `HTTP/1.1` with a `Host` header.
Unknown paths answer `404`, wrong verbs `405` (with `Allow`), malformed bodies
`400`. Error bodies use one envelope:

```json
{"error":{"code":"BAD_REQUEST","message":"malformed request","trace_id":"0123456789abcdef0123456789abcdef"}}
```

### Health

```bash
curl http://localhost:8080/v1/health/live    # 200 {"status":"alive"}
curl http://localhost:8080/v1/health/ready   # 200 {"status":"ready"} | 503
```

`ready` is `503` while recovering, draining or saturated.

### Search (Top-K)

`POST /v1/search`

```bash
curl -X POST http://localhost:8080/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query":[0.12,-0.05, /* exactly BLOCKVECTOR_DIMENSIONS floats */],"top_k":5}'
```

```json
{
  "results": [
    {"index": 420, "score": 12450},
    {"index": 12,  "score": 11890}
  ],
  "latency_ms": 0.31,
  "message": "Success"
}
```

`top_k` is `1..100` (default 5); `index` is the vector slot. `score` is the
int32 dot product of the quantized int8 vectors - higher is more similar.
The strict FSM accepts exactly `query` then `top_k`; swapped or extra keys,
wrong dimensions, `NaN`/`Infinity`, `top_k=0` and similar deviations answer
`400`.

### Upsert a vector

`POST /v1/vectors`

```bash
curl -X POST http://localhost:8080/v1/vectors \
  -H "Content-Type: application/json" \
  -d '{"id":42,"vector":[0.1, -0.2, /* 1536 floats */]}'
# 201 {"id":42,"lsn":7,"status":"persisted"}
```

Requires a live store (`BLOCKVECTOR_MAX_VECTORS > 0`); otherwise `503`.

### Delete a vector

`DELETE /v1/vectors/{id}`

```bash
curl -X DELETE http://localhost:8080/v1/vectors/42
# 200 {"id":42,"lsn":8,"status":"deleted"}
```

Absent ids answer `404`.

### Compact (admin)

`POST /v1/admin/compact`

```bash
curl -X POST http://localhost:8080/v1/admin/compact
# 200 {"status":"compacted","vectors":150,"reclaimed":150,"lsn":450}
# 409 while another compaction runs; 503 on read-only deployments
```

### Sharded writes

With `BLOCKVECTOR_SHARD_COUNT > 1`, a mutation for an id owned by another
shard answers `421 Misdirected Request` with `X-Owner-Shard: <n>`.

---

## ⚙️ Configuration

BlockVector follows the **Twelve-Factor App** methodology: all configuration is
environment based.

| Variable | Description | Default |
| :--- | :--- | :--- |
| `BLOCKVECTOR_PORT` | HTTP listen port (`:8080` style accepted) | `:8080` |
| `BLOCKVECTOR_FILENAME` | Dataset path (live store creates it; WAL is `<name>.wal`) | `blockvector.bin` |
| `BLOCKVECTOR_DIMENSIONS` | Vector width (multiple of 32, `<= 4096`) | `1536` |
| `BLOCKVECTOR_MAX_VECTORS` | `>0` live writable store (slots); unset/`0` read-only snapshot | read-only |
| `BLOCKVECTOR_LOG_LEVEL` | `DEBUG`, `INFO`, `WARN`, `ERROR` | `INFO` |
| `BLOCKVECTOR_LOG_OUTPUT` | Structured JSON logs to `stdout` or `stderr` | `stderr` |
| `BLOCKVECTOR_COMPACT_THRESHOLD` | Tombstone percent that auto-compacts (`0` = off) | `0` |
| `BLOCKVECTOR_MAX_CONNS` | Admission ceiling | `240` |
| `BLOCKVECTOR_MAX_INFLIGHT` | Concurrent SIMD scans | `64` |
| `BLOCKVECTOR_MIN_FREE_BYTES` | Free-filesystem watermark for writes | `67108864` |
| `BLOCKVECTOR_HEADER_TIMEOUT_MS` / `BLOCKVECTOR_BODY_TIMEOUT_MS` / `BLOCKVECTOR_IDLE_TIMEOUT_MS` | Slowloris / body / keep-alive deadlines | `2000` / `5000` / `15000` |
| `BLOCKVECTOR_WAL_SYNC_MODE` | `always`, `periodic`, `none` | `always` |
| `BLOCKVECTOR_CONFIG_FILE` | runtime.env watched for SIGHUP hot reload | `/etc/blockvector/runtime.env` |
| `BLOCKVECTOR_SHARD_COUNT` / `_ID` | Shared-nothing topology (`1..16`, id `< count`) | `1` / `0` |
| `BLOCKVECTOR_TELEMETRY_MODE` | RED exporter: `none`, `pubsub`, `concrete` | `none` |
| `BLOCKVECTOR_PUBSUB_ADDR` | La Roca PubSub endpoint `a.b.c.d:port` | unset |
| `BLOCKVECTOR_PUBSUB_TOPIC` | PubSub topic (`<= 16` bytes) | `bv.telemetry` |
| `BLOCKVECTOR_METRICS_INTERVAL` | Telemetry flush period in ms | `5000` |
| `BLOCKVECTOR_NODE_ID` | Node identity `0..255` | `0` |
| `BLOCKVECTOR_CONCRETE_BLOCK` | `"BVM2"` telemetry block | `1` |
| `BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS` | Allow blocks `48..63` | `0` |
| `BLOCKVECTOR_CONCRETE_DATA_ENABLED` | Zero-copy SHM data plane | `0` |
| `BLOCKVECTOR_CONCRETE_CMD_BLOCK` | `"BVC2"` command block | `2` |
| `BLOCKVECTOR_CONCRETE_PAYLOAD_BASE` / `_BLOCKS` | Payload window start / blocks per chunk | `3` / `24` |
| `BLOCKVECTOR_CONCRETE_RESP_BASE` / `_BLOCKS` | Per-shard mailbox start / blocks | `27` / `3` |
| `CONCRETE_SHM` / `CONCRETE_PORT` | Slab path / base port (wake-up at `PORT+1`) | `/dev/shm/concrete.data` / `9090` |

> **Parallelism:** BlockVector detects the available CPU cores at boot and pins
> one reactor per core. No tuning required.

---

## 🧩 Integrations

BlockVector is a single-binary microservice; it integrates over three surfaces:

1. **REST API** - the `/v1` HTTP plane above. This is the standard way to
   consume it.
2. **La Roca PubSub telemetry** - `BLOCKVECTOR_TELEMETRY_MODE=pubsub` publishes
   a RED JSON snapshot (`requests_total`, `errors_4xx`, `errors_5xx`, `p50_us`,
   `p95_us`, `p99_us`, `rss_bytes`, `open_fds`, `active_conns`,
   `inflight_queries`, `committed_lsn`, `live_vectors`) to
   `POST /pub/{topic}` on the broker at `BLOCKVECTOR_PUBSUB_ADDR`.
3. **Concrete SHM** - `"BVM2"` telemetry slots and the `"BVC2"` zero-copy data
   plane (UPSERT / DELETE / SEARCH, multi-chunk, per-shard mailboxes). The full
   wire contract, block-map planning, producer/consumer snippets and
   troubleshooting are in [`CONCRETE_INTEGRATION.md`](CONCRETE_INTEGRATION.md).

Deployment artifacts: `Dockerfile` (FROM scratch), `deployments/docker-compose.yaml`
and the Helm chart in `charts/blockvector`.

---

## 🏗️ Internal Architecture

BlockVector bypasses traditional bottlenecks by optimizing every layer of the
software-hardware interface:

### 1. Ingestion pipeline
`float32` arrays undergo **max-absolute normalization** into the `int8` range
with a fused AVX2 quantizer (`VMULPS` → `VCVTPS2DQ` → `VPACKSSDW` →
`VPACKSSWB`), preserving semantic direction.

### 2. Binary storage & persistence
Vectors live in a flat contiguous int8 slab inside a memory-mapped dataset
header (`"BKVD"` metadata + slab + per-slot ids + live states). A fixed-stride
append-only WAL (`CRC32C` per frame) provides durability, SIGKILL-safe replay
and online compaction.

### 3. Zero-copy loading
The dataset is mapped directly into the address space with raw syscalls. No
heap copy, no garbage collector, no page cache duplication.

### 4. High-performance execution
* **Reactors:** one `SO_REUSEPORT` listener + private `epoll` per core.
* **Vector cage:** fixed 64KB RX slots indexed by fd; strict `Content-Length`
  framing and a 4KB header ceiling.
* **SIMD pool:** pinned worker threads, lock-free chunk claiming, local
  min-heaps, final heap-sort merge.
* **Static errors & serializers:** pre-assembled responses and register-only
  itoa emitters; headers + body leave with one `writev`.
* **Observability:** lock-free RED counters, a latency histogram, W3C
  `traceparent` propagation and a non-blocking JSON log ring.

Every assembly module is `<= 150` lines with a `<= 35`-line ABI sidecar and every
subsystem directory has an `INDEX.md`; start at [`src/INDEX.md`](src/INDEX.md).

---

## 🚀 Roadmap

- [x] **Zero-libc bare-metal rewrite (v2.0.0):** full Go purge, AVX2 engine,
  durable WAL, shared-nothing sharding and the Concrete SHM data plane.
- [ ] **ARM64 (NEON) native kernels:** the aarch64 instruction mirror
  (Story 2.10) is the remaining port.
- [ ] **AVX-512 support:** 512-bit SIMD kernels for Xeon/EPYC.
- [ ] **HNSW graph indexing:** approximate search over the mmap'ed vectors.
- [ ] **Official language wrappers:** Python (PyO3) and Rust clients.
- [ ] **gRPC & Protobuf support:** binary interface for distributed services.
- [ ] **NUMA-aware scaling:** memory-bandwidth-aware placement.

---

## 🤝 Contact & Collaboration

This project is a testament to the power of low-level engineering and the
"Zero-Dependency" philosophy. If you are interested in high-performance systems,
operating system internals, or just want to discuss why Assembly is still
relevant in the era of Cloud Native, let's connect!

**Fernando E. Mancuso** *Head of Engineering at Blockmaker S.R.L.*

* **LinkedIn**: [Fernando Ezequiel Mancuso](https://www.linkedin.com/in/fernando-ezequiel-mancuso-54a2737/)
* **Email**: [fernando.mancuso@blockmaker.net](mailto:fernando.mancuso@blockmaker.net)
* **GitHub**: [@fermancuso-blockmaker](https://github.com/fermancuso-blockmaker)

---

> "The best way to understand how a computer works is to stop asking the
> operating system for permission and start giving it orders."

---

## 🏢 Backed by BlockMaker S.R.L.

**BlockVector** was engineered from scratch by the engineering team at
**BlockMaker S.R.L.**, led by **Fernando Ezequiel Mancuso** (Head of
Engineering).

At BlockMaker, we believe in deep tech, zero-dependency architectures, and
pushing the absolute limits of hardware efficiency. We are actively encouraging
the global engineering community to fork, benchmark, and contribute to this
project.
