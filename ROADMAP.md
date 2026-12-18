# Epic: BlockVector Bare-Metal Purge — Zero-Go Architecture (v2.0.0)

## 0. Implementation Status
Updated as each story lands. Every story below is proven by its T-numbers in
`tests/v2/run_v2_tests.sh` (all integration, syscall, and binary-audit tests run inside Docker).

| Story | Scope | Status |
|-------|-------|--------|
| 2.1 | Zero-libc `_start` bootstrap, `syscalls.inc` & Twelve-Factor `envp` (`boot_env.asm`) | ✅ Done |
| 2.2 | Deterministic dataset geometry guard & zero-copy `mmap` (`mmap_store.asm`) | ✅ Done |
| 2.3 | Plan 9 to pure NASM AVX2 kernel migration (`kernel_avx2.asm`) | ✅ Done |
| 2.4 | CPU-pinned `clone` worker pool, `futex` barrier & local Min-Heaps (`worker_pool.asm`) | ✅ Done |
| 2.5 | Multi-Reactor `SO_REUSEPORT` `epoll` loops, Fixed-Slot RX Cage & `/v1` L7 router (`epoll_loop.asm`, `route_api.asm`) | ✅ Done |
| 2.6 | Strict FSM `/search` JSON scanner & fused AVX2 `int8` quantizer (`handle_search.asm`) | ✅ Done |
| 2.7 | Zero-allocation Top-K JSON serializer & `clock_gettime` stamp (`format_search.asm`) | ✅ Done |
| 2.8 | La Roca PubSub metrics publisher, differentiated health probes & `SIGTERM` teardown (`pubsub_metrics.asm`, `signal_shutdown.asm`) | ✅ Done |
| 2.9 | Complete Go Purge, Test Fixture Generator & Single-Binary `FROM scratch` Packaging | ✅ Done |
| 2.10 | ARM64 (`aarch64` NEON + Linux ABI) instruction mirror (`src/arch/arm64/*.s`) | ⏳ Pending |
| 3.1 | Fixed-stride append-only WAL (`wal.asm`) & live CRUD (`POST /v1/vectors`, `DELETE /v1/vectors/{id}`) | ✅ Done |
| 3.2 | Deterministic `SIGKILL` crash recovery & fixed-stride CRC32 replay (`recovery.asm`) | ✅ Done |
| 3.3 | Online compaction, tombstone reclamation & hot snapshots (`compactor.asm`) | ✅ Done |
| 4.1 | Multi-core `SO_REUSEPORT` reactor scaling & explicit backpressure (`429` / `503`) (`backpressure.asm`) | ✅ Done |
| 4.2 | Slowloris & resource exhaustion guards (`SO_RCVTIMEO`, `SO_SNDTIMEO`, header/body caps, idle keep-alive) (`conn_watchdog.asm`) | ✅ Done |
| 4.3 | Differentiated health probes (`/v1/health/live`, `/v1/health/ready`) & full graceful drain on `SIGTERM`/`SIGINT` (`drain_engine.asm`) | ✅ Done |
| 4.4 | Zero-downtime configuration hot-reload via `SIGHUP` (`hot_reload.asm`) | ✅ Done |
| 5.1 | Lock-free RED counters, histogram & pluggable telemetry dispatcher (`none` \| `pubsub` JSON) (`red_counters.asm`, `pubsub_metrics.asm`) | ✅ Done |
| 5.2 | Zero-copy Concrete SHM telemetry producer (`"BVM2"` 64B slot, `OFFSET_DIRTY` & `PORT+1` wake-up) (`concrete_telemetry.asm`) | ✅ Done |
| 5.3 | W3C Trace Context (`traceparent`) parsing & propagation (`trace_ctx.asm`) | ✅ Done |
| 5.4 | Non-blocking structured JSON logger via lock-free ring buffer (`async_log.asm`) | ✅ Done |
| 6.1 | Formal OpenAPI 3.1 spec (`/v1/...`) & strict HTTP/1.1 semantics (`openapi/v1.yaml`, `http_semantics.asm`) | ✅ Done |
| 6.2 | Continuous fuzzing harness (HTTP/JSON FSM) & chaos / performance regression suite (`tests/v2/fuzz/`, `tests/v2/chaos_perf/`) | ✅ Done |
| 6.3 | Verifiable supply chain — reproducible builds, cryptographic signatures & breaking-change release notes (`scripts/release_sign.sh`) | ✅ Done |
| 7.1 | Deterministic shared-nothing sharding (`CRC32C(id) % N`) & partition ownership guard (`sharding.asm`) | ✅ Done |
| 7.2 | Concrete SHM zero-copy command & vector ingress scanner (`"BVC2"`, 1ms `timerfd` & chunked CRC32C) (`concrete_data_rx.asm`) | ✅ Done |
| 7.3 | Configurable per-shard Concrete SHM response mailbox, scatter-gather Top-K & multi-bit `OFFSET_DIRTY` wake-up (`concrete_data_tx.asm`) | ✅ Done |

**Landed evidence:** Story 2.1 proven by T2.1.1 (`tests/v2/test_elf_purity.sh`) and
T2.1.2 (`tests/v2/test_boot_env.sh`) via `make test-v2` / `make docker-test-v2`
(all green on host and inside Docker, alpine:3.20). Binary: static zero-libc
ELF, 11,496 bytes, no `PT_INTERP`, no `NEEDED` entries.

**Landed evidence:** Story 2.2 proven by T2.2.1 (`tests/v2/test_mmap_geometry.sh`)
and T2.2.2 (`tests/v2/test_mmap_boot.sh`): corrupt/empty/missing datasets exit
with code 2 and zero traced sockets; a 153.6MB dataset (100,000 x 1536) maps via
the exact openat -> fstat -> mmap -> close 4-syscall sequence in ~42-51us
(budget 200us), with the fd closed before serving traffic.

**Landed evidence:** Story 2.3 proven by T2.3.1 (`tests/v2/test_simd_parity.sh`,
harness `tests/v2/test_simd_parity.c` linked directly against `kernel_avx2.o`):
10,000 random/boundary 1536-d vectors plus a 32..4096 dimension sweep are
100.00% bit-exact against the scalar int32 reference, and the sentinel
trampoline (`tests/v2/guard_tramp.asm`) proves zero corruption of RBX/R12-R15
across every call. Boot-time hardware gate added: `verify_avx2` checks
CPUID leaf 1 (OSXSAVE + AVX), XGETBV XCR0[2:1] and leaf 7 EBX bit 5 (AVX2),
exiting with code 3 otherwise (no silent fallback).

**Landed evidence:** Story 2.4 proven by T2.4.1 (`tests/v2/test_worker_affinity.sh`):
`sched_getaffinity` detects W cores (capped 64), master + W-1 `clone()`
(CLONE_THREAD_FLAGS 0x10F00) threads pinned 1:1 to distinct cores, parked on
`futex(g_job_epoch)`; 5,000 queries spawn zero threads (clone census == W-1,
boot only) with nonvoluntary ctxt switches < 50/task. Scan path: LOCK XADD
chunk claiming (256 vectors), local min-heaps in 1024B-aligned worker_ctx
slots, PAUSE barrier + merge_worker_heaps heap-sort descending. Verified
against a known-answer dataset (top-5 = vectors {0,5} tied at 127^2*1536,
{1} at 127*64*1536); ~7ms per 153.6MB scan on 8 cores. Bench hook
BLOCKVECTOR_BENCH_QUERIES added as scaffolding until Story 2.5's HTTP plane.

**Landed evidence:** Story 2.5 proven by T2.5.1 (`tests/v2/test_tcp_cage.sh`)
and T2.5.2 (`tests/v2/test_reuseport_reactors.sh`): every thread is now a
reactor (own `SO_REUSEADDR`+`SO_REUSEPORT` socket bound before bind, private
`epoll_create1`, `TCP_NODELAY`); 8 sockets listen on the same port with zero
EADDRINUSE and 2,000 concurrent connections complete cleanly. The Fixed-Slot
RX Cage (256 x 64KB `.bss`, fd<<16) reassembles an 18KB fragmented request to
`200 OK`, rejects a 70KB payload with the static `400`, serves legacy
`/search` a static `404` and unsupported methods a `405`. Scan dispatch now
flows through the reactor loop's `g_job_epoch` poll (1ms worst-case latency)
replacing the futex park. Codebase restructured per the assembly-architect
methodology: 22 `.asm` modules <=150 lines, ABI sidecars + per-directory
`INDEX.md`, and standalone C unit tests for Pure modules (`topk_heap`,
`http_framing`, `kernel_avx2`) via `make unit-tests`.

**Landed evidence:** Story 2.6 proven by T2.6.1 (`tests/v2/test_json_fsm_fuzz.sh`,
harness `tests/v2/test_json_fsm_fuzz.py`) plus three new unit tests wired into
`make unit-tests` (`search_fsm_test.c`, `parse_float32_test.c`,
`quantize_avx2_test.c`): `handle_search` now gates every `POST /v1/search`
through a one-pass strict FSM (`search_fsm` -> `query_array_scan` ->
`parse_float32`/`parse_exponent` -> `json_util`): 4 valid payloads (compact,
pretty-printed, scientific `1.5e0`, negative exponent) return `200 OK` while
49 malformed cases (1535/1537 dims, swapped/duplicate/unknown keys, trailing
garbage, `top_k` 0/101/999/-5/5.5/"5", `NaN`/`Infinity`, `+1`, `.5`, `1.`,
broken exponents, hex, case variants, BOM, nested array) all return
`400 Bad Request` with the SIMD pool never woken and zero crashes across 2,000
concurrent connections. Floats are parsed digit-by-digit (18 significant-digit
cap, exponent range ±9 via the 64-byte aligned `pow10_f32` table in
`include/pow10.inc`), `max_abs` is tracked in a single pass, and the fused
AVX2 quantizer (`quantize_avx2`: `VMULPS` -> `VCVTPS2DQ` -> `VPACKSSDW` ->
`VPACKSSWB` + lane permutes) fills `g_query_i8` within ±1 LSB of
`round(v / max_abs * 127)`, saturating to [-127, +127] with a zero-vector
safe path when `max_abs == 0.0`. Handler chain split into 7 atomic modules
(<=150 lines each) with ABI sidecars and a per-directory `handlers/INDEX.md`.

**Landed evidence:** Story 2.7 proven by T2.7.1 (`tests/v2/test_api_contract.sh`,
harness `tests/v2/test_api_contract.py`) plus two new unit tests (`itoa_fast_test.c`,
`format_results_test.c`): `/v1/search` now returns the exact v1.0.0 JSON schema
(`{"results":[{"index":<u32>,"score":<i32>},...],"latency_ms":<int>.<2dec>,
"message":"Success"}`) built zero-allocation inside static .bss scratchpads
(`tx_body_buf` 8KB + `tx_hdr_buf` 256B) and flushed in ONE `sys_writev`
(iovec[2]) — headers and body never copied together. Latency = `CLOCK_MONOTONIC`
delta (raw syscall 228) converted to fixed-point hundredths of a millisecond via
verified magic reciprocals (`q = mulhi(n, ceil(2^64/d))`: /10000 exact to
n=2.2e15, /100 to 2.2e17, no `DIV`), printed as `X.XX` without float formatting.
Entry emitters are register-only (`util/itoa_fast.asm`: `u32_to_ascii` /
`i32_to_ascii`, magic-multiply by 10, no libc) with 200k-value fuzz parity vs
`snprintf`. Serializer chain split into atomic modules (`format_results.asm`
results prefix -> `format_search.asm` stamp/header/writev, <=150 lines each)
with ABI sidecars; strict `json.loads()` parse, exact `Content-Length`,
`application/json`, descending int32 scores, and clean buffer reuse across
consecutive requests all asserted (host + Docker).

---

**Landed evidence:** Story 2.8 proven by T2.8.1 (`tests/v2/test_health_pubsub_sigterm.sh`
+ `tests/v2/test_sigterm_health.py`) plus the `pubsub_frame_test.c` unit test:
lock-free RED counters (`g_metric_requests`, `g_metric_errors_400`,
`g_metric_search_ns_sum`, all on `alignb 64` cache lines) feed a metrics frame
published to the REAL La Roca PubSub broker over plain HTTP/1.1
(`POST /pub/metrics`, <= 4KiB per the broker's read buffer). The publisher is
an opt-in 4-state non-blocking socket machine (idle -> connecting -> connected
-> send; `BLOCKVECTOR_PUBSUB_ADDR` + `BLOCKVECTOR_METRICS_INTERVAL`), drops and
retries without ever stalling `/v1/search`. T2.8.1 (docker compose, real
broker at a fixed internal-network IP, no mocks per AGENTS.md): 1,000
`POST /v1/search` -> broker frame verified via `GET /sub/metrics/{seq}` as
`requests_total=1000,bad_requests_total=0,search_ns_sum=1918278778,
dataset_vectors=10240`; both probes return 200 while healthy; the address
space holds zero `[heap]` segments and stays byte-identical across the load
(no brk / no post-boot mmap); `SIGTERM`/`SIGINT` handlers (raw
`rt_sigaction` + mandatory `SA_RESTORER` trampoline) flip `g_shutdown_flag`,
reactors drain in-flight requests, `munmap` the dataset and `exit_group(0)`
in <= 9ms (< 50ms budget). New modules: `boot/signal_shutdown.asm`,
`boot/boot_env_telemetry.asm`, `boot/boot_env_interval.asm`,
`telemetry/metrics.asm`, `telemetry/pubsub_metrics.asm`,
`telemetry/pubsub_frame.asm`, `net/shutdown_ack.asm` — all <= 150 lines with
ABI sidecars; `util/itoa_fast.asm` gained `u64_to_ascii` (exactness verified
analytically + 200k fuzz).

**Landed evidence:** Story 2.9 proven by T2.9.1 (`tests/v2/test_scratch_image.sh`)
and T2.9.2 (`tests/v2/test_fixture_gen.py` via `tests/v2/test_fixture_gen.sh`):
the repository is **100% Go-free** (`git rm` of `lib/`, `pkg/` incl. the
Plan 9 `.s` kernels, `cmd/`, `go.mod`, `go.sum`; `find . -name "*.go"` is
empty), `make build` is the single production path (pure `nasm` + `ld -m
elf_x86_64 -nostdlib -s --build-id=none -z max-page-size=0x1000 -z
noseparate-code`, binary 12,840 bytes at the 2.9 milestone, zero `PT_INTERP`),
and the rewritten root `Dockerfile` ships a `FROM scratch` image of
**32,375 bytes** at that milestone (no byte budget is enforced). The audit
asserts its flattened filesystem contains exclusively `app/blockvector`:
verified live, the image boots and answers `/v1/health/live` with a
bind-mounted fixture. Synthetic generation moved
strictly to the test harness: `tests/v2/fixtures/gen_vectors.py`
(deterministic Mersenne Twister `randbytes` with `0x80 -> 0x7f` mapping,
int8 `[-127, +127]`, 1MB write chunks) — T2.9.2 asserts exact
`count x dims` byte size, seed determinism, seed divergence and zero `-128`
bytes; `make setup` now seeds `data/blockvector.bin` with it and
`deployments/docker-compose.yaml` drops the production `cli-generator`
container (the README's Go library / c-shared sections were replaced by the
v2 REST + PubSub consumption contract).

**Landed evidence:** Story 3.1 proven by T3.1.1 (`tests/v2/test_live_crud.py`
via `tests/v2/test_live_crud.sh`): a live boot (`BLOCKVECTOR_MAX_VECTORS=600`,
dims 1536) accepts 500 ordered upserts, one overwrite of id 42 and one delete
of id 99, yielding exactly `502 * 1568` WAL bytes; every frame is parsed in
pure Python and asserted field-by-field (opcode/flags/len/LSN/id/reserved)
with a bit-exact reflected CRC32C over `[+4..stride)`. Overwritten and
deleted slots disappear from `/v1/search` through the `BT` tombstone skip
(`scan_loop.asm`), malformed/wrong-dimension/missing-id bodies answer `400`
without appending a frame, unknown ids answer `404` and a read-only
deployment (`MAX_VECTORS` unset) answers `503`. `strace -f -e trace=brk`
confirms zero `sys_brk`. Supporting pure unit tests: `security_test.c`
(CRC32C), `parse_u64_test.c`, `id_index_test.c`, `vector_fsm_test.c`.

**Landed evidence:** Story 3.2 proven by T3.2.1 (`tests/v2/test_sigkill_recovery.py`
via `tests/v2/test_sigkill_recovery.sh`): the dataset file now carries a
64-byte CRC32C-signed header (`"BKVD"` magic, version 2, dimensions, snapshot
count, checkpoint SeqLSN, flags) plus persisted per-slot id and live-state
arrays. At boot `recover_storage_state` validates the header (torn/absent ones
are salvaged from the state bytes), rebuilds the id index and tombstone bitset
from those arrays (duplicate live ids keep the lowest slot), truncates a partial
tail frame, replays every CRC32C-verified frame with `SeqLSN > checkpoint`
(last-frame CRC failure = torn tail -> truncate + fdatasync; interior failure or
bad opcode -> exit code 4) and publishes `g_next_lsn` before raising
`g_recovery_complete`, which `/v1/health/ready` now gates on. T3.2.1 drives the
real binary: 2,000 upserts + 200 deletes, `SIGKILL`, then a 25-byte torn append
-> restart truncates to exactly `2,200 x 2,080` WAL bytes, every surviving
one-hot vector scores exactly `16,129` and none of the 200 deleted ids
reappears; a full-sized tail frame with one flipped bit is discarded (its
DELETE is correctly undone) and an interior flip aborts with exit code 4. New
modules `storage/recovery/{recovery,recovery_scan,recovery_replay,
recovery_rebuild,snapshot_hdr,snap_commit,wal_truncate}.asm` (all <= 150 lines
with ABI sidecars) and the pure `snapshot_hdr_test.c` in `make unit-tests`.

**Landed evidence:** Story 3.3 proven by T3.3.1 (`tests/v2/test_compaction.py`
via `tests/v2/test_compaction.sh`): `POST /v1/admin/compact` runs an online
compaction under a single-owner busy flag, a stop-the-world search gate
(`g_compact_gate` / `g_inflight_queries`: new searches back off, in-flight ones
drain) and the store spinlock: live payloads slide down over tombstones
(`compact_copy`), the snapshot header is re-signed (`snap_commit`, fdatasync),
and only then is the WAL truncated and the new scan bound published. Responses:
`200 {"status":"compacted","vectors":N,"reclaimed":R,"lsn":L}`, `409` while
another compaction owns the store, `503` on read-only deployments or a failed
header commit. `BLOCKVECTOR_COMPACT_THRESHOLD` (0..100, default 0 = off)
triggers the same path from the master reactor (`compact_tick`). T3.3.1: 300
upserts + 150 deletes -> compact reports `150/150/450`, WAL empty, header
CRC-verified, survivors exact and deleted ids invisible; post-snapshot churn +
`SIGKILL` -> restart replays only the 150 frames newer than the checkpoint with
exact scores; read-only compaction -> `503`; threshold 10% auto-compacts the
churn down to a 2-vector snapshot. New modules
`storage/compact/{compactor,compact_copy,compact_tick}.asm`,
`handlers/mutations/{handle_compact,format_compact}.asm` and
`boot/boot_env_compact.asm`.

**Landed evidence:** Story 4.1 proven by T4.1.1 (`tests/v2/test_backpressure.py`
via `tests/v2/test_backpressure.sh`): with `BLOCKVECTOR_MAX_CONNS=16`, 24 held
sockets yield exactly 16 admitted + 8 static `503` with `Retry-After: 1` and
every slot returns after close; with `BLOCKVECTOR_MAX_INFLIGHT=4`, a 12-way
concurrent `POST /v1/search` burst answers `429` with `Retry-After: 1` for the
excess (no hung socket, follow-up `200`); a full slab and a 1TB
`BLOCKVECTOR_MIN_FREE_BYTES` watermark both answer `503` on writes while reads
keep returning `200`. Admission is a `LOCK XADD` claim (`backpressure.asm`),
every client close funnels through `conn_release` (idempotent via conn_meta),
and the counters are cache-line isolated.

**Landed evidence:** Story 4.2 proven by T4.2.1
(`tests/v2/test_slowloris_guards.py` via `tests/v2/test_slowloris_guards.sh`):
50 sockets dripping a partial header are reaped with `408` after 1.24s with
`BLOCKVECTOR_HEADER_TIMEOUT_MS=1000` (250ms sweep), a 6KB header block answers
`431` immediately, a legitimate search stays `200` in ~1ms in parallel, a
dripping body answers `408` after the body deadline, and a bounded keep-alive
socket (response advertises `Connection: keep-alive`) is silently closed after
`BLOCKVECTOR_IDLE_TIMEOUT_MS`, returning every fd to the baseline. The 256 x
32B `conn_meta` table drives the `watchdog_sweep`; `SO_RCVTIMEO`/`SO_SNDTIMEO`
are applied on accept and the request reader enforces the 4KB header ceiling.

**Landed evidence:** Story 4.3 proven by T4.3.1 (`tests/v2/test_graceful_drain.py`
via `tests/v2/test_graceful_drain.sh`): 50 in-flight `POST /v1/vectors` with
partially-sent bodies accept `SIGTERM`, `/v1/health/ready` answers `503` while
`/v1/health/live` still answers `200`, new TCP connects are refused, all 50
writes complete with `201` + `Connection: close`, the process exits 0 within
the drain deadline, and the WAL holds 50 CRC32C-valid UPSERT frames that a
restart replays into a serving `/v1/search`. The signal handler only stores the
flag and writes the shared `eventfd2`; reactors cut their listener once,
finish BODY/WRITE traffic, and the last acker fdatasyncs WAL + dataset before
`exit_group(0)`.

**Landed evidence:** Story 4.4 proven by T4.4.1 (`tests/v2/test_hot_reload.py`
via `tests/v2/test_hot_reload.sh`): with `BLOCKVECTOR_CONFIG_FILE` pointing at
a runtime.env, `BLOCKVECTOR_MAX_CONNS=4` + `LOG_LEVEL=DEBUG` takes effect live
(the 5th connection answers `503`) while an existing keep-alive socket keeps
serving `200`; a second SIGHUP with `MAX_CONNS=9999` is rejected atomically and
the old limit 4 stays active; `/proc/<pid>/maps` is byte-identical across both
signals and no `[heap]` exists. SIGHUP only writes an eventfd; reactor 0 runs
the validate-then-commit transaction (`boot/reload/`), and boot-only keys
(dimensions, max vectors, port, filename) are ignored.

**Landed evidence:** Story 5.1 proven by T5.1.1 (`tests/v2/test_pubsub_red_metrics.py`
via `tests/v2/test_pubsub_red_metrics.sh`) plus three new unit tests wired into
`make unit-tests` (`red_percentile_test.c`, `format_metrics_json_test.c`,
`proc_stats_test.c`, updated `pubsub_frame_test.c`): `BLOCKVECTOR_TELEMETRY_MODE`
is a strict `none|pubsub|concrete` enum (default `none`; bad value exits 1) and
`none` is syscall-silent (strace: zero `connect()`, zero `/proc/self/*` and
`/dev/shm` access across 200 searches). `pubsub` mode publishes the RED JSON
contract to the REAL La Roca PubSub 2.0.0 broker (`POST /pub/bv.telemetry`,
16-char registry name, Slot v2 needs `ROCK_MSG_SIZE=1024`): after 1,000 valid +
50 malformed searches the broker frame parses as
`{"ts_ms":...,"node_id":7,"state":"online","requests_total":1050,
"errors_4xx":50,"errors_5xx":0,"p50_us":1048,"p95_us":2097,"p99_us":2097,
"rss_bytes":...,"open_fds":...,"active_conns":0,"inflight_queries":0,
"committed_lsn":...,"live_vectors":10240}` with `p50 <= p95 <= p99`; with the
broker unreachable 500 searches still answer `200` and the fd table stays flat.
New modules: `boot/boot_env_obs.asm`, `boot/boot_env_obs_id.asm`,
`telemetry/{red_counters,red_percentile,red_snapshot,proc_stats,
format_metrics_json,pubsub_socket}.asm` (all <= 150 lines with ABI sidecars).

**Landed evidence:** Story 5.2 proven by T5.2.1
(`tests/v2/test_concrete_telemetry.py` via `tests/v2/test_concrete_telemetry.sh`)
against the REAL concrete 2.0.0 sidecar in the compose stack (shared
`/dev/shm` volume, `CONCRETE_PORT=9090`): with `BLOCKVECTOR_TELEMETRY_MODE=
concrete`, block 7 and node 3, after 100 upserts + 500 searches the slot at
`7*64` reads `"BVM2"` with `node_id=3`, `state_flags&ONLINE`, `requests_total
>= 600`, monotonic `p50<=p95<=p99`, `committed_lsn > 0`, `live_vectors=100`;
bit 7 is set in `OFFSET_DIRTY` (`shm+8`), block 0 bytes `0..7`/`16..63` stay
untouched, and the 1-byte UDP wake-up arrives on `127.0.0.1:9091`. `SIGTERM`
flips the slot to `DRAINING (0x02)` from `drain_begin` (reactor 0) and the
process exits 0. Geometry guillotine (exit 5 before serving): block 0,
block 48 without opt-in, block 64 and a 3000-byte slab; block 48 with
`ALLOW_GRID_BLOCKS=1` boots and drains cleanly. New modules
`boot/boot_env_concrete.asm`, `boot/boot_env_concrete_block.asm`,
`telemetry/{concrete_init,concrete_socket,concrete_publish}.asm` (<= 150 lines
with ABI sidecars).

**Landed evidence:** Story 5.3 proven by T5.3.1
(`tests/v2/test_w3c_traceparent.py` via `tests/v2/test_w3c_traceparent.sh`):
`route_api` extracts or mints the per-fd context before dispatch
(`conn_trace`, 256 x 64B: trace id 32 ASCII, span id 16, flags 2, valid
byte). A valid `traceparent: 00-4bf92f...8736-00f067aa0ba902b7-01` is echoed
with the same trace id and a distinct non-zero 16-hex span; an uppercase
`TRACEPARENT:` name matches identically; missing, all-zero trace id and
uppercase-hex values synthesize a fresh `00-<32 hex>-<16 hex>-01` root
(never all-zero) instead of rejecting the request; a malformed search body
answers `400` whose static error response still carries the traceparent.
Span minting uses RDRAND when CPUID advertises it (RDTSC + LOCK XADD
fallback), and the response line is injected into `/v1/search` headers plus
every static response via `send_static` -> `trace_wrap_static`. New modules
`telemetry/{trace_ctx,trace_validate,trace_mint}.asm` and
`net/{http_trace,http_trace_wrap}.asm` (all <= 150 lines with ABI sidecars).

**Landed evidence:** Story 5.4 proven by T5.4.1
(`tests/v2/test_async_json_logs.py` via `tests/v2/test_async_json_logs.sh`):
the MPSC ring (1024 x 512B, producers `LOCK XADD`, single consumer on reactor
0, skip markers keep the read cursor moving) emits single-line JSON records
`{"ts_ns":...,"level":"INFO|DEBUG|WARN|ERROR","event":"..."}` with
`trace_id`/`span_id` in request scope - boot, search (trace echoed from a
`traceparent` request), `http_error` and the deterministic `drain` record all
parse via `json.loads()`. Live filtering: at INFO the DEBUG search record is
absent; after `SIGHUP` reloads `BLOCKVECTOR_LOG_LEVEL=DEBUG` it appears
without a restart. Blocked-pipe proof: with stderr on an unread pipe, 5,000
DEBUG searches complete in 0.8s, only 495 lines survive (ring overflow drops
the rest) and the process still exits 0 - reactors never block on
`sys_write`. This story also fixed a latent `shutdown_ack` off-by-one
(`acks == W` never entered the durability barrier) so the final flush,
`munmap` and `exit_group(0)` now actually run on the last reactor. New
modules `boot/boot_env_log_output.asm` and
`telemetry/{async_log,log_format,log_flush}.asm` (<= 150 lines with ABI
sidecars).

**Landed evidence:** Story 6.1 proven by T6.1.1
(`tests/v2/test_openapi_and_http.py` via `tests/v2/test_openapi_and_http.sh`):
`openapi/v1.yaml` validates as OpenAPI 3.1 with `openapi-spec-validator` (a
structural fallback runs when the package is absent) and documents every
`/v1` operation, error code and header. On the wire: a missing `Host:` or a
non-`HTTP/1.1` request line answers `400`; `GET /v1/search` answers `405`
with `Allow: POST`; `PUT /v1/vectors/7` answers `405` with
`Allow: POST, DELETE`; wrong verbs on `/v1/vectors` and `/v1/health/live`
answer `405` with `POST` and `GET`; unknown paths answer `404`; malformed
bodies answer `400`; read-only writes answer `503` with `Retry-After`. Every
`4xx`/`5xx` body is exactly
`{"error":{"code","message","trace_id"}}` with a 32-hex trace id and exact
`Content-Length`, and a `Connection: keep-alive` 404 is followed by a second
request on the same socket. New modules
`net/semantics/{http_validate,http_error,http_error_body,http_append_allow}.asm`,
`routers/{path_classify,route_fallback}.asm` (all <= 150 lines with ABI
sidecars).

**Landed evidence:** Story 6.2 proven by T6.2.1
(`tests/v2/test_fuzz_and_chaos_gate.sh`): `tests/v2/fuzz/fuzz_fsm_target.c`
links the real `http_framing`, `http_validate`, `path_classify`,
`trace_validate`, `search_fsm`, `query_array_scan`, `parse_float32`,
`parse_exponent`, `json_util`, `vector_fsm`, `quantize_avx2` and `parse_u64`
objects (no mocks) and feeds 100,000 mutated inputs from
`tests/v2/fuzz/corpus/` through them twice inside `mmap` buffers flush against
`PROT_NONE` guard pages (underflow and overflow layouts), with ASan/UBSan on
the host build. `tests/v2/chaos_perf/run_gate.py` then proves: a SIGKILL
during live upserts + compaction preserves every acknowledged vector through
WAL replay; 50% tombstone churn + online compaction under search load keeps
exact hits; RST storms and 1,000 mutated HTTP inputs leave the engine healthy;
and p50/p99, anonymous RSS and `sys_brk` are gated. Note: on this 4-core
consumer host the 100,000 x 1536 acceptance profile measures
~5.9ms p50 (memory-bandwidth bound, 153.6MB scanned per query) so the suite
runs the 10,000-vector CI profile (p50 ~1.2ms) while
`make test-chaos-perf` runs the full profile and reports the SLA.

**Landed evidence:** Story 6.3 proven by T6.3.1
(`tests/v2/test_supply_chain.sh`): two isolated NASM+ld builds of the same
commit are byte-identical (same SHA-256), and `scripts/release_sign.sh` emits
`blockvector-linux-amd64`, `SHA256SUMS`, a detached GPG signature plus the
public key, a CycloneDX 1.5 SBOM with zero runtime components and
`RELEASE_NOTES_v2.0.0.md`. `sha256sum -c` and `gpg --verify` both pass and the
public key verifies the signature in a fresh `GNUPGHOME`; the release ELF has
no `NEEDED`/`PT_INTERP` (its size is reported for visibility only).
`scripts/verify_reproducible.sh` also
attempts arm64 and reports it skipped until Story 2.10 lands.

**Landed evidence:** Story 7.1 proven by T7.1.1
(`tests/v2/test_sharding_guard.py` via `tests/v2/test_sharding_guard.sh`) plus
the `sharding_test.c` unit test wired into `make unit-tests`:
`compute_vector_shard` (RDI=id -> EAX) hashes the 8 little-endian id bytes with
hardware CRC32C (seed `0xFFFFFFFF`, final `NOT EAX`) and reduces modulo
`SHARD_COUNT`; with `SHARD_COUNT <= 1` it returns 0 without executing CRC or
`DIV`. `BLOCKVECTOR_SHARD_COUNT` (1..16, default 1) and
`BLOCKVECTOR_SHARD_ID` (0..count-1) are validated after the envp walk
(`boot_env_shard.asm`), exit 1 on any violation. HTTP `POST /v1/vectors` and
`DELETE /v1/vectors/{id}` answer `421 Misdirected Request` +
`X-Owner-Shard: <n>` + the Story 6.1 envelope (`MISDIRECTED_SHARD`) before
touching the WAL (`send_misdirected.asm` -> `http_error.asm` EF_SHARD row).
Recovery aborts with exit 4 when a replayed WAL frame or a live snapshot slot
belongs to a foreign shard. T7.1.1: two live shards (`SHARD_COUNT=2`), 200
owned upserts, 50 misdirected upserts + 10 misdirected deletes all `421` with
the exact owner header and unchanged WAL sizes; each WAL holds strictly its
CRC32C-owned subset with zero overlap (sum = 200); `SHARD_ID=2` exits 1 and
replaying shard 0's state under `SHARD_ID=1` exits 4. The unit test checks
10,000 sequential ids x {2,3,4,7,16} shards bit-exact against a C CRC32C
reference plus ~25% distribution per shard on 4 shards.

**Landed evidence:** Story 7.2 proven by T7.2.1
(`tests/v2/test_concrete_data_rx.py` via `tests/v2/test_concrete_data_rx.sh`):
with `BLOCKVECTOR_CONCRETE_DATA_ENABLED=1`, reactor 0 arms a 1ms `timerfd`
(283/286) and the tick scans the 64-byte `"BVC2"` command block through a
stabilized AVX2 double read (`LFENCE`), validates magic/`req_id`/CRC32C and the
exact chunk geometry, rejects `-128` lanes with an AVX2 `VPCMPEQB` scan,
verifies the chunk CRC32C against `PAYLOAD_BLOCKS*64` of raw int8 payload, and
stages up to 4096 assembled bytes before dispatching to the same
`store_upsert`/`store_delete`/`scan_topk` used by HTTP. Out-of-order UDP mesh
replication heals automatically: a CRC mismatch keeps the request pending for
up to 50 ticks (50ms) instead of consuming `req_id`. The boot guillotine
(`concrete_geom.asm`) reserves Block 0's dirty bitmap, the BVM2 telemetry
block, CMD, payload and the whole per-shard response region in one 64-bit
mask: any overlap or ceiling breach (47 default, 63 with
`ALLOW_GRID_BLOCKS=1`) exits 5. T7.2.1: overlapping/out-of-range configs exit
5 while the Grid opt-in boots; 100 single-chunk 1536d upserts, 10 deletes, an
absent-id delete (NOT_FOUND), a 2-chunk 3072d upsert (CHUNK_ACK then OK), a
delayed-payload command completed 8ms late, and a `-128` / `top_k=0`
rejection all verified against the mailbox, `POST /v1/search` (exact 16129
score) and a field-by-field WAL audit (101 upserts, 10 deletes, zero frame for
the rejected vector). The command round trip measures p50 ~5ms on this
4-core consumer host (1ms tick granularity + per-frame `fdatasync`) and
`/proc/<pid>/maps` holds no `[heap]` segment after the whole ingestion.

**Landed evidence:** Story 7.3 proven by T7.3.1
(`tests/v2/test_concrete_resp_mailbox.py`) and T7.3.2
(`tests/v2/test_concrete_sharded_e2e.py`, both via their `.sh` drivers): each
shard owns `RESP_BASE + shard * RESP_BLOCKS` and publishes a
self-validating 16-byte-aligned frame `{crc32, status, shard, hits, op,
req_id}` followed by 16-byte hit entries `{vector_id, score, reserved}` sorted
strictly descending, capacity `MAX_SHM_TOPK = RESP_BLOCKS*4 - 1`. Commit is
anti-torn: payload `[+4..end)` -> `SFENCE` -> CRC at `[+0]` -> `SFENCE` ->
one `LOCK OR` of `((1 << RESP_BLOCKS) - 1) << start` into `OFFSET_DIRTY` ->
1-byte `MSG_DONTWAIT` UDP wake-up to `CONCRETE_PORT+1`. T7.3.1: for
`RESP_BLOCKS` 1/3/4, `top_k == MAX` passes (hits == top_k, descending) and
`MAX+1` answers `status=2`, the dirty mask is exactly the multi-bit range, the
mailbox CRC validates over all `RESP_BLOCKS*64` bytes and the UDP probe sees
the wake-up. T7.3.2: 3 shards share one slab, 600 random int8 vectors are
ingested with AUTO routing and 30 deleted; per-shard WALs are disjoint and
hash-owned, the summed live count is 570, deleted ids never appear, and 50
scatter-gather searches (`target_shard=0xFF`, merged blocks 27..35) match the
exact int32 dot-product ground truth. Both tests also exercised a latent
`scan_loop` defect: the in-flight index lived in `R9`, which `heap_offer`
clobbers, so any heap swap silently truncated the scan; the index now lives
in callee-saved `RBP` and full Top-K sets are returned.

---

## 1. Feature Description (High-Level Design)
BlockVector v1.0.0 proved sub-7ms Top-K search latency using hand-written SIMD kernels, but relied on Go as a wrapper for HTTP routing, JSON parsing, `mmap` orchestration, goroutine scheduling, and C-shared FFI (`cgo`). This hybrid wrapper introduces an ~10MB binary footprint, Garbage Collector background threads, M:N scheduler tail-latency jitter, and generic reflection-based JSON parsing.

The goal of **v2.0.0** is to purge Go completely from the repository, unifying BlockVector with the rest of the BlockMaker bare-metal suite: **100% pure Assembly (`NASM` for x86_64, `GAS` for ARM64), zero `libc`, zero heap, and a static ELF footprint under 20KB**, while preserving 100% backwards compatibility with the v1.0.0 REST API, Twelve-Factor environment variables, Prometheus observability,

## 2. High-Level Architecture
The v2.0.0 engine is organized into three deterministic planes inside a single static ELF binary:

1. **Ingress & Validation Plane ("The Vector Cage"):** A single non-blocking `epoll` event loop accepts TCP connections into fixed-size `.bss` RX slots (64KB ceiling). An L7 register-mask router dispatches `POST /search`, `GET /metrics`, and `GET /ready`. Incoming JSON is never tokenized into an AST; a rigid Finite State Machine (FSM) validates the exact byte contract (`{"query":[...],"top_k":K}`) in a single linear pass, immediately rejecting malformed, oversized, or out-of-order payloads with a static `400 Bad Request` from `.rodata`.
2. **Compute & Dispatch Plane (Pinned SIMD Pool):** At startup (`_start`), the engine queries physical core topology via `sched_getaffinity` and spawns $N-1$ persistent OS threads via `clone`, pinning each worker to a dedicated hardware core (`sched_setaffinity`). Workers sleep on a shared `futex` word. Upon valid query quantization, the master wakes all workers (`FUTEX_WAKE`), and threads claim contiguous vector chunks lock-free via `LOCK XADD`, maintaining cache-line-padded local Min-Heaps before a final register-level reduction.
3. **Storage Plane:** The vector dataset (`blockvector.bin`) is validated at boot via raw `openat` and `fstat` (enforcing strict `st_size % dimensions == 0` geometry) and mapped read-only into virtual address space via `sys_mmap` (`PROT_READ`, `MAP_PRIVATE | MAP_POPULATE`). The file descriptor is closed immediately after mapping, yielding constant ~70µs startup latency with zero heap copies.

**Architectural Constraints:**
- Zero dynamic memory allocations: `sys_brk` is never invoked; `sys_mmap` is permitted exclusively once at boot for the vector dataset.
- All SIMD buffers, worker stacks, and local Min-Heaps in `.bss` must be aligned to 64-byte cache-line boundaries (`alignb 64`) to prevent AVX2 alignment faults and L1 false sharing.
- Any single byte deviating from the expected endpoint grammar must short-circuit to `HTTP 400 Bad Request` in $O(1)$ instructions without unwinding frames.

---

## 3. User Stories / Engineering Tasks (DoR Compliant)

For a story to meet the **Definition of Ready (DoR)** in BlockVector, it must specify the exact protocol/memory layer touched, static `.bss`/`.rodata` constraints, register preservation rules, and which Assembly files are created or modified.

---

### Story 2.1: Zero-Libc Bootstrap, Syscall Macros & Twelve-Factor `envp` (`boot_env.asm`)

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** None (Foundational).

#### 📝 Description
**As a** Platform Operator deploying BlockVector in Docker or Kubernetes,  
**I want** the pure Assembly binary to parse `BLOCKVECTOR_PORT`, `BLOCKVECTOR_FILENAME`, `BLOCKVECTOR_DIMENSIONS`, and `BLOCKVECTOR_LOG_LEVEL` directly from the Linux initial process stack at `_start`,  
**So that** the engine preserves Twelve-Factor configuration compatibility with v1.0.0 without linking `libc` (`getenv`).

#### 🧠 Technical Context & Constraints
When the Linux kernel loads a static ELF binary via `execve`, `RSP` points directly to `argc`, followed by the `argv` pointer array, a `NULL` qword, and the `envp` pointer array terminated by `NULL`. `boot_env.asm` walks `envp` linearly, matching variable prefixes via 64-bit register masks and converting numeric values (`PORT`, `DIMENSIONS`) via an inline strict `atoi` routine into global configuration slots in `.data`, falling back to defaults (`:8080`, `blockvector.bin`, `1536`, `INFO`) if omitted.

#### ✅ Acceptance Criteria
1. **Macro Foundation (`src/include/syscalls.inc`)**
   - **Given** the NASM build environment,
   - **When** assembling any module,
   - **Then** zero-cost macros must be defined for `DO_SYS_READ (0)`, `DO_SYS_WRITE (1)`, `DO_SYS_CLOSE (3)`, `DO_SYS_FSTAT (5)`, `DO_SYS_MMAP (9)`, `DO_SYS_SOCKET (41)`, `DO_SYS_CLONE (56)`, `DO_SYS_EXIT_GROUP (231)`, `DO_SYS_OPENAT (257)`, and `DO_SYS_FUTEX (202)`.
2. **Initial Stack Traversal (`src/boot/boot_env.asm`)**
   - **Given** process entry at `_start` with `RSP` aligned by the kernel,
   - **When** traversing past `argc` and `argv` to `envp`,
   - **Then** the scanner must match `BLOCKVEC` (`0x4345564B434F4C42`) before comparing the specific suffix (`TOR_PORT=`, `TOR_DIMENSIONS=`, `TOR_FILENAME=`, `TOR_LOG_LEVEL=`).
   - **And** if `BLOCKVECTOR_DIMENSIONS` is non-numeric, zero, exceeds `MAX_DIMENSIONS (4096)`, or is not a multiple of 32 (AVX2 lane width), the binary must write an error string from `.rodata` to `STDERR (fd 2)` and invoke `DO_SYS_EXIT_GROUP` with code `1`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/include/syscalls.inc`, `src/include/config.inc`, `src/boot/entry.asm`, `src/boot/boot_env.asm`.
- **Register Guard:** Preserve initial `RSP` in `RBP` before stack manipulation; clear `RBP` (`XOR RBP, RBP`) prior to entering the main loop per SysV ABI deepest-frame convention.
- **Port Endianness:** Convert the parsed 16-bit TCP port immediately with `ROL AX, 8` (`htons`) and store in `cfg_port_net` for direct `sockaddr_in` binding.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.1.1 - Static Zero-Libc ELF Audit (`tests/v2/test_elf_purity.sh`)**
- **Action:** Inspect `./bin/blockvector` with `ldd` and `readelf -d`.
- **Assert:** `ldd` outputs `not a dynamic executable`; zero `NEEDED` shared libraries exist.

**T2.1.2 - Environment Override & Invalid Dimension Guard (`tests/v2/test_boot_env.sh`)**
- **Action:** Run `BLOCKVECTOR_DIMENSIONS=1500 ./bin/blockvector` (not divisible by 32), then run with valid `BLOCKVECTOR_DIMENSIONS=1536` and `BLOCKVECTOR_PORT=:9090`.
- **Assert:** Invalid dimension exits immediately with status `1`; valid configuration binds TCP `:9090`.

---

### Story 2.2: Deterministic Dataset Geometry Guard & Zero-Copy `mmap` (`mmap_store.asm`)

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 3 Story Points  
**Dependencies:** Story 2.1 (`boot_env.asm`, `syscalls.inc`).

#### 📝 Description
**As a** Search Engine Core,  
**I want** to validate and map `blockvector.bin` directly into virtual address space via raw `openat`, `fstat`, and `mmap` syscalls at boot,  
**So that** startup latency remains ~70µs regardless of dataset size and corrupt/misaligned dataset files are rejected before serving traffic.

#### 🧠 Technical Context & Constraints
The binary file contains contiguous `int8` vectors (`N * cfg_dimensions` bytes). `mmap_store.asm` opens the path resolved in Story 2.1, queries `struct stat` (`st_size` at offset `+48` on x86_64 Linux), verifies exact divisibility by `cfg_dimensions`, computes `dataset_vector_count`, and maps the file read-only into virtual memory.

#### ✅ Acceptance Criteria
1. **Strict File Geometry Check**
   - **Given** `cfg_filename_ptr` and `cfg_dimensions`,
   - **When** `DO_SYS_OPENAT` and `DO_SYS_FSTAT` succeed,
   - **Then** the engine must divide `st_size` (`RAX`) by `cfg_dimensions` (`RDX:RAX / RCX`).
   - **And** if `st_size == 0` or remainder `RDX != 0`, it must log a static geometry fault message and exit with status `2`.
2. **Zero-Copy Read-Only Mapping**
   - **Given** a validated byte length,
   - **When** invoking `DO_SYS_MMAP` (`addr=0`, `prot=PROT_READ (1)`, `flags=MAP_PRIVATE (2)`, `offset=0`),
   - **Then** the returned virtual pointer (`RAX > 0` and `RAX < -4095` unsigned check) must be stored in `g_dataset_ptr` alongside `g_vector_count`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/storage/mmap_store.asm`.
- **Stat Buffer:** Reserve `stat_buf resb 144` in `.bss` (`st_size` is qword at `stat_buf + 48`).
- **Syscall Registers:** Remember `sys_mmap` uses `R10` (not `RCX`) for `flags`, `R8` for `fd`, and `R9` for `offset`. Close `fd` via `DO_SYS_CLOSE` right after `mmap` succeeds to keep the FD table clean.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.2.1 - Corrupt Geometry Rejection (`tests/v2/test_mmap_geometry.sh`)**
- **Action:** Create a 1,537-byte dummy file with `BLOCKVECTOR_DIMENSIONS=1536` and boot the binary.
- **Assert:** Process terminates in <1ms with exit code `2` and zero open sockets.

**T2.2.2 - Instant-On Mapping Verification (`tests/v2/test_mmap_boot.sh`)**
- **Action:** Generate a 153.6MB (`100,000 × 1536`) file and trace startup via `strace -T -e openat,fstat,mmap,close`.
- **Assert:** Exact 4-syscall sequence completes in <200µs; `fd` is closed prior to entering `epoll_wait`.

---

### Story 2.3: Pure NASM AVX2 Kernel Migration & Hardware Gate (`kernel_avx2.asm`)

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.1.

#### 📝 Description
**As a** Bare-Metal Search Engine Core,  
**I want** the `int8` dot-product SIMD kernel migrated from Go Plan 9 syntax to pure static NASM (`x86_64`), gated by an explicit boot-time `CPUID` check,  
**So that** the standalone ELF server executes a hardware-saturated, zero-overhead loop with no Go assembler prologues, no `-fPIC`/PLT indirection, and deterministic register usage.

#### 🧠 Technical Context & Constraints
Go's assembler uses proprietary register names, stack-split prologues, and non-standard calling conventions. Moving to pure static NASM (`kernel_avx2.asm`) eliminates all runtime glue and allows a tight internal register contract (`RDI=query_ptr`, `RSI=candidate_ptr`, `RDX=dimensions`) tailored directly to `worker_pool.asm`. Support is verified once at boot via `CPUID` (`EAX=7, ECX=0` -> `EBX` bit 5 for AVX2). Using dual accumulators (`YMM0`, `YMM1`) unrolled 2x (64 bytes/iteration) hides `VPMADDWD` port latency on modern Intel/AMD pipelines.

#### ✅ Acceptance Criteria
1. **Hardware Capability Gate (`src/simd/cpuid_guard.asm`)**
  - **Given** binary startup on x86_64,
  - **When** executing `CPUID` (`EAX=1` for `OSXSAVE`/`AVX` + `XGETBV`, and `EAX=7, ECX=0` for `AVX2`),
  - **Then** if AVX2 is unsupported by CPU or OS, the engine must write a static fatal hardware incompatibility message from `.rodata` to `STDERR` and exit with status `3` (no silent slow fallback).
2. **32-Way `int8` Dot-Product Routine (`dot_int8_avx2`)**
  - **Given** `RDI` (`*int8` query), `RSI` (`*int8` vector), and `RDX` (`uint64` dimensions, multiple of 32),
  - **When** `dot_int8_avx2` executes,
  - **Then** it must sign-extend `int8` lanes via `VPMOVSXBW`, multiply-add pairwise via `VPMADDWD`, accumulate `int32` lanes via `VPADDD`, perform horizontal reduction to `EAX` (`int32`), and execute `VZEROUPPER` before `RET`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/simd/cpuid_guard.asm`, `src/simd/kernel_avx2.asm`.
- **Static Non-PIC Assembly:** Assemble strictly for static linking (`nasm -f elf64`) with zero GOT/PLT indirection.
- **Register Guard:** `dot_int8_avx2` must only clobber volatile registers (`RAX`, `RCX`, `R8`–`R11`, `YMM0`–`YMM7`) so callers in `worker_pool.asm` can keep loop counters and heap pointers in `RBX`, `R12`–`R15` without stack spills.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.3.1 - Mathematical Parity & Saturation Bounds (`tests/v2/test_simd_parity.c`)**
- **Action:** Compile a minimal test harness linked directly against `kernel_avx2.o` and compare 10,000 random and boundary (`-127`, `+127`, `0`) 1536-d vectors against a reference scalar `int32` dot-product implementation.
- **Assert:** 100.00% exact bit-for-bit integer score match across all 10,000 vectors with zero register corruption in callee-saved registers (`RBX`, `R12`–`R15`).

---

### Story 2.4: CPU-Pinned `clone` Worker Pool, `futex` Barrier & Local Min-Heaps (`worker_pool.asm`)

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Story 2.2, Story 2.3.

#### 📝 Description
**As a** Low-Latency Search Engine,  
**I want** persistent OS threads pinned 1:1 to physical CPU cores synchronized via `futex` and lock-free atomic chunking (`LOCK XADD`),  
**So that** multi-core vector scans execute with zero thread-spawn overhead, zero mutex contention, and zero L1 cache false sharing.

#### 🧠 Technical Context & Constraints
At startup, `sched_getaffinity` counts available hardware threads ($W$, capped at `MAX_WORKERS = 64`). The master spawns $W-1$ threads using `sys_clone` (`CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD = 0x00010F00`), assigning each a static 16KB stack in `.bss` and pinning core affinity via `sched_setaffinity`. Each worker owns an isolated 1024-byte aligned slot in `.bss` holding its local Min-Heap (`{score: int32, index: uint32} × MAX_TOPK=100`, padded to 64-byte cache lines).

#### ✅ Acceptance Criteria
1. **Zero-Allocation Thread Pool Boot**
   - **Given** $W$ detected cores at startup,
   - **When** `init_worker_pool` runs,
   - **Then** $W-1$ worker threads must park on `DO_SYS_FUTEX` (`FUTEX_WAIT_PRIVATE = 128`) watching `g_job_epoch`.
2. **Lock-Free Stride Claiming & Local Min-Heap**
   - **Given** a new query increments `g_job_epoch`, resets `g_next_vec_idx = 0`, and fires `FUTEX_WAKE_PRIVATE (129)` for `INT32_MAX` waiters,
   - **When** workers (plus the master thread) enter the scan loop,
   - **Then** each thread must atomically fetch-and-increment `g_next_vec_idx` by `CHUNK_SIZE (256)` via `LOCK XADD [rel g_next_vec_idx], RAX`.
   - **And** maintain a binary Min-Heap of capacity `g_query_topk` in its private cache-aligned `.bss` slot, updating the root only when `dot_score > heap[0].score`.
3. **Completion Barrier & Final Merge**
   - **Given** all chunks reach `g_vector_count`,
   - **When** each worker atomically decrements `g_active_workers` (`LOCK DEC`),
   - **Then** the last worker wakes the master (or master spins briefly with `PAUSE`), and `merge_worker_heaps` reduces all $W$ local heaps + final heap-sort descending in $O(W \cdot K \log K)$.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/engine/worker_pool.asm`, `src/engine/topk_heap.asm`.
- **False-Sharing Guard:** Each `worker_ctx` struct in `.bss` MUST be `1024` bytes (`16 × 64B` cache lines) so worker $i$ writing its Min-Heap never invalidates L1d lines of worker $i+1$.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.4.1 - Thread Pinning & Zero-Migration Check (`tests/v2/test_worker_affinity.sh`)**
- **Action:** Boot engine on a multi-core container and inspect `/proc/<pid>/task/*/status` (`Cpus_allowed_list` and `nonvoluntary_ctxt_switches`).
- **Assert:** Exact $W$ tasks exist; each task is pinned to a distinct core; zero new threads are spawned across 5,000 queries.

---

### Story 2.5: Multi-Reactor `SO_REUSEPORT` `epoll` Loops, Fixed-Slot RX Cage & `/v1` L7 Router (`epoll_loop.asm`, `route_api.asm`)

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Story 2.1.

#### 📝 Description
**As an** HTTP Microservice Client,  
**I want** BlockVector to handle high-concurrency TCP connections across independent per-core `SO_REUSEPORT` `epoll` reactor loops and route `/v1/...` endpoints (`POST /v1/search`, `GET /v1/health/live`, `GET /v1/health/ready`) via 64-bit register masks,  
**So that** accept-layer contention is eliminated under multi-core load, HTTP framing adds sub-microsecond overhead, and oversized payloads hit a hard memory geometry wall.

#### 🧠 Technical Context & Constraints
Each reactor thread binds its own non-blocking listening socket (`SOCK_STREAM | SOCK_NONBLOCK`) with `SO_REUSEADDR (2)`, `SO_REUSEPORT (15)`, and `TCP_NODELAY (1)`, running an isolated `epoll_wait` loop so the Linux kernel distributes incoming TCP connections directly across cores with zero shared accept-lock. Because a 1536-float JSON array averages ~14KB–24KB (often split across TCP segments/`MTU` frames), each active connection FD (`fd < MAX_CONNS = 256`) maps $O(1)$ (`fd * 65536`) to a static 64KB RX slot in `.bss` (`conn_rx_cage`) plus a `conn_rx_len` cursor, accumulating `sys_read` chunks until `Content-Length` is satisfied or the 64KB cage ceiling is breached (`413 Content Too Large` / `400 Bad Request`).

#### ✅ Acceptance Criteria
1. **Multi-Core `SO_REUSEPORT` Reactor Binding (`src/net/epoll_loop.asm`)**
  - **Given** $R$ configured reactor threads pinned to physical cores,
  - **When** each reactor initializes its listening socket,
  - **Then** it must invoke `setsockopt` with `SOL_SOCKET (1)` / `SO_REUSEPORT (15)` before `bind` and `listen`, and create its own private `epoll_create1` instance.
2. **Fixed-Slot TCP Reassembly ("The Cage")**
  - **Given** an `EPOLLIN` event on client `fd`,
  - **When** reading bytes into `conn_rx_cage + (fd << 16) + conn_rx_len[fd]`,
  - **Then** if `fd >= MAX_CONNS` or total bytes exceed `65536`, the server must immediately write static `HTTP/1.1 400 Bad Request` and close `fd`.
  - **And** if `\r\n\r\n` (`0x0A0D0A0D`) is found, it must verify `rx_body_bytes >= parsed_content_length` before dispatching to `route_api` (re-arming `EPOLLIN` if partial).
3. **64-Bit L1 `/v1` Route Interception (`src/routers/route_api.asm`)**
  - **Given** a complete HTTP request in the connection's RX slot,
  - **When** evaluating the first 8 bytes in `RAX` and next 8 bytes in `RDX`,
  - **Then** `0x31762F2054534F50` (`POST /v1`) + `0x206863726165732F` (`/search `) jumps to `handle_search`;
  - **And** `0x2F31762F20544547` (`GET /v1/`) + `0x6C2F68746C616568` (`health/l`) + `0x20657669` (`ive `) jumps to `handle_live`;
  - **And** `0x2F31762F20544547` (`GET /v1/`) + `0x722F68746C616568` (`health/r`) + `0x79646165` (`eady`) + `0x20` (` `) jumps to `handle_ready`;
  - **And** the router table remains extensible for Epic 3 (`/v1/vectors`), while any unmatched byte sequence jumps unconditionally to `send_404_or_400`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/net/epoll_loop.asm`, `src/routers/route_api.asm`.
- **Socket Options (`setsockopt` syscall `54`):** `SOL_SOCKET=1`, `SO_REUSEADDR=2`, `SO_REUSEPORT=15`; `IPPROTO_TCP=6`, `TCP_NODELAY=1`.
- **Static HTTP Errors:** Pre-assemble exact `400 Bad Request`, `404 Not Found`, and `405 Method Not Allowed` blocks with `Connection: close` in `.rodata`.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.5.1 - Fragmented TCP Payload & Oversized Cage Rejection (`tests/v2/test_tcp_cage.py`)**
- **Action:** Send a valid 18KB `POST /v1/search` JSON split across 10 separate `socket.send()` calls with 1ms delays; then send a 70KB payload; then hit legacy `POST /search`.
- **Assert:** Fragmented valid `/v1/search` returns `200 OK`; 70KB payload is deterministically rejected with `400`; legacy `/search` returns `404` without crashing or leaking FDs.

**T2.5.2 - Multi-Reactor `SO_REUSEPORT` Distribution (`tests/v2/test_reuseport_reactors.sh`)**
- **Action:** Boot on a multi-core container, inspect `ss -lntp` for multiple sockets bound to the same port, and fire 2,000 concurrent connections.
- **Assert:** Multiple independent `epoll` reactor sockets listen on `cfg_port_net`; zero `EADDRINUSE` errors; all 2,000 connections complete cleanly.

---

### Story 2.6: Strict FSM `/search` JSON Scanner & Fused AVX2 Quantizer (`handle_search.asm`)

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Story 2.4, Story 2.5.

#### 📝 Description
**As an** AI/RAG Pipeline calling `POST /search`,  
**I want** the engine to validate `{"query": [...], "top_k": K}`, parse `float32` values, track `max_abs`, and quantize to `int8` in registers without a generic JSON parser,  
**So that** ingestion + quantization completes in microseconds and any malformed JSON immediately triggers `400 Bad Request`.

#### 🧠 Technical Context & Constraints
No tokenization trees, no backtracking, no `strtof`. `handle_search.asm` runs a deterministic state machine over the HTTP body pointer (`RSI` to `RDX` end):
1. Skip ASCII whitespace (`0x20`, `0x09`, `0x0A`, `0x0D`) -> require `{` (`0x7B`).
2. Skip whitespace -> match 8-byte mask `"query":` (`0x3A22797265757122`).
3. Skip whitespace -> require `[` (`0x5B`).
4. Execute an exact `cfg_dimensions` counted loop parsing optional `-`, integer digits, `.` fraction digits (and optional `e`/`E` exponent) into `XMM0` (`float32`), storing into `alignb 32 g_query_f32` while updating `XMM7 = max(XMM7, abs(XMM0))` (`VANDPS` sign-mask + `VMAXSS`) on the fly, requiring `,` between items and `]` after item `D-1`.
5. Skip whitespace -> require `,` -> skip whitespace -> match 8-byte mask `"top_k":` (`0x3A226B5F706F7422`).
6. Parse unsigned integer `1 <= K <= 100` -> skip whitespace -> require `}` (`0x7D`) -> verify only trailing whitespace remains until body end.
7. Broadcast `127.0 / max_abs` across `YMM6` (handling `max_abs == 0.0` safely as zero vector) and quantize `g_query_f32` -> `g_query_i8` in `cfg_dimensions / 32` AVX2 iterations (`VMULPS` -> `VCVTPS2DQ` -> `VPACKSSDW` -> `VPACKSSWB` + lane permute).

#### ✅ Acceptance Criteria
1. **Zero-Tolerance Grammar Enforcement**
   - **Given** any payload missing `"query":`, missing `"top_k":`, having `D-1` or `D+1` floats, containing `NaN`/`Inf`/alphabetic garbage, `top_k == 0`, `top_k > 100`, or extra unknown JSON fields,
   - **When** scanned by `parse_and_quantize_search`,
   - **Then** execution must branch immediately to `.bad_request` (`HTTP/1.1 400 Bad Request`), never waking the SIMD worker pool.
2. **Single-Pass `max_abs` & AVX2 Quantization Accuracy**
   - **Given** a valid `float32[D]` JSON array (both compact and multi-line pretty-printed),
   - **When** converted to `g_query_i8`,
   - **Then** every quantized element must lie within `[-127, +127]` within `±1` LSB of `round(val / max_abs * 127.0)`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/handlers/handle_search.asm`, `src/simd/quantize_avx2.asm`.
- **Power-of-10 Lookup Table:** Store a 64-byte aligned `pow10_f32` table (`1e-9` .. `1e+9`) in `.rodata` so decimal mantissa scaling takes a single `VMULSS` with zero division loops.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.6.1 - Adversarial Fuzz & Grammar Matrix (`tests/v2/test_json_fsm_fuzz.py`)**
- **Action:** Fire 50 malformed payloads (1535 dims, 1537 dims, swapped keys, duplicate keys, trailing garbage, `top_k: 0`, `top_k: 999`, `"query": "abc"`, truncated brackets, scientific notation `-1.25e-3`).
- **Assert:** Scientific notation and pretty-printed valid JSON return `200 OK`; all 49 invalid cases return `400 Bad Request` with 0 crashes.

---

### Story 2.7: Zero-Allocation Top-K JSON Serializer & Latency Stamp (`format_search.asm`)

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.4, Story 2.6.

#### 📝 Description
**As a** RAG Client consuming BlockVector responses,  
**I want** `/search` to return the exact v1.0.0 JSON schema (`{"results":[{"index":...,"score":...}],"latency_ms":...,"message":"Success"}`) with hardware-measured latency,  
**So that** upgrading from v1.0.0 to v2.0.0 is a 100% transparent drop-in replacement.

#### 🧠 Technical Context & Constraints
Upon entry to `handle_search`, capture start nanoseconds via `clock_gettime(CLOCK_MONOTONIC)` (resolved in user-space via the Linux `vDSO` page or raw syscall 228). After `merge_worker_heaps` finishes, serialize the sorted `top_k` entries directly into a static 8KB `.bss` TX scratchpad (`tx_body_buf`) using register-only `u32_to_ascii` and `i32_to_ascii` routines, compute exact `Content-Length`, write HTTP headers into `tx_hdr_buf`, and flush both buffers in a single `sys_writev` (syscall 20) call.

#### ✅ Acceptance Criteria
1. **Schema & Header Fidelity**
   - **Given** $K$ merged `{index, score}` results and elapsed nanoseconds $\Delta t$,
   - **When** `format_search_response` builds the output,
   - **Then** the JSON body must match `{"results":[{"index":<u32>,"score":<i32>},...],"latency_ms":<int>.<2dec>,"message":"Success"}` with exact `Content-Length` header and `Content-Type: application/json`.
2. **Single-Syscall Vectored Flush**
   - **Given** populated `tx_hdr_buf` and `tx_body_buf`,
   - **When** transmitting over the client socket,
   - **Then** `DO_SYS_WRITEV` (`iovec[2]`) must transmit headers and body atomically without copying the JSON body to prepend headers.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/handlers/format_search.asm`, `src/util/itoa_fast.asm`.
- **Fixed-Point Milliseconds:** Convert $\Delta t$ nanoseconds to hundredths of a millisecond (`ns / 10_000`) via magic-number multiplication (`MUL RDX` reciprocal of `10000`) to print `X.XX` without floating-point formatting.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.7.1 - v1.0.0 Contract Drop-In Compatibility (`tests/v2/test_api_contract.py`)**
- **Action:** Query `POST /search` with `top_k=5` and parse response with strict `json.loads()`.
- **Assert:** Keys `results`, `latency_ms`, `message` match v1.0.0 types; `len(results) == 5`; scores are strictly descending; `Content-Length` equals exact byte count.

---

### Story 2.8: La Roca PubSub Metrics Publisher, Differentiated Health Probes & `SIGTERM` Teardown (`pubsub_metrics.asm`, `signal_shutdown.asm`)

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.5, Story 2.7.

#### 📝 Description
**As a** Platform Operator running BlockVector inside the BlockMaker suite and Kubernetes,  
**I want** native `/v1/health/live` and `/v1/health/ready` probes, lock-free operational metrics published to **La Roca PubSub**, and clean `SIGTERM`/`SIGINT` teardown in pure Assembly,  
**So that** orchestrators manage pod lifecycle accurately, telemetry integrates directly with the suite's PubSub bus without Prometheus pull overhead, and container stops exit cleanly without corrupting state.

#### 🧠 Technical Context & Constraints
Global 64-bit atomic counters (`g_metric_requests_total`, `g_metric_errors_400_total`, `g_metric_search_ns_sum`, `g_vector_count`) are updated lock-free (`LOCK INC` / `LOCK ADD`) in the hot path. Instead of exposing a pull-based Prometheus HTTP endpoint, `pubsub_metrics.asm` periodically flushes a compact telemetry frame to the configured **La Roca PubSub** endpoint (`BLOCKVECTOR_PUBSUB_ADDR`) over a non-blocking TCP socket without stalling reactor loops. `handle_health.asm` serves static `200 OK` / `503 Service Unavailable` responses for `/v1/health/live` (process alive) and `/v1/health/ready` (dataset mapped + worker pool active + not shutting down). `signal_shutdown.asm` registers a `sys_rt_sigaction` handler (`SA_RESTORER` trampoline included) for `SIGINT (2)` and `SIGTERM (15)` that flips `g_shutdown_flag = 1`, breaks all `epoll_wait` loops, drains in-flight requests, wakes workers to exit cleanly, unmaps `g_dataset_ptr`, and closes all sockets.

#### ✅ Acceptance Criteria
1. **Differentiated Health Probes (`src/handlers/handle_health.asm`)**
  - **Given** a running BlockVector process,
  - **When** `GET /v1/health/live` is called, it must immediately return static `200 OK` (`{"status":"alive"}`).
  - **And** when `GET /v1/health/ready` is called, it must return `200 OK` (`{"status":"ready"}`) only if `g_dataset_ptr != 0`, workers are initialized, and `g_shutdown_flag == 0`; otherwise it must return `503 Service Unavailable` (`{"status":"not_ready"}`).
2. **La Roca PubSub Metrics Publishing (`src/telemetry/pubsub_metrics.asm`)**
  - **Given** `BLOCKVECTOR_PUBSUB_ADDR` is configured (or default local PubSub bus),
  - **When** the flush interval elapses,
  - **Then** the engine must publish `requests_total`, `bad_requests_total`, `search_ns_sum`, and `dataset_vectors` to La Roca PubSub using zero heap allocations (`sys_brk` = 0).
  - **And** if La Roca PubSub is unreachable, the publisher must drop/retry non-blockingly without impacting `/v1/search` latency.
3. **Graceful `SIGTERM` / `SIGINT` Teardown (`src/boot/signal_shutdown.asm`)**
  - **Given** `docker stop` sends `SIGTERM (15)` or operator sends `SIGINT (2)`,
  - **When** the signal handler sets `g_shutdown_flag = 1`,
  - **Then** `/v1/health/ready` immediately transitions to `503`, listening sockets stop accepting new connections, workers exit their `futex` wait cleanly, `g_dataset_ptr` is unmapped via `sys_munmap`, and the binary exits with code `0` in <50ms.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/handlers/handle_health.asm`, `src/telemetry/pubsub_metrics.asm`, `src/boot/signal_shutdown.asm`.
- **Linux `SA_RESTORER` Requirement:** On x86_64 raw `rt_sigaction` (syscall `13`), `sa_flags` MUST include `SA_RESTORER (0x04000000)` pointing to a 2-instruction trampoline (`mov eax, 15; syscall` -> `sys_rt_sigreturn`).
- **Atomic Counters:** Align all metric counters in `.bss` to 64-byte cache lines (`alignb 64`) to prevent false sharing across `SO_REUSEPORT` reactor threads.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.8.1 - Health Probes, PubSub Flush & Graceful `SIGTERM` (`tests/v2/test_health_pubsub_sigterm.sh`)**
- **Action:** Boot a mock La Roca PubSub TCP listener, run BlockVector under `strace -e brk,mmap`, verify `GET /v1/health/live` and `GET /v1/health/ready`, fire 1,000 `POST /v1/search` requests, then send `kill -TERM <pid>`.
- **Assert:** Zero `brk`/`mmap` calls occur post-boot; mock PubSub receives `requests_total == 1000`; both probes return `200 OK` while healthy; process exits cleanly with status `0` in <50ms.

---

### Story 2.9: Complete Go Purge, Test Fixture Generator & Single-Binary `FROM scratch` Packaging

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 3 Story Points  
**Dependencies:** Story 2.1, Story 2.8.

#### 📝 Description
**As a** Platform Engineer maintaining BlockVector in production,  
**I want** all Go source files, toolchains, and non-production utilities purged from the repository so the `FROM scratch` image ships exclusively the single static `blockvector` ELF binary,  
**So that** the production attack surface is minimal, container size drops under 32KB, and synthetic dataset generation remains strictly isolated inside the test harness.

#### 🧠 Technical Context & Constraints
With BlockVector v2.0.0 operating as a stateful vector database (Epic 3), production deployments initialize an empty WAL/store cleanly on first boot without requiring a synthetic data generator binary. Any arbitrary vector generation needed for benchmarks or CI validation belongs strictly in `tests/v2/fixtures/gen_vectors.py` (using standard Python `random`/`struct` to emit deterministic `[-127, +127]` `int8` binary files) and is never copied into the runtime container. The `Dockerfile` uses a multi-stage NASM + GNU `ld` builder stage (`-nostdlib --gc-sections -s`) and copies only `/app/blockvector` into `FROM scratch`.

#### ✅ Acceptance Criteria
1. **Complete Go Toolchain Purge & Pure Assembly Build (`Makefile`)**
  - **Given** the repository root,
  - **When** inspecting source files and build targets,
  - **Then** zero `.go`, `go.mod`, or `go.sum` files must remain in the tree.
  - **And** `make build` must assemble and link `bin/blockvector` solely via `nasm` and `ld` (`-m elf_x86_64 -nostdlib -s --build-id=none -z max-page-size=0x1000`).
2. **Single-Binary `FROM scratch` Production Image (`Dockerfile`)**
  - **Given** `docker build` produces `blockmaker/blockvector:2.0.0`,
  - **When** inspecting the resulting container image,
  - **Then** its filesystem must contain exclusively `/app/blockvector` (no shells, no `libc`, no CLI generators, no test-only code) and the image size is reported for visibility only (no byte budget: the original 35 KB cap guarded against unnecessary code, which the filesystem audit already rules out).
3. **Test-Only Synthetic Fixture Generator (`tests/v2/fixtures/gen_vectors.py`)**
  - **Given** the integration and benchmark test runner (`tests/v2/run_v2_tests.sh`),
  - **When** tests require pre-populated `.bin` snapshots or query vectors,
  - **Then** `gen_vectors.py` must generate deterministic `int8` (`[-127, +127]`, excluding `-128`) binary files on the host/test-runner container without polluting production artifacts.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Files Removed:** Delete all `*.go`, `go.mod`, `go.sum`, and legacy Go CLI directories (`cmd/`).
- **Files Created/Updated:** Create `tests/v2/fixtures/gen_vectors.py`; rewrite `Makefile`, `Dockerfile`, and `deployments/docker-compose.yaml` (removing the production `cli-generator` container).
- **Binary Audit:** Verify with `readelf -l bin/blockvector` that no `PT_INTERP` segment exists and `.bss` reservations map cleanly without inflating on-disk ELF size.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.9.1 - Go Purge & Single-Binary `FROM scratch` Audit (`tests/v2/test_scratch_image.sh`)**
- **Action:** Scan the repository with `find . -name "*.go" -o -name "go.mod"`, build `blockmaker/blockvector:2.0.0`, and inspect layers/contents via `docker image inspect` and `docker export`.
- **Assert:** Zero Go files exist; `docker export | tar -t` lists only `app/blockvector` (size reported, not gated).

**T2.9.2 - Test Fixture Generator Bounds Check (`tests/v2/test_fixture_gen.py`)**
- **Action:** Invoke `python3 tests/v2/fixtures/gen_vectors.py --count 1000 --dims 1536 --seed 42 --out /tmp/test.bin`.
- **Assert:** Output file is exactly `1,536,000` bytes, deterministic across runs with the same seed, and contains zero `0x80` (`-128`) bytes.

---

### Story 2.10: ARM64 (`aarch64` NEON + Linux ABI) Instruction Mirror (`src/arch/arm64/*.s`)

**Epic:** BlockVector Bare-Metal Purge (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Stories 2.1 through 2.9 (x86_64 reference implementation complete).

#### 📝 Description
**As a** Cloud/Edge Operator deploying BlockVector on AWS Graviton, Raspberry Pi, or Apple Silicon Linux containers,  
**I want** a 1:1 native `aarch64` GNU Assembler (`GAS`) mirror of the x86_64 engine using NEON SIMD instructions and Linux ARM64 syscalls,  
**So that** `blockmaker/blockvector:2.0.0` ships as a true multi-arch (`linux/amd64`, `linux/arm64`) `FROM scratch` image with zero Rosetta emulation.

#### 🧠 Technical Context & Constraints
The memory layout (`.bss` slot geometry, cache-line alignment, `worker_ctx` 1024B stride, and FSM state transitions) remains 100% identical to x86_64; only the ISA encoding, Linux syscall numbers, and SIMD instructions change:
- **Linux `aarch64` Syscall ABI:** Syscall number in `X8`, arguments in `X0`–`X5`, invoke via `SVC #0` (`read=63`, `write=64`, `writev=66`, `close=57`, `openat=56`, `fstat=80`, `mmap=222`, `clone=220`, `futex=98`, `socket=198`, `epoll_create1=20`, `epoll_ctl=21`, `epoll_pwait=22`, `exit_group=94`).
- **NEON `int8` Dot-Product (`kernel_neon.s`):** Process 16 `int8` lanes per vector register (`V0`–`V7`) using `SMULL`/`SMULL2` + `SADDLP` + `SADDW` (or `SDOT` when `FEAT_DotProd` is detected via `HWCAP_ASIMDDP` from Linux `AT_HWCAP` in `auxv`), reducing horizontally via `ADDV`.
- **Lock-Free Atomics:** Replace `LOCK XADD` with `LDADDAL` (LSE) or `LDAXR`/`STLXR` exclusive loop for baseline ARMv8.0-A compatibility.

#### ✅ Acceptance Criteria
1. **Bit-Exact NEON Parity (`src/arch/arm64/simd/kernel_neon.s`)**
  - **Given** identical `int8` query and dataset vectors on `linux/arm64`,
  - **When** `dot_int8_neon` executes via the standalone ELF,
  - **Then** every dot-product score must match the x86_64 AVX2 kernel and NumPy `int32` reference 100.00% bit-for-bit.
2. **Full Multi-Arch `FROM scratch` Manifest**
  - **Given** `docker buildx build --platform linux/amd64,linux/arm64`,
  - **When** building both targets with `nasm` (`amd64`) and `aarch64-linux-gnu-as` (`arm64`),
  - **Then** both static binaries must pass the exact same `tests/v2/run_v2_tests.sh` suite with zero `libc` dependencies (no image size budget: the filesystem audit proves only the production binary ships).

#### ⚙️ Implementation Notes (aarch64 Linux ABI)
- **Target Subroutines:** Create `src/arch/arm64/include/syscalls.inc`, `src/arch/arm64/boot/*.s`, `src/arch/arm64/simd/kernel_neon.s`, `src/arch/arm64/simd/quantize_neon.s`, `src/arch/arm64/engine/*.s`, `src/arch/arm64/net/*.s`, `src/arch/arm64/handlers/*.s`.
- **Callee-Saved Registers (AAPCS64):** Preserve `X19`–`X28`, `X29` (`FP`), `X30` (`LR`), and lower 64 bits of `V8`–`V15` across subroutine boundaries.
- **No `epoll_wait` on ARM64:** Linux `aarch64` deprecates legacy `epoll_wait`; use `epoll_pwait` (syscall `22`) with `sigmask = NULL` (`X4 = 0`) and `sigsetsize = 8` (`X5 = 8`).

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T2.10.1 - Cross-Arch Mathematical & API Parity (`tests/v2/test_arm64_parity.sh`)**
- **Action:** Execute `tests/v2/run_v2_tests.sh` inside a `linux/arm64` container (native Graviton/Apple Silicon or QEMU user-mode).
- **Assert:** All T2.1–T2.9 assertions pass green; Top-5 indices and integer scores for the same seed dataset match the `linux/amd64` binary 100%.

---

# Epic 3: Stateful Vector Database, WAL & Crash Recovery (v2.0.0)

### Story 3.1: Fixed-Stride Append-Only WAL (`wal.asm`) & Live CRUD (`POST /v1/vectors`, `DELETE /v1/vectors/{id}`)

**Epic:** Stateful Vector Database, WAL & Crash Recovery (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Story 2.2, Story 2.5, Story 2.6.

#### 📝 Description
**As a** Stateful Vector Database Client,  
**I want** to insert/update (`POST /v1/vectors`) and delete (`DELETE /v1/vectors/{id}`) vectors in real time over HTTP while persisting every mutation to a fixed-stride, hardware-checksummed Write-Ahead Log (`blockvector.wal`) reusing `security.asm` (`calculate_crc32`),  
**So that** BlockVector operates as a durable vector database with zero heap allocations (`sys_brk` = 0), deterministic $O(1)$ record offsets, and immediate query visibility without blocking concurrent searches.

#### 🧠 Technical Context & Constraints
- **Pre-Allocated Virtual Slab & Tombstone Bitset (Zero-Heap):**  
  At boot, `mmap_store.asm` maps the data snapshot (`blockvector.dat`) read/write (`PROT_READ | PROT_WRITE`, `MAP_SHARED`) extended in deterministic page-aligned chunks (`sys_fallocate` / `sys_ftruncate` + `sys_mremap`) up to `BLOCKVECTOR_MAX_VECTORS` (default `1,000,000`). External 64-bit `vector_id` keys resolve $O(1)$ to internal slot indices via an open-addressed power-of-two hash table (`g_id_index`) pre-allocated in `.bss`. Deleted or superseded slots are marked atomically in a 64-byte cache-line-aligned bitset (`g_tombstone_bitset`) so `worker_pool.asm` skips dead slots in a single `BT` instruction without shifting dataset memory.
- **Fixed-Stride Binary WAL Frame Layout (`blockvector.wal`, adapted from La Roca Micro-KV):**  
  Because `cfg_dimensions` is fixed per instance (`32 <= cfg_dimensions <= 4096`), every WAL record has an exact constant byte stride `WAL_RECORD_SIZE = 32 + cfg_dimensions` (e.g., `1568` bytes for `1536` dims; `4128` bytes max), staged in a static `4128`-byte `wal_buf` in `.bss`:
  - `[+0]` **CRC32 Checksum (`4` bytes, `uint32`):** Hardware SSE4.2 checksum computed via `calculate_crc32` (`src/security/security.asm`) covering bytes `[+4 .. WAL_RECORD_SIZE - 1]` (including trailing zero-padding).
  - `[+4]` **OpCode (`1` byte, `uint8`):** `0x01` = `OP_UPSERT`, `0x02` = `OP_DELETE`.
  - `[+5]` **Flags (`1` byte, `uint8`):** `0x00` = `STANDARD`.
  - `[+6]` **Payload Length (`2` bytes, `uint16`):** `cfg_dimensions` on `OP_UPSERT`, `0` on `OP_DELETE`.
  - `[+8]` **SeqLSN (`8` bytes, `uint64`):** Monotonically increasing Log Sequence Number.
  - `[+16]` **VectorID (`8` bytes, `uint64`):** External 64-bit vector key.
  - `[+24]` **Reserved (`8` bytes, `uint64`):** Zero-padded (`0`).
  - `[+32]` **Vector Payload (`cfg_dimensions` bytes):** Raw `int8[-127..+127]` vector on `OP_UPSERT`; zero-padded on `OP_DELETE`.

#### ✅ Acceptance Criteria
1. **Sanitized Fixed-Stride WAL Append & Hardware CRC32 (`src/storage/wal.asm`)**
  - **Given** an incoming `OP_UPSERT` (`0x01`) or `OP_DELETE` (`0x02`) mutation,
  - **When** `append_wal` acquires the WAL spinlock, zero-fills `wal_buf` (`rep stosb` across `WAL_RECORD_SIZE` bytes), populates fields `[+4 .. +31]` plus optional payload at `[+32]`,
  - **Then** it must invoke `calculate_crc32` (`src/security/security.asm`) over `[wal_buf + 4]` for `WAL_RECORD_SIZE - 4` bytes, store the `uint32` digest at `[wal_buf + 0]`, write the full `WAL_RECORD_SIZE` frame in a single atomic `DO_SYS_WRITE`, and flush via `DO_SYS_FDATASYNC` (syscall `75`) when `BLOCKVECTOR_WAL_SYNC=always` (default).
2. **Live Vector Upsert (`POST /v1/vectors`)**
  - **Given** a valid JSON payload `{"id": <uint64>, "vector": [<D float32>]}`,
  - **When** parsed and quantized via `quantize_avx2` in a single linear pass,
  - **Then** the engine must persist the `0x01` frame via `append_wal`, write the quantized `int8[D]` vector into the next free dataset slot (`LOCK XADD` on `g_total_slots`), atomically update `g_id_index` (marking any prior slot for that `id` as a tombstone via `LOCK BTS`), and return `201 Created` (`{"id":<u64>,"lsn":<u64>,"status":"persisted"}`).
  - **And** any malformed JSON, wrong dimensionality, or missing `id` must return `400 Bad Request` without touching `wal_buf` or `blockvector.wal`.
3. **Live Vector Deletion (`DELETE /v1/vectors/{id}`)**
  - **Given** a `DELETE /v1/vectors/<uint64>` request,
  - **When** `<uint64>` is parsed in registers and looked up in `g_id_index`,
  - **Then** if not found, it must return `404 Not Found`;
  - **And** if found, it must persist a zero-padded `0x02` frame (`Payload Length = 0`) via `append_wal`, set the slot's bit in `g_tombstone_bitset` (`LOCK BTS`), remove the key from `g_id_index`, and return `200 OK` (`{"id":<u64>,"lsn":<u64>,"status":"deleted"}`).
4. **Lock-Free Search Visibility**
  - **Given** concurrent `POST /v1/search` scans executing in `worker_pool.asm`,
  - **When** a worker iterates candidate slot index `idx`,
  - **Then** it must test `g_tombstone_bitset[idx]` via `BT` and skip set bits, ensuring deleted or overwritten vectors never appear in Top-K results.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Reuse `src/security/security.asm` (`calculate_crc32`); create `src/storage/wal.asm`, `src/storage/id_index.asm`, `src/handlers/handle_upsert.asm`, `src/handlers/handle_delete.asm`; update `src/routers/route_api.asm` and `src/engine/worker_pool.asm`.
- **Target Syscalls:** `1` (`sys_write`), `75` (`sys_fdatasync`), `77` (`sys_ftruncate`), `25` (`sys_mremap`), `257` (`sys_openat`).
- **Concurrency Guard:** Serialize access to the shared `4128`-byte `wal_buf`, `g_next_lsn`, and `DO_SYS_WRITE` via a cache-line-aligned spinlock (`LOCK BTS` + `PAUSE`) so concurrent `SO_REUSEPORT` reactors never interleave WAL frames.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T3.1.1 - Live CRUD Lifecycle & Fixed-Stride WAL Audit (`tests/v2/test_live_crud.py`)**
- **Action:** Boot an empty BlockVector instance (`dims=1536`), insert 500 vectors via `POST /v1/vectors`, overwrite ID `42` with a new vector, delete ID `99` via `DELETE /v1/vectors/99`, and re-query `POST /v1/search`. Inspect `blockvector.wal` on disk.
- **Assert:** `blockvector.wal` size equals `502 * 1568` bytes (`502 * (32 + 1536)`); every record's `[+0]` `uint32` matches hardware CRC32 over `[+4..+1567]`; overwritten ID `42` reflects updated score; deleted ID `99` never appears in results; `strace -e brk` confirms zero heap allocations.

---

### Story 3.2: Deterministic `SIGKILL` Crash Recovery & Fixed-Stride CRC32 Replay (`recovery.asm`)

**Epic:** Stateful Vector Database, WAL & Crash Recovery (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.2, Story 3.1.

#### 📝 Description
**As a** Storage Reliability Engineer,  
**I want** BlockVector to deterministically replay committed fixed-stride WAL records and safely truncate torn tail frames upon restart after a `SIGKILL` or sudden power loss,  
**So that** zero acknowledged writes are lost and partially flushed frames never corrupt the vector index.

#### 🧠 Technical Context & Constraints
- **Snapshot Header Layout (`blockvector.dat`, first 64 bytes):**  
  Bytes `0..63` of `blockvector.dat` store a cache-line-aligned metadata header:
  - `[+0]` `header_crc32` (`4` bytes, `uint32`): Hardware CRC32 via `calculate_crc32` (`src/security/security.asm`) covering bytes `[+4 .. +63]`
  - `[+4]` `magic` (`4` bytes, `uint32`): `0x44564B42` (`"BKVD"`)
  - `[+8]` `version` (`4` bytes, `uint32`): `2`
  - `[+12]` `dimensions` (`4` bytes, `uint32`): Configured `cfg_dimensions`
  - `[+16]` `vector_count` (`8` bytes, `uint64`): Count of persisted snapshot vectors
  - `[+24]` `checkpoint_lsn` (`8` bytes, `uint64`): Highest `SeqLSN` included in this snapshot
  - `[+32]` `reserved` (`32` bytes): Zero-padded to 64 bytes
- **Constant-Stride Recovery & Torn-Tail Policy (`WAL_RECORD_SIZE = 32 + cfg_dimensions`):**  
  Because every record in `blockvector.wal` has the exact same byte stride (`WAL_RECORD_SIZE`), `recovery.asm` performs zero variable-length header parsing:
  1. Divide `wal_st_size` by `WAL_RECORD_SIZE` (`DIV RCX`). Any non-zero remainder (`RDX != 0`) represents an incomplete tail write interrupted by `SIGKILL`; truncate immediately back to `wal_st_size - RDX` via `DO_SYS_FTRUNCATE`.
  2. Iterate linearly frame by frame (`offset = 0, WAL_RECORD_SIZE, 2 * WAL_RECORD_SIZE, ...`), calling `calculate_crc32` over `[frame + 4]` (`WAL_RECORD_SIZE - 4` bytes) and comparing against `[frame + 0]`.
  3. If `CRC32` fails on the **last** complete-sized frame (`offset + WAL_RECORD_SIZE == aligned_wal_size`), treat it as a torn tail write with corrupted payload bits, truncate `blockvector.wal` to `offset` (`DO_SYS_FTRUNCATE` + `DO_SYS_FDATASYNC`), and complete recovery cleanly.
  4. If `CRC32` fails on an **interior** frame (more frames follow) or `OpCode` is neither `0x01` nor `0x02`, abort immediately with `exit(4)` due to mid-log media corruption.

#### ✅ Acceptance Criteria
1. **Snapshot Header Verification & Cold Boot Initialization**
  - **Given** a fresh deployment where neither `blockvector.dat` nor `blockvector.wal` exists,
  - **When** `recover_storage_state` runs at boot,
  - **Then** it must create `blockvector.dat` with a valid 64-byte CRC32-signed header (`checkpoint_lsn = 0`), create an empty `blockvector.wal`, and transition cleanly to ready state.
2. **Idempotent Fixed-Stride LSN Replay (`src/storage/recovery.asm`)**
  - **Given** an existing `blockvector.dat` with `checkpoint_lsn = K` and a `blockvector.wal` containing frames `1..M` (`M > K`),
  - **When** `recover_storage_state` steps through `blockvector.wal` in `WAL_RECORD_SIZE` increments,
  - **Then** it must verify `calculate_crc32` on every frame, skip frames with `SeqLSN <= K`, replay `0x01` (`OP_UPSERT`) and `0x02` (`OP_DELETE`) mutations for `SeqLSN > K` into the dataset slab, `g_id_index`, and `g_tombstone_bitset`, and set `g_next_lsn = M + 1`.
3. **Deterministic Torn-Tail Truncation After `SIGKILL`**
  - **Given** a WAL file containing `N` valid `WAL_RECORD_SIZE` frames followed by either partial trailing bytes (`< WAL_RECORD_SIZE`) or a full-sized tail frame with a flipped CRC32 bit,
  - **When** BlockVector boots and executes `recover_storage_state`,
  - **Then** it must recover all `N` valid frames intact, truncate the corrupted tail back to `N * WAL_RECORD_SIZE` via `DO_SYS_FTRUNCATE`, flush via `DO_SYS_FDATASYNC`, and bind network sockets only after recovery completes.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/storage/recovery.asm` (linking `calculate_crc32` from `src/security/security.asm`); call from `src/boot/entry.asm` prior to `init_worker_pool` and `epoll_loop`.
- **Target Syscalls:** `0` (`sys_read`), `5` (`sys_fstat`), `75` (`sys_fdatasync`), `77` (`sys_ftruncate`), `8` (`sys_lseek`), `231` (`sys_exit_group` with code `4` on mid-WAL corruption).
- **Readiness Gate:** Keep `g_recovery_complete = 0` until replay finishes so `/v1/health/ready` cannot report `200 OK` prematurely.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T3.2.1 - `SIGKILL` Crash Recovery & Torn-Write Survival (`tests/v2/test_sigkill_recovery.py`)**
- **Action:** Insert 2,000 vectors via `POST /v1/vectors`, delete 200 vectors, send `SIGKILL` (`kill -9`) to the process, append 25 bytes of partial frame data to `blockvector.wal` to simulate a torn write, and restart BlockVector.
- **Assert:** Process boots cleanly with exit code `0`, `blockvector.wal` is truncated to exact `2200 * WAL_RECORD_SIZE` bytes, all 1,800 surviving vectors are queryable with exact scores, and none of the 200 deleted IDs reappear.

---

# Epic 4: Day-2 Operations, Multi-Reactor Scaling & Resilience (v2.0.0)

### Story 4.1: Multi-Core `SO_REUSEPORT` Reactor Scaling & Explicit Backpressure (`429` / `503`) (`backpressure.asm`)

**Epic:** Day-2 Operations, Multi-Reactor Scaling & Resilience (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Story 2.4, Story 2.5, Story 3.1.

#### 📝 Description
**As a** Platform Operator running BlockVector under bursty production traffic,  
**I want** accept-loop concurrency scaled across CPU-pinned `SO_REUSEPORT` reactors and deterministic admission/saturation thresholds that emit immediate `429 Too Many Requests` or `503 Service Unavailable` responses with `Retry-After` headers,  
**So that** the service never degrades silently into queue buildup, FD exhaustion, or cascading tail-latency timeouts under overload.

#### 🧠 Technical Context & Constraints
- **Per-Core Reactor Topology (`BLOCKVECTOR_REACTORS`):**  
  At boot, the engine spawns $R$ reactor threads (`1 <= R <= MAX_REACTORS=32`, default `min(cores, 8)`), each pinned to a distinct physical core via `sched_setaffinity`, owning its own `SO_REUSEPORT` listening socket (`listen` backlog `512`) and private `epoll` instance. Because `MAX_CONNS = 256` static 64KB RX slots (`16 MB` total `.bss`) are shared across the process, admission is governed atomically via a cache-line-aligned counter `g_active_conns`.
- **Three-Tier Deterministic Backpressure Matrix (Zero-Allocation):**
  1. **Connection Ceiling (`g_active_conns >= g_cfg_max_conns`):** When `sys_accept4` accepts a socket beyond `g_cfg_max_conns` (default `240`, reserving 16 FDs for WAL, snapshot, `eventfd`, and PubSub), the reactor immediately writes a static `.rodata` `HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nConnection: close\r\n\r\n` and closes the socket without allocating an RX slot.
  2. **Compute / Write Saturation (`429 Too Many Requests`):** Before waking the SIMD worker pool (`POST /v1/search`) or acquiring the WAL spinlock (`POST /v1/vectors`), the handler checks `g_inflight_queries` against `g_cfg_max_inflight` (default `64`) and spinlock contention retries. If saturated, it immediately returns static `429 Too Many Requests` with `Retry-After: 1`.
  3. **Storage Watermark (`503 Service Unavailable`):** On `POST /v1/vectors`, if `g_total_slots >= BLOCKVECTOR_MAX_VECTORS` or free filesystem blocks (`sys_fstatfs`, syscall `138`) drop below `BLOCKVECTOR_MIN_FREE_BYTES` (default `64MB`), writes are rejected deterministically with `503` while `POST /v1/search` continues serving reads uninterrupted.

#### ✅ Acceptance Criteria
1. **Atomic Connection Admission Guard (`src/net/backpressure.asm`)**
  - **Given** `g_active_conns` has reached `g_cfg_max_conns`,
  - **When** a new TCP client connects to any `SO_REUSEPORT` reactor,
  - **Then** the reactor must immediately transmit static `503 Service Unavailable` (`Retry-After: 1`), increment `g_metric_rejected_503_total` (`LOCK INC`), and execute `DO_SYS_CLOSE` without touching `conn_rx_cage`.
2. **Compute Queue & Lock Saturation Guard (`429 Too Many Requests`)**
  - **Given** `g_inflight_queries >= g_cfg_max_inflight`,
  - **When** a reactor finishes parsing a valid `POST /v1/search` request,
  - **Then** it must bypass `FUTEX_WAKE_PRIVATE`, return static `429 Too Many Requests` (`Retry-After: 1`), and increment `g_metric_rejected_429_total` without blocking the reactor's `epoll` loop.
3. **Storage & Slab Capacity Circuit Breaker (`503` on Writes, `200` on Reads)**
  - **Given** `g_total_slots == BLOCKVECTOR_MAX_VECTORS` or disk free space below `BLOCKVECTOR_MIN_FREE_BYTES`,
  - **When** `POST /v1/vectors` arrives, it must return `503 Service Unavailable` without mutating `blockvector.wal`;
  - **And** concurrent `POST /v1/search` requests must continue succeeding with `200 OK`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/net/backpressure.asm`; integrate hooks in `src/net/epoll_loop.asm`, `src/handlers/handle_search.asm`, and `src/handlers/handle_upsert.asm`.
- **Target Syscalls:** `138` (`sys_fstatfs`), `288` (`sys_accept4` with `SOCK_NONBLOCK | SOCK_CLOEXEC = 0x80800`), `3` (`sys_close`).
- **Atomic Counter Hygiene:** Place `g_active_conns` and `g_inflight_queries` on separate 64-byte cache lines (`alignb 64`) in `.bss` to avoid cross-core cache-line bouncing on `LOCK XADD`.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T4.1.1 - Connection & Compute Saturation Backpressure (`tests/v2/test_backpressure.py`)**
- **Action:** Boot BlockVector with `BLOCKVECTOR_MAX_CONNS=16` and `BLOCKVECTOR_MAX_INFLIGHT=4`, open 32 concurrent keep-alive sockets, and fire a 50-thread burst of `POST /v1/search` requests.
- **Assert:** Excess connections receive `503 Service Unavailable` with `Retry-After: 1`; excess concurrent queries receive `429 Too Many Requests`; zero `EMFILE` errors, zero hung sockets, and `g_active_conns` returns to `0` after clients disconnect.

---

### Story 4.2: Slowloris & Resource Exhaustion Guards (`conn_watchdog.asm`)

**Epic:** Day-2 Operations, Multi-Reactor Scaling & Resilience (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.5, Story 4.1.

#### 📝 Description
**As a** Security & Reliability Engineer,  
**I want** strict per-connection timeouts (`SO_RCVTIMEO`, `SO_SNDTIMEO`, header completion deadline, body transfer deadline, idle Keep-Alive timeout) and strict header-size bounds enforced inside each reactor loop,  
**So that** slow-drip attacks (Slowloris, R-U-Dead-Yet) or stalled clients cannot pin `.bss` RX slots or exhaust file descriptors.

#### 🧠 Technical Context & Constraints
- **Per-FD Connection Metadata Table (`conn_meta` in `.bss`):**  
  Alongside the 256 × 64KB `conn_rx_cage`, `.bss` reserves a `256 × 32`-byte table (`conn_meta`, `8KB` total) indexed $O(1)$ by `fd`:
  - `[+0]` `accept_ns` (`u64`): Monotonic timestamp (`clock_gettime(CLOCK_MONOTONIC)`) when connection or current request started
  - `[+8]` `last_io_ns` (`u64`): Timestamp of last successful `sys_read` or `sys_write`
  - `[+16]` `rx_len` (`u32`): Current accumulated bytes in RX slot
  - `[+20]` `keepalive_reqs` (`u16`): Requests served on this TCP socket (capped at `MAX_KEEPALIVE_REQS = 1000`)
  - `[+22]` `conn_state` (`u8`): `1=STATE_HDR`, `2=STATE_BODY`, `3=STATE_WRITE`, `4=STATE_IDLE`
  - `[+23]` `reactor_id` (`u8`): Owning reactor index
- **Strict Header Ceiling & Reactor Timeout Sweep:**  
  1. While `conn_state == STATE_HDR`, `\r\n\r\n` must arrive within `MAX_HEADER_BYTES (4096)` bytes and within `BLOCKVECTOR_HEADER_TIMEOUT_MS` (default `2000ms`). Exceeding `4096` header bytes immediately returns `431 Request Header Fields Too Large` (`400` class) and closes `fd`.
  2. While `conn_state == STATE_BODY`, full `Content-Length` must complete within `BLOCKVECTOR_BODY_TIMEOUT_MS` (default `5000ms`).
  3. While `conn_state == STATE_IDLE` (between HTTP Keep-Alive requests), if no new bytes arrive within `BLOCKVECTOR_IDLE_TIMEOUT_MS` (default `15000ms`), the reactor closes the idle socket cleanly without error logging.
  4. `epoll_wait` runs with a bounded `250ms` timeout (`RDX = 250`) so each reactor sweeps its owned `conn_meta` entries every 250ms and reaps expired connections via `DO_SYS_CLOSE`.

#### ✅ Acceptance Criteria
1. **Header Size & Slowloris Header Deadline Guard (`src/net/conn_watchdog.asm`)**
  - **Given** a client sends HTTP headers 1 byte every 500ms or sends >4,096 bytes without `\r\n\r\n`,
  - **When** the reactor processes incoming bytes or runs its 250ms watchdog sweep,
  - **Then** oversized headers must immediately receive `431 Request Header Fields Too Large` + `sys_close`, and slow headers exceeding `BLOCKVECTOR_HEADER_TIMEOUT_MS` must be reaped with `408 Request Timeout` + `sys_close`.
2. **Body Drip & Kernel Socket Timeouts (`SO_RCVTIMEO` / `SO_SNDTIMEO`)**
  - **Given** each accepted client socket,
  - **When** configured upon `accept4`,
  - **Then** `setsockopt` must apply `SO_RCVTIMEO (20)` and `SO_SNDTIMEO (21)` (`struct timeval` in `.rodata`), and any partial body stalling past `BLOCKVECTOR_BODY_TIMEOUT_MS` must be closed by the watchdog.
3. **Bounded HTTP Keep-Alive & Idle Reaping**
  - **Given** a persistent HTTP/1.1 Keep-Alive client,
  - **When** it remains idle for `> BLOCKVECTOR_IDLE_TIMEOUT_MS` or reaches `MAX_KEEPALIVE_REQS (1000)`,
  - **Then** the server must inject `Connection: close` on the 1000th response or silently close the idle FD upon timeout expiry, freeing the `.bss` slot.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/net/conn_watchdog.asm`; update `src/net/epoll_loop.asm`.
- **Target Syscalls:** `54` (`sys_setsockopt`: `SO_RCVTIMEO=20`, `SO_SNDTIMEO=21`), `228` (`sys_clock_gettime`: `CLOCK_MONOTONIC=1`), `232` (`sys_epoll_wait` with `timeout=250`).
- **Keep-Alive Slot Reset:** Upon finishing a Keep-Alive response (`STATE_WRITE -> STATE_IDLE`), zero `rx_len`, update `last_io_ns`, and retain any pipelined trailing bytes via `memmove` (`rep movsb`) to offset `0` of the RX slot.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T4.2.1 - Slowloris Drip & Oversized Header Defense (`tests/v2/test_slowloris_guards.py`)**
- **Action:** Open 50 sockets dripping `POST /v1/search HTTP/1.1\r\n` at 1 byte/sec (`HEADER_TIMEOUT_MS=1000`), send a 6KB header block on another socket, and verify legitimate `POST /v1/search` requests continue unimpeded in parallel.
- **Assert:** Slowloris sockets are reaped within `1.0s–1.3s` with `408`; oversized header socket receives `431` immediately; legitimate queries maintain `200 OK` with <10ms latency; all FDs return to clean baseline.

---

### Story 4.3: Differentiated Health Probes & Full Graceful Drain on `SIGTERM` / `SIGINT` (`drain_engine.asm`)

**Epic:** Day-2 Operations, Multi-Reactor Scaling & Resilience (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.8, Story 3.1, Story 4.1.

#### 📝 Description
**As a** Kubernetes / Container Orchestrator Operator,  
**I want** strictly separated `/v1/health/live` and `/v1/health/ready` endpoints and a deterministic multi-phase graceful shutdown on `SIGTERM` / `SIGINT` that stops accepting new traffic, drains in-flight requests, flushes WAL/buffers to disk, and closes sockets cleanly,  
**So that** rolling updates and pod terminations achieve zero dropped client requests and zero storage corruption.

#### 🧠 Technical Context & Constraints
- **Liveness vs. Readiness Semantics:**
  - `GET /v1/health/live`: Returns `200 OK` (`{"status":"alive"}`) whenever the reactor event loop is responsive — **including during graceful drain** (`g_draining_flag == 1`), so Kubernetes does not `SIGKILL` the pod while it is still draining active requests.
  - `GET /v1/health/ready`: Returns `200 OK` (`{"status":"ready"}`) **only** when `g_recovery_complete == 1`, `g_dataset_ptr != 0`, `g_draining_flag == 0`, and `g_active_conns < g_cfg_max_conns`; otherwise returns `503 Service Unavailable` (`{"status":"not_ready"}`).
- **Signal-to-Reactor Wakeup via `eventfd`:**  
  Because `SO_REUSEPORT` reactors block inside `sys_epoll_wait`, setting a memory flag alone would delay shutdown up to 250ms. At startup, the engine creates a non-blocking `eventfd` (`sys_eventfd2`, syscall `290`, `EFD_NONBLOCK | EFD_CLOEXEC`) registered with `EPOLLIN` in every reactor's `epoll` set. The `SIGTERM` (`15`) / `SIGINT` (`2`) signal handler sets `g_draining_flag = 1` and writes `uint64(1)` to `g_shutdown_efd` (async-signal-safe `sys_write`), waking all reactors within microseconds.
- **4-Step Graceful Drain Sequence (`src/boot/drain_engine.asm`):**
  1. **Cut Ingress:** Each reactor immediately removes and closes its `listen_fd` (`epoll_ctl(DEL)` + `sys_close`) so the kernel stops accepting new TCP connections.
  2. **Drain In-Flight Requests:** Active connections in `STATE_BODY` or `STATE_WRITE` finish normally with `Connection: close` forced on response headers; idle Keep-Alive connections (`STATE_IDLE`) are closed immediately. Reactors spin-wait with bounded `epoll_wait(50ms)` until `g_inflight_requests == 0` or `BLOCKVECTOR_DRAIN_TIMEOUT_MS` (default `10000ms`) expires.
  3. **Flush Storage & Telemetry:** Flush final metrics frame to La Roca PubSub, signal background compactor thread to exit cleanly, execute `DO_SYS_FDATASYNC` on both `wal_fd` and `dat_fd`, and close both descriptors.
  4. **Unmap & Exit:** Wake SIMD workers (`FUTEX_WAKE_PRIVATE` with `g_draining_flag = 1`) so worker threads invoke `sys_exit(0)`, unmap dataset slabs via `DO_SYS_MUNMAP`, and terminate main thread via `DO_SYS_EXIT_GROUP(0)`.

#### ✅ Acceptance Criteria
1. **Differentiated Liveness & Readiness Probes (`src/handlers/handle_health.asm`)**
  - **Given** a running node that receives `SIGTERM`,
  - **When** `GET /v1/health/ready` and `GET /v1/health/live` are queried during the drain window,
  - **Then** `/v1/health/ready` must immediately return `503 Service Unavailable`, while `/v1/health/live` continues returning `200 OK` until process exit.
2. **Zero-Drop In-Flight Drain (`src/boot/drain_engine.asm`)**
  - **Given** 20 slow-sending `POST /v1/vectors` and `POST /v1/search` requests already in flight when `SIGTERM` arrives,
  - **When** `drain_engine` closes listening sockets and drains active connections within `BLOCKVECTOR_DRAIN_TIMEOUT_MS`,
  - **Then** all 20 in-flight requests must receive valid `201`/`200` responses with `Connection: close`, new connection attempts must receive TCP `RST`/refusal, and `blockvector.wal` must be `fdatasync`-flushed before `sys_exit_group(0)`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/boot/drain_engine.asm`; update `src/boot/signal_shutdown.asm`, `src/handlers/handle_health.asm`, and `src/net/epoll_loop.asm`.
- **Target Syscalls:** `11` (`sys_munmap`), `13` (`sys_rt_sigaction`), `75` (`sys_fdatasync`), `231` (`sys_exit_group`), `290` (`sys_eventfd2`).
- **Async-Signal Safety:** The signal handler itself must execute only `mov dword [rel g_draining_flag], 1` and a single 8-byte `sys_write` to `g_shutdown_efd` — no locks, no logging, no multi-register state mutation.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T4.3.1 - Rolling Drain & WAL Durability Under `SIGTERM` (`tests/v2/test_graceful_drain.py`)**
- **Action:** Fire 50 concurrent `POST /v1/vectors` requests, send `SIGTERM` mid-flight, immediately probe `/v1/health/ready` and `/v1/health/live`, and restart BlockVector after exit.
- **Assert:** `/v1/health/ready` returns `503` while `/v1/health/live` returns `200` during drain; all 50 in-flight writes return `201 Created`; process exits with status `0`; upon restart, all 50 vectors are recovered intact from `blockvector.wal`.

---

### Story 4.4: Zero-Downtime Configuration Hot-Reload via `SIGHUP` (`hot_reload.asm`)

**Epic:** Day-2 Operations, Multi-Reactor Scaling & Resilience (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.1, Story 4.1, Story 4.2.

#### 📝 Description
**As a** Site Reliability Engineer troubleshooting or tuning a live production cluster,  
**I want** to dynamically reload log levels (`BLOCKVECTOR_LOG_LEVEL`), connection/inflight caps (`BLOCKVECTOR_MAX_CONNS`, `BLOCKVECTOR_MAX_INFLIGHT`), WAL sync mode (`BLOCKVECTOR_WAL_SYNC`), and socket timeouts via `SIGHUP` without restarting the process or dropping active connections,  
**So that** operational tuning and debug tracing can be applied instantaneously with zero downtime.

#### 🧠 Technical Context & Constraints
- **Reloadable vs. Immutable Boot Parameters:**  
  Structural memory geometry parameters (`BLOCKVECTOR_DIMENSIONS`, `BLOCKVECTOR_MAX_VECTORS`, `BLOCKVECTOR_PORT`, `BLOCKVECTOR_FILENAME`) are immutable after `.bss` and `mmap` initialization. Operational parameters (`BLOCKVECTOR_LOG_LEVEL`, `BLOCKVECTOR_MAX_CONNS`, `BLOCKVECTOR_MAX_INFLIGHT`, `BLOCKVECTOR_WAL_SYNC`, `BLOCKVECTOR_COMPACT_THRESHOLD`, `BLOCKVECTOR_HEADER_TIMEOUT_MS`, `BLOCKVECTOR_BODY_TIMEOUT_MS`, `BLOCKVECTOR_IDLE_TIMEOUT_MS`) are stored as aligned 32-bit/64-bit globals in `.data` and can be updated atomically at runtime.
- **Transactional Validate-Then-Commit Reload (`src/boot/hot_reload.asm`):**  
  1. A `SIGHUP` (`1`) handler sets `g_reload_requested = 1` and writes `1` to `g_reload_efd` (waking Reactor 0's `epoll_wait` loop so parsing never executes inside signal context).
  2. Reactor 0 opens `BLOCKVECTOR_CONFIG_FILE` (default `/etc/blockvector/runtime.env`) via `DO_SYS_OPENAT` (`O_RDONLY`) and reads up to `4096` bytes into a static `.bss` staging buffer `g_reload_buf` (zero heap).
  3. It parses `KEY=VALUE` lines into a temporary register/stack shadow struct, validating every field against hard safety bounds (e.g., `1 <= max_conns <= 256`, valid log level enum, `WAL_SYNC` in `always|periodic|none`).
  4. **Atomic Rollback on Error:** If any line in `runtime.env` is malformed or out of range, `hot_reload` aborts the transaction, leaves all active `g_cfg_*` values completely untouched, and logs an error.
  5. **Atomic Publish:** If all values pass validation, Reactor 0 commits the new values into `g_cfg_*` via aligned `MOV` instructions (atomic under x86_64 TSO) and logs a structured reload confirmation.

#### ✅ Acceptance Criteria
1. **Atomic Runtime Update Without Connection Drops (`src/boot/hot_reload.asm`)**
  - **Given** a running BlockVector instance serving active Keep-Alive connections with `LOG_LEVEL=INFO` and `MAX_CONNS=240`,
  - **When** `/etc/blockvector/runtime.env` is updated to `BLOCKVECTOR_LOG_LEVEL=DEBUG` and `BLOCKVECTOR_MAX_CONNS=128` and `kill -HUP <pid>` is sent,
  - **Then** `g_cfg_log_level` and `g_cfg_max_conns` must update atomically within <10ms, active connections must remain open without interruption, and `strace -e brk,mmap` must show zero dynamic allocations.
2. **Invalid Config Rejection & State Preservation**
  - **Given** `/etc/blockvector/runtime.env` contains an invalid value (e.g., `BLOCKVECTOR_MAX_CONNS=9999` exceeding the 256 `.bss` cage limit, or `BLOCKVECTOR_LOG_LEVEL=INVALID`),
  - **When** `SIGHUP` triggers `hot_reload`,
  - **Then** the engine must reject the reload, keep the previous valid runtime configuration active, and emit an error log entry without crashing.
3. **Immutable Parameter Protection**
  - **Given** `runtime.env` attempts to alter `BLOCKVECTOR_DIMENSIONS` or `BLOCKVECTOR_PORT` at runtime,
  - **When** `SIGHUP` is processed,
  - **Then** the parser must ignore or warn on boot-only keys without mutating `cfg_dimensions` or rebinding sockets.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/boot/hot_reload.asm`; register `SIGHUP (1)` in `src/boot/signal_shutdown.asm` and poll `g_reload_efd` in Reactor 0 (`src/net/epoll_loop.asm`).
- **Target Syscalls:** `0` (`sys_read`), `3` (`sys_close`), `13` (`sys_rt_sigaction`), `257` (`sys_openat`), `290` (`sys_eventfd2`).
- **Aligned Globals:** Ensure every hot-reloadable variable in `.data` is naturally aligned (`align 8`) so concurrent reader/worker threads never observe torn reads.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T4.4.1 - Live `SIGHUP` Reload & Atomic Rollback (`tests/v2/test_hot_reload.py`)**
- **Action:** Boot BlockVector pointing `BLOCKVECTOR_CONFIG_FILE=/tmp/bv_runtime.env`, hold an open Keep-Alive TCP socket, write `BLOCKVECTOR_MAX_CONNS=4` + `BLOCKVECTOR_LOG_LEVEL=DEBUG`, send `SIGHUP`, verify new limit takes effect; then write `BLOCKVECTOR_MAX_CONNS=9999`, send `SIGHUP`, and verify old limit (`4`) remains intact.
- **Assert:** Existing Keep-Alive socket survives both `SIGHUP` signals; valid reload enforces new `MAX_CONNS=4` (`503` on 5th connection); invalid reload preserves `MAX_CONNS=4` cleanly; zero `brk`/`mmap` calls occur.

---

# Epic 5: Observability — Pluggable Telemetry (`none` | `pubsub` | `concrete`), W3C Traces & Async Logs (v2.0.0)

### Story 5.1: Lock-Free RED Counters, Latency Histogram & Pluggable Telemetry Dispatcher (`none` | `pubsub` JSON) (`red_counters.asm`, `pubsub_metrics.asm`)

**Epic:** Observability — Pluggable Telemetry, W3C Traces & Async Logs (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Story 2.5, Story 2.8, Story 4.1, Story 4.3.

#### 📝 Description
**As a** Site Reliability Engineer or External Platform Consumer,  
**I want** BlockVector to maintain lock-free in-memory RED metrics (Rate, Errors by class, and p50/p95/p99 latency quantiles) plus process saturation gauges, controlled by an explicit `BLOCKVECTOR_TELEMETRY_MODE` (`none` | `pubsub` | `concrete`) where `none` adds zero external I/O and `pubsub` publishes human-readable JSON directly to **La Roca Micro-PubSub**,  
**So that** standalone deployments pay zero telemetry syscall overhead while external consumers subscribed to La Roca PubSub receive standard, ready-to-parse JSON metrics without binary decoders.

#### 🧠 Technical Context & Constraints
- **Three-Mode Telemetry Architecture (`BLOCKVECTOR_TELEMETRY_MODE`):**
  - `none` (`0`, **default**): Internal atomic RED counters and latency buckets remain active in `.bss`, but no background exporter socket or `/dev/shm` descriptor is opened (zero periodic syscalls).
  - `pubsub` (`1`): Every `BLOCKVECTOR_METRICS_INTERVAL_MS` (default `5000ms`), the background maintenance thread formats a structured JSON snapshot into a static 2KB `.bss` staging buffer and sends a non-blocking HTTP `POST /pub/<topic>` (`BLOCKVECTOR_PUBSUB_ADDR`, default `127.0.0.1:8080`; `BLOCKVECTOR_PUBSUB_TOPIC`, default `telemetry.blockvector.red`).
  - `concrete` (`2`): Dispatches the exact same sampled metrics snapshot to the zero-copy `/dev/shm/concrete.data` producer implemented in Story 5.2.
  - Any unrecognized `BLOCKVECTOR_TELEMETRY_MODE` value fails fast at `_start` with `exit(1)`.
- **Zero-Allocation $O(1)$ Log-Linear Latency Histogram (`.bss`):**  
  Reserves a 64-byte cache-line-aligned 32-bucket histogram (`g_latency_buckets[32]`, `256` bytes). On request completion, elapsed nanoseconds $\Delta t$ maps to bucket index $b \in [0..31]$ via `BSR RAX, RDX` (clamping `< 64µs` to bucket `0` and `>= 134s` to bucket `31`) and updates via `LOCK INC qword [g_latency_buckets + RAX*8]`.
- **Process Resource Introspection (Zero-`libc`, executed only when mode != `none`):**  
  1. **Physical RSS:** Reads resident page count from `/proc/self/statm` (`DO_SYS_OPENAT` -> `DO_SYS_READ` -> `DO_SYS_CLOSE`) and converts to KiB/bytes (`SHL RAX, 12`).
  2. **Open File Descriptors:** Counts entries in `/proc/self/fd` via `sys_getdents64` (syscall `217`, excluding `.` and `..`).

#### ✅ Acceptance Criteria
1. **Zero-Syscall `none` Mode Default (`src/telemetry/red_counters.asm`)**
  - **Given** `BLOCKVECTOR_TELEMETRY_MODE` is unset or set to `none`,
  - **When** BlockVector boots and processes 1,000 `POST /v1/search` requests,
  - **Then** lock-free counters (`g_requests_total`, `g_errors_4xx`, `g_errors_5xx`, `g_latency_buckets`) must update in `.bss`, while `strace` confirms zero `/proc/self/*` reads, zero `/dev/shm` opens, and zero outbound telemetry sockets.
2. **Structured JSON Publishing to La Roca PubSub (`BLOCKVECTOR_TELEMETRY_MODE=pubsub`)**
  - **Given** `BLOCKVECTOR_TELEMETRY_MODE=pubsub`, `BLOCKVECTOR_PUBSUB_ADDR=127.0.0.1:8080`, and `BLOCKVECTOR_PUBSUB_TOPIC=bv_metrics`,
  - **When** the flush interval elapses (and once during `SIGTERM` drain),
  - **Then** `pubsub_metrics.asm` must issue a valid `POST /pub/bv_metrics HTTP/1.1` request with a JSON body containing `ts_ms`, `node_id`, `state`, `requests_total`, `errors_4xx`, `errors_5xx`, `p50_us`, `p95_us`, `p99_us`, `rss_bytes`, `open_fds`, `active_conns`, `inflight_queries`, `committed_lsn`, and `live_vectors`.
3. **Fault Isolation on Unreachable Broker**
  - **Given** `BLOCKVECTOR_TELEMETRY_MODE=pubsub` and the target La Roca PubSub broker is offline or resets connections,
  - **When** telemetry ticks fire under concurrent `/v1/search` traffic,
  - **Then** the non-blocking publisher must drop the frame cleanly without stalling reactors, leaking FDs, or invoking `sys_brk`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/telemetry/red_counters.asm`, `src/telemetry/pubsub_metrics.asm`; parse `BLOCKVECTOR_TELEMETRY_MODE`, `BLOCKVECTOR_PUBSUB_ADDR`, `BLOCKVECTOR_PUBSUB_TOPIC`, and `BLOCKVECTOR_METRICS_INTERVAL_MS` in `src/boot/boot_env.asm`.
- **Target Syscalls:** `0` (`sys_read`), `1` (`sys_write`), `3` (`sys_close`), `41` (`sys_socket` with `SOCK_NONBLOCK | SOCK_CLOEXEC`), `42` (`sys_connect`), `217` (`sys_getdents64`), `257` (`sys_openat`).
- **Cache-Line Hygiene:** Place `g_requests_total`, `g_errors_4xx`, and `g_errors_5xx` on distinct 64-byte cache lines (`alignb 64`) in `.bss`.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T5.1.1 - `none` Mode Silence & `pubsub` JSON Contract Audit (`tests/v2/test_pubsub_red_metrics.py`)**
- **Action:** (1) Run in default `none` mode under `strace` and verify zero outbound sockets; (2) boot with `BLOCKVECTOR_TELEMETRY_MODE=pubsub` against a mock La Roca HTTP `/pub/bv_metrics` endpoint, run 1,000 searches + 50 malformed `400` requests, validate JSON schema via `json.loads()`, then kill the mock broker and run 500 more searches.
- **Assert:** `json.loads()` parses every published payload cleanly; `requests_total == 1050`, `errors_4xx == 50`, `p50_us <= p95_us <= p99_us`; broker outage causes zero failed searches and zero FD leaks.

---

### Story 5.2: Zero-Copy Concrete SHM Telemetry Producer (`"BVM2"` 64B Slot, `OFFSET_DIRTY` & `PORT+1` Wake-Up) (`concrete_telemetry.asm`)

**Epic:** Observability — Pluggable Telemetry, W3C Traces & Async Logs (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 4.3, Story 5.1.

#### 📝 Description
**As a** Platform Architect running BlockVector co-located with **Concrete** and **La Roca Micro-PubSub**,  
**I want** `BLOCKVECTOR_TELEMETRY_MODE=concrete` to materialize a cache-line-aligned 64-byte `"BVM2"` telemetry block directly into `/dev/shm/concrete.data`, set Concrete's `OFFSET_DIRTY` bitmap, and poke `127.0.0.1:(CONCRETE_PORT + 1)`,  
**So that** node telemetry replicates across the Concrete DSM mesh at memory speed and streams into La Roca PubSub topics (`ROCK_CONCRETE_INGRESS_TOPIC`) with zero HTTP serialization overhead on the local node.

#### 🧠 Technical Context & Constraints
- **Strict Adherence to Concrete's Application Plane Contract (No Wire v2 Frames Locally):**  
  Co-located services never craft 80-byte `"CONC"` Wire Protocol v2 packets. At boot, when `BLOCKVECTOR_TELEMETRY_MODE=concrete`:
  1. Open `CONCRETE_SHM` (default `/dev/shm/concrete.data`) with `O_RDWR | O_CREAT` (`0644`) and `fstat`. If `st_size == 0`, extend to exact `4096` bytes via `sys_ftruncate`. If `st_size != 0` and `st_size != 4096`, write `ERR: CONCRETE_SHM_SIZE_MISMATCH\n` to `stderr` and abort with `exit(5)` (matching La Roca's boot guard).
  2. Map `4096` bytes via `sys_mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)` and close `fd`.
  3. Validate `CONCRETE_PORT` (default `9090`, valid range `1..65534` so derived wake-up port `CONCRETE_PORT + 1` never overflows `65535`) and create one non-blocking UDP socket (`SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC`) targeting `127.0.0.1:(CONCRETE_PORT + 1)`.
- **Block ID Ceiling & La Roca Grid Coexistence (`BLOCKVECTOR_CONCRETE_BLOCK`):**  
  - Block `0` is reserved for Concrete control metadata (`OFFSET_DIRTY` at bytes `8..15`) and is strictly forbidden (`exit(5)`).
  - By default, `BLOCKVECTOR_CONCRETE_BLOCK` (default `1`) must lie in **`1..47`** so it never collides with La Roca Grid slots (`48..63`) and remains visible to La Roca's `ROCK_CONCRETE_INGRESS_TOPIC` scanner (which stops at block `47` in Grid mode). Setting `BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS=1` explicitly raises the ceiling to `63` for non-Grid topologies.
- **Naturally Aligned 64-Byte `"BVM2"` Slot Layout (`shm_base + (block_id << 6)`):**
  - `[+0]` `magic` (`u32`): `"BVM2"` (`0x324D5642` LE) — written **last** after payload fields
  - `[+4]` `node_id` (`u8`): `BLOCKVECTOR_NODE_ID` (`0..255`, default `0`)
  - `[+5]` `state_flags` (`u8`): `bit0=ONLINE`, `bit1=DRAINING`, `bit2=PRESSURE`, `bit3=COMPACTING`
  - `[+6]` `util_permille` (`u16`): Peak saturation `0..1000` (`PRESSURE` latches `>= 900`, releases `< 800`)
  - `[+8]` `heartbeat_epoch_ms` (`u64`): Monotonic epoch in ms
  - `[+16]` `requests_total` (`u64`): Cumulative request count
  - `[+24]` `errors_4xx` (`u32`): Cumulative `4xx` responses
  - `[+28]` `errors_5xx` (`u32`): Cumulative `5xx` responses
  - `[+32]` `p50_us` (`u32`): Latency `p50` in microseconds
  - `[+36]` `p95_us` (`u32`): Latency `p95` in microseconds
  - `[+40]` `p99_us` (`u32`): Latency `p99` in microseconds
  - `[+44]` `rss_kib` (`u32`): Physical RSS in KiB
  - `[+48]` `committed_lsn` (`u64`): Latest WAL `SeqLSN`
  - `[+56]` `live_vectors` (`u32`): Active non-tombstoned vector count
  - `[+60]` `active_conns` (`u16`): Active TCP connections
  - `[+62]` `inflight_queries` (`u8`): In-flight SIMD queries (clamped `0..255`)
  - `[+63]` `open_fds` (`u8`): Open FDs (clamped `0..255`)
- **Single-Writer Commit & Dirty Wake-Up Sequence:**  
  Only the single maintenance thread (and `drain_engine.asm` on `SIGTERM`) writes the slot: copy bytes `+4..+63`, write `+0` `"BVM2"`, execute `SFENCE`, set dirty bit via `LOCK BTS qword [shm_base + 8], block_id`, and send a 1-byte `"!"` UDP datagram via `sys_sendto` (`MSG_DONTWAIT`) to `127.0.0.1:(CONCRETE_PORT + 1)`.

#### ✅ Acceptance Criteria
1. **Boot Geometry & Block Ceiling Guillotine (`src/telemetry/concrete_telemetry.asm`)**
  - **Given** `BLOCKVECTOR_TELEMETRY_MODE=concrete`,
  - **When** `BLOCKVECTOR_CONCRETE_BLOCK` is `0`, `> 47` (without `ALLOW_GRID_BLOCKS=1`), `> 63`, or `CONCRETE_SHM` points to a non-empty file whose size is not `4096` bytes,
  - **Then** BlockVector must write a clear diagnostic to `stderr` and terminate at boot with `exit(5)` before binding HTTP sockets.
2. **Atomic `"BVM2"` Slot Write, `OFFSET_DIRTY` Bit & `PORT+1` Wake-Up**
  - **Given** a valid 4096-byte `/dev/shm/concrete.data` mapping and `BLOCKVECTOR_CONCRETE_BLOCK=7`, `CONCRETE_PORT=9090`,
  - **When** a telemetry tick fires,
  - **Then** bytes `0x1C0..0x1FF` (`7 * 64`) must contain a valid `"BVM2"` record with Block `0` bytes `0..7` and `16..63` untouched, bit `7` (`0x80`) set in `OFFSET_DIRTY` (`shm_base + 8`), and a 1-byte UDP wake-up delivered to `127.0.0.1:9091`.
3. **Immediate `DRAINING` Transition & Sidecar-Down Resilience**
  - **Given** BlockVector receives `SIGTERM` while running in `concrete` mode (even if nothing listens on UDP `9091`),
  - **When** `drain_engine.asm` begins phase 1 of shutdown,
  - **Then** `state_flags` in the SHM slot must immediately flip from `ONLINE (0x01)` to `DRAINING (0x02)` with `OFFSET_DIRTY` bit set and wake-up fired prior to draining client sockets, without blocking or failing if UDP `9091` has no listener.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/telemetry/concrete_telemetry.asm`; hook boot init in `src/boot/entry.asm`, periodic tick in `src/telemetry/pubsub_metrics.asm`, and `DRAINING` publish in `src/boot/drain_engine.asm`.
- **Target Syscalls:** `5` (`sys_fstat`), `9` (`sys_mmap`), `41` (`sys_socket`), `44` (`sys_sendto` with `MSG_DONTWAIT = 0x40`), `77` (`sys_ftruncate`), `257` (`sys_openat`).
- **Memory Ordering:** Execute `SFENCE` between writing `"BVM2"` at `[slot + 0]` and executing `LOCK BTS [shm_base + 8], RCX` so Concrete never observes the dirty bit before all 64 payload bytes are globally visible.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T5.2.1 - Concrete SHM `"BVM2"` Layout, Dirty Bitmap & La Roca Ingress Bridge (`tests/v2/test_concrete_telemetry.py`)**
- **Action:** Bind a mock UDP listener on `127.0.0.1:9091`, launch BlockVector with `BLOCKVECTOR_TELEMETRY_MODE=concrete`, `CONCRETE_PORT=9090`, `BLOCKVECTOR_CONCRETE_BLOCK=7`, insert 100 vectors, run 500 searches, unpack `/dev/shm/concrete.data[7*64 : 8*64]` and `OFFSET_DIRTY`, verify boundary failures (`BLOCK=0`, `BLOCK=48`, `3000`-byte SHM file), and send `SIGTERM`.
- **Assert:** Slot magic equals `"BVM2"`, `live_vectors == 100`, `requests_total >= 600`; bit `7` is set in `OFFSET_DIRTY`; UDP `9091` receives 1-byte wake-ups; on `SIGTERM`, `state_flags` transitions to `DRAINING (0x02)` before exit; invalid block/size configs exit with code `5`.

---

### Story 5.3: W3C Trace Context (`traceparent`) Parsing & Propagation (`trace_ctx.asm`)

**Epic:** Observability — Pluggable Telemetry, W3C Traces & Async Logs (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.5, Story 2.7.

#### 📝 Description
**As a** Distributed Systems Engineer tracing end-to-end RAG pipelines across the BlockMaker suite,  
**I want** BlockVector to parse, validate, child-mint, and propagate the W3C Trace Context `traceparent` HTTP header across responses and structured logs,  
**So that** BlockVector never acts as a blind spot in distributed client traces.

#### 🧠 Technical Context & Constraints
- **W3C Trace Context Level 1 Wire Grammar (55 Bytes Fixed):**  
  `00-<trace-id: 32 lowercase hex>-<parent-id: 16 lowercase hex>-<trace-flags: 2 lowercase hex>`
- **Per-Slot Trace Context Storage (`conn_trace` in `.bss`):**  
  Reserves `256 × 64` bytes (`16KB` total) in `.bss` indexed $O(1)$ by `fd`, storing the validated 32-byte ASCII `trace_id`, incoming 16-byte `parent_id`, newly minted 16-byte `span_id`, and 2-byte `trace_flags`.
- **Single-Pass Header Scanner & Hardware Entropy Child Span (`src/telemetry/trace_ctx.asm`):**  
  1. Scan HTTP headers (`0 .. header_end`) for case-insensitive `traceparent:` (`OR` with `0x2020202020202020` mask), skipping optional horizontal whitespace (`OWS`).
  2. Validate exact 55-byte value: version `"00"`, hyphens at `+2`, `+35`, `+52`, lowercase hex `'0'..'9'` / `'a'..'f'`, and non-zero `trace-id` and `parent-id`.
  3. Mint a fresh 64-bit `span_id` via hardware `RDRAND RAX` (falling back to `RDTSC` mixed with `LOCK XADD` counter if unavailable) and encode as 16 lowercase hex chars.
  4. Per W3C specification, if `traceparent` is absent or malformed, synthesize a fresh 128-bit `trace_id` + 64-bit `span_id` (`flags = "01"`) rather than rejecting the request.

#### ✅ Acceptance Criteria
1. **Strict W3C `traceparent` Validation & Child Span Minting (`src/telemetry/trace_ctx.asm`)**
  - **Given** an incoming HTTP request with header `traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01`,
  - **When** `extract_or_mint_trace_ctx` executes,
  - **Then** it must preserve `trace_id = 4bf92f3577b34da6a3ce929d0e0e4736` and `flags = 01`, generate a distinct non-zero 16-hex `span_id`, and emit `traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-<new_span_id>-01\r\n` in the HTTP response headers.
2. **Root Trace Synthesis on Absent or Malformed Headers**
  - **Given** a request with no `traceparent` header or an invalid one (all-zero `trace-id`, uppercase hex, or wrong length),
  - **When** `extract_or_mint_trace_ctx` runs,
  - **Then** it must synthesize a valid W3C `00-<new_32_hex>-<new_16_hex>-01` response header with zero heap allocations.
3. **Cross-Plane Trace Correlation**
  - **Given** an active request trace context in `conn_trace[fd]`,
  - **When** structured JSON logs (Story 5.4) or error envelopes (Story 6.1) are emitted for that request,
  - **Then** the exact 32-char `trace_id` and 16-char `span_id` must be embedded in the JSON output.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/telemetry/trace_ctx.asm`; invoke in `src/routers/route_api.asm` prior to handler dispatch and include in response headers in `src/handlers/format_search.asm` and error writers.
- **Hex Lookup Table:** Store `"0123456789abcdef"` in `.rodata` for branchless nibble-to-ASCII conversion.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T5.3.1 - W3C Trace Context Propagation & Fallback Matrix (`tests/v2/test_w3c_traceparent.py`)**
- **Action:** Send requests with (a) valid `traceparent`, (b) uppercase `TRACEPARENT:` header name with lowercase value, (c) missing `traceparent`, and (d) all-zero `00-00000000000000000000000000000000-00f067aa0ba902b7-01`.
- **Assert:** Cases (a) and (b) echo the incoming `trace-id` with a newly minted 16-hex `span-id`; cases (c) and (d) return `200 OK` with a freshly generated valid W3C `traceparent` header matching `^00-[0-9a-f]{32}-[0-9a-f]{16}-01$`.

---

### Story 5.4: Non-Blocking Structured JSON Logger via Lock-Free Ring Buffer (`async_log.asm`)

**Epic:** Observability — Pluggable Telemetry, W3C Traces & Async Logs (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.1, Story 4.4, Story 5.3.

#### 📝 Description
**As a** Platform Operator aggregating container logs in production,  
**I want** BlockVector to emit single-line structured JSON logs (`ts_ns`, `level`, `event`, `trace_id`, `span_id`, `status`, `latency_us`) asynchronously via a lock-free MPSC ring buffer in `.bss`,  
**So that** slow stdout/stderr log collectors do not block reactor or SIMD worker threads on `sys_write` and log verbosity can be toggled live via `SIGHUP`.

#### 🧠 Technical Context & Constraints
- **MPSC Lock-Free Ring Buffer (`g_log_ring` in `.bss`):**  
  `LOG_RING_SLOTS = 1024` × `LOG_SLOT_SIZE = 512` bytes = `512 KB` static `.bss` memory, aligned to 64-byte cache lines (`alignb 64`):
  - `[+0]` `commit_seq` (`u64`): `0` = empty/uncommitted; `seq + 1` = ready for consumer flush
  - `[+8]` `msg_len` (`u32`): Byte length of formatted JSON line (`<= 500`)
  - `[+12]` `reserved` (`u32`): `0`
  - `[+16 .. +511]` `payload` (`496` bytes): Single-line JSON ending in `\n`
- **Zero-Stall Producer Path (`log_emit_event`):**  
  Filters against `g_cfg_log_level` in two instructions; claims a slot via `LOCK XADD [rel g_log_write_idx], RAX`; if `write_idx - read_idx >= 1024`, increments `g_metric_logs_dropped` (`LOCK INC`) and returns immediately without spinning; otherwise serializes JSON into the slot and publishes `commit_seq = seq + 1`.
- **Batched Consumer Drain (`flush_log_ring`):**  
  The maintenance thread (and `drain_engine.asm` on `SIGTERM`) sweeps consecutive committed slots, builds up to 32 `iovec` entries on stack, flushes via `DO_SYS_WRITEV` to `STDERR` (`fd=2`, or `STDOUT` `fd=1` when `BLOCKVECTOR_LOG_OUTPUT=stdout`), and zeroes `commit_seq`.

#### ✅ Acceptance Criteria
1. **Valid Single-Line Structured JSON Output (`src/telemetry/async_log.asm`)**
  - **Given** lifecycle events (boot, recovery, compaction, SIGHUP reload, HTTP errors, debug request traces),
  - **When** `log_emit_event` formats and flushes records,
  - **Then** every emitted line must parse cleanly via `json.loads()` containing `ts_ns`, `level` (`"DEBUG"|"INFO"|"WARN"|"ERROR"`), `event`, and (when in request scope) `trace_id` and `span_id`.
2. **Non-Blocking Backpressure & Drop Accounting**
  - **Given** `stderr`/`stdout` is artificially blocked (full pipe buffer with no reader),
  - **When** 5,000 `POST /v1/search` requests execute with `BLOCKVECTOR_LOG_LEVEL=DEBUG`,
  - **Then** search reactors do not block on `sys_write`, `g_metric_logs_dropped` increments once the 1,024-slot ring fills, and search latency stays within normal bounds.
3. **Live Level Filtering (`SIGHUP` Integration)**
  - **Given** `g_cfg_log_level` changes from `INFO (1)` to `DEBUG (0)` via Story 4.4 `SIGHUP`,
  - **When** subsequent requests arrive,
  - **Then** `DEBUG` per-request JSON entries begin emitting immediately without restarting the process.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/telemetry/async_log.asm`; integrate final drain flush in `src/boot/drain_engine.asm`.
- **Target Syscalls:** `20` (`sys_writev` to `fd=1` or `fd=2`).
- **Cache-Line Separation:** Place `g_log_write_idx` and `g_log_read_idx` on separate 64-byte cache lines (`alignb 64`) in `.bss`.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T5.4.1 - Structured JSON Schema & Blocked-Pipe Non-Blocking Proof (`tests/v2/test_async_json_logs.py`)**
- **Action:** Capture `stderr` across boot, CRUD, search with `traceparent`, and `SIGTERM` shutdown, parsing every line with `json.loads()`; in a second test, redirect `stderr` to an un-drained OS pipe (`64KB` buffer) and fire 3,000 logged requests.
- **Assert:** Captured lines parse as valid JSON with expected fields and `trace_id`; in the blocked-pipe test, requests complete without hanging and `logs_dropped` increments accurately.

---

### Story 6.1: Formal OpenAPI 3.1 Spec (`/v1/...`) & Strict HTTP/1.1 Semantics (`openapi/v1.yaml`, `http_semantics.asm`)

**Epic:** API Contracts, Binary Hardening & Verifiable Supply Chain (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.5, Story 3.1, Story 3.3, Story 4.3.

#### 📝 Description
**As an** External API Consumer or SDK Generator,  
**I want** a formal, machine-validated OpenAPI 3.1 specification (`openapi/v1.yaml`) covering every `/v1/...` endpoint and strict HTTP/1.1 protocol semantics (`Host` header validation, `405 Method Not Allowed` with `Allow` header, `Keep-Alive` / `TCP_NODELAY`, and uniform JSON error envelopes),  
**So that** teams can generate type-safe clients in any language and integrate reliably without reading Assembly source code.

#### 🧠 Technical Context & Constraints
- **Contract-First OpenAPI 3.1 Specification (`openapi/v1.yaml`):**  
  Documents the complete v2.0.0 surface area:
  - `POST /v1/search` (`200`, `400`, `408`, `429`, `431`, `503`)
  - `POST /v1/vectors` (`201`, `400`, `408`, `429`, `431`, `503`)
  - `DELETE /v1/vectors/{id}` (`200`, `400`, `404`, `408`, `429`, `503`)
  - `POST /v1/admin/compact` (`200`, `409`, `503`)
  - `GET /v1/health/live` (`200`) and `GET /v1/health/ready` (`200`, `503`)
  - Global `traceparent` request/response header components and strict schema bounds (`dimensions`, `int8` range `[-127, 127]`, `top_k` `[1, 100]`).
- **RFC 9112 HTTP/1.1 Compliance & Uniform JSON Error Envelopes (`src/net/http_semantics.asm`):**
  1. **HTTP Version & `Host` Header Guard:** Require `HTTP/1.1\r\n` on the request line and presence of a `Host:` header (case-insensitive) anywhere in the header block; missing `Host:` returns `400 Bad Request`.
  2. **Explicit `405 Method Not Allowed`:** When a request matches a valid `/v1/...` path with an unsupported HTTP verb (e.g., `GET /v1/search` or `PUT /v1/vectors`), return `405 Method Not Allowed` including the exact `Allow:` header (`Allow: POST\r\n` or `Allow: POST, DELETE\r\n`).
  3. **Uniform Error Envelope:** Every `4xx` and `5xx` response emits `Content-Type: application/json` with body `{"error":{"code":"<ENUM>","message":"<STATIC_REASON>","trace_id":"<32_HEX>"}}`, exact `Content-Length`, and `Connection: close` on fatal framing errors (`400`, `408`, `431`) or `Connection: keep-alive` on recoverable errors (`404`, `405`, `429`, `503`).

#### ✅ Acceptance Criteria
1. **Valid OpenAPI 3.1 Specification (`openapi/v1.yaml`)**
  - **Given** `openapi/v1.yaml` in the repository root,
  - **When** linted and validated against the OpenAPI 3.1 JSON Schema (`openapi-spec-validator`),
  - **Then** validation must pass with zero errors and match 100% of live endpoints, status codes, headers, and JSON payloads.
2. **Strict HTTP/1.1 `Host`, `405 Allow`, and Error Envelope Enforcement (`src/net/http_semantics.asm`)**
  - **Given** raw TCP HTTP requests sent to BlockVector,
  - **When** `Host:` is omitted, an unsupported method hits `/v1/search`, or any `4xx`/`5xx` error occurs,
  - **Then** missing `Host:` must return `400 Bad Request`; `GET /v1/search` must return `405 Method Not Allowed` with `Allow: POST`; and every error response body must parse as valid JSON matching `{"error":{"code":...,"message":...,"trace_id":...}}`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `openapi/v1.yaml`, `src/net/http_semantics.asm`; update `src/routers/route_api.asm` and static `.rodata` error templates.
- **Keep-Alive Header Inspection:** Scan headers for `connection: close` (case-insensitive) to override default HTTP/1.1 persistent connection behavior cleanly.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T6.1.1 - OpenAPI 3.1 Contract & HTTP/1.1 Semantics Audit (`tests/v2/test_openapi_and_http.py`)**
- **Action:** Validate `openapi/v1.yaml` with `openapi-spec-validator`, then run automated contract tests verifying missing `Host:` (`400`), `GET /v1/search` (`405` + `Allow: POST`), `Connection: close` honoring, and JSON error envelope structure across all `4xx`/`5xx` codes.
- **Assert:** Zero schema validation errors; 100% of HTTP status codes, `Allow` headers, and JSON error payloads conform to `openapi/v1.yaml`.

---

### Story 6.2: Continuous Fuzzing Harness (HTTP/JSON FSM) & Chaos / Performance Regression Suite (`tests/v2/fuzz/`, `tests/v2/chaos_perf/`)

**Epic:** API Contracts, Binary Hardening & Verifiable Supply Chain (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Stories 2.5, 2.6, 3.1, 3.2, 3.3, 4.1, 4.3.

#### 📝 Description
**As a** Security & Performance Engineer,  
**I want** a coverage-guided fuzzing harness targeting the Assembly HTTP router and JSON FSM parsers alongside an automated chaos and performance regression suite,  
**So that** malformed inputs can never trigger buffer overflows or `SIGSEGV`s, and every code change is gated against latency, throughput, and crash-resilience SLAs.

#### 🧠 Technical Context & Constraints
- **In-Process Fuzz Target (`tests/v2/fuzz/fuzz_fsm_target.c` + Assembly Objects):**  
  Links `route_api.o`, `trace_ctx.o`, `http_semantics.o`, `handle_search.o`, and `handle_upsert.o` directly into an `AFL++` / `libFuzzer` harness (`LLVMFuzzerTestOneInput`) with stubbed backend hooks and canary guard pages (`mprotect(..., PROT_NONE)`) flanking the 64KB RX cage and `.bss` buffers. Any single-byte out-of-bounds read/write triggers an immediate `SIGSEGV` caught by the fuzzer.
- **Deterministic Chaos & Performance Regression Gate (`tests/v2/chaos_perf/run_gate.py`):**  
  Executes inside a resource-pinned Docker container (`--cpuset-cpus="0-3" --memory="128m"`) against a `100,000 × 1536` `int8` dataset:
  1. **Chaos Scenarios:** (a) Random `SIGKILL` during active `POST /v1/vectors` + `POST /v1/admin/compact` followed by crash-recovery verification; (b) `50%` tombstone churn + online compaction under live search load; (c) abrupt client TCP `RST` storms and `10,000` mutated fuzz inputs over live sockets.
  2. **Performance Regression Gate:** Measures steady-state latency and RSS over 10,000 queries (`top_k=10`), failing CI if `p50 > 2.5ms`, `p99 > 7.0ms`, `RSS > 36MB`, or `sys_brk` count `> 0`.

#### ✅ Acceptance Criteria
1. **Zero-Crash Fuzzing Harness (`tests/v2/fuzz/`)**
  - **Given** `fuzz_fsm_target` instrumented with guard-paged RX/TX buffers and seeded with valid/invalid HTTP + JSON corpus files,
  - **When** executed for `>= 1,000,000` mutated inputs in CI (`make fuzz-smoke`),
  - **Then** zero crashes (`SIGSEGV`, `SIGILL`, `SIGABRT`), zero guard-page violations, and zero hangs must occur.
2. **Automated Chaos & Performance SLA Gate (`tests/v2/chaos_perf/run_gate.py`)**
  - **Given** a release candidate `blockvector` binary running in a pinned 4-core container,
  - **When** `make test-chaos-perf` runs the full chaos + benchmark suite,
  - **Then** all crash-recovery assertions must pass with zero data loss, and `p50`, `p99`, and `RSS` must meet all hard SLA thresholds.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Files:** Create `tests/v2/fuzz/fuzz_fsm_target.c`, `tests/v2/fuzz/corpus/*`, `tests/v2/chaos_perf/run_gate.py`, and `Makefile` targets `fuzz-smoke` and `test-chaos-perf`.
- **Guard Pages:** Allocate `RX_SLOT_SIZE + 8192` via `mmap` and mark the leading and trailing `4096`-byte pages `PROT_NONE` to catch 1-byte underflows/overflows deterministically.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T6.2.1 - Guard-Paged Fuzz Campaign & Chaos/Perf Gate (`tests/v2/test_fuzz_and_chaos_gate.sh`)**
- **Action:** Run 100,000 guard-paged fuzz iterations over the HTTP/JSON FSMs, then execute `run_gate.py` (`SIGKILL` mid-compaction + 10k-query latency SLA check).
- **Assert:** Zero guard-page faults; `SIGKILL` recovery preserves 100% of committed vectors; `p99 < 7.0ms` and `RSS < 36MB`.

---

### Story 6.3: Verifiable Supply Chain — Reproducible Builds, Cryptographic Signatures & Breaking-Change Release Notes (`scripts/release_sign.sh`)

**Epic:** API Contracts, Binary Hardening & Verifiable Supply Chain (v2.0.0)  
**Estimate:** 3 Story Points  
**Dependencies:** Story 2.9, Story 2.10, Story 6.1, Story 6.2.

#### 📝 Description
**As an** Enterprise Security Officer or Platform Operator adopting BlockVector v2.0.0,  
**I want** deterministic, reproducible multi-arch binaries (`linux/amd64`, `linux/arm64`) accompanied by published `SHA256SUMS`, cryptographic signatures (`cosign` / GPG), a zero-dependency SBOM, and explicit breaking-change release notes,  
**So that** every artifact deployed in production can be cryptographically verified back to source before execution.

#### 🧠 Technical Context & Constraints
- **Bit-for-Bit Reproducible Assembly Builds:**  
  Because BlockVector compiles with zero `libc` and zero external libraries (`nasm` + `ld` on `amd64`, `aarch64-linux-gnu-as` + `ld` on `arm64`) using `--build-id=none` and pinned toolchain digests in `Dockerfile.builder`, building the same Git commit on two clean runners produces byte-identical ELF binaries.
- **Release Attestation Bundle (`dist/v2.0.0/`):**
  - `blockvector-linux-amd64` and `blockvector-linux-arm64` (stripped static ELFs; size is informational, no byte budget)
  - `SHA256SUMS`: Canonical SHA-256 manifest covering both ELF binaries and the multi-arch `FROM scratch` OCI image digest
  - `SHA256SUMS.sig` + `SHA256SUMS.pem` (or `SHA256SUMS.asc`): Detached cryptographic signature generated via Sigstore `cosign sign-blob` / GPG
  - `sbom-v2.0.0.cdx.json`: CycloneDX 1.5 SBOM attesting zero runtime dependencies (`zero-libc`, pure Assembly)
  - `RELEASE_NOTES_v2.0.0.md`: Structured changelog detailing all breaking changes from v1.0.0 (Go package & `.so` removal, `/v1/...` routes, strict JSON key ordering, La Roca PubSub telemetry) and copy-paste verification commands.

#### ✅ Acceptance Criteria
1. **Bit-Identical Reproducibility Check (`scripts/verify_reproducible.sh`)**
  - **Given** a tagged release commit (`v2.0.0`),
  - **When** built twice in isolated builder containers,
  - **Then** `sha256sum` digests of both `blockvector-linux-amd64` and `blockvector-linux-arm64` must match 100% bit-for-bit across builds.
2. **Signed Checksums, SBOM & Breaking-Change Documentation (`scripts/release_sign.sh`)**
  - **Given** a completed release build in `dist/`,
  - **When** `make release-bundle` executes,
  - **Then** it must emit `SHA256SUMS`, cryptographic signature artifacts, a valid CycloneDX JSON SBOM, and `RELEASE_NOTES_v2.0.0.md`, passing `sha256sum -c SHA256SUMS` and `cosign verify-blob` (or `gpg --verify`).

#### ⚙️ Implementation Notes (x86_64 & ARM64)
- **Target Files:** Create `scripts/release_sign.sh`, `scripts/verify_reproducible.sh`, `RELEASE_NOTES_v2.0.0.md`, and `.github/workflows/release.yml`.
- **Linker Determinism:** Enforce `--build-id=none -s -z max-page-size=0x1000` on both `x86_64` and `aarch64` link steps so no build-host timestamps or random UUIDs leak into ELF headers.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T6.3.1 - Reproducible Build & Cryptographic Verification Audit (`tests/v2/test_supply_chain.sh`)**
- **Action:** Run two clean builds of `blockvector-linux-amd64`, generate `SHA256SUMS`, sign with an ephemeral test key via `cosign`/`gpg`, and verify `sha256sum -c`, signature verification, and CycloneDX SBOM schema validity.
- **Assert:** Both builds produce identical SHA-256 hashes; `sha256sum -c` and signature verification exit `0`; SBOM validates cleanly with zero external library components.

---

---

# Epic 7: Concrete Zero-Copy SHM Data Plane & Shared-Nothing Sharding (v2.0.0)

### Story 7.1: Deterministic Shared-Nothing Sharding (`CRC32C(id) % N`) & Partition Ownership Guard (`sharding.asm`)

**Epic:** Concrete Zero-Copy SHM Data Plane & Shared-Nothing Sharding (v2.0.0)  
**Estimate:** 5 Story Points  
**Dependencies:** Story 2.1, Story 3.1, Story 6.1.

#### 📝 Description
**As a** Distributed Database Architect scaling BlockVector horizontally across a Concrete mesh,  
**I want** deterministic shared-nothing vector partitioning (`owner_shard = CRC32C(vector_id) % BLOCKVECTOR_SHARD_COUNT`) enforced consistently across both the Concrete SHM data plane and the HTTP `/v1/vectors` API,  
**So that** dataset RAM and WAL I/O scale linearly across nodes without cross-node coordination locks, shared storage, or duplicated vectors.

#### 🧠 Technical Context & Constraints
- **Twelve-Factor Shard Topology (`boot_env.asm`):**
  - `BLOCKVECTOR_SHARD_COUNT`: Total shards in the cluster (`1..16`, default `1` for single-node standalone operation).
  - `BLOCKVECTOR_SHARD_ID`: Zero-based ordinal of this instance (`0 .. BLOCKVECTOR_SHARD_COUNT - 1`, default `0`). Any out-of-range value (`SHARD_ID >= SHARD_COUNT` or `SHARD_COUNT > 16` or `SHARD_COUNT == 0`) fails fast at `_start` with `exit(1)`.
- **Cross-Arch Hardware Hash Routing (`compute_vector_shard`):**  
  To distribute sequential or power-of-two `vector_id` keys evenly without lookup tables, `sharding.asm` computes the Castagnoli hardware checksum over the 64-bit little-endian `vector_id` (`MOV EAX, 0xFFFFFFFF` -> `CRC32 RAX, RDI` -> `NOT EAX`, matching `CRC32CX` on `aarch64`) and divides unsigned 32-bit `EAX` by `g_cfg_shard_count` (`XOR EDX, EDX` / `DIV ECX`), yielding `EDX = owner_shard`.
- **Shared-Nothing Enforcement Rules:**
  1. **Concrete SHM Mutations (`OP_UPSERT` / `OP_DELETE`):** When Concrete replicates a mutation across all nodes' `/dev/shm/concrete.data`, every node evaluates `compute_vector_shard(vector_id)`. Only the owner node (`EDX == g_cfg_shard_id`) writes to `blockvector.wal`, mutates `g_id_index`, and writes its shard response slot; non-owner nodes ignore the command in registers (`O(1)`, zero syscalls).
  2. **HTTP Mutations (`POST /v1/vectors`, `DELETE /v1/vectors/{id}`):** When `g_cfg_shard_count > 1` and an HTTP client sends a mutation for a `vector_id` whose `owner_shard != g_cfg_shard_id`, the handler rejects it before touching `wal_buf` with `421 Misdirected Request`, emitting `X-Owner-Shard: <EDX>` and the standard Story 6.1 JSON error envelope (`code: "MISDIRECTED_SHARD"`).
  3. **Startup Recovery Guard (`recovery.asm`):** During WAL/snapshot replay when `g_cfg_shard_count > 1`, if any persisted record belongs to a foreign `owner_shard` (e.g., misconfigured `SHARD_ID` swap), boot aborts immediately with `exit(4)` to prevent silent split-brain corruption.

#### ✅ Acceptance Criteria
1. **Boot Topology Validation & Deterministic `CRC32C` Hash (`src/storage/sharding.asm`)**
  - **Given** `BLOCKVECTOR_SHARD_COUNT=4` and `BLOCKVECTOR_SHARD_ID=2`,
  - **When** `compute_vector_shard` evaluates 10,000 sequential 64-bit IDs (`1..10000`),
  - **Then** every ID must map deterministically to `[0..3]` with uniform distribution (~25% per shard) and bit-exact parity against Python/C reference `crc32c(struct.pack("<Q", vid)) % 4`;
  - **And** booting with `BLOCKVECTOR_SHARD_COUNT=4` and `BLOCKVECTOR_SHARD_ID=4` must terminate immediately with `exit(1)`.
2. **HTTP Foreign-Shard Guillotine (`421 Misdirected Request`)**
  - **Given** a node booted with `SHARD_COUNT=2, SHARD_ID=0`,
  - **When** `POST /v1/vectors` or `DELETE /v1/vectors/{id}` receives a `vector_id` hashing to shard `1`,
  - **Then** it must return `421 Misdirected Request` with header `X-Owner-Shard: 1` and leave `blockvector.wal` untouched.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/storage/sharding.asm`; hook `src/boot/boot_env.asm`, `src/storage/recovery.asm`, `src/handlers/handle_upsert.asm`, and `src/handlers/handle_delete.asm`.
- **Zero-Division Fast Path:** When `g_cfg_shard_count == 1` (default), `compute_vector_shard` returns `EAX = 0` immediately via `CMP dword [rel g_cfg_shard_count], 1` without executing `DIV`.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T7.1.1 - Shared-Nothing Partition Routing & Misdirected Guard (`tests/v2/test_sharding_guard.py`)**
- **Action:** Launch two BlockVector instances (`SHARD_COUNT=2`, `SHARD_ID=0` and `SHARD_ID=1`), route 200 vectors to both, verify `421` + `X-Owner-Shard` on mismatched HTTP writes, and inspect each shard's `blockvector.wal`.
- **Assert:** Each shard persists strictly its owned subset (`count_0 + count_1 == 200`, zero overlap); misconfigured `SHARD_ID=2` exits with code `1`; restarting Shard 0 with `SHARD_ID=1` on Shard 0's WAL aborts with code `4`.

---

### Story 7.2: Concrete SHM Zero-Copy Command & Vector Ingress Scanner (`"BVC2"`, 1ms `timerfd` & Chunked CRC32C) (`concrete_data_rx.asm`)

**Epic:** Concrete Zero-Copy SHM Data Plane & Shared-Nothing Sharding (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Story 2.5, Story 3.1, Story 5.2, Story 7.1.

#### 📝 Description
**As a** Co-Located Bare-Metal Microservice or Concrete Mesh Producer,  
**I want** to execute `UPSERT`, `DELETE`, and `SEARCH` operations by writing raw binary `int8` vectors and a 64-byte `"BVC2"` command descriptor directly into `/dev/shm/concrete.data` without HTTP, TCP, or JSON serialization,  
**So that** vector ingestion and similarity queries run at memory-bus speed while safely tolerating multi-block UDP mesh reordering and dimensions up to `4096`.

#### 🧠 Technical Context & Constraints
- **Opt-In Activation & Configurable Block Geometry (`boot_env.asm`):**
  - `BLOCKVECTOR_CONCRETE_DATA_ENABLED`: `0` (default, zero timers/SHM syscalls) or `1`.
  - `BLOCKVECTOR_CONCRETE_CMD_BLOCK`: Command descriptor block index (default `2`).
  - `BLOCKVECTOR_CONCRETE_PAYLOAD_BASE`: Starting block for raw `int8` vector bytes (default `3`).
  - `BLOCKVECTOR_CONCRETE_PAYLOAD_BLOCKS`: Contiguous 64-byte blocks reserved for vector payload per transfer (default `24` = `1,536` bytes, fitting a full `1536`-d `int8` vector in a single unchunked pass; valid range `1..48`).
  - **Boot Non-Overlap Guillotine:** At `_start`, the engine verifies that Block `0` (`OFFSET_DIRTY`), the Story 5.2 telemetry block (if `BLOCKVECTOR_TELEMETRY_MODE=concrete`, default `1`), `[CMD_BLOCK]`, `[PAYLOAD_BASE .. PAYLOAD_BASE + PAYLOAD_BLOCKS - 1]`, and the total response region `[RESP_BASE .. RESP_BASE + (SHARD_COUNT * RESP_BLOCKS) - 1]` (Story 7.3) are strictly disjoint and `<= ceiling` (`47` default for La Roca Grid coexistence; `63` when `BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS=1`). Any collision or bound breach aborts at boot with `exit(5)`.
- **64-Byte `"BVC2"` Command Block Layout (`shm_base + (CMD_BLOCK << 6)`):**
  - `[+0]` `cmd_crc32` (`u32`): Hardware `CRC32C` over bytes `[+4 .. +63]` of this block
  - `[+4]` `magic` (`u32`): `"BVC2"` (`0x32435642` LE)
  - `[+8]` `req_id` (`u64`): Non-zero request correlation stamp (`!= g_last_concrete_req_id`)
  - `[+16]` `op_code` (`u8`): `0x01 = OP_UPSERT`, `0x02 = OP_DELETE`, `0x03 = OP_SEARCH`
  - `[+17]` `target_shard` (`u8`): `0xFF = AUTO` (hash-owner on `UPSERT`/`DELETE`; all shards scatter-gather on `SEARCH`), or `0..15` to target one specific shard
  - `[+18]` `top_k` (`u8`): Requested Top-K hits on `OP_SEARCH`
  - `[+19]` `chunk_idx` (`u8`): `0`-based chunk index (`0` when `cfg_dimensions <= PAYLOAD_BLOCKS * 64`)
  - `[+20]` `chunk_count` (`u8`): Total chunks (`ceil(cfg_dimensions / (PAYLOAD_BLOCKS * 64))`, `1..64`)
  - `[+21]` `flags` (`u8`): Reserved (`0`)
  - `[+22]` `chunk_byte_len` (`u16`): Active vector bytes in `PAYLOAD_BLOCKS` for this chunk
  - `[+24]` `vector_id` (`u64`): Target 64-bit key (`OP_UPSERT` / `OP_DELETE`; `0` on `OP_SEARCH`)
  - `[+32]` `payload_crc32` (`u32`): Hardware `CRC32C` over `[PAYLOAD_BASE << 6]` for `chunk_byte_len` bytes
  - `[+36]` `full_vec_crc32` (`u32`): Hardware `CRC32C` over the complete assembled `int8[cfg_dimensions]` vector
  - `[+40..+63]` `reserved` (`24` bytes): Zero-padded
- **1ms `timerfd` Scanner & Mesh Out-of-Order Healing (`concrete_data_rx.asm`):**  
  1. Reactor 0 registers a `1 ms` `timerfd` (`sys_timerfd_create`, syscall `283`) in its `epoll` set.
  2. On each tick, it performs a stabilized AVX2 read (`VMOVDQA` double-read + `LFENCE` compare) of `CMD_BLOCK`. If `magic != "BVC2"`, `req_id == 0`, `req_id == g_last_concrete_req_id`, or `cmd_crc32` mismatches, it returns immediately.
  3. For `OP_UPSERT` and `OP_SEARCH`, it validates `int8` byte bounds (rejecting `-128` / `0x80` to preserve SIMD lane safety) and computes `calculate_crc32` over the `PAYLOAD_BLOCKS` window. **Out-of-Order Mesh Guard:** Because Concrete replicates 64B blocks as separate UDP datagrams, `CMD_BLOCK` can arrive microseconds ahead of trailing payload blocks. If `payload_crc32` does not match yet, Reactor 0 does **not** advance `g_last_concrete_req_id`, allowing the next 1 ms tick to retry cleanly until all payload blocks arrive (expiring after `50` ticks = `50ms` as `BAD_REQUEST`).
  4. Once `payload_crc32` matches, the chunk is copied into 64-byte-aligned `.bss` `g_concrete_vec_stage` (`4096` bytes), advancing `g_last_concrete_req_id`. On intermediate chunks (`chunk_idx + 1 < chunk_count`), it emits `CHUNK_ACK`; on the final chunk, it verifies `full_vec_crc32` and dispatches directly to `wal.asm` or `worker_pool.asm`.

#### ✅ Acceptance Criteria
1. **Boot Block-Map Overlap Guillotine**
  - **Given** `BLOCKVECTOR_CONCRETE_DATA_ENABLED=1`,
  - **When** any configured block (`CMD_BLOCK`, `PAYLOAD` range, `RESP` range, or `TELEMETRY` block) overlaps another range, touches Block `0`, or exceeds `47` (without `ALLOW_GRID_BLOCKS=1`),
  - **Then** the binary must log an explicit geometry conflict to `stderr` and abort at boot with `exit(5)`.
2. **Zero-HTTP Single-Pass & Multi-Chunk Vector Ingestion**
  - **Given** a running instance (`dims=1536` single-chunk, and `dims=3072` 2-chunk),
  - **When** a local process writes quantized `int8` bytes into `PAYLOAD_BLOCKS` and commits a valid `"BVC2"` `OP_UPSERT` descriptor into `CMD_BLOCK`,
  - **Then** BlockVector must ingest and persist the vector to `blockvector.wal` within `< 2ms` with zero TCP traffic and zero `sys_brk` calls.
3. **UDP Mesh Out-of-Order Payload Healing**
  - **Given** a producer writes `CMD_BLOCK` (`req_id = 99`) **before** writing the final payload block (`10ms` simulated delay),
  - **When** the 1 ms `timerfd` scanner ticks during the partial window,
  - **Then** it must defer execution while `payload_crc32` mismatches and execute the operation cleanly as soon as the final payload block lands, without corrupting the index or double-executing `req_id = 99`.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/concrete/concrete_data_rx.asm`, `src/concrete/concrete_geom.asm`; integrate `timerfd` in `src/net/epoll_loop.asm` (Reactor 0 only) and env vars in `src/boot/boot_env.asm`.
- **Target Syscalls:** `283` (`sys_timerfd_create`: `CLOCK_MONOTONIC=1`, `TFD_NONBLOCK | TFD_CLOEXEC`), `286` (`sys_timerfd_settime`).
- **SIMD `-128` Clamp/Guard:** Scan staging vector with AVX2 `VPCMPEQB` against broadcast `0x80` (`-128`) in `cfg_dimensions / 32` cycles before dispatching to `wal.asm` or `worker_pool.asm`.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T7.2.1 - Zero-Copy SHM Ingestion, Chunking & Delayed-Block Healing (`tests/v2/test_concrete_data_rx.py`)**
- **Action:** Map `/dev/shm/concrete.data` from Python `mmap`, test boot failures on overlapping block configs, perform 100 `OP_UPSERT` (`1536d`), 10 `OP_DELETE`, a 2-chunk `3072d` `OP_UPSERT`, and a delayed-payload write (`CMD_BLOCK` written 8ms before payload block 23), then verify state via `POST /v1/search` and `blockvector.wal` inspection.
- **Assert:** Overlapping configs exit with `5`; all 90 surviving `1536d` vectors and the `3072d` vector are persisted in `blockvector.wal` and queryable with exact scores; delayed-payload request succeeds cleanly once completed.

---

### Story 7.3: Configurable Per-Shard Concrete SHM Response Mailbox, Scatter-Gather Top-K & Multi-Bit `OFFSET_DIRTY` Wake-Up (`concrete_data_tx.asm`)

**Epic:** Concrete Zero-Copy SHM Data Plane & Shared-Nothing Sharding (v2.0.0)  
**Estimate:** 8 Story Points  
**Dependencies:** Story 2.4, Story 5.2, Story 7.1, Story 7.2.

#### 📝 Description
**As a** Co-Located Consumer or Multi-Node Scatter-Gather Client reading `/dev/shm/concrete.data`,  
**I want** each BlockVector shard to serialize binary acknowledgments and Top-K search hits into a configurable per-shard window (`BLOCKVECTOR_CONCRETE_RESP_BLOCKS`, defaulting to `3` blocks = up to `11` naturally aligned hits), atomically mark all response blocks in `OFFSET_DIRTY`, and wake Concrete on `CONCRETE_PORT + 1`,  
**So that** response sizing adapts to diverse workloads while multi-shard vector searches return collision-free binary results across the Concrete mesh in microseconds.

#### 🧠 Technical Context & Constraints
- **Configurable Per-Shard Response Reservation (`boot_env.asm`):**
  - `BLOCKVECTOR_CONCRETE_RESP_BASE`: First block of the response region (default `27`).
  - `BLOCKVECTOR_CONCRETE_RESP_BLOCKS`: Contiguous 64-byte blocks owned **per shard** (default **`3`** blocks = `192` bytes; valid range `1..16`).
  - Shard $S \in [0 .. \text{SHARD\_COUNT}-1]$ owns exclusively blocks:
    $$\text{start\_block}(S) = \text{RESP\_BASE} + (S \times \text{RESP\_BLOCKS})$$
  - With defaults (`CMD=2`, `PAYLOAD=3..26` for `1536d`, `RESP_BASE=27`, `RESP_BLOCKS=3`), up to **7 shards** (`blocks 27..47`) operate concurrently without touching La Roca Grid (`48..63`), or up to **12 shards** (`blocks 27..62`) with `BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS=1`.
- **16-Byte Aligned Self-Validating Response Frame (`RESP_BLOCKS * 64` bytes):**  
  Both the header (`16` bytes) and every hit entry (`16` bytes) are 16-byte aligned so no 64-bit `vector_id` ever straddles a 64-byte Concrete block boundary on `x86_64` or `ARM64`, yielding capacity:
  $$\text{MAX\_SHM\_TOPK} = (\text{RESP\_BLOCKS} \times 4) - 1$$
  (`1` block = `3` hits; `2` blocks = `7` hits; **`3` blocks default = `11` hits**, covering standard `top_k = 10`; `4` blocks = `15` hits; `8` blocks = `31` hits).
  - **Header (`[+0 .. +15]`):**
    - `[+0]` `resp_crc32` (`u32`): Hardware `CRC32C` over `[+4 .. (RESP_BLOCKS * 64) - 1]` — written **last** so readers validate multi-block consistency in one pass
    - `[+4]` `status` (`u8`): `0=OK`, `1=NOT_FOUND`, `2=BAD_REQUEST` (e.g., `top_k == 0` or `top_k > MAX_SHM_TOPK`), `3=CAPACITY_EXCEEDED`, `4=CHUNK_ACK`
    - `[+5]` `shard_id` (`u8`): Emitting `g_cfg_shard_id`
    - `[+6]` `hit_count` (`u8`): Populated hits (`0..MAX_SHM_TOPK`)
    - `[+7]` `op_code` (`u8`): Echoed `0x01 | 0x02 | 0x03`
    - `[+8]` `req_id` (`u64`): Echoed `req_id` from `"BVC2"` Command Block
  - **Payload for `OP_SEARCH` (`[+16 ..]`):** `hit_count` × 16-byte structs (`[+0]` `vector_id: u64` resolved via `g_slot_to_id`, `[+8]` `score: i32`, `[+12]` `reserved: u32 = 0`) sorted strictly descending by `score`, remaining bytes zero-padded.
  - **Payload for `OP_UPSERT` / `OP_DELETE` (`[+16 ..]`):** `[+16]` `committed_lsn` (`u64`), `[+24]` `vector_id` (`u64`), `[+32]` `live_vectors` (`u32`), remaining bytes zero-padded.
- **Atomic Multi-Block Dirty Commit & Loopback Wake-Up:**  
  1. Stage the full `RESP_BLOCKS * 64` response in `.bss` (`rep stosb` zero-pad -> populate header/body -> compute `resp_crc32` at `[+0]`).
  2. Copy to `shm_base + (my_resp_start_block << 6)` (`rep movsq`), execute `SFENCE`.
  3. Compute 64-bit mask `(((1ULL << RESP_BLOCKS) - 1) << my_resp_start_block)` and set all dirty bits atomically in one instruction: `LOCK OR qword [shm_base + 8], RAX` (`OFFSET_DIRTY`).
  4. Send a 1-byte `"!"` UDP datagram (`sys_sendto` with `MSG_DONTWAIT`) to `127.0.0.1:(CONCRETE_PORT + 1)`.

#### ✅ Acceptance Criteria
1. **Configurable `RESP_BLOCKS` Capacity & Bounds Enforcement (`src/concrete/concrete_data_tx.asm`)**
  - **Given** default `BLOCKVECTOR_CONCRETE_RESP_BLOCKS=3` (`MAX_SHM_TOPK = 11`) or custom `RESP_BLOCKS=1` (`MAX_SHM_TOPK = 3`) / `RESP_BLOCKS=5` (`MAX_SHM_TOPK = 19`),
  - **When** an `OP_SEARCH` command requests `top_k <= MAX_SHM_TOPK`,
  - **Then** the shard must write the exact sorted `{vector_id, score}` hits, sign bytes `[+4 .. end]` with hardware `CRC32C` at `[+0]`, set the exact `RESP_BLOCKS` bit range in `OFFSET_DIRTY`, and send a 1-byte UDP wake-up to `CONCRETE_PORT + 1`;
  - **And** if `top_k == 0` or `top_k > MAX_SHM_TOPK`, it must emit `status = 2 (BAD_REQUEST)` with `hit_count = 0` without waking SIMD workers.
2. **Collision-Free Multi-Shard Scatter-Gather Search**
  - **Given** 3 shared-nothing BlockVector shards (`SHARD_COUNT=3`, `SHARD_ID=0,1,2`, `RESP_BASE=27`, `RESP_BLOCKS=3`) sharing a Concrete SHM slab/mesh across 900 partitioned vectors,
  - **When** a single `"BVC2"` `OP_SEARCH` (`target_shard = 0xFF`, `top_k = 10`) is written to `CMD_BLOCK=2` and `PAYLOAD=3..26`,
  - **Then** Shard 0 writes blocks `27..29`, Shard 1 writes blocks `30..32`, and Shard 2 writes blocks `33..35` concurrently with zero overlap;
  - **And** merging the three `CRC32C`-verified shard responses yields the exact global Top-10 vectors bit-for-bit identical to a single-node reference scan.

#### ⚙️ Implementation Notes (x86_64 Linux ABI)
- **Target Subroutines:** Create `src/concrete/concrete_data_tx.asm`; wire completion callbacks from `src/concrete/concrete_data_rx.asm`.
- **Target Syscalls:** `44` (`sys_sendto` with `MSG_DONTWAIT = 0x40` reusing the non-blocking loopback UDP socket).
- **Anti-Torn Commit Order:** Copy bytes `[+4 .. end]` to SHM first, execute `SFENCE`, store `dword [shm_slot + 0], eax` (`resp_crc32`), execute `SFENCE`, then `LOCK OR [shm_base + 8], rdx` so any polling SHM reader verifying `resp_crc32` + `req_id` observes a complete multi-block snapshot.

#### 🧪 Test Suite & Harness (TDD - Pre-Implementation)
**T7.3.1 - Configurable `RESP_BLOCKS` & Multi-Bit `OFFSET_DIRTY` Audit (`tests/v2/test_concrete_resp_mailbox.py`)**
- **Action:** Test `RESP_BLOCKS=1` (`top_k=3` passes, `top_k=4` returns `status=2`), default `RESP_BLOCKS=3` (`top_k=10` and `11` pass, `top_k=12` returns `status=2`), and `RESP_BLOCKS=4` (`top_k=15` passes), inspecting `OFFSET_DIRTY` at byte `+8` and UDP `PORT+1` wake-up packets.
- **Assert:** `OFFSET_DIRTY` matches exact multi-bit mask `((1 << RESP_BLOCKS) - 1) << 27`; `resp_crc32` validates cleanly across all `RESP_BLOCKS * 64` bytes; zero heap syscalls occur.

**T7.3.2 - 3-Shard Shared-Nothing Scatter-Gather E2E (`tests/v2/test_concrete_sharded_e2e.py`)**
- **Action:** Boot 3 BlockVector processes (`SHARD_COUNT=3`, `SHARD_ID=0,1,2`) attached to a shared `/dev/shm/concrete.data` slab, ingest 600 vectors via Concrete `OP_UPSERT`, delete 30 vectors via Concrete `OP_DELETE`, execute 50 `OP_SEARCH` (`top_k=10`, `target_shard=0xFF`) queries, and merge blocks `27..29`, `30..32`, and `33..35`.
- **Assert:** Each vector lives on exactly one shard (`sum(live_vectors) == 570`); deleted IDs never appear; merged Top-10 results match NumPy ground-truth `int32` dot products across all 50 queries.
