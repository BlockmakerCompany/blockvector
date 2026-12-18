# Testing Strategy — BlockVector v2.0.0 (bare-metal)

This document describes the proven recipes behind the v2 test harness. It
implements the execution boundaries mandated by the root `AGENTS.md`.

## 1. Test layers

| Layer | Where it runs | Scope | Entry point |
|-------|---------------|-------|-------------|
| **Unit (`*_test.c`)** | Host, foreground, artifacts in `/tmp` auto-cleaned | Pure modules only: in-memory parsers, heaps, SIMD math. No sockets, no daemons | `tests/run_unit_tests.sh [path]` / `make unit-tests` |
| **Integration (`tests/v2/test_*.sh|py`)** | Host locally and **inside Docker** (canonical) | Boot chain, syscalls via `strace`, binary audits, HTTP plane, concurrency | `tests/v2/run_v2_tests.sh` / `make test-v2` |
| **Docker harness** | `docker run --rm` container, nothing survives | Same suite against the packaged toolchain | `make docker-test-v2` |

## 2. Docker harness

- Image: `tests/v2/Dockerfile` — `alpine:3.20` + `nasm binutils gcc musl-dev
  make python3 strace` (the exact recipe a CI box needs).
- Run: `make docker-test-v2` (builds `blockvector-v2-tests`, runs with
  `--security-opt seccomp=unconfined` so `sched_setaffinity`/`clone` work).
- The container builds `bin/blockvector` itself: **no host binaries cross the
  boundary**, which keeps the suite reproducible.

## 3. Process hygiene (hard rule)

No test may leave a process running after it exits:

- Integration scripts boot the engine as a **background job of the script
  itself** and always install `trap 'kill ... ; rm -rf ...' EXIT`.
- Engine runs that must terminate by themselves use the bench hook
  (`BLOCKVECTOR_BENCH_QUERIES=N`) which performs N parallel scans and exits 0.
- Everything else is killed explicitly inside the script; `wait` only on
  children we own.

## 4. Suite map (T-numbers, as proven by `run_v2_tests.sh`)

| Test | Story | What it proves |
|------|-------|----------------|
| `test_elf_purity.sh` (T2.1.1) | 2.1 | Static zero-libc ELF: no `NEEDED`, no `PT_INTERP` |
| `test_boot_env.sh` (T2.1.2) | 2.1 | envp overrides; invalid dims/port → exit 1; bind audit |
| `test_mmap_geometry.sh` (T2.2.1) | 2.2 | corrupt/empty/missing dataset → exit 2, zero sockets |
| `test_mmap_boot.sh` (T2.2.2) | 2.2 | exact 4-syscall boot (openat/fstat/mmap/close) < 200µs |
| `test_simd_parity.sh` (T2.3.1) | 2.3 | 10,128 dots bit-exact vs scalar; callee-saved sentinels intact |
| `test_worker_affinity.sh` (T2.4.1) | 2.4 | W tasks pinned 1:1; zero thread spawns across 5,000 queries |
| `test_tcp_cage.sh` + `.py` (T2.5.1) | 2.5 | 18KB fragmented → 200; 70KB → 400; legacy → 404 |
| `test_reuseport_reactors.sh` (T2.5.2) | 2.5 | ≥2 SO_REUSEPORT sockets; 2,000 connections clean |
| `test_pubsub_red_metrics.sh` + `.py` (T5.1.1) | 5.1 | `none` is syscall-silent; RED JSON on real PubSub 2.0.0; broker outage isolated |
| `test_concrete_telemetry.sh` + `.py` (T5.2.1) | 5.2 | `"BVM2"` slot, `OFFSET_DIRTY`, `PORT+1` wake-up, DRAINING, exit-5 geometry |
| `test_w3c_traceparent.sh` + `.py` (T5.3.1) | 5.3 | trace echo + child span; absent/zero/uppercase -> fresh root; 400 carries trace |
| `test_async_json_logs.sh` + `.py` (T5.4.1) | 5.4 | JSON log schema, SIGHUP live level, blocked pipe drops instead of stalling |
| `test_openapi_and_http.sh` + `.py` (T6.1.1) | 6.1 | OpenAPI 3.1 spec valid; missing Host -> 400, wrong verb -> 405 + exact Allow, uniform error envelope, Connection: keep-alive honored |
| `test_fuzz_and_chaos_gate.sh` (T6.2.1) | 6.2 | Guard-paged HTTP/JSON FSM fuzz campaign; SIGKILL recovery, tombstone churn + compaction, RST/fuzz storm, p50/p99/RSS/brk gate |
| `test_supply_chain.sh` (T6.3.1) | 6.3 | Two isolated builds byte-identical; signed SHA256SUMS verifies in a fresh GPG home; CycloneDX 1.5 SBOM with zero runtime components; breaking-change notes |
| `test_sharding_guard.sh` + `.py` (T7.1.1) | 7.1 | CRC32C owner routing; 421 + `X-Owner-Shard`; per-shard WAL disjoint; exit 1/4 topology guards |
| `test_concrete_data_rx.sh` + `.py` (T7.2.1) | 7.2 | `"BVC2"` SHM ingress, 2-chunk staging, delayed-payload healing, `-128` reject, WAL audit, block-map exit 5 |
| `test_concrete_resp_mailbox.sh` + `.py` (T7.3.1) | 7.3 | `RESP_BLOCKS` capacity bounds, exact `OFFSET_DIRTY` mask, mailbox CRC32C, `PORT+1` wake-up |
| `test_concrete_sharded_e2e.sh` + `.py` (T7.3.2) | 7.3 | 3-shard scatter-gather; live sum 570; merged Top-10 vs exact int32 ground truth; WAL ownership disjoint |

## 4b. Integration stack (real services)

`tests/docker-compose.test.yml` (project `laroca-test`) runs the suite on an
internal network with the REAL La Roca Micro-PubSub 2.0.0 broker and the REAL
Concrete 2.0.0 agent (shared `/dev/shm` volume). PubSub Slot v2 geometry needs
`ROCK_MSG_SIZE=1024` for the telemetry JSON. No host ports, no mocks:

```bash
make docker-test-integration   # up --build, then down -v --remove-orphans
```

## 5. Debugging recipes (proven during development)

- **Syscall census:** `strace -f -e trace=<calls> -o file ./bin/blockvector`
  — the engines make so few syscalls that the trace *is* the spec.
- **Latency:** `strace -T -e trace=openat,fstat,mmap,close` + awk sum
  (`LC_ALL=C` mandatory: mawk mis-parses decimals under comma locales).
- **Crash isolation:** signals appear in strace logs as
  `--- SIGSEGV {si_code=SI_KERNEL ...} ---`; unprefixed lines = master thread.
- **State inspection:** `gdb -batch -ex run -ex "info registers ..." --
  ./bin/blockvector` works because the binary is static and tiny.
- **Known-answer datasets:** craft inputs with predictable top-K (e.g. one
  vector of `127`s) and assert `g_final_results` via gdb.
