.PHONY: setup run-cli run-server clean build-v2 test-v2 docker-test-v2 \
        unit-tests fuzz-smoke test-chaos-perf release-bundle test-supply-chain

# Garantiza que la carpeta exista antes de cualquier comando de Docker
setup:
	mkdir -p data
	python3 tests/v2/fixtures/gen_vectors.py --out data/blockvector.bin

run-server:
	docker compose -f deployments/docker-compose.yaml up -d server

clean:
	rm -rf data/*.bin

# ---------------------------------------------------------------------------
# BlockVector v2.0.0 — Bare-metal pure NASM build (zero-libc static ELF)
# ---------------------------------------------------------------------------
NASM        := nasm
NASMFLAGS_V2 := -f elf64 -Isrc/include/
V2_INCS     := src/include/syscalls.inc src/include/config.inc \
               src/include/reload_keys.inc src/include/http_errors.inc \
               src/include/http_error_strings.inc
V2_SRCS     := src/boot/entry.asm src/boot/boot_env.asm src/boot/boot_env_parse.asm \
               src/boot/boot_env_log.asm src/boot/boot_env_value.asm \
               src/boot/signal_shutdown.asm src/boot/boot_env_telemetry.asm \
               src/boot/boot_env_interval.asm src/boot/boot_env_store.asm \
               src/boot/boot_env_compact.asm \
               src/boot/boot_env_obs.asm \
               src/boot/boot_env_obs_id.asm \
               src/boot/boot_env_concrete.asm \
               src/boot/boot_env_concrete_block.asm \
               src/boot/boot_env_shard.asm \
               src/boot/boot_env_concrete_data.asm \
               src/boot/boot_env_concrete_mailbox.asm \
               src/boot/boot_env_log_output.asm \
               src/boot/ops/boot_env_backpressure.asm \
               src/boot/ops/boot_env_watchdog.asm \
               src/boot/ops/boot_env_reload.asm \
               src/boot/drain/drain_engine.asm \
               src/boot/reload/runtime_parse.asm \
               src/boot/reload/runtime_apply.asm \
               src/boot/reload/runtime_commit.asm \
               src/boot/reload/runtime_enum.asm \
               src/boot/reload/reload_wakeup.asm \
               src/boot/reload/hot_reload.asm \
               src/security/security.asm \
               src/storage/mmap_store.asm src/storage/live_store.asm \
               src/storage/live_index.asm \
               src/storage/sharding.asm \
               src/storage/id_index.asm src/storage/id_index_mutate.asm \
               src/storage/wal.asm src/storage/wal_open.asm \
               src/storage/wal_sync.asm \
               src/storage/store_upsert.asm src/storage/store_delete.asm \
               src/storage/recovery/snapshot_hdr.asm src/storage/recovery/snap_commit.asm \
               src/storage/recovery/recovery.asm src/storage/recovery/recovery_scan.asm \
               src/storage/recovery/recovery_replay.asm \
               src/storage/recovery/recovery_rebuild.asm \
               src/storage/recovery/wal_truncate.asm \
               src/storage/compact/compactor.asm src/storage/compact/compact_copy.asm \
               src/storage/compact/compact_tick.asm \
               src/simd/cpuid_guard.asm src/simd/kernel_avx2.asm src/simd/quantize_avx2.asm \
               src/engine/worker_pool.asm src/engine/cpu_pin.asm src/engine/scan_topk.asm \
               src/engine/scan_loop.asm src/engine/merge_heaps.asm \
               src/engine/topk_heap.asm \
               src/net/reactor.asm src/net/reactor_loop.asm src/net/reactor_events.asm \
               src/net/rx_cage.asm \
               src/net/http_out.asm src/net/http_framing.asm \
               src/net/http_trace.asm src/net/http_trace_wrap.asm \
               src/net/semantics/http_validate.asm \
               src/net/semantics/http_error.asm \
               src/net/semantics/http_error_body.asm \
               src/net/semantics/http_append_allow.asm \
               src/net/backpressure.asm src/net/http_reject.asm \
               src/net/conn/conn_meta.asm src/net/conn/conn_finish.asm \
               src/net/conn/conn_reader.asm src/net/conn/conn_watchdog.asm \
               src/net/conn/conn_sock_timeouts.asm \
               src/net/conn/keepalive_scan.asm \
               src/net/shutdown_ack.asm \
               src/telemetry/metrics.asm src/telemetry/pubsub_metrics.asm \
               src/telemetry/pubsub_frame.asm src/telemetry/pubsub_socket.asm \
               src/telemetry/red_counters.asm src/telemetry/red_percentile.asm \
               src/telemetry/red_snapshot.asm src/telemetry/proc_stats.asm \
               src/telemetry/format_metrics_json.asm \
               src/telemetry/concrete_init.asm src/telemetry/concrete_socket.asm \
               src/telemetry/concrete_publish.asm \
               src/telemetry/trace_ctx.asm src/telemetry/trace_validate.asm \
               src/telemetry/trace_mint.asm \
               src/telemetry/async_log.asm src/telemetry/log_emit.asm src/telemetry/log_format.asm \
               src/telemetry/log_flush.asm \
               src/concrete/concrete_geom.asm src/concrete/concrete_timer.asm \
               src/concrete/concrete_cmd_read.asm src/concrete/concrete_cmd_valid.asm \
               src/concrete/concrete_payload.asm src/concrete/concrete_dispatch.asm \
               src/concrete/concrete_mutation.asm src/concrete/concrete_query.asm \
               src/concrete/concrete_data_tick.asm \
               src/concrete/tx/concrete_data_tx.asm src/concrete/tx/tx_commit.asm \
               src/routers/route_api.asm src/routers/path_classify.asm \
               src/routers/route_fallback.asm \
               src/handlers/handle_search.asm src/handlers/handle_health.asm \
               src/handlers/format_search.asm src/handlers/format_results.asm \
               src/util/itoa_fast.asm src/util/parse_u64.asm \
               src/handlers/search_fsm.asm src/handlers/query_array_scan.asm \
               src/handlers/parse_float32.asm src/handlers/parse_exponent.asm \
               src/handlers/json_util.asm \
               src/handlers/mutations/vector_fsm.asm \
               src/handlers/mutations/handle_upsert.asm \
               src/handlers/mutations/handle_delete.asm \
               src/handlers/mutations/send_misdirected.asm \
               src/handlers/mutations/format_mutation.asm \
               src/handlers/mutations/send_unavailable.asm \
               src/handlers/mutations/handle_compact.asm \
               src/handlers/mutations/format_compact.asm
BUILD_DIR   ?= build/v2
BIN_DIR     ?= bin
V2_OBJS     := $(patsubst src/%.asm,$(BUILD_DIR)/%.o,$(V2_SRCS))

build-v2: $(V2_OBJS)
	@mkdir -p $(BIN_DIR)
	ld -m elf_x86_64 -nostdlib -s --build-id=none -z max-page-size=0x1000 -z noseparate-code -o $(BIN_DIR)/blockvector $(V2_OBJS)
	@echo "$(BIN_DIR)/blockvector built (static, zero-libc)."

# Story 2.9: the ONLY production build path — pure nasm + ld, zero toolchains.
build: build-v2

$(BUILD_DIR)/%.o: src/%.asm $(V2_INCS)
	@mkdir -p $(dir $@)
	$(NASM) $(NASMFLAGS_V2) $< -o $@

unit-tests:
	bash tests/run_unit_tests.sh

# ---------------------------------------------------------------------------
# Story 6.2: guard-paged HTTP/JSON FSM fuzz campaign (foreground, no daemon).
# ---------------------------------------------------------------------------
FUZZ_CC       ?= cc
FUZZ_CFLAGS   ?= -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
FUZZ_ITERS    ?= 1000000
FUZZ_CORPUS   := $(wildcard tests/v2/fuzz/corpus/*)
FUZZ_OBJS     := build/v2/net/http_framing.o build/v2/net/semantics/http_validate.o \
                 build/v2/routers/path_classify.o build/v2/telemetry/trace_validate.o \
                 build/v2/handlers/search_fsm.o build/v2/handlers/query_array_scan.o \
                 build/v2/handlers/parse_float32.o build/v2/handlers/parse_exponent.o \
                 build/v2/handlers/json_util.o build/v2/handlers/mutations/vector_fsm.o \
                 build/v2/simd/quantize_avx2.o build/v2/util/parse_u64.o

fuzz-smoke: $(FUZZ_OBJS)
	$(FUZZ_CC) $(FUZZ_CFLAGS) -no-pie -DFUZZ_STANDALONE tests/v2/fuzz/fuzz_fsm_target.c $(FUZZ_OBJS) -o build/v2/fuzz_fsm_target
	./build/v2/fuzz_fsm_target -runs=$(FUZZ_ITERS) $(FUZZ_CORPUS)

test-chaos-perf:
	python3 tests/v2/chaos_perf/run_gate.py

release-bundle:
	bash scripts/release_sign.sh

test-supply-chain:
	bash tests/v2/test_supply_chain.sh

test-v2: build-v2
	bash tests/v2/run_v2_tests.sh

docker-test-v2:
	docker build -t blockvector-v2-tests -f tests/v2/Dockerfile .
	docker run --rm --security-opt seccomp=unconfined blockvector-v2-tests

# Full integration stack: real La Roca PubSub broker + suite (docker compose,
# internal network, deterministic pre/post cleanup per AGENTS.md).
docker-test-integration:
	docker compose -f tests/docker-compose.test.yml -p laroca-test down -v --remove-orphans 2>/dev/null || true
	docker compose -f tests/docker-compose.test.yml -p laroca-test up --build --abort-on-container-exit --exit-code-from tests; RC=$$?; \
	docker compose -f tests/docker-compose.test.yml -p laroca-test down -v --remove-orphans 2>/dev/null || true; exit $$RC
