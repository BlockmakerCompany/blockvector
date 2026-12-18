; ============================================================================
; BlockVector v2.0.0 — src/include/config.inc
; ----------------------------------------------------------------------------
; Twelve-Factor configuration constants and global config slot layout.
; The actual cfg_* storage lives in .data (src/boot/boot_env.asm).
; ============================================================================
%ifndef BLOCKVECTOR_CONFIG_INC
%define BLOCKVECTOR_CONFIG_INC

; --- Hard geometry limits ---------------------------------------------------
%define MAX_DIMENSIONS     4096       ; absolute ceiling for BLOCKVECTOR_DIMENSIONS
%define AVX2_LANE_WIDTH      32       ; dimensions MUST be a multiple of 32

; --- Worker pool geometry (Story 2.4) ----------------------------------------
%define MAX_WORKERS          64       ; cap on detected hardware threads
%define MASTER_CTX_ID        MAX_WORKERS ; dedicated master heap slot (no reactor uses it)
%define MAX_TOPK            100       ; Top-K ceiling
%define DEFAULT_TOPK          5       ; v1.0.0 default K
%define CHUNK_SIZE          256       ; vectors claimed per LOCK XADD stride
%define WORKER_STACK_SIZE  16384      ; 16KB static stack per worker
%define WC_STRIDE          1024       ; worker_ctx stride (16 x 64B lines)
%define WC_HEAP_COUNT         0       ; dd: valid heap entries
%define WC_HEAP               8       ; entries: {score dd, index dd} x MAX_TOPK
%define ENTRY_SIZE            8

; clone() flags: CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD
%define CLONE_THREAD_FLAGS  0x00010F00

; --- Reactor plane (Story 2.5) ------------------------------------------------
%define MAX_CONNS           256       ; RX cage slot count (fd ceiling)
%define RX_SLOT_SIZE       65536      ; 64KB per-connection cage slot
%define REACTOR_EV_MAX       64       ; epoll events per wait
%define REACTOR_EV_TIMEOUT    1       ; epoll_wait timeout (ms) — scan dispatch
%define LISTEN_BACKLOG      512

%define SOCK_STREAM           1
%define SOCK_DGRAM            2
%define SOCK_NONBLOCK      0x800
%define SOCK_CLOEXEC      0x80000
%define MSG_DONTWAIT      0x40    ; UDP wake-up: never blocks a reactor
%define AF_INET               2
%define SOL_SOCKET            1
%define SO_REUSEADDR          2
%define SO_REUSEPORT         15
%define IPPROTO_TCP           6
%define TCP_NODELAY           1
%define EPOLLIN               1
%define EPOLLERR              8
%define EPOLLHUP             16
%define EPOLL_CTL_ADD         1

%define EAGAIN               11       ; -errno returned by syscalls
%define EINPROGRESS         115       ; connect(2) pending on a nonblocking socket

; --- /search FSM (Story 2.6) ---------------------------------------------------
%define MAX_SIG_DIGITS       18       ; digits per number (float32-safe cap)

; --- /search serializer (Story 2.7) ---------------------------------------------
%define CLOCK_MONOTONIC       1       ; Linux clock id (latency stamp)
%define TX_BODY_BUF_SIZE   8192       ; Top-K JSON scratchpad (fits 100 entries)
%define TX_HDR_BUF_SIZE    256        ; HTTP header scratchpad

; --- Live store & WAL (Story 3.1) ----------------------------------------------
%define MAX_VECTORS_CEILING 1000000   ; BLOCKVECTOR_MAX_VECTORS absolute cap
%define TOMBSTONE_BYTES     125000    ; MAX_VECTORS_CEILING / 8 (bitset)
%define MAX_ID_ENTRIES     2097152    ; 2^21 open-addressed index entries
%define ID_ENTRY_SIZE           16
%define ID_KEY                   0
%define ID_SLOT                  8
%define ID_STATE                12
%define ID_STATE_EMPTY           0
%define ID_STATE_USED            1
%define ID_STATE_TOMB            2
%define ID_INDEX_MIN_CAP        16    ; first power-of-two table capacity
%define WAL_HDR_SIZE            32    ; fixed frame prefix before the payload
%define WAL_BUF_SIZE (WAL_HDR_SIZE + MAX_DIMENSIONS)
%define WAL_OP_UPSERT         0x01
%define WAL_OP_DELETE         0x02
%define WAL_FLAG_STANDARD     0x00
%define WAL_PATH_EXTRA           5    ; ".wal" + NUL
%define WAL_PATH_MAX           512    ; cfg_filename_path + ".wal"
%define STORE_LSN_FIRST          1    ; first SeqLSN assigned to a mutation

; --- Snapshot header, recovery & compaction (Stories 3.2 / 3.3) ----------------
; <dataset> layout in live mode:
;   [0 .. 63]            metadata header (CRC32C-signed)
;   [64 .. 64+slab)      int8 vector slab (g_dataset_ptr)
;   [.. + MAX_VECTORS*8) persisted external id per slot (g_slot_ids)
;   [.. + MAX_VECTORS)   persisted live byte per slot (g_slot_state)
%define SNAP_HDR_SIZE        64      ; cache-line aligned metadata header
%define SNAP_MAGIC    0x44564B42      ; "BKVD" little-endian at [+4]
%define SNAP_VERSION            2
%define SNAP_HDR_CRC            0    ; u32 CRC32C over [+4 .. +63]
%define SNAP_HDR_MAGIC          4
%define SNAP_HDR_VERSION        8
%define SNAP_HDR_DIMS          12
%define SNAP_HDR_COUNT         16    ; u64 vectors included in the snapshot
%define SNAP_HDR_CKPT_LSN      24    ; u64 highest SeqLSN in the snapshot
%define SNAP_HDR_FLAGS         32    ; u32: bit 0 = compaction in progress
%define SNAP_HDR_RESERVED      36
%define SNAP_FLAG_DIRTY         1
%define SNAP_ID_SIZE            8    ; persisted external id per slot
%define SNAP_STATE_LIVE         1    ; slot holds a live vector
%define RECOVERY_EXIT_CORRUPT   4    ; interior WAL corruption / bad opcode
%define WAL_FRAME_OPCODE        4
%define WAL_FRAME_LEN           6
%define WAL_FRAME_LSN           8
%define WAL_FRAME_ID           16
%define WAL_FRAME_PAYLOAD      32

; --- Compaction (Story 3.3) ----------------------------------------------------
%define COMPACT_THRESHOLD_MAX 100
%define COMPACT_PERCENT       100
%define COMPACT_OK              0    ; snapshot committed
%define COMPACT_BUSY            1    ; another compaction owns the store
%define COMPACT_DISABLED        2    ; read-only deployment
%define COMPACT_IO_FAULT       -1    ; header commit failed (WAL kept)

; --- Telemetry & graceful shutdown (Story 2.8) -----------------------------------
%define SIGINT                 2       ; rt_sigaction signal number
%define SIGTERM               15       ; docker stop default signal
%define SA_RESTORER    0x04000000      ; mandatory raw-asm restorer flag
%define POLL                  0x0004   ; poll(2) POLLOUT for connect completion
%define NS_PER_MS        1000000
%define DEFAULT_PUBSUB_PORT   8080     ; La Roca PubSub data plane
%define DEFAULT_PUBSUB_PORT_NET 0x901F ; htons(8080)
%define DEFAULT_PUBSUB_IP 0x0100007F   ; 127.0.0.1, network byte order
%define DEFAULT_METRICS_INTERVAL_MS 5000
%define METRICS_INTERVAL_MAX_MS 3600000
%define PUBSUB_FRAME_CAP   1024

; --- Observability: pluggable telemetry & RED counters (Epic 5) ----------------
%define TELEMETRY_MODE_NONE      0      ; zero periodic syscalls (default)
%define TELEMETRY_MODE_PUBSUB    1      ; JSON frames to La Roca PubSub
%define TELEMETRY_MODE_CONCRETE  2      ; BVM2 slot into Concrete SHM (5.2)
%define DEFAULT_TELEMETRY_MODE TELEMETRY_MODE_NONE
%define NODE_ID_MAX            255      ; BLOCKVECTOR_NODE_ID ceiling
%define PUBSUB_TOPIC_MAX        16      ; pubsub 2.0.0 registry name width
%define DEFAULT_PUBSUB_TOPIC   `bv.telemetry`
%define DEFAULT_PUBSUB_TOPIC_LEN 12
%define LAT_BUCKETS             32      ; log-linear latency histogram
%define LAT_SHIFT_BASE          16      ; bucket 0 starts at 2^16 ns (64us)
%define LAT_SHIFT_MAX           31      ; last bucket exponent offset
%define JSON_BUF_SIZE          768      ; metrics JSON staging buffer
%define PROC_BUF_SIZE          256      ; /proc/self/statm read buffer
%define DIRENT_BUF_SIZE       1024      ; getdents64 scratch
%define P_STAT_MS           0           ; snapshot: monotonic epoch ms (u64)
%define P_NODE_ID           8           ; snapshot: node id (u8)
%define P_STATE             9           ; snapshot: 0 online / 1 draining (u8)
%define P_REQUESTS         16           ; snapshot: requests_total (u64)
%define P_ERR4             24           ; snapshot: errors_4xx (u64)
%define P_ERR5             32           ; snapshot: errors_5xx (u64)
%define P_P50              40           ; snapshot: p50 us (u32)
%define P_P95              44           ; snapshot: p95 us (u32)
%define P_P99              48           ; snapshot: p99 us (u32)
%define P_RSS              56           ; snapshot: RSS bytes (u64)
%define P_FDS              64           ; snapshot: open fds (u32)
%define P_ACTIVE           68           ; snapshot: active conns (u32)
%define P_INFLIGHT         72           ; snapshot: in-flight queries (u32)
%define P_LSN              80           ; snapshot: committed LSN (u64)
%define P_LIVE             88           ; snapshot: live vectors (u32)
%define P_SNAPSHOT_SIZE    96

; --- Concrete SHM telemetry producer (Story 5.2) -------------------------------
%define CONCRETE_SHM_DEFAULT "/dev/shm/concrete.data"
%define CONCRETE_SHM_SIZE     4096      ; 64 blocks x 64 bytes
%define CONCRETE_PORT_DEFAULT 9090      ; wake-up datagram goes to PORT+1
%define CONCRETE_PORT_MAX     65534     ; PORT+1 must fit 65535
%define CONCRETE_BLOCK_DEFAULT   1
%define CONCRETE_BLOCK_APP_MAX  47      ; Grid reserves 48..63
%define CONCRETE_BLOCK_MAX      63
%define CONCRETE_EXIT_CONFIG     5      ; boot geometry / SHM size fault
%define BVM2_MAGIC    0x324D5642         ; "BVM2" little-endian
%define BVM_MAGIC              0        ; u32, written last
%define BVM_NODE_ID            4        ; u8
%define BVM_STATE              5        ; u8 state_flags
%define BVM_UTIL               6        ; u16 permille
%define BVM_HEARTBEAT          8        ; u64 epoch ms
%define BVM_REQUESTS          16        ; u64
%define BVM_ERR4              24        ; u32
%define BVM_ERR5              28        ; u32
%define BVM_P50               32        ; u32 us
%define BVM_P95               36
%define BVM_P99               40
%define BVM_RSS_KIB           44        ; u32
%define BVM_LSN               48        ; u64
%define BVM_LIVE              56        ; u32
%define BVM_ACTIVE            60        ; u16
%define BVM_INFLIGHT          62        ; u8 clamped
%define BVM_FDS               63        ; u8 clamped
%define CONCRETE_OFFSET_DIRTY   8        ; bitmap qword inside block 0
%define CONCRETE_ST_ONLINE      1
%define CONCRETE_ST_DRAINING    2
%define CONCRETE_ST_PRESSURE    4
%define CONCRETE_ST_COMPACTING  8
%define CONCRETE_UTIL_PRESSURE 900      ; permille latch threshold

; --- W3C Trace Context (Story 5.3) ---------------------------------------------
%define CONN_TRACE_SIZE       64      ; per-fd trace context slot
%define CT_TRACE_ID            0      ; 32 lowercase hex ASCII
%define CT_SPAN_ID            32      ; 16 lowercase hex ASCII
%define CT_FLAGS              48      ; 2 lowercase hex ASCII
%define CT_VALID              50      ; u8: 1 = populated for this request
%define TRACEPARENT_LEN       55      ; 00-<32>-<16>-<2>
%define TRACEPARENT_HDR     "traceparent: " ; 13 bytes
%define TRACEPARENT_HDR_LEN 13
%define TRACE_EXIT_ALL_ZERO    0

; --- Async structured JSON logger (Story 5.4) ---------------------------------
%define LOG_RING_SLOTS       1024      ; 512 KB static .bss ring
%define LOG_SLOT_SIZE         512
%define LOG_SLOT_MASK        1023
%define LS_COMMIT_SEQ           0      ; u64: seq+1 = published
%define LS_MSG_LEN              8      ; u32
%define LS_RESERVED            12      ; u32
%define LS_PAYLOAD             16      ; 496 bytes
%define LOG_PAYLOAD_MAX       496
%define LOG_FD_NONE            -1
%define LOG_OUTPUT_STDERR       0
%define LOG_OUTPUT_STDOUT       1
%define F_SETFL                 4      ; fcntl: set file status flags
%define O_NONBLOCK         0x800

; --- HTTP framing (Story 2.5) --------------------------------------------------
%define HDR_TERM         0x0A0D0A0D   ; "\r\n\r\n" little-endian dword
%define SEND_RETRY_CAP      1000      ; bounded EAGAIN retries in send_static
%define REACTOR_EV_STRIDE    768      ; per-thread epoll event scratch (64 x 12B)

; --- HTTP/1.1 method masks (Story 6.1) -----------------------------------------
%define ALLOW_GET            1        ; bit 0
%define ALLOW_POST           2        ; bit 1
%define ALLOW_DELETE         4        ; bit 2
%define HTTP_VALID           0        ; http_validate_request: accepted
%define HTTP_ERR_NO_HOST     1        ; missing Host header
%define HTTP_ERR_VERSION     2        ; request line is not HTTP/1.1

; --- Backpressure & admission (Story 4.1) -------------------------------------
%define DEFAULT_MAX_CONNS      240      ; admission ceiling (16 FDs reserved)
%define DEFAULT_MAX_INFLIGHT    64      ; concurrent SIMD scans
%define DEFAULT_MIN_FREE_BYTES 67108864  ; 64MB free-filesystem watermark
%define INFLIGHT_CEILING      4096      ; hot-reload safety bound
%define STATFS_BSIZE             8      ; struct statfs: f_bsize at +8
%define STATFS_BAVAIL           32      ; struct statfs: f_bavail at +32
%define STATFS_BUF_SIZE        120      ; x86_64 struct statfs size

; --- Watchdog & keep-alive (Story 4.2) -----------------------------------------
%define CONN_META_SIZE          32      ; per-fd metadata record
%define CM_ACCEPT_NS             0      ; request/connection start timestamp
%define CM_LAST_IO_NS            8      ; last successful read/write
%define CM_RX_LEN               16      ; accumulated cage bytes (u32)
%define CM_KEEPALIVE            20      ; served requests on this socket (u16)
%define CM_STATE                22      ; conn_state byte (u8)
%define CM_REACTOR              23      ; owning reactor id (u8)
%define CM_FLAGS                24      ; bit 0 = keep-alive requested (u8)
%define CM_CONSUMED             28      ; bytes of the current request (u32)
%define CONN_FREE                0
%define CONN_HDR                 1
%define CONN_BODY                2
%define CONN_WRITE               3
%define CONN_IDLE                4
%define MAX_HEADER_BYTES      4096      ; strict request-header ceiling
%define DEFAULT_HEADER_TIMEOUT_MS 2000
%define DEFAULT_BODY_TIMEOUT_MS   5000
%define DEFAULT_IDLE_TIMEOUT_MS  15000
%define MAX_KEEPALIVE_REQS     1000      ; force Connection: close on the last
%define SO_RCVTIMEO             20      ; setsockopt level SOL_SOCKET
%define SO_SNDTIMEO             21
%define EPOLL_TIMEOUT_DRAIN     50      ; ms, bounded epoll_wait while draining
%define WATCHDOG_SWEEP_MS      250      ; per-reactor reaping period

; --- Graceful drain (Story 4.3) ------------------------------------------------
%define SIGHUP                   1      ; configuration hot-reload
%define EFD_NONBLOCK         0x800
%define EFD_CLOEXEC        0x80000
%define DEFAULT_DRAIN_TIMEOUT_MS 10000
%define DRAIN_GRACE_MS         250      ; idle conns kept briefly for probes

; --- Hot reload (Story 4.4) ----------------------------------------------------
%define RELOAD_BUF_SIZE       4096
%define DEFAULT_CONFIG_FILE "/etc/blockvector/runtime.env"
%define DEFAULT_CONFIG_FILE_LEN 27
%define WAL_SYNC_ALWAYS          0
%define WAL_SYNC_PERIODIC        1
%define WAL_SYNC_NONE            2
%define WAL_SYNC_PERIOD_MASK    63      ; periodic mode: fdatasync every 64 frames
%define SHADOW_MAX_CONNS         0      ; validated reload transaction image
%define SHADOW_MAX_INFLIGHT      4
%define SHADOW_LOG_LEVEL         8
%define SHADOW_COMPACT           12
%define SHADOW_WAL_SYNC          16
%define SHADOW_HEADER_TIMEOUT   24
%define SHADOW_BODY_TIMEOUT     32
%define SHADOW_IDLE_TIMEOUT     40
%define RELOAD_ENTRY_SIZE       32      ; {key dq, off dd, kind dd, min dq, max dq}
%define RE_KEY                   0
%define RE_OFF                   8
%define RE_KIND                 12
%define RE_MIN                  16
%define RE_MAX                  24
%define RK_U32                   0
%define RK_U64                   1
%define RK_LOG                   2
%define RK_SYNC                  3
%define RK_IGNORE                4

; --- Shared-nothing sharding (Story 7.1) ---------------------------------------
%define MAX_SHARDS            16      ; BLOCKVECTOR_SHARD_COUNT ceiling
%define DEFAULT_SHARD_COUNT    1      ; standalone single-node default
%define DEFAULT_SHARD_ID       0
%define SHARD_AUTO          0xFF      ; target_shard: hash owner / scatter-gather
%define SHARD_TARGET_MASK   0x0F      ; explicit target 0..15

; --- Twelve-Factor defaults (v1.0.0 compatible) ------------------------------
%define DEFAULT_PORT       8080
%define DEFAULT_PORT_NET   0x901F    ; htons(DEFAULT_PORT) for the no-env boot
%define DEFAULT_DIMENSIONS 1536
%define DEFAULT_FILENAME   "blockvector.bin"
%define DEFAULT_FILENAME_LEN 15
%define DEFAULT_LOG_LEVEL  LOG_LEVEL_INFO

; --- Log levels (numeric order: more verbose = higher) -----------------------
%define LOG_LEVEL_INFO      0
%define LOG_LEVEL_DEBUG     1
%define LOG_LEVEL_WARN      2
%define LOG_LEVEL_ERROR     3

; --- Environment variable names (v1.0.0 contract) ----------------------------
; BLOCKVECTOR_PORT / BLOCKVECTOR_FILENAME / BLOCKVECTOR_DIMENSIONS /
; BLOCKVECTOR_LOG_LEVEL

; --- Fixed descriptors --------------------------------------------------------
%define STDIN_FD              0
%define STDOUT_FD             1
%define STDERR_FD             2

%endif ; BLOCKVECTOR_CONFIG_INC
