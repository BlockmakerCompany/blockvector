; ============================================================================
; BlockVector v2.0.0 - src/include/concrete_data.inc
; ----------------------------------------------------------------------------
; Story 7.2 / 7.3 Concrete SHM data plane: "BVC2" command block layout, the
; per-shard response mailbox layout, operation/status codes and geometry
; defaults shared by boot parsers, the scanner, the dispatcher and the tests.
; ============================================================================
%ifndef BLOCKVECTOR_CONCRETE_DATA_INC
%define BLOCKVECTOR_CONCRETE_DATA_INC

; --- Command block ("BVC2", 64 bytes at shm_base + CMD_BLOCK*64) -------------
%define BVC2_MAGIC       0x32435642   ; "BVC2" little-endian
%define CD_CMD_CRC            0      ; u32 CRC32C over [+4 .. +63]
%define CD_CMD_MAGIC          4      ; u32 BVC2_MAGIC
%define CD_CMD_REQ_ID         8      ; u64 non-zero, != last consumed
%define CD_CMD_OP            16      ; u8  1=UPSERT 2=DELETE 3=SEARCH
%define CD_CMD_TARGET        17      ; u8  0xFF=AUTO or 0..15
%define CD_CMD_TOPK          18      ; u8  requested hits (SEARCH)
%define CD_CMD_CHUNK_IDX     19      ; u8  0-based chunk
%define CD_CMD_CHUNK_CNT     20      ; u8  total chunks (1..64)
%define CD_CMD_FLAGS         21      ; u8  reserved (0)
%define CD_CMD_CHUNK_LEN     22      ; u16 active payload bytes in this chunk
%define CD_CMD_VECTOR_ID     24      ; u64 key (UPSERT/DELETE; 0 on SEARCH)
%define CD_CMD_PAYLOAD_CRC   32      ; u32 CRC32C over the chunk window
%define CD_CMD_FULL_CRC      36      ; u32 CRC32C over the assembled vector
%define CD_CMD_RESERVED      40      ; 24 zero bytes

%define CD_OP_UPSERT          1
%define CD_OP_DELETE          2
%define CD_OP_SEARCH          3

; --- Per-shard response mailbox (RESP_BLOCKS * 64 bytes) --------------------
%define CR_CRC                0      ; u32 CRC32C over [+4 .. RESP_BLOCKS*64)
%define CR_STATUS             4      ; u8
%define CR_SHARD              5      ; u8 emitting shard
%define CR_HITS               6      ; u8 populated hits
%define CR_OP                 7      ; u8 echoed op code
%define CR_REQ_ID             8      ; u64 echoed request id
%define CR_BODY              16
%define CR_LSN               16      ; mutation payload: committed SeqLSN
%define CR_VECTOR_ID         24      ; mutation payload: vector id
%define CR_LIVE              32      ; mutation payload: live vectors u32

%define CRS_OK                0
%define CRS_NOT_FOUND         1
%define CRS_BAD_REQUEST       2
%define CRS_CAPACITY          3
%define CRS_CHUNK_ACK         4

%define CH_ID                 0      ; hit entry: u64 vector id
%define CH_SCORE              8      ; i32 score
%define CH_RESERVED          12      ; u32 zero
%define CH_ENTRY_SIZE        16
%define CR_HDR_SIZE          16
%define CR_BLOCK_BYTES       64
%define CR_HITS_PER_BLOCK     4      ; one 16B header + 16B entries per block

; --- Geometry defaults / bounds ----------------------------------------------
%define CD_DEFAULT_CMD_BLOCK          2
%define CD_DEFAULT_PAYLOAD_BASE       3
%define CD_DEFAULT_PAYLOAD_BLOCKS    24
%define CD_PAYLOAD_BLOCKS_MIN         1
%define CD_PAYLOAD_BLOCKS_MAX        48
%define CD_DEFAULT_RESP_BASE         27
%define CD_DEFAULT_RESP_BLOCKS        3
%define CD_RESP_BLOCKS_MIN            1
%define CD_RESP_BLOCKS_MAX           16
%define CD_BLOCK_BYTES               64
%define CD_STAGE_SIZE              4096
%define CD_CHUNK_MAX               64
%define CD_RETRY_TICKS             50  ; 50 x 1ms before a stuck chunk is dropped
%define CD_TIMER_MS                 1
%define TFD_NONBLOCK           0x800
%define TFD_CLOEXEC          0x80000

%endif ; BLOCKVECTOR_CONCRETE_DATA_INC
