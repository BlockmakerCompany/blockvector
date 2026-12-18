; ==============================================================================
; FILE: compactor.asm
; MODULE: do_compact (online compaction + hot snapshot)
; MODULE TYPE: Orchestration | SUBSYSTEM: storage/compact
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.3: close the search gate, drain in-flight queries, take the store
;   lock and reclaim tombstones with compact_copy. Then commit a hot snapshot
;   (header = live count + checkpoint LSN, fdatasync) and only afterwards
;   truncate the WAL and publish the new scan bound. A concurrent call wins a
;   single-owner busy flag and is told to retry (409).
;
; INPUTS:     None
; OUTPUTS:    RAX = COMPACT_OK (0) / COMPACT_BUSY (1) / COMPACT_DISABLED (2) /
;             COMPACT_IO_FAULT (-1); g_compact_* describe the snapshot
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      5 callee pushes keep RSP 16-aligned before every call
; EXTERNS:    compact_copy, snap_commit, wal_truncate_to, cfg_max_vectors
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern compact_copy
extern snap_commit
extern wal_truncate_to
extern cfg_max_vectors
extern g_store_lock
extern g_total_slots
extern g_vector_count
extern g_next_lsn
extern g_tombstone_bitset

global do_compact
global g_compact_busy
global g_compact_gate
global g_inflight_queries
global g_dead_slots
global g_compact_threshold
global g_compact_vectors
global g_compact_reclaimed
global g_compact_lsn

section .data
alignb 64
g_compact_busy:      dd 0                 ; single-owner admission (xchg)
alignb 64
g_compact_gate:      dd 0                 ; 1 = stop-the-world for searches
g_inflight_queries:  dd 0                 ; searches inside the read section
alignb 64
g_dead_slots:        dd 0                 ; tombstoned slots since the snapshot
alignb 64
g_compact_threshold: dd 0                 ; BLOCKVECTOR_COMPACT_THRESHOLD (0=off)
alignb 8
g_compact_vectors:   dq 0                 ; last snapshot: live vectors
g_compact_reclaimed: dq 0                 ; last snapshot: slots reclaimed
g_compact_lsn:       dq 0                 ; last snapshot: checkpoint SeqLSN

section .text

; ---------------------------------------------------------------------------
; do_compact: R12 = old total, R13 = live count, R14 = commit result.
; ---------------------------------------------------------------------------
do_compact:
    push rbx
    push r12
    push r13
    push r14
    push r15
    cmp  dword [cfg_max_vectors], 0
    je   .disabled
    mov  eax, 1
    xchg eax, [g_compact_busy]         ; implicit LOCK: only one compactor
    test eax, eax
    jnz  .busy
    mov  dword [g_compact_gate], 1     ; new searches back off from here
    mfence
.drain:
    cmp  dword [g_inflight_queries], 0
    je   .drained
    pause
    jmp  .drain
.drained:
.spin:
    lock bts dword [g_store_lock], 0   ; exclude upserts/deletes
    jnc  .locked
    pause
    jmp  .spin
.locked:
    mov  r12d, [g_total_slots]
    call compact_copy                 ; RAX = live count, slab compacted
    mov  r13, rax
    mov  rdi, r13                     ; hot snapshot: live count + last LSN
    mov  rsi, [g_next_lsn]
    dec  rsi
    xor  edx, edx
    call snap_commit
    mov  r14, rax
    lea  rdi, [g_tombstone_bitset]     ; the snapshot has no tombstones
    mov  ecx, TOMBSTONE_BYTES / 8
    xor  eax, eax
    rep  stosq
    mov  [g_total_slots], r13d
    mov  [g_vector_count], r13
    mov  dword [g_dead_slots], 0
    mov  rax, r12
    sub  rax, r13
    mov  [g_compact_reclaimed], rax
    mov  [g_compact_vectors], r13
    mov  rax, [g_next_lsn]
    dec  rax
    mov  [g_compact_lsn], rax
    test r14, r14                     ; header not durable: keep the WAL
    js   .unlock
    xor  edi, edi
    call wal_truncate_to              ; redo log fully folded into the snapshot
.unlock:
    mov  dword [g_store_lock], 0
    mov  dword [g_compact_gate], 0
    mov  dword [g_compact_busy], 0
    mov  rax, r14
    jmp  .out
.busy:
    mov  eax, COMPACT_BUSY
    jmp  .out
.disabled:
    mov  eax, COMPACT_DISABLED
.out:
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
