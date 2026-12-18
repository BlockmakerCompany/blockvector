; ==============================================================================
; FILE: store_upsert.asm
; MODULE: store_upsert (durable append/overwrite of one vector)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Write path: under the cache-line spinlock resolve the id, reserve a slot,
;   persist one OP_UPSERT WAL frame (CRC32C + fdatasync), then publish: the
;   superseded slot is tombstoned and its persisted id/state cleared, the
;   payload is copied, the new slot's id/state are stamped and the index put.
;   Searches never take the lock (lock-free visibility).
;
; INPUTS:     RDI = quantized int8 payload (cfg_dimensions bytes), RSI = id
; OUTPUTS:    RAX = SeqLSN (> 0); -1 slab full; -2 WAL I/O; -3 id index failure
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      5 callee pushes keep RSP 16-aligned before every call
; EXTERNS:    append_wal, id_index_lookup/put, g_* store globals
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern append_wal
extern id_index_lookup
extern id_index_put
extern cfg_max_vectors
extern cfg_dimensions
extern g_id_index
extern g_id_mask
extern g_total_slots
extern g_store_lock
extern g_next_lsn
extern g_tombstone_bitset
extern g_dataset_ptr
extern g_slot_ids
extern g_slot_state
extern g_vector_count
extern g_dead_slots

global store_upsert

section .text

; ---------------------------------------------------------------------------
; store_upsert: R12=payload, R13=id, R14=old slot (-1), R15=new slot,
; RBX=SeqLSN.
; ---------------------------------------------------------------------------
store_upsert:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r12, rdi
    mov  r13, rsi
.spin:
    lock bts dword [g_store_lock], 0
    jnc  .locked
    pause
    jmp  .spin
.locked:
    mov  eax, [g_total_slots]
    cmp  eax, [cfg_max_vectors]
    jae  .full

    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, r13
    call id_index_lookup
    mov  r14, rax                     ; superseded slot or -1

    mov  r15d, [g_total_slots]
    inc  dword [g_total_slots]        ; slot reserved (not yet published)
    mov  rbx, [g_next_lsn]

    ; --- persist first: the WAL is the source of truth ----------------------
    mov  edi, WAL_OP_UPSERT
    mov  rsi, r13
    mov  rdx, r12
    mov  rcx, rbx
    call append_wal
    test eax, eax
    jnz  .wal_fail

    ; --- retire the superseded slot (search skips it via BT) ----------------
    cmp  r14, -1
    je   .write
    lock bts qword [g_tombstone_bitset], r14
    inc  dword [g_dead_slots]         ; under the store lock: plain RMW
    mov  rax, r14
    shl  rax, 3
    add  rax, [g_slot_ids]
    mov  qword [rax], 0              ; persisted id: dead slots stay zero
    mov  rax, [g_slot_state]
    mov  byte [rax + r14], 0

    ; --- publish the new slot: payload, then id, then live state ------------
.write:
    mov  rax, r15
    imul rax, [cfg_dimensions]
    add  rax, [g_dataset_ptr]
    mov  rdi, rax
    mov  rsi, r12
    mov  rcx, [cfg_dimensions]
    rep  movsb
    mov  rax, r15
    shl  rax, 3
    add  rax, [g_slot_ids]
    mov  [rax], r13
    mov  rax, [g_slot_state]
    mov  byte [rax + r15], SNAP_STATE_LIVE

    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, r13
    mov  ecx, r15d
    call id_index_put
    test eax, eax
    jnz  .idx_fail

    lea  rax, [r15 + 1]
    mov  [g_vector_count], rax        ; immediate search visibility
    inc  qword [g_next_lsn]
    mov  rax, rbx
    jmp  .unlock

.full:
    mov  rax, -1
    jmp  .unlock
.wal_fail:
    dec  dword [g_total_slots]        ; give the slot back
    mov  rax, -2
    jmp  .unlock
.idx_fail:
    mov  rax, -3
.unlock:
    mov  dword [g_store_lock], 0
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
