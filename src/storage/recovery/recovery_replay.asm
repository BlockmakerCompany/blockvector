; ==============================================================================
; FILE: recovery_replay.asm
; MODULE: replay_frame (apply one verified WAL frame to the live store)
; MODULE TYPE: Orchestration | SUBSYSTEM: storage/recovery
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Deterministic redo of a CRC-verified WAL frame without touching the log:
;   an UPSERT reserves the next slot, retires any superseded slot for the id,
;   copies the payload and stamps the persisted id/state; a DELETE retires the
;   indexed slot. Replaying the same frame twice converges to the same logical
;   state (id keyed), never corrupting the index.
;
; INPUTS:     RDI = frame pointer (WAL_RECORD_SIZE bytes, CRC already verified)
; OUTPUTS:    None (slab, id index, tombstones, g_total_slots/g_vector_count)
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      3 callee pushes keep RSP 16-aligned before every call
; EXTERNS:    id_index_lookup/put/delete, g_* store globals
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern id_index_lookup
extern id_index_put
extern id_index_delete
extern cfg_dimensions
extern g_id_index
extern g_id_mask
extern g_total_slots
extern g_tombstone_bitset
extern g_dataset_ptr
extern g_slot_ids
extern g_slot_state
extern g_vector_count
extern g_dead_slots
extern compute_vector_shard
extern g_cfg_shard_count
extern g_cfg_shard_id
extern boot_fatal

global replay_frame

section .rodata
msg_foreign: db "blockvector: fatal: persisted record belongs to a foreign shard (SHARD_ID misconfigured)", 10
msg_foreign_len equ $ - msg_foreign

section .text

; ---------------------------------------------------------------------------
; replay_frame: R12 = frame, R13 = id, RBX = slot.
; ---------------------------------------------------------------------------
replay_frame:
    push rbx
    push r12
    push r13
    mov  r12, rdi
    mov  r13, qword [r12 + WAL_FRAME_ID]
    cmp  dword [g_cfg_shard_count], 1  ; Story 7.1: split-brain guard
    jbe  .owner_ok
    mov  rdi, r13
    call compute_vector_shard
    cmp  eax, [g_cfg_shard_id]
    jne  .foreign
.owner_ok:
    cmp  byte [r12 + WAL_FRAME_OPCODE], WAL_OP_UPSERT
    jne  .delete

    mov  ebx, [g_total_slots]         ; reserve the next append slot
    inc  dword [g_total_slots]
    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, r13
    call id_index_lookup
    cmp  rax, -1
    je   .no_old
    lock bts qword [g_tombstone_bitset], rax
    inc  dword [g_dead_slots]         ; single-threaded recovery: plain RMW
    mov  rcx, rax
    shl  rcx, 3
    add  rcx, [g_slot_ids]            ; persisted id: dead slots stay zero
    mov  qword [rcx], 0
    mov  rcx, [g_slot_state]
    mov  byte [rcx + rax], 0
.no_old:
    mov  rax, rbx
    imul rax, [cfg_dimensions]
    add  rax, [g_dataset_ptr]
    mov  rdi, rax
    lea  rsi, [r12 + WAL_FRAME_PAYLOAD]
    mov  rcx, [cfg_dimensions]
    rep  movsb
    mov  rax, rbx
    shl  rax, 3
    add  rax, [g_slot_ids]
    mov  [rax], r13
    mov  rax, [g_slot_state]
    mov  byte [rax + rbx], SNAP_STATE_LIVE
    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, r13
    mov  ecx, ebx
    call id_index_put
    lea  rax, [rbx + 1]
    mov  [g_vector_count], rax
    jmp  .out

.delete:
    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, r13
    call id_index_lookup
    cmp  rax, -1
    je   .out
    mov  rbx, rax
    lock bts qword [g_tombstone_bitset], rbx
    inc  dword [g_dead_slots]         ; single-threaded recovery: plain RMW
    mov  rax, rbx
    shl  rax, 3
    add  rax, [g_slot_ids]
    mov  qword [rax], 0
    mov  rax, [g_slot_state]
    mov  byte [rax + rbx], 0
    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, r13
    call id_index_delete
    jmp  .out
.foreign:
    mov  edi, msg_foreign
    mov  esi, msg_foreign_len
    mov  edx, RECOVERY_EXIT_CORRUPT
    call boot_fatal                  ; never returns (exit code 4)
.out:
    pop  r13
    pop  r12
    pop  rbx
    ret
