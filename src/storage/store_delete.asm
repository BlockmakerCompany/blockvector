; ==============================================================================
; FILE: store_delete.asm
; MODULE: store_delete (durable tombstone of one vector id)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.1 delete path: under the mutation spinlock, resolve the external
;   id, persist a zero-payload OP_DELETE WAL frame (CRC32C + fdatasync), then
;   tombstone the slot (LOCK BTS) and remove the id index entry. Deleted
;   vectors are skipped by scan_loop's single BT test.
;
; INPUTS:
;   RDI = external uint64 vector id
;
; OUTPUTS & FLAGS:
;   RAX = assigned SeqLSN (> 0) on success; -1 id absent; -2 WAL I/O
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, R12, R13
;
; STACK & DEPENDENCIES:
;   Alignment: 3 callee pushes keep RSP 16-aligned before every call
;   Externs: append_wal, id_index_lookup/delete, g_* store globals
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern append_wal
extern id_index_lookup
extern id_index_delete
extern g_id_index
extern g_id_mask
extern g_store_lock
extern g_next_lsn
extern g_tombstone_bitset
extern g_slot_ids
extern g_slot_state
extern g_dead_slots

global store_delete

section .text

; ---------------------------------------------------------------------------
; store_delete: R13=id, R12=slot, RBX=SeqLSN.
; ---------------------------------------------------------------------------
store_delete:
    push rbx
    push r12
    push r13
    mov  r13, rdi
.spin:
    lock bts dword [g_store_lock], 0
    jnc  .locked
    pause
    jmp  .spin
.locked:
    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, r13
    call id_index_lookup
    mov  r12, rax
    cmp  r12, -1
    je   .absent

    mov  rbx, [g_next_lsn]
    mov  edi, WAL_OP_DELETE
    mov  rsi, r13
    xor  edx, edx                     ; zero payload pointer
    mov  rcx, rbx
    call append_wal
    test eax, eax
    jnz  .wal_fail

    lock bts qword [g_tombstone_bitset], r12
    inc  dword [g_dead_slots]         ; under the store lock: plain RMW
    mov  rax, r12
    shl  rax, 3
    add  rax, [g_slot_ids]
    mov  qword [rax], 0              ; persisted id: dead slots stay zero
    mov  rax, [g_slot_state]
    mov  byte [rax + r12], 0
    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, r13
    call id_index_delete
    inc  qword [g_next_lsn]
    mov  rax, rbx
    jmp  .unlock
.absent:
    mov  rax, -1
    jmp  .unlock
.wal_fail:
    mov  rax, -2
.unlock:
    mov  dword [g_store_lock], 0
    pop  r13
    pop  r12
    pop  rbx
    ret
