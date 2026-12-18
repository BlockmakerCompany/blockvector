; ==============================================================================
; FILE: live_index.asm
; MODULE: init_live_index (id index, tombstones, LSN, WAL boot)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Second half of the Story 3.1 live boot: zero the tombstone bitset, size
;   the open-addressed id index to the next power of two >= 2 * MAX_VECTORS
;   (capped at MAX_ID_ENTRIES), and open the WAL sibling file. Slot cursor,
;   store lock, LSN and dataset globals are reset here too.
;
; INPUTS:
;   None (reads cfg_max_vectors)
;
; OUTPUTS & FLAGS:
;   RAX = 0; publishes g_total_slots=0, g_id_mask, g_id_index,
;   g_tombstone_bitset, g_next_lsn=1; fatal exit 1 on WAL failure
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 5 callee pushes keep RSP 16-aligned before every call
;   Externs: id_index_init, wal_open, cfg_max_vectors, g_total_slots
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern id_index_init
extern wal_open
extern cfg_max_vectors
extern g_total_slots
extern g_next_lsn

global init_live_index
global g_id_mask
global g_id_index
global g_tombstone_bitset

section .bss
alignb 8
g_id_mask:          resq 1                  ; id index capacity - 1
alignb 64
g_tombstone_bitset: resb TOMBSTONE_BYTES    ; 1 bit per slot, 1 = dead
alignb 64
g_id_index:         resb MAX_ID_ENTRIES * ID_ENTRY_SIZE

section .text

; ---------------------------------------------------------------------------
; init_live_index: R14 = capacity.
; ---------------------------------------------------------------------------
init_live_index:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov  dword [g_total_slots], 0
    mov  qword [g_next_lsn], STORE_LSN_FIRST
    lea  rdi, [g_tombstone_bitset]
    mov  ecx, TOMBSTONE_BYTES / 8
    xor  eax, eax
    rep  stosq

    mov  eax, [cfg_max_vectors]
    add  eax, eax                     ; 2x load factor keeps probes short
    mov  ecx, ID_INDEX_MIN_CAP
.cap:
    cmp  ecx, eax
    jae  .cap_done
    shl  ecx, 1
    cmp  ecx, MAX_ID_ENTRIES
    jbe  .cap
    mov  ecx, MAX_ID_ENTRIES
.cap_done:
    mov  r14d, ecx
    lea  rax, [rcx - 1]
    mov  [g_id_mask], rax
    lea  rdi, [g_id_index]
    mov  esi, r14d
    call id_index_init

    call wal_open                     ; fatal exit 1 on failure

    xor  eax, eax
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
