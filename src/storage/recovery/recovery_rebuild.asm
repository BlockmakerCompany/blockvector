; ==============================================================================
; FILE: recovery_rebuild.asm
; MODULE: rebuild_index / salvage_snapshot (in-memory index reconstruction)
; MODULE TYPE: Orchestration | SUBSYSTEM: storage/recovery
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Rebuild the id index and tombstone bitset from the persisted per-slot id
;   and live-state arrays (Story 3.2). Slots marked live are re-indexed; dead
;   slots are tombstoned so a search never scores them. `salvage_snapshot`
;   recovers the vector count from the state array when the header is not
;   trustworthy (fresh file or torn header write).
;
; INPUTS:     rebuild_index: RDI = snapshot vector count
;             salvage_snapshot: none
; OUTPUTS:    rebuild_index: g_total_slots = g_vector_count = count
;             salvage_snapshot: RAX = highest live slot + 1 (0 when empty)
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      4 callee pushes + 8B pad keep RSP 16-aligned before every call
; EXTERNS:    id_index_put, cfg_max_vectors, g_* store globals
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern id_index_put
extern id_index_lookup
extern cfg_max_vectors
extern g_id_index
extern g_id_mask
extern g_total_slots
extern g_tombstone_bitset
extern g_slot_ids
extern g_slot_state
extern g_vector_count
extern g_dead_slots
extern compute_vector_shard
extern g_cfg_shard_count
extern g_cfg_shard_id
extern boot_fatal

global rebuild_index
global salvage_snapshot

section .rodata
msg_foreign: db "blockvector: fatal: snapshot record belongs to a foreign shard (SHARD_ID misconfigured)", 10
msg_foreign_len equ $ - msg_foreign

section .text

; ---------------------------------------------------------------------------
; rebuild_index: R12 = count, RBX = slot, R13 = state base, R14 = id base,
; R15 = live count. A duplicate live id (crash mid-compaction) keeps the
; lowest slot: the copy is identical, so the extra slot is retired here.
; ---------------------------------------------------------------------------
rebuild_index:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 8
    mov  r12, rdi
    xor  ebx, ebx
    xor  r15d, r15d
    mov  r13, [g_slot_state]
    mov  r14, [g_slot_ids]
    lea  rdi, [g_tombstone_bitset]     ; stale bits must never survive a rebuild
    mov  ecx, TOMBSTONE_BYTES / 8
    xor  eax, eax
    rep  stosq
.loop:
    cmp  rbx, r12
    jae  .done
    cmp  byte [r13 + rbx], SNAP_STATE_LIVE
    jne  .dead
    cmp  dword [g_cfg_shard_count], 1  ; Story 7.1: split-brain guard
    jbe  .owner_ok
    mov  rdi, [r14 + rbx*8]
    call compute_vector_shard
    cmp  eax, [g_cfg_shard_id]
    jne  .foreign
.owner_ok:
    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, [r14 + rbx*8]
    call id_index_lookup
    cmp  rax, -1
    jne  .dup
    lea  rdi, [g_id_index]
    mov  rsi, [g_id_mask]
    mov  rdx, [r14 + rbx*8]
    mov  ecx, ebx
    call id_index_put
    inc  r15d
    jmp  .next
.dup:
    mov  rax, r14                     ; retire the duplicate copy
    mov  qword [rax + rbx*8], 0
    mov  rax, r13
    mov  byte [rax + rbx], 0
.dead:
    lock bts qword [g_tombstone_bitset], rbx
.next:
    inc  rbx
    jmp  .loop
.done:
    mov  [g_total_slots], r12d
    mov  [g_vector_count], r12
    mov  rax, r12
    sub  rax, r15
    mov  [g_dead_slots], eax          ; auto-compaction watermark basis
    add  rsp, 8
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
.foreign:
    mov  edi, msg_foreign
    mov  esi, msg_foreign_len
    mov  edx, RECOVERY_EXIT_CORRUPT
    call boot_fatal                  ; never returns (exit code 4)

; ---------------------------------------------------------------------------
; salvage_snapshot: highest live state byte wins; downward scan exits early.
; ---------------------------------------------------------------------------
salvage_snapshot:
    xor  eax, eax
    mov  ecx, [cfg_max_vectors]
    mov  rdx, [g_slot_state]
.scan:
    test ecx, ecx
    jz   .done
    dec  ecx
    cmp  byte [rdx + rcx], SNAP_STATE_LIVE
    jne  .scan
    lea  rax, [rcx + 1]
.done:
    ret
