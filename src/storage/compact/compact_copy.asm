; ==============================================================================
; FILE: compact_copy.asm
; MODULE: compact_copy (in-place tombstone reclamation)
; MODULE TYPE: Orchestration | SUBSYSTEM: storage/compact
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.3 reclamation core, run with the store lock held and the search
;   gate closed. Pass 1 slides every live payload down over dead slots
;   (destination <= source, so unread sources are never clobbered). Pass 2
;   stamps the persisted id/state of each target and re-points its id index
;   entry. Dead slots keep their payload until the header commit, so a crash
;   mid-compaction still recovers the previous snapshot from the state array.
;
; INPUTS:     None (reads g_total_slots, tombstones, dims)
; OUTPUTS:    RAX = live vector count after compaction
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      5 callee pushes + 8B pad keep RSP 16-aligned before every call
; EXTERNS:    id_index_put, cfg_dimensions, g_* store globals
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern id_index_put
extern cfg_dimensions
extern g_id_index
extern g_id_mask
extern g_total_slots
extern g_tombstone_bitset
extern g_dataset_ptr
extern g_slot_ids
extern g_slot_state

global compact_copy

section .text

; ---------------------------------------------------------------------------
; compact_copy: RBX = source slot, R13/R14 = target slot (live count).
; ---------------------------------------------------------------------------
compact_copy:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 8
    mov  r12d, [g_total_slots]
    xor  ebx, ebx
    xor  r13d, r13d
.pass1:
    cmp  rbx, r12
    jae  .pass1_done
    bt   qword [g_tombstone_bitset], rbx
    jc   .p1_next                    ; dead slot: skip
    cmp  rbx, r13
    je   .p1_same                    ; already at its compacted position
    mov  rax, r13
    imul rax, [cfg_dimensions]
    add  rax, [g_dataset_ptr]        ; destination
    mov  rdi, rax
    mov  rax, rbx
    imul rax, [cfg_dimensions]
    add  rax, [g_dataset_ptr]        ; source
    mov  rsi, rax
    mov  rcx, [cfg_dimensions]
    rep  movsb
.p1_same:
    inc  r13
.p1_next:
    inc  rbx
    jmp  .pass1
.pass1_done:
    xor  ebx, ebx
    xor  r14d, r14d
.pass2:
    cmp  rbx, r12
    jae  .done
    bt   qword [g_tombstone_bitset], rbx
    jc   .p2_next
    cmp  rbx, r14
    je   .p2_stamp
    mov  rax, [g_slot_ids]           ; target inherits the source id
    mov  rcx, [rax + rbx*8]
    mov  [rax + r14*8], rcx
    mov  rax, [g_slot_state]
    mov  byte [rax + r14], SNAP_STATE_LIVE
.p2_stamp:
    lea  rdi, [g_id_index]           ; index entry follows the payload
    mov  rsi, [g_id_mask]
    mov  rax, [g_slot_ids]
    mov  rdx, [rax + r14*8]
    mov  ecx, r14d
    call id_index_put
    inc  r14
.p2_next:
    inc  rbx
    jmp  .pass2
.done:
    mov  rax, r14
    add  rsp, 8
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
