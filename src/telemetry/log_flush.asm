; ==============================================================================
; FILE: log_flush.asm
; MODULE: flush_log_ring (single-consumer drain)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.4 consumer, run by the maintenance thread (reactor 0) and once
;   more during the drain tail. Walks consecutive committed slots, writes each
;   payload to the non-blocking log fd and clears commit_seq. A skip marker
;   (msg_len 0, from a full-ring producer) advances without I/O. On EAGAIN or
;   a partial write the slot is kept and the sweep stops: the next tick
;   retries, so a blocked pipe never stalls a reactor.
;
; INPUTS:  None
; OUTPUTS: None; g_log_read_idx advanced past flushed slots
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R11, FLAGS | PRESERVED: RBX, RBP, R12-R15
; STACK & DEPENDENCIES: 3 callee pushes keep RSP 16-aligned
;   Externs: g_log_ring, g_log_read_idx, g_log_out_fd
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_log_ring
extern g_log_read_idx
extern g_log_out_fd

global flush_log_ring

section .text

; ---------------------------------------------------------------------------
; flush_log_ring: RBX = sequence, R12 = slot, R13 = flushed count this sweep.
; ---------------------------------------------------------------------------
flush_log_ring:
    push rbx
    push r12
    push r13
    xor  r13d, r13d
.loop:
    mov  rbx, [g_log_read_idx]
    mov  rcx, rbx
    and  ecx, LOG_SLOT_MASK
    shl  rcx, 9                      ; slot * 512
    lea  r12, [g_log_ring + rcx]
    lea  rax, [rbx + 1]
    cmp  [r12 + LS_COMMIT_SEQ], rax   ; committed and next in order?
    jne  .done
    mov  edx, [r12 + LS_MSG_LEN]
    test edx, edx
    jz   .advance                    ; producer skip marker
    mov  edi, [g_log_out_fd]
    lea  rsi, [r12 + LS_PAYLOAD]
    DO_SYS_WRITE
    cmp  rax, SYS_ERR_MIN
    jae  .done                       ; EAGAIN: retry this slot next tick
    cmp  rax, rdx
    jb   .done                       ; partial: never lose the rest silently
.advance:
    mov  qword [r12 + LS_COMMIT_SEQ], 0
    lock inc qword [g_log_read_idx]  ; single consumer, visible to producers
    inc  r13d
    cmp  r13d, LOG_RING_SLOTS         ; bounded sweep
    jb   .loop
.done:
    pop  r13
    pop  r12
    pop  rbx
    ret
