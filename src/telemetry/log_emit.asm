; ==============================================================================
; FILE: log_emit.asm
; MODULE: log_emit_event / log_event (MPSC lock-free producer)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.4 producer half: filter by level rank, claim a ring slot with
;   LOCK XADD and never spin. A full ring publishes a skip marker
;   (msg_len = 0) and bumps g_metric_logs_dropped so the consumer keeps
;   moving. Formatting is delegated to log_format_line; the timestamp is
;   taken only after the claim, so filtered records cost zero syscalls.
;
; INPUTS:
;   log_emit_event : EDI = level, RSI = event ptr, EDX = event len,
;                    ECX = fd (-1 = no request scope)
;   log_event      : EDI = level, RSI = event ptr, EDX = event len
;
; OUTPUTS & FLAGS:
;   Slot published via commit_seq = seq + 1
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 5 callee pushes keep RSP 16-aligned before calls
;   Externs: log_format_line, clock_ns_now, cfg_log_level, ring globals
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern log_format_line
extern clock_ns_now
extern cfg_log_level
extern g_log_ring
extern g_log_write_idx
extern g_log_read_idx
extern g_metric_logs_dropped

global log_emit_event
global log_event

section .rodata
log_rank: db 2, 3, 1, 0               ; INFO DEBUG WARN ERROR -> severity rank

section .text

; ---------------------------------------------------------------------------
; log_emit_event: filter, claim, format, publish. Never spins, never blocks.
; ---------------------------------------------------------------------------
log_emit_event:
    mov  r11d, edi                   ; level (zero-extended)
    mov  eax, [cfg_log_level]
    lea  r8, [log_rank]
    movzx r9d, byte [r8 + rax]        ; configured verbosity rank
    movzx r10d, byte [r8 + r11]       ; event rank
    cmp  r10d, r9d
    ja   .ret                        ; too verbose for the current level
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  ebx, edi                    ; level
    mov  r12, rsi                    ; event
    mov  r13d, edx                   ; event length
    mov  r14d, ecx                   ; fd
    mov  rax, 1
    lock xadd qword [g_log_write_idx], rax ; RAX = claimed sequence
    mov  r15, rax
    mov  rcx, rax
    and  ecx, LOG_SLOT_MASK
    shl  rcx, 9                      ; slot * 512
    lea  rdi, [g_log_ring + rcx]
    mov  rdx, [g_log_read_idx]
    mov  rcx, r15
    sub  rcx, rdx
    cmp  rcx, LOG_RING_SLOTS
    jae  .overflow
    call clock_ns_now                ; timestamp while the slot is ours
    mov  r9, rax
    mov  rcx, r15
    and  ecx, LOG_SLOT_MASK
    shl  rcx, 9
    lea  rdi, [g_log_ring + rcx + LS_PAYLOAD]
    mov  esi, ebx
    mov  rdx, r12
    mov  ecx, r13d
    mov  r8d, r14d
    call log_format_line             ; RAX = payload length
    mov  rcx, r15
    and  ecx, LOG_SLOT_MASK
    shl  rcx, 9
    lea  rdi, [g_log_ring + rcx]
    mov  [rdi + LS_MSG_LEN], eax
    lea  rcx, [r15 + 1]
    mov  [rdi + LS_COMMIT_SEQ], rcx   ; publish
    jmp  .out
.overflow:
    lock inc qword [g_metric_logs_dropped]
    mov  dword [rdi + LS_MSG_LEN], 0
    lea  rcx, [r15 + 1]
    mov  [rdi + LS_COMMIT_SEQ], rcx   ; skip marker keeps the consumer moving
.out:
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
.ret:
    ret

; ---------------------------------------------------------------------------
; log_event: EDI = level, RSI = event, EDX = len (no request scope).
; ---------------------------------------------------------------------------
log_event:
    mov  ecx, LOG_FD_NONE
    jmp  log_emit_event
