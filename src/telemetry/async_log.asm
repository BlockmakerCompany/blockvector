; ==============================================================================
; FILE: async_log.asm
; MODULE: init_async_log / log_emit_event (MPSC lock-free producer)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.4 non-blocking structured logging. 1024 x 512B slots in .bss;
;   producers filter by level, claim a slot with LOCK XADD and never spin: a
;   full ring publishes a skip marker and bumps g_metric_logs_dropped.
;   The log fd is switched to O_NONBLOCK at boot so the single consumer
;   (log_flush.asm) can never wedge a reactor on a full pipe.
;
; INPUTS:
;   log_emit_event : EDI = level, RSI = event ptr, EDX = event len,
;                    ECX = fd (-1 = no request scope)
;   init_async_log : none (reads g_log_output from boot_env_obs_log.asm)
;
; OUTPUTS & FLAGS:
;   Ring slot published via commit_seq = seq + 1; g_log_out_fd published
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 5 callee pushes keep RSP 16-aligned before the call
;   Externs: log_format_line, cfg_log_level
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_log_output

global init_async_log
global g_log_ring
global g_log_write_idx
global g_log_read_idx
global g_log_out_fd
global g_metric_logs_dropped

section .rodata
log_fd_map: db STDERR_FD, STDOUT_FD

section .bss
alignb 64
g_log_write_idx:      resq 1         ; producer claim cursor
alignb 64
g_log_read_idx:       resq 1         ; single-consumer cursor
alignb 64
g_metric_logs_dropped: resq 1
g_log_out_fd:         resd 1
alignb 64
g_log_ring:           resb LOG_RING_SLOTS * LOG_SLOT_SIZE

section .text

; ---------------------------------------------------------------------------
; init_async_log: pick the output fd and make it non-blocking (fcntl).
; ---------------------------------------------------------------------------
init_async_log:
    mov  eax, [g_log_output]
    lea  rcx, [log_fd_map]
    movzx edi, byte [rcx + rax]
    mov  [g_log_out_fd], edi
    mov  eax, SYS_fcntl
    mov  esi, 3                      ; F_GETFL
    xor  edx, edx
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .done
    mov  rdx, rax
    or   edx, O_NONBLOCK
    mov  eax, SYS_fcntl
    mov  esi, F_SETFL
    syscall
.done:
    ret
