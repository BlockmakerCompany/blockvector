; ==============================================================================
; FILE: metrics.asm
; MODULE: clock_ns_now + per-request latency stamp
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Shared CLOCK_MONOTONIC reader used by the serializer, the drain engine and
;   the telemetry dispatcher, plus the request-entry stamp consumed by the
;   Story 5.1 RED latency histogram. Counters themselves live in
;   red_counters.asm on isolated cache lines.
;
; INPUTS:
;   clock_ns_now: none
;
; OUTPUTS & FLAGS:
;   clock_ns_now -> RAX = monotonic ns; FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   clock_ns_now: RAX, RCX, RDX, RSI, RDI, R11 (syscall kills RCX/R11)
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required
;   Externs: none
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

global clock_ns_now
global g_search_start_ns

section .bss
alignb 64
g_search_start_ns:      resq 1        ; request-entry stamp (Story 2.7/5.1)
ts_buf:                 resq 2        ; clock_gettime timespec scratch

section .text

; ---------------------------------------------------------------------------
; clock_ns_now -> RAX: monotonic time as nanoseconds since boot
; ---------------------------------------------------------------------------
clock_ns_now:
    mov  edi, CLOCK_MONOTONIC
    lea  rsi, [ts_buf]
    DO_SYS_CLOCK_GETTIME
    imul rax, qword [ts_buf], 1000000000         ; tv_sec * 1e9
    add  rax, qword [ts_buf + 8]                 ; + tv_nsec
    ret
