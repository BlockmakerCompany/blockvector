; ==============================================================================
; FILE: red_counters.asm
; MODULE: red_count_request / red_count_4xx / red_count_5xx / red_record_latency
; MODULE TYPE: Pure
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Lock-free RED (Rate, Errors, Duration) counters for Story 5.1. Every
;   counter and the 32-bucket latency histogram sit on their own 64-byte cache
;   line so SO_REUSEPORT reactors updating them in the hot path never bounce
;   each other's L1d lines. Updates are single LOCK INC instructions; reads are
;   plain aligned loads (snapshot tolerates a racing neighbour bucket).
;
; INPUTS:
;   red_record_latency : RDI = elapsed nanoseconds (0 allowed)
;
; OUTPUTS & FLAGS:
;   None; FLAGS clobbered by LOCK INC
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15, RDI, RSI, RDX (latency bookkeeping stays local)
;
; STACK & DEPENDENCIES:
;   Alignment: not required (leaf, no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "config.inc"

global red_count_request
global red_count_4xx
global red_count_5xx
global red_record_latency
global g_red_requests_total
global g_red_errors_4xx
global g_red_errors_5xx
global g_latency_buckets

section .bss
alignb 64
g_red_requests_total: resq 1        ; every dispatched HTTP request
alignb 64
g_red_errors_4xx:     resq 1        ; 4xx responses (400/404/405/408/429/431)
alignb 64
g_red_errors_5xx:     resq 1        ; 5xx responses (503/500)
alignb 64
g_latency_buckets:    resq LAT_BUCKETS ; log-linear ns histogram (256 B)

section .text

; ---------------------------------------------------------------------------
; red_count_request / red_count_4xx / red_count_5xx: one atomic increment.
; ---------------------------------------------------------------------------
red_count_request:
    lock inc qword [g_red_requests_total]
    ret

red_count_4xx:
    lock inc qword [g_red_errors_4xx]
    ret

red_count_5xx:
    lock inc qword [g_red_errors_5xx]
    ret

; ---------------------------------------------------------------------------
; red_record_latency: RDI ns -> bucket = clamp(bsr(ns) - 16, 0, 31).
; Bucket 0 folds everything below 64us; bucket 31 everything from 2^47 ns.
; ---------------------------------------------------------------------------
red_record_latency:
    mov  rax, rdi
    test rax, rax
    jz   .bucket0
    bsr  rcx, rax
    sub  ecx, LAT_SHIFT_BASE
    jns  .clamp_hi
    xor  ecx, ecx
.clamp_hi:
    cmp  ecx, LAT_SHIFT_MAX
    jbe  .store
    mov  ecx, LAT_SHIFT_MAX
.store:
    lock inc qword [g_latency_buckets + rcx*8]
    ret
.bucket0:
    lock inc qword [g_latency_buckets]
    ret
