; ==============================================================================
; FILE: log_format.asm
; MODULE: log_format_line (structured single-line JSON)
; MODULE TYPE: Pure
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.4: serialize one log record as
;   {"ts_ns":<u64>,"level":"<LVL>","event":"<event>"[,"trace_id":"<32>",
;   "span_id":"<16>"]}\n into the ring slot payload. Trace fields are added
;   when the request fd owns a populated conn_trace slot; the event literal is
;   engine-controlled ASCII. Register-only itoa, zero allocation.
;
; INPUTS:
;   RDI = destination, ESI = level (0 INFO / 1 DEBUG / 2 WARN / 3 ERROR),
;   RDX = event pointer, ECX = event length, R8D = fd (-1 = no request scope),
;   R9 = timestamp (ns, read by the caller before formatting)
;
; OUTPUTS & FLAGS:
;   RAX = bytes written (never NUL-terminated); FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (fd), R12 (level), R13 (event), R14 (event len), R15 (start), RBP
;
; STACK & DEPENDENCIES:
;   Alignment: 5 callee pushes keep RSP 16-aligned before calls
;   Externs: u64_to_ascii, conn_trace
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern u64_to_ascii
extern conn_trace

global log_format_line

%macro LIT 2
    lea  rsi, [%1]
    mov  ecx, %2
    rep  movsb
%endmacro

section .rodata
k_ts:        db `{"ts_ns":`
k_ts_len equ $ - k_ts
k_level:     db `,"level":"`
k_level_len equ $ - k_level
k_event:     db `","event":"`
k_event_len equ $ - k_event
k_trace:     db `","trace_id":"`
k_trace_len equ $ - k_trace
k_span:      db `","span_id":"`
k_span_len equ $ - k_span
k_end:       db `"}`, 10
k_end_len equ $ - k_end
lvl_info:    db "INFO"
lvl_debug:   db "DEBUG"
lvl_warn:    db "WARN"
lvl_error:   db "ERROR"
lvl_ptrs:    dq lvl_info, lvl_debug, lvl_warn, lvl_error
lvl_lens:    db 4, 5, 4, 5

section .text

; ---------------------------------------------------------------------------
; log_format_line: fixed field order, trace appended only in request scope.
; ---------------------------------------------------------------------------
log_format_line:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  ebx, r8d                    ; fd
    mov  r12d, esi                   ; level
    mov  r13, rdx                    ; event
    mov  r14d, ecx                   ; event length
    mov  r15, rdi                    ; line start
    LIT  k_ts, k_ts_len
    mov  rsi, r9                     ; timestamp supplied by the producer
    call u64_to_ascii
    add  rdi, rax
    LIT  k_level, k_level_len
    lea  rax, [lvl_ptrs]
    mov  rsi, [rax + r12*8]
    lea  rax, [lvl_lens]
    movzx ecx, byte [rax + r12]
    rep  movsb
    LIT  k_event, k_event_len
    mov  rsi, r13
    mov  ecx, r14d
    rep  movsb
    cmp  ebx, MAX_CONNS              ; request-scope trace fields?
    jae  .end
    mov  eax, ebx
    shl  rax, 6
    lea  rcx, [conn_trace]
    cmp  byte [rcx + rax + CT_VALID], 0
    je   .end
    LIT  k_trace, k_trace_len
    mov  eax, ebx
    shl  rax, 6
    lea  rsi, [conn_trace + rax + CT_TRACE_ID]
    mov  ecx, 32
    rep  movsb
    LIT  k_span, k_span_len
    mov  eax, ebx
    shl  rax, 6
    lea  rsi, [conn_trace + rax + CT_SPAN_ID]
    mov  ecx, 16
    rep  movsb
.end:
    LIT  k_end, k_end_len
    mov  rax, rdi
    sub  rax, r15
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
