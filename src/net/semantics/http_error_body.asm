; ==============================================================================
; FILE: http_error_body.asm
; MODULE: http_build_error_body (uniform JSON envelope serializer)
; MODULE TYPE: Pure
; SUBSYSTEM: net/semantics
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 6.1: serialize {"error":{"code","message","trace_id"}} into a
;   caller buffer. The trace id comes from the per-fd W3C context when it is
;   populated, otherwise a fixed non-zero 32-hex fallback is used.
;
; INPUTS:
;   RDI = destination buffer (>= 256 bytes)
;   R15 = err_table row (see include/http_errors.inc)
;   EBX = client fd
;
; OUTPUTS & FLAGS:
;   RAX = exact body length; RDI advanced past the body; FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: leaf (no calls)
;   Externs: conn_trace (telemetry/trace_ctx.asm)
; ==============================================================================
BITS 64
default rel

%include "config.inc"
%include "http_errors.inc"

extern conn_trace

global http_build_error_body

section .rodata
body_open:   db `{"error":{"code":"`
body_open_len equ $ - body_open
body_mid:    db `","message":"`
body_mid_len equ $ - body_mid
body_trace:  db `","trace_id":"`
body_trace_len equ $ - body_trace
body_end:    db `"}}`
body_end_len equ $ - body_end
fallback_trace: db "00000000000000000000000000000001"

section .text

; ---------------------------------------------------------------------------
; http_build_error_body: copy the static fragments and the 32-byte trace id.
; ---------------------------------------------------------------------------
http_build_error_body:
    mov  r8, rdi                     ; body base for the length computation
    COPY_FRAG body_open, body_open_len
    mov  rsi, [r15 + E_CODE]
    mov  ecx, [r15 + E_CODE_LEN]
    rep  movsb
    COPY_FRAG body_mid, body_mid_len
    mov  rsi, [r15 + E_MSG]
    mov  ecx, [r15 + E_MSG_LEN]
    rep  movsb
    COPY_FRAG body_trace, body_trace_len
    cmp  ebx, MAX_CONNS
    jae  .fallback
    mov  eax, ebx
    shl  rax, 6
    lea  rsi, [conn_trace + rax]
    cmp  byte [rsi + CT_VALID], 0
    je   .fallback
    mov  ecx, 32
    rep  movsb
    jmp  .close
.fallback:
    lea  rsi, [fallback_trace]
    mov  ecx, 32
    rep  movsb
.close:
    COPY_FRAG body_end, body_end_len
    mov  rax, rdi
    sub  rax, r8                     ; exact body length
    ret
