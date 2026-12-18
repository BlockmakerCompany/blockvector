; ==============================================================================
; FILE: http_trace.asm
; MODULE: emit_trace_header (W3C response propagation)
; MODULE TYPE: Pure
; SUBSYSTEM: net
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.3 response side: append `traceparent: 00-<trace>-<span>-<flags>`
;   + CRLF (70 bytes) to a header buffer when the per-fd conn_trace slot is
;   populated. Used by the /v1/search serializer and by trace_wrap_static
;   (http_trace_wrap.asm) for every static response. Invalid fds or empty
;   slots write nothing.
;
; INPUTS:
;   RDI = cursor, ESI = fd
;
; OUTPUTS & FLAGS:
;   RAX = bytes written (0 or 70); RDI advanced by that amount
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RSI, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 2 callee pushes (no nested calls)
;   Externs: conn_trace (telemetry/trace_ctx.asm)
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern conn_trace

global emit_trace_header

section .rodata
hdr_trace: db TRACEPARENT_HDR
hdr_trace_len equ $ - hdr_trace

section .text

; ---------------------------------------------------------------------------
; emit_trace_header: RDI=cursor, ESI=fd -> RAX=bytes written, RDI advanced.
; ---------------------------------------------------------------------------
emit_trace_header:
    push rbx
    push r12
    mov  ebx, esi
    mov  r12, rdi
    cmp  ebx, MAX_CONNS
    jae  .none
    mov  eax, ebx
    shl  rax, 6
    lea  rcx, [conn_trace]
    cmp  byte [rcx + rax + CT_VALID], 0
    je   .none
    lea  rsi, [hdr_trace]
    mov  ecx, hdr_trace_len
    rep  movsb                       ; "traceparent: "
    mov  word [rdi], "00"
    mov  byte [rdi + 2], '-'
    add  rdi, 3
    mov  eax, ebx
    shl  rax, 6
    lea  rsi, [conn_trace + rax]      ; trace id (32)
    mov  ecx, 32
    rep  movsb
    mov  byte [rdi], '-'
    inc  rdi
    mov  ecx, 16                     ; span id
    rep  movsb
    mov  byte [rdi], '-'
    inc  rdi
    mov  ecx, 2                      ; flags
    rep  movsb
    mov  word [rdi], 0x0A0D
    add  rdi, 2
    mov  rax, rdi
    sub  rax, r12
    jmp  .out
.none:
    xor  eax, eax
.out:
    pop  r12
    pop  rbx
    ret
