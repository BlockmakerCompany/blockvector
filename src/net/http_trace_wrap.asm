; ==============================================================================
; FILE: http_trace_wrap.asm
; MODULE: trace_wrap_static (traced static HTTP responses)
; MODULE TYPE: Pure
; SUBSYSTEM: net
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.3: rebuild a pre-assembled HTTP response as
;   [status + headers + CRLF][traceparent line][CRLF] whenever the per-fd
;   conn_trace slot is populated. send_static calls this so every static
;   error and health response propagates the W3C context. Responses without
;   a terminating CRLFCRLF, oversized ones, fds >= MAX_CONNS or empty slots
;   pass through unchanged.
;
; INPUTS:
;   EDI = fd, RSI = response buffer, EDX = response length
;
; OUTPUTS & FLAGS:
;   RSI = response to send, EDX = its length (traced copy or the original)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 3 callee pushes + call keep RSP 16-aligned
;   Externs: conn_trace, emit_trace_header (http_trace.asm)
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern conn_trace
extern emit_trace_header

global trace_wrap_static

section .bss
alignb 64
traced_buf: resb 512

section .text

; ---------------------------------------------------------------------------
; trace_wrap_static: EDI=fd, RSI=buf, EDX=len -> RSI/EDX output pair.
; ---------------------------------------------------------------------------
trace_wrap_static:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  ebx, edi
    mov  r12, rsi                    ; current output buffer
    mov  r14d, edx                   ; original response length
    mov  r13d, edx                   ; current output length
    cmp  ebx, MAX_CONNS
    jae  .out
    mov  eax, ebx
    shl  rax, 6
    lea  rcx, [conn_trace]
    cmp  byte [rcx + rax + CT_VALID], 0
    je   .out
    cmp  r13d, 4
    jb   .out
    cmp  r14d, 440                   ; traced_buf safety bound
    ja   .out
    xor  ecx, ecx
.find:                                ; locate the terminating CRLFCRLF
    lea  eax, [rcx + 4]
    cmp  eax, r14d
    ja   .out
    cmp  dword [r12 + rcx], HDR_TERM
    je   .found
    inc  ecx
    jmp  .find
.found:
    mov  r15d, ecx                   ; header-end offset
    lea  rdi, [traced_buf]
    mov  rsi, r12
    lea  r13d, [r15d + 2]             ; prefix through the last header CRLF
    mov  ecx, r13d
    rep  movsb
    mov  esi, ebx                    ; fd for the trace header emitter
    call emit_trace_header
    add  r13d, eax
    mov  word [rdi], 0x0A0D          ; blank line closes the header block
    add  rdi, 2
    add  r13d, 2
    mov  rsi, r12                   ; preserve the response body, if any
    add  rsi, r15
    add  rsi, 4
    mov  ecx, r14d
    sub  ecx, r15d
    sub  ecx, 4
    mov  eax, ecx
    rep  movsb
    add  r13d, eax
    lea  r12, [traced_buf]
.out:
    mov  rsi, r12
    mov  edx, r13d
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
