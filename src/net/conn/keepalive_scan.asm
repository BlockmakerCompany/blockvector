; ==============================================================================
; FILE: keepalive_scan.asm
; MODULE: header_wants_keepalive
; MODULE TYPE: Pure
; SUBSYSTEM: net/conn
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Case-insensitive scan of a request header block for the token
;   "keep-alive" (Connection header value). Pure and syscall-free so the
;   HTTP framing rules stay unit-testable against crafted buffers.
;
; INPUTS:
;   RDI = buffer (request start), RSI = header length (terminator inclusive)
;
; OUTPUTS & FLAGS:
;   RAX = 1 when the token is present, 0 otherwise
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, R8, R9
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "config.inc"

global header_wants_keepalive

%define TOKEN_LEN 10                    ; len("keep-alive")
%define LOWERCASE_BITS 0x2020202020202020

section .text

; ---------------------------------------------------------------------------
; header_wants_keepalive: fold ASCII with OR 0x20 then compare 8 + 2 bytes.
; ---------------------------------------------------------------------------
header_wants_keepalive:
    xor  eax, eax
    cmp  rsi, TOKEN_LEN
    jb   .ret
    mov  r8, rsi
    sub  r8, TOKEN_LEN                ; last candidate start (inclusive)
    xor  ecx, ecx
.scan:
    cmp  rcx, r8
    ja   .ret
    mov  r9, [rdi + rcx]
    mov  rdx, LOWERCASE_BITS
    or   r9, rdx
    mov  rdx, "keep-ali"
    cmp  r9, rdx
    jne  .next
    movzx r9d, word [rdi + rcx + 8]
    or   r9d, 0x2020
    cmp  r9d, "ve"
    je   .found
.next:
    inc  rcx
    jmp  .scan
.found:
    mov  eax, 1
.ret:
    ret
