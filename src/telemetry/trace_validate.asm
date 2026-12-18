; ==============================================================================
; FILE: trace_validate.asm
; MODULE: trace_validate (strict W3C Trace Context Level 1 grammar)
; MODULE TYPE: Pure
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Validate the exact 55-byte `traceparent` value
;   `00-<32 lowercase hex>-<16 lowercase hex>-<2 lowercase hex>`: version 00,
;   hyphens at +2/+35/+52, lowercase hex only (uppercase rejects), and both
;   trace id and parent id non-zero. Flags may be zero.
;
; INPUTS:
;   RDI = value start (55 bytes already bounds-checked by the caller)
;
; OUTPUTS & FLAGS:
;   EAX = 1 valid / 0 malformed; FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (saved), RBP, RSI, R8-R15
;
; STACK & DEPENDENCIES:
;   Alignment: one callee push keeps RSP 16-aligned before hex_run
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "config.inc"

global trace_validate

section .text

; ---------------------------------------------------------------------------
; trace_validate: RDI = 55-byte value -> EAX.
; ---------------------------------------------------------------------------
trace_validate:
    push rbx
    mov  rbx, rdi
    cmp  word [rbx], "00"             ; version must be 00
    jne  .bad
    cmp  byte [rbx + 2], '-'
    jne  .bad
    cmp  byte [rbx + 35], '-'
    jne  .bad
    cmp  byte [rbx + 52], '-'
    jne  .bad
    lea  rdi, [rbx + 3]               ; trace id: 32 hex, non-zero
    mov  ecx, 32
    call hex_run
    test eax, eax
    jz   .bad
    test edx, edx
    jz   .bad
    lea  rdi, [rbx + 36]              ; parent id: 16 hex, non-zero
    mov  ecx, 16
    call hex_run
    test eax, eax
    jz   .bad
    test edx, edx
    jz   .bad
    lea  rdi, [rbx + 53]              ; flags: 2 hex (00 allowed)
    mov  ecx, 2
    call hex_run
    jmp  .out
.bad:
    xor  eax, eax
.out:
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; hex_run: RDI = chars, ECX = count -> EAX = 1 all lowercase hex / 0 bad;
; EDX = OR of the nibble values (0 proves an all-'0' run). RSI/R8-R15 kept.
; ---------------------------------------------------------------------------
hex_run:
    xor  edx, edx
.loop:
    test ecx, ecx
    jz   .ok
    movzx eax, byte [rdi]
    sub  eax, '0'
    cmp  eax, 9
    jbe  .acc
    add  eax, '0'
    sub  eax, 'a'                     ; uppercase hex is rejected
    cmp  eax, 5
    ja   .bad
    add  eax, 10
.acc:
    or   edx, eax
    inc  rdi
    dec  ecx
    jmp  .loop
.ok:
    mov  eax, 1
    ret
.bad:
    xor  eax, eax
    ret
