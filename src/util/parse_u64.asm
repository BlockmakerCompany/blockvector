; ==============================================================================
; FILE: parse_u64.asm
; MODULE: parse_u64_span (strict unsigned decimal scanner)
; MODULE TYPE: Pure
; SUBSYSTEM: util
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Scan an unsigned 64-bit decimal integer inside an explicit byte span.
;   Used by the Story 3.1 vector FSM (`"id":<u64>`) and by the
;   `DELETE /v1/vectors/<u64>` path parser. Stops at the first non-digit and
;   rejects empty runs and overflow without any libc/strtoull.
;
; INPUTS:
;   RDI = cursor, RSI = end (exclusive)
;
; OUTPUTS & FLAGS:
;   RAX = parsed value, EDX = 1 consumed / 0 invalid, RDI = first byte after
;   the digit run on success (unchanged on failure); FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, R8-R11, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15, RSI
;
; STACK & DEPENDENCIES:
;   Alignment: not required (leaf, no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

global parse_u64_span

section .text

; ---------------------------------------------------------------------------
; parse_u64_span: R9 is the read cursor, R10 counts digits, R8 keeps the
; caller cursor for the failure path.
; ---------------------------------------------------------------------------
parse_u64_span:
    mov  r8, rdi                      ; caller cursor (restored on failure)
    mov  r9, rdi                      ; read cursor
    xor  eax, eax                     ; accumulator
    xor  r10d, r10d                   ; digit count
.loop:
    cmp  r9, rsi
    jae  .done
    movzx ecx, byte [r9]
    sub  ecx, '0'
    cmp  ecx, 9
    ja   .done                        ; first non-digit terminates the span
    mov  r11, 10
    mul  r11                          ; RDX:RAX = accumulator * 10
    test rdx, rdx
    jnz  .bad                         ; > 2^64 - 1: reject rather than wrap
    add  rax, rcx
    jc   .bad
    inc  r9
    inc  r10d
    jmp  .loop
.done:
    test r10d, r10d
    jz   .bad                         ; empty digit run is not a number
    mov  rdi, r9
    mov  edx, 1
    ret
.bad:
    mov  rdi, r8                      ; failure leaves the cursor untouched
    xor  eax, eax
    xor  edx, edx
    ret
