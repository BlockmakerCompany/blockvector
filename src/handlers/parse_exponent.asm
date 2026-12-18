; ==============================================================================
; FILE: parse_exponent.asm
; MODULE: parse_exponent_apply (JSON exponent tail of a number)
; MODULE TYPE: Pure
; SUBSYSTEM: handlers
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Parse the optional exponent tail (e/E, optional +/-, 1..9 digits capped
;   inside the pow10 table range) and scale the running accumulator by
;   10^exp with a single table multiply.
;
; INPUTS:
;   RDI = cursor (pointing at 'e' or 'E'), RSI = end, XMM1 = accumulator
;
; OUTPUTS & FLAGS:
;   RAX = 0 ok / 1 malformed, RDI = advanced cursor, XMM1 = scaled value
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RDI, R9, R10, XMM1, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, RSI, RDX, RCX, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

global parse_exponent_apply

section .rodata
%include "pow10.inc"

section .text

; ---------------------------------------------------------------------------
; parse_exponent_apply: the exponent value is capped at 9 so the table index
; (9 +/- exp) always stays inside [0, 18].
; ---------------------------------------------------------------------------
parse_exponent_apply:
    inc  rdi                          ; consume the 'e' / 'E'
    xor  r9d, r9d                     ; exponent sign (1 = negative)
    cmp  rdi, rsi
    jae  .bad
    cmp  byte [rdi], '-'
    jne  .no_esgn
    inc  r9d
    inc  rdi
    jmp  .e_digits
.no_esgn:
    cmp  byte [rdi], '+'              ; JSON permits an explicit plus
    jne  .e_digits
    inc  rdi
.e_digits:
    cmp  rdi, rsi
    jae  .bad
    movzx eax, byte [rdi]
    sub  eax, '0'
    cmp  eax, 9
    ja   .bad                         ; exponent with no digits
    inc  rdi
    cmp  eax, 9
    ja   .bad                         ; beyond the pow10 table range
.exp_loop:
    cmp  rdi, rsi
    jae  .e_apply
    movzx r10d, byte [rdi]            ; digit scratch: R10 is dead here and
    sub  r10d, '0'                    ; the caller's out pointers (RDX/RCX)
    cmp  r10d, 9                      ; must survive untouched
    ja   .e_apply
    lea  eax, [rax + rax*4]           ; exp * 5
    lea  eax, [rax + rax]             ; exp * 10
    add  eax, r10d
    inc  rdi
    cmp  eax, 9
    ja   .bad
    jmp  .exp_loop
.e_apply:
    test r9d, r9d
    jz   .e_pos
    neg  eax                          ; negative exponent -> low table half
.e_pos:
    add  eax, 9                       ; table index = 9 + exponent
    lea  r10, [pow10_f32]             ; index-form loads cannot be RIP-relative
    vmulss xmm1, xmm1, dword [r10 + rax*4]
    xor  eax, eax
    ret
.bad:
    mov  eax, 1
    ret
