; ==============================================================================
; FILE: json_util.asm
; MODULE: skip_ws / expect (JSON FSM byte helpers)
; MODULE TYPE: Pure
; SUBSYSTEM: handlers
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Shared byte-level helpers for the strict /search FSM: skip JSON
;   whitespace (space, tab, LF, CR) and consume one mandatory byte.
;
; INPUTS:
;   skip_ws : RDI = cursor, RSI = end
;   expect  : RDI = cursor, RSI = end, EDX = required byte
;
; OUTPUTS & FLAGS:
;   skip_ws : RDI = first non-whitespace position
;   expect  : RAX = 1 matched (RDI advanced) / 0 no match (RDI untouched)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, RDX, RSI, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

global skip_ws
global expect

section .text

; ---------------------------------------------------------------------------
; skip_ws: advance over 0x20 / 0x09 / 0x0A / 0x0D only. Stops at end or any
; other byte; the caller owns the structural validation.
; ---------------------------------------------------------------------------
skip_ws:
.loop:
    cmp  rdi, rsi
    jae  .ret
    movzx eax, byte [rdi]
    cmp  al, ' '
    je   .adv
    cmp  al, 9                        ; tab
    je   .adv
    cmp  al, 10                       ; LF (pretty-printed payloads)
    je   .adv
    cmp  al, 13                       ; CR
    je   .adv
.ret:
    ret
.adv:
    inc  rdi
    jmp  .loop

; ---------------------------------------------------------------------------
; expect: consume exactly one required byte. Fail leaves the cursor intact so
; callers can branch to .bad without unwinding anything.
; ---------------------------------------------------------------------------
expect:
    cmp  rdi, rsi
    jae  .no
    cmp  byte [rdi], dl
    jne  .no
    inc  rdi
    mov  eax, 1
    ret
.no:
    xor  eax, eax
    ret
