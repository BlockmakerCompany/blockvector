; ==============================================================================
; FILE: runtime_enum.asm
; MODULE: runtime_apply_enum (log level / WAL sync mode matching)
; MODULE TYPE: Pure
; SUBSYSTEM: boot/reload
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Matches the string-valued reload keys against their enums and stores the
;   numeric value in the shadow image. Kept separate from runtime_apply so
;   each module stays inside the 150-line budget.
;
; INPUTS:
;   RDI = value string, ESI = kind (RK_LOG / RK_SYNC), EDX = shadow offset
;
; OUTPUTS & FLAGS:
;   EAX = 0 accepted / 1 rejected
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: one push keeps nested calls aligned
;   Externs: str_eq, g_reload_shadow
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern str_eq
extern g_reload_shadow

global runtime_apply_enum

section .rodata
v_info:     db "INFO", 0
v_debug:    db "DEBUG", 0
v_warn:     db "WARN", 0
v_error:    db "ERROR", 0
v_always:   db "always", 0
v_periodic: db "periodic", 0
v_none:     db "none", 0

section .text

; ---------------------------------------------------------------------------
; runtime_apply_enum: RBX = shadow offset survives every compare.
; ---------------------------------------------------------------------------
runtime_apply_enum:
    push rbx
    mov  ebx, edx
    cmp  esi, RK_LOG
    jne  .sync
    mov  esi, LOG_LEVEL_INFO
    lea  rdx, [v_info]
    call .match
    jc   .ok
    mov  esi, LOG_LEVEL_DEBUG
    lea  rdx, [v_debug]
    call .match
    jc   .ok
    mov  esi, LOG_LEVEL_WARN
    lea  rdx, [v_warn]
    call .match
    jc   .ok
    mov  esi, LOG_LEVEL_ERROR
    lea  rdx, [v_error]
    call .match
    jc   .ok
    jmp  .reject
.sync:
    mov  esi, WAL_SYNC_ALWAYS
    lea  rdx, [v_always]
    call .match
    jc   .ok
    mov  esi, WAL_SYNC_PERIODIC
    lea  rdx, [v_periodic]
    call .match
    jc   .ok
    mov  esi, WAL_SYNC_NONE
    lea  rdx, [v_none]
    call .match
    jc   .ok
.reject:
    mov  eax, 1
    jmp  .out
.ok:
    xor  eax, eax
.out:
    pop  rbx
    ret
; .match: RDI = value, RSI = enum value, RDX = expected string. CF=1 on match.
.match:
    push rsi
    mov  rsi, rdx
    call str_eq
    pop  rsi
    test eax, eax
    jz   .no
    lea  rdx, [g_reload_shadow]
    mov  [rdx + rbx], esi
    stc
    ret
.no:
    clc
    ret
