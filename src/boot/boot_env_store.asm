; ==============================================================================
; FILE: boot_env_store.asm
; MODULE: try_parse_max_vectors (BLOCKVECTOR_MAX_VECTORS)
; MODULE TYPE: Pure (boot value parser)
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.1 Twelve-Factor switch between the legacy read-only snapshot
;   (0 / unset) and the live writable store (1 .. 1,000,000). A non-numeric
;   or out-of-range value kills the boot (exit 1) instead of guessing.
;
; INPUTS:
;   RDI = full env string ("BLOCKVECTOR_MAX_VECTORS=...")
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 suffix mismatch; cfg_max_vectors filled; exit 1 on a
;   malformed value
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: one push keeps RSP 16-aligned before boot_fatal
;   Externs: parse_u64_nul, boot_fatal
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_nul
extern boot_fatal

global try_parse_max_vectors
global cfg_max_vectors

section .rodata
msg_max_vectors: db "blockvector: fatal: BLOCKVECTOR_MAX_VECTORS must be numeric in 0..1000000", 10
msg_max_vectors_len equ $ - msg_max_vectors

section .data
alignb 8
cfg_max_vectors:   dd 0                     ; 0 = read-only snapshot mode

section .text

; ---------------------------------------------------------------------------
; try_parse_max_vectors: suffix "TOR_MAX_" + "VECTORS=" after the qword gate.
; ---------------------------------------------------------------------------
try_parse_max_vectors:
    mov  rax, "TOR_MAX_"
    cmp  [rdi + 8], rax
    jne  .no
    mov  rax, [rdi + 16]
    mov  rcx, "VECTORS="
    cmp  rax, rcx
    jne  .no
    push rbx                          ; entry 8 + 8 = 16: aligned for calls
    lea  rsi, [rdi + 24]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    cmp  rax, MAX_VECTORS_CEILING
    ja   .fatal
    mov  [cfg_max_vectors], eax
    mov  eax, 1
    pop  rbx
    ret
.fatal:
    mov  edi, msg_max_vectors
    mov  esi, msg_max_vectors_len
    mov  edx, 1
    call boot_fatal                   ; never returns
.no:
    xor  eax, eax
    ret
