; ==============================================================================
; FILE: boot_env_compact.asm
; MODULE: try_parse_compact_threshold (BLOCKVECTOR_COMPACT_THRESHOLD)
; MODULE TYPE: Pure (boot value parser)
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.3 Twelve-Factor knob: percentage of tombstoned slots (0..100)
;   that triggers automatic background compaction. 0 (default / unset)
;   disables it; a non-numeric or out-of-range value kills the boot (exit 1)
;   instead of silently guessing.
;
; INPUTS:
;   RDI = full env string ("BLOCKVECTOR_COMPACT_THRESHOLD=...")
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 suffix mismatch; g_compact_threshold filled;
;   exit 1 on a malformed value
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: one push keeps RSP 16-aligned before boot_fatal
;   Externs: parse_u64_nul, boot_fatal, g_compact_threshold
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_nul
extern boot_fatal
extern g_compact_threshold

global try_parse_compact_threshold

section .rodata
msg_threshold: db "blockvector: fatal: BLOCKVECTOR_COMPACT_THRESHOLD must be numeric in 0..100", 10
msg_threshold_len equ $ - msg_threshold

section .text

; ---------------------------------------------------------------------------
; try_parse_compact_threshold: "TOR_COMP" + "ACT_THRE" + "SHOLD=" gate.
; ---------------------------------------------------------------------------
try_parse_compact_threshold:
    mov  rax, "TOR_COMP"
    cmp  [rdi + 8], rax
    jne  .no
    mov  rax, "ACT_THRE"
    cmp  [rdi + 16], rax
    jne  .no
    cmp  dword [rdi + 24], "SHOL"
    jne  .no
    cmp  byte [rdi + 28], 'D'
    jne  .no
    cmp  byte [rdi + 29], '='
    jne  .no
    push rbx                          ; entry 8 + 8 = 16: aligned for calls
    lea  rsi, [rdi + 30]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    cmp  rax, COMPACT_THRESHOLD_MAX
    ja   .fatal
    mov  [g_compact_threshold], eax
    mov  eax, 1
    pop  rbx
    ret
.fatal:
    mov  edi, msg_threshold
    mov  esi, msg_threshold_len
    mov  edx, 1
    call boot_fatal                   ; never returns
.no:
    xor  eax, eax
    ret
