; ==============================================================================
; FILE: boot_env_interval.asm
; MODULE: try_parse_metrics_interval (BLOCKVECTOR_METRICS_INTERVAL)
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Twelve-Factor parser for the metrics flush period (Story 2.8): strict
;   decimal milliseconds inside 1..METRICS_INTERVAL_MAX_MS. Malformed values
;   abort the boot with exit code 1.
;
; INPUTS:
;   try_parse_metrics_interval: RDI -> env string start
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 no match; fills g_metrics_interval_ms (qword)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R9 (via parse_u64_nul), FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R8, R10-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required
;   Externs: parse_u64_nul, boot_fatal (boot_env_value.asm)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_nul
extern boot_fatal

global try_parse_metrics_interval
global try_parse_metrics_interval_ms
global g_metrics_interval_ms

section .rodata
msg_interval_invalid: db "blockvector: fatal: BLOCKVECTOR_METRICS_INTERVAL must be 1..3600000 (ms)", 10
msg_interval_invalid_len equ $ - msg_interval_invalid

section .data
g_metrics_interval_ms:  dq DEFAULT_METRICS_INTERVAL_MS

section .text

; try_parse_metrics_interval: match "TOR_METRICS_INTERVAL=" then a strict
; decimal ms value inside 1..METRICS_INTERVAL_MAX_MS.
try_parse_metrics_interval:
    mov  rax, "TOR_METR"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, [rdi+16]                ; "ICS_INTE" is the next 8 bytes
    mov  rcx, "ICS_INTE"
    cmp  rax, rcx
    jne  .no
    mov  rax, [rdi+24]                ; "RVAL=" + 3 value bytes
    shl  rax, 24                      ; keep only the low 5 bytes
    shr  rax, 24
    mov  rcx, "RVAL="
    cmp  rax, rcx
    jne  .no
    lea  rsi, [rdi+29]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal_interval
    test rax, rax
    jz   .fatal_interval
    cmp  rax, METRICS_INTERVAL_MAX_MS
    ja   .fatal_interval
    mov  [g_metrics_interval_ms], rax
    mov  eax, 1
    ret
.fatal_interval:
    mov  edi, msg_interval_invalid
    mov  esi, msg_interval_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_metrics_interval_ms: Story 5.1 spelling
; "BLOCKVECTOR_METRICS_INTERVAL_MS=" -> same 1..METRICS_INTERVAL_MAX_MS slot.
; ---------------------------------------------------------------------------
try_parse_metrics_interval_ms:
    mov  rax, "TOR_METR"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, [rdi+16]                ; "ICS_INTE"
    mov  rcx, "ICS_INTE"
    cmp  rax, rcx
    jne  .no
    cmp  dword [rdi+24], "RVAL"
    jne  .no
    mov  eax, [rdi+28]
    and  eax, 0xFFFFFF
    cmp  eax, "_MS"
    jne  .no
    cmp  byte [rdi+31], '='
    jne  .no
    lea  rsi, [rdi+32]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    test rax, rax
    jz   .fatal
    cmp  rax, METRICS_INTERVAL_MAX_MS
    ja   .fatal
    mov  [g_metrics_interval_ms], rax
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_interval_invalid
    mov  esi, msg_interval_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret
