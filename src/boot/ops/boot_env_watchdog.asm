; ==============================================================================
; FILE: boot_env_watchdog.asm
; MODULE: try_parse_header/body/idle_timeout_ms
; MODULE TYPE: Pure
; SUBSYSTEM: boot/ops
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Twelve-Factor parsers for the Story 4.2 watchdog deadlines. Each gate
;   matches its full BLOCKVECTOR_* name after the shared BLOCKVEC prefix and
;   validates 1..600000 ms; malformed values kill the boot (exit 1).
;
; INPUTS:
;   try_parse_* : RDI = full env string ("BLOCKVECTOR_...")
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 suffix mismatch; fills g_cfg_*_timeout_ms
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: one push keeps RSP 16-aligned before boot_fatal
;   Externs: parse_u64_nul, boot_fatal, g_cfg_*_timeout_ms (conn_watchdog)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_nul
extern boot_fatal
extern g_cfg_header_timeout_ms
extern g_cfg_body_timeout_ms
extern g_cfg_idle_timeout_ms

global try_parse_header_timeout
global try_parse_body_timeout
global try_parse_idle_timeout

%define TIMEOUT_CEILING 600000            ; 10 minutes

section .rodata
msg_timeout: db "blockvector: fatal: BLOCKVECTOR_*_TIMEOUT_MS must be numeric in 1..600000", 10
msg_timeout_len equ $ - msg_timeout

section .text

; ---------------------------------------------------------------------------
; try_parse_header_timeout: "TOR_HEAD" + "ER_TIMEO" + "UT_MS=".
; ---------------------------------------------------------------------------
try_parse_header_timeout:
    mov  rax, "TOR_HEAD"
    cmp  [rdi + 8], rax
    jne  .no
    mov  rax, [rdi + 16]
    mov  rcx, "ER_TIMEO"
    cmp  rax, rcx
    jne  .no
    mov  rax, [rdi + 24]
    shl  rax, 16                      ; keep the 6 bytes of "UT_MS="
    shr  rax, 16
    mov  rcx, "UT_MS="
    cmp  rax, rcx
    jne  .no
    lea  rsi, [rdi + 30]
    mov  rdx, g_cfg_header_timeout_ms
    jmp  parse_and_store
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_body_timeout: "TOR_BODY" + "TIMEOUT_" + "MS=".
; ---------------------------------------------------------------------------
try_parse_body_timeout:
    mov  rax, "TOR_BODY"
    cmp  [rdi + 8], rax
    jne  .no
    mov  rax, [rdi + 16]
    mov  rcx, "_TIMEOUT"
    cmp  rax, rcx
    jne  .no
    mov  eax, [rdi + 24]
    shl  eax, 8                       ; keep the 3 bytes of "_MS="
    shr  eax, 8
    cmp  eax, "_MS"
    jne  .no
    lea  rsi, [rdi + 28]
    mov  rdx, g_cfg_body_timeout_ms
    jmp  parse_and_store
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_idle_timeout: "TOR_IDLE" + "TIMEOUT_" + "MS=".
; ---------------------------------------------------------------------------
try_parse_idle_timeout:
    mov  rax, "TOR_IDLE"
    cmp  [rdi + 8], rax
    jne  .no
    mov  rax, [rdi + 16]
    mov  rcx, "_TIMEOUT"
    cmp  rax, rcx
    jne  .no
    mov  eax, [rdi + 24]
    shl  eax, 8                       ; keep the 3 bytes of "_MS="
    shr  eax, 8
    cmp  eax, "_MS"
    jne  .no
    lea  rsi, [rdi + 28]
    mov  rdx, g_cfg_idle_timeout_ms
    jmp  parse_and_store
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; parse_and_store: RSI = digits, RDX = target qword. Shared tail.
; ---------------------------------------------------------------------------
parse_and_store:
    push rdx                          ; target survives parse_u64_nul (aligned)
    call parse_u64_nul
    pop  rcx
    test edx, edx
    jnz  .fatal
    test rax, rax
    jz   .fatal
    cmp  rax, TIMEOUT_CEILING
    ja   .fatal
    mov  [rcx], rax
    mov  eax, 1
    ret
.fatal:
    push rbx                          ; entry 8 + 8 = 16: aligned for the call
    mov  edi, msg_timeout
    mov  esi, msg_timeout_len
    mov  edx, 1
    call boot_fatal
