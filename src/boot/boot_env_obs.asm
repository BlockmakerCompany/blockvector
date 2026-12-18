; ==============================================================================
; FILE: boot_env_obs.asm
; MODULE: try_parse_telemetry_mode (BLOCKVECTOR_TELEMETRY_MODE)
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Twelve-Factor parser for the Epic 5 telemetry mode: a strict enum
;   (none | pubsub | concrete). `none` is the zero-I/O default; any other
;   value enables the corresponding dispatcher in pubsub_metrics.asm.
;   Malformed values abort the boot with exit code 1.
;
; INPUTS:
;   try_parse_telemetry_mode : RDI -> env string start ("BLOCKVEC..." name)
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 no match; fills g_telemetry_mode (dd)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R8-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required
;   Externs: boot_fatal (boot_env_value.asm)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern boot_fatal

global try_parse_telemetry_mode
global g_telemetry_mode

section .rodata
msg_mode_invalid: db "blockvector: fatal: BLOCKVECTOR_TELEMETRY_MODE must be none|pubsub|concrete", 10
msg_mode_invalid_len equ $ - msg_mode_invalid

section .data
alignb 8
g_telemetry_mode: dd DEFAULT_TELEMETRY_MODE

section .text

; ---------------------------------------------------------------------------
; try_parse_telemetry_mode: "BLOCKVECTOR_TELEMETRY_MODE=" -> strict enum.
; ---------------------------------------------------------------------------
try_parse_telemetry_mode:
    mov  rax, "TOR_TELE"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, "METRY_MO"
    cmp  [rdi+16], rax
    jne  .no
    mov  eax, [rdi+24]
    and  eax, 0xFFFFFF
    cmp  eax, "DE="
    jne  .no
    lea  rsi, [rdi+27]
    cmp  dword [rsi], "none"
    jne  .try_pubsub
    cmp  byte [rsi+4], 0
    jne  .fatal
    mov  dword [g_telemetry_mode], TELEMETRY_MODE_NONE
    mov  eax, 1
    ret
.try_pubsub:
    cmp  dword [rsi], "pubs"
    jne  .try_concrete
    cmp  word [rsi+4], "ub"
    jne  .fatal
    cmp  byte [rsi+6], 0
    jne  .fatal
    mov  dword [g_telemetry_mode], TELEMETRY_MODE_PUBSUB
    mov  eax, 1
    ret
.try_concrete:
    mov  rax, "concrete"
    cmp  [rsi], rax
    jne  .fatal
    cmp  byte [rsi+8], 0
    jne  .fatal
    mov  dword [g_telemetry_mode], TELEMETRY_MODE_CONCRETE
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_mode_invalid
    mov  esi, msg_mode_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret
