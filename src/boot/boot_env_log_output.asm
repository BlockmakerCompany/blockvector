; ==============================================================================
; FILE: boot_env_log_output.asm
; MODULE: try_parse_log_output (BLOCKVECTOR_LOG_OUTPUT)
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Twelve-Factor parser for the Story 5.4 log sink: `stdout` or `stderr`
;   (default stderr). The chosen fd is switched to O_NONBLOCK at boot by
;   init_async_log so the ring consumer can never block a reactor.
;
; INPUTS:
;   try_parse_log_output : RDI -> env string start ("BLOCKVEC..." name)
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 no match; fills g_log_output (dd)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RSI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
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

global try_parse_log_output
global g_log_output

section .rodata
msg_output_invalid: db "blockvector: fatal: BLOCKVECTOR_LOG_OUTPUT must be stdout|stderr", 10
msg_output_invalid_len equ $ - msg_output_invalid

section .data
alignb 8
g_log_output: dd LOG_OUTPUT_STDERR

section .text

; ---------------------------------------------------------------------------
; try_parse_log_output: "BLOCKVECTOR_LOG_OUTPUT=" -> stdout | stderr.
; ---------------------------------------------------------------------------
try_parse_log_output:
    mov  rax, "TOR_LOG_"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, [rdi+16]                ; "OUTPUT=" + 1 beyond
    shl  rax, 16
    shr  rax, 16
    mov  rcx, "OUTPUT="
    cmp  rax, rcx
    jne  .no
    lea  rsi, [rdi+23]
    cmp  dword [rsi], "stdo"
    jne  .try_err
    cmp  word [rsi+4], "ut"
    jne  .fatal
    cmp  byte [rsi+6], 0
    jne  .fatal
    mov  dword [g_log_output], LOG_OUTPUT_STDOUT
    mov  eax, 1
    ret
.try_err:
    cmp  dword [rsi], "stde"
    jne  .fatal
    cmp  word [rsi+4], "rr"
    jne  .fatal
    cmp  byte [rsi+6], 0
    jne  .fatal
    mov  dword [g_log_output], LOG_OUTPUT_STDERR
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_output_invalid
    mov  esi, msg_output_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret
