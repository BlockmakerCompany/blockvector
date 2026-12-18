; ==============================================================================
; FILE: boot_env_reload.asm
; MODULE: try_parse_config_file (BLOCKVECTOR_CONFIG_FILE)
; MODULE TYPE: Pure
; SUBSYSTEM: boot/ops
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.4: override the runtime.env path read by SIGHUP hot reload. The
;   envp area lives for the whole process, so only pointer + length are
;   stored; an empty value is rejected at boot (exit 1).
;
; INPUTS:
;   RDI = full env string ("BLOCKVECTOR_CONFIG_FILE=...")
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 suffix mismatch; g_cfg_file_ptr/len filled
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required
;   Externs: g_cfg_file_ptr, g_cfg_file_len (boot/reload/hot_reload.asm)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_cfg_file_ptr
extern g_cfg_file_len

global try_parse_config_file

section .text

; ---------------------------------------------------------------------------
; try_parse_config_file: "TOR_CONF" + "IG_FILE=" (16-byte gate).
; ---------------------------------------------------------------------------
try_parse_config_file:
    mov  rax, "TOR_CONF"
    cmp  [rdi + 8], rax
    jne  .no
    mov  rax, [rdi + 16]
    mov  rcx, "IG_FILE="
    cmp  rax, rcx
    jne  .no
    lea  rsi, [rdi + 24]
    cmp  byte [rsi], 0                ; empty path: nothing to reload ever
    je   .no
    mov  [g_cfg_file_ptr], rsi
    xor  ecx, ecx
.len:
    cmp  byte [rsi + rcx], 0
    je   .done
    inc  ecx
    jmp  .len
.done:
    mov  [g_cfg_file_len], rcx
    mov  eax, 1
    ret
.no:
    xor  eax, eax
    ret
