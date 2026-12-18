; ==============================================================================
; FILE: boot_env_concrete_data.asm
; MODULE: try_parse_concrete_data (DATA_ENABLED / CMD_BLOCK / PAYLOAD_BASE)
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2 Twelve-Factor geometry for the Concrete SHM data plane:
;   BLOCKVECTOR_CONCRETE_DATA_ENABLED (0|1, default 0 = zero timers/SHM
;   syscalls), BLOCKVECTOR_CONCRETE_CMD_BLOCK (0..63, guillotine at init) and
;   BLOCKVECTOR_CONCRETE_PAYLOAD_BASE (0..63). Malformed values exit 1; block
;   collisions are a boot geometry fault (exit 5) checked later.
;
; INPUTS:
;   try_parse_concrete_data : RDI -> env string start ("BLOCKVEC..." full name)
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 no match; fills g_concrete_data_enabled,
;   g_concrete_cmd_block, g_concrete_payload_base (dd)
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
%include "concrete_data.inc"

extern parse_u64_nul
extern boot_fatal

global try_parse_concrete_data
global g_concrete_data_enabled, g_concrete_cmd_block, g_concrete_payload_base

section .rodata
msg_data_invalid: db "blockvector: fatal: BLOCKVECTOR_CONCRETE_DATA_ENABLED must be 0|1", 10
msg_data_invalid_len equ $ - msg_data_invalid
msg_geom_invalid: db "blockvector: fatal: Concrete data plane block index must be 0..63", 10
msg_geom_invalid_len equ $ - msg_geom_invalid

section .data
alignb 8
g_concrete_data_enabled: dd 0
g_concrete_cmd_block:    dd CD_DEFAULT_CMD_BLOCK
g_concrete_payload_base: dd CD_DEFAULT_PAYLOAD_BASE

section .text

; ---------------------------------------------------------------------------
; try_parse_concrete_data: dispatches the three DATA_*/CMD_BLOCK/PAYLOAD_BASE
; suffixes after the common "BLOCKVECTOR_CONCRETE_" gate.
; ---------------------------------------------------------------------------
try_parse_concrete_data:
    mov  rax, "TOR_CONC"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, "RETE_DAT"
    cmp  [rdi+16], rax
    je   .enabled
    mov  rax, "RETE_CMD"
    cmp  [rdi+16], rax
    je   .cmd
    mov  rax, "RETE_PAY"
    cmp  [rdi+16], rax
    je   .payload
    jmp  .no
.enabled:
    cmp  dword [rdi+24], "A_EN"
    jne  .no
    cmp  dword [rdi+28], "ABLE"
    jne  .no
    cmp  word  [rdi+32], "D="
    jne  .no
    lea  rsi, [rdi+34]
    call parse_u64_nul
    test edx, edx
    jnz  .bad_data
    cmp  rax, 1
    ja   .bad_data
    mov  [g_concrete_data_enabled], eax
    mov  eax, 1
    ret
.cmd:
    cmp  dword [rdi+24], "_BLO"
    jne  .no
    cmp  word  [rdi+28], "CK"
    jne  .no
    cmp  byte  [rdi+30], '='
    jne  .no
    lea  rsi, [rdi+31]
    call parse_u64_nul
    test edx, edx
    jnz  .bad_geom
    cmp  rax, CONCRETE_BLOCK_MAX
    ja   .bad_geom
    mov  [g_concrete_cmd_block], eax
    mov  eax, 1
    ret
.payload:
    cmp  dword [rdi+24], "LOAD"
    jne  .no
    cmp  word  [rdi+28], "_B"
    jne  .no
    cmp  dword [rdi+30], "ASE="
    jne  .no
    lea  rsi, [rdi+34]
    call parse_u64_nul
    test edx, edx
    jnz  .bad_geom
    cmp  rax, CONCRETE_BLOCK_MAX
    ja   .bad_geom
    mov  [g_concrete_payload_base], eax
    mov  eax, 1
    ret
.bad_data:
    mov  edi, msg_data_invalid
    mov  esi, msg_data_invalid_len
    mov  edx, 1
    call boot_fatal
.bad_geom:
    mov  edi, msg_geom_invalid
    mov  esi, msg_geom_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret
