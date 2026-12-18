; ==============================================================================
; FILE: boot_env_shard.asm
; MODULE: try_parse_shard_count / try_parse_shard_id / validate_shard_config
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.1 Twelve-Factor shard topology. BLOCKVECTOR_SHARD_COUNT (1..16,
;   default 1) and BLOCKVECTOR_SHARD_ID (0..count-1, default 0) select this
;   node's partition. The parsers only bound each value individually; the
;   cross-field check (id < count) runs once after envp is fully walked, so
;   variable order in the environment never matters.
;
; INPUTS:
;   try_parse_* : RDI -> env string start ("BLOCKVEC..." full name)
;   validate_shard_config : none
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 no match; fills g_cfg_shard_count / g_cfg_shard_id
;   validate_shard_config: returns when consistent, exit(1) otherwise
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

global try_parse_shard_count
global try_parse_shard_id
global validate_shard_config
global g_cfg_shard_count, g_cfg_shard_id

section .rodata
msg_count_invalid: db "blockvector: fatal: BLOCKVECTOR_SHARD_COUNT must be 1..16", 10
msg_count_invalid_len equ $ - msg_count_invalid
msg_id_invalid: db "blockvector: fatal: BLOCKVECTOR_SHARD_ID must be 0..SHARD_COUNT-1", 10
msg_id_invalid_len equ $ - msg_id_invalid

section .data
alignb 8
g_cfg_shard_count: dd DEFAULT_SHARD_COUNT
g_cfg_shard_id:    dd DEFAULT_SHARD_ID

section .text

; ---------------------------------------------------------------------------
; try_parse_shard_count: "BLOCKVECTOR_SHARD_COUNT=" -> 1..MAX_SHARDS.
; ---------------------------------------------------------------------------
try_parse_shard_count:
    mov  rax, "TOR_SHAR"
    cmp  [rdi+8], rax
    jne  .no
    cmp  dword [rdi+16], "D_CO"
    jne  .no
    cmp  dword [rdi+20], "UNT="
    jne  .no
    lea  rsi, [rdi+24]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    test rax, rax
    jz   .fatal
    cmp  rax, MAX_SHARDS
    ja   .fatal
    mov  [g_cfg_shard_count], eax
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_count_invalid
    mov  esi, msg_count_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_shard_id: "BLOCKVECTOR_SHARD_ID=" -> 0..MAX_SHARDS-1.
; ---------------------------------------------------------------------------
try_parse_shard_id:
    mov  rax, "TOR_SHAR"
    cmp  [rdi+8], rax
    jne  .no
    cmp  dword [rdi+16], "D_ID"
    jne  .no
    cmp  byte [rdi+20], '='
    jne  .no
    lea  rsi, [rdi+21]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    cmp  rax, MAX_SHARDS
    jae  .fatal
    mov  [g_cfg_shard_id], eax
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_id_invalid
    mov  esi, msg_id_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; validate_shard_config: cross-field check after the whole envp was walked.
; ---------------------------------------------------------------------------
validate_shard_config:
    mov  eax, [g_cfg_shard_count]
    mov  ecx, [g_cfg_shard_id]
    cmp  ecx, eax
    jb   .ok
    mov  edi, msg_id_invalid
    mov  esi, msg_id_invalid_len
    mov  edx, 1
    call boot_fatal
.ok:
    ret
