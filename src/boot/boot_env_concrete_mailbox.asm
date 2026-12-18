; ==============================================================================
; FILE: boot_env_concrete_mailbox.asm
; MODULE: try_parse_concrete_mailbox (PAYLOAD_BLOCKS / RESP_BASE / RESP_BLOCKS)
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2/7.3 mailbox geometry: BLOCKVECTOR_CONCRETE_PAYLOAD_BLOCKS
;   (1..48 blocks of 64B per transfer chunk), BLOCKVECTOR_CONCRETE_RESP_BASE
;   (0..63 first response block) and BLOCKVECTOR_CONCRETE_RESP_BLOCKS
;   (1..16 blocks owned per shard). Malformed values exit 1; cross-range
;   collisions are a boot geometry fault (exit 5) checked at init.
;
; INPUTS:  try_parse_concrete_mailbox : RDI -> env string start ("BLOCKVEC...")
; OUTPUTS: RAX = 1 consumed / 0 no match; fills g_concrete_payload_blocks,
;          g_concrete_resp_base, g_concrete_resp_blocks (dd)
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R9 (via parse_u64_nul), FLAGS
; PRESERVED: RBX, RBP, R8, R10-R15
; STACK: Alignment: not required
;        Externs: parse_u64_nul, boot_fatal (boot_env_value.asm)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "concrete_data.inc"

extern parse_u64_nul
extern boot_fatal

global try_parse_concrete_mailbox
global g_concrete_payload_blocks, g_concrete_resp_base, g_concrete_resp_blocks

%macro PARSE_FAULT 2
    mov  edi, %1
    mov  esi, %2
    mov  edx, 1
    call boot_fatal
%endmacro

section .rodata
msg_pay_blocks: db "blockvector: fatal: BLOCKVECTOR_CONCRETE_PAYLOAD_BLOCKS must be 1..48", 10
msg_pay_blocks_len equ $ - msg_pay_blocks
msg_resp_base: db "blockvector: fatal: BLOCKVECTOR_CONCRETE_RESP_BASE must be 0..63", 10
msg_resp_base_len equ $ - msg_resp_base
msg_resp_blocks: db "blockvector: fatal: BLOCKVECTOR_CONCRETE_RESP_BLOCKS must be 1..16", 10
msg_resp_blocks_len equ $ - msg_resp_blocks

section .data
alignb 8
g_concrete_payload_blocks: dd CD_DEFAULT_PAYLOAD_BLOCKS
g_concrete_resp_base:      dd CD_DEFAULT_RESP_BASE
g_concrete_resp_blocks:    dd CD_DEFAULT_RESP_BLOCKS

section .text

; ---------------------------------------------------------------------------
; try_parse_concrete_mailbox: common "BLOCKVECTOR_CONCRETE_" gate, then the
; PAYLOAD_BLOCKS / RESP_BASE / RESP_BLOCKS suffixes.
; ---------------------------------------------------------------------------
try_parse_concrete_mailbox:
    mov  rax, "TOR_CONC"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, "RETE_PAY"
    cmp  [rdi+16], rax
    je   .payload_blocks
    mov  rax, "RETE_RES"
    cmp  [rdi+16], rax
    jne  .no
    cmp  dword [rdi+24], "P_BA"
    je   .resp_base
    cmp  dword [rdi+24], "P_BL"
    je   .resp_blocks
    jmp  .no
.payload_blocks:
    cmp  dword [rdi+24], "LOAD"
    jne  .no
    cmp  dword [rdi+28], "_BLO"
    jne  .no
    cmp  dword [rdi+32], "CKS="
    jne  .no
    lea  rsi, [rdi+36]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal_pb
    test rax, rax
    jz   .fatal_pb
    cmp  rax, CD_PAYLOAD_BLOCKS_MAX
    ja   .fatal_pb
    mov  [g_concrete_payload_blocks], eax
    mov  eax, 1
    ret
.resp_base:
    cmp  word  [rdi+28], "SE"
    jne  .no
    cmp  byte  [rdi+30], '='
    jne  .no
    lea  rsi, [rdi+31]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal_rb
    cmp  rax, CONCRETE_BLOCK_MAX
    ja   .fatal_rb
    mov  [g_concrete_resp_base], eax
    mov  eax, 1
    ret
.resp_blocks:
    cmp  dword [rdi+28], "OCKS"
    jne  .no
    cmp  byte  [rdi+32], '='
    jne  .no
    lea  rsi, [rdi+33]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal_rk
    test rax, rax
    jz   .fatal_rk
    cmp  rax, CD_RESP_BLOCKS_MAX
    ja   .fatal_rk
    mov  [g_concrete_resp_blocks], eax
    mov  eax, 1
    ret
.fatal_pb:
    PARSE_FAULT msg_pay_blocks, msg_pay_blocks_len
.fatal_rb:
    PARSE_FAULT msg_resp_base, msg_resp_base_len
.fatal_rk:
    PARSE_FAULT msg_resp_blocks, msg_resp_blocks_len
.no:
    xor  eax, eax
    ret
