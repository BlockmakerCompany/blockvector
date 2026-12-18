; ==============================================================================
; FILE: boot_env_concrete_block.asm
; MODULE: try_parse_concrete_block / try_parse_concrete_allow_grid
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Twelve-Factor parsers for the Concrete producer geometry:
;   BLOCKVECTOR_CONCRETE_BLOCK (0..63; the 0 and Grid-ceiling guillotine runs
;   at init) and BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS (0|1, raises the app
;   ceiling from 47 to 63 for non-Grid topologies). Malformed values abort
;   the boot with exit code 1.
;
; INPUTS:
;   try_parse_* : RDI -> env string start ("BLOCKVEC..." full name)
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 no match; fills g_concrete_block (dd) and
;   g_concrete_allow_grid (dd)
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

global try_parse_concrete_block
global try_parse_concrete_allow_grid
global g_concrete_block, g_concrete_allow_grid

section .rodata
msg_block_invalid: db "blockvector: fatal: BLOCKVECTOR_CONCRETE_BLOCK must be 0..63", 10
msg_block_invalid_len equ $ - msg_block_invalid
msg_allow_invalid: db "blockvector: fatal: BLOCKVECTOR_CONCRETE_ALLOW_GRID_BLOCKS must be 0|1", 10
msg_allow_invalid_len equ $ - msg_allow_invalid

section .data
alignb 8
g_concrete_block:      dd CONCRETE_BLOCK_DEFAULT
g_concrete_allow_grid: dd 0

section .text

; ---------------------------------------------------------------------------
; try_parse_concrete_block: "BLOCKVECTOR_CONCRETE_BLOCK=" -> 0..63.
; ---------------------------------------------------------------------------
try_parse_concrete_block:
    mov  rax, "TOR_CONC"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, "RETE_BLO"
    cmp  [rdi+16], rax
    jne  .no
    cmp  word [rdi+24], "CK"
    jne  .no
    cmp  byte [rdi+26], '='
    jne  .no
    lea  rsi, [rdi+27]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    cmp  rax, CONCRETE_BLOCK_MAX
    ja   .fatal
    mov  [g_concrete_block], eax
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_block_invalid
    mov  esi, msg_block_invalid_len
    mov  edx, CONCRETE_EXIT_CONFIG    ; geometry faults are exit code 5
    call boot_fatal
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_concrete_allow_grid: "...ALLOW_GRID_BLOCKS=" -> 0|1.
; ---------------------------------------------------------------------------
try_parse_concrete_allow_grid:
    mov  rax, "TOR_CONC"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, "RETE_ALL"
    cmp  [rdi+16], rax
    jne  .no
    mov  rax, "OW_GRID_"
    cmp  [rdi+24], rax
    jne  .no
    cmp  dword [rdi+32], "BLOC"
    jne  .no
    cmp  word [rdi+36], "KS"
    jne  .no
    cmp  byte [rdi+38], '='
    jne  .no
    lea  rsi, [rdi+39]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    cmp  rax, 1
    ja   .fatal
    mov  [g_concrete_allow_grid], eax
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_allow_invalid
    mov  esi, msg_allow_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret
