; ==============================================================================
; FILE: concrete_geom.asm
; MODULE: concrete_validate_geometry (SHM block-map guillotine)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: concrete
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2/7.3 boot guard: the shared Concrete slab block map must be
;   strictly disjoint and inside the application ceiling. Ranges reserved:
;   Block 0 (OFFSET_DIRTY), the "BVM2" telemetry block (only when telemetry
;   mode is concrete), the "BVC2" command block, the payload window and the
;   whole per-shard response region [RESP_BASE .. RESP_BASE +
;   SHARD_COUNT*RESP_BLOCKS - 1]. Blocks 1..47 are the app default; 48..63
;   belong to La Roca Grid unless ALLOW_GRID_BLOCKS=1. Any collision aborts
;   with exit code 5 before a single byte is mapped.
;
; INPUTS:  None (reads the boot globals)
; OUTPUTS: None; returns when the map is valid, never returns on a conflict
; CLOBBERS: RAX, RCX, RDX, R8-R11, FLAGS | PRESERVED: RBX, RBP, R12-R15
; STACK: 2 pushes + 8-byte pad keep calls 16-aligned
; EXTERNS: boot_fatal, g_* concrete + shard + telemetry globals
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "concrete_data.inc"

extern boot_fatal
extern g_telemetry_mode
extern g_concrete_block
extern g_concrete_allow_grid
extern g_concrete_data_enabled
extern g_concrete_cmd_block
extern g_concrete_payload_base
extern g_concrete_payload_blocks
extern g_concrete_resp_base
extern g_concrete_resp_blocks
extern g_cfg_shard_count

global concrete_validate_geometry

section .rodata
msg_block: db "blockvector: fatal: Concrete block map overlaps or exceeds the configured ceiling (block 0 is reserved)", 10
msg_block_len equ $ - msg_block

; Reserve [EAX .. EAX+ECX-1] in the R12 used-block mask; R13D is the ceiling.
%macro RESERVE_RANGE 0
    cmp  eax, 1
    jb   .fatal
    mov  r9d, eax
    add  r9d, ecx
    dec  r9d
    cmp  r9d, r13d
    ja   .fatal
    mov  r8, 1
    shl  r8, cl
    dec  r8
    mov  ecx, eax
    shl  r8, cl
    test r12, r8
    jnz  .fatal
    or   r12, r8
%endmacro

section .text

concrete_validate_geometry:
    push r12
    push r13
    sub  rsp, 8
    mov  r13d, CONCRETE_BLOCK_APP_MAX
    cmp  dword [g_concrete_allow_grid], 0
    je   .ceiling
    mov  r13d, CONCRETE_BLOCK_MAX
.ceiling:
    xor  r12d, r12d                  ; used-block mask (64-bit slab)
    cmp  dword [g_telemetry_mode], TELEMETRY_MODE_CONCRETE
    jne  .no_telemetry
    mov  eax, [g_concrete_block]
    mov  ecx, 1
    RESERVE_RANGE
.no_telemetry:
    cmp  dword [g_concrete_data_enabled], 0
    je   .done
    mov  eax, [g_concrete_cmd_block]
    mov  ecx, 1
    RESERVE_RANGE
    mov  eax, [g_concrete_payload_base]
    mov  ecx, [g_concrete_payload_blocks]
    RESERVE_RANGE
    mov  eax, [g_concrete_resp_base]
    mov  ecx, [g_concrete_resp_blocks]
    imul ecx, [g_cfg_shard_count]
    RESERVE_RANGE
.done:
    add  rsp, 8
    pop  r13
    pop  r12
    ret
.fatal:
    mov  edi, msg_block
    mov  esi, msg_block_len
    mov  edx, CONCRETE_EXIT_CONFIG
    call boot_fatal
