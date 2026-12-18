; ==============================================================================
; FILE: tx_commit.asm
; MODULE: concrete_tx_commit (anti-torn multi-block mailbox commit)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: concrete/tx
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.3 publication sequence for the staged mailbox: CRC32C over
;   [+4 .. RESP_BLOCKS*64) stored at [+0] in the stage, copy of [+4..end] into
;   this shard's window, SFENCE, CRC store, SFENCE, one LOCK OR of the exact
;   RESP_BLOCKS-bit mask into OFFSET_DIRTY, then a 1-byte MSG_DONTWAIT UDP
;   wake-up to CONCRETE_PORT+1. A polling reader therefore always sees a
;   complete, CRC-consistent multi-block snapshot.
;
; INPUTS:  None (g_concrete_resp_stage already populated)
; OUTPUTS: None; SHM window committed + dirty bits set + datagram sent
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: 2 pushes + 8-byte pad keep calculate_crc32 16-aligned
; EXTERNS: calculate_crc32, g_concrete_shm_base, g_concrete_udp_fd,
;          g_concrete_target, g_concrete_resp_base/blocks, g_cfg_shard_id
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "concrete_data.inc"

extern calculate_crc32
extern g_concrete_shm_base
extern g_concrete_udp_fd
extern g_concrete_target
extern g_concrete_resp_base
extern g_concrete_resp_blocks
extern g_cfg_shard_id
extern g_concrete_resp_stage

global concrete_tx_commit

section .rodata
wake_byte: db "!"

section .text

concrete_tx_commit:
    push rbx
    push r12
    sub  rsp, 8
    lea  rdi, [g_concrete_resp_stage + 4]
    mov  esi, [g_concrete_resp_blocks]
    shl  esi, 6
    sub  esi, 4
    call calculate_crc32
    mov  dword [g_concrete_resp_stage], eax

    mov  eax, [g_concrete_resp_blocks]
    imul eax, [g_cfg_shard_id]
    add  eax, [g_concrete_resp_base]
    shl  rax, 6
    add  rax, [g_concrete_shm_base]
    mov  r12, rax                   ; this shard's mailbox window

    lea  rsi, [g_concrete_resp_stage + 4]
    lea  rdi, [r12 + 4]
    mov  ecx, [g_concrete_resp_blocks]
    shl  ecx, 6
    sub  ecx, 4
    rep  movsb
    sfence                          ; payload visible before the CRC field
    mov  eax, [g_concrete_resp_stage]
    mov  [r12], eax
    sfence                          ; CRC visible before the dirty bits

    mov  rdx, 1
    mov  ecx, [g_concrete_resp_blocks]
    shl  rdx, cl
    dec  rdx
    mov  ecx, [g_concrete_resp_blocks]
    imul ecx, [g_cfg_shard_id]
    add  ecx, [g_concrete_resp_base]
    shl  rdx, cl                    ; ((1 << RESP_BLOCKS) - 1) << start
    mov  rax, [g_concrete_shm_base]
    lock or qword [rax + CONCRETE_OFFSET_DIRTY], rdx

    mov  edi, [g_concrete_udp_fd]
    lea  rsi, [wake_byte]
    mov  edx, 1
    mov  r10d, MSG_DONTWAIT
    lea  r8, [g_concrete_target]
    mov  r9d, 16
    mov  eax, SYS_sendto
    syscall
    add  rsp, 8
    pop  r12
    pop  rbx
    ret
