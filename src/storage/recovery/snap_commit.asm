; ==============================================================================
; FILE: snap_commit.asm
; MODULE: snap_commit (sign and durably publish the snapshot header)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: storage/recovery
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Encode the 64-byte header, mirror it into the mapped file, then write it at
;   offset 0 of the dataset fd followed by fdatasync: the header write is the
;   single commit point of a snapshot (Story 3.2/3.3). The WAL may only be
;   truncated after this returns 0.
;
; INPUTS:     RDI = snapshot vector count, RSI = checkpoint SeqLSN, EDX = flags
; OUTPUTS:    RAX = 0 committed / -1 I/O fault (header not durable)
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      3 callee pushes keep RSP 16-aligned before every call
; EXTERNS:    snap_hdr_encode, cfg_dimensions, g_dat_fd, g_map_ptr
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern snap_hdr_encode
extern cfg_dimensions
extern g_dat_fd
extern g_map_ptr

global snap_commit

section .bss
alignb 64
snap_hdr_buf: resb SNAP_HDR_SIZE

section .text

; ---------------------------------------------------------------------------
; snap_commit: R12 = count, R13 = ckpt, R14 = flags.
; ---------------------------------------------------------------------------
snap_commit:
    push rbx
    push r12
    push r13
    push r14
    mov  r12, rdi
    mov  r13, rsi
    mov  r14, rdx
    lea  rdi, [snap_hdr_buf]
    mov  rsi, r12
    mov  rdx, r13
    mov  ecx, r14d
    mov  r8d, [cfg_dimensions]
    call snap_hdr_encode
    mov  rdi, [g_map_ptr]            ; mirror: runtime reads the mapped header
    lea  rsi, [snap_hdr_buf]
    mov  ecx, SNAP_HDR_SIZE / 8
    rep  movsq
    mov  edi, [g_dat_fd]             ; lseek(dat_fd, 0, SEEK_SET)
    xor  esi, esi
    xor  edx, edx
    mov  eax, SYS_lseek
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .io
    mov  edi, [g_dat_fd]
    lea  rsi, [snap_hdr_buf]
    mov  edx, SNAP_HDR_SIZE
    DO_SYS_WRITE
    cmp  rax, SNAP_HDR_SIZE
    jne  .io
    mov  edi, [g_dat_fd]
    DO_SYS_FDATASYNC
    cmp  rax, SYS_ERR_MIN
    jae  .io
    xor  eax, eax
    jmp  .out
.io:
    mov  rax, -1
.out:
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
