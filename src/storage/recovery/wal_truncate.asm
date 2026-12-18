; ==============================================================================
; FILE: wal_truncate.asm
; MODULE: wal_truncate_to (durable WAL tail drop)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: storage/recovery
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Shrinks the Write-Ahead Log to an exact byte size and flushes the metadata
;   with fdatasync. Used after a snapshot commit (the log is fully contained
;   in the dataset) and by boot-time salvage. The caller must have committed
;   the snapshot header first, otherwise acknowledged writes would be lost.
;
; INPUTS:     RDI = new WAL size in bytes
; OUTPUTS:    RAX = 0 (fdatasync result not interpreted: best effort flush)
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      one push keeps RSP 16-aligned (no calls besides the syscalls)
; EXTERNS:    g_wal_fd
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_wal_fd

global wal_truncate_to

section .text

wal_truncate_to:
    push rbx
    mov  rbx, rdi
    mov  edi, [g_wal_fd]
    mov  rsi, rbx
    DO_SYS_FTRUNCATE
    mov  edi, [g_wal_fd]
    DO_SYS_FDATASYNC
    xor  eax, eax
    pop  rbx
    ret
