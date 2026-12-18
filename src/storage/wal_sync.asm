; ==============================================================================
; FILE: wal_sync.asm
; MODULE: wal_sync_if_needed (reloadable WAL durability mode)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.4 knob: the WAL durability barrier becomes hot-reloadable.
;   always (default) = fdatasync every frame; periodic = every 64th frame;
;   none = never (benchmark / disposable data). Called by append_wal under
;   the WAL spinlock, so the mode read is naturally serialized.
;
; INPUTS:
;   None (reads g_wal_sync_mode and g_wal_fd)
;
; OUTPUTS & FLAGS:
;   RAX = 0 synced or skipped / -1 fdatasync failure
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDI, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no calls)
;   Externs: g_wal_fd (wal.asm)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_wal_fd

global g_wal_sync_mode
global wal_sync_if_needed

section .data
alignb 8
g_wal_sync_mode: dd WAL_SYNC_ALWAYS
sync_counter:    dd 0

section .text

wal_sync_if_needed:
    cmp  dword [g_wal_sync_mode], WAL_SYNC_NONE
    je   .ok
    cmp  dword [g_wal_sync_mode], WAL_SYNC_PERIODIC
    jne  .sync
    lock inc dword [sync_counter]
    test dword [sync_counter], WAL_SYNC_PERIOD_MASK
    jnz  .ok
.sync:
    mov  edi, [g_wal_fd]
    DO_SYS_FDATASYNC
    cmp  rax, SYS_ERR_MIN
    jae  .fail
.ok:
    xor  eax, eax
    ret
.fail:
    mov  eax, -1
    ret
