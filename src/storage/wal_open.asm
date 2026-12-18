; ==============================================================================
; FILE: wal_open.asm
; MODULE: wal_open (derive <dataset>.wal and open it append-only)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.1 WAL bootstrap: derive the log path from the configured dataset
;   path by appending ".wal" in static .bss, then open it with
;   O_WRONLY|O_CREAT|O_APPEND so every frame lands at the tail atomically.
;   Any failure is a boot fault (exit 1): a live store without a WAL must
;   never answer writes.
;
; INPUTS:
;   None (reads cfg_filename_ptr / cfg_filename_len)
;
; OUTPUTS & FLAGS:
;   RAX = 0; g_wal_fd published; fatal exit 1 on path overflow/open failure
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (only boot_fatal is called from a padded frame)
;   Externs: boot_fatal, cfg_filename_ptr, cfg_filename_len, g_wal_fd
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern boot_fatal
extern cfg_filename_ptr
extern cfg_filename_len
extern g_wal_fd

global wal_open

section .rodata
wal_suffix:      db ".wal", 0
wal_suffix_len   equ $ - wal_suffix        ; includes the NUL

msg_wal_path:    db "blockvector: fatal: dataset path too long for the WAL sibling", 10
msg_wal_path_len equ $ - msg_wal_path

msg_wal_open:    db "blockvector: fatal: cannot open the Write-Ahead Log file", 10
msg_wal_open_len equ $ - msg_wal_open

section .bss
alignb 8
wal_path:        resb WAL_PATH_MAX

section .text

; ---------------------------------------------------------------------------
; wal_open: compose "<cfg_filename>.wal" and openat it.
; ---------------------------------------------------------------------------
wal_open:
    push rbx                          ; entry 8 + 8 = 16 -> RSP 16-aligned

    mov  rcx, [cfg_filename_len]
    lea  rax, [rcx + WAL_PATH_EXTRA]
    cmp  rax, WAL_PATH_MAX
    ja   .path_fail

    lea  rdi, [wal_path]
    mov  rsi, [cfg_filename_ptr]
    rep  movsb                        ; dataset path bytes
    lea  rsi, [wal_suffix]
    mov  rcx, WAL_PATH_EXTRA          ; ".wal" + NUL
    rep  movsb

    mov  edi, AT_FDCWD
    lea  rsi, [wal_path]
    mov  edx, O_RDWR | O_CREAT | O_APPEND ; RW: recovery reads/truncates, writes append
    mov  r10d, OPEN_MODE_RW
    DO_SYS_OPENAT
    cmp  rax, SYS_ERR_MIN
    jae  .open_fail
    mov  [g_wal_fd], eax

    xor  eax, eax
    pop  rbx
    ret
.path_fail:
    mov  edi, msg_wal_path
    mov  esi, msg_wal_path_len
    mov  edx, 1
    call boot_fatal                   ; never returns
.open_fail:
    mov  edi, msg_wal_open
    mov  esi, msg_wal_open_len
    mov  edx, 1
    call boot_fatal                   ; never returns
