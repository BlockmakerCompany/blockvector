; ==============================================================================
; FILE: proc_stats.asm
; MODULE: proc_rss_bytes / proc_open_fds
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Zero-libc process introspection for the Story 5.1 telemetry snapshot.
;   proc_rss_bytes parses the resident page count from /proc/self/statm and
;   scales it by the 4KiB page size; proc_open_fds counts /proc/self/fd entries
;   via getdents64 (the scanned directory fd itself is included, so the gauge
;   is consistent between consecutive ticks). Only called when a telemetry
;   mode other than none is active.
;
; INPUTS:
;   None
;
; OUTPUTS & FLAGS:
;   proc_rss_bytes -> RAX = RSS bytes (0 on IO fault)
;   proc_open_fds  -> EAX = open fd count (0 on IO fault)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 4 callee pushes + call keep RSP 16-aligned
;   Externs: parse_u64_span (util/parse_u64.asm)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_span

global proc_rss_bytes
global proc_open_fds

section .rodata
path_statm: db "/proc/self/statm", 0
path_fd:    db "/proc/self/fd", 0

section .bss
proc_buf:   resb PROC_BUF_SIZE
dirent_buf: resb DIRENT_BUF_SIZE

section .text

; ---------------------------------------------------------------------------
; proc_rss_bytes -> RAX: statm is "size resident shared ..." in pages.
; ---------------------------------------------------------------------------
proc_rss_bytes:
    push rbx
    push r12
    mov  edi, AT_FDCWD
    lea  rsi, [path_statm]
    xor  edx, edx
    DO_SYS_OPENAT
    cmp  rax, SYS_ERR_MIN
    jae  .zero
    mov  r12d, eax
    mov  edi, r12d
    lea  rsi, [proc_buf]
    mov  edx, PROC_BUF_SIZE - 1
    DO_SYS_READ
    mov  rbx, rax                     ; byte count (kept for the end pointer)
    mov  edi, r12d
    DO_SYS_CLOSE
    test rbx, rbx
    jle  .zero
    mov  byte [proc_buf + rbx], 0
    lea  rdi, [proc_buf]
    lea  rsi, [proc_buf + rbx]
    call parse_u64_span               ; size pages (skipped)
    inc  rdi                          ; past the separator space
    call parse_u64_span               ; resident pages
    test edx, edx
    jz   .zero
    shl  rax, 12                      ; pages * 4096
    jmp  .out
.zero:
    xor  eax, eax
.out:
    pop  r12
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; proc_open_fds -> EAX: iterate /proc/self/fd, skipping "." and "..".
; ---------------------------------------------------------------------------
proc_open_fds:
    push rbx
    push r12
    push r13
    push r14
    mov  edi, AT_FDCWD
    lea  rsi, [path_fd]
    mov  edx, O_RDONLY
    DO_SYS_OPENAT
    cmp  rax, SYS_ERR_MIN
    jae  .zero
    mov  r12d, eax
    xor  ebx, ebx                     ; entry count
.read:
    mov  eax, SYS_getdents64
    mov  edi, r12d
    lea  rsi, [dirent_buf]
    mov  edx, DIRENT_BUF_SIZE
    syscall
    test rax, rax
    jle  .done
    mov  r13, rax                     ; bytes in this batch
    xor  r14d, r14d                   ; batch offset
.entry:
    cmp  r14, r13
    jae  .read
    lea  rdx, [dirent_buf + r14]
    movzx r8d, word [rdx + 16]         ; d_reclen
    cmp  byte [rdx + 19], '.'
    jne  .count
    cmp  byte [rdx + 20], 0
    je   .next
    cmp  byte [rdx + 20], '.'
    jne  .count
    cmp  byte [rdx + 21], 0
    je   .next
.count:
    inc  ebx
.next:
    add  r14, r8
    jmp  .entry
.done:
    mov  edi, r12d
    DO_SYS_CLOSE
    mov  eax, ebx
    jmp  .out
.zero:
    xor  eax, eax
.out:
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
