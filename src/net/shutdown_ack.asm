; ==============================================================================
; FILE: shutdown_ack.asm
; MODULE: shutdown_reactor_exit (graceful reactor teardown)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: net
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.3 drain tail: the listener was already cut by drain_begin, so a
;   reactor only closes its private epoll and acks. The last acking reactor
;   fdatasyncs the WAL and dataset, closes the storage/telemetry fds, unmaps
;   the dataset and calls exit_group(0). Every other reactor exits its own
;   thread. In-flight requests were drained before acking.
;
; INPUTS:
;   R12 = this thread's epfd (listener already closed by the drain engine)
;
; OUTPUTS & FLAGS:
;   Never returns; process ends with code 0 after the bounded drain
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R14, R15 (no return path)
;
; STACK & DEPENDENCIES:
;   Alignment: not required
;   Externs: g_shutdown_acks (here), g_worker_count, g_map_ptr, g_map_bytes,
;            g_pubsub_fd, g_wal_fd, g_dat_fd
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_worker_count
extern g_map_ptr
extern g_map_bytes
extern g_pubsub_fd
extern g_wal_fd
extern g_dat_fd
extern telemetry_flush_final
extern flush_log_ring
extern log_event

global shutdown_reactor_exit
global g_shutdown_acks

section .rodata
ev_drain: db "drain"
ev_drain_len equ $ - ev_drain

section .bss
g_shutdown_acks: resd 1                ; reactors that left their loop

section .text

; ---------------------------------------------------------------------------
; shutdown_reactor_exit: R12 = epfd (from reactor_loop).
; ---------------------------------------------------------------------------
shutdown_reactor_exit:
    mov  edi, r12d                     ; release the private epoll instance
    DO_SYS_CLOSE
    lock inc dword [g_shutdown_acks]
    mov  eax, [g_shutdown_acks]
    cmp  eax, [g_worker_count]         ; last acker: acks == W
    jb   .thread_exit                 ; not last: kill only this thread
    mov  edi, [g_wal_fd]               ; last reactor: durability barrier
    cmp  edi, STDERR_FD
    jbe  .no_wal
    DO_SYS_FDATASYNC
    mov  edi, [g_wal_fd]
    DO_SYS_CLOSE
.no_wal:
    mov  edi, [g_dat_fd]
    cmp  edi, STDERR_FD
    jbe  .no_dat
    DO_SYS_FDATASYNC
    mov  edi, [g_dat_fd]
    DO_SYS_CLOSE
.no_dat:
    mov  rdi, [g_map_ptr]             ; release the whole mapping
    mov  rsi, [g_map_bytes]           ; (page-aligned base + full length)
    test rdi, rdi
    jz   .pubsub
    DO_SYS_MUNMAP
.pubsub:
    call telemetry_flush_final         ; Story 5.1: best-effort final frame
    mov  edi, LOG_LEVEL_INFO          ; Story 5.4: deterministic drain record
    lea  rsi, [ev_drain]
    mov  edx, ev_drain_len
    call log_event
    call flush_log_ring               ; Story 5.4: final consumer drain
    mov  eax, [g_pubsub_fd]
    test eax, eax
    jz   .exit0
    mov  edi, eax
    DO_SYS_CLOSE
.exit0:
    xor  edi, edi                     ; clean container exit code 0
    DO_SYS_EXIT_GROUP
.thread_exit:
    xor  edi, edi                     ; this thread only; the process lives
    DO_SYS_THREAD_EXIT
