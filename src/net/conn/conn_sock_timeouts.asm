; ==============================================================================
; FILE: conn_sock_timeouts.asm
; MODULE: conn_set_socket_timeouts (SO_RCVTIMEO / SO_SNDTIMEO)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: net/conn
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Apply the Story 4.2 kernel-level per-socket timeouts on every accepted
;   fd: SO_RCVTIMEO = header deadline, SO_SNDTIMEO = body/write deadline.
;   struct timeval is built on the reactor's own stack, so concurrent
;   reactors never share scratch storage.
;
; INPUTS:
;   EDI = accepted fd
;
; OUTPUTS & FLAGS:
;   None (void); setsockopt errors are ignored (the watchdog still enforces)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8, R10, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX
;
; STACK & DEPENDENCIES:
;   Alignment: one push + 16 bytes of timeval scratch
;   Externs: g_cfg_header_timeout_ms, g_cfg_body_timeout_ms (conn_watchdog)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_cfg_header_timeout_ms
extern g_cfg_body_timeout_ms

global conn_set_socket_timeouts

section .text

conn_set_socket_timeouts:
    push rbx
    mov  ebx, edi
    sub  rsp, 16
    mov  rax, [g_cfg_header_timeout_ms]
    call .fill_timeval
    mov  eax, SYS_setsockopt
    mov  edi, ebx
    mov  esi, SOL_SOCKET
    mov  edx, SO_RCVTIMEO
    mov  r10, rsp
    mov  r8d, 16
    syscall
    mov  rax, [g_cfg_body_timeout_ms]
    call .fill_timeval
    mov  eax, SYS_setsockopt
    mov  edi, ebx
    mov  esi, SOL_SOCKET
    mov  edx, SO_SNDTIMEO
    mov  r10, rsp
    mov  r8d, 16
    syscall
    add  rsp, 16
    pop  rbx
    ret
.fill_timeval:                        ; RAX = ms -> caller's timeval scratch
    xor  edx, edx                     ; [rsp] is OUR return address: the
    mov  rcx, 1000                    ; caller's buffer starts at [rsp+8]
    div  rcx                          ; RAX = seconds, RDX = millis
    mov  [rsp + 8], rax
    imul rdx, rdx, 1000                ; millis -> microseconds
    mov  [rsp + 16], rdx
    ret
