; ==============================================================================
; FILE: reload_wakeup.asm
; MODULE: init_reload_engine / reload_register_efd
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: boot/reload
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.4 wakeup plumbing: the eventfd written by the SIGHUP handler and
;   its registration on reactor 0's private epoll, so the reload is parsed in
;   reactor context and never inside the signal handler.
;
; INPUTS:
;   init_reload_engine : none (called once from _start)
;   reload_register_efd: EDI = reactor 0's epoll
;
; OUTPUTS & FLAGS:
;   g_reload_efd published; EPOLLIN event registered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R10, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (syscalls only)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

global init_reload_engine
global reload_register_efd
global g_reload_efd
global g_reload_requested

section .bss
alignb 8
g_reload_efd:       resd 1             ; eventfd2: SIGHUP -> reactor 0
g_reload_requested: resd 1             ; handler flag, cleared by the tick

section .text

; ---------------------------------------------------------------------------
; init_reload_engine: EFD_NONBLOCK | EFD_CLOEXEC eventfd.
; ---------------------------------------------------------------------------
init_reload_engine:
    mov  eax, SYS_eventfd2
    xor  edi, edi
    mov  esi, EFD_NONBLOCK | EFD_CLOEXEC
    syscall
    mov  [g_reload_efd], eax
    ret

; ---------------------------------------------------------------------------
; reload_register_efd: EDI = reactor 0's epoll; data.u64 = eventfd.
; ---------------------------------------------------------------------------
reload_register_efd:
    sub  rsp, 16
    mov  dword [rsp], EPOLLIN
    mov  eax, [g_reload_efd]
    mov  qword [rsp + 4], rax
    mov  eax, SYS_epoll_ctl
    mov  esi, EPOLL_CTL_ADD
    mov  edx, [g_reload_efd]
    mov  r10, rsp
    syscall
    add  rsp, 16
    ret
