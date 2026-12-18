; ==============================================================================
; FILE: signal_shutdown.asm
; MODULE: init_signal_handlers (SIGTERM/SIGINT shutdown gate)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Install raw rt_sigaction handlers for SIGINT/SIGTERM so `docker stop`
;   flips g_shutdown_flag to 1. x86_64 raw signal delivery REQUIRES the
;   SA_RESTORER flag pointing at a two-instruction rt_sigreturn trampoline;
;   without it the kernel cannot unwind the signal frame and the process
;   crashes on return. The handler only stores the flag — all teardown
;   (listener close, munmap, exit_group) happens in the reactor loops
;   (net/shutdown_ack.asm) where it is safe to call syscalls.
;
; INPUTS:
;   init_signal_handlers: none (called once from _start)
;
; OUTPUTS & FLAGS:
;   Handlers installed; g_shutdown_flag published for the whole engine
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R10, R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required
;   Externs: none
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_shutdown_efd
extern g_reload_efd
extern g_reload_requested

global init_signal_handlers
global g_shutdown_flag
global g_draining_flag

section .rodata
sig_wake_word: dq 1                    ; eventfd payload written by the handler

section .bss
g_draining_flag:                      ; Story 4.3 authoritative name
g_shutdown_flag: resd 1               ; 0 = serving, 1 = draining/tearing down
act:             resb 32              ; struct sigaction {hnd,flags,restorer,mask}

section .text

; ---------------------------------------------------------------------------
; sig_return_trampoline: SA_RESTORER target — raw sys_rt_sigreturn.
; ---------------------------------------------------------------------------
sig_return_trampoline:
    mov  eax, SYS_rt_sigreturn
    syscall

; ---------------------------------------------------------------------------
; signal_set_shutdown: handler body. One flag store plus one async-signal-safe
; 8-byte write to the shared eventfd; register state is restored by the
; kernel's signal frame, so this body may clobber freely.
; ---------------------------------------------------------------------------
signal_set_shutdown:
    mov  dword [g_draining_flag], 1
    mov  edi, [g_shutdown_efd]
    lea  rsi, [sig_wake_word]
    mov  edx, 8
    mov  eax, SYS_write
    syscall
    ret

; ---------------------------------------------------------------------------
; signal_reload: SIGHUP body (Story 4.4). Only a flag store + an eventfd
; write; the actual runtime.env parsing runs on reactor 0.
; ---------------------------------------------------------------------------
signal_reload:
    mov  dword [g_reload_requested], 1
    mov  edi, [g_reload_efd]
    lea  rsi, [sig_wake_word]
    mov  edx, 8
    mov  eax, SYS_write
    syscall
    ret

; ---------------------------------------------------------------------------
; init_signal_handlers: same sigaction for SIGINT and SIGTERM.
; ---------------------------------------------------------------------------
init_signal_handlers:
    lea  rax, [signal_set_shutdown]
    mov  [act], rax                   ; sa_handler
    mov  qword [act + 8], SA_RESTORER ; sa_flags
    lea  rax, [sig_return_trampoline]
    mov  [act + 16], rax              ; sa_restorer
    mov  qword [act + 24], 0          ; sa_mask (empty set)
    mov  edi, SIGINT
    call .install
    mov  edi, SIGTERM
    call .install
    lea  rax, [signal_reload]          ; Story 4.4: SIGHUP hot reload
    mov  [act], rax
    mov  edi, SIGHUP
.install:
    lea  rsi, [act]
    xor  edx, edx                     ; old act: NULL
    mov  r10d, 8                      ; sigsetsize
    DO_SYS_RT_SIGACTION
    ret
