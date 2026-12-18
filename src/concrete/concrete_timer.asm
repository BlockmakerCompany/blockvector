; ==============================================================================
; FILE: concrete_timer.asm
; MODULE: concrete_timer_arm (1ms timerfd on reactor 0)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: concrete
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2 scanner clock: create a CLOCK_MONOTONIC timerfd (non-blocking,
;   close-on-exec), program a 1ms interval, and register it in reactor 0's
;   private epoll set. The fd is published in g_data_timer_fd so
;   reactor_dispatch_events can route its EPOLLIN to concrete_data_tick and
;   clear the expiration counter. Any syscall failure exits 5.
;
; INPUTS:  EDI = reactor 0 epoll fd
; OUTPUTS: g_data_timer_fd (dd) published; never returns on failure
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: 2 pushes keep the 32-byte itimerspec frame call-safe
; EXTERNS: boot_fatal
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "concrete_data.inc"

extern boot_fatal

global concrete_timer_arm
global g_data_timer_fd

section .rodata
msg_timer: db "blockvector: fatal: cannot arm the Concrete 1ms data-plane timer", 10
msg_timer_len equ $ - msg_timer

section .bss
alignb 8
g_data_timer_fd: resd 1                  ; 0 until armed; never an epoll payload
                                        ; (stdin is never registered)

section .text

; ---------------------------------------------------------------------------
; concrete_timer_arm: timerfd_create -> timerfd_settime(1ms) -> epoll_ctl.
; ---------------------------------------------------------------------------
concrete_timer_arm:
    push rbx
    push r12
    mov  r12d, edi                  ; reactor 0 epfd
    mov  eax, SYS_timerfd_create
    mov  edi, CLOCK_MONOTONIC
    mov  esi, TFD_NONBLOCK | TFD_CLOEXEC
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .fail
    mov  ebx, eax                   ; timer fd

    sub  rsp, 32                    ; struct itimerspec: interval + value
    mov  qword [rsp], 0
    mov  qword [rsp + 8], NS_PER_MS * CD_TIMER_MS
    mov  qword [rsp + 16], 0
    mov  qword [rsp + 24], NS_PER_MS * CD_TIMER_MS
    mov  eax, SYS_timerfd_settime
    mov  edi, ebx
    xor  esi, esi                   ; TFD_REL flags: relative 1ms
    mov  rdx, rsp
    xor  r10d, r10d                 ; old_value = NULL
    syscall
    add  rsp, 32
    cmp  rax, SYS_ERR_MIN
    jae  .fail

    sub  rsp, 16                    ; epoll_event {EPOLLIN, data = timer fd}
    mov  dword [rsp], EPOLLIN
    mov  [rsp + 4], ebx
    mov  eax, SYS_epoll_ctl
    mov  edi, r12d
    mov  esi, EPOLL_CTL_ADD
    mov  edx, ebx
    mov  r10, rsp
    syscall
    add  rsp, 16
    cmp  rax, SYS_ERR_MIN
    jae  .fail
    mov  [g_data_timer_fd], ebx
    pop  r12
    pop  rbx
    ret
.fail:
    mov  edi, msg_timer
    mov  esi, msg_timer_len
    mov  edx, CONCRETE_EXIT_CONFIG
    call boot_fatal
