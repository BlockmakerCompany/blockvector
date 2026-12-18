; ==============================================================================
; FILE: reactor.asm
; MODULE: init_reactor (per-core listening socket + private epoll)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: net
; ARCH: x86_64 NASM | ABI: System V AMD64
; ==============================================================================
; PURPOSE: 
; INPUTS: 
; OUTPUTS: 
; CLOBBERS: 
; PRESERVED: 
; DEPENDS: 
; PURPOSE: Create one non-blocking listening socket per thread with SO_REUSEADDR + SO_REUSEPORT (set before bind, so every reactor binds the same port), TCP_NODELAY, and register it on the thread's private epoll instance.
; INPUTS: init_reactor : RDI = thread id set_sockopt_one (internal): R12 = fd, ESI = level, EDX = optname
; OUTPUTS: init_reactor : RAX = 0; reactor_ctx[id] = {epfd, listener}; exit 1 on fault
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11
; PRESERVED: RBX (thread id), R12 (listener), R13 (epfd)
; DEPENDS: Alignment: RSP padded to 16 after the 3 callee pushes Externs: cfg_port_net, boot_fatal
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern cfg_port_net
extern boot_fatal

global init_reactor
global reactor_ctx
global reactor_ev

section .rodata
msg_reactor_fail: db "blockvector: fatal: reactor init failed (socket/bind/listen/epoll)", 10
msg_reactor_fail_len equ $ - msg_reactor_fail

section .data
sock_opt_one:      dd 1                   ; setsockopt value (must be real 1)

section .bss
alignb 64
reactor_ctx:       resd 2 * MAX_WORKERS   ; [id] = {epfd dd, listener dd}
alignb 8
reactor_ev:        resb MAX_WORKERS * REACTOR_EV_STRIDE  ; per-thread event scratch

section .text

; ---------------------------------------------------------------------------
; init_reactor: socket -> REUSEADDR -> REUSEPORT -> bind -> listen ->
; TCP_NODELAY -> epoll_create1 -> register listener.
; ---------------------------------------------------------------------------
init_reactor:
    push rbx
    push r12
    push r13
    sub  rsp, 8                       ; 3 pushes + 8 = 32: keep RSP 16-aligned
    mov  ebx, edi                     ; thread id
    mov  edi, AF_INET
    mov  esi, SOCK_STREAM | SOCK_NONBLOCK
    xor  edx, edx
    DO_SYS_SOCKET
    cmp  rax, SYS_ERR_MIN
    jae  .fatal
    mov  r12d, eax                    ; listener fd
    mov  esi, SOL_SOCKET
    mov  edx, SO_REUSEADDR
    call set_sockopt_one
    mov  esi, SOL_SOCKET
    mov  edx, SO_REUSEPORT
    call set_sockopt_one
    sub  rsp, 16                      ; sockaddr_in {family, port, INADDR_ANY}
    mov  word [rsp], AF_INET
    mov  ax, [cfg_port_net]           ; already network byte order
    mov  [rsp+2], ax
    mov  dword [rsp+4], 0             ; sin_addr = 0.0.0.0
    mov  qword [rsp+8], 0             ; sin_zero padding
    mov  eax, SYS_bind
    mov  edi, r12d
    mov  rsi, rsp
    mov  edx, 16
    syscall
    add  rsp, 16
    cmp  rax, SYS_ERR_MIN
    jae  .fatal
    mov  eax, SYS_listen
    mov  edi, r12d
    mov  esi, LISTEN_BACKLOG
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .fatal
    mov  esi, IPPROTO_TCP
    mov  edx, TCP_NODELAY
    call set_sockopt_one
    mov  eax, SYS_epoll_create1       ; private epoll instance per reactor
    xor  edi, edi
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .fatal
    mov  r13d, eax                    ; epfd
    sub  rsp, 16                      ; epoll_event {EPOLLIN, data=listener}
    mov  dword [rsp], EPOLLIN
    mov  [rsp+4], r12
    mov  eax, SYS_epoll_ctl
    mov  edi, r13d
    mov  esi, EPOLL_CTL_ADD
    mov  edx, r12d
    mov  r10, rsp
    syscall
    add  rsp, 16
    cmp  rax, SYS_ERR_MIN
    jae  .fatal
    mov  eax, r13d                    ; publish reactor_ctx[id]
    mov  [reactor_ctx + rbx*8], eax
    mov  eax, r12d
    mov  [reactor_ctx + rbx*8 + 4], eax
    xor  eax, eax
    add  rsp, 8
    pop  r13
    pop  r12
    pop  rbx
    ret
.fatal:
    mov  edi, msg_reactor_fail
    mov  esi, msg_reactor_fail_len
    mov  edx, 1
    call boot_fatal

; ---------------------------------------------------------------------------
; set_sockopt_one: one int-valued option from the shared .bss slot.
; ---------------------------------------------------------------------------
set_sockopt_one:
    mov  eax, SYS_setsockopt
    mov  edi, r12d
    lea  r10, [sock_opt_one]
    mov  r8d, 4
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .fatal
    ret
.fatal:
    mov  edi, msg_reactor_fail
    mov  esi, msg_reactor_fail_len
    mov  edx, 1
    call boot_fatal
