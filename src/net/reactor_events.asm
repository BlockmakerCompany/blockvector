; ==============================================================================
; FILE: reactor_events.asm
; MODULE: reactor_dispatch_events (per-event routing)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: net
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Walk one epoll_wait batch: clear eventfd wakeups, route the listener to
;   accept_ready, dead sockets to conn_release and readable clients to
;   client_readable. Eventfd events restart the walk (level-triggered epoll
;   re-reports the rest) so the caller's loop state is never corrupted.
;
; INPUTS:
;   EDI = event count, RBX = reactor id, R12 = epfd, R13 = listener fd
;
; OUTPUTS & FLAGS:
;   None (void); all events of the batch are consumed or restarted
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12, R13 (R14/R15 saved locally)
;
; STACK & DEPENDENCIES:
;   Alignment: 4 pushes + 8 keep calls 16-aligned
;   Externs: reactor_ev, accept_ready, client_readable, conn_release,
;            g_shutdown_efd, g_reload_efd, g_draining_flag, hot_reload_tick
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern reactor_ev
extern accept_ready
extern client_readable
extern conn_release
extern g_shutdown_efd
extern g_reload_efd
extern g_draining_flag
extern hot_reload_tick
extern concrete_data_tick
extern g_data_timer_fd

global reactor_dispatch_events

section .text

reactor_dispatch_events:
    push rbx
    push rbp
    push r14
    push r15
    sub  rsp, 8                      ; eventfd read scratch + call alignment
    mov  r15d, edi                   ; event count
    xor  ebp, ebp                    ; event index
    lea  r14, [reactor_ev]
    mov  rax, rbx
    shl  rax, 8
    lea  rax, [rax + rax*2]           ; id * 768
    add  r14, rax                    ; this thread's event scratch
.ev:
    cmp  ebp, r15d
    jae  .out
    mov  rax, rbp
    lea  rax, [rax + rax*2]
    shl  rax, 2                      ; index * 12 (epoll_event stride)
    lea  rsi, [r14 + rax]
    mov  edx, [rsi + 4]               ; data.u64 low dword = fd
    cmp  edx, [g_data_timer_fd]
    je   .data_ev
    cmp  edx, [g_shutdown_efd]
    je   .drain_ev
    cmp  edx, [g_reload_efd]
    je   .reload_ev
    cmp  dword [g_draining_flag], 0
    jne  .check_hup                  ; listener already cut
    cmp  edx, r13d
    je   .accept
.check_hup:
    test dword [rsi], EPOLLERR | EPOLLHUP
    jz   .readable
    mov  edi, edx                    ; dead socket: release the fd slot
    call conn_release
    jmp  .next
.readable:
    mov  edi, edx
    call client_readable             ; read -> frame -> route (owns fd fate)
    jmp  .next
.accept:
    mov  edi, edx                    ; listener fd
    mov  esi, r12d                   ; epfd for EPOLL_CTL_ADD
    mov  edx, ebx                    ; reactor id -> conn_meta ownership
    call accept_ready
    jmp  .next
.drain_ev:
    mov  edi, [g_shutdown_efd]        ; clear the eventfd counter
    lea  rsi, [rsp]
    mov  edx, 8
    xor  eax, eax                    ; SYS_read
    syscall
    jmp  .out                        ; level-triggered: re-report the rest
.reload_ev:
    mov  edi, [g_reload_efd]
    lea  rsi, [rsp]
    mov  edx, 8
    xor  eax, eax
    syscall
    call hot_reload_tick             ; parse + validate + commit (reactor 0)
    jmp  .out
.data_ev:
    mov  edi, [g_data_timer_fd]       ; consume the expiration counter
    lea  rsi, [rsp]
    mov  edx, 8
    xor  eax, eax
    syscall
    call concrete_data_tick          ; Story 7.2 BVC2 scanner
    jmp  .next
.next:
    inc  ebp
    jmp  .ev
.out:
    add  rsp, 8
    pop  r15
    pop  r14
    pop  rbp
    pop  rbx
    ret
