; ==============================================================================
; FILE: reactor_loop.asm
; MODULE: reactor_main (event loop)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: net
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Run one reactor thread forever: poll g_job_epoch for scan-job dispatch,
;   wait on the thread's private epoll instance, hand each batch to
;   reactor_dispatch_events, and on SIGTERM/SIGINT switch to the Story 4.3
;   drain mode (listener cut, in-flight served, bounded exit).
;
; INPUTS:
;   reactor_main : RDI = thread id; never returns
;
; OUTPUTS & FLAGS:
;   None (serves until process exit)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (id), R12 (epfd), R13 (listener), R14 (ctx base), R15 (last epoch)
;
; STACK & DEPENDENCIES:
;   Alignment: 5 pushes + 16 keep calls 16-aligned; [rsp] = id
;   Externs: reactor_ctx/reactor_ev (reactor.asm), g_job_epoch, scan_loop,
;            reactor_dispatch_events, telemetry_tick, compact_tick,
;            shutdown_reactor_exit, watchdog_sweep, g_draining_flag,
;            drain_begin, drain_tick, drain_register_efd, reload_register_efd
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern reactor_ctx
extern reactor_ev
extern g_job_epoch
extern scan_loop
extern reactor_dispatch_events
extern telemetry_tick
extern flush_log_ring
extern compact_tick
extern shutdown_reactor_exit
extern watchdog_sweep
extern g_draining_flag
extern drain_begin
extern drain_tick
extern drain_register_efd
extern reload_register_efd
extern concrete_timer_arm
extern g_concrete_data_enabled

global reactor_main

section .text

reactor_main:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 16                     ; id slot + call alignment
    mov  [rsp], rdi                  ; stash thread id for scan dispatch
    mov  ebx, edi
    lea  r14, [reactor_ctx]
    mov  r12d, [r14 + rbx*8]          ; epfd
    mov  r13d, [r14 + rbx*8 + 4]      ; listener fd
    mov  edi, r12d
    call drain_register_efd          ; SIGTERM wakes this epoll immediately
    test ebx, ebx
    jnz  .no_reload_efd
    mov  edi, r12d
    call reload_register_efd         ; SIGHUP is parsed by reactor 0 only
.no_reload_efd:
    test ebx, ebx                     ; Story 7.2: reactor 0 owns the 1ms
    jnz  .no_data_timer              ; Concrete data-plane scanner timer
    cmp  dword [g_concrete_data_enabled], 0
    je   .no_data_timer
    mov  edi, r12d
    call concrete_timer_arm
.no_data_timer:
    xor  r15d, r15d                  ; last scanned job epoch
.loop:
    cmp  dword [g_draining_flag], 0   ; SIGTERM/SIGINT received?
    je   .serving
    mov  edi, ebx                    ; Story 4.3: cut ingress once per reactor
    mov  esi, r13d
    call drain_begin
    mov  edi, ebx
    call drain_tick                  ; EAX=1 -> drained or deadline expired
    test eax, eax
    jnz  .shutdown
.serving:
    mov  edi, ebx                    ; Story 4.2: reap expired conns (250ms)
    call watchdog_sweep
    cmp  dword [g_draining_flag], 0
    jne  .no_pub
    test ebx, ebx
    jnz  .no_pub
    call telemetry_tick              ; master reactor publishes metrics
    call compact_tick                ; Story 3.3 threshold watermark
    call flush_log_ring              ; Story 5.4 single-consumer drain
.no_pub:
    cmp  dword [g_draining_flag], 0
    jne  .no_scan
    mov  eax, [g_job_epoch]           ; scan dispatch: <= 1ms worst case
    cmp  eax, r15d
    jne  .scan_job
.no_scan:
    mov  edi, r12d
    lea  rsi, [reactor_ev]
    mov  rax, rbx
    shl  rax, 8                      ; id * 256
    lea  rax, [rax + rax*2]           ; id * 768
    add  rsi, rax                    ; per-thread event scratch
    mov  eax, SYS_epoll_wait          ; number LAST: rsi math clobbers RAX
    mov  rdx, REACTOR_EV_MAX
    mov  r10d, REACTOR_EV_TIMEOUT
    cmp  dword [g_draining_flag], 0
    je   .wait
    mov  r10d, EPOLL_TIMEOUT_DRAIN    ; bounded 50ms while draining
.wait:
    syscall
    cmp  rax, SYS_ERR_MIN
    ja   .loop                       ; EINTR / signal -> retry
    test rax, rax
    jz   .loop                       ; timeout -> re-check epoch/drain
    mov  edi, eax                    ; event count
    call reactor_dispatch_events     ; handles efd/listener/clients
    jmp  .loop
.shutdown:
    call shutdown_reactor_exit       ; ack; last reactor flushes and exits
.scan_job:
    mov  ebx, [rsp]                  ; heap id for scan_loop
    call scan_loop                   ; claim chunks, feed this heap
    mov  r15d, [g_job_epoch]          ; mark this job consumed
    jmp  .loop
