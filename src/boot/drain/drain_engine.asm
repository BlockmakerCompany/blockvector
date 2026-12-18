; ==============================================================================
; FILE: drain_engine.asm
; MODULE: init_drain_engine / drain_begin / drain_tick
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: boot/drain
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.3 graceful drain. The SIGTERM/SIGINT handler flips the drain flag
;   and writes to a shared eventfd, waking every reactor out of epoll_wait.
;   Each reactor then cuts its own listener once, keeps serving in-flight
;   connections (BODY/WRITE finish, responses forced to Connection: close)
;   and leaves once g_active_conns reaches 0 or its drain deadline expires.
;
; INPUTS:
;   init_drain_engine : none (called once from _start, before workers)
;   drain_begin       : EDI = reactor id, ESI = this reactor's listener fd
;   drain_tick        : EDI = reactor id
;
; OUTPUTS & FLAGS:
;   init_drain_engine : g_shutdown_efd published
;   drain_tick        : EAX = 1 when this reactor may shut down, 0 otherwise
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: callee prologues keep calls 16-aligned
;   Externs: clock_ns_now, g_active_conns
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern clock_ns_now
extern g_active_conns
extern telemetry_flush_final

global init_drain_engine
global drain_begin
global drain_tick
global drain_register_efd
global g_shutdown_efd
global g_cfg_drain_timeout_ms

section .data
alignb 8
g_cfg_drain_timeout_ms: dq DEFAULT_DRAIN_TIMEOUT_MS

section .bss
alignb 8
g_shutdown_efd:   resd 1               ; eventfd2: signal -> epoll wakeup
g_drain_started:  resb MAX_WORKERS     ; listener already closed per reactor
                  resb 8              ; pad to the deadline array
g_drain_deadline: resq MAX_WORKERS     ; per-reactor bounded drain deadline

section .text

; ---------------------------------------------------------------------------
; init_drain_engine: EFD_NONBLOCK | EFD_CLOEXEC eventfd shared by all signals.
; ---------------------------------------------------------------------------
init_drain_engine:
    mov  eax, SYS_eventfd2
    xor  edi, edi                     ; initial counter = 0
    mov  esi, EFD_NONBLOCK | EFD_CLOEXEC
    syscall
    mov  [g_shutdown_efd], eax
    ret

; ---------------------------------------------------------------------------
; drain_register_efd: EDI = this reactor's epoll; subscribe to the shared
; eventfd so SIGTERM wakes epoll_wait immediately instead of the 1ms poll.
; ---------------------------------------------------------------------------
drain_register_efd:
    sub  rsp, 16
    mov  dword [rsp], EPOLLIN
    mov  eax, [g_shutdown_efd]
    mov  qword [rsp + 4], rax          ; data.u64 = eventfd
    mov  eax, SYS_epoll_ctl
    mov  esi, EPOLL_CTL_ADD
    mov  edx, [g_shutdown_efd]
    mov  r10, rsp
    syscall
    add  rsp, 16
    ret

; ---------------------------------------------------------------------------
; drain_begin: idempotent per reactor. First call closes the listener (cut
; ingress) and arms this reactor's deadline.
; ---------------------------------------------------------------------------
drain_begin:
    push rbx
    mov  ebx, edi
    cmp  byte [g_drain_started + rbx], 0
    jne  .out
    mov  byte [g_drain_started + rbx], 1
    mov  edi, esi
    DO_SYS_CLOSE                      ; kernel stops accepting here
    test ebx, ebx
    jnz  .stamp
    call telemetry_flush_final        ; Story 5.2: DRAINING before client drain
.stamp:
    call clock_ns_now
    mov  rcx, [g_cfg_drain_timeout_ms]
    imul rcx, rcx, NS_PER_MS
    add  rax, rcx
    mov  [g_drain_deadline + rbx*8], rax
.out:
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; drain_tick -> EAX: leave when every connection finished or the bound hit.
; ---------------------------------------------------------------------------
drain_tick:
    cmp  dword [g_active_conns], 0     ; all in-flight requests drained
    je   .exit
    push rbx
    mov  ebx, edi
    call clock_ns_now
    cmp  rax, [g_drain_deadline + rbx*8]
    pop  rbx
    jae  .exit                        ; bounded: never hang the container
    xor  eax, eax
    ret
.exit:
    mov  eax, 1
    ret
