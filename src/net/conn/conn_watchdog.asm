; ==============================================================================
; FILE: conn_watchdog.asm
; MODULE: watchdog_sweep (per-reactor connection reaper)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: net/conn
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.2 timeout enforcement: every 250ms walk the conn_meta entries
;   owned by this reactor and compare the state deadline (header, body,
;   write, idle) against CLOCK_MONOTONIC. Expired request states answer 408
;   and close; idle sockets close silently. During drain the idle grace is
;   short so the process can exit promptly.
;
; INPUTS:
;   EDI = reactor id
;
; OUTPUTS & FLAGS:
;   None (void); expired fds are closed through conn_release
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15 via the function's own push/pop
;
; STACK & DEPENDENCIES:
;   Alignment: 5 pushes + 8 keep calls 16-aligned
;   Externs: clock_ns_now, conn_meta, conn_release, send_408, g_draining_flag
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern clock_ns_now
extern conn_meta
extern conn_release
extern send_408
extern g_draining_flag

global watchdog_sweep
global g_cfg_header_timeout_ms
global g_cfg_body_timeout_ms
global g_cfg_idle_timeout_ms
global g_sweep_due

section .data
alignb 8
g_cfg_header_timeout_ms: dq DEFAULT_HEADER_TIMEOUT_MS
g_cfg_body_timeout_ms:   dq DEFAULT_BODY_TIMEOUT_MS
g_cfg_idle_timeout_ms:   dq DEFAULT_IDLE_TIMEOUT_MS

section .bss
alignb 8
g_sweep_due: resq MAX_WORKERS          ; per-reactor next sweep timestamp (ns)

section .text

; ---------------------------------------------------------------------------
; watchdog_sweep: classify by state, pick the deadline, reap when now > due.
; ---------------------------------------------------------------------------
watchdog_sweep:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 8
    mov  ebx, edi
    call clock_ns_now
    mov  r12, rax
    cmp  r12, [g_sweep_due + rbx*8]
    jb   .out
    lea  rax, [r12 + WATCHDOG_SWEEP_MS * NS_PER_MS]
    mov  [g_sweep_due + rbx*8], rax
    mov  r13d, 3                      ; fds 0-2 are the std descriptors
.loop:
    cmp  r13d, MAX_CONNS
    jae  .out
    mov  eax, r13d
    shl  rax, 5
    lea  r14, [conn_meta]
    add  r14, rax
    cmp  byte [r14 + CM_STATE], CONN_FREE
    je   .next
    cmp  byte [r14 + CM_REACTOR], bl
    jne  .next                        ; another reactor owns this connection
    movzx eax, byte [r14 + CM_STATE]
    cmp  eax, CONN_BODY
    je   .body
    cmp  eax, CONN_IDLE
    je   .idle
    cmp  eax, CONN_WRITE
    je   .write
    mov  r15, [r14 + CM_ACCEPT_NS]     ; HDR: request start
    mov  rax, [g_cfg_header_timeout_ms]
    jmp  .check
.body:
    mov  r15, [r14 + CM_ACCEPT_NS]
    mov  rax, [g_cfg_body_timeout_ms]
    jmp  .check
.write:
    mov  r15, [r14 + CM_LAST_IO_NS]
    mov  rax, [g_cfg_body_timeout_ms]
    jmp  .check
.idle:
    mov  r15, [r14 + CM_LAST_IO_NS]
    cmp  dword [g_draining_flag], 0
    jne  .drain_idle
    mov  rax, [g_cfg_idle_timeout_ms]
    jmp  .check
.drain_idle:
    mov  eax, DRAIN_GRACE_MS           ; give probes a short window, then reap
.check:
    imul rax, rax, NS_PER_MS
    add  r15, rax
    cmp  r12, r15
    jbe  .next                        ; still inside its deadline
    movzx r15d, byte [r14 + CM_STATE]
    mov  edi, r13d
    cmp  r15d, CONN_IDLE
    je   .silent
    call send_408                     ; 408 + conn_release (clears the slot)
    jmp  .next
.silent:
    call conn_release                 ; idle keep-alive: silent close
.next:
    inc  r13d
    jmp  .loop
.out:
    add  rsp, 8
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
