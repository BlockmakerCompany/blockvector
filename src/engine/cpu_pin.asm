; ==============================================================================
; FILE: cpu_pin.asm
; MODULE: pin_to_cpu / worker_thread_main (thread root)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: engine | ARCH: x86_64 NASM | ABI: SysV AMD64
; ==============================================================================
; PURPOSE: pin a thread to one core (sched_setaffinity with a 1-bit mask) and
;   run the reactor root: pin -> init_reactor -> reactor_main (never returns).
; INPUTS: pin_to_cpu: RDI = global core bit index; worker_thread_main: RDI = id
; OUTPUTS: pin_to_cpu: RAX = 0; fatal exit 1 on failure; thread root: never
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11
; PRESERVED: RBX (both routines)
; DEPENDS: g_cpu_bit_idx, worker_stacks (worker_pool.asm), net reactor chain
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern boot_fatal
extern init_reactor
extern reactor_main
extern g_cpu_bit_idx
extern worker_stacks
extern g_aff_buf

global pin_to_cpu
global worker_thread_main

section .rodata
msg_pin_fail: db "blockvector: fatal: sched_setaffinity failed", 10
msg_pin_fail_len equ $ - msg_pin_fail

section .text

; ---------------------------------------------------------------------------
; pin_to_cpu: build a 1-bit mask and sched_setaffinity(0, 128, mask).
; ---------------------------------------------------------------------------
pin_to_cpu:
    push rbx
    mov  ebx, edi
    xor  eax, eax
    mov  ecx, 16
.zero:
    mov  [g_aff_buf + rcx*8 - 8], rax
    loop .zero                        ; offsets 120..0, rcx 16 -> 0
    mov  rcx, rbx
    shr  rcx, 6                       ; qword slot in the mask
    mov  rax, rbx
    and  eax, 63                      ; bit inside that qword
    bts  qword [g_aff_buf + rcx*8], rax
    mov  eax, SYS_sched_setaffinity
    xor  edi, edi
    mov  esi, 128
    lea  rdx, [g_aff_buf]
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .fatal
    pop  rbx
    ret
.fatal:
    mov  edi, msg_pin_fail
    mov  esi, msg_pin_fail_len
    mov  edx, 1
    call boot_fatal


; ---------------------------------------------------------------------------
; worker_thread_main: thread root. Pin, build the per-thread reactor, serve.
; The worker id is kept on the private stack; scan_loop reads it via RBX.
; ---------------------------------------------------------------------------
worker_thread_main:
    push rdi                          ; id lives on this private stack
    xor  r15d, r15d                   ; last scanned epoch = 0 (inherited
                                      ; garbage after clone)
    mov  rdi, [g_cpu_bit_idx + rdi*4] ; global core bit for this id
    call pin_to_cpu
    mov  rdi, [rsp]                   ; restore id for reactor creation
    call init_reactor
    mov  rdi, [rsp]
    call reactor_main                 ; never returns
.hang:                                ; defensive: unreachable
    jmp  .hang
