; ==============================================================================
; FILE: worker_pool.asm
; MODULE: init_worker_pool (topology detect + clone spawn)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: engine
; ARCH: x86_64 NASM | ABI: System V AMD64
; ==============================================================================
; PURPOSE: sched_getaffinity topology (cap 64), master pin, clone W-1
;   worker_thread_main roots with static 16KB .bss stacks.
; INPUTS: none
; OUTPUTS: RAX = 0; g_worker_count/g_job_epoch/worker_ctx
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11
; PRESERVED: RBX, R12
; DEPENDS: boot_fatal, pin_to_cpu, worker_thread_main (cpu_pin.asm)
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern boot_fatal

global init_worker_pool
extern pin_to_cpu
extern worker_thread_main
extern g_cpu_bit_idx
extern worker_stacks
global g_worker_count
global g_job_epoch
global worker_ctx

section .rodata
msg_pool_fail: db "blockvector: fatal: worker pool init failed", 10
msg_pool_fail_len equ $ - msg_pool_fail

section .data
alignb 8
g_worker_count:    dd 0                   ; W (master included)
g_job_epoch:       dd 0                   ; dispatch epoch watched by reactors

section .bss
alignb 64
global g_aff_buf
g_cpu_mask:        resb 128               ; sched_getaffinity target
g_aff_buf:         resb 128               ; sched_setaffinity scratch
alignb 4
g_cpu_bit_idx:     resd MAX_WORKERS       ; i-th set bit -> global core number
alignb 1024
worker_ctx:        resb (MAX_WORKERS + 1) * WC_STRIDE ; [id] + master slot
alignb 64
worker_stacks:     resb MAX_WORKERS * WORKER_STACK_SIZE

section .text

; ---------------------------------------------------------------------------
; ---------------------------------------------------------------------------

; ---------------------------------------------------------------------------
; init_worker_pool: enumerate affinity bits, pin master, clone W-1 workers.
; Child path: the clone syscall returns 0 on the NEW stack, so control lands
; right after the syscall with RBX preserved -> jump to the thread root.
; ---------------------------------------------------------------------------
init_worker_pool:
    push rbx
    push r12
    mov  eax, SYS_sched_getaffinity
    xor  edi, edi
    mov  esi, 128
    lea  rdx, [g_cpu_mask]
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .fatal
    mov  rcx, rax                     ; bytes written
    add  rcx, 7
    shr  rcx, 3                       ; qwords to scan
    xor  r8d, r8d                     ; found bits
    xor  r9d, r9d                     ; qword index
.scan_q:
    cmp  r8d, MAX_WORKERS
    jae  .have
    cmp  r9, rcx
    jae  .have
    mov  rax, [g_cpu_mask + r9*8]
    test rax, rax
    jz   .next_q
.bit_loop:
    bsf  rdx, rax
    mov  r11, r9
    shl  r11, 6
    add  rdx, r11                     ; global bit index
    mov  [g_cpu_bit_idx + r8*4], edx
    lea  rsi, [rax - 1]
    and  rax, rsi                     ; clear lowest set bit
    inc  r8d
    cmp  r8d, MAX_WORKERS
    jae  .have
    test rax, rax
    jnz  .bit_loop
.next_q:
    inc  r9
    jmp  .scan_q
.have:
    test r8d, r8d
    jz   .fatal
    mov  [g_worker_count], r8d        ; W = min(cores, MAX_WORKERS)
    mov  edi, [g_cpu_bit_idx]
    call pin_to_cpu                   ; master -> core bit #0
    mov  ebx, 1
.spawn:
    cmp  ebx, [g_worker_count]
    jae  .spawned
    mov  edi, CLONE_THREAD_FLAGS
    mov  rsi, rbx
    shl  rsi, 14                      ; id * 16384 (stack offset)
    lea  rax, [worker_stacks]
    add  rsi, rax                     ; RSI = worker stack top
    xor  edx, edx                     ; parent_tid = NULL
    xor  r10d, r10d                   ; child_tid = NULL
    xor  r8d, r8d                     ; tls = 0
    DO_SYS_CLONE
    test eax, eax
    jz   .child
    cmp  rax, SYS_ERR_MIN
    jae  .fatal
    inc  ebx
    jmp  .spawn
.child:
    mov  rdi, rbx
    call worker_thread_main           ; never returns
.child_hang:                          ; defensive: unreachable
    jmp  .child_hang
.spawned:
    xor  eax, eax
    pop  r12
    pop  rbx
    ret
.fatal:
    mov  edi, msg_pool_fail
    mov  esi, msg_pool_fail_len
    mov  edx, 1
    call boot_fatal
