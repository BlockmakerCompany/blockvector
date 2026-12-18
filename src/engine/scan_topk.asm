; ==============================================================================
; FILE: scan_topk.asm
; MODULE: scan_topk (job publish + chunk-completion barrier)
; MODULE TYPE: Orchestration
; SUBSYSTEM: engine
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Publish a parallel scan job under g_scan_lock: reset every local heap and
;   the chunk cursor, publish chunks_total, bump g_job_epoch under a
;   full-barrier LOCK, wake reactors, scan as the dedicated master heap
;   (MASTER_CTX_ID), spin until every chunk has been processed
;   (g_chunks_done == g_chunks_total) and reduce via merge_worker_heaps.
;   Completion is defined by CHUNKS, never by a participant count, so a
;   reactor that accepts the request, a late straggler and the master's own
;   post-handler scan can never satisfy the barrier early.
;
; INPUTS:
;   RDI = *int8 quantized query, ESI = topk (clamped to [1, MAX_TOPK])
;
; OUTPUTS & FLAGS:
;   RAX = number of final merged results (g_final_count)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11 (via scan_loop / merge / futex)
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: RSP padded to 16 after the 5 callee pushes
;   Externs: scan_loop, merge_worker_heaps, worker_ctx, g_vector_count
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern scan_loop
extern merge_worker_heaps
extern worker_ctx
extern g_vector_count
extern g_job_epoch
extern g_query_topk

global scan_topk
global g_query_ptr, g_next_vec_idx
global g_scan_lock, g_chunks_done, g_chunks_total

section .data
alignb 8
g_query_ptr:       dq 0                   ; quantized query pointer
g_next_vec_idx:    dq 0                   ; lock-free chunk cursor

section .bss
alignb 64
g_scan_lock:       resd 1                 ; serializes whole scan jobs
alignb 4
g_chunks_done:     resd 1                 ; chunks fully inserted (LOCK INC)
g_chunks_total:    resd 1                 ; chunks of the running job

section .text

; ---------------------------------------------------------------------------
; scan_topk: LOCK INC on g_job_epoch is the dispatch barrier; LOCK INC on
; g_chunks_done publishes each finished chunk to the waiting master.
; ---------------------------------------------------------------------------
scan_topk:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 8                       ; 5 pushes + 8 = 48: keep RSP 16-aligned
    test esi, esi
    jg   .k_ok
    mov  esi, DEFAULT_TOPK
.k_ok:
    cmp  esi, MAX_TOPK
    jle  .k_cap
    mov  esi, MAX_TOPK
.k_cap:
.spin:
    lock bts dword [g_scan_lock], 0
    jnc  .locked
    pause
    jmp  .spin
.locked:
    mov  [g_query_ptr], rdi
    mov  [g_query_topk], esi
    mov  ecx, MAX_WORKERS + 1         ; every reactor heap + master heap
    lea  rdx, [worker_ctx]
.reset:                               ; heaps FIRST: a straggler claiming the
    mov  dword [rdx + WC_HEAP_COUNT], 0 ; new cursor must never hit a heap that
    add  rdx, WC_STRIDE               ; is reset after its inserts
    dec  ecx
    jnz  .reset
    mov  rax, [g_vector_count]
    add  rax, CHUNK_SIZE - 1
    xor  edx, edx
    mov  ecx, CHUNK_SIZE
    div  rcx                          ; RAX = ceil(vectors / CHUNK_SIZE)
    mov  [g_chunks_total], eax
    mov  dword [g_chunks_done], 0
    mov  qword [g_next_vec_idx], 0    ; cursor reset AFTER the heap wipe
    lock inc dword [g_job_epoch]      ; full barrier + dispatch epoch
    lea  rdi, [g_job_epoch]           ; legacy futex wake (reactors poll the
    mov  esi, FUTEX_WAKE_PRIVATE      ; epoch; harmless no-op wake)
    mov  edx, 0x7FFFFFFF
    xor  r10d, r10d
    xor  r8d, r8d
    xor  r9d, r9d
    DO_SYS_FUTEX
    mov  ebx, MASTER_CTX_ID           ; master heap is never a reactor heap
    call scan_loop
.wait:
    pause                             ; bounded by the 1ms reactor poll
    mov  eax, [g_chunks_done]
    cmp  eax, [g_chunks_total]
    jb   .wait
    call merge_worker_heaps           ; RAX = result count
    mov  dword [g_scan_lock], 0
    add  rsp, 8
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
