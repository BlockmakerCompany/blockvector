; ==============================================================================
; FILE: scan_loop.asm
; MODULE: scan_loop (lock-free chunk scan)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: engine
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   One thread's share of a scan job: atomically claim 256-vector chunks via
;   LOCK XADD on g_next_vec_idx, feed every live candidate's AVX2 dot score
;   into the caller's heap, then LOCK INC g_chunks_done for the chunk.
;   Tombstoned (deleted/superseded) slots are skipped with a single BT.
;
; INPUTS:
;   RBX = heap id (reactor id, MASTER_CTX_ID for scan_topk); ctx[id]
;
; OUTPUTS & FLAGS:
;   None (heap side effect on worker_ctx[id] + g_chunks_done)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11 (via dot_int8_avx2 / heap_offer)
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15 (pushed at prologue so reactors keep reactor state)
;
; STACK & DEPENDENCIES:
;   Alignment: RSP padded to 16 after the 5 callee pushes
;   Externs: g_dataset_ptr, g_vector_count, cfg_dimensions, worker_ctx,
;            g_query_ptr, g_query_topk, g_chunks_done, g_tombstone_bitset,
;            dot_int8_avx2, heap_offer
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_dataset_ptr
extern g_vector_count
extern cfg_dimensions
extern worker_ctx
extern g_query_ptr
extern g_query_topk
extern g_chunks_done
extern g_next_vec_idx
extern g_tombstone_bitset
extern dot_int8_avx2
extern heap_offer

global scan_loop

section .text

; ---------------------------------------------------------------------------
; scan_loop: end-of-chunk bound lives in RBX (preserved by dot/heap callees);
; the in-flight vector index lives in RBP, a callee-saved register that
; heap_offer/dot_int8_avx2 never touch (R8-R11 are volatile there).
; ---------------------------------------------------------------------------
scan_loop:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 8                       ; 6 pushes + 8 = 56: keep RSP 16-aligned
    mov  r12, [g_dataset_ptr]
    mov  r13, [cfg_dimensions]
    mov  rax, rbx
    shl  rax, 10                      ; id * WC_STRIDE
    lea  r14, [worker_ctx]
    add  r14, rax                     ; R14 = my worker_ctx
    mov  r15d, [g_query_topk]
    mov  dword [r14 + WC_HEAP_COUNT], 0  ; fresh heap for this job
.chunk:
    mov  eax, CHUNK_SIZE
    lock xadd [g_next_vec_idx], rax   ; RAX = old cursor
    cmp  rax, [g_vector_count]
    jae  .done
    lea  rbx, [rax + CHUNK_SIZE]      ; RBX = end (min of old+CHUNK, count)
    cmp  rbx, [g_vector_count]
    jbe  .have
    mov  rbx, [g_vector_count]
.have:
    mov  ebp, eax                     ; current vector index
.inner:
    bt   qword [g_tombstone_bitset], rbp  ; 1 = deleted/superseded slot
    jc   .next
    mov  rdi, rbp
    imul rdi, r13                     ; idx * dims
    add  rdi, r12                     ; candidate vector ptr
    mov  rsi, [g_query_ptr]
    mov  rdx, r13
    call dot_int8_avx2                ; EAX = int32 score
    mov  rdi, r14                     ; heap_offer(RDI=ctx, ESI=cap,
    mov  esi, r15d                    ;   EDX=score, ECX=index)
    mov  edx, eax
    mov  ecx, ebp
    call heap_offer
.next:
    inc  ebp
    cmp  ebp, ebx
    jb   .inner
    lock inc dword [g_chunks_done]    ; chunk published to the waiting master
    jmp  .chunk
.done:
    add  rsp, 8
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbp
    pop  rbx
    ret
