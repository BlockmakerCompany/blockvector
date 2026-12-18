; ==============================================================================
; FILE: merge_heaps.asm
; MODULE: merge_worker_heaps (final reduction + heapsort)
; MODULE TYPE: Pure
; SUBSYSTEM: engine
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Reduce all W local min-heaps into one Top-K result set: feed every local
;   entry through heap_offer into g_final_ctx, then pop the min-heap
;   ascending into scratch and emit reversed (descending) into
;   g_final_results for the HTTP serializer.
;
; INPUTS:
;   None (reads g_worker_ctx heaps + g_query_topk)
;
; OUTPUTS & FLAGS:
;   RAX = result count; g_final_count / g_final_results published
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8, RBX, R12, R13 (via heap_offer/siftdown)
;
; PRESERVED (Callee-Saved Maintained):
;   RBP, R14, R15 (R14/R15 are heap_offer channel registers)
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no external calls beyond heap primitives)
;   Externs: worker_ctx, g_worker_count, g_query_topk, heap_offer,
;            heap_siftdown
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern worker_ctx
extern g_query_topk
extern heap_offer
extern heap_siftdown

global merge_worker_heaps
global g_final_count, g_final_results

section .bss
alignb 1024
g_final_ctx:       resb WC_STRIDE         ; merge target (heap_offer layout)
alignb 64
final_tmp:         resb MAX_TOPK * ENTRY_SIZE  ; heapsort scratch
alignb 8
g_final_count:     resd 1                 ; zero-initialized by .bss
g_final_results:   resd 2 * MAX_TOPK      ; {score dd, index dd} descending

section .text

; ---------------------------------------------------------------------------
; merge_worker_heaps: pop counter lives in R13D (preserved by heap primitives),
; source ctx pointer in R12 (free after R13 is derived).
; ---------------------------------------------------------------------------
merge_worker_heaps:
    mov  dword [g_final_ctx + WC_HEAP_COUNT], 0
    mov  r15d, [g_query_topk]         ; heap_offer capacity channel
    lea  r14, [g_final_ctx]           ; heap_offer target channel
    xor  ebx, ebx
.w:
    cmp  ebx, MAX_WORKERS             ; ctx slots 0..MAX_WORKERS (last = master)
    ja   .w_done
    mov  r12, rbx
    shl  r12, 10                      ; id * WC_STRIDE
    lea  r13, [worker_ctx]
    add  r13, r12                     ; R13 = source ctx
    mov  r12d, [r13 + WC_HEAP_COUNT]  ; R12D = entry counter (preserved
    test r12d, r12d                   ; across every heap_offer call)
    jz   .next_w
    add  r13, WC_HEAP                 ; R13 = source entries
.e:
    mov  eax, [r13]                   ; score
    mov  r8d, [r13 + 4]               ; index
    mov  rdi, r14                     ; heap_offer(RDI=final ctx, ESI=topk,
    mov  esi, r15d                    ;   EDX=score, ECX=index)
    mov  edx, eax
    mov  ecx, r8d
    call heap_offer
    add  r13, ENTRY_SIZE
    dec  r12d
    jnz  .e
.next_w:
    inc  ebx
    jmp  .w
.w_done:
    mov  edx, [g_final_ctx + WC_HEAP_COUNT]
    test edx, edx
    jz   .empty
    xor  r13d, r13d                   ; pop counter (heap_siftdown preserves)
.pop:
    mov  rax, [g_final_ctx + WC_HEAP] ; root entry (qword)
    mov  [final_tmp + r13*8], rax
    lea  rcx, [rdx - 1]               ; last index
    mov  rdi, [g_final_ctx + WC_HEAP + rcx*8]
    mov  [g_final_ctx + WC_HEAP], rdi ; move last entry -> root
    dec  edx
    mov  [g_final_ctx + WC_HEAP_COUNT], edx
    inc  r13d
    test edx, edx
    jz   .reverse
    mov  rdi, r14                     ; heap_siftdown(RDI=ctx, ESI=count)
    mov  esi, edx
    call heap_siftdown
    jmp  .pop
.reverse:
    mov  [g_final_count], r13d
    xor  esi, esi
.rev:
    cmp  esi, r13d
    jae  .done_rev
    mov  eax, r13d
    sub  eax, esi
    dec  eax                          ; src = C - 1 - i (ascending -> descending)
    mov  rdi, [final_tmp + rax*8]
    mov  [g_final_results + rsi*8], rdi
    inc  esi
    jmp  .rev
.done_rev:
    mov  eax, r13d
    ret
.empty:
    mov  dword [g_final_count], 0
    xor  eax, eax
    ret
