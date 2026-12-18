; ==============================================================================
; FILE: topk_heap.asm
; MODULE: heap_offer / heap_siftdown (local min-heap primitives)
; MODULE TYPE: Pure
; SUBSYSTEM: engine
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Binary min-heap of {score int32, index uint32} entries over a 1024-byte
;   worker_ctx slot. The root is replaced only when a candidate beats it, so
;   the structure always holds the K best scores seen so far.
;
; INPUTS:
;   heap_offer    : RDI = ctx, ESI = capacity, EDX = score, ECX = index
;   heap_siftdown : RDI = ctx, ESI = count (root already replaced)
;
; OUTPUTS & FLAGS:
;   heap mutated in place; no register returns
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI (preserved as values, not restored), R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no external calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

global heap_offer
global heap_siftdown

section .text

; ---------------------------------------------------------------------------
; heap_offer: append + sift up when below capacity, else conditionally
; replace the root and sift down. Parent index = (pos - 1) / 2.
; ---------------------------------------------------------------------------
heap_offer:
    mov  r10d, [rdi + WC_HEAP_COUNT]
    cmp  r10d, esi
    jge  .maybe_replace
    mov  [rdi + WC_HEAP + r10*8], edx          ; entry.score
    mov  [rdi + WC_HEAP + r10*8 + 4], ecx      ; entry.index
    lea  r11d, [r10 + 1]
    mov  [rdi + WC_HEAP_COUNT], r11d
.su_loop:
    test r10d, r10d
    jz   .ret                                  ; reached root
    lea  r11d, [r10 - 1]
    shr  r11d, 1                               ; parent = (pos - 1) / 2
    mov  r8d, [rdi + WC_HEAP + r10*8]          ; pos score
    cmp  r8d, [rdi + WC_HEAP + r11*8]          ; parent score
    jge  .ret                                  ; pos >= parent -> heap OK
    mov  r9, [rdi + WC_HEAP + r11*8]           ; parent entry (qword)
    mov  rax, [rdi + WC_HEAP + r10*8]          ; pos entry (qword)
    mov  [rdi + WC_HEAP + r11*8], rax
    mov  [rdi + WC_HEAP + r10*8], r9
    mov  r10d, r11d
    jmp  .su_loop
.maybe_replace:
    test r10d, r10d
    jz   .ret                                  ; defensive: capacity 0
    cmp  edx, [rdi + WC_HEAP]                  ; new score vs root score
    jle  .ret                                  ; not better -> drop it
    mov  [rdi + WC_HEAP], edx                  ; replace root score
    mov  [rdi + WC_HEAP + 4], ecx              ; replace root index
    mov  esi, [rdi + WC_HEAP_COUNT]            ; count channel for siftdown
    call heap_siftdown
.ret:
    ret

; ---------------------------------------------------------------------------
; heap_siftdown: repair from the root. Left child = 2*pos + 1; always compare
; against the smaller of the two children before swapping.
; ---------------------------------------------------------------------------
heap_siftdown:
    xor  r10d, r10d                            ; pos = 0
.sd_loop:
    lea  ecx, [r10 + r10 + 1]                  ; left = 2*pos + 1
    cmp  ecx, esi
    jge  .ret                                  ; no children
    mov  r8d, ecx                              ; child = left
    mov  r9d, [rdi + WC_HEAP + rcx*8]          ; left score
    lea  ecx, [rcx + 1]                        ; right = left + 1
    cmp  ecx, esi
    jge  .have_child
    mov  eax, [rdi + WC_HEAP + rcx*8]          ; right score
    cmp  eax, r9d
    jge  .have_child                           ; left is the smaller child
    mov  r8d, ecx
    mov  r9d, eax
.have_child:
    mov  eax, [rdi + WC_HEAP + r10*8]          ; pos score
    cmp  r9d, eax
    jge  .ret                                  ; child >= pos -> heap OK
    mov  rcx, [rdi + WC_HEAP + r8*8]           ; child entry (qword; RCX dead)
    mov  r9,  [rdi + WC_HEAP + r10*8]          ; pos entry (qword; R9 dead)
    mov  [rdi + WC_HEAP + r8*8], r9
    mov  [rdi + WC_HEAP + r10*8], rcx
    mov  r10d, r8d
    jmp  .sd_loop
.ret:
    ret
