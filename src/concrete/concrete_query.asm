; ==============================================================================
; FILE: concrete_query.asm
; MODULE: concrete_do_search (SHM SEARCH execution + mailbox reply)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: concrete
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2/7.3 search tail: validate top_k against the mailbox capacity
;   (MAX_SHM_TOPK = RESP_BLOCKS*4 - 1) before waking the SIMD pool, respect
;   the Story 4.1 in-flight ceiling (CAPACITY_EXCEEDED) and the Story 3.3
;   compaction gate, run the parallel scan over the staged int8 query and
;   publish the sorted hits through concrete_tx_search.
;
; INPUTS:  RDI = 64-byte command snapshot (shard target already gated)
; OUTPUTS: None; writes the shard mailbox + UDP wake-up
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: 5 callee pushes keep calls 16-aligned
; EXTERNS: scan_topk, inflight_acquire/release, g_compact_gate,
;          concrete_tx_search, concrete_tx_simple, g_concrete_resp_blocks
; ==============================================================================
BITS 64
default rel

%include "config.inc"
%include "concrete_data.inc"

extern scan_topk
extern inflight_acquire
extern inflight_release
extern g_compact_gate
extern concrete_tx_search
extern concrete_tx_simple
extern g_concrete_resp_blocks
extern g_concrete_vec_stage

global concrete_do_search

section .text

concrete_do_search:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r12, rdi
    mov  r13, [r12 + CD_CMD_REQ_ID]
    movzx r14d, byte [r12 + CD_CMD_TOPK]
    mov  eax, [g_concrete_resp_blocks]
    shl  eax, 2
    dec  eax                        ; MAX_SHM_TOPK
    test r14d, r14d
    jz   .bad
    cmp  r14d, eax
    ja   .bad
    call inflight_acquire
    test eax, eax
    jnz  .saturated
.wait_gate:                         ; compaction read section (Story 3.3)
    cmp  dword [g_compact_gate], 0
    je   .scan
    pause
    jmp  .wait_gate
.scan:
    lea  rdi, [g_concrete_vec_stage]
    mov  esi, r14d
    call scan_topk
    call inflight_release
    mov  edi, CRS_OK
    mov  rsi, r13
    mov  edx, r14d
    call concrete_tx_search
    jmp  .out
.saturated:
    mov  edi, CRS_CAPACITY
    jmp  .simple
.bad:
    mov  edi, CRS_BAD_REQUEST
.simple:
    mov  rsi, r13
    mov  edx, CD_OP_SEARCH
    call concrete_tx_simple
.out:
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
