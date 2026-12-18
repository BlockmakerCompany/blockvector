; ==============================================================================
; FILE: concrete_mutation.asm
; MODULE: concrete_do_mutation (SHM UPSERT / DELETE execution + mailbox reply)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: concrete
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2/7.3 mutation tail: persist the staged vector through the same
;   durable store_upsert / store_delete used by HTTP (WAL first, then slab and
;   index), then publish the per-shard response (status, committed SeqLSN,
;   vector id, live count). Live = g_vector_count - g_dead_slots, sampled
;   under the store lock so the pair is consistent. A read-only deployment, a
;   full slab or a WAL fault answers BAD_REQUEST / CAPACITY_EXCEEDED; an
;   absent delete id answers NOT_FOUND.
;
; INPUTS:  RDI = 64-byte command snapshot (owner shard already gated)
; OUTPUTS: None; writes the shard mailbox + UDP wake-up via concrete_tx_*
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: 5 callee pushes keep calls 16-aligned
; EXTERNS: store_upsert, store_delete, concrete_tx_mutation, concrete_tx_simple,
;          cfg_max_vectors, g_concrete_vec_stage, g_store_lock, g_vector_count,
;          g_dead_slots
; ==============================================================================
BITS 64
default rel

%include "config.inc"
%include "concrete_data.inc"

extern store_upsert
extern store_delete
extern concrete_tx_mutation
extern concrete_tx_simple
extern cfg_max_vectors
extern g_concrete_vec_stage
extern g_store_lock
extern g_vector_count
extern g_dead_slots

global concrete_do_mutation

section .text

; ---------------------------------------------------------------------------
; live_count: consistent live snapshot under the store spinlock.
; ---------------------------------------------------------------------------
live_count:
    lock bts dword [g_store_lock], 0
    jnc  .locked
    pause
    jmp  live_count
.locked:
    mov  eax, [g_vector_count]
    sub  eax, [g_dead_slots]
    mov  dword [g_store_lock], 0
    ret

concrete_do_mutation:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r12, rdi
    mov  r13, [r12 + CD_CMD_VECTOR_ID]
    mov  r14, [r12 + CD_CMD_REQ_ID]
    cmp  dword [cfg_max_vectors], 0
    je   .bad
    cmp  byte [r12 + CD_CMD_OP], CD_OP_UPSERT
    jne  .delete
    lea  rdi, [g_concrete_vec_stage]
    mov  rsi, r13
    call store_upsert
    test rax, rax
    jg   .upsert_ok
    cmp  rax, -1
    je   .capacity
    jmp  .bad
.upsert_ok:
    mov  r15, rax                    ; committed SeqLSN
    call live_count
    mov  edi, CRS_OK
    mov  rsi, r14
    mov  edx, CD_OP_UPSERT
    mov  rcx, r13
    mov  r8, r15
    mov  r9d, eax
    call concrete_tx_mutation
    jmp  .out
.delete:
    mov  rdi, r13
    call store_delete
    test rax, rax
    jg   .delete_ok
    cmp  rax, -1
    je   .not_found
    jmp  .bad
.delete_ok:
    mov  r15, rax
    call live_count
    mov  edi, CRS_OK
    mov  rsi, r14
    mov  edx, CD_OP_DELETE
    mov  rcx, r13
    mov  r8, r15
    mov  r9d, eax
    call concrete_tx_mutation
    jmp  .out
.not_found:
    call live_count
    mov  edi, CRS_NOT_FOUND
    mov  rsi, r14
    mov  edx, CD_OP_DELETE
    mov  rcx, r13
    xor  r8d, r8d
    mov  r9d, eax
    call concrete_tx_mutation
    jmp  .out
.capacity:
    mov  edi, CRS_CAPACITY
    jmp  .simple
.bad:
    mov  edi, CRS_BAD_REQUEST
.simple:
    mov  rsi, r14
    movzx edx, byte [r12 + CD_CMD_OP]
    call concrete_tx_simple
.out:
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
