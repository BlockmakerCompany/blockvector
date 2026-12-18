; ==============================================================================
; FILE: concrete_dispatch.asm
; MODULE: concrete_dispatch (BVC2 operation router + shard ownership gate)
; MODULE TYPE: Orchestration
; SUBSYSTEM: concrete
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.1/7.2: after a complete chunk is staged, route the command.
;   Mutations: target_shard 0xFF hashes the vector id and only the owner runs
;   (non-owners return in registers, zero syscalls); an explicit 0..15 runs
;   only on that shard. Searches scatter-gather on 0xFF (every shard answers
;   into its own mailbox) or run on one explicit shard.
;
; INPUTS:  RDI = 64-byte command snapshot
; OUTPUTS: None (mailbox/UDP side effects happen in the callees)
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: 5 callee pushes keep calls 16-aligned
; EXTERNS: compute_vector_shard, concrete_do_mutation, concrete_do_search,
;          g_cfg_shard_id
; ==============================================================================
BITS 64
default rel

%include "config.inc"
%include "concrete_data.inc"

extern compute_vector_shard
extern concrete_do_mutation
extern concrete_do_search
extern g_cfg_shard_id

global concrete_dispatch

section .text

concrete_dispatch:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r12, rdi
    movzx r13d, byte [r12 + CD_CMD_OP]
    movzx r14d, byte [r12 + CD_CMD_TARGET]
    cmp  r13d, CD_OP_SEARCH
    je   .search
    mov  r15, [r12 + CD_CMD_VECTOR_ID]
    cmp  r14d, SHARD_AUTO
    jne  .explicit
    mov  rdi, r15
    call compute_vector_shard
    cmp  eax, [g_cfg_shard_id]
    jne  .out                         ; shared-nothing: not the owner
    jmp  .run_mut
.explicit:
    cmp  r14d, [g_cfg_shard_id]
    jne  .out
.run_mut:
    mov  rdi, r12
    call concrete_do_mutation
    jmp  .out
.search:
    cmp  r14d, SHARD_AUTO
    je   .run_search
    cmp  r14d, [g_cfg_shard_id]
    jne  .out
.run_search:
    mov  rdi, r12
    call concrete_do_search
.out:
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
