; ==============================================================================
; FILE: concrete_data_tx.asm
; MODULE: mailbox builders (simple / mutation / search)
; MODULE TYPE: Orchestration
; SUBSYSTEM: concrete/tx
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.3 response serialization into the private stage: zero the whole
;   RESP_BLOCKS*64 window, fill the 16-byte header (status, shard, op,
;   req_id), then the operation-specific body - mutation {lsn, vector_id,
;   live_vectors} or the descending Top-K hits resolved through the persisted
;   slot->id array - and hand off to the anti-torn commit.
; INPUTS:  simple   : EDI=status, RSI=req_id, EDX=op
;          mutation : EDI=status, RSI=req_id, EDX=op, RCX=vector_id,
;                     R8=committed SeqLSN, R9D=live vector count
;          search   : EDI=status, RSI=req_id, EDX=top_k
; OUTPUTS: None; commit publishes the mailbox and wakes Concrete
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS | PRESERVED: RBX, RBP, R12-R15
; STACK: 5 pushes (or 1 + pad) keep calls 16-aligned
; EXTERNS: concrete_tx_commit, g_final_count, g_final_results, g_slot_ids,
;          g_cfg_shard_id, g_concrete_resp_blocks
; ==============================================================================
BITS 64
default rel

%include "config.inc"
%include "concrete_data.inc"

extern concrete_tx_commit
extern g_final_count
extern g_final_results
extern g_slot_ids
extern g_cfg_shard_id
extern g_concrete_resp_blocks

global concrete_tx_simple
global concrete_tx_mutation
global concrete_tx_search
global g_concrete_resp_stage

section .bss
alignb 64
g_concrete_resp_stage: resb CD_RESP_BLOCKS_MAX * CR_BLOCK_BYTES

section .text

; ---------------------------------------------------------------------------
; tx_prepare: EDI=status, RSI=req_id, EDX=op -> zeroed stage with the header.
; ---------------------------------------------------------------------------
tx_prepare:
    push rbx
    mov  ebx, edi
    lea  rdi, [g_concrete_resp_stage]
    mov  ecx, [g_concrete_resp_blocks]
    shl  ecx, 3                     ; blocks * 64 / 8 qwords
    xor  eax, eax
    rep  stosq
    lea  rdi, [g_concrete_resp_stage]
    mov  [rdi + CR_STATUS], bl
    mov  eax, [g_cfg_shard_id]
    mov  [rdi + CR_SHARD], al
    mov  [rdi + CR_OP], dl
    mov  [rdi + CR_REQ_ID], rsi
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; concrete_tx_simple: status-only reply (CHUNK_ACK / BAD_REQUEST / CAPACITY).
; ---------------------------------------------------------------------------
concrete_tx_simple:
    sub  rsp, 8
    call tx_prepare
    call concrete_tx_commit
    add  rsp, 8
    ret

; ---------------------------------------------------------------------------
; concrete_tx_mutation: {lsn, vector_id, live_vectors} body.
; ---------------------------------------------------------------------------
concrete_tx_mutation:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r12, rcx                   ; vector id
    mov  r13, r8                    ; committed SeqLSN
    mov  r14d, r9d                  ; live count survives tx_prepare
    call tx_prepare
    lea  rax, [g_concrete_resp_stage]
    mov  [rax + CR_LSN], r13
    mov  [rax + CR_VECTOR_ID], r12
    mov  [rax + CR_LIVE], r14d
    call concrete_tx_commit
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; concrete_tx_search: sorted hit entries {vector_id, score, reserved=0}.
; ---------------------------------------------------------------------------
concrete_tx_search:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  ebx, edx                   ; top_k
    mov  edx, CD_OP_SEARCH
    call tx_prepare
    mov  r13d, [g_final_count]
    cmp  r13d, ebx
    jbe  .cap_ok
    mov  r13d, ebx
.cap_ok:
    lea  r12, [g_concrete_resp_stage]
    mov  [r12 + CR_HITS], r13b
    add  r12, CR_BODY
    xor  r14d, r14d
    lea  r15, [g_final_results]
.hit:
    cmp  r14d, r13d
    jae  .commit
    mov  eax, [r15 + 4]              ; slot index
    mov  rcx, [g_slot_ids]
    test rcx, rcx
    jz   .id_ready
    mov  rax, [rcx + rax*8]          ; persisted external id
.id_ready:
    mov  [r12 + CH_ID], rax
    mov  eax, [r15]
    mov  [r12 + CH_SCORE], eax
    add  r12, CH_ENTRY_SIZE
    add  r15, ENTRY_SIZE
    inc  r14d
    jmp  .hit
.commit:
    call concrete_tx_commit
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
