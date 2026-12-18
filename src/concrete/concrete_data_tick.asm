; ==============================================================================
; FILE: concrete_data_tick.asm
; MODULE: concrete_data_tick (1ms BVC2 scanner orchestrator)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: concrete
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2 tick body, driven by reactor 0's timerfd: stabilized command
;   snapshot, grammar gate, payload gate (CRC + -128 guard + retry healing),
;   chunk staging, then either a CHUNK_ACK for an intermediate chunk or the
;   assembled-vector CRC check followed by dispatch. g_last_concrete_req_id
;   advances exactly once per accepted chunk, so a command never runs twice.
;
; INPUTS:  None
; OUTPUTS: None (globals + response mailbox side effects)
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: 5 pushes + 64-byte snapshot keep calls 16-aligned
; EXTERNS: concrete_cmd_read/valid, concrete_payload_gate, concrete_dispatch,
;          concrete_full_crc_check, concrete_tx_simple
; ==============================================================================
BITS 64
default rel

%include "config.inc"
%include "concrete_data.inc"

extern concrete_cmd_read
extern concrete_cmd_valid
extern concrete_payload_gate
extern calculate_crc32
extern concrete_dispatch
extern concrete_tx_simple
extern g_concrete_data_enabled
extern g_concrete_shm_base
extern g_concrete_cmd_block
extern g_concrete_payload_base
extern g_concrete_payload_blocks
extern cfg_dimensions

global concrete_data_tick
global g_last_concrete_req_id, g_concrete_vec_stage

section .data
alignb 8
g_last_concrete_req_id: dq 0

section .bss
alignb 64
g_concrete_vec_stage:   resb CD_STAGE_SIZE

section .text

concrete_data_tick:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 64                    ; stabilized command snapshot
    cmp  dword [g_concrete_data_enabled], 0
    je   .out
    mov  rdi, [g_concrete_shm_base]
    mov  eax, [g_concrete_cmd_block]
    shl  rax, 6
    add  rdi, rax
    mov  rsi, rsp
    call concrete_cmd_read
    test eax, eax
    jz   .out                       ; torn block: retry next tick
    mov  rdi, rsp
    call concrete_cmd_valid
    cmp  eax, 1
    je   .valid
    cmp  eax, 2
    jne  .out
    mov  rbx, [rsp + CD_CMD_REQ_ID]
    mov  [g_last_concrete_req_id], rbx
    jmp  .send_bad
.valid:
    mov  rbx, [rsp + CD_CMD_REQ_ID]
    mov  rdi, rsp
    call concrete_payload_gate      ; CRC/-128/retry window
    test eax, eax
    jnz  .out

    xor  ecx, ecx                   ; DELETE carries no payload bytes
    cmp  byte [rsp + CD_CMD_OP], CD_OP_DELETE
    je   .stage_copy
    movzx ecx, word [rsp + CD_CMD_CHUNK_LEN]
.stage_copy:
    movzx eax, byte [rsp + CD_CMD_CHUNK_IDX]
    mov  edx, [g_concrete_payload_blocks]
    shl  edx, 6
    imul eax, edx                   ; stage offset of this chunk
    lea  rdi, [g_concrete_vec_stage]
    add  rdi, rax
    mov  rsi, [g_concrete_shm_base]
    mov  eax, [g_concrete_payload_base]
    shl  rax, 6
    add  rsi, rax
    test ecx, ecx
    jz   .staged
    rep  movsb
.staged:
    mov  [g_last_concrete_req_id], rbx
    movzx eax, byte [rsp + CD_CMD_CHUNK_IDX]
    inc  eax
    movzx ecx, byte [rsp + CD_CMD_CHUNK_CNT]
    cmp  eax, ecx
    jae  .final
    mov  edi, CRS_CHUNK_ACK
    mov  rsi, rbx
    movzx edx, byte [rsp + CD_CMD_OP]
    call concrete_tx_simple
    jmp  .out
.final:
    cmp  byte [rsp + CD_CMD_OP], CD_OP_DELETE
    je   .dispatch
    lea  rdi, [g_concrete_vec_stage]
    mov  esi, [cfg_dimensions]
    mov  r15d, [rsp + CD_CMD_FULL_CRC]
    call calculate_crc32
    cmp  eax, r15d
    jne  .send_bad
.dispatch:
    mov  rdi, rsp
    call concrete_dispatch
    jmp  .out
.send_bad:
    mov  edi, CRS_BAD_REQUEST
    mov  rsi, rbx
    movzx edx, byte [rsp + CD_CMD_OP]
    call concrete_tx_simple
.out:
    add  rsp, 64
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
