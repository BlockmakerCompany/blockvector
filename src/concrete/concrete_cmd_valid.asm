; ==============================================================================
; FILE: concrete_cmd_valid.asm
; MODULE: concrete_cmd_valid (BVC2 grammar gate)
; MODULE TYPE: Pure
; SUBSYSTEM: concrete
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2 command acceptance: a snapshot is processed only when magic is
;   "BVC2", req_id is non-zero and differs from the last consumed one and the
;   hardware CRC32C over [+4 .. +63] matches [+0]. Geometry (op code, target
;   shard, chunk index/count/length against cfg_dimensions) is then checked.
;   DELETE needs no chunk geometry; UPSERT/SEARCH must carry exactly the
;   expected chunk size and count for the configured dimensions.
;
; INPUTS:  RDI = 64-byte stable snapshot
; OUTPUTS: EAX = 0 ignore (retry later) / 1 valid / 2 bad geometry
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: 3 callee pushes keep calls 16-aligned
; EXTERNS: calculate_crc32, g_last_concrete_req_id, cfg_dimensions,
;          g_concrete_payload_blocks
; ==============================================================================
BITS 64
default rel

%include "config.inc"
%include "concrete_data.inc"

extern calculate_crc32
extern g_last_concrete_req_id
extern cfg_dimensions
extern g_concrete_payload_blocks

global concrete_cmd_valid

section .text

concrete_cmd_valid:
    push rbx
    push r12
    push r13
    mov  r12, rdi
    cmp  dword [r12 + CD_CMD_MAGIC], BVC2_MAGIC
    jne  .ignore
    mov  r13, [r12 + CD_CMD_REQ_ID]
    test r13, r13
    jz   .ignore
    cmp  r13, [g_last_concrete_req_id]
    je   .ignore
    lea  rdi, [r12 + 4]
    mov  esi, 60
    call calculate_crc32
    cmp  eax, [r12 + CD_CMD_CRC]
    jne  .ignore
    movzx eax, byte [r12 + CD_CMD_OP]
    cmp  eax, CD_OP_UPSERT
    jb   .bad
    cmp  eax, CD_OP_SEARCH
    ja   .bad
    movzx ecx, byte [r12 + CD_CMD_TARGET]
    cmp  ecx, SHARD_AUTO
    je   .target_ok
    cmp  ecx, MAX_SHARDS
    jae  .bad
.target_ok:
    cmp  eax, CD_OP_DELETE
    jne  .chunked
    cmp  qword [r12 + CD_CMD_VECTOR_ID], 0
    je   .bad
    jmp  .ok
.chunked:
    movzx ecx, byte [r12 + CD_CMD_CHUNK_CNT]
    test ecx, ecx
    jz   .bad
    cmp  ecx, CD_CHUNK_MAX
    ja   .bad
    movzx edx, byte [r12 + CD_CMD_CHUNK_IDX]
    cmp  edx, ecx
    jae  .bad
    mov  r8d, [g_concrete_payload_blocks]
    shl  r8d, 6                     ; bytes per chunk
    mov  eax, [cfg_dimensions]
    add  eax, r8d
    dec  eax
    xor  edx, edx
    div  r8d                        ; EAX = expected chunk_count
    cmp  eax, ecx
    jne  .bad
    movzx eax, byte [r12 + CD_CMD_CHUNK_IDX]
    imul eax, r8d                   ; stage offset
    mov  ecx, [cfg_dimensions]
    sub  ecx, eax                   ; remaining bytes
    cmp  ecx, r8d
    jbe  .len_known
    mov  ecx, r8d
.len_known:
    movzx eax, word [r12 + CD_CMD_CHUNK_LEN]
    cmp  eax, ecx
    jne  .bad
.ok:
    mov  eax, 1
    jmp  .out
.bad:
    mov  eax, 2
    jmp  .out
.ignore:
    xor  eax, eax
.out:
    pop  r13
    pop  r12
    pop  rbx
    ret
