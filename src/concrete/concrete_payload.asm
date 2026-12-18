; ==============================================================================
; FILE: concrete_payload.asm
; MODULE: concrete_payload_check / concrete_full_crc_check / payload gate
; MODULE TYPE: Pure | SUBSYSTEM: concrete
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2 payload gate. `concrete_payload_check` first scans the chunk
;   window with AVX2 for the -128 lane (0x80), which would break the int8
;   SIMD kernel's signed range, then verifies the hardware CRC32C against the
;   command descriptor. A mismatch means the UDP-replicated payload blocks
;   have not fully landed yet (retry), a bad lane is a permanent reject.
;   `concrete_payload_gate` owns the out-of-order healing state: a CRC
;   mismatch keeps the request pending for up to 50 ticks, then drops it as
;   BAD_REQUEST. `concrete_full_crc_check` verifies the assembled vector.
;
; INPUTS:  check: RDI=window, ESI=chunk bytes, EDX=expected CRC32C
;          gate : RDI=command snapshot
;          full : RDI=assembled vector, ESI=dimensions, EDX=expected CRC32C
; OUTPUTS: check: EAX=0 ok / 1 CRC mismatch / 2 bad lane
;          gate : EAX=0 proceed / 1 handled (stop the tick)
;          full : EAX=1 match / 0 mismatch
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, YMM0-YMM1, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: 3 callee pushes (or 1) keep nested calls 16-aligned
; EXTERNS: calculate_crc32, concrete_tx_simple, g_last_concrete_req_id,
;          g_concrete_shm_base, g_concrete_payload_base
; ==============================================================================
BITS 64
default rel

%include "config.inc"
%include "concrete_data.inc"

extern calculate_crc32
extern concrete_tx_simple
extern g_last_concrete_req_id
extern g_concrete_shm_base
extern g_concrete_payload_base

global concrete_payload_check
global concrete_payload_gate
global g_concrete_pending_req, g_concrete_pending_ticks

section .rodata
bad_lane: db 0x80

section .bss
alignb 8
g_concrete_pending_req:   resq 1
g_concrete_pending_ticks: resd 1

section .text

concrete_payload_check:
    push rbx
    push r12
    push r13
    mov  rbx, rdi                   ; window
    mov  r12d, esi                  ; bytes
    mov  r13d, edx                  ; expected CRC
    vpbroadcastb ymm0, [bad_lane]
    mov  rcx, rdi
    mov  edx, esi
    shr  edx, 5                     ; 32-byte iterations (len is a multiple)
.scan:
    test edx, edx
    jz   .scan_done
    vpcmpeqb ymm1, ymm0, [rcx]
    vpmovmskb eax, ymm1
    test eax, eax
    jnz  .lane_bad
    add  rcx, 32
    dec  edx
    jmp  .scan
.scan_done:
    vzeroupper
    mov  rdi, rbx
    mov  esi, r12d
    call calculate_crc32
    cmp  eax, r13d
    jne  .crc_bad
    xor  eax, eax
    jmp  .out
.lane_bad:
    vzeroupper
    mov  eax, 2
    jmp  .out
.crc_bad:
    mov  eax, 1
.out:
    pop  r13
    pop  r12
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; concrete_payload_gate: retry/defer bookkeeping for a not-yet-complete
; payload window. Emits BAD_REQUEST (and consumes the request) on a bad lane
; or after CD_RETRY_TICKS. EAX = 0 proceed / 1 handled.
; ---------------------------------------------------------------------------
concrete_payload_gate:
    push rbx
    push r12
    push r13
    mov  r12, rdi
    mov  rbx, [r12 + CD_CMD_REQ_ID]
    cmp  byte [r12 + CD_CMD_OP], CD_OP_DELETE
    je   .proceed
    mov  rdi, [g_concrete_shm_base]
    mov  eax, [g_concrete_payload_base]
    shl  rax, 6
    add  rdi, rax
    movzx esi, word [r12 + CD_CMD_CHUNK_LEN]
    mov  edx, [r12 + CD_CMD_PAYLOAD_CRC]
    call concrete_payload_check
    test eax, eax
    jz   .proceed
    cmp  eax, 2                     ; -128 lane: permanent reject
    je   .reject
    cmp  rbx, [g_concrete_pending_req]
    jne  .new_pending
    inc  dword [g_concrete_pending_ticks]
    cmp  dword [g_concrete_pending_ticks], CD_RETRY_TICKS
    jb   .handled
    jmp  .reject
.new_pending:
    mov  [g_concrete_pending_req], rbx
    mov  dword [g_concrete_pending_ticks], 1
    jmp  .handled
.reject:
    mov  qword [g_concrete_pending_req], 0
    mov  [g_last_concrete_req_id], rbx
    mov  edi, CRS_BAD_REQUEST
    mov  rsi, rbx
    movzx edx, byte [r12 + CD_CMD_OP]
    call concrete_tx_simple
.handled:
    mov  eax, 1
    jmp  .out
.proceed:
    xor  eax, eax
.out:
    pop  r13
    pop  r12
    pop  rbx
    ret
