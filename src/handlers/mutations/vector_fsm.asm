; ==============================================================================
; FILE: vector_fsm.asm
; MODULE: parse_upsert_vector (strict POST /v1/vectors body FSM + quantize)
; MODULE TYPE: Pure
; SUBSYSTEM: handlers/mutations
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.1 upsert grammar in one linear pass:
;   { ws "id" ws : ws <u64> ws , ws "vector" ws : ws [ <D floats> ] ws } ws*
;   Keys are order-locked like the /search FSM. The float array reuses
;   scan_query_array (max_abs in XMM0) and the fused quantize_avx2 fills
;   g_query_i8 for the store layer. No heap, no tokenizer.
;
; INPUTS:
;   RDI = body pointer, RSI = body length
;
; OUTPUTS & FLAGS:
;   RAX = 0 ok / 1 malformed; g_upsert_id and g_query_i8 filled on success
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, XMM0-XMM2, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 5 callee pushes keep RSP 16-aligned before every call
;   Externs: skip_ws, expect, parse_u64_span, scan_query_array,
;            quantize_avx2, cfg_dimensions, g_query_f32, g_query_i8
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern skip_ws
extern expect
extern parse_u64_span
extern scan_query_array
extern quantize_avx2
extern cfg_dimensions
extern g_query_f32
extern g_query_i8

global parse_upsert_vector
global g_upsert_id

section .data
alignb 8
g_upsert_id:       dq 0                     ; parsed external vector id

section .text

%macro WS 0
    mov  rdi, r12
    mov  rsi, r13
    call skip_ws
    mov  r12, rdi
%endmacro
%macro EXPECT 1
    mov  edx, %1
    call expect
    test eax, eax
    jz   .bad
    mov  r12, rdi
%endmacro

; ---------------------------------------------------------------------------
; parse_upsert_vector: R12 = cursor, R13 = end.
; ---------------------------------------------------------------------------
parse_upsert_vector:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r12, rdi
    lea  r13, [rdi + rsi]

    WS
    EXPECT '{'
    WS
    lea  rax, [r12 + 4]
    cmp  rax, r13
    ja   .bad
    cmp  dword [r12], '"id"'          ; exact key, no aliases
    jne  .bad
    add  r12, 4
    WS
    EXPECT ':'
    WS
    mov  rdi, r12
    mov  rsi, r13
    call parse_u64_span               ; RAX = id, EDX = 1 ok, RDI advanced
    test edx, edx
    jz   .bad
    mov  [g_upsert_id], rax
    mov  r12, rdi
    WS
    EXPECT ','
    WS
    lea  rax, [r12 + 8]
    cmp  rax, r13
    ja   .bad
    mov  rax, [r12]
    mov  rcx, '"vector"'
    cmp  rax, rcx
    jne  .bad
    add  r12, 8
    WS
    EXPECT ':'
    WS
    EXPECT '['
    mov  rdi, r12
    mov  rsi, r13
    mov  rdx, [cfg_dimensions]
    call scan_query_array             ; RAX = err, RDI = cursor before ']'
    test eax, eax
    jnz  .bad
    mov  r12, rdi
    WS
    EXPECT ']'
    WS
    EXPECT '}'
    WS
    cmp  r12, r13
    jne  .bad                         ; trailing garbage after '}'

    lea  rdi, [g_query_f32]
    lea  rsi, [g_query_i8]
    mov  rdx, [cfg_dimensions]
    call quantize_avx2                ; XMM0 carries max_abs from the scan
    xor  eax, eax
    jmp  .out
.bad:
    mov  eax, 1
.out:
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
