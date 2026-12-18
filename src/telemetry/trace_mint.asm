; ==============================================================================
; FILE: trace_mint.asm
; MODULE: trace_mint_root / trace_mint_span / encode_hex16 / mint_rand64
; MODULE TYPE: Pure
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   W3C Trace Context child-span minting (Story 5.3). Hardware entropy comes
;   from RDRAND when CPUID leaf 1 advertises it (ECX bit 30), otherwise a
;   RDTSC value mixed with a LOCK XADD sequence counter keeps ids unique.
;   encode_hex16 emits 16 lowercase hex chars, most-significant nibble first.
;
; INPUTS:
;   trace_mint_root : RDI = 64-byte conn_trace slot (trace/span/flags/valid)
;   trace_mint_span : RDI = 16-byte destination for the span id
;
; OUTPUTS & FLAGS:
;   trace_mint_root : slot fully populated (CT_VALID = 1)
;   trace_mint_span : RDI advanced by 16; RAX/RCX/RDX clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 3 callee pushes + call keep RSP 16-aligned
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "config.inc"

global trace_mint_root
global trace_mint_span

section .rodata
hex_digits: db "0123456789abcdef"

section .bss
alignb 8
g_trace_seq: resq 1                 ; fallback entropy mixer

section .text

; ---------------------------------------------------------------------------
; trace_mint_root: fresh 128-bit trace id + span id + flags "01".
; ---------------------------------------------------------------------------
trace_mint_root:
    push rbx
    push r12
    push r13
    mov  rbx, rdi
    call mint_rand64
    mov  r12, rax
    call mint_rand64
    mov  r13, rax
    mov  rcx, r12
    or   rcx, r13
    jnz  .nonzero
    mov  r13, 1                     ; never emit an all-zero trace id
.nonzero:
    lea  rdi, [rbx + CT_TRACE_ID]
    mov  rsi, r12
    call encode_hex16
    mov  rsi, r13
    call encode_hex16
    lea  rdi, [rbx + CT_SPAN_ID]
    call trace_mint_span
    mov  word [rbx + CT_FLAGS], "01"
    mov  byte [rbx + CT_VALID], 1
    pop  r13
    pop  r12
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; trace_mint_span: RDI = destination, 16 hex chars.
; ---------------------------------------------------------------------------
trace_mint_span:
    call mint_rand64
    test rax, rax
    jnz  .ok
    mov  eax, 1                     ; a span id is never zero
.ok:
    mov  rsi, rax
    jmp  encode_hex16

; ---------------------------------------------------------------------------
; encode_hex16: RSI = value, RDI = destination; advances RDI by 16.
; ---------------------------------------------------------------------------
encode_hex16:
    lea  rdx, [hex_digits]
    mov  ecx, 16
.loop:
    mov  rax, rsi
    shr  rax, 60                    ; most-significant nibble first
    mov  al, [rdx + rax]
    mov  [rdi], al
    shl  rsi, 4
    inc  rdi
    dec  ecx
    jnz  .loop
    ret

; ---------------------------------------------------------------------------
; mint_rand64 -> RAX: RDRAND when advertised, else RDTSC xor sequence.
; ---------------------------------------------------------------------------
mint_rand64:
    push rbx
    mov  eax, 1
    cpuid                           ; clobbers RBX (saved): ECX bit30 = RDRAND
    bt   ecx, 30
    jnc  .fallback
    rdrand rax
    jnc  .fallback
    test rax, rax
    jnz  .out
.fallback:
    rdtsc
    shl  rdx, 32
    or   rax, rdx
    mov  rcx, [g_trace_seq]
    xor  rax, rcx
    lock inc qword [g_trace_seq]
    test rax, rax
    jnz  .out
    mov  eax, 1
.out:
    pop  rbx
    ret
