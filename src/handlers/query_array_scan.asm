; ==============================================================================
; FILE: query_array_scan.asm
; MODULE: scan_query_array (float array walk of the /search FSM)
; MODULE TYPE: Pure
; SUBSYSTEM: handlers
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Walk exactly `count` comma-separated JSON floats and store them into
;   g_query_f32 while tracking max(|v|) in XMM0 in a single pass. Requires
;   ',' between items and stops before the closing ']'.
;
; INPUTS:
;   RDI = cursor (after '['), RSI = end, RDX = item count (cfg_dimensions)
;
; OUTPUTS & FLAGS:
;   RAX = 0 ok / 1 malformed, RDI = cursor after the last item,
;   XMM0 = max |value| seen (quantizer scale channel)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, XMM0-XMM2, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15 (via prologue pushes); XMM3 carries max_abs internally
;   because parse_one_float clobbers XMM0-XMM2
;
; STACK & DEPENDENCIES:
;   Alignment: RSP padded to 16 after the 5 callee pushes;
;              [rsp] = consumed slot, [rsp+8] = err slot
;   Externs: skip_ws, expect, parse_one_float
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern skip_ws
extern expect
extern parse_one_float

global scan_query_array
global g_query_f32

section .rodata
abs_mask_x:  dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF  ; XMM sign-kill

section .bss
alignb 32
g_query_f32:       resd MAX_DIMENSIONS    ; parsed float32 query

section .text

; ---------------------------------------------------------------------------
; scan_query_array: XMM0 carries max_abs across the whole array scan.
; ---------------------------------------------------------------------------
scan_query_array:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 16                      ; 5 pushes + 16: RSP 16-aligned;
                                      ; [rsp]=consumed, [rsp+8]=err slots
    test rdx, rdx
    jz   .bad                         ; dimensions must be positive
    mov  r12, rdi                     ; working cursor (caller passes in RDI)
    mov  r13, rsi                     ; end
    mov  r15, rdx                     ; items remaining (incl. current)
    xor  r14d, r14d                   ; float index
    vpxor  xmm0, xmm0, xmm0           ; max_abs accumulator = 0
    vmovaps xmm3, xmm0                ; XMM3 channel: parse_one_float clobbers
                                      ; XMM0-XMM2, so max_abs must live here
.item_loop:
    mov  rdi, r12
    mov  rsi, r13
    call skip_ws
    mov  r12, rdi
    mov  rdi, r12
    mov  rsi, r13
    lea  rdx, [rsp]                   ; consumed-out slot
    lea  rcx, [rsp + 8]               ; err-out slot
    call parse_one_float              ; XMM0 = value
    add  r12, [rsp]                   ; advance by consumed bytes
    cmp  dword [rsp + 8], 0
    jnz  .bad
    vmovss dword [g_query_f32 + r14*4], xmm0
    vandps xmm1, xmm0, oword [rel abs_mask_x]   ; |value|: clear sign bit
    vmaxss xmm3, xmm3, xmm1           ; single-pass max_abs
    inc  r14d
    mov  rdi, r12
    mov  rsi, r13
    call skip_ws
    mov  r12, rdi
    cmp  r15, 1
    je   .done
    mov  edx, ','
    call expect
    test eax, eax
    jz   .bad
    mov  r12, rdi                     ; adopt the advanced cursor (RDI)
    dec  r15
    jmp  .item_loop
.done:
    vmovaps xmm0, xmm3                ; return max_abs in XMM0
    xor  eax, eax
    add  rsp, 16
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
.bad:
    mov  eax, 1
    add  rsp, 16
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
