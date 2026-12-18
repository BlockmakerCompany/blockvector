; ==============================================================================
; FILE: parse_float32.asm
; MODULE: parse_one_float (strict JSON number -> float32)
; MODULE TYPE: Pure | SUBSYSTEM: handlers
; ARCH: x86_64 NASM | ABI: System V AMD64
; ==============================================================================
; PURPOSE: one JSON number (opt. '-', int digits, '.' fraction, e/E exponent)
;   into float32: SSE scalar math + pow10_f32. No strtof, no locale.
; INPUTS: RDI = cursor, RSI = end, RDX = int64* consumed-out, RCX = int32* err
; OUTPUTS: XMM0 = value; *RDX = consumed; *RCX = 0 ok / 1 malformed
; CLOBBERS: RAX, RDI, R8-R11, XMM0-XMM2, FLAGS
; PRESERVED: RBX, RBP, RDX, RCX (out pointers), RSI, R12-R15
; DEPENDS: parse_exponent_apply (parse_exponent.asm), include/pow10.inc
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_exponent_apply

global parse_one_float

section .rodata
alignb 64
ten_f:       dd 10.0
alignb 16
neg_mask_x:  dd 0x80000000, 0x80000000, 0x80000000, 0x80000000  ; XMM sign flip
%include "pow10.inc"

section .text

; ---------------------------------------------------------------------------
; parse_one_float: digit runs capped at MAX_SIG_DIGITS and exponent inside
; the table range keep the result a finite float32 by construction.
; ---------------------------------------------------------------------------
parse_one_float:
    push rbp
    push r12
    push r13
    mov  rbp, rdi                     ; original cursor (for consumed length)
    mov  r12, rdi                     ; working cursor
    mov  r13, rsi                     ; end
    cmp  r12, r13
    jae  .bad
    xor  r8d, r8d                     ; sign flag
    cmp  byte [r12], '-'
    jne  .no_sign
    inc  r8d
    inc  r12
.no_sign:
    cmp  r12, r13
    jae  .bad
    movzx eax, byte [r12]
    sub  eax, '0'
    cmp  eax, 9
    ja   .bad                         ; JSON requires >= 1 integer digit
    vcvtsi2ss xmm1, xmm1, eax         ; accumulator = first digit
    inc  r12
    xor  r10d, r10d                   ; significant digit count
    xor  r11d, r11d                   ; fraction digit count
.int_loop:
    cmp  r12, r13
    jae  .int_done
    movzx eax, byte [r12]
    sub  eax, '0'
    cmp  eax, 9
    ja   .int_done
    vmulss xmm1, xmm1, dword [rel ten_f]
    vcvtsi2ss xmm2, xmm2, eax
    vaddss xmm1, xmm1, xmm2
    inc  r12
    inc  r10d
    cmp  r10d, MAX_SIG_DIGITS
    ja   .bad                         ; unrepresentable in float32: reject
    jmp  .int_loop
.int_done:
    cmp  r12, r13
    jae  .scale_frac
    cmp  byte [r12], '.'
    jne  .scale_frac
    inc  r12
    cmp  r12, r13
    jae  .bad
    movzx eax, byte [r12]
    sub  eax, '0'
    cmp  eax, 9
    ja   .bad                         ; '.' with no fraction digit
.frac_loop:
    vmulss xmm1, xmm1, dword [rel ten_f]
    vcvtsi2ss xmm2, xmm2, eax
    vaddss xmm1, xmm1, xmm2
    inc  r12
    inc  r10d
    inc  r11d
    cmp  r10d, MAX_SIG_DIGITS
    ja   .bad
    cmp  r12, r13
    jae  .scale_frac
    movzx eax, byte [r12]
    sub  eax, '0'
    cmp  eax, 9
    jbe  .frac_loop
.scale_frac:
    test r11d, r11d
    jz   .exp_chk
    mov  eax, 9
    sub  eax, r11d                    ; table index for 10^-frac_len
    lea  r10, [pow10_f32]             ; RIP-relative base (index-form loads
    vmulss xmm1, xmm1, dword [r10 + rax*4]  ; cannot be RIP-relative)
.exp_chk:
    cmp  r12, r13
    jae  .finish
    cmp  byte [r12], 'e'
    je   .exp
    cmp  byte [r12], 'E'
    jne  .finish
.exp:
    mov  rdi, r12                     ; exponent cursor: RDI is not a live
                                      ; register here, set it explicitly
    call parse_exponent_apply         ; RDI = advanced, XMM1 = scaled, RAX = err
    test eax, eax
    jnz  .bad
    mov  r12, rdi                     ; adopt the advanced cursor (RDI)
.finish:
    test r8d, r8d
    jz   .positive
    vxorps xmm1, xmm1, oword [rel neg_mask_x]
.positive:
    vmovaps xmm0, xmm1
    mov  rax, r12
    sub  rax, rbp                     ; bytes consumed
    mov  [rdx], rax
    mov  dword [rcx], 0
    pop  r13
    pop  r12
    pop  rbp
    ret
.bad:
    mov  dword [rcx], 1
    mov  qword [rdx], 0               ; malformed: caller discards the cursor
    pop  r13
    pop  r12
    pop  rbp
    ret
