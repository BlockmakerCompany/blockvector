; ============================================================================
; BlockVector v2.0.0 — tests/v2/guard_tramp.asm
; ----------------------------------------------------------------------------
; Test-only trampoline for T2.3.1: wraps dot_int8_avx2 with callee-saved
; register sentinels. Loads magic constants into RBX / R12-R15 before the
; call and compares them after; any deviation means the kernel clobbered a
; non-volatile register.
;   In : RDI=query, RSI=vec, RDX=dimensions  (forwarded untouched)
;   Out: EAX = dot-product score (forwarded)
;        [g_guard_corrupt] = 1 if any sentinel was destroyed, else 0
; ============================================================================
BITS 64
default rel

extern dot_int8_avx2

global guard_probe_dot
global g_guard_corrupt

section .data
alignb 4
g_guard_corrupt: dd 0

section .text
guard_probe_dot:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 8                       ; 5 pushes + 8 = 48: keep RSP 16-aligned

; Sentinel values are chosen as sign-extended imm32 forms (upper 32 bits =
; sign-extension of the lower 32). NASM encodes `cmp r64, imm` as imm32
; sign-extended, so both the movabs load and the cmp immediate resolve to
; the same 64-bit value — any other 64-bit sentinel would false-fail here.
    mov  rbx, 0xFFFFFFFFAAAAAAAA
    mov  r12, 0xFFFFFFFFBBBBBBBB
    mov  r13, 0xFFFFFFFFCCCCCCCC
    mov  r14, 0xFFFFFFFFDDDDDDDD
    mov  r15, 0xFFFFFFFFEEEEEEEE

    call dot_int8_avx2

    xor  r9d, r9d
    cmp  rbx, 0xFFFFFFFFAAAAAAAA
    jne  .corrupt
    cmp  r12, 0xFFFFFFFFBBBBBBBB
    jne  .corrupt
    cmp  r13, 0xFFFFFFFFCCCCCCCC
    jne  .corrupt
    cmp  r14, 0xFFFFFFFFDDDDDDDD
    jne  .corrupt
    cmp  r15, 0xFFFFFFFFEEEEEEEE
    jne  .corrupt
    jmp  .out
.corrupt:
    mov  r9d, 1
.out:
    mov  [rel g_guard_corrupt], r9d

    add  rsp, 8
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
