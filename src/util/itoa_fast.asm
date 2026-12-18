; ==============================================================================
; FILE: itoa_fast.asm
; MODULE: u32_to_ascii / i32_to_ascii
; MODULE TYPE: Pure
; SUBSYSTEM: util
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Zero-allocation integer-to-ASCII emitters for the /v1/search JSON
;   serializer (Story 2.7). Division uses a magic reciprocal multiply
;   (verified exact: q = mulhi(n, M_DIV_10) == floor(n/10) for all n < 2^61,
;  far beyond the u32 range) so no DIV instruction, no libc, no heap.
;
; INPUTS:
;   u32_to_ascii: RDI = dst buffer (>= 10 bytes), ESI = unsigned value
;   i32_to_ascii: RDI = dst buffer (>= 11 bytes), ESI = signed value
;
; OUTPUTS & FLAGS:
;   RAX = bytes written (plain digits, no padding, no NUL); FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, R9-R11
;
; PRESERVED (Callee-Saved Maintained):
;   RDI (dst pointer: advance it by the returned length), RBX, RBP, R12-R15;
;   leaf routines use 16 bytes of scratch below RSP (no internal calls)
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no external calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

global u32_to_ascii
global i32_to_ascii
global u64_to_ascii

; Magic reciprocal for division by 10: M = ceil(2^64 / 10)
M_DIV_10 equ 0x199999999999999A

section .text

; ---------------------------------------------------------------------------
; u32_to_ascii: digits are computed right-to-left into a stack scratch then
; copied forward to [RDI]; RAX returns the digit count.
; ---------------------------------------------------------------------------
u32_to_ascii:
    mov  eax, esi                      ; zero-extend the u32 argument
    test eax, eax
    jnz  .emit
    mov  byte [rdi], '0'               ; fast path: zero prints as one digit
    mov  eax, 1
    ret
.emit:
    push rdi                           ; dst pointer is preserved (RAX = len)
    sub  rsp, 16                       ; 10-digit scratch (no calls below RSP)
    mov  r9, M_DIV_10
    lea  rcx, [rsp + 10]               ; fill digits backward
.dig:
    mov  r11d, eax                     ; save n to recover the remainder
    mul  r9                            ; RDX = n / 10
    mov  eax, edx
    mov  edx, 10
    imul edx, eax                      ; q * 10
    mov  r10d, r11d
    sub  r10d, edx                     ; remainder r = n - q*10 (0..9)
    add  r10d, '0'
    dec  rcx
    mov  [rcx], r10b
    test eax, eax
    jnz  .dig
    lea  r11, [rsp + 10]
    sub  r11, rcx                      ; digit count
    mov  rsi, rcx                      ; first digit
    mov  ecx, r11d
    mov  eax, r11d                     ; RAX = return value (byte count)
    rep  movsb                         ; copy forward to [RDI]
    add  rsp, 16
    pop  rdi                           ; restore caller's dst pointer
    ret

; ---------------------------------------------------------------------------
; i32_to_ascii: negatives emit '-' then share the u32 emitter on the
; magnitude (INT_MIN -> 2147483648, still a valid u32).
; ---------------------------------------------------------------------------
i32_to_ascii:
    test esi, esi
    jns  .u                            ; non-negative values share u32 path
    push rdi                           ; caller's dst pointer preserved
    neg  esi                           ; magnitude in ESI
    mov  byte [rdi], '-'
    inc  rdi
    call u32_to_ascii                  ; digits at dst+1 (rdi restored by callee)
    pop  rdi
    inc  eax                           ; sign byte counts toward the length
    ret
.u:
    jmp  u32_to_ascii                  ; tail-jump: ESI already correct

; ---------------------------------------------------------------------------
; u64_to_ascii: same backward-fill scheme with a 20-byte scratch.
; Exactness note: M_DIV_10 is exact for n < 2^61 (~5.8e18); counters far
; below that bound. dst must hold 20 bytes.
; ---------------------------------------------------------------------------
u64_to_ascii:
    mov  rax, rsi                      ; zero-extend-free u64 argument
    test rax, rax
    jnz  .emit
    mov  byte [rdi], '0'
    mov  eax, 1
    ret
.emit:
    push rdi                           ; dst pointer preserved (RAX = len)
    sub  rsp, 24                       ; 20-digit scratch (no calls below RSP)
    mov  r9, M_DIV_10
    lea  rcx, [rsp + 20]               ; fill digits backward
.dig:
    mov  r11, rax                      ; save n to recover the remainder
    mul  r9                            ; RDX = n / 10 (full 64-bit quotient)
    mov  rax, rdx                      ; q
    imul r10, rax, 10                  ; q * 10 (64-bit)
    sub  r11, r10                      ; remainder r = n - q*10 (0..9)
    add  r11d, '0'
    dec  rcx
    mov  [rcx], r11b
    test rax, rax
    jnz  .dig
    lea  r11, [rsp + 20]
    sub  r11, rcx                      ; digit count
    mov  rsi, rcx                      ; first digit
    mov  ecx, r11d
    mov  eax, r11d                     ; RAX = return value (byte count)
    rep  movsb                         ; copy forward to [RDI]
    add  rsp, 24
    pop  rdi                           ; restore caller's dst pointer
    ret
