; ==============================================================================
; FILE: security.asm
; MODULE: calculate_crc32 (hardware CRC32C)
; MODULE TYPE: Pure
; SUBSYSTEM: security
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   CRC32C (Castagnoli) over a byte span using the SSE4.2 `crc32` instruction.
;   Frame integrity for the Story 3.1 fixed-stride WAL. Semantics match the
;   common crc32c(): initial value 0xFFFFFFFF, final one's complement.
;
; INPUTS:
;   RDI = source pointer, RSI = byte length
;
; OUTPUTS & FLAGS:
;   EAX = uint32 CRC32C digest; upper RAX bits are zero; FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (leaf, no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

global calculate_crc32

section .text

; ---------------------------------------------------------------------------
; calculate_crc32: 8-byte limbs first (bulk), then 0..7 trailing bytes.
; ---------------------------------------------------------------------------
calculate_crc32:
    mov  rax, 0xFFFFFFFF              ; standard CRC32C seed
    mov  rcx, rsi
    shr  rcx, 3                       ; whole qwords
    jz   .tail
.limb:
    crc32 rax, qword [rdi]
    add  rdi, 8
    dec  rcx
    jnz  .limb
.tail:
    mov  rcx, rsi
    and  rcx, 7                       ; remaining bytes
    jz   .final
.byte:
    crc32 eax, byte [rdi]
    inc  rdi
    dec  rcx
    jnz  .byte
.final:
    not  eax                          ; one's complement, zero-extends
    ret
