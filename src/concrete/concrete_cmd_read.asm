; ==============================================================================
; FILE: concrete_cmd_read.asm
; MODULE: concrete_cmd_read (stabilized 64-byte command snapshot)
; MODULE TYPE: Pure
; SUBSYSTEM: concrete
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.2: Concrete replicates each 64-byte block as its own datagram, so
;   a tick can observe a half-updated "BVC2" command block. Read the block
;   twice with AVX2 loads separated by LFENCE and accept it only when every
;   byte of both reads is identical; the accepted second read is copied to
;   the caller buffer for validation. The source block is 64-byte aligned by
;   construction (slab base + CMD_BLOCK * 64).
;
; INPUTS:  RDI = source block (64B aligned), RSI = destination (64B buffer)
; OUTPUTS: EAX = 1 stable snapshot copied / 0 unstable (retry next tick)
; CLOBBERS: RAX, RCX, YMM0-YMM5, FLAGS
; PRESERVED: RBX, RBP, RDX, RSI, RDI, R8-R15
; STACK: leaf, no calls and no stack usage
; ==============================================================================
BITS 64
default rel

global concrete_cmd_read

section .text

concrete_cmd_read:
    vmovdqa ymm0, [rdi]              ; first observation
    vmovdqa ymm1, [rdi + 32]
    lfence                          ; order the pair before the second read
    vmovdqa ymm4, [rdi]              ; second observation (candidate snapshot)
    vmovdqa ymm5, [rdi + 32]
    vpcmpeqb ymm2, ymm4, ymm0
    vpcmpeqb ymm3, ymm5, ymm1
    vpmovmskb eax, ymm2
    vpmovmskb ecx, ymm3
    and  eax, ecx
    cmp  eax, -1
    jne  .unstable
    vmovdqu [rsi], ymm4             ; stable: publish the second read
    vmovdqu [rsi + 32], ymm5
    vzeroupper
    mov  eax, 1
    ret
.unstable:
    vzeroupper
    xor  eax, eax
    ret
