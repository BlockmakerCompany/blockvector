; ==============================================================================
; FILE: quantize_avx2.asm
; MODULE: quantize_avx2 (f32 -> int8, 32 lanes per iteration)
; MODULE TYPE: Pure
; SUBSYSTEM: simd
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Fused max-abs quantizer: scale every float by 127/max_abs and saturate
;   into int8 via VMULPS -> VCVTPS2DQ -> VPACKSSDW
;   -> VPERMQ 0xD8 -> VPACKSSWB. The two VPERMQ lane fixes are mandatory:
;   without them the byte order interleaves
;   as [A0-3, C0-3, B0-3, D0-3]. max_abs == 0.0 degenerates to a zero
;   broadcast (never divides).
;
; INPUTS:
;   RDI = *float32 source (alignb 32), RSI = *int8 destination,
;   RDX = element count (multiple of 32), XMM0 = max_abs (>= 0)
;
; OUTPUTS & FLAGS:
;   destination filled; every element within [-127, +127]
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RDX, RSI, RDI, YMM0-YMM6, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (unaligned VMOVUPS/DQU)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

global quantize_avx2

section .rodata
alignb 16
scale_max_f: dd 127.0

section .text

; ---------------------------------------------------------------------------
; quantize_avx2: YMM6 = broadcast(127/max_abs); 32 floats -> 32 int8 per pass.
; ---------------------------------------------------------------------------
quantize_avx2:
    vpxor  xmm2, xmm2, xmm2           ; zero comparison operand
    vucomiss xmm0, xmm2
    jne   .nonzero                    ; ZF=0: max_abs != 0
    jnp   .zero_scale                 ; ZF=1, PF=0: max_abs == 0.0 exactly
    jmp   .nonzero                    ; unordered (NaN): caller guarantees >= 0
.zero_scale:
    vxorps xmm5, xmm5, xmm5           ; zero vector: val * 0 == 0 (no inf/NaN)
    jmp   .broadcast
.nonzero:
    vmovss xmm5, dword [rel scale_max_f]
    vdivss xmm5, xmm5, xmm0           ; 127 / max_abs
.broadcast:
    vbroadcastss ymm6, xmm5
.loop:
    vmovups ymm0, [rdi]
    vmulps  ymm0, ymm0, ymm6
    vcvtps2dq ymm0, ymm0
    vmovups ymm1, [rdi + 32]
    vmulps  ymm1, ymm1, ymm6
    vcvtps2dq ymm1, ymm1
    vpackssdw ymm0, ymm0, ymm1         ; 16 x i16 (lane-interleaved)
    vpermq  ymm0, ymm0, 0xD8           ; -> linear i16 order (A,B)
    vmovups ymm2, [rdi + 64]
    vmulps  ymm2, ymm2, ymm6
    vcvtps2dq ymm2, ymm2
    vmovups ymm3, [rdi + 96]
    vmulps  ymm3, ymm3, ymm6
    vcvtps2dq ymm3, ymm3
    vpackssdw ymm2, ymm2, ymm3
    vpermq  ymm2, ymm2, 0xD8           ; -> linear i16 order (C,D)
    vpacksswb ymm0, ymm0, ymm2         ; 32 x i8: [f0-7, f16-23 | f8-15, f24-31]
    vpermq  ymm0, ymm0, 0xD8           ; final lane fix -> byte-linear f0..f31
    vmovdqu [rsi], ymm0
    add  rdi, 128
    add  rsi, 32
    sub  rdx, 32
    jnz  .loop
    vzeroupper
    ret
