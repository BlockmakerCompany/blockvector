; ============================================================================
; BlockVector v2.0.0 — src/simd/kernel_avx2.asm
; ----------------------------------------------------------------------------
; Story 2.3: pure NASM AVX2 int8 dot-product kernel (migrated from the Go
; Plan 9 assembly in pkg/blockvector/engine_amd64.s). Assembled strictly
; static (nasm -f elf64): no GOT/PLT, no stack-split prologue, no Go ABI.
;
; Contract (System V AMD64 ABI):
;   In : RDI = *int8 query       (pointer, unaligned OK)
;        RSI = *int8 candidate   (pointer, unaligned OK)
;        RDX = u64 dimensions    (MUST be a multiple of 32)
;   Out: EAX = int32 dot-product score
;
; Instruction chain per 32-byte block (acceptance criteria):
;   VPMOVSXBW  : sign-extend 16 x int8 -> 16 x int16
;   VPMADDWD   : pairwise int16 multiply-add -> 8 x int32
;   VPADDD     : accumulate int32 lanes
; Unrolled 2x with dual accumulators (YMM0, YMM1) hides the VPMADDWD port
; latency; one iteration consumes 32 bytes (2 x 128-bit sign-extend loads),
; which keeps the loop exact for any dimension that is a multiple of 32.
;
; Register guard: clobbers ONLY RAX, RDX, RDI, RSI (all caller-saved in the
; SysV ABI) and YMM0-YMM7. RBX, RBP, R12-R15 and YMM8-YMM15 are untouched,
; so worker_pool.asm callers keep loop counters and heap pointers resident.
; ============================================================================
BITS 64
default rel

global dot_int8_avx2

section .text

; ---------------------------------------------------------------------------
; dot_int8_avx2(RDI, RSI, RDX) -> EAX
; ---------------------------------------------------------------------------
dot_int8_avx2:
    vpxor    ymm0, ymm0, ymm0         ; accumulator A (8 x int32)
    vpxor    ymm1, ymm1, ymm1         ; accumulator B (8 x int32)

.loop:                                 ; 32 bytes of int8 per iteration
    ; --- block A: bytes [0..31] of this iteration ---
    vpmovsxbw ymm4, [rdi]              ; query  : 16 x int8 -> 16 x int16
    vpmovsxbw ymm5, [rsi]              ; cand   : 16 x int8 -> 16 x int16
    vpmaddwd  ymm5, ymm4, ymm5         ; pairwise mul+add -> 8 x int32
    vpaddd    ymm0, ymm0, ymm5

    ; --- block B: bytes [32..63] (dual-accumulator latency hiding) ---
    vpmovsxbw ymm6, [rdi + 16]
    vpmovsxbw ymm7, [rsi + 16]
    vpmaddwd  ymm7, ymm6, ymm7
    vpaddd    ymm1, ymm1, ymm7

    add  rdi, 32
    add  rsi, 32
    sub  rdx, 32
    jnz  .loop

    ; --- horizontal reduction to a single int32 in EAX ---
    vpaddd      ymm0, ymm0, ymm1       ; merge dual accumulators
    vextracti128 xmm1, ymm0, 1          ; high lane -> xmm1
    vpaddd      xmm0, xmm0, xmm1
    vpsrldq     xmm2, xmm0, 8          ; fold 4 x int32 -> 2
    vpaddd      xmm0, xmm0, xmm2
    vpsrldq     xmm2, xmm0, 4          ; fold 2 x int32 -> 1
    vpaddd      xmm0, xmm0, xmm2
    movd        eax, xmm0

    vzeroupper                           ; mandatory before returning to
    ret                                  ; SSE/legacy code paths
