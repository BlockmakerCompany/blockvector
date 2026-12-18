; ============================================================================
; BlockVector v2.0.0 — src/simd/cpuid_guard.asm
; ----------------------------------------------------------------------------
; Story 2.3: boot-time AVX2 hardware capability gate. No silent slow fallback:
; if the CPU lacks AVX2, or the OS has not enabled XSAVE/YMM state saving
; (OSXSAVE + XCR0[2:1]), the engine writes a static .rodata fault message to
; STDERR and exits with status 3.
;
; Detection contract:
;   1. CPUID leaf 0           -> max supported leaf >= 1
;   2. CPUID leaf 1, ECX bit 27 = OSXSAVE (XGETBV usable)
;      CPUID leaf 1, ECX bit 28 = AVX
;   3. XGETBV(ECX=0) -> XCR0: bits [2:1] must both be 1
;      (OS saves SSE + AVX (YMM) state on context switch)
;   4. CPUID leaf 7, subleaf 0 -> max leaf >= 7, EBX bit 5 = AVX2
;
; Callee-saved guard: CPUID clobbers RBX -> preserved via push/pop.
; ============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern boot_fatal

global verify_avx2

section .rodata
msg_no_avx2: db "blockvector: fatal: AVX2 unsupported (CPU lacks AVX2 or OS has not enabled YMM state saving). No slow fallback by design.", 10
msg_no_avx2_len equ $ - msg_no_avx2

section .text

; ---------------------------------------------------------------------------
; verify_avx2()
;   Returns: RAX = 0 when AVX2 + YMM state are fully usable.
;            Otherwise never returns (exit code 3).
; ---------------------------------------------------------------------------
verify_avx2:
    push rbx

    ; --- 1) max standard leaf --------------------------------------------------
    xor  eax, eax
    cpuid
    cmp  eax, 1
    jb   .fatal

    ; --- 2) leaf 1: OSXSAVE (ECX.27) + AVX (ECX.28) ----------------------------
    mov  eax, 1
    xor  ecx, ecx
    cpuid
    test ecx, 1 << 27                 ; OSXSAVE: XGETBV is legal
    jz   .fatal
    test ecx, 1 << 28                 ; AVX instruction set present
    jz   .fatal

    ; --- 3) XCR0 must enable both XMM (bit 1) and YMM (bit 2) state ------------
    xor  ecx, ecx
    xgetbv                            ; EDX:EAX = XCR0
    and  eax, 0b110
    cmp  eax, 0b110
    jne  .fatal

    ; --- 4) leaf 7 subleaf 0: AVX2 = EBX bit 5 ----------------------------------
    xor  eax, eax
    cpuid
    cmp  eax, 7
    jb   .fatal
    mov  eax, 7
    xor  ecx, ecx
    cpuid
    test ebx, 1 << 5                  ; AVX2
    jz   .fatal

    xor  eax, eax
    pop  rbx
    ret

.fatal:
    mov  edi, msg_no_avx2
    mov  esi, msg_no_avx2_len
    mov  edx, 3
    call boot_fatal                   ; never returns (exit code 3)
