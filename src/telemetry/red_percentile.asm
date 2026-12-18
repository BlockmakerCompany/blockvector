; ==============================================================================
; FILE: red_percentile.asm
; MODULE: lat_percentile (histogram quantile estimator)
; MODULE TYPE: Pure
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Walk the 32-bucket log-linear latency histogram and estimate a quantile.
;   Bucket i covers [2^(16+i), 2^(17+i)) ns, so the estimate is the bucket's
;   upper bound expressed in microseconds (cold path: only on telemetry ticks).
;
; INPUTS:
;   RDI = bucket array (qword x 32), ESI = target permille (500/950/990)
;
; OUTPUTS & FLAGS:
;   EAX = quantile estimate in microseconds (0 when no samples); FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, R8-R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15, RDI, RSI
;
; STACK & DEPENDENCIES:
;   Alignment: not required (leaf, no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

global lat_percentile

section .text

; ---------------------------------------------------------------------------
; lat_percentile: threshold = ceil(total * permille / 1000); first bucket
; whose cumulative count reaches it wins (monotonic: p50 <= p95 <= p99).
; ---------------------------------------------------------------------------
lat_percentile:
    xor  r8d, r8d                     ; total samples
    xor  ecx, ecx
.sum:
    add  r8, [rdi + rcx*8]
    inc  ecx
    cmp  ecx, LAT_BUCKETS
    jne  .sum
    test r8, r8
    jz   .zero
    mov  eax, esi                     ; permille
    imul rax, r8                      ; total * permille
    mov  rcx, 1000
    xor  edx, edx
    div  rcx                          ; RAX = threshold
    test rax, rax
    jnz  .have_thr
    mov  rax, 1
.have_thr:
    mov  r9, rax
    xor  r10d, r10d                   ; cumulative
    xor  ecx, ecx
.walk:
    add  r10, [rdi + rcx*8]
    cmp  r10, r9
    jae  .bucket
    inc  ecx
    cmp  ecx, LAT_BUCKETS
    jne  .walk
    dec  ecx
.bucket:
    add  ecx, LAT_SHIFT_BASE + 1      ; bucket upper-bound exponent
    mov  rax, 1
    shl  rax, cl
    mov  rcx, 1000
    xor  edx, edx
    div  rcx                          ; ns -> us
    mov  rcx, 0xFFFFFFFF
    cmp  rax, rcx
    jbe  .done
    mov  eax, 0xFFFFFFFF
.done:
    ret
.zero:
    xor  eax, eax
    ret
