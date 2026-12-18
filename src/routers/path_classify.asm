; ==============================================================================
; FILE: path_classify.asm
; MODULE: path_classify (method mask for a /v1 request path)
; MODULE TYPE: Pure
; SUBSYSTEM: routers
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE: Story 6.1 path -> ALLOW mask for exact 405 Allow headers; digit ids
;   keep DELETE /v1/vectors/<id> on its fast path.
;
; INPUTS:
;   RDI = request start, RSI = request length
;
; OUTPUTS & FLAGS:
;   EAX = ALLOW_* bitmask (0 = unknown path); FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, R9, R10, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15; RDI, RSI, RDX, R8
;
; STACK & DEPENDENCIES:
;   Alignment: leaf (no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "config.inc"

global path_classify

section .text

; ---------------------------------------------------------------------------
; path_classify: locate the path between the first and second SP, then match.
; ---------------------------------------------------------------------------
path_classify:
    xor  ecx, ecx
.find_space:
    cmp  rcx, rsi
    jae  .none
    cmp  byte [rdi + rcx], ' '
    je   .path
    inc  rcx
    jmp  .find_space
.path:
    lea  r9, [rdi + rcx + 1]          ; path start
    mov  r10, r9
    lea  r11, [rdi + rsi]             ; request end
.find_end:
    cmp  r10, r11
    jae  .have_end
    cmp  byte [r10], ' '
    je   .have_end
    inc  r10
    jmp  .find_end
.have_end:
    cmp  r10, r11                    ; path must be followed by SP
    jae  .none
    sub  r10, r9                     ; path length in R10
    cmp  r10d, 10
    je   .search
    cmp  r10d, 11
    je   .vectors
    cmp  r10d, 17
    je   .compact
    cmp  r10d, 15
    je   .live
    cmp  r10d, 16
    je   .ready
    cmp  r10d, 13
    jb   .none
    jmp  .vector_id
.search:
    mov  rax, [r9]
    mov  r11, "/v1/sear"
    cmp  rax, r11
    jne  .none
    cmp  word [r9 + 8], "ch"
    jne  .none
    mov  eax, ALLOW_POST
    ret
.vectors:
    mov  rax, [r9]
    mov  r11, "/v1/vect"
    cmp  rax, r11
    jne  .none
    mov  eax, [r9 + 8]
    and  eax, 0xFFFFFF
    cmp  eax, "ors"
    jne  .none
    mov  eax, ALLOW_POST
    ret
.compact:
    mov  rax, [r9]
    mov  r11, "/v1/admi"
    cmp  rax, r11
    jne  .none
    mov  rax, [r9 + 8]
    mov  r11, "n/compac"
    cmp  rax, r11
    jne  .none
    cmp  byte [r9 + 16], 't'
    jne  .none
    mov  eax, ALLOW_POST
    ret
.live:
    mov  rax, [r9]
    mov  r11, "/v1/heal"
    cmp  rax, r11
    jne  .none
    mov  rax, [r9 + 8]
    shl  rax, 8
    shr  rax, 8
    mov  r11, "th/live"
    cmp  rax, r11
    jne  .none
    mov  eax, ALLOW_GET
    ret
.ready:
    mov  rax, [r9]
    mov  r11, "/v1/heal"
    cmp  rax, r11
    jne  .none
    mov  rax, [r9 + 8]
    mov  r11, "th/ready"
    cmp  rax, r11
    jne  .none
    mov  eax, ALLOW_GET
    ret
.vector_id:
    mov  rax, [r9]
    mov  r11, "/v1/vect"
    cmp  rax, r11
    jne  .none
    mov  eax, [r9 + 8]
    cmp  eax, "ors/"
    jne  .none
    movzx eax, byte [r9 + 12]         ; ids are digits; garbage stays 404
    sub  eax, '0'
    cmp  eax, 9
    ja   .none
    mov  eax, ALLOW_POST | ALLOW_DELETE
    ret
.none:
    xor  eax, eax
    ret
