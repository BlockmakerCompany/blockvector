; ==============================================================================
; FILE: route_fallback.asm
; MODULE: route_fallback (404 / 405 / 400 tail of the L7 router)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: routers
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 6.1: when the register-mask fast paths miss, classify the path and
;   answer 405 with the exact Allow set for a valid /v1 resource, 404 for an
;   unknown path, or 400 when the method token itself is garbage.
;
; INPUTS:
;   RDI = request start, RSI = request length, R8D = client fd
;
; OUTPUTS & FLAGS:
;   None (never returns to the caller: the fd is answered and closed)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: tail-call context; send_* handle their own frames
;   Externs: path_classify, send_400, send_404, send_405
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern path_classify
extern send_400
extern send_404
extern send_405

global route_fallback

section .text

; ---------------------------------------------------------------------------
; route_fallback: known method token -> classify; otherwise 400.
; ---------------------------------------------------------------------------
route_fallback:
    cmp  dword [rdi], "POST"
    je   .classify
    cmp  dword [rdi], "GET "
    je   .classify
    cmp  dword [rdi], "PUT "
    je   .classify
    cmp  dword [rdi], "DELE"
    je   .classify
    cmp  dword [rdi], "HEAD"
    je   .classify
    cmp  dword [rdi], "PATC"
    je   .classify
    cmp  dword [rdi], "OPTI"
    je   .classify
    cmp  dword [rdi], "CONN"
    je   .classify
    cmp  dword [rdi], "TRAC"
    je   .classify
    mov  edi, r8d
    call send_400                    ; malformed method line
    ret
.classify:
    call path_classify               ; R8D survives (contract)
    test eax, eax
    jz   .plain_404
    mov  esi, eax
    mov  edi, r8d
    call send_405                    ; 405 + exact Allow header
    ret
.plain_404:
    mov  edi, r8d
    call send_404
    ret
