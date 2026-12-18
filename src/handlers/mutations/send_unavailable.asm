; ==============================================================================
; FILE: send_unavailable.asm
; MODULE: send_store_unavailable (uniform 503 for read-only/failed writes)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: handlers/mutations
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.1 guard response: a read-only deployment (BLOCKVECTOR_MAX_VECTORS
;   == 0) or a storage/WAL fault answers the Story 6.1 JSON error envelope
;   without mutating any state, then hands the fd to the keep-alive path.
;
; INPUTS:
;   RDI = client fd
;
; OUTPUTS & FLAGS:
;   None; the fd is closed or kept alive
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: push/pop around the RED counter keeps the call 16-aligned
;   Externs: red_count_5xx, send_error_kind
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "http_errors.inc"

extern red_count_5xx
extern send_error_kind

global send_store_unavailable

section .text

send_store_unavailable:
    push rdi
    call red_count_5xx                 ; RED error class (5.1)
    pop  rdi
    mov  esi, ERRK_UNAVAILABLE
    xor  edx, edx
    jmp  send_error_kind
