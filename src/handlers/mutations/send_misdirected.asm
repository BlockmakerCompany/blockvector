; ==============================================================================
; FILE: send_misdirected.asm
; MODULE: send_misdirected (421 Misdirected Request with X-Owner-Shard)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: handlers/mutations
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.1 foreign-shard guillotine: a mutation whose vector id belongs to
;   another shard is rejected before any WAL byte is staged. Publishes the
;   computed owner shard for http_error.asm's EF_SHARD row (421 with
;   X-Owner-Shard: <n> and the standard JSON envelope, code
;   MISDIRECTED_SHARD) and counts the RED 4xx class.
;
; INPUTS:
;   RDI = client fd, ESI = owner shard of the requested vector id
;
; OUTPUTS & FLAGS:
;   None; the fd is closed by the error writer
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: push/pop around the RED counter keeps the calls 16-aligned
;   Externs: red_count_4xx, send_error_kind
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "http_errors.inc"

extern red_count_4xx
extern send_error_kind

global send_misdirected
global g_error_owner_shard

section .data
alignb 4
g_error_owner_shard: dd 0               ; X-Owner-Shard value for EF_SHARD rows

section .text

send_misdirected:
    push rdi
    call red_count_4xx                 ; RED error class (5.1)
    pop  rdi
    mov  [g_error_owner_shard], esi
    mov  esi, ERRK_MISDIRECTED
    xor  edx, edx
    jmp  send_error_kind               ; writes 421 + header + envelope
