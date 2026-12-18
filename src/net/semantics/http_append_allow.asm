; ==============================================================================
; FILE: http_append_allow.asm
; MODULE: http_append_allow (405 Allow header renderer)
; MODULE TYPE: Pure
; SUBSYSTEM: net/semantics
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 6.1: append the method list for a 405 response from the mask the
;   path classifier returned (GET / POST / DELETE bits).
;
; INPUTS:
;   RDI = header cursor, ESI = Allow mask (ALLOW_* bits)
;
; OUTPUTS & FLAGS:
;   RDI advanced past the rendered list; FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RSI, RDI, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: leaf (no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "config.inc"
%include "http_errors.inc"

global http_append_allow

section .rodata
allow_get:  db "GET"
allow_get_len equ $ - allow_get
allow_post: db "POST"
allow_post_len equ $ - allow_post
allow_pd:   db "POST, DELETE"
allow_pd_len equ $ - allow_pd

section .text

; ---------------------------------------------------------------------------
; http_append_allow: only the three combinations the v1 surface can emit.
; ---------------------------------------------------------------------------
http_append_allow:
    and  esi, ~ER_RAW
    cmp  esi, ALLOW_GET
    je   .get
    cmp  esi, ALLOW_POST
    je   .post
    cmp  esi, (ALLOW_POST | ALLOW_DELETE)
    je   .pd
    ret
.get:
    COPY_FRAG allow_get, allow_get_len
    ret
.post:
    COPY_FRAG allow_post, allow_post_len
    ret
.pd:
    COPY_FRAG allow_pd, allow_pd_len
    ret
