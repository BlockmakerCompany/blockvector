; ==============================================================================
; FILE: conn_meta.asm
; MODULE: conn_meta table + request state markers (Story 4.2)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: net/conn
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Owns the 256 x 32-byte conn_meta table indexed O(1) by fd and the state
;   transitions the watchdog consumes: accept stamps, last IO, RX length
;   mirror, BODY / WRITE markers with the consumed request length.
;
; INPUTS:
;   conn_meta_init : EDI=fd, ESI=reactor id
;   conn_meta_touch / conn_meta_new_request / conn_mark_body /
;   conn_mark_dispatch : EDI=fd (mark_dispatch also ESI=consumed bytes)
;
; OUTPUTS & FLAGS:
;   None (void); fills conn_meta
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: init/touch pad calls to 16 bytes
;   Externs: clock_ns_now
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern clock_ns_now

global conn_meta
global conn_meta_init
global conn_meta_touch
global conn_meta_new_request
global conn_mark_body
global conn_mark_dispatch

section .bss
alignb 64
conn_meta: resb MAX_CONNS * CONN_META_SIZE

section .text

%macro META_PTR 1                        ; %1 = target register, fd in EDI
    mov  %1, rdi
    shl  %1, 5
    lea  rax, [conn_meta]
    add  %1, rax
%endmacro

; ---------------------------------------------------------------------------
; conn_meta_init: zero the record, mark HDR, stamp both clocks.
; ---------------------------------------------------------------------------
conn_meta_init:
    push rbx
    push r12
    sub  rsp, 8
    mov  ebx, edi
    mov  r12d, esi                       ; owning reactor id
    META_PTR rdx
    xor  eax, eax
    mov  [rdx], rax
    mov  [rdx + 8], rax
    mov  [rdx + 16], rax
    mov  [rdx + 24], rax
    mov  byte [rdx + CM_STATE], CONN_HDR
    mov  byte [rdx + CM_REACTOR], r12b
    push rdx                          ; META_PTR would clobber the timestamp
    call clock_ns_now
    pop  rdx
    mov  [rdx + CM_ACCEPT_NS], rax
    mov  [rdx + CM_LAST_IO_NS], rax
    add  rsp, 8
    pop  r12
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; conn_meta_touch: last IO = now (read/write progress resets timeouts).
; ---------------------------------------------------------------------------
conn_meta_touch:
    push rbx
    mov  ebx, edi
    META_PTR rdx                      ; before the clock: it clobbers RAX only
    push rdx
    call clock_ns_now
    pop  rdx
    mov  [rdx + CM_LAST_IO_NS], rax
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; conn_meta_new_request: an IDLE socket got fresh bytes -> new HDR deadline.
; ---------------------------------------------------------------------------
conn_meta_new_request:
    META_PTR rdx
    cmp  byte [rdx + CM_STATE], CONN_IDLE
    jne  .ret
    mov  byte [rdx + CM_STATE], CONN_HDR
    mov  byte [rdx + CM_FLAGS], 0
    push rdx
    call clock_ns_now
    pop  rdx
    mov  [rdx + CM_ACCEPT_NS], rax
.ret:
    ret

; ---------------------------------------------------------------------------
; conn_mark_body / conn_mark_dispatch: publish consumed length + state.
; ---------------------------------------------------------------------------
conn_mark_body:
    META_PTR rdx
    mov  byte [rdx + CM_STATE], CONN_BODY
    mov  [rdx + CM_CONSUMED], esi
    ret
conn_mark_dispatch:
    META_PTR rdx
    mov  byte [rdx + CM_STATE], CONN_WRITE
    mov  [rdx + CM_CONSUMED], esi
    ret
