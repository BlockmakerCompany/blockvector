; ==============================================================================
; FILE: conn_finish.asm
; MODULE: keep-alive hand-off after a response (Story 4.2)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: net/conn
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Decide whether a served request may stay on its socket: bounded by
;   MAX_KEEPALIVE_REQS, only while serving (never during drain) and only when
;   the client negotiated it. Kept sockets move pipelined bytes to offset 0,
;   reset the cursor and go IDLE; otherwise the admission slot is released.
;
; INPUTS:
;   conn_negotiate_keepalive : EDI=fd, ESI=wants (1/0)
;   conn_keepalive           : EDI=fd
;   conn_finish              : EDI=fd
;
; OUTPUTS & FLAGS:
;   conn_keepalive -> EAX = 1 when the socket may persist
;   conn_finish    -> void (slot reset or fd released)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: finish pads 2 pushes + 8 to keep calls 16-aligned
;   Externs: clock_ns_now, conn_release, conn_rx_cage, conn_rx_len, conn_meta,
;            g_draining_flag
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern clock_ns_now
extern conn_release
extern conn_rx_cage
extern conn_rx_len
extern conn_meta
extern g_draining_flag

global conn_negotiate_keepalive
global conn_keepalive
global conn_finish

section .text

%macro META_PTR 1                        ; %1 = target register, fd in EDI
    mov  %1, rdi
    shl  %1, 5
    lea  rax, [conn_meta]
    add  %1, rax
%endmacro

; ---------------------------------------------------------------------------
; conn_negotiate_keepalive: honor the request only while serving, under the
; request cap. Stored as CM_FLAGS bit 0 for both formatter and finish.
; ---------------------------------------------------------------------------
conn_negotiate_keepalive:
    test esi, esi
    jz   .ret
    cmp  dword [g_draining_flag], 0
    jne  .ret
    META_PTR rdx
    cmp  word [rdx + CM_KEEPALIVE], MAX_KEEPALIVE_REQS
    jae  .ret
    or   byte [rdx + CM_FLAGS], 1
.ret:
    ret

; ---------------------------------------------------------------------------
; conn_keepalive -> EAX: re-evaluated at response time (drain may have begun).
; ---------------------------------------------------------------------------
conn_keepalive:
    xor  eax, eax
    cmp  dword [g_draining_flag], 0
    jne  .no
    META_PTR rdx
    test byte [rdx + CM_FLAGS], 1
    jz   .no
    cmp  word [rdx + CM_KEEPALIVE], MAX_KEEPALIVE_REQS
    jae  .no
    mov  eax, 1
    ret
.no:
    xor  eax, eax                     ; META_PTR clobbered RAX: force the 0
    ret

; ---------------------------------------------------------------------------
; conn_finish: keep-alive -> memmove the pipelined tail, reset, count, IDLE.
; ---------------------------------------------------------------------------
conn_finish:
    push rbx
    push r12
    sub  rsp, 8
    mov  ebx, edi
    call conn_keepalive
    test eax, eax
    jz   .close
    META_PTR r12
    mov  r8d, [r12 + CM_RX_LEN]
    mov  ecx, [r12 + CM_CONSUMED]
    sub  r8d, ecx                        ; bytes of the next pipelined request
    jbe  .no_rest
    lea  rsi, [conn_rx_cage]
    mov  eax, ebx
    shl  rax, 16
    add  rsi, rax
    add  rsi, rcx                        ; source: first unconsumed byte
    mov  rdi, rsi
    sub  rdi, rcx                        ; destination: slot offset 0
    cld
    rep  movsb
.no_rest:
    mov  [r12 + CM_RX_LEN], r8d
    mov  [conn_rx_len + rbx*2], r8w
    mov  dword [r12 + CM_CONSUMED], 0
    mov  byte [r12 + CM_STATE], CONN_IDLE
    mov  byte [r12 + CM_FLAGS], 0
    inc  word [r12 + CM_KEEPALIVE]
    call clock_ns_now
    mov  [r12 + CM_LAST_IO_NS], rax
    add  rsp, 8
    pop  r12
    pop  rbx
    ret
.close:
    mov  edi, ebx
    call conn_release
    add  rsp, 8
    pop  r12
    pop  rbx
    ret
