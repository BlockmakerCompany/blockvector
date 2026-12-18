; ==============================================================================
; FILE: http_out.asm
; MODULE: send_static / send_400 / send_404 / send_405
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: net
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Bounded partial-write/EAGAIN sender plus the Story 6.1 error wrappers:
;   every 4xx answer goes through the uniform JSON envelope writer
;   (net/semantics/http_error.asm), which also owns the fd fate.
;
; INPUTS:
;   send_static : RDI = fd, RSI = buffer, RDX = length
;   send_400/404: RDI = fd
;   send_405    : RDI = fd, ESI = Allow mask (ALLOW_* bits)
;
; OUTPUTS & FLAGS:
;   send_static : RAX = 0 sent fully, -1 on socket error / retry cap
;   send_40x    : None; the fd is closed or handed to keep-alive
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (fd), R13 (retry counter)
;
; STACK & DEPENDENCIES:
;   Alignment: send_static keeps its own frame; wrappers align the RED call
;   Externs: red_count_4xx, send_error_kind, trace_wrap_static
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "http_errors.inc"

global send_static
global send_400
global send_404
global send_405

extern red_count_4xx
extern send_error_kind
extern trace_wrap_static

section .text

; ---------------------------------------------------------------------------
; send_static: loop until the whole buffer leaves the socket. EAGAIN burns a
; bounded retry budget so a stalled reader can never wedge a reactor.
; ---------------------------------------------------------------------------
send_static:
    push rbx
    push r13
    mov  ebx, edi                     ; fd
    call trace_wrap_static            ; Story 5.3: inject traceparent when set
    xor  r13d, r13d                   ; retry counter
.loop:
    test rdx, rdx
    jz   .ok
    mov  edi, ebx                     ; fd survives the trace injection
    DO_SYS_WRITE                      ; RDI = fd, RSI = buf, RDX = len
    cmp  rax, SYS_ERR_MIN
    jae  .err
    add  rsi, rax                     ; partial write: advance
    sub  rdx, rax
    jmp  .loop
.err:
    cmp  rax, -EAGAIN
    jne  .fail
    inc  r13d
    cmp  r13d, SEND_RETRY_CAP
    jae  .fail
    pause                             ; brief backoff before the retry
    jmp  .loop
.ok:
    xor  eax, eax
    pop  r13
    pop  rbx
    ret
.fail:
    mov  eax, -1
    pop  r13
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; send_400 / send_404 / send_405: count the RED class, then delegate the
; envelope, headers and connection fate to http_error.asm.
; ---------------------------------------------------------------------------
send_400:
    push rdi
    call red_count_4xx
    pop  rdi
    mov  esi, ERRK_BAD_REQUEST
    xor  edx, edx
    jmp  send_error_kind
send_404:
    push rdi
    call red_count_4xx
    pop  rdi
    mov  esi, ERRK_NOT_FOUND
    xor  edx, edx
    jmp  send_error_kind
send_405:
    push rdi
    call red_count_4xx
    pop  rdi
    mov  edx, esi                     ; Allow mask from the router
    mov  esi, ERRK_METHOD
    jmp  send_error_kind
