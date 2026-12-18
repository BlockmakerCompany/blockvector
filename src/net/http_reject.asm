; ==============================================================================
; FILE: http_reject.asm
; MODULE: send_429 / send_503_busy / send_503_storage / send_400_unadmitted /
;         send_408 / send_431
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: net
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.1/4.2 rejections now share the Story 6.1 uniform error envelope.
;   Admitted sockets use the keep-alive-aware writer; fds that never claimed
;   a cage slot (fd ceiling / admission 503) are answered and closed raw.
;
; INPUTS:
;   All senders : RDI = client fd
;
; OUTPUTS & FLAGS:
;   None; the fd is closed or handed to the keep-alive path
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: push/pop around the RED counter keeps calls 16-aligned
;   Externs: red_count_4xx, red_count_5xx, send_error_kind, send_error_raw
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "http_errors.inc"

extern red_count_4xx
extern red_count_5xx
extern g_metric_rejected_429
extern g_metric_rejected_503
extern send_error_kind
extern send_error_raw

global send_429
global send_503_busy
global send_503_storage
global send_400_unadmitted
global send_408
global send_431

section .text

; ---------------------------------------------------------------------------
; send_429: compute saturation on an admitted connection.
; ---------------------------------------------------------------------------
send_429:
    lock inc qword [g_metric_rejected_429]
    push rdi
    call red_count_4xx
    pop  rdi
    mov  esi, ERRK_TOO_MANY
    xor  edx, edx
    jmp  send_error_kind
; ---------------------------------------------------------------------------
; send_503_storage: slab full / disk watermark on an admitted connection.
; ---------------------------------------------------------------------------
send_503_storage:
    lock inc qword [g_metric_rejected_503]
    push rdi
    call red_count_5xx
    pop  rdi
    mov  esi, ERRK_UNAVAILABLE
    xor  edx, edx
    jmp  send_error_kind
; ---------------------------------------------------------------------------
; send_503_busy: admission ceiling hit right after accept4 -- the fd was
; never admitted, so no cage slot and no keep-alive bookkeeping.
; ---------------------------------------------------------------------------
send_503_busy:
    lock inc qword [g_metric_rejected_503]
    push rdi
    call red_count_5xx
    pop  rdi
    mov  esi, ERRK_UNAVAILABLE
    jmp  send_error_raw
; ---------------------------------------------------------------------------
; send_400_unadmitted: fd >= MAX_CONNS never owned a cage slot.
; ---------------------------------------------------------------------------
send_400_unadmitted:
    push rdi
    call red_count_4xx
    pop  rdi
    mov  esi, ERRK_BAD_REQUEST
    jmp  send_error_raw
; ---------------------------------------------------------------------------
; send_408 / send_431: watchdog and header-ceiling rejections.
; ---------------------------------------------------------------------------
send_408:
    push rdi
    call red_count_4xx
    pop  rdi
    mov  esi, ERRK_TIMEOUT
    xor  edx, edx
    jmp  send_error_kind
send_431:
    push rdi
    call red_count_4xx
    pop  rdi
    mov  esi, ERRK_HEADERS_LARGE
    xor  edx, edx
    jmp  send_error_kind
