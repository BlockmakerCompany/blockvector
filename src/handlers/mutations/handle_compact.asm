; ==============================================================================
; FILE: handle_compact.asm
; MODULE: handle_compact (POST /v1/admin/compact endpoint)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: handlers/mutations
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.3 admin surface: run an online compaction + hot snapshot and
;   answer 200 with the resulting counters. A compaction already owning the
;   store answers 409 Conflict; read-only deployments or a failed header
;   commit answer 503. The fd is always closed (Connection: close).
;
; INPUTS:     R8D = client fd
; OUTPUTS:    None; responds 200/409/503 and closes the fd
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX (fd)
; STACK:      one push keeps RSP 16-aligned before every call
; EXTERNS:    do_compact, send_compacted, send_conflict, send_store_unavailable
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern do_compact
extern send_compacted
extern send_conflict
extern send_store_unavailable
extern g_compact_vectors
extern g_compact_reclaimed
extern g_compact_lsn
extern conn_release

global handle_compact

section .text

; ---------------------------------------------------------------------------
; handle_compact: status from do_compact picks the exact response class.
; ---------------------------------------------------------------------------
handle_compact:
    push rbx
    mov  ebx, r8d                     ; fd
    call do_compact
    cmp  rax, COMPACT_OK
    jne  .not_ok
    mov  edi, ebx
    mov  rsi, [g_compact_vectors]
    mov  rdx, [g_compact_reclaimed]
    mov  rcx, [g_compact_lsn]
    call send_compacted               ; 200 + counters
    jmp  .close
.not_ok:
    cmp  rax, COMPACT_BUSY
    je   .conflict
    mov  edi, ebx                     ; read-only or header commit fault
    call send_store_unavailable
    jmp  .out
.conflict:
    mov  edi, ebx
    call send_conflict                ; 409 owns the fd fate (keep-alive aware)
    jmp  .out
.close:
    mov  edi, ebx
    call conn_release
.out:
    pop  rbx
    ret
