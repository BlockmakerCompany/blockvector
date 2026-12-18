; ==============================================================================
; FILE: format_compact.asm
; MODULE: send_compacted / send_conflict (admin compaction responses)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: handlers/mutations
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Serializes the Story 3.3 admin answers without heap: a 200 JSON body
;   {"status":"compacted","vectors":N,"reclaimed":R,"lsn":L} with exact
;   Content-Length flushed as ONE sys_writev, and a static 409 Conflict for
;   concurrent compactions. The caller owns fd closure.
;
; INPUTS:     send_compacted : RDI = fd, RSI = vectors, RDX = reclaimed, RCX = lsn
;             send_conflict  : RDI = fd
; OUTPUTS:    RAX = writev result; the caller owns fd closure
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX (fd), R12-R15 (counters)
; STACK:      5 callee pushes keep RSP 16-aligned before every call
; EXTERNS:    u64_to_ascii, send_static
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "http_errors.inc"

extern u64_to_ascii
extern u32_to_ascii
extern send_error_kind

global send_compacted
global send_conflict

section .rodata
frag_open:  db `{"status":"compacted","vectors":`
frag_open_len equ $ - frag_open
frag_recl:  db `,"reclaimed":`
frag_recl_len equ $ - frag_recl
frag_lsn:   db `,"lsn":`
frag_lsn_len equ $ - frag_lsn
frag_end:   db `}`
frag_end_len equ $ - frag_end

hdr_ok:     db "HTTP/1.1 200 OK", 13, 10, "Content-Type: application/json", 13, 10, "Content-Length: "
hdr_ok_len equ $ - hdr_ok
hdr_tail:   db 13, 10, "Connection: close", 13, 10, 13, 10
hdr_tail_len equ $ - hdr_tail

section .bss
alignb 8
cmp_body: resb 256
cmp_hdr:  resb 256
cmp_iov:  resq 4

section .text

; ---------------------------------------------------------------------------
; send_conflict: static 409, then the caller closes the fd.
; ---------------------------------------------------------------------------
send_conflict:
    mov  esi, ERRK_CONFLICT
    xor  edx, edx
    jmp  send_error_kind

; ---------------------------------------------------------------------------
; send_compacted: build the JSON body, then one vectored flush.
; ---------------------------------------------------------------------------
send_compacted:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  ebx, edi                     ; fd
    mov  r12, rsi                     ; vectors
    mov  r13, rdx                     ; reclaimed
    mov  r14, rcx                     ; checkpoint lsn

    lea  rdi, [cmp_body]
    COPY_FRAG frag_open, frag_open_len
    mov  rsi, r12
    call u64_to_ascii
    add  rdi, rax
    COPY_FRAG frag_recl, frag_recl_len
    mov  rsi, r13
    call u64_to_ascii
    add  rdi, rax
    COPY_FRAG frag_lsn, frag_lsn_len
    mov  rsi, r14
    call u64_to_ascii
    add  rdi, rax
    COPY_FRAG frag_end, frag_end_len
    lea  rax, [cmp_body]
    mov  r15, rdi
    sub  r15, rax                     ; JSON body length

    lea  rdi, [cmp_hdr]
    COPY_FRAG hdr_ok, hdr_ok_len
    mov  esi, r15d
    call u32_to_ascii
    add  rdi, rax
    COPY_FRAG hdr_tail, hdr_tail_len

    lea  rax, [cmp_hdr]
    mov  [cmp_iov], rax               ; iovec[0]: headers
    mov  rdx, rdi
    sub  rdx, rax
    mov  [cmp_iov + 8], rdx
    lea  rax, [cmp_body]
    mov  [cmp_iov + 16], rax          ; iovec[1]: JSON body
    mov  [cmp_iov + 24], r15
    mov  edi, ebx
    lea  rsi, [cmp_iov]
    mov  edx, 2
    DO_SYS_WRITEV
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
