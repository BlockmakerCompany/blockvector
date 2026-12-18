; ==============================================================================
; FILE: format_mutation.asm
; MODULE: send_created / send_deleted / send_store_unavailable
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: handlers/mutations
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.1 mutation response serializer. Builds the exact JSON bodies
;   ({"id":I,"lsn":L,"status":"persisted"} / "deleted") in static .bss with
;   register-only u64 emitters, derives the exact Content-Length, and flushes
;   headers + body with ONE sys_writev. The caller owns fd closure.
;
; INPUTS:
;   send_created / send_deleted : RDI = fd, RSI = id, RDX = SeqLSN
;
; OUTPUTS & FLAGS:
;   RAX = writev result; the caller owns fd closure
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, R13, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (fd), R12 (id), R14 (kind), R15 (body length)
;
; STACK & DEPENDENCIES:
;   Alignment: 5 callee pushes keep RSP 16-aligned before every call
;   Externs: u64_to_ascii, u32_to_ascii
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern u64_to_ascii
extern u32_to_ascii

global send_created
global send_deleted

%macro COPY_FRAG 2
    lea  rsi, [%1]
    mov  ecx, %2
    rep  movsb
%endmacro

section .rodata
frag_body_open:  db `{"id":`
frag_body_open_len equ $ - frag_body_open
frag_lsn:        db `,"lsn":`
frag_lsn_len     equ $ - frag_lsn
frag_persisted:  db `,"status":"persisted"}`
frag_persisted_len equ $ - frag_persisted
frag_deleted:    db `,"status":"deleted"}`
frag_deleted_len equ $ - frag_deleted

hdr_created: db "HTTP/1.1 201 Created", 13, 10, "Content-Type: application/json", 13, 10, "Content-Length: "
hdr_created_len equ $ - hdr_created
hdr_ok:      db "HTTP/1.1 200 OK", 13, 10, "Content-Type: application/json", 13, 10, "Content-Length: "
hdr_ok_len   equ $ - hdr_ok
hdr_tail:    db 13, 10, "Connection: close", 13, 10, 13, 10
hdr_tail_len equ $ - hdr_tail

section .bss
alignb 8
mut_body:  resb 256
mut_hdr:   resb 256
mut_iov:   resq 4

section .text

; ---------------------------------------------------------------------------
; send_created / send_deleted: kind 0 = 201 persisted, kind 1 = 200 deleted.
; ---------------------------------------------------------------------------
send_created:
    xor  ecx, ecx
    jmp  send_mutation
send_deleted:
    mov  ecx, 1
send_mutation:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  ebx, edi                     ; fd
    mov  r12, rsi                     ; id
    mov  r13, rdx                     ; SeqLSN
    mov  r14d, ecx                    ; response kind

    lea  rdi, [mut_body]
    COPY_FRAG frag_body_open, frag_body_open_len
    mov  rsi, r12
    call u64_to_ascii
    add  rdi, rax
    COPY_FRAG frag_lsn, frag_lsn_len
    mov  rsi, r13
    call u64_to_ascii
    add  rdi, rax
    cmp  r14d, 0
    jne  .deleted
    COPY_FRAG frag_persisted, frag_persisted_len
    jmp  .body_done
.deleted:
    COPY_FRAG frag_deleted, frag_deleted_len
.body_done:
    lea  rax, [mut_body]
    mov  r15, rdi
    sub  r15, rax                     ; JSON body length

    lea  rdi, [mut_hdr]
    cmp  r14d, 0
    jne  .hdr_ok
    COPY_FRAG hdr_created, hdr_created_len
    jmp  .hdr_len
.hdr_ok:
    COPY_FRAG hdr_ok, hdr_ok_len
.hdr_len:
    mov  esi, r15d
    call u32_to_ascii
    add  rdi, rax
    COPY_FRAG hdr_tail, hdr_tail_len

    lea  rax, [mut_hdr]
    mov  [mut_iov], rax               ; iovec[0]: headers
    mov  rdx, rdi
    sub  rdx, rax
    mov  [mut_iov + 8], rdx
    lea  rax, [mut_body]
    mov  [mut_iov + 16], rax          ; iovec[1]: JSON body
    mov  [mut_iov + 24], r15
    mov  edi, ebx
    lea  rsi, [mut_iov]
    mov  edx, 2
    DO_SYS_WRITEV
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
