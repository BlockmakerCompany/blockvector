; ==============================================================================
; FILE: http_validate.asm
; MODULE: http_validate_request (RFC 9112 request-line + Host guard)
; MODULE TYPE: Pure
; SUBSYSTEM: net/semantics
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 6.1 strict HTTP/1.1 semantics: the request line must end in
;   "HTTP/1.1" and the header block must carry a case-insensitive Host:
;   header. Pure byte scan, no syscalls, so the matrix is unit-fuzzable.
;
; INPUTS:
;   RDI = request start, RSI = header-end offset (after CRLFCRLF)
;
; OUTPUTS & FLAGS:
;   EAX = HTTP_VALID (0) | HTTP_ERR_NO_HOST (1) | HTTP_ERR_VERSION (2)
;   FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, R9, R10, R11, FLAGS (RCX saved/restored internally)
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15; RDI, RSI, RDX, R8, RCX
;
; STACK & DEPENDENCIES:
;   Alignment: leaf (no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "config.inc"

global http_validate_request

section .text

; ---------------------------------------------------------------------------
; http_validate_request: version at the first CRLF, then one Host: line.
; ---------------------------------------------------------------------------
http_validate_request:
    push rbx
    push r12
    push rcx
    mov  r12d, esi                   ; header block end
    xor  ecx, ecx
.find_crlf:
    lea  eax, [rcx + 2]
    cmp  eax, r12d
    ja   .bad_version
    cmp  word [rdi + rcx], 0x0A0D
    je   .line_end
    inc  ecx
    jmp  .find_crlf
.line_end:
    cmp  ecx, 8                      ; "HTTP/1.1" needs 8 bytes before CRLF
    jb   .bad_version
    mov  rax, [rdi + rcx - 8]
    mov  r9, "HTTP/1.1"
    cmp  rax, r9
    jne  .bad_version
    lea  ebx, [ecx + 2]               ; first header line
.host_line:
    lea  eax, [rbx + 2]
    cmp  eax, r12d
    ja   .no_host
    cmp  word [rdi + rbx], 0x0A0D     ; empty line: headers exhausted
    je   .no_host
    lea  eax, [rbx + 5]
    cmp  eax, r12d
    ja   .no_host
    mov  eax, [rdi + rbx]
    or   eax, 0x20202020             ; case-insensitive "host"
    cmp  eax, "host"
    jne  .next_line
    cmp  byte [rdi + rbx + 4], ':'
    je   .ok
.next_line:
    inc  ebx
.find_line_end:
    lea  eax, [rbx + 2]
    cmp  eax, r12d
    ja   .no_host
    cmp  word [rdi + rbx], 0x0A0D
    je   .advance
    inc  ebx
    jmp  .find_line_end
.advance:
    add  ebx, 2
    jmp  .host_line
.ok:
    xor  eax, eax
    jmp  .out
.no_host:
    mov  eax, HTTP_ERR_NO_HOST
    jmp  .out
.bad_version:
    mov  eax, HTTP_ERR_VERSION
.out:
    pop  rcx
    pop  r12
    pop  rbx
    ret
