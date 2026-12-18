; ==============================================================================
; FILE: http_framing.asm
; MODULE: find_header_end / parse_content_length
; MODULE TYPE: Pure
; SUBSYSTEM: net
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Stateless byte scans over an RX cage slot: locate the "\r\n\r\n" header
;   terminator and extract Content-Length from the canonical header name.
;   No syscalls: fully unit-testable against crafted buffers.
;
; INPUTS:
;   find_header_end      : RDI = buffer, RSI = total received length
;   parse_content_length : RDI = buffer, RSI = header-end offset (inclusive of
;                          the terminator)
;
; OUTPUTS & FLAGS:
;   find_header_end      : RAX = terminator end offset, or -1 when absent
;   parse_content_length : RAX = CL value (0 when header absent),
;                          or -2 when malformed (no digits / bad terminator)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI (advanced), R8, R10 (parse)
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

global find_header_end
global parse_content_length

section .text

; ---------------------------------------------------------------------------
; find_header_end: linear dword scan for "\r\n\r\n" (0x0A0D0A0D). The scan
; starts at 0 every chunk: cage slots are small and chunks are few.
; ---------------------------------------------------------------------------
find_header_end:
    mov  rax, -1                      ; sentinel: terminator not present
    cmp  rsi, 4
    jb   .ret                         ; cannot hold a full terminator yet
    xor  ecx, ecx                     ; scan offset i
    mov  r8d, esi
    sub  r8d, 4                       ; last candidate position (inclusive)
.scan:
    cmp  ecx, r8d
    ja   .ret                         ; not found
    cmp  dword [rdi + rcx], HDR_TERM
    je   .found
    inc  ecx
    jmp  .scan
.found:
    lea  rax, [rcx + 4]               ; body starts here
.ret:
    ret

; ---------------------------------------------------------------------------
; parse_content_length: find canonical "Content-Length:" then strict decimal
; digits (spaces/tabs allowed after the colon, terminated by CR or space).
; ---------------------------------------------------------------------------
parse_content_length:
    test rsi, rsi
    jz   .absent
    mov  r8d, esi
    sub  r8d, 15                      ; last "Content-Length:" start position
    jl   .absent                      ; header block too small
    xor  ecx, ecx                     ; candidate offset
.scan:
    cmp  ecx, r8d
    ja   .absent
    mov  rax, [rdi + rcx]             ; 8-byte mask "Content-"
    mov  rdx, "Content-"
    cmp  rax, rdx
    jne  .next
    mov  rax, [rdi + rcx + 8]         ; 7-byte mask "Length:" + 1 beyond
    shl  rax, 8                       ; keep only the low 7 bytes
    shr  rax, 8
    mov  rdx, "Length:"
    cmp  rax, rdx
    je   .found_cl
.next:
    inc  ecx
    jmp  .scan
.found_cl:
    lea  rsi, [rdi + rcx + 15]        ; value digits (maybe after spaces)
.sp:
    movzx eax, byte [rsi]
    cmp  al, ' '
    je   .adv
    cmp  al, 9                        ; tab
    je   .adv
    jmp  .digits
.adv:
    inc  rsi
    jmp  .sp
.digits:
    xor  eax, eax                     ; accumulated value
    xor  r10d, r10d                   ; digit count
.d:
    movzx edx, byte [rsi]
    sub  edx, '0'
    cmp  edx, 9
    ja   .d_end
    cmp  rax, 999999                  ; CL is cage-bounded anyway: cap sanity
    ja   .bad
    lea  rax, [rax + rax*4]           ; value * 5
    add  rax, rax                     ; value * 10
    add  rax, rdx                     ; + digit
    inc  rsi
    inc  r10d
    jmp  .d
.d_end:
    test r10d, r10d
    jz   .bad                         ; zero digits: malformed header
    cmp  byte [rsi], 13               ; CR terminator
    je   .ok
    cmp  byte [rsi], ' '              ; space terminator tolerated
    je   .ok
.bad:
    mov  rax, -2
    ret
.ok:
    ret
.absent:
    xor  eax, eax                     ; no CL header: body framing = 0
    ret
