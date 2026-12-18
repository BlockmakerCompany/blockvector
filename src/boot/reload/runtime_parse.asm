; ==============================================================================
; FILE: runtime_parse.asm
; MODULE: next_runtime_line / str_eq
; MODULE TYPE: Pure
; SUBSYSTEM: boot/reload
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Line iterator over the runtime.env staging buffer: skips blank lines and
;   '#' comments, returns each KEY=VALUE line in place (caller mutates it), and
;   the NUL-terminated string compare used for key/enum matching. No syscalls,
;   so the whole reload grammar is unit-testable against crafted buffers.
;
; INPUTS:
;   next_runtime_line : RSI = cursor, RDX = buffer end (exclusive)
;   str_eq            : RDI = a, RSI = b (both NUL-terminated)
;
; OUTPUTS & FLAGS:
;   next_runtime_line : RAX = line ptr (0 at end), RCX = line length,
;                       RSI = next cursor
;   str_eq            : EAX = 1 equal / 0 different
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, R8, RSI (advanced), RDI (str_eq)
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R9-R15, RDX (end pointer kept intact)
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

global next_runtime_line
global str_eq

section .text

; ---------------------------------------------------------------------------
; next_runtime_line: RSI walks the buffer; RDX is the fixed end.
; ---------------------------------------------------------------------------
next_runtime_line:
.next:
    cmp  rsi, rdx
    jae  .end
    movzx eax, byte [rsi]
    cmp  al, 10                      ; '\n'
    je   .advance
    cmp  al, 13                      ; '\r'
    je   .advance
    cmp  al, '#'                     ; comment line
    je   .skip_comment
    mov  r8, rsi                     ; line start
.find_end:
    cmp  r8, rdx
    jae  .have
    cmp  byte [r8], 10
    je   .have
    inc  r8
    jmp  .find_end
.have:
    mov  rcx, r8
    sub  rcx, rsi                    ; line length (without '\n')
    mov  rax, rsi                    ; line pointer
    lea  rsi, [r8 + 1]                ; next cursor
    ret
.skip_comment:
    cmp  rsi, rdx
    jae  .end
    cmp  byte [rsi], 10
    je   .advance
    inc  rsi
    jmp  .skip_comment
.advance:
    inc  rsi
    jmp  .next
.end:
    xor  eax, eax                    ; end of buffer
    ret

; ---------------------------------------------------------------------------
; str_eq: byte compare until both hit NUL.
; ---------------------------------------------------------------------------
str_eq:
.loop:
    mov  al, [rdi]
    cmp  al, [rsi]
    jne  .no
    test al, al
    jz   .yes
    inc  rdi
    inc  rsi
    jmp  .loop
.yes:
    mov  eax, 1
    ret
.no:
    xor  eax, eax
    ret
