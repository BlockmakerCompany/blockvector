; ==============================================================================
; FILE: boot_env_value.asm
; MODULE: cfg storage / boot_fatal / parse_u64_nul
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Owns the Twelve-Factor cfg_* slot storage (self-contained object for
;   callers like the FSM test), plus the boot fault exit and the strict
;   decimal parser.
;
; INPUTS:
;   boot_fatal    : RDI = .rodata message ptr, RSI = length, RDX = exit code
;   parse_u64_nul : RSI -> NUL-terminated digit string
;
; OUTPUTS & FLAGS:
;   boot_fatal    : never returns (process terminates)
;   parse_u64_nul : RAX = value, RDX = 0 ok / 1 invalid (empty, non-digit,
;                   trailing garbage)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   boot_fatal    : RAX, R8 (via syscalls)
;   parse_u64_nul : RAX, RCX, RDX, RSI (advanced), R9
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no external calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

global boot_fatal
global parse_u64_nul
global cfg_port, cfg_port_net
global cfg_dimensions
global cfg_filename_ptr, cfg_filename_len
global cfg_log_level
global g_bench_queries

section .rodata
str_default_filename: db DEFAULT_FILENAME, 0

section .data
alignb 8
cfg_port:           dw DEFAULT_PORT              ; host byte order
cfg_port_net:       dw DEFAULT_PORT_NET          ; htons(default); env overrides
alignb 8
cfg_dimensions:     dq DEFAULT_DIMENSIONS
cfg_filename_ptr:   dq str_default_filename
cfg_filename_len:   dq DEFAULT_FILENAME_LEN
cfg_log_level:      dd DEFAULT_LOG_LEVEL
g_bench_queries:    dd 0                         ; bench hook (0 = off)


section .text

global boot_fatal

; ---------------------------------------------------------------------------
; boot_fatal: write the fault message to STDERR and terminate the process.
; Exit code arrives in RDX so each boot stage can signal its own failure class.
; ---------------------------------------------------------------------------
boot_fatal:
    mov  r8d, edx                     ; keep exit code across sys_write
    mov  edx, esi                     ; sys_write: RDX = length
    mov  esi, edi                     ; sys_write: RSI = buffer
    mov  edi, STDERR_FD               ; sys_write: RDI = stderr
    DO_SYS_WRITE
    mov  edi, r8d
    DO_SYS_EXIT_GROUP
.fallthrough_safe:                    ; defensive: unreachable after exit
    jmp  boot_fatal

global parse_u64_nul

; ---------------------------------------------------------------------------
; parse_u64_nul: strict decimal parse. Digits must run to the NUL exactly;
; overflow and zero-length inputs are rejected so env values never wrap.
; ---------------------------------------------------------------------------
parse_u64_nul:
    xor  eax, eax                     ; value = 0
    xor  ecx, ecx                     ; digit count = 0
.digit:
    movzx edx, byte [rsi]
    sub   edx, '0'
    cmp   edx, 9
    ja    .end                         ; non-digit reached
    mov   r9, 1844674407370955161      ; floor((2^64-1)/10): overflow guard
    cmp   rax, r9
    ja    .invalid
    lea   rax, [rax + rax*4]           ; value * 5
    add   rax, rax                     ; value * 10
    add   rax, rdx                     ; + digit
    inc   rsi
    inc   rcx
    jmp   .digit
.end:
    test  rcx, rcx                     ; at least one digit required
    jz    .invalid
    cmp   byte [rsi], 0                ; digits must terminate at the NUL
    jne   .invalid
    xor   edx, edx
    ret
.invalid:
    mov  edx, 1
    xor  eax, eax
    ret
