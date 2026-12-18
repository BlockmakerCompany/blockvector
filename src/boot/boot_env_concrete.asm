; ==============================================================================
; FILE: boot_env_concrete.asm
; MODULE: try_parse_concrete_shm / try_parse_concrete_port
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Parsers for the two unprefixed Concrete variables shared with the
;   co-located concrete 2.0.0 agent: CONCRETE_SHM (slab path, stored as the
;   envp pointer) and CONCRETE_PORT (base port 1..65534; the wake-up
;   datagram targets PORT+1). Dispatched from parse_boot_env's non-
;   BLOCKVECTOR branch. Malformed values abort the boot with exit code 1.
;
; INPUTS:
;   try_parse_* : RDI -> env string start ("CONCRETE_..." full name)
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 no match; fills g_concrete_shm_ptr (qword) and
;   g_concrete_port (dd, host order)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8, R9 (via parse_u64_nul), FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R10-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required
;   Externs: parse_u64_nul, boot_fatal (boot_env_value.asm)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_nul
extern boot_fatal

global try_parse_concrete_shm
global try_parse_concrete_port
global g_concrete_shm_ptr
global g_concrete_port

section .rodata
shm_default: db CONCRETE_SHM_DEFAULT, 0
msg_port_invalid: db "blockvector: fatal: CONCRETE_PORT must be numeric in 1..65534", 10
msg_port_invalid_len equ $ - msg_port_invalid

section .data
alignb 8
g_concrete_shm_ptr: dq shm_default
g_concrete_port:    dd CONCRETE_PORT_DEFAULT

section .text

; ---------------------------------------------------------------------------
; try_parse_concrete_shm: "CONCRETE_SHM=" -> NUL-terminated path pointer.
; ---------------------------------------------------------------------------
try_parse_concrete_shm:
    cmp  dword [rdi+8], "_SHM"
    jne  .no
    cmp  byte [rdi+12], '='
    jne  .no
    lea  rax, [rdi+13]                 ; value start (envp lives forever)
    mov  [g_concrete_shm_ptr], rax
    mov  eax, 1
    ret
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_concrete_port: "CONCRETE_PORT=" -> 1..65534 (wake-up PORT+1).
; ---------------------------------------------------------------------------
try_parse_concrete_port:
    cmp  dword [rdi+8], "_POR"
    jne  .no
    cmp  byte [rdi+12], 'T'
    jne  .no
    cmp  byte [rdi+13], '='
    jne  .no
    lea  rsi, [rdi+14]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    test rax, rax
    jz   .fatal
    cmp  rax, CONCRETE_PORT_MAX
    ja   .fatal
    mov  [g_concrete_port], eax
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_port_invalid
    mov  esi, msg_port_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret
