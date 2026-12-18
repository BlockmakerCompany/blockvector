; ==============================================================================
; FILE: boot_env_backpressure.asm
; MODULE: try_parse_max_conns / max_inflight / min_free_bytes
; MODULE TYPE: Pure | SUBSYSTEM: boot/ops
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Twelve-Factor parsers for the Story 4.1 admission matrix. Each gate
;   matches its full BLOCKVECTOR_* name after the shared BLOCKVEC prefix and
;   validates the value inside hard safety bounds; a malformed value kills
;   the boot (exit 1) instead of silently degrading the limits.
;
; INPUTS: RDI = full env string ("BLOCKVECTOR_...")
; OUTPUTS: RAX = 1 consumed / 0 suffix mismatch; fills g_cfg_*
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: one push keeps RSP 16-aligned before boot_fatal
; EXTERNS: parse_u64_nul, boot_fatal, g_cfg_max_conns, g_cfg_max_inflight,
;          g_cfg_min_free_bytes
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_nul
extern boot_fatal
extern g_cfg_max_conns
extern g_cfg_max_inflight
extern g_cfg_min_free_bytes

global try_parse_max_conns
global try_parse_max_inflight
global try_parse_min_free_bytes

section .rodata
msg_max_conns: db "blockvector: fatal: BLOCKVECTOR_MAX_CONNS must be numeric in 1..256", 10
msg_max_conns_len equ $ - msg_max_conns
msg_max_inflight: db "blockvector: fatal: BLOCKVECTOR_MAX_INFLIGHT must be numeric in 1..4096", 10
msg_max_inflight_len equ $ - msg_max_inflight
msg_min_free: db "blockvector: fatal: BLOCKVECTOR_MIN_FREE_BYTES must be numeric", 10
msg_min_free_len equ $ - msg_min_free

section .text

; ---------------------------------------------------------------------------
; try_parse_max_conns: "TOR_MAX_" + "CONNS=" (16-byte gate).
; ---------------------------------------------------------------------------
try_parse_max_conns:
    mov  rax, "TOR_MAX_"
    cmp  [rdi + 8], rax
    jne  .no
    mov  rax, [rdi + 16]
    shl  rax, 16                      ; keep the 6 bytes of "CONNS="
    shr  rax, 16
    mov  rcx, "CONNS="
    cmp  rax, rcx
    jne  .no
    push rbx                          ; entry 8 + 8 = 16: aligned for calls
    lea  rsi, [rdi + 22]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    test rax, rax
    jz   .fatal
    cmp  rax, MAX_CONNS
    ja   .fatal
    mov  [g_cfg_max_conns], eax
    mov  eax, 1
    pop  rbx
    ret
.fatal:
    mov  edi, msg_max_conns
    mov  esi, msg_max_conns_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_max_inflight: "TOR_MAX_" + "INFLIGH" + "T=".
; ---------------------------------------------------------------------------
try_parse_max_inflight:
    mov  rax, "TOR_MAX_"
    cmp  [rdi + 8], rax
    jne  .no
    mov  rax, [rdi + 16]
    shl  rax, 8                       ; keep the 7 bytes of "INFLIGH"
    shr  rax, 8
    mov  rcx, "INFLIGH"
    cmp  rax, rcx
    jne  .no
    cmp  word [rdi + 23], "T="
    jne  .no
    push rbx
    lea  rsi, [rdi + 25]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    test rax, rax
    jz   .fatal
    cmp  rax, INFLIGHT_CEILING
    ja   .fatal
    mov  [g_cfg_max_inflight], eax
    mov  eax, 1
    pop  rbx
    ret
.fatal:
    mov  edi, msg_max_inflight
    mov  esi, msg_max_inflight_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_min_free_bytes: "TOR_MIN_" + "FREE_BYT" + "ES=".
; ---------------------------------------------------------------------------
try_parse_min_free_bytes:
    mov  rax, "TOR_MIN_"
    cmp  [rdi + 8], rax
    jne  .no
    mov  rax, [rdi + 16]
    mov  rcx, "FREE_BYT"
    cmp  rax, rcx
    jne  .no
    mov  eax, [rdi + 24]
    and  eax, 0xFFFFFF                 ; keep the 3 bytes of "ES="
    cmp  eax, "ES="
    jne  .no
    push rbx
    lea  rsi, [rdi + 27]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    mov  [g_cfg_min_free_bytes], rax
    mov  eax, 1
    pop  rbx
    ret
.fatal:
    mov  edi, msg_min_free
    mov  esi, msg_min_free_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret
