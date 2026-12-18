; ==============================================================================
; FILE: boot_env_log.asm
; MODULE: env value parsers (LOG_LEVEL / BENCH_QUERIES)
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Map BLOCKVECTOR_LOG_LEVEL strings to numeric levels (v1.0.0 tolerance:
;   unknown values fall back to INFO) and parse the test-only
;   BLOCKVECTOR_BENCH_QUERIES hook (Story 2.4 scaffolding).
;
; INPUTS:
;   try_parse_* : RDI -> env string start ("BLOCKVEC..." full name)
;
; OUTPUTS & FLAGS:
;   RAX = 1 if this variable was consumed, 0 if the suffix did not match
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R9 (via parse_u64_nul), FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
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
extern cfg_log_level
extern g_bench_queries

global try_parse_log_level
global try_parse_bench

section .rodata
msg_bench_invalid: db "blockvector: fatal: BLOCKVECTOR_BENCH_QUERIES must be numeric in 1..1000000", 10
msg_bench_invalid_len equ $ - msg_bench_invalid

section .text

; ---------------------------------------------------------------------------
; try_parse_log_level: exact string match against the v1.0.0 level names.
; DEBUG/TRACE/ERROR are 5 bytes, WARN/INFO are 4 bytes + NUL check each.
; ---------------------------------------------------------------------------
try_parse_log_level:
    mov  rax, "TOR_LOG_"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, [rdi+16]                ; "LEVEL=" (6 bytes) + 2 beyond
    shl  rax, 16
    shr  rax, 16
    mov  rcx, "LEVEL="
    cmp  rax, rcx
    jne  .no
    lea  rsi, [rdi+22]
    cmp  dword [rsi], "DEBU"
    jne  .chk_trace
    cmp  byte [rsi+4], 'G'
    jne  .default
    cmp  byte [rsi+5], 0
    jne  .default
    mov  dword [cfg_log_level], LOG_LEVEL_DEBUG
    jmp  .matched
.chk_trace:
    cmp  dword [rsi], "TRAC"
    jne  .chk_error
    cmp  byte [rsi+4], 'E'
    jne  .default
    cmp  byte [rsi+5], 0
    jne  .default
    mov  dword [cfg_log_level], LOG_LEVEL_DEBUG   ; TRACE == verbose DEBUG (v1)
    jmp  .matched
.chk_error:
    cmp  dword [rsi], "ERRO"
    jne  .chk_warn
    cmp  byte [rsi+4], 'R'
    jne  .default
    cmp  byte [rsi+5], 0
    jne  .default
    mov  dword [cfg_log_level], LOG_LEVEL_ERROR
    jmp  .matched
.chk_warn:
    cmp  dword [rsi], "WARN"
    jne  .chk_info
    cmp  byte [rsi+4], 0
    jne  .default
    mov  dword [cfg_log_level], LOG_LEVEL_WARN
    jmp  .matched
.chk_info:
    cmp  dword [rsi], "INFO"
    jne  .default
    cmp  byte [rsi+4], 0
    jne  .default
    mov  dword [cfg_log_level], LOG_LEVEL_INFO
    jmp  .matched
.default:
    mov  dword [cfg_log_level], LOG_LEVEL_INFO
.matched:
    mov  eax, 1
    ret
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_bench: "BLOCKVEC" + "TOR_BENC" + "H_QUERIE" + 'S' + '='.
; Test scaffolding: N boot-time parallel scans until Story 2.6 HTTP dispatch.
; ---------------------------------------------------------------------------
try_parse_bench:
    mov  rax, "TOR_BENC"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, [rdi+16]                ; "H_QUERIE" (8 bytes) exactly
    mov  rcx, "H_QUERIE"
    cmp  rax, rcx
    jne  .no
    cmp  byte [rdi+24], 'S'
    jne  .no
    cmp  byte [rdi+25], '='
    jne  .no
    lea  rsi, [rdi+26]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    test rax, rax
    jz   .fatal
    cmp  rax, 1000000
    ja   .fatal
    mov  [g_bench_queries], eax
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_bench_invalid
    mov  esi, msg_bench_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret
