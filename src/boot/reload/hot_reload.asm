; ==============================================================================
; FILE: hot_reload.asm
; MODULE: hot_reload_tick (staged runtime.env transaction)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: boot/reload
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.4 zero-downtime configuration reload on reactor 0: open the
;   configured runtime.env, stage up to 4KB in .bss, validate every line into
;   the shadow image and commit atomically. One malformed line discards the
;   whole shadow, so the live configuration never becomes a half-applied mix.
;
; INPUTS:
;   hot_reload_tick : none (reactor 0, outside signal context)
;
; OUTPUTS & FLAGS:
;   Commit or reject is logged to stderr; g_cfg_* change only on success
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 5 pushes + 8 keep calls 16-aligned
;   Externs: next_runtime_line, runtime_apply, runtime_commit,
;            runtime_shadow_init, g_reload_requested
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern next_runtime_line
extern runtime_apply
extern runtime_commit
extern runtime_shadow_init
extern g_reload_requested

extern log_event

global hot_reload_tick
global g_reload_buf
global g_reload_shadow
global g_cfg_file_ptr
global g_cfg_file_len

section .rodata
default_config_file: db DEFAULT_CONFIG_FILE
msg_reload_ok: db "blockvector: hot reload applied (limits, log level, timeouts)", 10
msg_reload_ok_len equ $ - msg_reload_ok
ev_reload: db "reload"
ev_reload_len equ $ - ev_reload
msg_reload_bad: db "blockvector: hot reload rejected (invalid key/value); previous configuration kept", 10
msg_reload_bad_len equ $ - msg_reload_bad

section .data
alignb 8
g_cfg_file_ptr: dq default_config_file
g_cfg_file_len: dq DEFAULT_CONFIG_FILE_LEN

section .bss
alignb 64
g_reload_shadow: resb 64              ; validated transaction image
g_reload_buf:    resb RELOAD_BUF_SIZE

section .text

; ---------------------------------------------------------------------------
; hot_reload_tick: stage -> validate -> commit (or keep everything).
; ---------------------------------------------------------------------------
hot_reload_tick:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 8
    mov  dword [g_reload_requested], 0
    call runtime_shadow_init
    mov  edi, AT_FDCWD
    mov  rsi, [g_cfg_file_ptr]
    mov  edx, O_RDONLY
    xor  r10d, r10d
    DO_SYS_OPENAT
    cmp  rax, SYS_ERR_MIN
    jae  .reject
    mov  ebx, eax
    xor  eax, eax                     ; SYS_read
    mov  edi, ebx
    lea  rsi, [g_reload_buf]
    mov  edx, RELOAD_BUF_SIZE - 1
    syscall
    mov  r12, rax
    mov  edi, ebx
    DO_SYS_CLOSE
    cmp  r12, 0
    jle  .reject
    mov  byte [g_reload_buf + r12], 0  ; NUL sentinel for the line splitter
    lea  r13, [g_reload_buf]           ; cursor
    lea  r14, [g_reload_buf + r12]     ; end
.line:
    mov  rsi, r13
    mov  rdx, r14
    call next_runtime_line
    test rax, rax
    jz   .commit
    mov  r13, rsi                     ; next cursor
    mov  rdi, rax
    mov  rsi, rcx
    call runtime_apply
    test eax, eax
    jnz  .reject
    jmp  .line
.commit:
    call runtime_commit
    mov  edi, STDERR_FD
    lea  rsi, [msg_reload_ok]
    mov  edx, msg_reload_ok_len
    DO_SYS_WRITE
    push rax                         ; align RSP for the structured log call
    mov  edi, LOG_LEVEL_INFO
    lea  rsi, [ev_reload]
    mov  edx, ev_reload_len
    call log_event
    pop  rax
    jmp  .out
.reject:
    mov  edi, STDERR_FD
    lea  rsi, [msg_reload_bad]
    mov  edx, msg_reload_bad_len
    DO_SYS_WRITE
.out:
    add  rsp, 8
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
