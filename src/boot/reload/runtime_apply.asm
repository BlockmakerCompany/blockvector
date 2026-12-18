; ==============================================================================
; FILE: runtime_apply.asm
; MODULE: runtime_apply / runtime_commit / runtime_shadow_init
; MODULE TYPE: Orchestration
; SUBSYSTEM: boot/reload
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.4 transactional reload. A KEY=VALUE line is matched against the
;   reload table, range-checked and written to the shadow image only; one bad
;   line makes the caller drop the whole shadow (previous config kept).
;   runtime_commit publishes it with aligned MOVs (atomic under TSO).
;
; INPUTS:
;   runtime_apply : RDI = line pointer, RSI = line length (mutated in place)
;   runtime_commit / runtime_shadow_init : none
;
; OUTPUTS & FLAGS:
;   runtime_apply : EAX = 0 accepted / 1 rejected
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 5 pushes + 8 keep calls 16-aligned
;   Externs: str_eq, parse_u64_nul, runtime_apply_enum, g_reload_shadow
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern str_eq
extern parse_u64_nul
extern runtime_apply_enum
extern g_reload_shadow

global runtime_apply

section .rodata
%include "reload_keys.inc"

section .text

; ---------------------------------------------------------------------------
; runtime_apply: split KEY=VALUE, then match/validate the key.
; ---------------------------------------------------------------------------
runtime_apply:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 8
    mov  r12, rdi                     ; line start
    mov  r13, rsi                     ; line length
    xor  ecx, ecx
.find_eq:
    cmp  rcx, r13
    jae  .reject
    cmp  byte [r12 + rcx], '='
    je   .have_eq
    inc  rcx
    jmp  .find_eq
.have_eq:
    mov  byte [r12 + rcx], 0           ; key NUL-terminated in place
    lea  r14, [r12 + rcx + 1]          ; value start
    lea  r15, [r12 + r13]              ; line end
    cmp  r15, r14
    jbe  .reject                      ; empty value
    mov  byte [r15], 0                ; value NUL-terminated in place
    cmp  byte [r15 - 1], 13            ; tolerate CRLF
    jne  .no_cr
    mov  byte [r15 - 1], 0
.no_cr:
    lea  rbx, [reload_table]
.entry:
    mov  rdi, [rbx + RE_KEY]
    test rdi, rdi
    jz   .reject                      ; unknown key
    mov  rsi, r12
    call str_eq
    test eax, eax
    jnz  .matched
    add  rbx, RELOAD_ENTRY_SIZE
    jmp  .entry
.matched:
    mov  edx, [rbx + RE_KIND]
    cmp  edx, RK_IGNORE
    je   .ok                          ; boot-only key: immutable, ignored
    cmp  edx, RK_LOG
    je   .enum
    cmp  edx, RK_SYNC
    je   .enum
    mov  rsi, r14
    call parse_u64_nul
    test edx, edx
    jnz  .reject
    cmp  rax, [rbx + RE_MIN]
    jb   .reject
    cmp  rax, [rbx + RE_MAX]
    ja   .reject
    mov  ecx, [rbx + RE_OFF]
    cmp  dword [rbx + RE_KIND], RK_U32
    jne  .store64
    lea  rdx, [g_reload_shadow]
    mov  [rdx + rcx], eax
    jmp  .ok
.store64:
    lea  rdx, [g_reload_shadow]
    mov  [rdx + rcx], rax
    jmp  .ok
.enum:
    mov  rdi, r14
    mov  esi, edx                     ; kind
    mov  edx, [rbx + RE_OFF]           ; shadow field
    call runtime_apply_enum
    test eax, eax
    jnz  .reject
.ok:
    xor  eax, eax
    jmp  .out
.reject:
    mov  eax, 1
.out:
    add  rsp, 8
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
