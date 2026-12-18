; ==============================================================================
; FILE: format_results.asm
; MODULE: format_search_body (Top-K results JSON emitter)
; MODULE TYPE: Pure
; SUBSYSTEM: handlers
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Emit the {"results":[{"index":I,"score":S},...]} prefix of the /v1/search
;   response body into the static tx_body_buf scratchpad (Story 2.7). Reads
;   the descending merged results published by merge_worker_heaps; entries
;   are qwords {score dd, index dd}. Zero heap: register-only cursor, no
;   brk. The latency suffix and HTTP flush live in format_search.asm.
;
; INPUTS:
;   None; g_final_results / g_final_count globals (published post-merge)
;
; OUTPUTS & FLAGS:
;   RAX = bytes written; RDI = cursor just past the last written byte
;   FLAGS: clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R13-R15
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no calls except to the leaf itoa emitters)
;   Externs: u32_to_ascii, i32_to_ascii (src/util/itoa_fast.asm)
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern u32_to_ascii
extern i32_to_ascii
extern g_final_results
extern g_final_count

global format_search_body
global tx_body_buf

%macro COPY_FRAG 2                              ; %1=label %2=len equ
    lea  rsi, [%1]
    mov  ecx, %2
    rep  movsb                                  ; RSI/RCX clobbered, RDI advances
%endmacro

section .rodata
frag_body_open:    db `{"results":[`
frag_body_open_len equ $ - frag_body_open
frag_entry_pre:    db `{"index":`
frag_entry_pre_len equ $ - frag_entry_pre
frag_entry_mid:    db `,"score":`
frag_entry_mid_len equ $ - frag_entry_mid

section .bss
alignb 32
tx_body_buf:       resb TX_BODY_BUF_SIZE        ; Top-K JSON scratchpad

section .text

; ---------------------------------------------------------------------------
; format_search_body: append every merged entry; RAX = cursor advance.
; ---------------------------------------------------------------------------
format_search_body:
    push rbx
    push rbp
    lea  rdi, [tx_body_buf]                      ; RDI = body write cursor
    COPY_FRAG frag_body_open, frag_body_open_len
    mov  ebp, [g_final_count]
    mov  r13d, ebp                               ; remaining entries
    lea  r14, [g_final_results]
.entry:
    test r13d, r13d
    jz   .done
    cmp  r13d, ebp
    je   .first                                  ; first entry: no comma
    mov  byte [rdi], ','
    inc  rdi
.first:
    COPY_FRAG frag_entry_pre, frag_entry_pre_len
    mov  esi, [r14 + 4]                          ; index (dword above score)
    call u32_to_ascii
    add  rdi, rax
    COPY_FRAG frag_entry_mid, frag_entry_mid_len
    mov  esi, [r14]                              ; score (signed int32)
    call i32_to_ascii
    add  rdi, rax
    mov  byte [rdi], '}'
    inc  rdi
    add  r14, ENTRY_SIZE
    dec  r13d
    jmp  .entry
.done:
    lea  rdx, [tx_body_buf]                      ; RDX = buffer base
    sub  rdi, rdx                                ; RDI = bytes written
    mov  eax, edi                                ; RAX = return value
    add  rdi, rdx                                ; restore RDI = write cursor
    pop  rbp
    pop  rbx
    ret
