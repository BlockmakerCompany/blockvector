; ==============================================================================
; FILE: pubsub_frame.asm
; MODULE: pub_build_frame (La Roca PubSub 2.0.0 publish envelope)
; MODULE TYPE: Pure
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Wrap the telemetry JSON body in a complete HTTP/1.1 publish request for
;   La Roca Micro-PubSub 2.0.0 (`POST /pub/{topic}`): request line, Host,
;   exact Content-Length and Connection: close, then the body. The broker
;   locates the body after the first CRLFCRLF and stores it in a Slot v2
;   record, so the header must be contiguous with the payload.
;
; INPUTS:
;   RDI = destination buffer (>= PUBSUB_FRAME_CAP), RSI = JSON body,
;   RDX = JSON length; reads g_pubsub_topic / g_pubsub_topic_len
;
; OUTPUTS & FLAGS:
;   RAX = total frame length; FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RCX, RDX, RSI, RDI, R8-R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (base), R12 (body), R13 (body len), RBP, R14, R15
;
; STACK & DEPENDENCIES:
;   Alignment: 3 callee pushes + call keep RSP 16-aligned
;   Externs: u64_to_ascii (util/itoa_fast.asm)
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern u64_to_ascii
extern g_pubsub_topic
extern g_pubsub_topic_len

global pub_build_frame

section .rodata
frag_pub_pre:  db "POST /pub/"
frag_pub_pre_len equ $ - frag_pub_pre
frag_hdr:      db " HTTP/1.1", 13, 10, "Host: blockvector", 13, 10, "Content-Length: "
frag_hdr_len equ $ - frag_hdr
frag_hdr_tail: db 13, 10, "Connection: close", 13, 10, 13, 10
frag_hdr_tail_len equ $ - frag_hdr_tail

%macro COPY_FRAG 2
    lea  rsi, [%1]
    mov  ecx, %2
    rep  movsb
%endmacro

section .text

; ---------------------------------------------------------------------------
; pub_build_frame: req-line + headers + JSON, one contiguous buffer.
; ---------------------------------------------------------------------------
pub_build_frame:
    push rbx
    push r12
    push r13
    mov  rbx, rdi                     ; frame base
    mov  r12, rsi                     ; JSON body
    mov  r13, rdx                     ; JSON length
    COPY_FRAG frag_pub_pre, frag_pub_pre_len
    mov  rsi, g_pubsub_topic
    mov  ecx, [g_pubsub_topic_len]
    rep  movsb
    COPY_FRAG frag_hdr, frag_hdr_len
    mov  rsi, r13
    call u64_to_ascii                 ; Content-Length digits
    add  rdi, rax
    COPY_FRAG frag_hdr_tail, frag_hdr_tail_len
    mov  rsi, r12
    mov  rcx, r13
    rep  movsb                        ; JSON body right after CRLFCRLF
    mov  rax, rdi
    sub  rax, rbx                    ; total frame length
    pop  r13
    pop  r12
    pop  rbx
    ret
