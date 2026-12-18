; ==============================================================================
; FILE: format_search.asm
; MODULE: format_search_response (zero-allocation /v1/search serializer)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: handlers
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Append the latency suffix to the body from format_search_body, build the
;   header with exact Content-Length, and flush header + body in ONE
;   sys_writev. Latency: monotonic delta as X.XX hundredths of a ms.
; INPUTS/OUTPUTS:
;   EDI = fd; g_final_* post-merge; g_search_start_ns at request entry ->
;   RAX = 0 sent / -1 socket error (caller closes the fd)
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, R13-R15 | PRESERVED: RBX, RBP, R12
; STACK: not required
; EXTERNS: format_search_body, tx_body_buf, u32_to_ascii, clock_ns_now,
;   red_record_latency, g_search_start_ns, conn_keepalive, emit_trace_header
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern format_search_body
extern tx_body_buf
extern u32_to_ascii
extern red_record_latency
extern clock_ns_now
extern g_search_start_ns
extern conn_keepalive
extern emit_trace_header

global format_search_response

; Magic reciprocals (q = mulhi(n, M) == n/d exactly far past u64 ranges)
M_DIV_10000 equ 0x00068DB8BAC710CC
M_DIV_100   equ 0x28F5C28F5C28F5D

%macro COPY_FRAG 2                              ; %1=label %2=len equ
    lea  rsi, [%1]
    mov  ecx, %2
    rep  movsb                                  ; RSI/RCX clobbered, RDI advances
%endmacro

section .rodata
frag_lat_pre:      db `],"latency_ms":`
frag_lat_pre_len   equ $ - frag_lat_pre
frag_lat_tail:     db `,"message":"Success"}`
frag_lat_tail_len  equ $ - frag_lat_tail
frag_status:       db "HTTP/1.1 200 OK", 13, 10
frag_status_len    equ $ - frag_status
frag_ct_cl:        db "Content-Type: application/json", 13, 10, "Content-Length: "
frag_ct_cl_len     equ $ - frag_ct_cl
frag_hdr_tail:     db 13, 10, "Connection: close", 13, 10, 13, 10
frag_hdr_tail_len  equ $ - frag_hdr_tail
frag_hdr_tail_ka:  db 13, 10, "Connection: keep-alive", 13, 10, 13, 10
frag_hdr_tail_ka_len equ $ - frag_hdr_tail_ka

section .bss
tx_hdr_buf:        resb TX_HDR_BUF_SIZE         ; HTTP header scratchpad
tx_iov:            resq 4                       ; iovec[2]: {base,len},{base,len}

section .text

; format_search_response: latency suffix + header + single vectored flush
; (clock_ns_now / g_search_start_ns live in telemetry/metrics.asm)
format_search_response:
    push rbx
    push r12
    mov  ebx, edi                                ; fd
    lea  rdi, [tx_body_buf]
    call format_search_body                      ; RAX = prefix len, RDI = cursor
    COPY_FRAG frag_lat_pre, frag_lat_pre_len
    mov  r12, rdi                                ; cursor survives clock_ns_now
    call clock_ns_now
    sub  rax, [g_search_start_ns]
    jnc  .have
    xor  eax, eax                                ; clock skew guard
.have:
    push rax                                    ; keep delta for the stamp math
    mov  rdi, rax
    call red_record_latency                     ; RED duration histogram (5.1)
    pop  rax
    mov  r9, M_DIV_10000
    mul  r9                                      ; RDX = hundredths of a ms
    mov  r10, rdx                                ; keep q100 for the fraction
    mov  eax, edx                                ; reload q100 as the operand
    mov  r9, M_DIV_100
    mul  r9                                      ; RDX = whole milliseconds
    mov  r15d, edx
    mov  eax, edx
    imul eax, eax, 100
    sub  r10d, eax                               ; fraction (0..99)
    mov  r13d, r10d                              ; fraction survives itoa calls
    mov  rdi, r12                                ; restore the body cursor
    mov  esi, r15d
    call u32_to_ascii                            ; whole ms digits
    add  rdi, rax
    mov  byte [rdi], '.'
    inc  rdi
    mov  eax, r13d                               ; fraction 0..99
    xor  edx, edx
    mov  ecx, 10
    div  ecx                                     ; EAX = tens, EDX = ones
    add  eax, '0'
    mov  [rdi], al                               ; always two fraction digits
    add  edx, '0'
    mov  [rdi + 1], dl
    add  rdi, 2
    COPY_FRAG frag_lat_tail, frag_lat_tail_len
    lea  rdx, [tx_body_buf]                      ; RDX = buffer base
    sub  rdi, rdx                                ; RDI = body length
    mov  r13d, edi                               ; zero-extends into R13
    lea  rdi, [tx_hdr_buf]
    COPY_FRAG frag_status, frag_status_len
    mov  esi, ebx
    call emit_trace_header                       ; Story 5.3 propagation (advances RDI)
    COPY_FRAG frag_ct_cl, frag_ct_cl_len
    mov  esi, r13d
    call u32_to_ascii                            ; Content-Length digits
    add  rdi, rax
    mov  r12, rdi                                ; cursor survives the probe
    mov  edi, ebx
    call conn_keepalive                          ; bounded keep-alive (4.2)
    mov  rdi, r12
    test eax, eax
    jz   .tail_close
    COPY_FRAG frag_hdr_tail_ka, frag_hdr_tail_ka_len
    jmp  .tail_done
.tail_close:
    COPY_FRAG frag_hdr_tail, frag_hdr_tail_len
.tail_done:
    lea  rax, [tx_hdr_buf]
    mov  qword [tx_iov], rax                     ; iovec[0]: headers
    lea  rdx, [tx_hdr_buf]
    sub  rdi, rdx                                ; RDI = header length
    mov  qword [tx_iov + 8], rdi
    lea  rax, [tx_body_buf]
    mov  qword [tx_iov + 16], rax                ; iovec[1]: JSON body
    mov  qword [tx_iov + 24], r13
    mov  edi, ebx
    lea  rsi, [tx_iov]
    mov  edx, 2
    DO_SYS_WRITEV
    pop  r12
    pop  rbx
    ret
