; ==============================================================================
; FILE: http_error.asm
; MODULE: send_error_kind / send_error_raw (uniform JSON error envelopes)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: net/semantics
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE: Story 6.1 single error writer: every 4xx/5xx answers
;   {"error":{"code","message","trace_id"}} with exact Content-Length, optional
;   Allow / Retry-After / X-Owner-Shard headers and the right connection fate
;   (fatal -> close, recoverable -> keep-alive hand-off).
; INPUTS: send_error_kind : RDI = fd, ESI = error kind, EDX = Allow mask;
;         send_error_raw  : RDI = fd, ESI = error kind (never-admitted socket)
; OUTPUTS & FLAGS: None; closes or hands the fd back to the keep-alive path
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK & DEPENDENCIES: 5 pushes + 512-byte frame keep calls 16-aligned;
;   Externs: send_static, conn_keepalive, conn_finish, conn_release,
;   u32_to_ascii, http_build_error_body, g_error_owner_shard
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "http_errors.inc"
extern send_static
extern conn_keepalive
extern conn_finish
extern conn_release
extern u32_to_ascii
extern http_build_error_body
extern http_append_allow
extern log_emit_event
extern g_error_owner_shard
global send_error_kind
global send_error_raw
section .rodata
%include "http_error_strings.inc"
section .text
; ---------------------------------------------------------------------------
; send_error_kind: admitted socket; EDX carries the Allow mask.
; send_error_raw:  never-admitted socket (no cage slot, no conn_meta).
; ---------------------------------------------------------------------------
send_error_kind:
    jmp  send_error_common
send_error_raw:
    mov  edx, ER_RAW
send_error_common:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 512
    mov  ebx, edi                    ; fd
    mov  r12d, edx                   ; Allow mask + raw bit
    mov  eax, esi                    ; error kind
    imul rax, rax, E_SIZE
    lea  r15, [err_table]
    add  r15, rax
    lea  rdi, [rsp + 256]             ; JSON body staging area
    call http_build_error_body       ; RAX = exact body length
    mov  r13, rax

    mov  rdi, rsp                    ; header cursor
    mov  rsi, [r15 + E_STATUS]
    mov  ecx, [r15 + E_STATUS_LEN]
    rep  movsb
    COPY_FRAG ct_hdr, ct_hdr_len
    mov  esi, r12d
    and  esi, ~ER_RAW
    jz   .no_allow
    mov  eax, esi
    COPY_FRAG allow_pre, allow_pre_len
    mov  esi, eax
    call http_append_allow
    mov  word [rdi], 0x0A0D
    add  rdi, 2
.no_allow:
    test byte [r15 + E_FLAGS], EF_RETRY
    jz   .no_retry
    COPY_FRAG retry_hdr, retry_hdr_len
.no_retry:
    test byte [r15 + E_FLAGS], EF_SHARD
    jz   .no_shard
    COPY_FRAG shard_pre, shard_pre_len
    mov  esi, [g_error_owner_shard]
    call u32_to_ascii
    add  rdi, rax
    mov  word [rdi], 0x0A0D
    add  rdi, 2
.no_shard:
    test r12b, ER_RAW
    jnz  .close_hdr
    test byte [r15 + E_FLAGS], EF_KEEP
    jz   .close_hdr
    mov  r14, rdi                    ; cursor survives conn_keepalive
    mov  edi, ebx
    call conn_keepalive
    mov  rdi, r14
    test eax, eax
    jz   .close_hdr
    COPY_FRAG conn_ka, conn_ka_len
    jmp  .conn_done
.close_hdr:
    COPY_FRAG conn_cl, conn_cl_len
.conn_done:
    COPY_FRAG cl_pre, cl_pre_len
    mov  esi, r13d
    call u32_to_ascii
    add  rdi, rax
    COPY_FRAG hdr_end, hdr_end_len
    lea  rsi, [rsp + 256]             ; append the staged JSON body
    mov  ecx, r13d
    rep  movsb
    mov  rdx, rdi
    sub  rdx, rsp
    mov  edi, ebx
    mov  rsi, rsp
    call send_static
    mov  edi, LOG_LEVEL_WARN         ; Story 5.4 error record
    lea  rsi, [ev_http_error]
    mov  edx, ev_http_error_len
    mov  ecx, ebx
    call log_emit_event
    test r12b, ER_RAW
    jnz  .raw_close
    test byte [r15 + E_FLAGS], EF_KEEP
    jz   .release
    mov  edi, ebx
    call conn_finish
    jmp  .out
.release:
    mov  edi, ebx
    call conn_release
    jmp  .out
.raw_close:
    mov  edi, ebx
    DO_SYS_CLOSE
.out:
    add  rsp, 512
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
