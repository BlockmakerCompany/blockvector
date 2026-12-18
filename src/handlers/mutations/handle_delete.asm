; ==============================================================================
; FILE: handle_delete.asm
; MODULE: handle_delete (DELETE /v1/vectors/{id} endpoint)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: handlers/mutations
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.1 live delete: parse the uint64 id from the request line
;   (route_api already matched "DELETE /v1/vectors/"), persist the OP_DELETE
;   frame, tombstone the slot and drop the index entry. Absent ids answer
;   404; read-only deployments answer 503; malformed ids answer 400.
;
; INPUTS:
;   RDI = request start, RSI = total request length, R8D = client fd
;
; OUTPUTS & FLAGS:
;   None; responds 200/400/404/503 and closes the fd
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (fd), R12 (id), R13 (request start)
;
; STACK & DEPENDENCIES:
;   Alignment: 3 callee pushes keep RSP 16-aligned before every call
;   Externs: parse_u64_span, store_delete, send_deleted, send_400, send_404,
;            send_store_unavailable, cfg_max_vectors
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_span
extern store_delete
extern send_deleted
extern send_400
extern send_404
extern send_store_unavailable
extern conn_release
extern cfg_max_vectors
extern compute_vector_shard
extern g_cfg_shard_count
extern g_cfg_shard_id
extern send_misdirected

global handle_delete

%define DELETE_PATH_LEN 19                ; len("DELETE /v1/vectors/")

section .text

; ---------------------------------------------------------------------------
; handle_delete: id digits start exactly after "/v1/vectors/".
; ---------------------------------------------------------------------------
handle_delete:
    push rbx
    push r12
    push r13
    mov  ebx, r8d                     ; fd
    cmp  dword [cfg_max_vectors], 0
    je   .unavailable
    mov  r13, rdi                     ; request start
    lea  rsi, [rdi + rsi]             ; request end
    add  rdi, DELETE_PATH_LEN
    call parse_u64_span               ; RAX = id, EDX = 1 ok
    test edx, edx
    jz   .bad
    movzx ecx, byte [rdi]             ; id must end at SP or CR of the line
    cmp  cl, ' '
    je   .delim_ok
    cmp  cl, 13
    jne  .bad
.delim_ok:
    mov  r12, rax
    cmp  dword [g_cfg_shard_count], 1  ; Story 7.1: shared-nothing guard
    jbe  .owner_ok
    mov  rdi, r12
    call compute_vector_shard
    cmp  eax, [g_cfg_shard_id]
    je   .owner_ok
    mov  edi, ebx
    mov  esi, eax
    call send_misdirected             ; 421 + X-Owner-Shard, WAL untouched
    jmp  .out
.owner_ok:
    mov  rdi, r12
    call store_delete
    cmp  rax, 0
    jle  .store_err
    mov  edi, ebx
    mov  rsi, r12
    mov  rdx, rax
    call send_deleted                 ; 200 OK + id + SeqLSN
    jmp  .close
.store_err:
    cmp  rax, -1
    jne  .unavailable
    mov  edi, ebx
    call send_404                     ; static 404 + close
    jmp  .out
.bad:
    mov  edi, ebx
    call send_400
    jmp  .out
.unavailable:
    mov  edi, ebx
    call send_store_unavailable
    jmp  .out
.close:
    mov  edi, ebx
    call conn_release
.out:
    pop  r13
    pop  r12
    pop  rbx
    ret
