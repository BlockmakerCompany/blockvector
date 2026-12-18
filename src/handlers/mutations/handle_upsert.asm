; ==============================================================================
; FILE: handle_upsert.asm
; MODULE: handle_upsert (POST /v1/vectors endpoint)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: handlers/mutations
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.1 live upsert on the accepting reactor: strict FSM gate (vector +
;   id + exact dimensionality), fused quantization, durable store_upsert
;   (WAL -> slab -> index), then 201 Created with id + SeqLSN. g_query_i8 and
;   g_upsert_id are shared scratch: the parse section holds g_query_lock and
;   copies the payload to this request's stack before releasing. Malformed
;   bodies never touch wal_buf or the dataset; the 4.1 storage watermark
;   answers 503 while reads keep serving.
;
; INPUTS:  R8D = client fd, RDX = body pointer, RCX = body length
; OUTPUTS: None; responds 201/400/503 and closes the fd
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX (fd), R12 (id), R13 (SeqLSN)
; STACK: 5 pushes + 4096-byte private payload copy keep RSP 16-aligned
; EXTERNS: parse_upsert_vector, store_upsert, send_created, send_400,
;          send_store_unavailable, send_503_storage, storage_admit,
;          conn_release, cfg_max_vectors, g_upsert_id, g_query_i8,
;          g_query_lock, cfg_dimensions
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_upsert_vector
extern store_upsert
extern send_created
extern send_400
extern send_store_unavailable
extern send_503_storage
extern storage_admit
extern conn_release
extern cfg_max_vectors
extern cfg_dimensions
extern g_upsert_id
extern g_query_i8
extern g_query_lock
extern compute_vector_shard
extern g_cfg_shard_count
extern g_cfg_shard_id
extern send_misdirected

global handle_upsert

section .text

; ---------------------------------------------------------------------------
; handle_upsert: parse-gate first; only a grammar-valid body reaches the WAL.
; ---------------------------------------------------------------------------
handle_upsert:
    push rbx
    push r12
    push r13
    push rdx                          ; body pointer survives the calls
    push rcx                          ; body length survives
    sub  rsp, MAX_DIMENSIONS           ; private quantized payload copy
    mov  ebx, r8d                     ; fd
    cmp  dword [cfg_max_vectors], 0   ; read-only snapshot deployment
    je   .unavailable
.acquire:
    lock bts dword [g_query_lock], 0  ; shared scratch: one writer at a time
    jnc  .locked
    pause
    jmp  .acquire
.locked:
    mov  rdi, rdx
    mov  rsi, rcx
    call parse_upsert_vector
    test eax, eax
    jnz  .bad
    mov  r12, [g_upsert_id]           ; consume the shared id
    lea  rsi, [g_query_i8]
    mov  rdi, rsp
    mov  rcx, [cfg_dimensions]
    rep  movsb                        ; copy out, then let others parse
    mov  dword [g_query_lock], 0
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
    call storage_admit               ; Story 4.1 slab/disk watermark
    test eax, eax
    jnz  .watermark
    mov  rdi, rsp
    mov  rsi, r12
    call store_upsert
    mov  r13, rax                    ; assigned SeqLSN
    cmp  r13, 0
    jle  .store_fail
    mov  edi, ebx
    mov  rsi, r12
    mov  rdx, r13
    call send_created
    jmp  .close
.bad:
    mov  dword [g_query_lock], 0
    mov  edi, ebx
    call send_400                    ; static 400 + close
    jmp  .out
.watermark:
    mov  edi, ebx
    call send_503_storage            ; Retry-After 503, keeps reads serving
    jmp  .out
.store_fail:
.unavailable:
    mov  edi, ebx
    call send_store_unavailable      ; static 503 + close
    jmp  .out
.close:
    mov  edi, ebx
    call conn_release
.out:
    add  rsp, MAX_DIMENSIONS
    pop  rcx
    pop  rdx
    pop  r13
    pop  r12
    pop  rbx
    ret
