; ==============================================================================
; FILE: backpressure.asm
; MODULE: conn_admit / conn_release / inflight_acquire / storage_admit
; MODULE TYPE: Syscall-IO | SUBSYSTEM: net
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Three-tier admission matrix (Story 4.1): a cache-line-aligned connection
;   counter caps accepted sockets, an in-flight counter caps concurrent SIMD
;   scans, and a storage watermark rejects writes when the slab is full or
;   the filesystem is low on free space. Every decision is a LOCK-atomic
;   claim, never a blocking wait.
;
; INPUTS: conn_admit/inflight_acquire/storage_admit: none; conn_release: EDI=fd
; OUTPUTS: conn_admit/inflight_acquire/storage_admit -> EAX = 0 admit / 1 reject
; CLOBBERS: RAX, RCX, R11 (syscall), FLAGS
; PRESERVED: RBX, RBP, R12-R15
; STACK: not required (no external calls)
; EXTERNS: g_inflight_queries, g_total_slots, g_dat_fd, cfg_max_vectors,
;          conn_meta
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_inflight_queries
extern g_total_slots
extern g_dat_fd
extern cfg_max_vectors
extern conn_meta

global conn_admit
global conn_release
global inflight_acquire
global inflight_release
global storage_admit
global g_cfg_max_conns, g_cfg_max_inflight, g_cfg_min_free_bytes
global g_active_conns
global g_metric_rejected_503, g_metric_rejected_429

section .data
alignb 8
g_cfg_max_conns:       dd DEFAULT_MAX_CONNS
g_cfg_max_inflight:    dd DEFAULT_MAX_INFLIGHT
alignb 8
g_cfg_min_free_bytes:  dq DEFAULT_MIN_FREE_BYTES

section .bss
alignb 64
g_active_conns:        resd 1              ; admitted sockets (process-wide)
alignb 64
g_metric_rejected_503: resq 1              ; RED counter: admission/storage 503
alignb 64
g_metric_rejected_429: resq 1              ; RED counter: compute saturation 429
alignb 64
statfs_buf:            resb STATFS_BUF_SIZE

section .text

; ---------------------------------------------------------------------------
; conn_admit -> EAX: claim one admission slot; the winner is the thread whose
; XADD observed old < max, so exactly max connections ever coexist.
; ---------------------------------------------------------------------------
conn_admit:
    mov  eax, 1
    lock xadd dword [g_active_conns], eax  ; EAX = previous value
    cmp  eax, [g_cfg_max_conns]
    jb   .ok
    lock dec dword [g_active_conns]         ; over the ceiling: undo the claim
    mov  eax, 1
    ret
.ok:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; conn_release: EDI = admitted fd. Drop the slot and close the socket; every
; client-fd close in the engine funnels here so the counter never leaks.
; ---------------------------------------------------------------------------
conn_release:
    mov  eax, edi
    shl  rax, 5
    lea  rcx, [conn_meta]
    cmp  byte [rcx + rax + CM_STATE], CONN_FREE
    je   .closed                       ; idempotent: never double-decrement
    mov  byte [rcx + rax + CM_STATE], CONN_FREE
    lock dec dword [g_active_conns]
.closed:
    DO_SYS_CLOSE
    ret

; ---------------------------------------------------------------------------
; inflight_acquire -> EAX: same claim protocol over the SIMD in-flight count.
; ---------------------------------------------------------------------------
inflight_acquire:
    mov  eax, 1
    lock xadd dword [g_inflight_queries], eax
    cmp  eax, [g_cfg_max_inflight]
    jb   .ok
    lock dec dword [g_inflight_queries]
    mov  eax, 1
    ret
.ok:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; inflight_release: leave the SIMD read section.
; ---------------------------------------------------------------------------
inflight_release:
    lock dec dword [g_inflight_queries]
    ret

; ---------------------------------------------------------------------------
; storage_admit -> EAX: 0 when a write may proceed. Rejects when the slab is
; full OR free filesystem blocks fall under the configured watermark; an
; fstatfs error rejects too (never guess under an IO fault).
; ---------------------------------------------------------------------------
storage_admit:
    mov  eax, [g_total_slots]
    cmp  eax, [cfg_max_vectors]
    jae  .reject
    mov  eax, SYS_fstatfs
    mov  edi, [g_dat_fd]
    lea  rsi, [statfs_buf]
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .reject
    mov  rax, [statfs_buf + STATFS_BAVAIL]
    mov  rcx, [statfs_buf + STATFS_BSIZE]
    imul rax, rcx                          ; free bytes = blocks * block size
    cmp  rax, [g_cfg_min_free_bytes]
    jb   .reject
    xor  eax, eax
    ret
.reject:
    mov  eax, 1
    ret
