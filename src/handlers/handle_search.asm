; ==============================================================================
; FILE: handle_search.asm
; MODULE: handle_search (POST /v1/search endpoint)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: handlers
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   /v1/search pipeline on the accepting reactor: latency stamp (2.7), strict
;   FSM parse + fused quantization (2.6), parallel Top-K scan (2.4) inside the
;   compaction read section (3.3), then the zero-allocation serializer (2.7).
;   g_query_i8 is shared scratch: the parse section holds g_query_lock and
;   copies the quantized query to this request's stack before releasing.
;   The scan is gated by the 4.1 in-flight ceiling (429). Malformed bodies
;   answer 400 in O(1) and never wake the SIMD pool.
;
; INPUTS:  R8D = client fd, RDX = body pointer, RCX = body length
; OUTPUTS: None; responds 200/400/429 and closes or keeps the fd alive
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11
; PRESERVED: RBX (fd), R12 (body ptr), R13 (body len / top_k)
; STACK: 3 pushes + 4096-byte private query copy keep RSP 16-aligned
; EXTERNS: parse_and_quantize_search, scan_topk, send_400, send_429,
;          format_search_response, clock_ns_now, g_search_start_ns,
;          g_compact_gate, inflight_acquire,
;          inflight_release, conn_finish, g_query_lock, g_query_i8,
;          g_query_topk, cfg_dimensions
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_and_quantize_search
extern scan_topk
extern g_query_i8
extern g_query_topk
extern g_query_lock
extern send_400
extern send_429
extern format_search_response
extern clock_ns_now
extern g_search_start_ns
extern g_compact_gate
extern inflight_acquire
extern inflight_release
extern conn_finish
extern cfg_dimensions
extern log_emit_event

global handle_search

section .rodata
ev_search: db "search"
ev_search_len equ $ - ev_search

section .text

; ---------------------------------------------------------------------------
; handle_search: parse-gate first (cheap), scan only on a grammar-valid body.
; ---------------------------------------------------------------------------
handle_search:
    push rbx
    mov  ebx, r8d                     ; fd
    push r12
    push r13
    sub  rsp, MAX_DIMENSIONS          ; private quantized query copy
    mov  r12, rdx                     ; body ptr
    mov  r13, rcx                     ; body len
    mov  edi, LOG_LEVEL_DEBUG         ; Story 5.4 request-scope record
    lea  rsi, [ev_search]
    mov  edx, ev_search_len
    mov  ecx, r8d
    call log_emit_event
.acquire:
    lock bts dword [g_query_lock], 0   ; g_query_i8 is shared scratch
    jnc  .locked
    pause
    jmp  .acquire
.locked:
    call clock_ns_now                 ; latency stamp basis (Story 2.7)
    mov  [g_search_start_ns], rax
    mov  rdi, r12
    mov  rsi, r13
    call parse_and_quantize_search
    test eax, eax
    jnz  .bad                         ; malformed: 400, pool stays asleep
    mov  r13d, [g_query_topk]         ; consume the shared top_k
    lea  rsi, [g_query_i8]
    mov  rdi, rsp
    mov  rcx, [cfg_dimensions]
    rep  movsb                        ; copy out, then let others parse
    mov  dword [g_query_lock], 0
.retry:                               ; compaction read section (Story 3.3)
    call inflight_acquire             ; Story 4.1 compute ceiling
    test eax, eax
    jnz  .saturated
    cmp  dword [g_compact_gate], 0
    jne  .backoff                     ; compactor is draining: retry, no slot
    mov  rdi, rsp                     ; this request's private query copy
    mov  esi, r13d
    call scan_topk                    ; wake -> parallel scan -> barrier -> merge
    call inflight_release
    mov  edi, ebx
    call format_search_response       ; build JSON + single vectored flush
    mov  edi, ebx
    call conn_finish                  ; keep-alive or release + close
    jmp  .out
.saturated:
    mov  edi, ebx
    call send_429                     ; Retry-After: 1, closes the fd
    jmp  .out
.backoff:
    call inflight_release             ; never re-enter while gated: the
.wait_gate:                           ; compactor needs to observe 0
    cmp  dword [g_compact_gate], 0
    je   .retry
    pause
    jmp  .wait_gate
.bad:
    mov  dword [g_query_lock], 0
    mov  edi, ebx
    call send_400
.out:
    add  rsp, MAX_DIMENSIONS
    pop  r13
    pop  r12
    pop  rbx
    ret
