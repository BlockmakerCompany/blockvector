; ==============================================================================
; FILE: route_api.asm
; MODULE: route_api (64-bit L7 register-mask router)
; MODULE TYPE: Pure | SUBSYSTEM: routers
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Dispatch a framed HTTP request with 64-bit compares:
;   POST /v1/search -> handle_search; POST /v1/vectors -> handle_upsert;
;   POST /v1/admin/compact -> handle_compact;
;   DELETE /v1/vectors/<digit> -> handle_delete; GET /v1/health/live|ready.
;   Unmatched /v1 paths fall to 404, unknown methods to 405, malformed
;   method lines to 400.
;
; INPUTS:  RDI = request start, ESI = total length, RDX = body pointer,
;          RCX = body length, R8D = client fd (RCX/RSI survive: masks use
;          RAX/R9 only)
; OUTPUTS: None (handlers answer + close the fd)
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8 (via handler calls)
; PRESERVED: RBX, RBP, R12-R15 (handlers preserve their own)
; STACK: callers keep 16-byte alignment (handlers pad if they push)
; EXTERNS: handle_search/upsert/delete/compact/live/ready, send_400/404/405
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern handle_search
extern handle_upsert
extern handle_delete
extern handle_compact
extern handle_live
extern handle_ready
extern send_400
extern g_red_requests_total
extern extract_or_mint_trace_ctx
extern http_validate_request
extern route_fallback

global route_api

section .text

; ---------------------------------------------------------------------------
; route_api: the first 8 bytes pick the family ("POST /v1" vs "GET /v1/"),
; the next 8 finish the endpoint match. Any other sequence is rejected in
; O(1) without touching the body. Every dispatched request bumps the RED
; rate counter (Story 5.1), including 4xx rejections.
; ---------------------------------------------------------------------------
route_api:
    lock inc qword [g_red_requests_total]
    call extract_or_mint_trace_ctx   ; Story 5.3: per-fd W3C context
    mov  rsi, rdx                    ; Story 6.1: header-end offset
    sub  rsi, rdi
    call http_validate_request       ; Host + HTTP/1.1 guard (400 on error)
    test eax, eax
    jnz  .bad_request
    mov  rax, [rdi]
    mov  r9, "POST /v1"
    cmp  rax, r9
    jne  .try_delete
    mov  rax, [rdi+8]                 ; "/search " vs "/vectors" vs "/admin/c"
    mov  r9, "/vectors"
    cmp  rax, r9
    je   .upsert_gate
    mov  r9, "/admin/c"
    cmp  rax, r9
    je   .admin_gate
    mov  r9, "/search "
    cmp  rax, r9
    jne  .not_found
    jmp  handle_search                ; R8D = fd, RDX/RCX = body (2.6 uses)
.upsert_gate:
    cmp  byte [rdi+16], ' '           ; "/v1/vectors" must end the path
    jne  .not_found
    jmp  handle_upsert                ; R8D = fd, RDX/RCX = body
.admin_gate:
    cmp  dword [rdi+16], "ompa"       ; "ompact " completes /v1/admin/compact
    jne  .not_found
    cmp  word [rdi+20], "ct"
    jne  .not_found
    cmp  byte [rdi+22], ' '
    jne  .not_found
    jmp  handle_compact              ; R8D = fd
.try_delete:
    mov  r9, "DELETE /"
    cmp  rax, r9
    jne  .try_get
    mov  rax, [rdi+8]
    mov  r9, "v1/vecto"
    cmp  rax, r9
    jne  .not_found
    cmp  word [rdi+16], "rs"          ; completes "/v1/vectors"
    jne  .not_found
    cmp  byte [rdi+18], '/'
    jne  .not_found
    movzx eax, byte [rdi+19]          ; first id digit
    sub  eax, '0'
    cmp  eax, 9
    ja   .not_found
    jmp  handle_delete                ; RDI = request start, R8D = fd
.try_get:
    mov  r9, "GET /v1/"
    cmp  rax, r9
    jne  .method_gate
    mov  rax, [rdi+8]                 ; "health/l" vs "health/r"
    mov  r9, "health/l"
    cmp  rax, r9
    jne  .try_ready
    mov  eax, [rdi+16]                ; "ive " completes /health/live
    cmp  eax, "ive "
    jne  .not_found
    jmp  handle_live                  ; R8D = fd
.try_ready:
    mov  r9, "health/r"
    cmp  rax, r9
    jne  .not_found
    cmp  dword [rdi+16], "eady"       ; "eady" completes /health/ready
    jne  .not_found
    cmp  byte [rdi+20], ' '           ; version field must follow the path
    jne  .not_found
    jmp  handle_ready                 ; R8D = fd
.bad_request:
    mov  edi, r8d
    call send_400                    ; Host missing / not HTTP/1.1
    ret
.method_gate:
.not_found:
    jmp  route_fallback              ; 405 + Allow / 404 / 400 decision
