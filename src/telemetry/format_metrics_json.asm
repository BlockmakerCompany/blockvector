; ==============================================================================
; FILE: format_metrics_json.asm
; MODULE: format_metrics_json (RED snapshot serializer)
; MODULE TYPE: Pure
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Serialize the 96-byte telemetry snapshot as the Story 5.1 one-line JSON
;   contract consumed by La Roca PubSub subscribers and, in Story 5.2, by the
;   Concrete "BVM2" slot. Zero allocation: register-only itoa emitters write
;   straight into the caller's staging buffer.
;
; INPUTS:
;   RDI = destination (>= JSON_BUF_SIZE bytes), RSI = snapshot struct
;
; OUTPUTS & FLAGS:
;   RAX = JSON byte length (no NUL); FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (snapshot), R12 (start), RBP, R13-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 2 callee pushes + call keep RSP 16-aligned
;   Externs: u32_to_ascii, u64_to_ascii (util/itoa_fast.asm)
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern u32_to_ascii
extern u64_to_ascii

global format_metrics_json

%macro KEY 1                                    ; copy one quoted key fragment
    lea  rsi, [%1]
    mov  ecx, %1 %+ _len
    rep  movsb
%endmacro

%macro FIELD64 2                                ; %1 = key label, %2 = offset
    KEY  %1
    mov  rsi, [rbx + %2]
    call u64_to_ascii
    add  rdi, rax
    mov  byte [rdi], ','
    inc  rdi
%endmacro

%macro FIELD32 2
    KEY  %1
    mov  esi, [rbx + %2]
    call u32_to_ascii
    add  rdi, rax
    mov  byte [rdi], ','
    inc  rdi
%endmacro

section .rodata
k_ts_ms:       db `{"ts_ms":`            ; first field carries the brace
k_ts_ms_len equ $ - k_ts_ms
k_node:        db `"node_id":`
k_node_len equ $ - k_node
k_state:       db `"state":"`
k_state_len equ $ - k_state
k_state_end:   db `",`
k_state_end_len equ $ - k_state_end
s_online:      db `online`
s_online_len equ $ - s_online
s_draining:    db `draining`
s_draining_len equ $ - s_draining
k_requests:    db `"requests_total":`
k_requests_len equ $ - k_requests
k_err4:        db `"errors_4xx":`
k_err4_len equ $ - k_err4
k_err5:        db `"errors_5xx":`
k_err5_len equ $ - k_err5
k_p50:         db `"p50_us":`
k_p50_len equ $ - k_p50
k_p95:         db `"p95_us":`
k_p95_len equ $ - k_p95
k_p99:         db `"p99_us":`
k_p99_len equ $ - k_p99
k_rss:         db `"rss_bytes":`
k_rss_len equ $ - k_rss
k_fds:         db `"open_fds":`
k_fds_len equ $ - k_fds
k_active:      db `"active_conns":`
k_active_len equ $ - k_active
k_inflight:    db `"inflight_queries":`
k_inflight_len equ $ - k_inflight
k_lsn:         db `"committed_lsn":`
k_lsn_len equ $ - k_lsn
k_live:        db `"live_vectors":`
k_live_len equ $ - k_live

section .text

; ---------------------------------------------------------------------------
; format_metrics_json: fixed field order (the 5.2 BVM2 slot reuses it).
; ---------------------------------------------------------------------------
format_metrics_json:
    push rbx
    push r12
    mov  rbx, rsi
    mov  r12, rdi
    FIELD64 k_ts_ms, P_STAT_MS
    KEY  k_node
    movzx esi, byte [rbx + P_NODE_ID]
    call u32_to_ascii
    add  rdi, rax
    mov  byte [rdi], ','
    inc  rdi
    KEY  k_state
    cmp  byte [rbx + P_STATE], 0
    jne  .draining
    KEY  s_online
    jmp  .state_end
.draining:
    KEY  s_draining
.state_end:
    KEY  k_state_end
    FIELD64 k_requests, P_REQUESTS
    FIELD64 k_err4, P_ERR4
    FIELD64 k_err5, P_ERR5
    FIELD32 k_p50, P_P50
    FIELD32 k_p95, P_P95
    FIELD32 k_p99, P_P99
    FIELD64 k_rss, P_RSS
    FIELD32 k_fds, P_FDS
    FIELD32 k_active, P_ACTIVE
    FIELD32 k_inflight, P_INFLIGHT
    FIELD64 k_lsn, P_LSN
    KEY  k_live
    mov  esi, [rbx + P_LIVE]
    call u32_to_ascii
    add  rdi, rax
    mov  byte [rdi], '}'
    inc  rdi
    mov  rax, rdi
    sub  rax, r12                     ; JSON length
    pop  r12
    pop  rbx
    ret
