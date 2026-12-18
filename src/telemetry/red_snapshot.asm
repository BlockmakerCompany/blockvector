; ==============================================================================
; FILE: red_snapshot.asm
; MODULE: red_collect_snapshot
; MODULE TYPE: Orchestration
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Freeze one telemetry sample into the fixed 96-byte snapshot struct shared
;   with format_metrics_json.asm: epoch ms, node/state, RED counters, p50/p95/
;   p99 from the latency histogram, RSS/fds from /proc, and the live gauges
;   (active connections, in-flight queries, committed LSN, live vectors).
;
; INPUTS:
;   RDI = snapshot destination (P_SNAPSHOT_SIZE bytes, 8-aligned)
;
; OUTPUTS & FLAGS:
;   None; every field written
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 2 callee pushes + call keep RSP 16-aligned
;   Externs: clock_ns_now, lat_percentile, proc_rss_bytes, proc_open_fds,
;            RED counters, gauges and store globals
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern clock_ns_now
extern lat_percentile
extern proc_rss_bytes
extern proc_open_fds
extern g_latency_buckets
extern g_red_requests_total
extern g_red_errors_4xx
extern g_red_errors_5xx
extern g_node_id
extern g_draining_flag
extern g_active_conns
extern g_inflight_queries
extern g_next_lsn
extern g_vector_count

global red_collect_snapshot

section .text

; ---------------------------------------------------------------------------
; red_collect_snapshot: RDI destination, RBX keeps it across the calls.
; ---------------------------------------------------------------------------
red_collect_snapshot:
    push rbx
    push r12
    mov  rbx, rdi
    call clock_ns_now
    mov  rcx, NS_PER_MS
    xor  edx, edx
    div  rcx                          ; ns -> epoch ms
    mov  [rbx + P_STAT_MS], rax
    mov  eax, [g_node_id]
    mov  [rbx + P_NODE_ID], al
    xor  eax, eax
    cmp  dword [g_draining_flag], 0
    setne al
    mov  [rbx + P_STATE], al
    mov  rax, [g_red_requests_total]
    mov  [rbx + P_REQUESTS], rax
    mov  rax, [g_red_errors_4xx]
    mov  [rbx + P_ERR4], rax
    mov  rax, [g_red_errors_5xx]
    mov  [rbx + P_ERR5], rax
    lea  rdi, [g_latency_buckets]
    mov  esi, 500
    call lat_percentile
    mov  [rbx + P_P50], eax
    lea  rdi, [g_latency_buckets]
    mov  esi, 950
    call lat_percentile
    mov  [rbx + P_P95], eax
    lea  rdi, [g_latency_buckets]
    mov  esi, 990
    call lat_percentile
    mov  [rbx + P_P99], eax
    call proc_rss_bytes
    mov  [rbx + P_RSS], rax
    call proc_open_fds
    mov  [rbx + P_FDS], eax
    mov  eax, [g_active_conns]
    mov  [rbx + P_ACTIVE], eax
    mov  eax, [g_inflight_queries]
    mov  [rbx + P_INFLIGHT], eax
    mov  rax, [g_next_lsn]
    dec  rax                          ; last committed SeqLSN
    mov  [rbx + P_LSN], rax
    mov  eax, [g_vector_count]
    mov  [rbx + P_LIVE], eax
    pop  r12
    pop  rbx
    ret
