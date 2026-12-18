; ==============================================================================
; FILE: pubsub_metrics.asm
; MODULE: telemetry_tick (pluggable telemetry dispatcher)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.1 dispatcher, called by reactor 0. Mode `none` returns before any
;   syscall (zero periodic cost). Every other mode waits for the flush
;   interval, freezes one RED snapshot, serializes the JSON contract and
;   dispatches: `pubsub` hands the frame to the non-blocking publisher,
;   `concrete` will publish the same snapshot through the Story 5.2 SHM
;   producer. A dead broker only costs one dropped attempt.
;
; INPUTS: none
; OUTPUTS & FLAGS: fire-and-forget; g_pubsub_fd published for shutdown
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8, R9, R11 | PRESERVED: RBX, RBP, R12-R15
; STACK & DEPENDENCIES: alignment not required; no blocking syscalls.
;   Externs: clock_ns_now, red_collect_snapshot, format_metrics_json,
;            pub_build_frame, pubsub_send_frame, g_telemetry_mode,
;            g_metrics_interval_ms, g_shutdown_flag
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern clock_ns_now
extern red_collect_snapshot
extern format_metrics_json
extern pub_build_frame
extern pubsub_send_frame
extern concrete_publish_slot
extern g_telemetry_mode
extern g_metrics_interval_ms
extern g_shutdown_flag

global telemetry_tick
global telemetry_flush_final
global pub_frame_buf
global pub_frame_len

section .bss
alignb 64
g_last_flush_ns: resq 1
alignb 8
g_snapshot:      resb P_SNAPSHOT_SIZE
g_json_buf:      resb JSON_BUF_SIZE
pub_frame_buf:   resb PUBSUB_FRAME_CAP
pub_frame_len:   resq 1

section .text

; ---------------------------------------------------------------------------
; telemetry_tick: mode gate -> interval gate -> snapshot -> dispatch.
; ---------------------------------------------------------------------------
telemetry_tick:
    cmp  dword [g_telemetry_mode], TELEMETRY_MODE_NONE
    je   .done                        ; none: zero external I/O, zero syscalls
    cmp  dword [g_shutdown_flag], 0    ; stop publishing during teardown
    jne  .done
    call clock_ns_now
    mov  rcx, [g_metrics_interval_ms]
    imul rcx, rcx, NS_PER_MS
    mov  rdx, [g_last_flush_ns]
    sub  rax, rdx
    cmp  rax, rcx
    jl   .done
    add  rdx, rax                     ; schedule from NOW, not last + interval
    mov  [g_last_flush_ns], rdx
    call telemetry_publish_once
.done:
    ret

; ---------------------------------------------------------------------------
; telemetry_flush_final: best-effort last frame during the SIGTERM drain
; (ignores interval and shutdown flag; still never blocks).
; ---------------------------------------------------------------------------
telemetry_flush_final:
    cmp  dword [g_telemetry_mode], TELEMETRY_MODE_NONE
    je   .done
    call telemetry_publish_once
.done:
    ret

; ---------------------------------------------------------------------------
; publish: snapshot -> JSON -> HTTP frame -> mode-specific dispatch.
; ---------------------------------------------------------------------------
telemetry_publish_once:
    lea  rdi, [g_snapshot]
    call red_collect_snapshot
    lea  rdi, [g_json_buf]
    lea  rsi, [g_snapshot]
    call format_metrics_json
    mov  rdx, rax                     ; JSON length
    lea  rdi, [pub_frame_buf]
    lea  rsi, [g_json_buf]
    call pub_build_frame
    mov  [pub_frame_len], rax
    cmp  dword [g_telemetry_mode], TELEMETRY_MODE_PUBSUB
    jne  .concrete
    jmp  pubsub_send_frame            ; tail call: non-blocking publisher
.concrete:
    lea  rdi, [g_snapshot]
    jmp  concrete_publish_slot        ; Story 5.2 SHM producer
