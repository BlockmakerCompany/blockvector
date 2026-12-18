; ==============================================================================
; FILE: runtime_commit.asm
; MODULE: runtime_shadow_init / runtime_commit
; MODULE TYPE: Orchestration
; SUBSYSTEM: boot/reload
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 4.4 transaction edges: seed the shadow image from the live values
;   (so omitted keys keep their value) and publish a fully validated shadow
;   with aligned MOVs, atomic under x86_64 TSO.
;
; INPUTS:
;   None
;
; OUTPUTS & FLAGS:
;   runtime_shadow_init: fills g_reload_shadow
;   runtime_commit     : updates every g_cfg_* reloadable global
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RDX, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (no calls)
;   Externs: g_reload_shadow and every reloadable g_cfg_* global
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_reload_shadow
extern g_cfg_max_conns
extern g_cfg_max_inflight
extern cfg_log_level
extern g_compact_threshold
extern g_cfg_header_timeout_ms
extern g_cfg_body_timeout_ms
extern g_cfg_idle_timeout_ms
extern g_wal_sync_mode

global runtime_shadow_init
global runtime_commit

section .text

; ---------------------------------------------------------------------------
; runtime_shadow_init: snapshot of the current configuration.
; ---------------------------------------------------------------------------
runtime_shadow_init:
    lea  rdx, [g_reload_shadow]
    mov  eax, [g_cfg_max_conns]
    mov  [rdx + SHADOW_MAX_CONNS], eax
    mov  eax, [g_cfg_max_inflight]
    mov  [rdx + SHADOW_MAX_INFLIGHT], eax
    mov  eax, [cfg_log_level]
    mov  [rdx + SHADOW_LOG_LEVEL], eax
    mov  eax, [g_compact_threshold]
    mov  [rdx + SHADOW_COMPACT], eax
    mov  eax, [g_wal_sync_mode]
    mov  [rdx + SHADOW_WAL_SYNC], eax
    mov  rax, [g_cfg_header_timeout_ms]
    mov  [rdx + SHADOW_HEADER_TIMEOUT], rax
    mov  rax, [g_cfg_body_timeout_ms]
    mov  [rdx + SHADOW_BODY_TIMEOUT], rax
    mov  rax, [g_cfg_idle_timeout_ms]
    mov  [rdx + SHADOW_IDLE_TIMEOUT], rax
    ret

; ---------------------------------------------------------------------------
; runtime_commit: publish the validated shadow.
; ---------------------------------------------------------------------------
runtime_commit:
    lea  rdx, [g_reload_shadow]
    mov  eax, [rdx + SHADOW_MAX_CONNS]
    mov  [g_cfg_max_conns], eax
    mov  eax, [rdx + SHADOW_MAX_INFLIGHT]
    mov  [g_cfg_max_inflight], eax
    mov  eax, [rdx + SHADOW_LOG_LEVEL]
    mov  [cfg_log_level], eax
    mov  eax, [rdx + SHADOW_COMPACT]
    mov  [g_compact_threshold], eax
    mov  eax, [rdx + SHADOW_WAL_SYNC]
    mov  [g_wal_sync_mode], eax
    mov  rax, [rdx + SHADOW_HEADER_TIMEOUT]
    mov  [g_cfg_header_timeout_ms], rax
    mov  rax, [rdx + SHADOW_BODY_TIMEOUT]
    mov  [g_cfg_body_timeout_ms], rax
    mov  rax, [rdx + SHADOW_IDLE_TIMEOUT]
    mov  [g_cfg_idle_timeout_ms], rax
    ret
