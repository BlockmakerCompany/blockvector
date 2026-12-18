; ==============================================================================
; FILE: compact_tick.asm
; MODULE: compact_tick (threshold-driven background compaction)
; MODULE TYPE: Orchestration | SUBSYSTEM: storage/compact
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Called by the master reactor once per loop: when BLOCKVECTOR_COMPACT_
;   THRESHOLD is a non-zero percentage and dead slots / total slots reach it,
;   run do_compact inline. The default threshold 0 disables auto-compaction
;   so deployments keep full manual control via POST /v1/admin/compact.
;
; INPUTS:     None
; OUTPUTS:    None (do_compact side effects; RAX discarded)
; CLOBBERS:   RAX, RCX, RDX, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      one push keeps RSP 16-aligned before the do_compact call
; EXTERNS:    do_compact, g_compact_threshold, g_dead_slots, g_total_slots
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern do_compact
extern g_compact_threshold
extern g_dead_slots
extern g_total_slots

global compact_tick

section .text

; ---------------------------------------------------------------------------
; compact_tick: dead * 100 >= total * threshold  (u64 to avoid overflow).
; ---------------------------------------------------------------------------
compact_tick:
    mov  eax, [g_compact_threshold]
    test eax, eax
    jz   .out                        ; disabled by default
    mov  ecx, [g_total_slots]
    test ecx, ecx
    jz   .out
    mov  edx, [g_dead_slots]
    imul rdx, rdx, COMPACT_PERCENT    ; dead * 100
    imul rcx, rax                    ; total * threshold
    cmp  rdx, rcx
    jb   .out                        ; below the watermark
    push rbx                         ; do_compact may call, need alignment
    call do_compact
    pop  rbx
.out:
    ret
