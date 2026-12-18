; ==============================================================================
; FILE: concrete_publish.asm
; MODULE: concrete_publish_slot (single-writer "BVM2" commit + wake-up)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.2 commit sequence: materialize the 64-byte "BVM2" record at
;   shm_base + (block << 6) from the telemetry snapshot (payload bytes
;   +4..+63 first, magic +0 LAST), SFENCE so Concrete can never observe the
;   dirty bit before the payload, atomically set the block bit in OFFset
;   DIRTY (shm_base + 8) with LOCK BTS and fire a 1-byte "!" UDP datagram
;   (MSG_DONTWAIT) at 127.0.0.1:(CONCRETE_PORT+1). Block 0 metadata bytes
;   are never touched.
;
; INPUTS: RDI = snapshot struct (P_* layout from config.inc)
; OUTPUTS & FLAGS: None; FLAGS clobbered
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11 | PRESERVED: RBX, RBP, R12-R15
; STACK & DEPENDENCIES: 2 callee pushes keep RSP 16-aligned
;   Externs: g_concrete_shm_base, g_concrete_udp_fd, g_concrete_target,
;            g_concrete_block, g_cfg_max_conns, g_cfg_max_inflight,
;            g_compact_busy
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern g_concrete_shm_base
extern g_concrete_udp_fd
extern g_concrete_target
extern g_concrete_block
extern g_cfg_max_conns
extern g_cfg_max_inflight
extern g_compact_busy

global concrete_publish_slot

section .rodata
wake_byte: db "!"

section .text

; ---------------------------------------------------------------------------
; concrete_publish_slot: R12 = slot pointer across the whole commit.
; ---------------------------------------------------------------------------
concrete_publish_slot:
    push rbx
    push r12
    mov  rbx, rdi
    mov  r12, [g_concrete_shm_base]
    mov  eax, [g_concrete_block]
    shl  rax, 6
    add  r12, rax                    ; slot = base + block * 64
    mov  al, [rbx + P_NODE_ID]
    mov  [r12 + BVM_NODE_ID], al
    mov  ecx, CONCRETE_ST_ONLINE
    cmp  byte [rbx + P_STATE], 0
    je   .util
    mov  ecx, CONCRETE_ST_DRAINING    ; DRAINING replaces ONLINE (0x01 -> 0x02)
.util:                                ; peak saturation, permille
    mov  eax, [rbx + P_ACTIVE]
    imul eax, eax, 1000
    xor  edx, edx
    div  dword [g_cfg_max_conns]
    mov  r8d, eax
    mov  eax, [rbx + P_INFLIGHT]
    imul eax, eax, 1000
    xor  edx, edx
    div  dword [g_cfg_max_inflight]
    cmp  eax, r8d
    jbe  .util_cap
    mov  r8d, eax
.util_cap:
    cmp  r8d, 1000
    jbe  .util_store
    mov  r8d, 1000
.util_store:
    mov  [r12 + BVM_UTIL], r8w
    cmp  r8d, CONCRETE_UTIL_PRESSURE
    jb   .no_pressure
    or   ecx, CONCRETE_ST_PRESSURE
.no_pressure:
    cmp  dword [g_compact_busy], 0
    je   .no_compact
    or   ecx, CONCRETE_ST_COMPACTING
.no_compact:
    mov  [r12 + BVM_STATE], cl
    mov  rax, [rbx + P_STAT_MS]
    mov  [r12 + BVM_HEARTBEAT], rax
    mov  rax, [rbx + P_REQUESTS]
    mov  [r12 + BVM_REQUESTS], rax
    mov  eax, [rbx + P_ERR4]
    mov  [r12 + BVM_ERR4], eax
    mov  eax, [rbx + P_ERR5]
    mov  [r12 + BVM_ERR5], eax
    mov  eax, [rbx + P_P50]
    mov  [r12 + BVM_P50], eax
    mov  eax, [rbx + P_P95]
    mov  [r12 + BVM_P95], eax
    mov  eax, [rbx + P_P99]
    mov  [r12 + BVM_P99], eax
    mov  rax, [rbx + P_RSS]
    shr  rax, 10                     ; bytes -> KiB
    mov  [r12 + BVM_RSS_KIB], eax
    mov  rax, [rbx + P_LSN]
    mov  [r12 + BVM_LSN], rax
    mov  eax, [rbx + P_LIVE]
    mov  [r12 + BVM_LIVE], eax
    mov  eax, [rbx + P_ACTIVE]
    mov  [r12 + BVM_ACTIVE], ax
    mov  eax, [rbx + P_INFLIGHT]
    cmp  eax, 255
    jbe  .inf_ok
    mov  eax, 255
.inf_ok:
    mov  [r12 + BVM_INFLIGHT], al
    mov  eax, [rbx + P_FDS]
    cmp  eax, 255
    jbe  .fds_ok
    mov  eax, 255
.fds_ok:
    mov  [r12 + BVM_FDS], al
    mov  dword [r12 + BVM_MAGIC], BVM2_MAGIC ; magic LAST after the payload
    sfence
    mov  r10, [g_concrete_shm_base]
    mov  ecx, [g_concrete_block]
    lock bts qword [r10 + CONCRETE_OFFSET_DIRTY], rcx
    mov  edi, [g_concrete_udp_fd]     ; 1-byte wake-up, never blocks
    lea  rsi, [wake_byte]
    mov  edx, 1
    mov  r10d, MSG_DONTWAIT
    lea  r8, [g_concrete_target]
    mov  r9d, 16
    mov  eax, SYS_sendto
    syscall
    pop  r12
    pop  rbx
    ret
