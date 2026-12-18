; ==============================================================================
; FILE: entry.asm
; MODULE: _start boot chain
; MODULE TYPE: Orchestration
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Zero-libc _start. Boots the deterministic startup pipeline: envp -> AVX2
;   gate -> dataset mmap -> worker pool (pinned reactors) -> bench hook or
;   master reactor loop.
;
; INPUTS:
;   RSP (kernel): argc / argv / envp stack at process entry
;
; OUTPUTS & FLAGS:
;   None; exit codes: 0 ok, 1 boot fault, 2 geometry, 3 no AVX2
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R12 (bench counter)
;
; PRESERVED (Callee-Saved Maintained):
;   n/a (process entry)
;
; STACK & DEPENDENCIES:
;   Alignment: initial RSP preserved in RBP per SysV deepest-frame convention
;   Externs: boot_env, cpuid_guard, mmap_store, worker_pool, net modules
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_boot_env
extern verify_avx2
extern mmap_dataset
extern init_live_store
extern recover_storage_state
extern init_worker_pool
extern init_signal_handlers
extern init_drain_engine
extern init_reload_engine
extern init_concrete_telemetry
extern init_async_log
extern log_event
extern init_reactor
extern scan_topk
extern reactor_main
extern validate_shard_config
extern g_dataset_ptr
extern cfg_dimensions
extern cfg_max_vectors
extern g_bench_queries
extern g_query_i8

global _start

section .rodata
msg_boot_ok: db "blockvector v2.0.0: boot OK (env parsed, AVX2 verified, dataset mapped, reactors listening)", 10
msg_boot_ok_len equ $ - msg_boot_ok
ev_boot: db "boot"
ev_boot_len equ $ - ev_boot

section .text
_start:
    mov  rbp, rsp                     ; preserve initial stack top (kernel ABI)
    mov  rdi, rbp
    call parse_boot_env
    call validate_shard_config       ; Story 7.1: SHARD_ID < SHARD_COUNT <= 16
    call init_async_log              ; Story 5.4: O_NONBLOCK on the log fd
    mov  edi, LOG_LEVEL_INFO
    lea  rsi, [ev_boot]
    mov  edx, ev_boot_len
    call log_event

    xor  ebp, ebp                     ; deepest-frame convention: RBP = 0

    call verify_avx2                  ; fatal exit 3 without AVX2/YMM state
    call init_concrete_telemetry     ; Story 5.2: exit 5 on bad geometry (only in concrete mode)
    cmp  dword [cfg_max_vectors], 0   ; Story 3.1: live writable store?
    jne  .live_store
    call mmap_dataset                 ; legacy read-only snapshot (2.2)
    jmp  .store_ready
.live_store:
    call init_live_store              ; slab + index + tombstones + WAL
    call recover_storage_state        ; Story 3.2: snapshot + WAL replay
.store_ready:
    call init_drain_engine           ; eventfd for SIGTERM/SIGINT wakeups (4.3)
    call init_reload_engine          ; eventfd for SIGHUP hot reload (4.4)
    call init_worker_pool             ; pins master, spawns W-1 reactors
    call init_signal_handlers         ; SIGTERM/SIGINT -> flag + eventfd (2.8/4.3)

    ; --- Bench hook (Story 2.4 scaffolding until HTTP dispatch in 2.6) --------
    mov  eax, [g_bench_queries]
    test eax, eax
    jz   .serve
    mov  r12d, eax                    ; remaining scans
    mov  rsi, [g_dataset_ptr]         ; query = dataset vector 0
    lea  rdi, [g_query_i8]
    mov  ecx, [cfg_dimensions]
    rep  movsb
.bench:
    lea  rdi, [g_query_i8]
    mov  esi, DEFAULT_TOPK
    call scan_topk                    ; wake -> parallel scan -> barrier -> merge
    dec  r12d
    jnz  .bench
    xor  edi, edi                     ; bench mode terminates cleanly
    DO_SYS_EXIT_GROUP

.serve:
    mov  edi, STDERR_FD               ; boot banner (unbuffered stderr)
    mov  esi, msg_boot_ok
    mov  edx, msg_boot_ok_len
    DO_SYS_WRITE

    xor  edi, edi                     ; master reactor: id 0 — workers built
    call init_reactor                 ; their own in worker_thread_main, the
    xor  edi, edi                     ; master must build its own here
    call reactor_main                 ; never returns
.fallthrough_safe:                    ; defensive: unreachable
    jmp  _start
