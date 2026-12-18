; ==============================================================================
; FILE: boot_env.asm
; MODULE: parse_boot_env + Twelve-Factor config slots
; MODULE TYPE: Orchestration | SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Walk the execve stack envp array and fill the global cfg_* slots by
;   matching the packed "BLOCKVEC" prefix and dispatching per-variable
;   suffix parsers (boot_env_parse.asm / boot_env_log.asm).
;
; INPUTS:  parse_boot_env : RDI = initial RSP (argc/argv/envp kernel layout)
; OUTPUTS: fills cfg_* / g_bench_queries; fatal exit on bad values
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R15 (boot phase owns the machine)
; PRESERVED: n/a (called once from _start before any caller state exists)
; STACK: Alignment: not required; Externs: the boot_env_*.asm suffix parsers
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern try_parse_port
extern try_parse_dimensions
extern try_parse_filename
extern try_parse_log_level
extern try_parse_bench
extern try_parse_pubsub_addr
extern try_parse_metrics_interval
extern try_parse_metrics_interval_ms
extern try_parse_max_vectors
extern try_parse_compact_threshold
extern try_parse_max_conns
extern try_parse_max_inflight
extern try_parse_min_free_bytes
extern try_parse_header_timeout
extern try_parse_body_timeout
extern try_parse_idle_timeout
extern try_parse_config_file
extern try_parse_telemetry_mode
extern try_parse_node_id
extern try_parse_pubsub_topic
extern try_parse_concrete_shm
extern try_parse_concrete_port
extern try_parse_concrete_block
extern try_parse_concrete_allow_grid
extern try_parse_log_output
extern try_parse_shard_count
extern try_parse_shard_id
extern try_parse_concrete_data
extern try_parse_concrete_mailbox
extern cfg_port, cfg_port_net
extern cfg_dimensions
extern cfg_filename_ptr, cfg_filename_len
extern cfg_log_level
extern g_bench_queries

global parse_boot_env
global cfg_port, cfg_port_net
global cfg_dimensions
global cfg_filename_ptr, cfg_filename_len
global cfg_log_level
global g_bench_queries



section .text

; TRY_PARSER: one parser attempt against the current envp entry (R14).
; Consumed variables jump straight to the next entry.
%macro TRY_PARSER 1
    mov  rdi, r14
    call %1
    test eax, eax
    jnz  .next_env
%endmacro

; ---------------------------------------------------------------------------
; parse_boot_env: envp layout walk. The packed qword gate "BLOCKVEC"
; (0x4345564B434F4C42) rejects every unrelated variable in one compare; the
; "CONCRETE" gate covers the two unprefixed variables shared with the agent.
; ---------------------------------------------------------------------------
parse_boot_env:
    mov  rbx, rdi                     ; stack top
    mov  r12, [rbx]                   ; argc
    lea  r13, [rbx + 8 + r12*8 + 8]   ; argv[] + NULL -> envp start
.env_loop:
    mov  r14, [r13]                   ; env string pointer
    test r14, r14
    jz   .env_done                    ; envp NULL terminator
    mov  rax, [r14]
    mov  rcx, "BLOCKVEC"
    cmp  rax, rcx
    jne  .other_env
    TRY_PARSER try_parse_port
    TRY_PARSER try_parse_dimensions
    TRY_PARSER try_parse_filename
    TRY_PARSER try_parse_log_level
    TRY_PARSER try_parse_bench
    TRY_PARSER try_parse_pubsub_addr
    TRY_PARSER try_parse_metrics_interval
    TRY_PARSER try_parse_metrics_interval_ms
    TRY_PARSER try_parse_max_vectors
    TRY_PARSER try_parse_compact_threshold
    TRY_PARSER try_parse_max_conns
    TRY_PARSER try_parse_max_inflight
    TRY_PARSER try_parse_min_free_bytes
    TRY_PARSER try_parse_header_timeout
    TRY_PARSER try_parse_body_timeout
    TRY_PARSER try_parse_idle_timeout
    TRY_PARSER try_parse_config_file
    TRY_PARSER try_parse_telemetry_mode
    TRY_PARSER try_parse_node_id
    TRY_PARSER try_parse_pubsub_topic
    TRY_PARSER try_parse_concrete_block
    TRY_PARSER try_parse_concrete_data
    TRY_PARSER try_parse_concrete_mailbox
    mov  rdi, r14
    call try_parse_concrete_allow_grid
    test eax, eax
    jnz  .next_env
    mov  rdi, r14
    call try_parse_log_output
    test eax, eax
    jnz  .next_env
    TRY_PARSER try_parse_shard_count
    TRY_PARSER try_parse_shard_id
.other_env:                                   ; unprefixed Concrete variables
    mov  rax, [r14]
    mov  rcx, "CONCRETE"
    cmp  rax, rcx
    jne  .next_env
    TRY_PARSER try_parse_concrete_shm
    mov  rdi, r14
    call try_parse_concrete_port
.next_env:
    add  r13, 8
    jmp  .env_loop
.env_done:
    ret
