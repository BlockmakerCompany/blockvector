; ==============================================================================
; FILE: boot_env_obs_id.asm
; MODULE: try_parse_node_id / try_parse_pubsub_topic
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Twelve-Factor parsers for the telemetry identity: BLOCKVECTOR_NODE_ID
;   (0..255, stamped into the JSON snapshot and the Concrete slot byte) and
;   BLOCKVECTOR_PUBSUB_TOPIC (1..16 bytes, the La Roca PubSub 2.0.0 registry
;   name width). Malformed values abort the boot with exit code 1.
;
; INPUTS:
;   try_parse_* : RDI -> env string start ("BLOCKVEC..." full name)
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 no match; fills g_node_id (dd), g_pubsub_topic
;   (16 bytes) and g_pubsub_topic_len (dd)
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8, R9 (via parse_u64_nul), FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R10-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required
;   Externs: parse_u64_nul, boot_fatal (boot_env_value.asm)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_nul
extern boot_fatal

global try_parse_node_id
global try_parse_pubsub_topic
global g_node_id
global g_pubsub_topic, g_pubsub_topic_len

section .rodata
msg_node_invalid: db "blockvector: fatal: BLOCKVECTOR_NODE_ID must be 0..255", 10
msg_node_invalid_len equ $ - msg_node_invalid
msg_topic_invalid: db "blockvector: fatal: BLOCKVECTOR_PUBSUB_TOPIC must be 1..16 bytes (pubsub 2.0.0 name width)", 10
msg_topic_invalid_len equ $ - msg_topic_invalid

section .data
alignb 8
g_node_id:          dd 0
g_pubsub_topic:     db DEFAULT_PUBSUB_TOPIC
                    times PUBSUB_TOPIC_MAX - DEFAULT_PUBSUB_TOPIC_LEN db 0
g_pubsub_topic_len: dd DEFAULT_PUBSUB_TOPIC_LEN

section .text

; ---------------------------------------------------------------------------
; try_parse_node_id: "BLOCKVECTOR_NODE_ID=" -> 0..255.
; ---------------------------------------------------------------------------
try_parse_node_id:
    mov  rax, "TOR_NODE"
    cmp  [rdi+8], rax
    jne  .no
    cmp  dword [rdi+16], "_ID="
    jne  .no
    lea  rsi, [rdi+20]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    cmp  rax, NODE_ID_MAX
    ja   .fatal
    mov  [g_node_id], eax
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_node_invalid
    mov  esi, msg_node_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_pubsub_topic: "BLOCKVECTOR_PUBSUB_TOPIC=" -> bounded 1..16 copy.
; ---------------------------------------------------------------------------
try_parse_pubsub_topic:
    mov  rax, "TOR_PUBS"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, "UB_TOPI"
    cmp  [rdi+16], rax
    jne  .no
    cmp  word [rdi+24], "C="
    jne  .no
    lea  rsi, [rdi+26]
    lea  rdi, [g_pubsub_topic]
    xor  ecx, ecx
.copy:
    mov  al, [rsi]
    test al, al
    jz   .done
    cmp  ecx, PUBSUB_TOPIC_MAX
    jae  .fatal
    mov  [rdi + rcx], al
    inc  rsi
    inc  ecx
    jmp  .copy
.done:
    test ecx, ecx
    jz   .fatal
    mov  [g_pubsub_topic_len], ecx
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_topic_invalid
    mov  esi, msg_topic_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret
