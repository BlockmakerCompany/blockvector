; ==============================================================================
; FILE: boot_env_telemetry.asm
; MODULE: try_parse_pubsub_addr (BLOCKVECTOR_PUBSUB_ADDR)
; MODULE TYPE: Pure
; SUBSYSTEM: boot
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Twelve-Factor parsers for the Story 2.8 telemetry variables. The PubSub
;   endpoint is numbers-and-dots IPv4 ("a.b.c.d:port") stored network-order
;   ready for a raw sockaddr_in connect(). Malformed values abort the boot
;   with exit code 1, matching the rest of the boot chain strictness.
;
; INPUTS:
;   try_parse_*: RDI -> env string start ("BLOCKVEC..." full name)
;
; OUTPUTS & FLAGS:
;   RAX = 1 consumed / 0 no match; fills g_pubsub_ip (dd, network order),
;   g_pubsub_port_net (word), g_metrics_interval_ms (qword)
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

global try_parse_pubsub_addr
global g_pubsub_ip, g_pubsub_port_net, g_pubsub_enabled

section .rodata
msg_addr_invalid: db "blockvector: fatal: BLOCKVECTOR_PUBSUB_ADDR must be a.b.c.d:port (IPv4 numbers-and-dots, port 1..65535)", 10
msg_addr_invalid_len equ $ - msg_addr_invalid

section .data
g_pubsub_enabled:       dd 0                          ; opt-in: set by try_parse_pubsub_addr
g_pubsub_ip:            dd DEFAULT_PUBSUB_IP         ; 127.0.0.1, network order
g_pubsub_port_net:      dw DEFAULT_PUBSUB_PORT_NET

section .text

; try_parse_pubsub_addr: match "TOR_PUBSUB_ADDR=" (16 bytes), then four
; octets (0..255, <=3 digits each), '.' separators, ':' port (1..65535,
; nothing may follow). Result stored network-order for direct connect().
try_parse_pubsub_addr:
    mov  rax, "TOR_PUBS"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, "UB_ADDR="
    cmp  [rdi+16], rax
    jne  .no
    lea  rsi, [rdi+24]                ; value start
    xor  r8d, r8d                     ; octet index (0..3)
    mov  rdi, g_pubsub_ip             ; little-endian dd: octet 0 = low byte
.octet:
    xor  ecx, ecx                     ; current octet value
    xor  r9d, r9d                     ; digits seen
.digit:
    movzx eax, byte [rsi]
    sub  eax, '0'
    cmp  eax, 9
    ja   .end_octet
    inc  rsi
    inc  r9d
    imul ecx, ecx, 10
    add  ecx, eax
    cmp  ecx, 255
    ja   .fatal
    cmp  r9d, 3
    ja   .fatal
    jmp  .digit
.end_octet:
    test r9d, r9d
    jz   .fatal                       ; empty octet
    mov  [rdi], cl                    ; octet lands in its network-order slot
    inc  rdi                          ; next byte of the dd
    inc  r8d
    cmp  r8d, 4
    je   .sep
    cmp  byte [rsi], '.'
    jne  .fatal
    inc  rsi
    jmp  .octet
.sep:
    cmp  byte [rsi], ':'
    jne  .fatal
    inc  rsi                          ; RSI -> port value for parse_u64_nul
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    test rax, rax
    jz   .fatal                       ; port 0 invalid
    cmp  rax, 65535
    ja   .fatal
    mov  [g_pubsub_port_net], ax
    rol  ax, 8                        ; htons
    mov  [g_pubsub_port_net], ax
    mov  dword [g_pubsub_enabled], 1  ; telemetry opt-in (avoids self-publish)
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_addr_invalid
    mov  esi, msg_addr_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret

