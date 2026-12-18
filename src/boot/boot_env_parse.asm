; ==============================================================================
; FILE: boot_env_parse.asm
; MODULE: env value parsers (PORT / DIMENSIONS / FILENAME)
; MODULE TYPE: Pure | SUBSYSTEM: boot
; ARCH: x86_64 NASM | ABI: System V AMD64
; ==============================================================================
; PURPOSE: 
; INPUTS: 
; OUTPUTS: 
; CLOBBERS: 
; PRESERVED: 
; DEPENDS: 
; PURPOSE: Match "TOR_xxx=" suffixes after the BLOCKVEC qword gate and validate the values. Invalid PORT/DIMENSIONS terminate the process (exit 1) so a bad deployment never reaches the serving plane.
; INPUTS: try_parse_* : RDI -> env string start ("BLOCKVEC..." full name)
; OUTPUTS: RAX = 1 if this variable was consumed, 0 if the suffix did not match
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R9 (via parse_u64_nul), FLAGS
; PRESERVED: RBX, RBP, R12-R15
; DEPENDS: Alignment: not required Externs: parse_u64_nul, boot_fatal (boot_env_value.asm)
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern parse_u64_nul
extern boot_fatal
extern cfg_port, cfg_port_net
extern cfg_dimensions
extern cfg_filename_ptr, cfg_filename_len

global try_parse_port
global try_parse_dimensions
global try_parse_filename

section .rodata
msg_dim_invalid: db "blockvector: fatal: BLOCKVECTOR_DIMENSIONS must be numeric, > 0, <= 4096 and a multiple of 32", 10
msg_dim_invalid_len equ $ - msg_dim_invalid

msg_port_invalid: db "blockvector: fatal: BLOCKVECTOR_PORT must be numeric in 1..65535", 10
msg_port_invalid_len equ $ - msg_port_invalid

section .text

; ---------------------------------------------------------------------------
; try_parse_port: optional ':' prefix (Go ListenAndServe style, v1 compatible),
; strict digits, then immediate htons (ROL AX, 8) for sockaddr_in binding.
; ---------------------------------------------------------------------------
try_parse_port:
    mov  rax, "TOR_PORT"
    cmp  [rdi+8], rax
    jne  .no
    cmp  byte [rdi+16], '='
    jne  .no
    lea  rsi, [rdi+17]
    cmp  byte [rsi], ':'
    jne  .parse
    inc  rsi
.parse:
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    test rax, rax                     ; port 0 is invalid
    jz   .fatal
    cmp  rax, 65535
    ja   .fatal
    mov  [cfg_port], ax               ; host order
    rol  ax, 8                        ; htons: byte swap in place
    mov  [cfg_port_net], ax           ; network order for bind()
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_port_invalid
    mov  esi, msg_port_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_dimensions: numeric, > 0, <= MAX_DIMENSIONS, multiple of 32
; (AVX2 lane width). No silent fallback: bad geometry kills the boot.
; ---------------------------------------------------------------------------
try_parse_dimensions:
    mov  rax, "TOR_DIME"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, [rdi+16]                ; "NSIONS=" (7 bytes) + 1 beyond
    shl  rax, 8                       ; keep only the low 7 bytes
    shr  rax, 8
    mov  rcx, "NSIONS="
    cmp  rax, rcx
    jne  .no
    lea  rsi, [rdi+23]
    call parse_u64_nul
    test edx, edx
    jnz  .fatal
    test rax, rax
    jz   .fatal
    cmp  rax, MAX_DIMENSIONS
    ja   .fatal
    test al, AVX2_LANE_WIDTH - 1
    jnz  .fatal
    mov  [cfg_dimensions], rax
    mov  eax, 1
    ret
.fatal:
    mov  edi, msg_dim_invalid
    mov  esi, msg_dim_invalid_len
    mov  edx, 1
    call boot_fatal
.no:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; try_parse_filename: stores the NUL-terminated path pointer (envp area lives
; for the whole process) plus its length for openat in Story 2.2.
; ---------------------------------------------------------------------------
try_parse_filename:
    mov  rax, "TOR_FILE"
    cmp  [rdi+8], rax
    jne  .no
    mov  rax, [rdi+16]                ; "NAME=" (5 bytes) + 3 beyond
    shl  rax, 24                      ; keep only the low 5 bytes
    shr  rax, 24
    mov  rcx, "NAME="
    cmp  rax, rcx
    jne  .no
    lea  rsi, [rdi+21]
    mov  [cfg_filename_ptr], rsi
    xor  ecx, ecx
.len:
    cmp  byte [rsi + rcx], 0
    je   .done
    inc  ecx
    jmp  .len
.done:
    mov  [cfg_filename_len], rcx
    mov  eax, 1
    ret
.no:
    xor  eax, eax
    ret
