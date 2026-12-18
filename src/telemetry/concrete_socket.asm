; ==============================================================================
; FILE: concrete_socket.asm
; MODULE: init_concrete_socket (non-blocking UDP wake-up endpoint)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.2: create the single SOCK_DGRAM|SOCK_NONBLOCK|SOCK_CLOEXEC socket
;   used to poke Concrete's local IPC socket at 127.0.0.1:(CONCRETE_PORT+1)
;   after each "BVM2" slot commit. The sockaddr_in is prebuilt once so the
;   publish path is a naked MSG_DONTWAIT sendto. A socket failure exits 5.
;
; INPUTS: None (reads g_concrete_port from boot_env_concrete.asm)
; OUTPUTS & FLAGS: g_concrete_udp_fd (dd) and g_concrete_target (16 B)
;   published; never returns on failure
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R11, FLAGS | PRESERVED: RBX, RBP, R12-R15
; STACK & DEPENDENCIES: Alignment not required (one call, no pushes)
;   Externs: boot_fatal, g_concrete_port
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern boot_fatal
extern g_concrete_port

global init_concrete_socket
global g_concrete_udp_fd
global g_concrete_target

section .rodata
msg_sock: db "blockvector: fatal: cannot create the Concrete wake-up UDP socket", 10
msg_sock_len equ $ - msg_sock

section .bss
alignb 8
g_concrete_udp_fd: resd 1
g_concrete_target: resb 16           ; sockaddr_in {AF_INET, PORT+1, 127.0.0.1}

section .text

; ---------------------------------------------------------------------------
; init_concrete_socket: one UDP socket, one immutable destination.
; ---------------------------------------------------------------------------
init_concrete_socket:
    mov  edi, AF_INET
    mov  esi, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC
    xor  edx, edx
    DO_SYS_SOCKET
    cmp  rax, SYS_ERR_MIN
    jae  .fail
    mov  [g_concrete_udp_fd], eax
    mov  word [g_concrete_target], AF_INET
    mov  eax, [g_concrete_port]
    inc  eax                         ; PORT + 1
    rol  ax, 8                       ; htons
    mov  [g_concrete_target + 2], ax
    mov  dword [g_concrete_target + 4], DEFAULT_PUBSUB_IP ; 127.0.0.1
    mov  qword [g_concrete_target + 8], 0
    ret
.fail:
    mov  edi, msg_sock
    mov  esi, msg_sock_len
    mov  edx, CONCRETE_EXIT_CONFIG
    call boot_fatal
