; ==============================================================================
; FILE: pubsub_socket.asm
; MODULE: pubsub_send_frame (non-blocking publish state machine)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Push one already-built HTTP frame to La Roca PubSub without ever blocking a
;   reactor: idle -> socket + non-blocking connect; pending -> poll(timeout 0);
;   connected -> one write + a bounded drain of the broker's 200 OK, then the
;   socket is recycled. Any failure is a silent drop retried on the next tick.
;
; INPUTS:
;   None; reads pub_frame_buf/pub_frame_len + g_pubsub_ip/g_pubsub_port_net
;
; OUTPUTS & FLAGS:
;   None; g_pubsub_fd published for the shutdown path
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R8, R9, R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (syscalls only)
;   Externs: pub_frame_buf/pub_frame_len (pubsub_metrics.asm)
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern pub_frame_buf
extern pub_frame_len
extern g_pubsub_ip
extern g_pubsub_port_net

global pubsub_send_frame
global g_pubsub_fd

section .bss
alignb 64
g_pubsub_fd:     resd 1                ; 0 = no socket (idle)
pub_state:       resd 1                ; 0 idle, 1 connecting, 2 connected
sockaddr_in:     resb 16                ; family, port, addr, zero
pollfd:          resd 1                ; pollfd {fd, events, revents}
                 resw 1
                 resw 1

section .text

; ---------------------------------------------------------------------------
; pubsub_send_frame: one attempt per telemetry tick, strictly non-blocking.
; ---------------------------------------------------------------------------
pubsub_send_frame:
    cmp  dword [pub_state], 1
    je   .connecting
    cmp  dword [pub_state], 2
    je   .send
    mov  edi, AF_INET                 ; idle: open the publish socket
    mov  esi, SOCK_STREAM | SOCK_NONBLOCK
    xor  edx, edx
    DO_SYS_SOCKET
    cmp  rax, SYS_ERR_MIN
    jae  .done
    mov  [g_pubsub_fd], eax
    mov  word [sockaddr_in], AF_INET
    mov  ax, [g_pubsub_port_net]
    mov  [sockaddr_in + 2], ax
    mov  eax, [g_pubsub_ip]
    mov  [sockaddr_in + 4], eax
    mov  qword [sockaddr_in + 8], 0
    mov  edi, [g_pubsub_fd]
    lea  rsi, [sockaddr_in]
    mov  edx, 16
    DO_SYS_CONNECT
    cmp  rax, -EINPROGRESS
    je   .pending
    cmp  rax, SYS_ERR_MIN
    jae  .reset
    mov  dword [pub_state], 2
    jmp  .send
.pending:
    mov  dword [pub_state], 1
    jmp  .done
.connecting:
    mov  eax, [g_pubsub_fd]
    mov  [pollfd], eax
    mov  word [pollfd + 4], POLL
    lea  rdi, [pollfd]
    mov  esi, 1
    xor  edx, edx                     ; timeout 0: never blocks
    DO_SYS_POLL
    test eax, eax
    jz   .done
    test word [pollfd + 6], POLL
    jz   .reset
    mov  dword [pub_state], 2
.send:
    mov  r8, [pub_frame_len]
    mov  edi, [g_pubsub_fd]
    lea  rsi, [pub_frame_buf]
    mov  rdx, r8                     ; write count comes from RDX
    DO_SYS_WRITE
    cmp  rax, SYS_ERR_MIN
    jae  .reset
    cmp  rax, r8
    jb   .reset
    mov  edi, [g_pubsub_fd]           ; drain the broker's small 200 OK
    lea  rsi, [pub_frame_buf]
    mov  edx, 64
    xor  eax, eax                    ; SYS_read
    syscall
    call .close_reset
    jmp  .done
.reset:
    call .close_reset
.done:
    ret

; ---------------------------------------------------------------------------
; close_reset: close the socket and return to idle.
; ---------------------------------------------------------------------------
.close_reset:
    mov  eax, [g_pubsub_fd]
    test eax, eax
    jz   .no_fd
    mov  edi, eax
    DO_SYS_CLOSE
    mov  dword [g_pubsub_fd], 0
.no_fd:
    mov  dword [pub_state], 0
    ret
