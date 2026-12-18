; ==============================================================================
; FILE: rx_cage.asm
; MODULE: accept_ready (admission + Fixed-Slot RX Cage storage)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: net
; ARCH: x86_64 NASM | ABI: System V AMD64
; ==============================================================================
; PURPOSE: Drain the listener: accept4 -> admission ceiling (503) -> fd
;   ceiling (400) -> conn_meta init + socket timeouts -> epoll register.
;   Owns the 256 x 64KB .bss cage base and its u16 cursor; the request read
;   path lives in net/conn/conn_reader.asm.
; INPUTS: accept_ready: RDI=listener, RSI=epfd, EDX=reactor id
; OUTPUTS: RAX=0; the accepted fds are registered (or rejected and closed)
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11
; PRESERVED: RBX (fd), R12 (listener), R13 (epfd)
; DEPENDS: conn_admit/conn_release, conn_meta_init, conn_set_socket_timeouts,
;          send_503_busy, send_400_unadmitted; RSP padded to 16
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern conn_admit
extern conn_release
extern conn_meta_init
extern conn_set_socket_timeouts
extern send_503_busy
extern send_400_unadmitted

global accept_ready
global conn_rx_cage
global conn_rx_len

section .bss
alignb 64
conn_rx_cage:      resb MAX_CONNS * RX_SLOT_SIZE   ; fd -> 64KB slot (fd << 16)
alignb 2
conn_rx_len:       resw MAX_CONNS                  ; fd -> received cursor

section .text

; accept_ready: drain until EAGAIN; every accepted fd is admitted first.
accept_ready:
    push rbx
    push r12
    push r13
    sub  rsp, 8                       ; 3 pushes + 8 = 32: scratch for the id
    mov  [rsp], rdx                   ; reactor id for conn_meta ownership
    mov  r12d, edi                    ; listener
    mov  r13d, esi                    ; epfd
.acc:
    mov  eax, SYS_accept4
    mov  edi, r12d
    xor  esi, esi                     ; addr = NULL
    xor  edx, edx                     ; addrlen = NULL
    mov  r10d, SOCK_NONBLOCK
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .done                        ; EAGAIN: drain complete
    mov  ebx, eax                     ; fd
    cmp  ebx, MAX_CONNS
    jae  .reject
    call conn_admit                   ; Story 4.1 admission ceiling
    test eax, eax
    jnz  .busy
    mov  word [conn_rx_len + rbx*2], 0  ; fresh cursor
    mov  edi, ebx                      ; Story 4.2 metadata + kernel timeouts
    mov  esi, [rsp]
    call conn_meta_init
    mov  edi, ebx
    call conn_set_socket_timeouts
    sub  rsp, 16                      ; epoll_event {EPOLLIN, data=fd}
    mov  dword [rsp], EPOLLIN
    mov  [rsp+4], rbx
    mov  eax, SYS_epoll_ctl
    mov  edi, r13d
    mov  esi, EPOLL_CTL_ADD
    mov  edx, ebx
    mov  r10, rsp
    syscall
    add  rsp, 16
    cmp  rax, SYS_ERR_MIN
    jae  .ctl_drop                    ; registration failed: free the fd
    jmp  .acc
.ctl_drop:
    mov  edi, ebx
    call conn_release                 ; undo admission + close the fd
    jmp  .acc
.busy:
    mov  edi, ebx
    call send_503_busy                ; static 503 + Retry-After, no cage slot
    jmp  .acc
.reject:
    mov  edi, ebx
    call send_400_unadmitted          ; fd ceiling: never admitted
    jmp  .acc
.done:
    xor  eax, eax
    add  rsp, 8
    pop  r13
    pop  r12
    pop  rbx
    ret
