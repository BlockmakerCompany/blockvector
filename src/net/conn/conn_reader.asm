; ==============================================================================
; FILE: conn_reader.asm
; MODULE: client_readable (RX cage accumulation + request dispatch)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: net/conn
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   One read() per level-triggered EPOLLIN into the fd's 64KB cage slot,
;   mirroring the cursor into conn_meta. Enforces the Story 4.2 header
;   ceiling (431), waits for terminator + Content-Length, negotiates bounded
;   keep-alive and marks BODY/WRITE before routing.
;
; INPUTS: RDI = client fd
; OUTPUTS: RAX = 0; the fd is closed on EOF/error/dispatch/overflow
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11
; PRESERVED: RBX (fd), R12 (len), R13 (cage), R14 (budget), R15 (hdr end)
; STACK: 5 pushes + 8 keep RSP 16-aligned
; EXTERNS: find_header_end, parse_content_length, route_api, send_400,
;          send_431, conn_* helpers (conn_meta), keepalive_scan
; ==============================================================================BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern find_header_end
extern parse_content_length
extern route_api
extern send_400
extern send_431
extern conn_meta
extern conn_rx_cage
extern conn_rx_len
extern conn_meta_new_request
extern conn_meta_touch
extern conn_mark_body
extern conn_mark_dispatch
extern conn_negotiate_keepalive
extern conn_release
extern header_wants_keepalive

global client_readable
section .text

; ---------------------------------------------------------------------------
; client_readable: append -> mirror -> frame -> (partial: wait) -> route.
; ---------------------------------------------------------------------------
client_readable:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 8
    mov  ebx, edi                        ; fd
    call conn_meta_new_request           ; IDLE -> HDR on fresh bytes
    movzx r12d, word [conn_rx_len + rbx*2]
    lea  r13, [conn_rx_cage]
    mov  rax, rbx
    shl  rax, 16
    add  r13, rax                        ; R13 = cage slot base
    mov  r14d, RX_SLOT_SIZE
    sub  r14d, r12d                      ; remaining budget
    xor  eax, eax                        ; SYS_read = 0
    mov  edi, ebx
    lea  rsi, [r13 + r12]                 ; append position
    mov  rdx, r14
    syscall
    cmp  rax, SYS_ERR_MIN
    jae  .read_err
    test rax, rax
    jz   .close                          ; EOF: peer gone
    add  r12d, eax                        ; len += n
    mov  [conn_rx_len + rbx*2], r12w
    mov  edi, ebx
    call conn_meta_touch                 ; resets every deadline
    mov  eax, ebx
    shl  rax, 5
    lea  rdx, [conn_meta]
    mov  [rdx + rax + CM_RX_LEN], r12d    ; watchdog mirror
    mov  rdi, r13
    mov  rsi, r12
    call find_header_end
    cmp  rax, -1
    jne  .have_hdr
    cmp  r12d, MAX_HEADER_BYTES
    ja   .hdr_too_large                   ; slowloris without terminator
    cmp  r12d, RX_SLOT_SIZE               ; no terminator and cage full
    jb   .out                            ; wait for more chunks
    jmp  .bad_req
.have_hdr:
    mov  r15, rax                        ; header-end offset
    cmp  r15, MAX_HEADER_BYTES
    ja   .hdr_too_large
    mov  rdi, r13
    mov  rsi, r15
    call parse_content_length
    cmp  rax, -2
    je   .bad_req
    cmp  rax, RX_SLOT_SIZE                ; CL can never fit the cage
    ja   .bad_req
    mov  rdx, r12
    sub  rdx, r15                        ; body bytes already received
    cmp  rdx, rax
    jb   .partial
    lea  rsi, [r15 + rax]                 ; consumed request bytes
    mov  edi, ebx
    call conn_mark_dispatch
    mov  rdi, r13
    mov  rsi, r15
    call header_wants_keepalive
    mov  esi, eax
    mov  edi, ebx
    call conn_negotiate_keepalive
    mov  rdi, r13                        ; route: request start / len / body
    mov  esi, r12d
    lea  rdx, [r13 + r15]                 ; body pointer
    mov  rcx, r12
    sub  rcx, r15                        ; body length
    mov  r8d, ebx
    call route_api                       ; handler answers (owns fd fate)
    jmp  .out
.partial:
    lea  rsi, [r15 + rax]
    mov  edi, ebx
    call conn_mark_body                  ; body still dripping: wait
    jmp  .out
.hdr_too_large:
    mov  edi, ebx
    call send_431                        ; strict 4KB header ceiling
    jmp  .out
.bad_req:
    mov  edi, ebx
    call send_400                        ; static 400 + close
    jmp  .out
.read_err:
    cmp  eax, -EAGAIN                    ; spurious level event: just re-arm
    je   .out
.close:
    mov  edi, ebx
    call conn_release                    ; drop the admission slot and the fd
.out:
    xor  eax, eax
    add  rsp, 8
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
