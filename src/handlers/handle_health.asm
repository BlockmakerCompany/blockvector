; ==============================================================================
; FILE: handle_health.asm
; MODULE: handle_live / handle_ready
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: handlers
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Kubernetes-style health probes. Live is a static 200 (process alive).
;   Ready answers 200 only while the dataset is mapped and the reactor pool
;   is initialized (Story 2.8 adds the shutdown-flag 503 transition).
;
; INPUTS:
;   handle_live  : R8D = client fd
;   handle_ready : R8D = client fd
;
; OUTPUTS & FLAGS:
;   None; responds and closes the fd
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R11
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (fd)
;
; STACK & DEPENDENCIES:
;   Alignment: not required (pushed callee-saved, balanced)
;   Externs: send_static, g_dataset_ptr, g_worker_count
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"
%include "http_errors.inc"

extern send_static
extern send_error_kind
extern g_dataset_ptr
extern g_worker_count
extern g_shutdown_flag
extern g_recovery_complete
extern conn_release
extern g_active_conns
extern g_cfg_max_conns

global handle_live
global handle_ready

section .rodata
resp_live: db "HTTP/1.1 200 OK", 13, 10, "Content-Type: application/json", 13, 10
       db "Content-Length: 18", 13, 10, "Connection: close", 13, 10, 13, 10
       db `{"status":"alive"}`
resp_live_len equ $ - resp_live

resp_ready_ok: db "HTTP/1.1 200 OK", 13, 10, "Content-Type: application/json", 13, 10
           db "Content-Length: 18", 13, 10, "Connection: close", 13, 10, 13, 10
           db `{"status":"ready"}`
resp_ready_ok_len equ $ - resp_ready_ok

section .text

; ---------------------------------------------------------------------------
; handle_live: the process is executing this code, so it is alive.
; ---------------------------------------------------------------------------
handle_live:
    push rbx
    mov  ebx, r8d
    mov  edi, ebx
    lea  rsi, [resp_live]
    mov  edx, resp_live_len
    call send_static
    mov  edi, ebx
    call conn_release
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; handle_ready: readiness gate = dataset mapped AND reactor pool sized.
; ---------------------------------------------------------------------------
handle_ready:
    push rbx
    mov  ebx, r8d
    cmp  dword [g_shutdown_flag], 0    ; draining -> 503 immediately (2.8)
    jne  .not_ready
    cmp  qword [g_recovery_complete], 0 ; Story 3.2: WAL replay finished?
    je   .not_ready
    cmp  qword [g_dataset_ptr], 0     ; dataset mapped by Story 2.2?
    je   .not_ready
    cmp  dword [g_worker_count], 0    ; reactor pool initialized?
    je   .not_ready
    mov  eax, [g_active_conns]        ; Story 4.3: saturated -> not ready
    cmp  eax, [g_cfg_max_conns]
    jae  .not_ready
    mov  edi, ebx
    lea  rsi, [resp_ready_ok]
    mov  edx, resp_ready_ok_len
    call send_static
    mov  edi, ebx
    call conn_release
    pop  rbx
    ret
.not_ready:
    mov  edi, ebx
    mov  esi, ERRK_UNAVAILABLE
    xor  edx, edx
    call send_error_kind             ; uniform JSON envelope + fd fate
    pop  rbx
    ret
