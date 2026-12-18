; ==============================================================================
; FILE: recovery_scan.asm
; MODULE: recover_wal_scan / wal_truncate_to (fixed-stride WAL replay)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: storage/recovery
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Deterministic SIGKILL recovery pass (Story 3.2): truncate a partial tail
;   frame, walk every complete frame in order, verify its CRC32C and opcode,
;   redo frames newer than the snapshot checkpoint and track the highest
;   SeqLSN. A bad CRC on the LAST frame is a torn write (truncate + flush); on
;   an interior frame or a bogus opcode it is media corruption -> exit(4).
;
; INPUTS:  RDI = checkpoint SeqLSN     OUTPUTS: RAX = highest valid SeqLSN
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED: RBX, R12-R15
; STACK: 5 callee pushes keep RSP 16-aligned before every call
; EXTERNS: replay_frame, calculate_crc32, boot_fatal, g_wal_fd, cfg_dimensions
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern replay_frame
extern calculate_crc32
extern boot_fatal
extern g_wal_fd
extern cfg_dimensions

global recover_wal_scan

section .rodata
msg_corrupt: db "blockvector: fatal: WAL corruption in an interior frame (or bad opcode)", 10
msg_corrupt_len equ $ - msg_corrupt
msg_io:      db "blockvector: fatal: WAL recovery I/O failure", 10
msg_io_len equ $ - msg_io

section .bss
alignb 64
rec_buf:  resb WAL_BUF_SIZE             ; one staged frame
rec_stat: resb 144                     ; struct stat (st_size at +48)

section .text
; ---------------------------------------------------------------------------
; recover_wal_scan: R15 = checkpoint, RBX = max SeqLSN, R12 = offset,
; R13 = aligned size, R14 = stride.
; ---------------------------------------------------------------------------
recover_wal_scan:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r15, rdi
    xor  ebx, ebx
    mov  r14, [cfg_dimensions]
    add  r14, WAL_HDR_SIZE            ; stride = 32 + dimensions
    mov  edi, [g_wal_fd]
    lea  rsi, [rec_stat]
    DO_SYS_FSTAT
    cmp  rax, SYS_ERR_MIN
    jae  .io_fail
    mov  r13, [rec_stat + 48]         ; st_size
    mov  rax, r13
    xor  edx, edx
    div  r14
    mov  r13, rax
    imul r13, r14                    ; aligned = floor(size / stride) * stride
    cmp  r13, [rec_stat + 48]         ; torn tail: truncate before any read
    je   .aligned
    mov  edi, [g_wal_fd]
    mov  rsi, r13
    DO_SYS_FTRUNCATE
    mov  edi, [g_wal_fd]
    DO_SYS_FDATASYNC
.aligned:
    mov  edi, [g_wal_fd]              ; rewind for the sequential frame walk
    xor  esi, esi
    xor  edx, edx
    mov  eax, SYS_lseek
    syscall
    xor  r12d, r12d
.frame:
    cmp  r12, r13
    jae  .done
    mov  edi, [g_wal_fd]              ; one staged frame per iteration
    lea  rsi, [rec_buf]
    mov  rdx, r14
    DO_SYS_READ
    cmp  rax, r14
    je   .have
    jmp  .trunc_tail                  ; short read / EINTR: incomplete frame
.have:
    lea  rdi, [rec_buf + 4]           ; CRC32C over everything after the CRC
    mov  rsi, r14
    sub  rsi, 4
    call calculate_crc32
    cmp  eax, dword [rec_buf]
    jne  .crc_bad
    movzx eax, byte [rec_buf + WAL_FRAME_OPCODE]
    cmp  eax, WAL_OP_UPSERT
    je   .op_ok
    cmp  eax, WAL_OP_DELETE
    jne  .corrupt
.op_ok:
    mov  rax, [rec_buf + WAL_FRAME_LSN]
    cmp  rax, rbx
    jbe  .no_max
    mov  rbx, rax
.no_max:
    cmp  rax, r15                    ; already inside the snapshot?
    jbe  .next
    lea  rdi, [rec_buf]
    call replay_frame                ; redo without touching the log
.next:
    add  r12, r14
    jmp  .frame
.crc_bad:
    add  r12, r14
    cmp  r12, r13
    jb   .corrupt                    ; a later frame exists: real corruption
    sub  r12, r14                    ; last frame: torn tail with bad payload
    jmp  .trunc_tail
.corrupt:
    mov  edi, msg_corrupt
    mov  esi, msg_corrupt_len
    mov  edx, RECOVERY_EXIT_CORRUPT
    call boot_fatal                  ; never returns (exit code 4)
.trunc_tail:
    mov  edi, [g_wal_fd]
    mov  rsi, r12
    DO_SYS_FTRUNCATE
    mov  edi, [g_wal_fd]
    DO_SYS_FDATASYNC
.done:
    mov  rax, rbx
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
.io_fail:
    mov  edi, msg_io
    mov  esi, msg_io_len
    mov  edx, 1
    call boot_fatal
