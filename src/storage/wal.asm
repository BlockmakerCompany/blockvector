; ==============================================================================
; FILE: wal.asm
; MODULE: append_wal (fixed-stride append-only Write-Ahead Log)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Serialize one fixed-stride WAL frame (Story 3.1): zero the static
;   `wal_buf`, fill the 32-byte header plus the int8 payload, sign
;   [ +4 .. stride-1 ] with hardware CRC32C, then commit the whole frame with
;   one `sys_write` and a `sys_fdatasync` durability barrier. A cache-line
;   spinlock serializes concurrent reactors.
;
;   Frame: [+0] crc32, [+4] opcode, [+5] flags, [+6] payload_len u16,
;          [+8] SeqLSN u64, [+16] vector_id u64, [+24] reserved u64,
;          [+32] payload (cfg_dimensions bytes).
;
; INPUTS:
;   RDI = opcode (WAL_OP_UPSERT / WAL_OP_DELETE), RSI = vector id,
;   RDX = payload pointer (NULL on delete), RCX = SeqLSN
;
; OUTPUTS & FLAGS:
;   RAX = 0 frame committed / -1 write or fdatasync failure
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, RSI, RDI, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: 5 callee pushes leave RSP 16-aligned before every call
;   Externs: calculate_crc32, cfg_dimensions, g_wal_fd
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern calculate_crc32
extern cfg_dimensions
extern wal_sync_if_needed

global append_wal
global g_wal_fd
global g_wal_lock
global g_next_lsn

section .bss
alignb 64
g_wal_lock:        resd 1                   ; LOCK BTS spinlock
alignb 8
g_wal_fd:          resd 1                   ; opened by wal_open.asm
alignb 64
wal_buf:           resb WAL_BUF_SIZE        ; one staged frame (max 4128 B)

section .data
alignb 8
g_next_lsn:        dq STORE_LSN_FIRST       ; next SeqLSN to assign

section .text

; ---------------------------------------------------------------------------
; append_wal: R12=opcode, R13=id, R14=payload, R15=lsn, RBX=stride.
; ---------------------------------------------------------------------------
append_wal:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  r12, rdi
    mov  r13, rsi
    mov  r14, rdx
    mov  r15, rcx
    mov  rbx, [cfg_dimensions]
    add  rbx, WAL_HDR_SIZE            ; stride = 32 + dimensions
.spin:
    lock bts dword [g_wal_lock], 0
    jnc  .locked
    pause
    jmp  .spin
.locked:
    ; --- 1) sanitize the whole frame (zero padding included in the CRC) ------
    lea  rdi, [wal_buf]
    mov  rcx, rbx
    xor  eax, eax
    cld
    rep  stosb

    ; --- 2) assemble the fixed header at [+4] --------------------------------
    lea  rdi, [wal_buf]
    mov  byte [rdi + 4], r12b         ; opcode
    mov  byte [rdi + 5], WAL_FLAG_STANDARD
    mov  ecx, [cfg_dimensions]        ; payload length = dims on UPSERT
    cmp  r12d, WAL_OP_UPSERT
    je   .len_ok
    xor  ecx, ecx                     ; DELETE: payload length 0
.len_ok:
    mov  word [rdi + 6], cx
    mov  qword [rdi + 8], r15         ; SeqLSN
    mov  qword [rdi + 16], r13        ; vector id
    ; [+24] reserved stays zero from the sanitize pass

    ; --- 3) copy the payload (UPSERT only) ------------------------------------
    test ecx, ecx
    jz   .crc
    test r14, r14
    jz   .crc
    lea  rdi, [wal_buf + WAL_HDR_SIZE]
    mov  rsi, r14
    mov  rcx, [cfg_dimensions]
    rep  movsb

.crc:
    ; --- 4) hardware checksum over everything after the CRC field ------------
    lea  rdi, [wal_buf + 4]
    mov  rsi, rbx
    sub  rsi, 4
    call calculate_crc32
    mov  dword [wal_buf], eax

    ; --- 5) one atomic frame write + durability barrier ----------------------
    mov  edi, [g_wal_fd]
    lea  rsi, [wal_buf]
    mov  rdx, rbx
    DO_SYS_WRITE
    cmp  rax, SYS_ERR_MIN
    jae  .fail
    cmp  rax, rbx                     ; partial frame: never leave a split tail
    jne  .fail
    call wal_sync_if_needed           ; durability barrier (mode is reloadable)
    test eax, eax
    js   .fail
    xor  eax, eax
    jmp  .unlock
.fail:
    mov  eax, -1
.unlock:
    mov  dword [g_wal_lock], 0
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
