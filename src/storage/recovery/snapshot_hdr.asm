; ==============================================================================
; FILE: snapshot_hdr.asm
; MODULE: snap_hdr_encode / snap_hdr_validate (64-byte snapshot metadata)
; MODULE TYPE: Pure
; SUBSYSTEM: storage/recovery
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Encode and verify the cache-line header persisted at offset 0 of the
;   dataset file (Story 3.2): magic "BKVD", version, dimensions, snapshot
;   vector count, checkpoint SeqLSN and flags, signed with hardware CRC32C
;   over bytes [4 .. 63]. A fresh file (all zeroes) is reported invalid.
;
; INPUTS:
;   encode   : RDI = 64B buffer, RSI = count, RDX = ckpt_lsn, ECX = flags,
;              R8D = dimensions
;   validate : RDI = 64B buffer, ESI = dimensions, RDX = out {count, ckpt, flags}
;
; OUTPUTS & FLAGS:
;   encode   : RAX = 0
;   validate : EAX = 0 valid / 1 invalid; out[0]=count, out[8]=ckpt, out[16]=flags
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDI, RSI, R9-R11 (encode also RDX/R8), FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15
;
; STACK & DEPENDENCIES:
;   Alignment: one push keeps RSP 16-aligned before calculate_crc32
;   Externs: calculate_crc32 (security.asm)
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern calculate_crc32

global snap_hdr_encode
global snap_hdr_validate

section .text

; ---------------------------------------------------------------------------
; snap_hdr_encode: fill every field, zero the reserved tail, sign with CRC.
; ---------------------------------------------------------------------------
snap_hdr_encode:
    push rbx
    mov  rbx, rdi
    mov  dword [rbx + SNAP_HDR_MAGIC], SNAP_MAGIC
    mov  dword [rbx + SNAP_HDR_VERSION], SNAP_VERSION
    mov  dword [rbx + SNAP_HDR_DIMS], r8d
    mov  qword [rbx + SNAP_HDR_COUNT], rsi
    mov  qword [rbx + SNAP_HDR_CKPT_LSN], rdx
    mov  dword [rbx + SNAP_HDR_FLAGS], ecx
    xor  eax, eax                     ; reserved [36..63] stays deterministic
    mov  qword [rbx + SNAP_HDR_RESERVED], rax
    mov  qword [rbx + SNAP_HDR_RESERVED + 8], rax
    mov  qword [rbx + SNAP_HDR_RESERVED + 16], rax
    mov  qword [rbx + SNAP_HDR_RESERVED + 24], rax
    lea  rdi, [rbx + SNAP_HDR_MAGIC]
    mov  esi, SNAP_HDR_SIZE - SNAP_HDR_MAGIC
    call calculate_crc32
    mov  dword [rbx + SNAP_HDR_CRC], eax
    xor  eax, eax
    pop  rbx
    ret

; ---------------------------------------------------------------------------
; snap_hdr_validate: structural checks first, then the CRC32C signature.
; ---------------------------------------------------------------------------
snap_hdr_validate:
    push rbx
    mov  rbx, rdi
    mov  eax, 1                       ; pessimistic: fresh/corrupt header
    cmp  dword [rbx + SNAP_HDR_MAGIC], SNAP_MAGIC
    jne  .out
    cmp  dword [rbx + SNAP_HDR_VERSION], SNAP_VERSION
    jne  .out
    cmp  dword [rbx + SNAP_HDR_DIMS], esi
    jne  .out
    lea  rdi, [rbx + SNAP_HDR_MAGIC]
    mov  esi, SNAP_HDR_SIZE - SNAP_HDR_MAGIC
    call calculate_crc32
    cmp  eax, dword [rbx + SNAP_HDR_CRC]
    je   .valid
    mov  eax, 1                      ; CRC overwrote the pessimistic code
    jmp  .out
.valid:
    mov  rax, [rbx + SNAP_HDR_COUNT]
    mov  [rdx], rax
    mov  rax, [rbx + SNAP_HDR_CKPT_LSN]
    mov  [rdx + 8], rax
    mov  eax, [rbx + SNAP_HDR_FLAGS]
    mov  [rdx + 16], eax
    xor  eax, eax                     ; valid snapshot header
.out:
    pop  rbx
    ret
