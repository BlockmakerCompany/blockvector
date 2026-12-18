; ==============================================================================
; FILE: sharding.asm
; MODULE: compute_vector_shard (deterministic shared-nothing partitioner)
; MODULE TYPE: Pure
; SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 7.1: map a 64-bit vector id to its owning shard with the Castagnoli
;   hardware checksum. The id is hashed as 8 little-endian bytes
;   (init 0xFFFFFFFF, final NOT) exactly like `crc32c(struct.pack("<Q", id))`
;   and the unsigned 32-bit digest is reduced modulo the shard count, so
;   sequential or power-of-two keys spread uniformly with no lookup table.
;   The aarch64 mirror uses CRC32CX with the same convention.
;
;   Single-node fast path: when SHARD_COUNT <= 1 the function returns shard 0
;   without touching the CRC unit or the divider.
;
; INPUTS:
;   RDI = vector id (u64)
;
; OUTPUTS & FLAGS:
;   EAX = owner shard in [0, g_cfg_shard_count - 1]; FLAGS clobbered
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, RDX, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, RSI, RDI, R8-R15
;
; STACK & DEPENDENCIES:
;   Alignment: not required (leaf, no calls)
;   Externs: g_cfg_shard_count (boot_env_shard.asm)
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern g_cfg_shard_count

global compute_vector_shard

section .text

; ---------------------------------------------------------------------------
; compute_vector_shard: hash then modulo; never divides when count <= 1.
; ---------------------------------------------------------------------------
compute_vector_shard:
    mov  eax, [g_cfg_shard_count]
    cmp  eax, 1
    jbe  .single                     ; standalone: no CRC, no DIV
    mov  eax, 0xFFFFFFFF             ; standard CRC32C seed
    crc32 rax, rdi                   ; 8 LE bytes of the id
    not  eax                         ; final complement (low 32 bits)
    mov  ecx, [g_cfg_shard_count]
    xor  edx, edx
    div  ecx                         ; EAX = quotient, EDX = owner shard
    mov  eax, edx
    ret
.single:
    xor  eax, eax
    ret
