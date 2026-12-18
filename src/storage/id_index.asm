; ==============================================================================
; FILE: id_index.asm
; MODULE: id_index_init / id_index_lookup (open-addressed id -> slot map)
; MODULE TYPE: Pure
; SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Fixed-capacity, zero-allocation hash table resolving external uint64
;   vector ids to internal dataset slot indices (Story 3.1). Linear probing
;   over a power-of-two table; entries are 16 bytes {key u64, slot u32,
;   state u32}. Mutation entry points live in id_index_mutate.asm.
;
; INPUTS:
;   init   : RDI = table, ESI = capacity (power of two)
;   lookup : RDI = table, RSI = mask (capacity-1), RDX = id
;
; OUTPUTS & FLAGS:
;   init   : none (table zeroed)
;   lookup : RAX = slot / -1 when absent
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, RCX, R8-R11, FLAGS (init also RDI)
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15, RSI, RDX, RDI (lookup)
;
; STACK & DEPENDENCIES:
;   Alignment: not required (leaf, no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "config.inc"

global id_index_init
global id_index_lookup

; Odd 64-bit multiplicative hash: low bits of the product still mix well with
; a power-of-two mask (Fibonacci hashing constant).
ID_HASH_MULT equ 0x9E3779B97F4A7C15

section .text

; ---------------------------------------------------------------------------
; id_index_init: zero capacity * 16 bytes; state 0 means empty.
; ---------------------------------------------------------------------------
id_index_init:
    mov  ecx, esi
    shl  ecx, 4                       ; capacity * ID_ENTRY_SIZE
    xor  eax, eax
    rep  stosb
    ret

; ---------------------------------------------------------------------------
; id_index_lookup: probe until an EMPTY state proves absence.
; ---------------------------------------------------------------------------
id_index_lookup:
    mov  r8, rdx
    mov  rax, ID_HASH_MULT
    imul r8, rax
    and  r8, rsi                      ; start index
    xor  r9d, r9d                     ; probes
.loop:
    mov  rax, r8
    shl  rax, 4
    add  rax, rdi                     ; entry pointer
    mov  r10d, [rax + ID_STATE]
    test r10d, r10d
    jz   .miss
    cmp  r10d, ID_STATE_USED
    jne  .next                        ; tombstone: keep probing
    cmp  qword [rax + ID_KEY], rdx
    je   .hit
.next:
    inc  r8
    and  r8, rsi
    inc  r9d
    lea  r10, [rsi + 1]               ; capacity
    cmp  r9, r10
    jae  .miss                        ; defensive bound (table never full)
    jmp  .loop
.hit:
    mov  eax, [rax + ID_SLOT]
    ret
.miss:
    mov  rax, -1
    ret
