; ==============================================================================
; FILE: id_index_mutate.asm
; MODULE: id_index_put / id_index_delete (open-addressed id -> slot map)
; MODULE TYPE: Pure
; SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Mutation half of the Story 3.1 id index (init/lookup in id_index.asm).
;   put updates an existing key or inserts into the first tombstone seen
;   (else the first empty entry); delete tombstones the matching key so
;   probing chains remain intact.
;
; INPUTS:
;   put    : RDI = table, RSI = mask, RDX = id, ECX = slot
;   delete : RDI = table, RSI = mask, RDX = id
;
; OUTPUTS & FLAGS:
;   put    : RAX = 0 inserted or updated / 1 full
;   delete : RAX = removed slot / -1 when absent
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, R8-R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX, RBP, R12-R15, RCX, RSI, RDX, RDI
;
; STACK & DEPENDENCIES:
;   Alignment: not required (leaf, no calls)
;   Externs: None
; ==============================================================================
BITS 64
default rel

%include "config.inc"

global id_index_put
global id_index_delete

ID_HASH_MULT equ 0x9E3779B97F4A7C15

section .text

; ---------------------------------------------------------------------------
; id_index_put: update an existing key, otherwise insert into the first
; tombstone seen (or the first empty entry).
; ---------------------------------------------------------------------------
id_index_put:
    mov  r8, rdx
    mov  rax, ID_HASH_MULT
    imul r8, rax
    and  r8, rsi
    xor  r9d, r9d                     ; probes
    mov  r10, -1                      ; first tombstone index
.probe:
    mov  rax, r8
    shl  rax, 4
    add  rax, rdi
    mov  r11d, [rax + ID_STATE]
    test r11d, r11d
    jz   .insert
    cmp  r11d, ID_STATE_USED
    jne  .tomb
    cmp  qword [rax + ID_KEY], rdx
    je   .update
    jmp  .next
.tomb:
    cmp  r10, -1
    jne  .next
    mov  r10, r8                      ; remember the first reusable slot
.next:
    inc  r8
    and  r8, rsi
    inc  r9d
    lea  r11, [rsi + 1]
    cmp  r9, r11
    jae  .full
    jmp  .probe
.insert:
    cmp  r10, -1
    je   .ins_here
    mov  r8, r10
    mov  rax, r8
    shl  rax, 4
    add  rax, rdi
.ins_here:
    mov  qword [rax + ID_KEY], rdx
    mov  dword [rax + ID_SLOT], ecx
    mov  dword [rax + ID_STATE], ID_STATE_USED
    xor  eax, eax
    ret
.update:
    mov  dword [rax + ID_SLOT], ecx
    xor  eax, eax
    ret
.full:
    mov  eax, 1
    ret

; ---------------------------------------------------------------------------
; id_index_delete: tombstone the matching key; the chain stays searchable.
; ---------------------------------------------------------------------------
id_index_delete:
    mov  r8, rdx
    mov  rax, ID_HASH_MULT
    imul r8, rax
    and  r8, rsi
    xor  r9d, r9d
.probe:
    mov  rax, r8
    shl  rax, 4
    add  rax, rdi
    mov  r11d, [rax + ID_STATE]
    test r11d, r11d
    jz   .miss
    cmp  r11d, ID_STATE_USED
    jne  .next
    cmp  qword [rax + ID_KEY], rdx
    je   .hit
.next:
    inc  r8
    and  r8, rsi
    inc  r9d
    lea  r11, [rsi + 1]
    cmp  r9, r11
    jae  .miss
    jmp  .probe
.hit:
    mov  dword [rax + ID_STATE], ID_STATE_TOMB
    mov  eax, [rax + ID_SLOT]
    ret
.miss:
    mov  rax, -1
    ret
