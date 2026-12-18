; ==============================================================================
; FILE: recovery.asm
; MODULE: recover_storage_state (boot-time snapshot + WAL reconciliation)
; MODULE TYPE: Orchestration | SUBSYSTEM: storage/recovery
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 3.2 entry point, called after the live slab/WAL are mapped and before
;   any socket binds: validate the snapshot header, rebuild the index and
;   tombstones from the persisted id/state arrays, replay newer WAL frames,
;   publish g_next_lsn and only then raise g_recovery_complete so readiness
;   never reports 200 on a half-recovered store.
;
; INPUTS:     None (reads the mapped header + side arrays)
; OUTPUTS:    RAX = 0; g_recovery_complete = 1 (0 while running)
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      3 callee pushes keep RSP 16-aligned before every call
; EXTERNS:    snap_hdr_validate, rebuild_index, salvage_snapshot,
;             recover_wal_scan, wal_truncate_to, snap_commit
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern snap_hdr_validate
extern rebuild_index
extern salvage_snapshot
extern recover_wal_scan
extern wal_truncate_to
extern snap_commit
extern cfg_dimensions
extern g_map_ptr
extern g_next_lsn
extern g_vector_count

global recover_storage_state
global g_recovery_complete

section .data
alignb 8
g_recovery_complete: dq 1                 ; read-only boots never run recovery

section .bss
alignb 8
snap_out: resq 2                          ; {count, ckpt_lsn}
snap_flags: resd 1                        ; contiguous: out[16] = flags

section .text

; ---------------------------------------------------------------------------
; recover_storage_state: R12 = snapshot count, R13 = checkpoint LSN,
; EBX = 1 when the header must be re-signed after replay.
; ---------------------------------------------------------------------------
recover_storage_state:
    push rbx
    push r12
    push r13
    mov  qword [g_recovery_complete], 0
    mov  rdi, [g_map_ptr]              ; 64B header at offset 0
    mov  esi, [cfg_dimensions]
    lea  rdx, [snap_out]
    call snap_hdr_validate
    test eax, eax
    jz   .have_snapshot
    call salvage_snapshot             ; torn/absent header: trust state bytes
    mov  r12, rax
    xor  r13d, r13d                   ; replay every frame (id keyed redo)
    mov  ebx, 1
    jmp  .rebuild
.have_snapshot:
    mov  r12, [snap_out]
    mov  r13, [snap_out + 8]
    xor  ebx, ebx
.rebuild:
    mov  rdi, r12
    call rebuild_index                ; index + tombstones from id/state arrays
    mov  rdi, r13
    call recover_wal_scan             ; RAX = highest SeqLSN seen
    cmp  rax, r13
    jae  .max_ok
    mov  rax, r13
.max_ok:                              ; RAX = last committed SeqLSN
    lea  rcx, [rax + 1]
    mov  [g_next_lsn], rcx           ; next frame continues the LSN sequence
    test ebx, ebx
    jz   .clean
    mov  rdi, [g_vector_count]       ; salvage path: re-sign the snapshot from
    mov  rsi, rax                    ; the post-replay state, then drop a WAL
    xor  edx, edx                    ; that is now fully contained in it
    call snap_commit
    test rax, rax
    js   .ready                      ; header not durable: keep the WAL
    xor  edi, edi
    call wal_truncate_to
    jmp  .ready
.clean:
    cmp  rax, r13                    ; nothing newer than the checkpoint: the
    ja   .ready                     ; log is redundant, reclaim it
    xor  edi, edi
    call wal_truncate_to
.ready:
    mov  qword [g_recovery_complete], 1
    xor  eax, eax
    pop  r13
    pop  r12
    pop  rbx
    ret
