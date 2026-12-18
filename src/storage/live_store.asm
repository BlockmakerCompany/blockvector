; ==============================================================================
; FILE: live_store.asm
; MODULE: init_live_store (writable slab + persisted id/state arrays)
; MODULE TYPE: Syscall-IO | SUBSYSTEM: storage
; ARCH / DIALECT: x86_64 NASM | CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Live boot (BLOCKVECTOR_MAX_VECTORS > 0): create/extend the dataset file to
;   [64B header][MAX*dims slab][MAX*8 ids][MAX states] and map it
;   PROT_READ|PROT_WRITE MAP_SHARED. Header + side arrays make SIGKILL
;   recovery (3.2) and hot snapshots (3.3) deterministic.
;
; INPUTS:     None (reads cfg_filename_ptr, cfg_max_vectors, cfg_dimensions)
; OUTPUTS:    RAX = 0; g_dataset_ptr = slab base, g_slot_ids / g_slot_state
;             published, g_dat_fd kept open for snapshot commits; exit 2 on fault
; CLOBBERS:   RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS
; PRESERVED:  RBX, R12-R15
; STACK:      5 callee pushes keep RSP 16-aligned before every call
; EXTERNS:    boot_fatal, init_live_index, cfg_* + dataset globals
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern boot_fatal
extern init_live_index
extern cfg_filename_ptr
extern cfg_max_vectors
extern cfg_dimensions
extern g_dataset_ptr
extern g_dataset_bytes
extern g_vector_count
extern g_map_ptr
extern g_map_bytes

global init_live_store
global g_total_slots
global g_store_lock
global g_slot_ids
global g_slot_state
global g_dat_fd

section .rodata
msg_live_open: db "blockvector: fatal: cannot create/open the writable dataset slab", 10
msg_live_open_len equ $ - msg_live_open
msg_live_size: db "blockvector: fatal: cannot size the writable dataset slab", 10
msg_live_size_len equ $ - msg_live_size
msg_live_map:  db "blockvector: fatal: sys_mmap failed on the writable dataset slab", 10
msg_live_map_len equ $ - msg_live_map

section .bss
alignb 64
g_store_lock:      resd 1                   ; mutation spinlock (WAL + slab)
alignb 8
g_total_slots:     resd 1                   ; reserved slots (append cursor)
g_dat_fd:          resd 1                   ; dataset fd (snapshot commits)
g_slot_ids:        resq 1                   ; persisted id per slot
g_slot_state:      resq 1                   ; persisted live byte per slot
stat_buf:          resb 144                 ; struct stat (st_size at +48)

section .text

; ---------------------------------------------------------------------------
; init_live_store: R12 = fd, R13 = slab bytes, R15 = whole-file bytes.
; ---------------------------------------------------------------------------
init_live_store:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  edi, AT_FDCWD                ; openat(AT_FDCWD, cfg_filename, RW)
    mov  rsi, [cfg_filename_ptr]
    mov  edx, O_RDWR | O_CREAT
    mov  r10d, OPEN_MODE_RW
    DO_SYS_OPENAT
    cmp  rax, SYS_ERR_MIN
    jae  .open_fail
    mov  r12d, eax
    mov  [g_dat_fd], eax
    mov  eax, [cfg_max_vectors]       ; slab = MAX_VECTORS * dims
    mov  ecx, [cfg_dimensions]
    imul rax, rcx
    mov  r13, rax
    mov  r14d, [cfg_max_vectors]
    lea  r15, [r14 + r14*8]           ; ids (8B) + states (1B) per slot
    add  r15, r13
    add  r15, SNAP_HDR_SIZE
    mov  edi, r12d                   ; fstat: extend sparsely when smaller
    lea  rsi, [stat_buf]
    DO_SYS_FSTAT
    cmp  rax, SYS_ERR_MIN
    jae  .size_fail
    cmp  qword [stat_buf + 48], r15
    jae  .map
    mov  edi, r12d
    mov  rsi, r15
    DO_SYS_FTRUNCATE
    cmp  rax, SYS_ERR_MIN
    jae  .size_fail
.map:
    xor  edi, edi                     ; mmap(NULL, total, RW, SHARED, fd, 0)
    mov  rsi, r15
    mov  edx, PROT_READ | PROT_WRITE
    mov  r10d, MAP_SHARED
    mov  r8d, r12d
    xor  r9d, r9d
    DO_SYS_MMAP
    cmp  rax, SYS_ERR_MIN
    jae  .map_fail
    mov  [g_map_ptr], rax
    mov  [g_map_bytes], r15
    lea  rcx, [rax + SNAP_HDR_SIZE]    ; header stays at offset 0
    mov  [g_dataset_ptr], rcx
    mov  [g_dataset_bytes], r13
    mov  qword [g_vector_count], 0
    lea  rdx, [rcx + r13]             ; id array right after the slab
    mov  [g_slot_ids], rdx
    lea  rdx, [rdx + r14*8]           ; state bytes after the ids
    mov  [g_slot_state], rdx
    call init_live_index              ; index / tombstones / WAL
    xor  eax, eax
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret

.open_fail:
    mov  edi, msg_live_open
    mov  esi, msg_live_open_len
    mov  edx, 2
    call boot_fatal
.size_fail:
    mov  edi, msg_live_size
    mov  esi, msg_live_size_len
    mov  edx, 2
    call boot_fatal
.map_fail:
    mov  edi, msg_live_map
    mov  esi, msg_live_map_len
    mov  edx, 2
    call boot_fatal
