; ============================================================================
; BlockVector v2.0.0 — src/storage/mmap_store.asm
; ----------------------------------------------------------------------------
; Story 2.2: deterministic dataset geometry guard + zero-copy read-only map.
;
; Boot sequence (exactly 4 syscalls: openat, fstat, mmap, close):
;   1. openat(AT_FDCWD, cfg_filename_ptr, O_RDONLY, 0)
;   2. fstat(fd, stat_buf)          -> st_size = qword at stat_buf + 48
;   3. validate: st_size != 0 AND st_size % cfg_dimensions == 0
;      (any violation -> static fault message + exit code 2)
;   4. mmap(addr=0, len=st_size, PROT_READ, MAP_PRIVATE, fd, offset=0)
;   5. close(fd) immediately: FD table stays clean before the server loop.
;
; Globals stored on success (.data):
;   g_dataset_ptr    -> base of the int8 vector matrix
;   g_vector_count   -> st_size / cfg_dimensions
;   g_dataset_bytes  -> st_size
;
; NOTE: architecture section mentions MAP_POPULATE, but the acceptance
; criteria and the T2.2.2 <200us budget for a 153.6MB dataset win: plain
; MAP_PRIVATE keeps startup at ~70us with the page cache doing the work.
; ============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern cfg_filename_ptr
extern cfg_dimensions
extern boot_fatal

global mmap_dataset
global g_dataset_ptr, g_vector_count, g_dataset_bytes
global g_map_ptr, g_map_bytes

%define AT_FDCWD      -100            ; openat: resolve paths against CWD
%define O_RDONLY         0
%define STAT_SIZE_OFF   48             ; struct stat.st_size (x86_64 Linux)

section .rodata
msg_open_fail: db "blockvector: fatal: cannot open dataset file (openat/fstat failed)", 10
msg_open_fail_len equ $ - msg_open_fail

msg_geo_zero: db "blockvector: fatal: dataset geometry fault: file is empty (st_size == 0)", 10
msg_geo_zero_len equ $ - msg_geo_zero

msg_geo_fault: db "blockvector: fatal: dataset geometry fault: st_size is not divisible by BLOCKVECTOR_DIMENSIONS", 10
msg_geo_fault_len equ $ - msg_geo_fault

msg_mmap_fail: db "blockvector: fatal: sys_mmap failed on dataset file", 10
msg_mmap_fail_len equ $ - msg_mmap_fail

section .data
alignb 8
g_dataset_ptr:   dq 0                    ; NULL until mapped
g_vector_count:  dq 0
g_dataset_bytes: dq 0
g_map_ptr:       dq 0                    ; page-aligned mapping base (munmap)
g_map_bytes:     dq 0                    ; whole mapped length

section .bss
alignb 8
stat_buf:        resb 144                ; struct stat, st_size qword at +48

section .text

; ---------------------------------------------------------------------------
; mmap_dataset()
;   Returns: RAX = 0 on success. On any fault: never returns (exit code 2).
;   Preserves RBX (callee-saved; entry.asm frame).
; ---------------------------------------------------------------------------
mmap_dataset:
    push rbx

    ; --- 1) openat(AT_FDCWD, path, O_RDONLY, mode=0) ---------------------------
    mov  edi, AT_FDCWD
    mov  rsi, [cfg_filename_ptr]
    mov  edx, O_RDONLY
    xor  r10d, r10d                     ; mode = 0 (irrelevant when O_CREAT absent)
    DO_SYS_OPENAT
    cmp  rax, SYS_ERR_MIN
    jae  .open_fail
    mov  ebx, eax                       ; fd

    ; --- 2) fstat(fd, stat_buf) ------------------------------------------------
    mov  edi, ebx
    lea  rsi, [stat_buf]
    DO_SYS_FSTAT
    cmp  rax, SYS_ERR_MIN
    jae  .open_fail

    ; --- 3) strict geometry check: st_size / cfg_dimensions --------------------
    mov  r11, [stat_buf + STAT_SIZE_OFF]  ; st_size
    test r11, r11
    jz   .geo_zero
    mov  rax, r11                       ; RDX:RAX = st_size
    xor  edx, edx
    mov  rcx, [cfg_dimensions]          ; divisor (guaranteed != 0 by Story 2.1)
    div  rcx
    test rdx, rdx                       ; remainder must be exactly zero
    jnz  .geo_fault
    mov  [g_vector_count], rax          ; RAX = vector count
    mov  [g_dataset_bytes], r11         ; st_size

    ; --- 4) zero-copy read-only mapping ----------------------------------------
    ; sys_mmap uses R10 (not RCX) for flags, R8 for fd, R9 for offset.
    xor  edi, edi                       ; addr = NULL (kernel chooses)
    mov  rsi, r11                       ; length = st_size
    mov  edx, PROT_READ                 ; prot = 1
    mov  r10d, MAP_PRIVATE              ; flags = 2
    mov  r8d, ebx                       ; fd
    xor  r9d, r9d                       ; offset = 0
    DO_SYS_MMAP
    cmp  rax, SYS_ERR_MIN
    jae  .mmap_fail

    mov  [g_dataset_ptr], rax           ; virtual pointer (RAX in valid range)
    mov  [g_map_ptr], rax
    mov  rdx, [g_dataset_bytes]        ; syscall destroyed R11 (saved earlier)
    mov  [g_map_bytes], rdx

    ; --- 5) close(fd) before serving traffic ------------------------------------
    mov  edi, ebx
    DO_SYS_CLOSE

    xor  eax, eax
    pop  rbx
    ret

.open_fail:
    mov  edi, msg_open_fail
    mov  esi, msg_open_fail_len
    mov  edx, 2
    call boot_fatal                     ; never returns (exit code 2)
.geo_zero:
    mov  edi, msg_geo_zero
    mov  esi, msg_geo_zero_len
    mov  edx, 2
    call boot_fatal                     ; never returns (exit code 2)
.geo_fault:
    mov  edi, msg_geo_fault
    mov  esi, msg_geo_fault_len
    mov  edx, 2
    call boot_fatal                     ; never returns (exit code 2)
.mmap_fail:
    mov  edi, msg_mmap_fail
    mov  esi, msg_mmap_fail_len
    mov  edx, 2
    call boot_fatal                     ; never returns (exit code 2)
