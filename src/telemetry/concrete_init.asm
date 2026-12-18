; ==============================================================================
; FILE: concrete_init.asm
; MODULE: init_concrete_telemetry (Concrete SHM producer bootstrap)
; MODULE TYPE: Syscall-IO
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Concrete SHM bootstrap, a no-op when neither feature is active. In
;   telemetry mode it is the Story 5.2 producer; Story 7.2 reuses the same slab
;   when the data plane is enabled. Validates the whole block map
;   (concrete_geom.asm guillotine), opens/creates the 4096-byte
;   /dev/shm slab (empty -> ftruncate, any other non-4096 size is fatal),
;   maps it shared read/write and closes the fd before handing off to the
;   UDP wake-up provisioning (concrete_socket.asm). Faults exit 5.
;
; INPUTS: None (reads g_telemetry_mode, g_concrete_* + boot env pointers)
; OUTPUTS & FLAGS: g_concrete_shm_base published; never returns on a fault
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, FLAGS | PRESERVED: RBX, RBP, R12-R15
; STACK & DEPENDENCIES: 3 callee pushes + call keep RSP 16-aligned
;   Externs: boot_fatal, init_concrete_socket, g_concrete_shm_ptr/block/allow
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern boot_fatal
extern init_concrete_socket
extern g_telemetry_mode
extern g_concrete_shm_ptr
extern g_concrete_data_enabled
extern concrete_validate_geometry

global init_concrete_telemetry
global g_concrete_shm_base

section .rodata
msg_size:  db "ERR: CONCRETE_SHM_SIZE_MISMATCH", 10
msg_size_len equ $ - msg_size
msg_open:  db "blockvector: fatal: cannot open CONCRETE_SHM", 10
msg_open_len equ $ - msg_open
msg_trunc: db "blockvector: fatal: cannot size CONCRETE_SHM to 4096 bytes", 10
msg_trunc_len equ $ - msg_trunc
msg_map:   db "blockvector: fatal: sys_mmap failed on CONCRETE_SHM", 10
msg_map_len equ $ - msg_map

section .bss
alignb 64
g_concrete_shm_base: resq 1
stat_buf:            resb 144

section .text

; ---------------------------------------------------------------------------
; init_concrete_telemetry: geometry guard then slab mapping.
; ---------------------------------------------------------------------------
init_concrete_telemetry:
    cmp  dword [g_telemetry_mode], TELEMETRY_MODE_CONCRETE
    je   .active
    cmp  dword [g_concrete_data_enabled], 0
    je   .ret
.active:
    push rbx
    push r12
    push r13
    call concrete_validate_geometry   ; Story 5.2/7.2 block-map guillotine
    mov  edi, AT_FDCWD                ; openat(SHM, O_RDWR|O_CREAT, 0644)
    mov  rsi, [g_concrete_shm_ptr]
    mov  edx, O_RDWR | O_CREAT
    mov  r10d, OPEN_MODE_RW
    DO_SYS_OPENAT
    cmp  rax, SYS_ERR_MIN
    jae  .open_fail
    mov  r12d, eax
    mov  edi, r12d
    lea  rsi, [stat_buf]
    DO_SYS_FSTAT
    cmp  rax, SYS_ERR_MIN
    jae  .trunc_fail
    mov  rbx, [stat_buf + 48]         ; st_size
    test rbx, rbx
    jz   .extend
    cmp  rbx, CONCRETE_SHM_SIZE
    jne  .size_mismatch
    jmp  .map
.extend:
    mov  edi, r12d
    mov  rsi, CONCRETE_SHM_SIZE
    DO_SYS_FTRUNCATE
    cmp  rax, SYS_ERR_MIN
    jae  .trunc_fail
.map:
    xor  edi, edi                    ; mmap(NULL, 4096, RW, SHARED, fd, 0)
    mov  rsi, CONCRETE_SHM_SIZE
    mov  edx, PROT_READ | PROT_WRITE
    mov  r10d, MAP_SHARED
    mov  r8d, r12d
    xor  r9d, r9d
    DO_SYS_MMAP
    cmp  rax, SYS_ERR_MIN
    jae  .map_fail
    mov  [g_concrete_shm_base], rax
    mov  edi, r12d
    DO_SYS_CLOSE
    call init_concrete_socket        ; wake-up socket + target sockaddr
.out:
    pop  r13
    pop  r12
    pop  rbx
.ret:
    ret
.size_mismatch:
    mov  edi, msg_size
    mov  esi, msg_size_len
    mov  edx, CONCRETE_EXIT_CONFIG
    call boot_fatal
.open_fail:
    mov  edi, msg_open
    mov  esi, msg_open_len
    mov  edx, CONCRETE_EXIT_CONFIG
    call boot_fatal
.trunc_fail:
    mov  edi, msg_trunc
    mov  esi, msg_trunc_len
    mov  edx, CONCRETE_EXIT_CONFIG
    call boot_fatal
.map_fail:
    mov  edi, msg_map
    mov  esi, msg_map_len
    mov  edx, CONCRETE_EXIT_CONFIG
    call boot_fatal
