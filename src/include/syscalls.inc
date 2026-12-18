; ============================================================================
; BlockVector v2.0.0 — src/include/syscalls.inc
; ----------------------------------------------------------------------------
; Zero-cost Linux x86_64 syscall macros. No libc, no wrappers: every macro
; expands to a single RAX load followed by `syscall`. Arguments are passed in
; the standard kernel ABI registers (RDI, RSI, RDX, R10, R8, R9) and RCX/R11
; are clobbered by the `syscall` instruction itself.
; ============================================================================
%ifndef BLOCKVECTOR_SYSCALLS_INC
%define BLOCKVECTOR_SYSCALLS_INC

; ---------------------------------------------------------------------------
; Linux x86_64 syscall numbers (asm/unistd_64.h)
; ---------------------------------------------------------------------------
%define SYS_read               0
%define SYS_write              1
%define SYS_open               2
%define SYS_close              3
%define SYS_fstat              5
%define SYS_lseek              8
%define SYS_mmap               9
%define SYS_munmap            11
%define SYS_rt_sigaction      13
%define SYS_rt_sigreturn      15
%define SYS_writev            20
%define SYS_mremap            25
%define SYS_socket            41
%define SYS_connect           42
%define SYS_sendto            44
%define SYS_shutdown          48
%define SYS_bind              49
%define SYS_listen            50
%define SYS_exit              60
%define SYS_clone             56
%define SYS_fdatasync         75      ; Story 3.1 WAL durability barrier
%define SYS_fcntl             72      ; Story 5.4 non-blocking log fd
%define SYS_ftruncate         77      ; Story 3.1 slab sizing
%define SYS_futex            202
%define SYS_poll               7       ; x86_64: poll is the low legacy slot
%define SYS_sched_setaffinity 203
%define SYS_sched_getaffinity 204
%define SYS_clock_gettime    228
%define SYS_exit_group       231
%define SYS_epoll_ctl        233
%define SYS_epoll_wait       232
%define SYS_epoll_create1    291
%define SYS_openat           257
%define SYS_fallocate        285
%define SYS_setsockopt        54
%define SYS_accept4          288
%define SYS_fstatfs          138      ; Story 4.1 storage watermark
%define SYS_getdents64       217      ; Story 5.1 open-fd introspection
%define SYS_eventfd2         290      ; Story 4.3/4.4 signal wakeup
%define SYS_timerfd_create   283      ; Story 7.2 1ms SHM scanner tick
%define SYS_timerfd_settime  286

; ---------------------------------------------------------------------------
; Error convention: a failed syscall returns -errno, i.e. RAX in the unsigned
; range [-4095 .. -1]. `cmp rax, -4095; ja .fail` (unsigned) detects it.
; ---------------------------------------------------------------------------
%define SYS_ERR_MIN        -4095

; futex operations
%define FUTEX_WAIT              0
%define FUTEX_WAKE              1
%define FUTEX_WAIT_PRIVATE    128
%define FUTEX_WAKE_PRIVATE    129

; mmap constants
%define PROT_READ              1
%define PROT_WRITE             2
%define MAP_SHARED             1
%define MAP_PRIVATE            2
%define MAP_POPULATE     0x008000

; openat flags (Story 3.1 live slab + WAL)
%define AT_FDCWD            -100
%define O_RDONLY               0
%define O_WRONLY               1
%define O_RDWR                 2
%define O_CREAT            0x40
%define O_APPEND          0x400
%define OPEN_MODE_RW      0x1A4      ; 0644

; ---------------------------------------------------------------------------
; Zero-cost DO_SYS_* macros (Story 2.1 acceptance criteria).
; Each expands to exactly two instructions: the number load + syscall.
; ---------------------------------------------------------------------------
%macro DO_SYS_READ 0
    xor  eax, eax                    ; SYS_read = 0
    syscall
%endmacro

%macro DO_SYS_WRITE 0
    mov  eax, SYS_write
    syscall
%endmacro

%macro DO_SYS_CLOSE 0
    mov  eax, SYS_close
    syscall
%endmacro

%macro DO_SYS_FSTAT 0
    mov  eax, SYS_fstat
    syscall
%endmacro

%macro DO_SYS_MMAP 0
    mov  eax, SYS_mmap
    syscall
%endmacro

%macro DO_SYS_SOCKET 0
    mov  eax, SYS_socket
    syscall
%endmacro

%macro DO_SYS_CLONE 0
    mov  eax, SYS_clone
    syscall
%endmacro

%macro DO_SYS_EXIT_GROUP 0
    mov  eax, SYS_exit_group
    syscall
%endmacro

%macro DO_SYS_OPENAT 0
    mov  eax, SYS_openat
    syscall
%endmacro

%macro DO_SYS_FDATASYNC 0
    mov  eax, SYS_fdatasync
    syscall
%endmacro

%macro DO_SYS_FTRUNCATE 0
    mov  eax, SYS_ftruncate
    syscall
%endmacro

%macro DO_SYS_FUTEX 0
    mov  eax, SYS_futex
    syscall
%endmacro

%macro DO_SYS_CONNECT 0
    mov  eax, SYS_connect
    syscall
%endmacro

%macro DO_SYS_MUNMAP 0
    mov  eax, SYS_munmap
    syscall
%endmacro

%macro DO_SYS_THREAD_EXIT 0
    mov  eax, SYS_exit               ; kills only the calling thread
    syscall
%endmacro

%macro DO_SYS_POLL 0
    mov  eax, SYS_poll
    syscall
%endmacro

%macro DO_SYS_RT_SIGACTION 0
    mov  eax, SYS_rt_sigaction
    syscall
%endmacro

%macro DO_SYS_WRITEV 0
    mov  eax, SYS_writev
    syscall
%endmacro

%macro DO_SYS_CLOCK_GETTIME 0
    mov  eax, SYS_clock_gettime
    syscall
%endmacro

%endif ; BLOCKVECTOR_SYSCALLS_INC
