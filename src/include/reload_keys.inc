; ==============================================================================
; FILE: reload_keys.inc
; MODULE: runtime.env key/value strings + validated reload table
; MODULE TYPE: Pure data (included by boot/reload/runtime_apply.asm)
; ==============================================================================
; Table entries: {key dq, shadow offset dd, kind dd, min dq, max dq}
; A null key pointer terminates the table. Boot-only keys map to RK_IGNORE.
k_log_level:  db "BLOCKVECTOR_LOG_LEVEL", 0
k_max_conns:  db "BLOCKVECTOR_MAX_CONNS", 0
k_max_inflight: db "BLOCKVECTOR_MAX_INFLIGHT", 0
k_wal_sync:   db "BLOCKVECTOR_WAL_SYNC", 0
k_compact:    db "BLOCKVECTOR_COMPACT_THRESHOLD", 0
k_hdr:        db "BLOCKVECTOR_HEADER_TIMEOUT_MS", 0
k_body:       db "BLOCKVECTOR_BODY_TIMEOUT_MS", 0
k_idle:       db "BLOCKVECTOR_IDLE_TIMEOUT_MS", 0
k_dimensions: db "BLOCKVECTOR_DIMENSIONS", 0
k_max_vec:    db "BLOCKVECTOR_MAX_VECTORS", 0
k_port:       db "BLOCKVECTOR_PORT", 0
k_filename:   db "BLOCKVECTOR_FILENAME", 0

align 8
%macro RELOAD_ENTRY 5
    dq %1
    dd %2, %3
    dq %4, %5
%endmacro
reload_table:
    RELOAD_ENTRY k_log_level,    SHADOW_LOG_LEVEL,      RK_LOG,  0, 0
    RELOAD_ENTRY k_max_conns,    SHADOW_MAX_CONNS,      RK_U32,  1, MAX_CONNS
    RELOAD_ENTRY k_max_inflight, SHADOW_MAX_INFLIGHT,   RK_U32,  1, INFLIGHT_CEILING
    RELOAD_ENTRY k_wal_sync,     SHADOW_WAL_SYNC,       RK_SYNC, 0, 0
    RELOAD_ENTRY k_compact,      SHADOW_COMPACT,        RK_U32,  0, COMPACT_THRESHOLD_MAX
    RELOAD_ENTRY k_hdr,          SHADOW_HEADER_TIMEOUT, RK_U64,  1, 600000
    RELOAD_ENTRY k_body,         SHADOW_BODY_TIMEOUT,   RK_U64,  1, 600000
    RELOAD_ENTRY k_idle,         SHADOW_IDLE_TIMEOUT,   RK_U64,  1, 600000
    RELOAD_ENTRY k_dimensions,   0, RK_IGNORE, 0, 0
    RELOAD_ENTRY k_max_vec,      0, RK_IGNORE, 0, 0
    RELOAD_ENTRY k_port,         0, RK_IGNORE, 0, 0
    RELOAD_ENTRY k_filename,     0, RK_IGNORE, 0, 0
    dq 0
