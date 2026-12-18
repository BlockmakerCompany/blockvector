; ============================================================================
; BlockVector v2.0.0 - src/include/http_errors.inc
; ----------------------------------------------------------------------------
; Story 6.1 shared error-envelope constants: error kinds, table layout,
; flags and the Allow-mask encoding consumed by http_error*.asm.
; ============================================================================
%ifndef BLOCKVECTOR_HTTP_ERRORS_INC
%define BLOCKVECTOR_HTTP_ERRORS_INC

%define ERRK_BAD_REQUEST      0
%define ERRK_NOT_FOUND        1
%define ERRK_METHOD           2
%define ERRK_TIMEOUT          3
%define ERRK_CONFLICT         4
%define ERRK_TOO_MANY         5
%define ERRK_HEADERS_LARGE    6
%define ERRK_UNAVAILABLE      7
%define ERRK_MISDIRECTED      8

; err_table row layout: {status, status_len, code, code_len, msg, msg_len, flags}
%define E_STATUS      0
%define E_STATUS_LEN  8
%define E_CODE       16
%define E_CODE_LEN   24
%define E_MSG        32
%define E_MSG_LEN    40
%define E_FLAGS      48
%define E_SIZE       56

%define EF_RETRY      1               ; emit Retry-After: 1
%define EF_KEEP       2               ; recoverable: keep-alive hand-off
%define EF_SHARD      4               ; emit X-Owner-Shard: <g_error_owner_shard>
%define ER_RAW     0x80               ; caller bit: never-admitted socket

; Copy a static fragment to the RDI cursor (RSI/RCX are scratch).
%macro COPY_FRAG 2
    lea  rsi, [%1]
    mov  ecx, %2
    rep  movsb
%endmacro

%endif ; BLOCKVECTOR_HTTP_ERRORS_INC
