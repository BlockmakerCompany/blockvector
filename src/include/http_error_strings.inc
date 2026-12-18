; ============================================================================
; BlockVector v2.0.0 - src/include/http_error_strings.inc
; ----------------------------------------------------------------------------
; Story 6.1 static fragments for the uniform error envelope. Included only by
; net/semantics/http_error.asm inside its .rodata section.
; ============================================================================

st400: db "HTTP/1.1 400 Bad Request", 13, 10
st400_len equ $ - st400
st404: db "HTTP/1.1 404 Not Found", 13, 10
st404_len equ $ - st404
st405: db "HTTP/1.1 405 Method Not Allowed", 13, 10
st405_len equ $ - st405
st408: db "HTTP/1.1 408 Request Timeout", 13, 10
st408_len equ $ - st408
st409: db "HTTP/1.1 409 Conflict", 13, 10
st409_len equ $ - st409
st429: db "HTTP/1.1 429 Too Many Requests", 13, 10
st429_len equ $ - st429
st431: db "HTTP/1.1 431 Request Header Fields Too Large", 13, 10
st431_len equ $ - st431
st503: db "HTTP/1.1 503 Service Unavailable", 13, 10
st503_len equ $ - st503
st421: db "HTTP/1.1 421 Misdirected Request", 13, 10
st421_len equ $ - st421

c400: db "BAD_REQUEST"
c400_len equ $ - c400
c404: db "NOT_FOUND"
c404_len equ $ - c404
c405: db "METHOD_NOT_ALLOWED"
c405_len equ $ - c405
c408: db "REQUEST_TIMEOUT"
c408_len equ $ - c408
c409: db "CONFLICT"
c409_len equ $ - c409
c429: db "TOO_MANY_REQUESTS"
c429_len equ $ - c429
c431: db "REQUEST_HEADER_FIELDS_TOO_LARGE"
c431_len equ $ - c431
c503: db "SERVICE_UNAVAILABLE"
c503_len equ $ - c503
c421: db "MISDIRECTED_SHARD"
c421_len equ $ - c421

m400: db "malformed request"
m400_len equ $ - m400
m404: db "resource not found"
m404_len equ $ - m404
m405: db "method not allowed"
m405_len equ $ - m405
m408: db "request timeout"
m408_len equ $ - m408
m409: db "compaction in progress"
m409_len equ $ - m409
m429: db "too many requests"
m429_len equ $ - m429
m431: db "header fields too large"
m431_len equ $ - m431
m503: db "service unavailable"
m503_len equ $ - m503
m421: db "vector belongs to another shard"
m421_len equ $ - m421

err_table:
    dq st400, st400_len, c400, c400_len, m400, m400_len, 0
    dq st404, st404_len, c404, c404_len, m404, m404_len, EF_KEEP
    dq st405, st405_len, c405, c405_len, m405, m405_len, EF_KEEP
    dq st408, st408_len, c408, c408_len, m408, m408_len, 0
    dq st409, st409_len, c409, c409_len, m409, m409_len, EF_KEEP
    dq st429, st429_len, c429, c429_len, m429, m429_len, EF_KEEP + EF_RETRY
    dq st431, st431_len, c431, c431_len, m431, m431_len, 0
    dq st503, st503_len, c503, c503_len, m503, m503_len, EF_KEEP + EF_RETRY
    dq st421, st421_len, c421, c421_len, m421, m421_len, EF_SHARD

shard_pre:   db "X-Owner-Shard: "
shard_pre_len equ $ - shard_pre
ct_hdr:      db "Content-Type: application/json", 13, 10
ct_hdr_len   equ $ - ct_hdr
allow_pre:   db "Allow: "
allow_pre_len equ $ - allow_pre
retry_hdr:   db "Retry-After: 1", 13, 10
retry_hdr_len equ $ - retry_hdr
conn_ka:     db "Connection: keep-alive", 13, 10
conn_ka_len  equ $ - conn_ka
conn_cl:     db "Connection: close", 13, 10
conn_cl_len  equ $ - conn_cl
cl_pre:      db "Content-Length: "
cl_pre_len   equ $ - cl_pre
hdr_end:     db 13, 10, 13, 10
hdr_end_len  equ $ - hdr_end
ev_http_error: db "http_error"
ev_http_error_len equ $ - ev_http_error
