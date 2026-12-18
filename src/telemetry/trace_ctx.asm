; ==============================================================================
; FILE: trace_ctx.asm
; MODULE: extract_or_mint_trace_ctx (W3C traceparent intake)
; MODULE TYPE: Orchestration
; SUBSYSTEM: telemetry
; ARCH / DIALECT: x86_64 NASM
; CALLING CONVENTION: System V AMD64 ABI
; ==============================================================================
; PURPOSE:
;   Story 5.3: scan the request header block (never the body: the scan stops
;   at the first CRLFCRLF) for a case-insensitive `traceparent:` header,
;   skip OWS, bound-check the 55-byte value, validate it strictly via
;   trace_validate and store trace id + newly minted span id + flags in the
;   per-fd conn_trace slot. Absent or malformed headers never reject the
;   request: a fresh root context is synthesized instead.
;
; INPUTS:
;   RDI = request start, RSI = request length, R8D = client fd
;
; OUTPUTS & FLAGS:
;   conn_trace[fd] populated (CT_VALID = 1); all arguments preserved
;
; CLOBBERS (Caller-Saved & Syscall-Destroyed):
;   RAX, R11, FLAGS
;
; PRESERVED (Callee-Saved Maintained):
;   RBX (fd), R12 (request), R13 (length), RBP, R14, R15; RDI/RSI/RDX/RCX/R8/R9
;   are saved around the body so callers keep their dispatch arguments
;
; STACK & DEPENDENCIES:
;   Alignment: 9 pushes keep RSP 16-aligned before every call
;   Externs: trace_validate (trace_validate.asm), trace_mint_root,
;            trace_mint_span (trace_mint.asm)
; ==============================================================================
BITS 64
default rel

%include "config.inc"

extern trace_validate
extern trace_mint_root
extern trace_mint_span

global extract_or_mint_trace_ctx
global conn_trace

section .bss
alignb 64
conn_trace: resb MAX_CONNS * CONN_TRACE_SIZE

section .text

; ---------------------------------------------------------------------------
; extract_or_mint_trace_ctx: R12 = request, R13 = length, RBX = fd.
; ---------------------------------------------------------------------------
extract_or_mint_trace_ctx:
    push rbx
    push r12
    push r13
    push rdi
    push rsi
    push rdx
    push rcx
    push r8
    push r9
    mov  r12, rdi
    mov  r13, rsi
    mov  ebx, r8d
    cmp  ebx, MAX_CONNS               ; cage-fd ceiling: slot must exist
    jae  .done
    mov  r9, r13                     ; header block = up to the first CRLFCRLF
    xor  ecx, ecx
.hdr:
    lea  rax, [rcx + 4]
    cmp  rax, r13
    ja   .hdr_done
    cmp  dword [r12 + rcx], HDR_TERM
    je   .hdr_found
    inc  rcx
    jmp  .hdr
.hdr_found:
    mov  r9, rcx
.hdr_done:
    xor  r8d, r8d                    ; scan offset
.scan:
    lea  rax, [r8 + 12]
    cmp  rax, r9
    ja   .mint
    mov  rax, [r12 + r8]
    mov  rcx, 0x2020202020202020      ; case-insensitive header name
    or   rax, rcx
    mov  rcx, "tracepar"
    cmp  rax, rcx
    jne  .next
    mov  eax, [r12 + r8 + 8]
    or   eax, 0x20202020
    cmp  eax, "ent:"
    jne  .next
    lea  rsi, [r12 + r8 + 12]         ; value start after the colon
.ows:                                 ; optional whitespace
    cmp  byte [rsi], ' '
    je   .skip_ws
    cmp  byte [rsi], 9
    jne  .value
.skip_ws:
    inc  rsi
    jmp  .ows
.value:
    lea  rax, [rsi + TRACEPARENT_LEN]
    lea  rcx, [r12 + r9]
    cmp  rax, rcx
    ja   .mint                       ; truncated value = malformed
    mov  rdi, rsi
    call trace_validate
    test eax, eax
    jz   .mint
    mov  r11w, [rsi + 53]             ; propagate incoming trace flags
    add  rsi, 3                      ; skip "00-": store the raw trace id
    mov  rax, rbx
    shl  rax, 6
    lea  rdi, [conn_trace + rax]
    mov  rdx, rdi
    mov  ecx, 32
    rep  movsb                       ; trace id verbatim (RSI -> slot)
    mov  [rdx + CT_FLAGS], r11w
    mov  byte [rdx + CT_VALID], 1
    lea  rdi, [rdx + CT_SPAN_ID]
    call trace_mint_span             ; fresh child span
    jmp  .done
.next:
    inc  r8d
    jmp  .scan
.mint:
    mov  rax, rbx
    shl  rax, 6
    lea  rdi, [conn_trace + rax]
    call trace_mint_root             ; absent/malformed: synthesize a root
.done:
    pop  r9
    pop  r8
    pop  rcx
    pop  rdx
    pop  rsi
    pop  rdi
    pop  r13
    pop  r12
    pop  rbx
    ret
