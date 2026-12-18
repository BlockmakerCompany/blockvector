; ==============================================================================
; FILE: search_fsm.asm
; MODULE: parse_and_quantize_search (strict /search body FSM orchestrator)
; MODULE TYPE: Pure | SUBSYSTEM: handlers | ARCH: x86_64 NASM | ABI: SysV AMD64
; ==============================================================================
; PURPOSE: strict one-pass {"query":[D floats],"top_k":K} FSM + quantize.
; INPUTS: RDI = body ptr, RSI = body len (peeks past end stay inside the cage)
; OUTPUTS: RAX = 0 ok / 1 malformed; g_query_f32/g_query_i8/g_query_topk on ok
; CLOBBERS: RAX, RCX, RDX, RSI, RDI, R8-R11, XMM0-XMM2
; PRESERVED: RBX (K), R12-R15; XMM0 carries max_abs to quantize_avx2
; STACK: RSP padded to 16; scratch slots at [rsp]/[rsp+8]
; ==============================================================================
BITS 64
default rel

%include "syscalls.inc"
%include "config.inc"

extern skip_ws
extern expect
extern scan_query_array
extern quantize_avx2
extern cfg_dimensions
extern g_query_f32

global parse_and_quantize_search
global g_query_topk
global g_query_i8
global g_query_lock
section .rodata
qmask_query: db '"query":'
qmask_topk:  db '"top_k":'

section .data
alignb 4
g_query_topk:      dd 0                   ; clamped K (FSM output)

section .bss
alignb 64
g_query_lock:      resd 1                ; serializes g_query_i8 + g_upsert_id
alignb 32
g_query_i8:        resb MAX_DIMENSIONS    ; quantized query (scan input)

section .text

%macro WS 0                        ; r12 = skip_ws(r12)
    mov  rdi, r12
    mov  rsi, r13
    call skip_ws
    mov  r12, rdi
%endmacro
%macro EXPECT 1                    ; consume byte %1 or jump to .bad
    mov  edx, %1
    call expect
    test eax, eax
    jz   .bad
    mov  r12, rdi
%endmacro
%macro KEYMASK 1                    ; 8-byte key mask at cursor or .bad
    lea  rax, [r12 + 8]
    cmp  rax, r13
    ja   .bad
    mov  rax, [r12]
    mov  rcx, [rel %1]
    cmp  rax, rcx
    jne  .bad
    add  r12, 8
%endmacro

; ---------------------------------------------------------------------------
; parse_and_quantize_search: keys must appear in exact byte order.
; ---------------------------------------------------------------------------
parse_and_quantize_search:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 16                      ; [rsp]=consumed, [rsp+8]=err slots
    mov  r12, rdi                     ; cursor
    lea  r13, [rdi + rsi]             ; end
    WS
    EXPECT '{'
    WS
    KEYMASK qmask_query           ; "query:"
    WS
    EXPECT '['
    ; --- the float array walk (query_array_scan.asm) ---------------------------
    mov  rdi, r12
    mov  rsi, r13
    mov  rdx, [cfg_dimensions]
    call scan_query_array             ; RAX = err, RDI = cursor before ']'
    test eax, eax
    jnz  .bad
    mov  r12, rdi
    WS
    EXPECT ']'
    ; --- , -> "top_k": -> K -> } -> trailing whitespace only --------------------
    WS
    EXPECT ','
    WS
    KEYMASK qmask_topk  ; top_k key
    WS
    xor  ebx, ebx                     ; K accumulator
.k_loop:
    cmp  r12, r13
    jae  .k_done
    movzx eax, byte [r12]
    sub  eax, '0'
    cmp  eax, 9
    ja   .k_done
    lea  ebx, [ebx + ebx*4]           ; K * 5
    lea  ebx, [ebx + ebx]             ; K * 10
    add  ebx, eax
    inc  r12
    cmp  ebx, MAX_TOPK
    ja   .bad                         ; K > 100: fail fast (overflow-safe)
    jmp  .k_loop
.k_done:
    test ebx, ebx
    jz   .bad                         ; top_k == 0
    mov  [g_query_topk], ebx
    WS
    EXPECT '}'
    WS
    cmp  r12, r13
    jne  .bad                         ; trailing garbage after '}'
    ; --- fused quantization: g_query_f32 -> g_query_i8 ---------------------------
    lea  rdi, [g_query_f32]
    lea  rsi, [g_query_i8]
    mov  rdx, [cfg_dimensions]
    call quantize_avx2                ; XMM0 = max_abs channel (from scan);
                                      ; vzeroupper inside
    xor  eax, eax
    add  rsp, 16
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
.bad:
    mov  eax, 1                       ; malformed body: caller answers 400
    add  rsp, 16
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret
