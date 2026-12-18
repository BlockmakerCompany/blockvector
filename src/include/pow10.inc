; ============================================================================
; pow10.inc — shared float32 power-of-10 table (1e-9 .. 1e+9)
; Include ONCE per module. Index = 9 + exponent; used by parse_float32.asm
; and parse_exponent.asm. 64-byte aligned per the Story 2.6 DoR.
; ============================================================================
%ifndef BLOCKVECTOR_POW10_INC
%define BLOCKVECTOR_POW10_INC
alignb 64
pow10_f32:   dd 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1
             dd 1.0
             dd 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9
%endif
