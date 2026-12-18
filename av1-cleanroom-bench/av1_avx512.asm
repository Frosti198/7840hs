; =============================================================================
; Clean-Room AV1 DSP Kernels in Hand-Tuned x86-64 NASM AVX-512 (AMD Zen 4)
; Written strictly from the open AV1 specification. Zero dav1d/ffmpeg code.
;
; Kernels:
;   1. av1_mc_8tap_64x64_asm   (vpermb + vpmaddubsw + vpmulhrsw + vpmaddwd)
;   2. av1_idct_8x8_x4_asm     (4 blocks in parallel in zmm0..zmm7 + in-reg transpose)
;   3. av1_cdef_8x8_asm        (32px/inst branchless k-masks, 2 zmm per 8x8 block)
;   4. av1_wiener_7x7_64x64_asm (symmetric 7-tap folding + vpmaddwd, L1d tiled)
; =============================================================================

default rel
bits 64

section .rodata
align 64

; vpermb shuffle indices for 32 consecutive pairs (row[i+k], row[i+k+1])
mc_idx01:
%assign i 0
%rep 32
    db i, i+1
%assign i i+1
%endrep

mc_idx23:
%assign i 2
%rep 32
    db i, i+1
%assign i i+1
%endrep

mc_idx45:
%assign i 4
%rep 32
    db i, i+1
%assign i i+1
%endrep

mc_idx67:
%assign i 6
%rep 32
    db i, i+1
%assign i i+1
%endrep

; Scalar constants for embedded broadcast {1to16} / {1to32}
align 16
c_16384_w:  dw 16384, 16384
c_256_w:    dw 256, 256
c_128_w:    dw 128, 128
c_64_d:     dd 64
c_8_w:      dw 8, 8
c_1_w:      dw 1, 1
c_4_d:      dd 4
c_1024_d:   dd 1024
c_2048_d:   dd 2048

; AV1 iDCT-8 12-bit cosine constants
; C4=4017, C8=3784, C12=3406, C16=2896, C20=2276, C24=1567, C28=799
c_c16x8_w:  dw 23168, 23168     ; 2896 * 8 for vpmulhrsw
c_c24_nc8:  dw 1567, -3784      ; (C24, -C8)
c_c8_c24:   dw 3784,  1567      ; (C8,   C24)
c_c28_nc4:  dw  799, -4017      ; (C28, -C4)
c_c4_c28:   dw 4017,   799      ; (C4,   C28)
c_c12_nc20: dw 3406, -2276      ; (C12, -C20)
c_c20_c12:  dw 2276,  3406      ; (C20,  C12)

; CDEF direction table: 8 dirs x 2 k-steps x (dy, dx) as int8_t (4 bytes per dir)
cdef_dirs_tbl:
    db -1,  1, -2,  2   ; dir 0
    db  0,  1, -1,  2   ; dir 1
    db  0,  1,  0,  2   ; dir 2
    db  0,  1,  1,  2   ; dir 3
    db  1,  1,  2,  2   ; dir 4
    db  1,  0,  2,  1   ; dir 5
    db  1,  0,  2,  0   ; dir 6
    db  1,  0,  2, -1   ; dir 7

section .text

; =============================================================================
; 1. av1_mc_8tap_64x64_asm
; rdi = dst, rsi = dst_stride, rdx = src, rcx = src_stride, r8 = h_filt, r9 = v_filt
; =============================================================================
global av1_mc_8tap_64x64_asm
align 64
av1_mc_8tap_64x64_asm:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    and rsp, -64
    sub rsp, 9216               ; tmp[71][64] = 9088 bytes (64-byte aligned)

    ; Broadcast horizontal filter pairs into zmm16..zmm19
    vpbroadcastw zmm16, [r8 + 0]    ; [h0, h1] repeated 32 times
    vpbroadcastw zmm17, [r8 + 2]    ; [h2, h3]
    vpbroadcastw zmm18, [r8 + 4]    ; [h4, h5]
    vpbroadcastw zmm19, [r8 + 6]    ; [h6, h7]

    ; Load vpermb indices into zmm20..zmm23
    vmovdqa64 zmm20, [mc_idx01]
    vmovdqa64 zmm21, [mc_idx23]
    vmovdqa64 zmm22, [mc_idx45]
    vmovdqa64 zmm23, [mc_idx67]

    ; Constants for bias & rounding
    vpbroadcastw zmm24, [c_16384_w]
    vpbroadcastw zmm25, [c_256_w]
    vpbroadcastw zmm26, [c_128_w]

    ; s_base = src - 3*src_stride - 3
    lea rax, [rcx + rcx*2]
    mov r10, rdx
    sub r10, rax
    sub r10, 3                  ; r10 = current src row ptr
    mov r11, rsp                ; r11 = current tmp row ptr
    mov r12d, 71                ; 71 rows

align 16
.mc_h_loop:
    ; --- Left 32 pixels (x = 0..31) ---
    vmovdqu8 zmm0, [r10]
    vpermb zmm1, zmm20, zmm0
    vpermb zmm2, zmm21, zmm0
    vpermb zmm3, zmm22, zmm0
    vpermb zmm4, zmm23, zmm0

    vpmaddubsw zmm1, zmm1, zmm16
    vpmaddubsw zmm2, zmm2, zmm17
    vpmaddubsw zmm3, zmm3, zmm18
    vpmaddubsw zmm4, zmm4, zmm19

    vpaddw zmm1, zmm1, zmm2
    vpaddw zmm3, zmm3, zmm4
    vpsubw zmm1, zmm1, zmm24
    vpaddw zmm1, zmm1, zmm3
    vpmulhrsw zmm1, zmm1, zmm25
    vpaddw zmm1, zmm1, zmm26
    vmovdqa64 [r11], zmm1

    ; --- Right 32 pixels (x = 32..63) ---
    vmovdqu8 zmm0, [r10 + 32]
    vpermb zmm1, zmm20, zmm0
    vpermb zmm2, zmm21, zmm0
    vpermb zmm3, zmm22, zmm0
    vpermb zmm4, zmm23, zmm0

    vpmaddubsw zmm1, zmm1, zmm16
    vpmaddubsw zmm2, zmm2, zmm17
    vpmaddubsw zmm3, zmm3, zmm18
    vpmaddubsw zmm4, zmm4, zmm19

    vpaddw zmm1, zmm1, zmm2
    vpaddw zmm3, zmm3, zmm4
    vpsubw zmm1, zmm1, zmm24
    vpaddw zmm1, zmm1, zmm3
    vpmulhrsw zmm1, zmm1, zmm25
    vpaddw zmm1, zmm1, zmm26
    vmovdqa64 [r11 + 64], zmm1

    add r10, rcx
    add r11, 128                ; 64 * sizeof(int16_t)
    dec r12d
    jnz .mc_h_loop

    ; --- Vertical pass: 64 rows x 64 cols using vpmaddwd (exact 32-bit) ---
    ; Pack vertical filter pairs into 32-bit [v0_i16, v1_i16]
    movsx eax, byte [r9 + 0]
    movsx ebx, byte [r9 + 1]
    shl ebx, 16
    and eax, 0xFFFF
    or eax, ebx
    vpbroadcastd zmm16, eax

    movsx eax, byte [r9 + 2]
    movsx ebx, byte [r9 + 3]
    shl ebx, 16
    and eax, 0xFFFF
    or eax, ebx
    vpbroadcastd zmm17, eax

    movsx eax, byte [r9 + 4]
    movsx ebx, byte [r9 + 5]
    shl ebx, 16
    and eax, 0xFFFF
    or eax, ebx
    vpbroadcastd zmm18, eax

    movsx eax, byte [r9 + 6]
    movsx ebx, byte [r9 + 7]
    shl ebx, 16
    and eax, 0xFFFF
    or eax, ebx
    vpbroadcastd zmm19, eax

    vpbroadcastd zmm20, [c_64_d]
    vpxord zmm21, zmm21, zmm21

    mov r11, rsp                ; tmp[y]
    mov r10, rdi                ; dst[y]
    mov r12d, 64

align 16
.mc_v_loop:
    ; --- Left 32 pixels (offset 0) ---
    vmovdqa64 zmm0, [r11 + 0*128]
    vmovdqa64 zmm1, [r11 + 1*128]
    vpunpcklwd zmm2, zmm0, zmm1
    vpunpckhwd zmm3, zmm0, zmm1
    vpmaddwd zmm8, zmm2, zmm16
    vpmaddwd zmm9, zmm3, zmm16

    vmovdqa64 zmm0, [r11 + 2*128]
    vmovdqa64 zmm1, [r11 + 3*128]
    vpunpcklwd zmm2, zmm0, zmm1
    vpunpckhwd zmm3, zmm0, zmm1
    vpmaddwd zmm2, zmm2, zmm17
    vpmaddwd zmm3, zmm3, zmm17
    vpaddd zmm8, zmm8, zmm2
    vpaddd zmm9, zmm9, zmm3

    vmovdqa64 zmm0, [r11 + 4*128]
    vmovdqa64 zmm1, [r11 + 5*128]
    vpunpcklwd zmm2, zmm0, zmm1
    vpunpckhwd zmm3, zmm0, zmm1
    vpmaddwd zmm2, zmm2, zmm18
    vpmaddwd zmm3, zmm3, zmm18
    vpaddd zmm8, zmm8, zmm2
    vpaddd zmm9, zmm9, zmm3

    vmovdqa64 zmm0, [r11 + 6*128]
    vmovdqa64 zmm1, [r11 + 7*128]
    vpunpcklwd zmm2, zmm0, zmm1
    vpunpckhwd zmm3, zmm0, zmm1
    vpmaddwd zmm2, zmm2, zmm19
    vpmaddwd zmm3, zmm3, zmm19
    vpaddd zmm8, zmm8, zmm2
    vpaddd zmm9, zmm9, zmm3

    vpaddd zmm8, zmm8, zmm20
    vpaddd zmm9, zmm9, zmm20
    vpsrad zmm8, zmm8, 7
    vpsrad zmm9, zmm9, 7
    vpackssdw zmm8, zmm8, zmm9
    vpmaxsw zmm8, zmm8, zmm21
    vpmovuswb [r10], zmm8

    ; --- Right 32 pixels (offset 64 in tmp, offset 32 in dst) ---
    vmovdqa64 zmm0, [r11 + 0*128 + 64]
    vmovdqa64 zmm1, [r11 + 1*128 + 64]
    vpunpcklwd zmm2, zmm0, zmm1
    vpunpckhwd zmm3, zmm0, zmm1
    vpmaddwd zmm8, zmm2, zmm16
    vpmaddwd zmm9, zmm3, zmm16

    vmovdqa64 zmm0, [r11 + 2*128 + 64]
    vmovdqa64 zmm1, [r11 + 3*128 + 64]
    vpunpcklwd zmm2, zmm0, zmm1
    vpunpckhwd zmm3, zmm0, zmm1
    vpmaddwd zmm2, zmm2, zmm17
    vpmaddwd zmm3, zmm3, zmm17
    vpaddd zmm8, zmm8, zmm2
    vpaddd zmm9, zmm9, zmm3

    vmovdqa64 zmm0, [r11 + 4*128 + 64]
    vmovdqa64 zmm1, [r11 + 5*128 + 64]
    vpunpcklwd zmm2, zmm0, zmm1
    vpunpckhwd zmm3, zmm0, zmm1
    vpmaddwd zmm2, zmm2, zmm18
    vpmaddwd zmm3, zmm3, zmm18
    vpaddd zmm8, zmm8, zmm2
    vpaddd zmm9, zmm9, zmm3

    vmovdqa64 zmm0, [r11 + 6*128 + 64]
    vmovdqa64 zmm1, [r11 + 7*128 + 64]
    vpunpcklwd zmm2, zmm0, zmm1
    vpunpckhwd zmm3, zmm0, zmm1
    vpmaddwd zmm2, zmm2, zmm19
    vpmaddwd zmm3, zmm3, zmm19
    vpaddd zmm8, zmm8, zmm2
    vpaddd zmm9, zmm9, zmm3

    vpaddd zmm8, zmm8, zmm20
    vpaddd zmm9, zmm9, zmm20
    vpsrad zmm8, zmm8, 7
    vpsrad zmm9, zmm9, 7
    vpackssdw zmm8, zmm8, zmm9
    vpmaxsw zmm8, zmm8, zmm21
    vpmovuswb [r10 + 32], zmm8

    add r11, 128
    add r10, rsi
    dec r12d
    jnz .mc_v_loop

    vzeroupper
    lea rsp, [rbp - 32]
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; =============================================================================
; 2. av1_idct_8x8_x4_asm
; rdi = dst, rsi = dst_stride, rdx = coeffs (4 contiguous 8x8 int16 blocks)
; Processes 4 blocks of 8x8 simultaneously in zmm0..zmm7!
; =============================================================================

; Macro: 4x in-register 8x8 int16 transpose on zmm0..zmm7 (uses zmm8..zmm15)
%macro TRANSPOSE_8X8_X4 0
    ; Stage 1: 16-bit interleave
    vpunpcklwd zmm8,  zmm0, zmm1
    vpunpckhwd zmm9,  zmm0, zmm1
    vpunpcklwd zmm10, zmm2, zmm3
    vpunpckhwd zmm11, zmm2, zmm3
    vpunpcklwd zmm12, zmm4, zmm5
    vpunpckhwd zmm13, zmm4, zmm5
    vpunpcklwd zmm14, zmm6, zmm7
    vpunpckhwd zmm15, zmm6, zmm7

    ; Stage 2: 32-bit interleave
    vpunpckldq zmm0,  zmm8,  zmm10
    vpunpckhdq zmm1,  zmm8,  zmm10
    vpunpckldq zmm2,  zmm9,  zmm11
    vpunpckhdq zmm3,  zmm9,  zmm11
    vpunpckldq zmm4,  zmm12, zmm14
    vpunpckhdq zmm5,  zmm12, zmm14
    vpunpckldq zmm6,  zmm13, zmm15
    vpunpckhdq zmm7,  zmm13, zmm15

    ; Stage 3: 64-bit interleave
    vpunpcklqdq zmm8,  zmm0, zmm4
    vpunpckhqdq zmm9,  zmm0, zmm4
    vpunpcklqdq zmm10, zmm1, zmm5
    vpunpckhqdq zmm11, zmm1, zmm5
    vpunpcklqdq zmm12, zmm2, zmm6
    vpunpckhqdq zmm13, zmm2, zmm6
    vpunpcklqdq zmm14, zmm3, zmm7
    vpunpckhqdq zmm15, zmm3, zmm7

    vmovdqa64 zmm0, zmm8
    vmovdqa64 zmm1, zmm9
    vmovdqa64 zmm2, zmm10
    vmovdqa64 zmm3, zmm11
    vmovdqa64 zmm4, zmm12
    vmovdqa64 zmm5, zmm13
    vmovdqa64 zmm6, zmm14
    vmovdqa64 zmm7, zmm15
%endmacro

; Macro: paired butterfly round12(a*C1 + b*C2) -> dst (clobbers zmm28, zmm29)
%macro ROT_ROUND12 4
    ; %1=dst, %2=a, %3=b, %4=coeff_pair_zmm
    vpunpcklwd zmm28, %2, %3
    vpunpckhwd zmm29, %2, %3
    vpmaddwd zmm28, zmm28, %4
    vpmaddwd zmm29, zmm29, %4
    vpaddd zmm28, zmm28, zmm27      ; +2048
    vpaddd zmm29, zmm29, zmm27
    vpsrad zmm28, zmm28, 12
    vpsrad zmm29, zmm29, 12
    vpackssdw %1, zmm28, zmm29
%endmacro

; Macro: 1D AV1 iDCT-8 on zmm0..zmm7 (32 parallel 8-point transforms!)
; Constants preloaded:
;   zmm20 = C16*8, zmm21 = (C24,-C8), zmm22 = (C8,C24),
;   zmm23 = (C28,-C4), zmm24 = (C4,C28), zmm25 = (C12,-C20), zmm26 = (C20,C12),
;   zmm27 = 2048 (i32)
%macro IDCT8_1D_ZMM 0
    ; --- Even part (uses zmm0, zmm4, zmm2, zmm6) -> e0..e3 in zmm8..zmm11 ---
    vpaddw zmm8, zmm0, zmm4         ; in0 + in4
    vpsubw zmm9, zmm0, zmm4         ; in0 - in4
    vpmulhrsw zmm8, zmm8, zmm20     ; s0 = round12((in0+in4)*C16)
    vpmulhrsw zmm9, zmm9, zmm20     ; s1 = round12((in0-in4)*C16)

    ROT_ROUND12 zmm10, zmm2, zmm6, zmm21    ; s2 = round12(in2*C24 - in6*C8)
    ROT_ROUND12 zmm11, zmm2, zmm6, zmm22    ; s3 = round12(in2*C8  + in6*C24)

    vpaddw zmm12, zmm8, zmm11       ; e0 = s0 + s3
    vpsubw zmm15, zmm8, zmm11       ; e3 = s0 - s3
    vpaddw zmm13, zmm9, zmm10       ; e1 = s1 + s2
    vpsubw zmm14, zmm9, zmm10       ; e2 = s1 - s2

    ; --- Odd part (uses zmm1, zmm7, zmm5, zmm3) ---
    ROT_ROUND12 zmm8,  zmm1, zmm7, zmm23    ; o4 = round12(in1*C28 - in7*C4)
    ROT_ROUND12 zmm9,  zmm1, zmm7, zmm24    ; o7 = round12(in1*C4  + in7*C28)
    ROT_ROUND12 zmm10, zmm5, zmm3, zmm25    ; o5 = round12(in5*C12 - in3*C20)
    ROT_ROUND12 zmm11, zmm5, zmm3, zmm26    ; o6 = round12(in5*C20 + in3*C12)

    vpaddw zmm16, zmm8, zmm10       ; t4 = o4 + o5
    vpsubw zmm17, zmm8, zmm10       ; t5 = o4 - o5
    vpaddw zmm18, zmm9, zmm11       ; t7 = o7 + o6
    vpsubw zmm19, zmm9, zmm11       ; t6 = o7 - o6

    vpsubw zmm8, zmm19, zmm17       ; t6 - t5
    vpaddw zmm9, zmm19, zmm17       ; t6 + t5
    vpmulhrsw zmm8, zmm8, zmm20     ; u5 = round12((t6-t5)*C16)
    vpmulhrsw zmm9, zmm9, zmm20     ; u6 = round12((t6+t5)*C16)

    ; --- Final combine into zmm0..zmm7 ---
    vpaddw zmm0, zmm12, zmm18       ; out0 = e0 + t7
    vpsubw zmm7, zmm12, zmm18       ; out7 = e0 - t7
    vpaddw zmm1, zmm13, zmm9        ; out1 = e1 + u6
    vpsubw zmm6, zmm13, zmm9        ; out6 = e1 - u6
    vpaddw zmm2, zmm14, zmm8        ; out2 = e2 + u5
    vpsubw zmm5, zmm14, zmm8        ; out5 = e2 - u5
    vpaddw zmm3, zmm15, zmm16       ; out3 = e3 + t4
    vpsubw zmm4, zmm15, zmm16       ; out4 = e3 - t4
%endmacro

global av1_idct_8x8_x4_asm
align 64
av1_idct_8x8_x4_asm:
    ; Load constants
    vpbroadcastw zmm20, [c_c16x8_w]
    vpbroadcastd zmm21, [c_c24_nc8]
    vpbroadcastd zmm22, [c_c8_c24]
    vpbroadcastd zmm23, [c_c28_nc4]
    vpbroadcastd zmm24, [c_c4_c28]
    vpbroadcastd zmm25, [c_c12_nc20]
    vpbroadcastd zmm26, [c_c20_c12]
    vpbroadcastd zmm27, [c_2048_d]

    ; Load 8 rows of 4 blocks into zmm0..zmm7
    ; Block b starts at rdx + b*128, row y is at + y*16
%assign y 0
%rep 8
    vmovdqu xmm %+ y, [rdx + 0*128 + y*16]
    vinserti32x4 ymm %+ y, ymm %+ y, [rdx + 1*128 + y*16], 1
    vinserti32x4 zmm %+ y, zmm %+ y, [rdx + 2*128 + y*16], 2
    vinserti32x4 zmm %+ y, zmm %+ y, [rdx + 3*128 + y*16], 3
%assign y y+1
%endrep

    ; Row 1D iDCT: transpose so zmm0..zmm7 hold columns 0..7 across all 32 rows
    TRANSPOSE_8X8_X4
    IDCT8_1D_ZMM

    ; Column 1D iDCT: transpose back so zmm0..zmm7 hold rows 0..7 across all 32 cols
    TRANSPOSE_8X8_X4
    IDCT8_1D_ZMM

    ; Add ((zmm_y + 8) >> 4) to dst[y * dst_stride + 0..31] and clamp [0, 255]
    vpbroadcastw zmm28, [c_8_w]
    vpxord zmm29, zmm29, zmm29
    mov rax, rdi

%assign y 0
%rep 8
    vpaddw zmm %+ y, zmm %+ y, zmm28
    vpsraw zmm %+ y, zmm %+ y, 4
    vpmovzxbw zmm10, [rax]
    vpaddw zmm10, zmm10, zmm %+ y
    vpmaxsw zmm10, zmm10, zmm29
    vpmovuswb [rax], zmm10
    add rax, rsi
%assign y y+1
%endrep

    vzeroupper
    ret

; =============================================================================
; 3. av1_cdef_8x8_asm
; rdi = dst, rsi = dst_stride, rdx = src, rcx = src_stride,
; r8d = dir, r9d = pri_strength, [rsp+8] = sec_strength, [rsp+16] = damping
; =============================================================================

; Macro: Load 8x8 block at (base_reg + offset_reg) into zmm_lo (rows 0..3) and zmm_hi (rows 4..7)
; Uses r10, r11, xmm28, xmm29, ymm28
%macro LOAD_8X8_STRIDED 4
    ; %1=zmm_lo, %2=zmm_hi, %3=ptr_reg, %4=stride_reg
    lea r11, [%3 + %4*2]
    vmovq xmm28, [%3]
    vpinsrq xmm28, xmm28, [%3 + %4], 1
    vmovq xmm29, [r11]
    vpinsrq xmm29, xmm29, [r11 + %4], 1
    vinserti32x4 ymm28, ymm28, xmm29, 1
    vpmovzxbw %1, ymm28

    lea r10, [r11 + %4*2]
    lea r11, [r10 + %4*2]
    vmovq xmm28, [r10]
    vpinsrq xmm28, xmm28, [r10 + %4], 1
    vmovq xmm29, [r11]
    vpinsrq xmm29, xmm29, [r11 + %4], 1
    vinserti32x4 ymm28, ymm28, xmm29, 1
    vpmovzxbw %2, ymm28
%endmacro

; Macro: Accumulate 1 neighbor (n0, n1) into (sum0, sum1, min0, max0, min1, max1)
; %1=n0, %2=n1, %3=thresh_zmm, %4=shift_xmm, %5=tap_weight_imm (1,2,3,4)
%macro CDEF_TAP 5
    vpminsw zmm4, zmm4, %1
    vpmaxsw zmm5, zmm5, %1
    vpminsw zmm6, zmm6, %2
    vpmaxsw zmm7, zmm7, %2

    ; --- Top 32 pixels ---
    vpsubw zmm20, %1, zmm0          ; diff = n - p
    vpabsw zmm21, zmm20             ; adiff = |diff|
    vpsrlw zmm22, zmm21, %4         ; adiff >> shift
    vpsubusw zmm22, %3, zmm22       ; max(0, thresh - (adiff >> shift))
    vpminsw zmm22, zmm22, zmm21     ; min(v, adiff)
    vpcmpw k1, zmm20, zmm15, 1      ; k1 = (diff < 0)
    vpsubw zmm22 {k1}, zmm15, zmm22 ; signed constrain

    ; --- Bottom 32 pixels ---
    vpsubw zmm23, %2, zmm1
    vpabsw zmm24, zmm23
    vpsrlw zmm25, zmm24, %4
    vpsubusw zmm25, %3, zmm25
    vpminsw zmm25, zmm25, zmm24
    vpcmpw k2, zmm23, zmm15, 1
    vpsubw zmm25 {k2}, zmm15, zmm25

%if %5 == 1
    vpaddw zmm2, zmm2, zmm22
    vpaddw zmm3, zmm3, zmm25
%elif %5 == 2
    vpaddw zmm22, zmm22, zmm22
    vpaddw zmm25, zmm25, zmm25
    vpaddw zmm2, zmm2, zmm22
    vpaddw zmm3, zmm3, zmm25
%elif %5 == 3
    vpaddw zmm20, zmm22, zmm22
    vpaddw zmm22, zmm22, zmm20
    vpaddw zmm23, zmm25, zmm25
    vpaddw zmm25, zmm25, zmm23
    vpaddw zmm2, zmm2, zmm22
    vpaddw zmm3, zmm3, zmm25
%elif %5 == 4
    vpsllw zmm22, zmm22, 2
    vpsllw zmm25, zmm25, 2
    vpaddw zmm2, zmm2, zmm22
    vpaddw zmm3, zmm3, zmm25
%endif
%endmacro

global av1_cdef_8x8_asm
align 64
av1_cdef_8x8_asm:
    mov eax, [rsp + 8]          ; sec_strength
    mov r10d, [rsp + 16]        ; damping
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d, eax               ; r12d = sec_strength
    mov r13d, r10d              ; r13d = damping

    ; Compute pri_shift = max(0, damping - floor(log2(pri_strength)))
    xor eax, eax
    test r9d, r9d
    jz .pri_shift_done
    bsr eax, r9d
    mov ebx, r13d
    sub ebx, eax
    xor eax, eax
    cmp ebx, 0
    cmovg eax, ebx
.pri_shift_done:
    vmovd xmm16, eax            ; xmm16 = pri_shift
    vpbroadcastw zmm17, r9d     ; zmm17 = pri_strength

    ; Compute sec_shift
    xor eax, eax
    test r12d, r12d
    jz .sec_shift_done
    bsr eax, r12d
    mov ebx, r13d
    sub ebx, eax
    xor eax, eax
    cmp ebx, 0
    cmovg eax, ebx
.sec_shift_done:
    vmovd xmm18, eax            ; xmm18 = sec_shift
    vpbroadcastw zmm19, r12d    ; zmm19 = sec_strength

    vpxord zmm15, zmm15, zmm15  ; zero

    ; Load center 8x8 block -> zmm0 (rows 0..3), zmm1 (rows 4..7)
    LOAD_8X8_STRIDED zmm0, zmm1, rdx, rcx
    vpxord zmm2, zmm2, zmm2     ; sum0
    vpxord zmm3, zmm3, zmm3     ; sum1
    vmovdqa64 zmm4, zmm0        ; min0
    vmovdqa64 zmm5, zmm0        ; max0
    vmovdqa64 zmm6, zmm1        ; min1
    vmovdqa64 zmm7, zmm1        ; max1

    lea r14, [cdef_dirs_tbl]

    ; --- Primary taps (dir = r8d) ---
    ; k = 0: offset = dy*stride + dx
    movsx rax, byte [r14 + r8*4 + 0]
    imul rax, rcx
    movsx rbx, byte [r14 + r8*4 + 1]
    add rax, rbx                ; rax = off_p0

    lea r15, [rdx + rax]
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    mov r15, rdx
    sub r15, rax
    LOAD_8X8_STRIDED zmm10, zmm11, r15, rcx

    test r9d, 1
    jnz .pri_odd_k0
    CDEF_TAP zmm8, zmm9, zmm17, xmm16, 4
    CDEF_TAP zmm10, zmm11, zmm17, xmm16, 4
    jmp .pri_k1
.pri_odd_k0:
    CDEF_TAP zmm8, zmm9, zmm17, xmm16, 3
    CDEF_TAP zmm10, zmm11, zmm17, xmm16, 3

.pri_k1:
    ; k = 1: offset = dy2*stride + dx2
    movsx rax, byte [r14 + r8*4 + 2]
    imul rax, rcx
    movsx rbx, byte [r14 + r8*4 + 3]
    add rax, rbx

    lea r15, [rdx + rax]
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    mov r15, rdx
    sub r15, rax
    LOAD_8X8_STRIDED zmm10, zmm11, r15, rcx

    test r9d, 1
    jnz .pri_odd_k1
    CDEF_TAP zmm8, zmm9, zmm17, xmm16, 2
    CDEF_TAP zmm10, zmm11, zmm17, xmm16, 2
    jmp .sec_taps
.pri_odd_k1:
    CDEF_TAP zmm8, zmm9, zmm17, xmm16, 3
    CDEF_TAP zmm10, zmm11, zmm17, xmm16, 3

.sec_taps:
    ; --- Secondary taps: d1 = (dir + 2) & 7, d2 = (dir + 6) & 7 ---
    lea r12d, [r8d + 2]
    and r12d, 7                 ; d1
    lea r13d, [r8d + 6]
    and r13d, 7                 ; d2

    ; d1, k=0 (weight 2)
    movsx rax, byte [r14 + r12*4 + 0]
    imul rax, rcx
    movsx rbx, byte [r14 + r12*4 + 1]
    add rax, rbx
    lea r15, [rdx + rax]
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    CDEF_TAP zmm8, zmm9, zmm19, xmm18, 2
    mov r15, rdx
    sub r15, rax
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    CDEF_TAP zmm8, zmm9, zmm19, xmm18, 2

    ; d2, k=0 (weight 2)
    movsx rax, byte [r14 + r13*4 + 0]
    imul rax, rcx
    movsx rbx, byte [r14 + r13*4 + 1]
    add rax, rbx
    lea r15, [rdx + rax]
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    CDEF_TAP zmm8, zmm9, zmm19, xmm18, 2
    mov r15, rdx
    sub r15, rax
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    CDEF_TAP zmm8, zmm9, zmm19, xmm18, 2

    ; d1, k=1 (weight 1)
    movsx rax, byte [r14 + r12*4 + 2]
    imul rax, rcx
    movsx rbx, byte [r14 + r12*4 + 3]
    add rax, rbx
    lea r15, [rdx + rax]
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    CDEF_TAP zmm8, zmm9, zmm19, xmm18, 1
    mov r15, rdx
    sub r15, rax
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    CDEF_TAP zmm8, zmm9, zmm19, xmm18, 1

    ; d2, k=1 (weight 1)
    movsx rax, byte [r14 + r13*4 + 2]
    imul rax, rcx
    movsx rbx, byte [r14 + r13*4 + 3]
    add rax, rbx
    lea r15, [rdx + rax]
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    CDEF_TAP zmm8, zmm9, zmm19, xmm18, 1
    mov r15, rdx
    sub r15, rax
    LOAD_8X8_STRIDED zmm8, zmm9, r15, rcx
    CDEF_TAP zmm8, zmm9, zmm19, xmm18, 1

    ; --- Finalize: p + ((8 + sum - (sum < 0)) >> 4), clamp [min, max] ---
    vpbroadcastw zmm20, [c_8_w]
    vpbroadcastw zmm21, [c_1_w]

    vpcmpw k1, zmm2, zmm15, 1
    vpaddw zmm2, zmm2, zmm20
    vpsubw zmm2 {k1}, zmm2, zmm21
    vpsraw zmm2, zmm2, 4
    vpaddw zmm0, zmm0, zmm2
    vpmaxsw zmm0, zmm0, zmm4
    vpminsw zmm0, zmm0, zmm5

    vpcmpw k2, zmm3, zmm15, 1
    vpaddw zmm3, zmm3, zmm20
    vpsubw zmm3 {k2}, zmm3, zmm21
    vpsraw zmm3, zmm3, 4
    vpaddw zmm1, zmm1, zmm3
    vpmaxsw zmm1, zmm1, zmm6
    vpminsw zmm1, zmm1, zmm7

    ; Pack & store 8 rows of 8 bytes
    vpmovuswb ymm0, zmm0
    vpmovuswb ymm1, zmm1

    lea r11, [rdi + rsi*2]
    vmovq [rdi], xmm0
    vpextrq [rdi + rsi], xmm0, 1
    vextracti128 xmm2, ymm0, 1
    vmovq [r11], xmm2
    vpextrq [r11 + rsi], xmm2, 1

    lea r10, [r11 + rsi*2]
    lea r11, [r10 + rsi*2]
    vmovq [r10], xmm1
    vpextrq [r10 + rsi], xmm1, 1
    vextracti128 xmm3, ymm1, 1
    vmovq [r11], xmm3
    vpextrq [r11 + rsi], xmm3, 1

    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; =============================================================================
; 4. av1_wiener_7x7_64x64_asm
; rdi = dst, rsi = dst_stride, rdx = src, rcx = src_stride,
; r8 = h_filt[4] (int16), r9 = v_filt[4] (int16)
; Exploits symmetry: (p[x-k] + p[x+k]) * w[k] -> halves multiplications!
; =============================================================================
global av1_wiener_7x7_64x64_asm
align 64
av1_wiener_7x7_64x64_asm:
    push rbp
    mov rbp, rsp
    push r12
    and rsp, -64
    sub rsp, 9088               ; tmp[70][64] = 8960 bytes (64-byte aligned)

    ; Broadcast symmetric horizontal filter pairs [h0, h1] and [h2, h3]
    vpbroadcastd zmm16, [r8 + 0]    ; [h0, h1]
    vpbroadcastd zmm17, [r8 + 4]    ; [h2, h3]
    vpbroadcastd zmm18, [c_4_d]

    ; s_base = src - 3*src_stride
    lea rax, [rcx + rcx*2]
    mov r10, rdx
    sub r10, rax                ; r10 = current src row
    mov r11, rsp                ; r11 = current tmp row
    mov r12d, 70                ; 70 rows

align 16
.w_h_loop:
    ; --- Left 32 pixels (x = 0..31) ---
    vpmovzxbw zmm0, [r10 - 3]
    vpmovzxbw zmm1, [r10 + 3]
    vpaddw zmm0, zmm0, zmm1         ; s0 = p[-3] + p[+3]

    vpmovzxbw zmm1, [r10 - 2]
    vpmovzxbw zmm2, [r10 + 2]
    vpaddw zmm1, zmm1, zmm2         ; s1 = p[-2] + p[+2]

    vpunpcklwd zmm4, zmm0, zmm1
    vpunpckhwd zmm5, zmm0, zmm1
    vpmaddwd zmm8, zmm4, zmm16
    vpmaddwd zmm9, zmm5, zmm16

    vpmovzxbw zmm0, [r10 - 1]
    vpmovzxbw zmm1, [r10 + 1]
    vpaddw zmm0, zmm0, zmm1         ; s2 = p[-1] + p[+1]
    vpmovzxbw zmm1, [r10]           ; s3 = p[0]

    vpunpcklwd zmm4, zmm0, zmm1
    vpunpckhwd zmm5, zmm0, zmm1
    vpmaddwd zmm4, zmm4, zmm17
    vpmaddwd zmm5, zmm5, zmm17
    vpaddd zmm8, zmm8, zmm4
    vpaddd zmm9, zmm9, zmm5

    vpaddd zmm8, zmm8, zmm18
    vpaddd zmm9, zmm9, zmm18
    vpsrad zmm8, zmm8, 3
    vpsrad zmm9, zmm9, 3
    vpackssdw zmm8, zmm8, zmm9
    vmovdqa64 [r11], zmm8

    ; --- Right 32 pixels (x = 32..63) ---
    vpmovzxbw zmm0, [r10 + 29]      ; 32 - 3
    vpmovzxbw zmm1, [r10 + 35]      ; 32 + 3
    vpaddw zmm0, zmm0, zmm1

    vpmovzxbw zmm1, [r10 + 30]
    vpmovzxbw zmm2, [r10 + 34]
    vpaddw zmm1, zmm1, zmm2

    vpunpcklwd zmm4, zmm0, zmm1
    vpunpckhwd zmm5, zmm0, zmm1
    vpmaddwd zmm8, zmm4, zmm16
    vpmaddwd zmm9, zmm5, zmm16

    vpmovzxbw zmm0, [r10 + 31]
    vpmovzxbw zmm1, [r10 + 33]
    vpaddw zmm0, zmm0, zmm1
    vpmovzxbw zmm1, [r10 + 32]

    vpunpcklwd zmm4, zmm0, zmm1
    vpunpckhwd zmm5, zmm0, zmm1
    vpmaddwd zmm4, zmm4, zmm17
    vpmaddwd zmm5, zmm5, zmm17
    vpaddd zmm8, zmm8, zmm4
    vpaddd zmm9, zmm9, zmm5

    vpaddd zmm8, zmm8, zmm18
    vpaddd zmm9, zmm9, zmm18
    vpsrad zmm8, zmm8, 3
    vpsrad zmm9, zmm9, 3
    vpackssdw zmm8, zmm8, zmm9
    vmovdqa64 [r11 + 64], zmm8

    add r10, rcx
    add r11, 128
    dec r12d
    jnz .w_h_loop

    ; --- Vertical pass: 64 rows x 64 cols, symmetric 7-tap ---
    vpbroadcastd zmm16, [r9 + 0]    ; [v0, v1]
    vpbroadcastd zmm17, [r9 + 4]    ; [v2, v3]
    vpbroadcastd zmm18, [c_1024_d]
    vpxord zmm19, zmm19, zmm19

    mov r11, rsp
    mov r10, rdi
    mov r12d, 64

align 16
.w_v_loop:
    ; --- Left 32 pixels ---
    vmovdqa64 zmm0, [r11 + 0*128]
    vpaddw zmm0, zmm0, [r11 + 6*128]
    vmovdqa64 zmm1, [r11 + 1*128]
    vpaddw zmm1, zmm1, [r11 + 5*128]
    vpunpcklwd zmm4, zmm0, zmm1
    vpunpckhwd zmm5, zmm0, zmm1
    vpmaddwd zmm8, zmm4, zmm16
    vpmaddwd zmm9, zmm5, zmm16

    vmovdqa64 zmm0, [r11 + 2*128]
    vpaddw zmm0, zmm0, [r11 + 4*128]
    vmovdqa64 zmm1, [r11 + 3*128]
    vpunpcklwd zmm4, zmm0, zmm1
    vpunpckhwd zmm5, zmm0, zmm1
    vpmaddwd zmm4, zmm4, zmm17
    vpmaddwd zmm5, zmm5, zmm17
    vpaddd zmm8, zmm8, zmm4
    vpaddd zmm9, zmm9, zmm5

    vpaddd zmm8, zmm8, zmm18
    vpaddd zmm9, zmm9, zmm18
    vpsrad zmm8, zmm8, 11
    vpsrad zmm9, zmm9, 11
    vpackssdw zmm8, zmm8, zmm9
    vpmaxsw zmm8, zmm8, zmm19
    vpmovuswb [r10], zmm8

    ; --- Right 32 pixels ---
    vmovdqa64 zmm0, [r11 + 0*128 + 64]
    vpaddw zmm0, zmm0, [r11 + 6*128 + 64]
    vmovdqa64 zmm1, [r11 + 1*128 + 64]
    vpaddw zmm1, zmm1, [r11 + 5*128 + 64]
    vpunpcklwd zmm4, zmm0, zmm1
    vpunpckhwd zmm5, zmm0, zmm1
    vpmaddwd zmm8, zmm4, zmm16
    vpmaddwd zmm9, zmm5, zmm16

    vmovdqa64 zmm0, [r11 + 2*128 + 64]
    vpaddw zmm0, zmm0, [r11 + 4*128 + 64]
    vmovdqa64 zmm1, [r11 + 3*128 + 64]
    vpunpcklwd zmm4, zmm0, zmm1
    vpunpckhwd zmm5, zmm0, zmm1
    vpmaddwd zmm4, zmm4, zmm17
    vpmaddwd zmm5, zmm5, zmm17
    vpaddd zmm8, zmm8, zmm4
    vpaddd zmm9, zmm9, zmm5

    vpaddd zmm8, zmm8, zmm18
    vpaddd zmm9, zmm9, zmm18
    vpsrad zmm8, zmm8, 11
    vpsrad zmm9, zmm9, 11
    vpackssdw zmm8, zmm8, zmm9
    vpmaxsw zmm8, zmm8, zmm19
    vpmovuswb [r10 + 32], zmm8

    add r11, 128
    add r10, rsi
    dec r12d
    jnz .w_v_loop

    vzeroupper
    lea rsp, [rbp - 8]
    pop r12
    pop rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
