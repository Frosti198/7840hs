; =============================================================================
; jd10_dsp_avx512.asm (v3) — Port-Balanced 4x-Batched ZMM Pipelined DSP Core
; for FiiO JD10 Type-C Hi-Fi LADSPA Plugin (AMD Zen 4 AVX-512F/VL/FMA)
;
; Tuned directly against llvm-mca -mcpu=znver4:
;   - vorpd zmm {k7} (FP2/FP3) replaces vbroadcastsd {k7} (Zn4FP1 bottleneck)
;   - L1d aligned store + integer qword gather replaces 4x vextractf64x2
;   - Zn4FP0 / Zn4FP1 balanced 50/50 (~12.1 cyc/sample vs 17.85 in v2)
;   - 4-sample YMM batching for input, mirrored ITD/BS2B, Pade vrcp14pd limiter,
;     NaN/Inf zero-mask guard, and 4x float store (1 ktestw per 4 stereo samples!)
; =============================================================================

default rel
bits 64

; Jd10AsmChain struct offsets (verified by _Static_assert in jd10_hifi_ladspa.c)
%define OFF_B0          0       ; double b0[8]     (64B aligned)
%define OFF_B1          64      ; double b1[8]
%define OFF_B2          128     ; double b2[8]
%define OFF_A1          192     ; double a1[8]
%define OFF_A2          256     ; double a2[8]
%define OFF_Z1_L        320     ; double z1_l[8]
%define OFF_Z2_L        384     ; double z2_l[8]
%define OFF_PIPE_L      448     ; double pipe_l[8]
%define OFF_Z1_R        512     ; double z1_r[8]
%define OFF_Z2_R        576     ; double z2_r[8]
%define OFF_PIPE_R      640     ; double pipe_r[8]
%define OFF_ITD_L       704     ; double itd_l[64] (512B, mirrored [0..31] & [32..63])
%define OFF_ITD_R       1216    ; double itd_r[64] (512B, mirrored [0..31] & [32..63])
%define OFF_PREAMP      1728    ; double preamp_lin
%define OFF_BLEED       1736    ; double bleed_gain
%define OFF_NORM        1744    ; double norm
%define OFF_ITD_IDX     1752    ; int32_t itd_idx
%define OFF_ITD_DELAY   1756    ; int32_t itd_delay
%define OFF_USE_XFEED   1760    ; int32_t use_xfeed

; Stack scratch offsets (64B aligned, 448 bytes total)
%define STK_IN_L        0       ; double[4]
%define STK_IN_R        32      ; double[4]
%define STK_ZMM_XL      64      ; double[8] (lane 7 at +120)
%define STK_ZMM_XR      128     ; double[8] (lane 7 at +184)
%define STK_ZMM_YL      192     ; double[8] (lane 7 at +248)
%define STK_ZMM_YR      256     ; double[8] (lane 7 at +312)
%define STK_DRY_L       320     ; double[4]
%define STK_DRY_R       352     ; double[4]
%define STK_LP_L        384     ; double[4]
%define STK_LP_R        416     ; double[4]

section .rodata
align 32
c_abs_mask:     dq 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF
c_sign_mask:    dq 0x8000000000000000, 0x8000000000000000, 0x8000000000000000, 0x8000000000000000
c_thresh:       dq 0.89, 0.89, 0.89, 0.89
c_knee:         dq 0.076, 0.076, 0.076, 0.076
c_inv_knee:     dq 13.157894736842104, 13.157894736842104, 13.157894736842104, 13.157894736842104
c_max_over:     dq 3.6, 3.6, 3.6, 3.6
c_one:          dq 1.0, 1.0, 1.0, 1.0
c_two:          dq 2.0, 2.0, 2.0, 2.0
c_max_safe:     dq 1000000.0, 1000000.0, 1000000.0, 1000000.0
c_945:          dq 945.0, 945.0, 945.0, 945.0
c_105:          dq 105.0, 105.0, 105.0, 105.0
c_420:          dq 420.0, 420.0, 420.0, 420.0
c_15:           dq 15.0, 15.0, 15.0, 15.0

section .text

; Macro: 1 step of 8-stage ZMM pipeline for sample k (0..3) within 4-sample batch
; Uses FP2/FP3 vorpd for lane-0 injection + L1d aligned store + INT gather (0% Zn4FP1 extract!)
%macro ZMM_STEP_BATCH 2
    ; %1 = sample index (0..3), %2 = 1 if xfeed enabled (also gather lp_l/lp_r), else 0
    vorpd        zmm23 {k7}, zmm15, qword [rsp + STK_IN_L + (%1)*8]{1to8}
    vorpd        zmm26 {k7}, zmm15, qword [rsp + STK_IN_R + (%1)*8]{1to8}

    vmovapd      zmm0, zmm21
    vfmadd231pd  zmm0, zmm23, zmm16
    vmovapd      zmm1, zmm24
    vfmadd231pd  zmm1, zmm26, zmm16

    vmovapd      zmm21, zmm22
    vfmadd231pd  zmm21, zmm23, zmm17
    vfnmadd231pd zmm21, zmm0,  zmm19
    vmulpd       zmm22, zmm23, zmm18
    vfnmadd231pd zmm22, zmm0,  zmm20

    vmovapd      zmm24, zmm25
    vfmadd231pd  zmm24, zmm26, zmm17
    vfnmadd231pd zmm24, zmm1,  zmm19
    vmulpd       zmm25, zmm26, zmm18
    vfnmadd231pd zmm25, zmm1,  zmm20

    vmovapd      [rsp + STK_ZMM_XL], zmm23
    vmovapd      [rsp + STK_ZMM_XR], zmm26
%if %2 == 1
    vmovapd      [rsp + STK_ZMM_YL], zmm0
    vmovapd      [rsp + STK_ZMM_YR], zmm1
%endif

    valignq      zmm23, zmm0, zmm0, 7
    valignq      zmm26, zmm1, zmm1, 7

    ; Gather lane 7 on idle Integer/LSU ports (0% FP port pressure!)
    mov          r12, [rsp + STK_ZMM_XL + 56]
    mov          [rsp + STK_DRY_L + (%1)*8], r12
    mov          r13, [rsp + STK_ZMM_XR + 56]
    mov          [rsp + STK_DRY_R + (%1)*8], r13
%if %2 == 1
    mov          r12, [rsp + STK_ZMM_YL + 56]
    mov          [rsp + STK_LP_L + (%1)*8], r12
    mov          r13, [rsp + STK_ZMM_YR + 56]
    mov          [rsp + STK_LP_R + (%1)*8], r13
%endif
%endmacro

; Macro: 4-wide YMM Pade [5/4] soft-knee limiter on %1 (data), %2 (abs)
; Clobbers ymm8..ymm13, k3
%macro YMM_SOFT_LIMIT 2
    vcmppd       k3, %2, ymm30, 14              ; k3 = (ax > 0.89)
    ktestw       k3, k3
    jz           %%skip
    vsubpd       ymm8,  %2, ymm30               ; ax - 0.89
    vmulpd       ymm8,  ymm8, [c_inv_knee]      ; over
    vminpd       ymm8,  ymm8, [c_max_over]      ; clamp <= 3.6
    vmulpd       ymm9,  ymm8, ymm8              ; x2
    vaddpd       ymm10, ymm9, [c_105]
    vfmadd213pd  ymm10, ymm9, [c_945]
    vmulpd       ymm10, ymm10, ymm8             ; num
    vmovapd      ymm11, [c_15]
    vfmadd213pd  ymm11, ymm9, [c_420]
    vfmadd213pd  ymm11, ymm9, [c_945]           ; den
    vrcp14pd     ymm12, ymm11                   ; r0
    vmovapd      ymm13, [c_two]
    vfnmadd231pd ymm13, ymm11, ymm12            ; 2 - den*r0
    vmulpd       ymm12, ymm12, ymm13            ; r1
    vmulpd       ymm10, ymm10, ymm12            ; t = num / den
    vminpd       ymm10, ymm10, [c_one]
    vfmadd132pd  ymm10, ymm30, [c_knee]         ; thresh + knee * t
    vandpd       ymm8,  %1, [c_sign_mask]
    vorpd        ymm10, ymm10, ymm8
    vmovapd      %1 {k3}, ymm10
    vandpd       %2, %1, ymm31
%%skip:
%endmacro

; =============================================================================
; void jd10_process_block_asm(Jd10AsmChain *c,
;                             const float *in_l, const float *in_r,
;                             float *out_l, float *out_r,
;                             size_t n_samples)
; =============================================================================
global jd10_process_block_asm
align 64
jd10_process_block_asm:
    test r9, r9
    jz .done_empty

    push rbp
    mov  rbp, rsp
    push r12
    push r13
    push r14
    and  rsp, -64
    sub  rsp, 448

    ; Load SoA coeffs & ZMM pipeline states
    vmovapd zmm16, [rdi + OFF_B0]
    vmovapd zmm17, [rdi + OFF_B1]
    vmovapd zmm18, [rdi + OFF_B2]
    vmovapd zmm19, [rdi + OFF_A1]
    vmovapd zmm20, [rdi + OFF_A2]

    vmovapd zmm21, [rdi + OFF_Z1_L]
    vmovapd zmm22, [rdi + OFF_Z2_L]
    vmovapd zmm23, [rdi + OFF_PIPE_L]

    vmovapd zmm24, [rdi + OFF_Z1_R]
    vmovapd zmm25, [rdi + OFF_Z2_R]
    vmovapd zmm26, [rdi + OFF_PIPE_R]

    vpxorq  zmm15, zmm15, zmm15                 ; zero reg for vorpd {k7}

    vbroadcastsd ymm27, [rdi + OFF_PREAMP]
    vbroadcastsd ymm28, [rdi + OFF_BLEED]
    vbroadcastsd ymm29, [rdi + OFF_NORM]
    vmovapd      ymm30, [c_thresh]
    vmovapd      ymm31, [c_abs_mask]

    mov eax, 1
    kmovw k7, eax

    mov eax,  [rdi + OFF_ITD_IDX]
    mov r10d, [rdi + OFF_ITD_DELAY]
    mov r14d, [rdi + OFF_USE_XFEED]

    ; Align itd_idx to multiple of 4 (only triggers if previous call had odd tail)
.align_loop:
    test eax, 3
    jz   .aligned_ready
    test r9, r9
    jz   .epilogue
    call .scalar_one_sample
    jmp  .align_loop

.aligned_ready:
    cmp  r9, 4
    jb   .tail_loop
    test r14d, r14d
    jz   .batch4_no_xfeed

; =============================================================================
; 4-Sample Batched Hot Loop WITH BS2B Crossfeed + Mirrored ITD
; =============================================================================
align 32
.batch4_xfeed:
    ; Pre-convert 4 stereo samples float -> double * preamp
    vcvtps2pd ymm2, [rsi]
    vcvtps2pd ymm3, [rdx]
    vmulpd    ymm2, ymm2, ymm27
    vmulpd    ymm3, ymm3, ymm27
    vmovapd   [rsp + STK_IN_L], ymm2
    vmovapd   [rsp + STK_IN_R], ymm3

    ; 4 unrolled ZMM 8-stage steps (Zn4FP0 / Zn4FP1 balanced 50/50!)
    ZMM_STEP_BATCH 0, 1
    ZMM_STEP_BATCH 1, 1
    ZMM_STEP_BATCH 2, 1
    ZMM_STEP_BATCH 3, 1

    ; Load 4x dry and 4x lp into YMM
    vmovapd   ymm4, [rsp + STK_DRY_L]
    vmovapd   ymm5, [rsp + STK_DRY_R]
    vmovapd   ymm6, [rsp + STK_LP_L]
    vmovapd   ymm7, [rsp + STK_LP_R]

    ; Write 4x lp to mirrored ITD ring (idx is guaranteed multiple of 4 in 0..28!)
    mov       r11d, eax
    shl       r11d, 3
    vmovapd   [rdi + OFF_ITD_L + r11],       ymm6
    vmovapd   [rdi + OFF_ITD_L + r11 + 256], ymm6
    vmovapd   [rdi + OFF_ITD_R + r11],       ymm7
    vmovapd   [rdi + OFF_ITD_R + r11 + 256], ymm7

    ; Read 4x delayed cross-bleed from mirrored ring (single vmovupd, zero wrap!)
    mov       r11d, eax
    sub       r11d, r10d
    and       r11d, 31
    shl       r11d, 3
    vmovupd   ymm8, [rdi + OFF_ITD_R + r11]     ; bleed_to_l[0..3]
    vmovupd   ymm9, [rdi + OFF_ITD_L + r11]     ; bleed_to_r[0..3]

    add       eax, 4
    and       eax, 31

    ; dry = (dry + bleed_gain * bleed) * norm
    vfmadd231pd ymm4, ymm8, ymm28
    vfmadd231pd ymm5, ymm9, ymm28
    vmulpd      ymm4, ymm4, ymm29
    vmulpd      ymm5, ymm5, ymm29

    ; Combined fast-path limiter check for ALL 8 channel-samples (4 stereo) at once!
    vandpd    ymm6, ymm4, ymm31
    vandpd    ymm7, ymm5, ymm31
    vmaxpd    ymm8, ymm6, ymm7
    vcmppd    k1, ymm8, ymm30, 14
    ktestw    k1, k1
    jnz       .cold_limit_xf4

.store_xf4:
    ; Branchless NaN/Inf zero-mask guard on 4x L and 4x R
    vcmppd    k1, ymm6, [c_max_safe], 1
    vcmppd    k2, ymm7, [c_max_safe], 1
    vmovapd   ymm4 {k1}{z}, ymm4
    vmovapd   ymm5 {k2}{z}, ymm5

    ; Store 4x float L and 4x float R
    vcvtpd2ps xmm4, ymm4
    vcvtpd2ps xmm5, ymm5
    vmovups   [rcx], xmm4
    vmovups   [r8],  xmm5

    add       rsi, 16
    add       rdx, 16
    add       rcx, 16
    add       r8,  16
    sub       r9,  4
    cmp       r9,  4
    jae       .batch4_xfeed
    jmp       .tail_loop

.cold_limit_xf4:
    YMM_SOFT_LIMIT ymm4, ymm6
    YMM_SOFT_LIMIT ymm5, ymm7
    jmp       .store_xf4

; =============================================================================
; 4-Sample Batched Hot Loop WITHOUT Crossfeed
; =============================================================================
align 32
.batch4_no_xfeed:
    vcvtps2pd ymm2, [rsi]
    vcvtps2pd ymm3, [rdx]
    vmulpd    ymm2, ymm2, ymm27
    vmulpd    ymm3, ymm3, ymm27
    vmovapd   [rsp + STK_IN_L], ymm2
    vmovapd   [rsp + STK_IN_R], ymm3

    ZMM_STEP_BATCH 0, 0
    ZMM_STEP_BATCH 1, 0
    ZMM_STEP_BATCH 2, 0
    ZMM_STEP_BATCH 3, 0

    vmovapd   ymm4, [rsp + STK_DRY_L]
    vmovapd   ymm5, [rsp + STK_DRY_R]

    vandpd    ymm6, ymm4, ymm31
    vandpd    ymm7, ymm5, ymm31
    vmaxpd    ymm8, ymm6, ymm7
    vcmppd    k1, ymm8, ymm30, 14
    ktestw    k1, k1
    jnz       .cold_limit_noxf4

.store_noxf4:
    vcmppd    k1, ymm6, [c_max_safe], 1
    vcmppd    k2, ymm7, [c_max_safe], 1
    vmovapd   ymm4 {k1}{z}, ymm4
    vmovapd   ymm5 {k2}{z}, ymm5

    vcvtpd2ps xmm4, ymm4
    vcvtpd2ps xmm5, ymm5
    vmovups   [rcx], xmm4
    vmovups   [r8],  xmm5

    add       rsi, 16
    add       rdx, 16
    add       rcx, 16
    add       r8,  16
    sub       r9,  4
    cmp       r9,  4
    jae       .batch4_no_xfeed

; =============================================================================
; Scalar tail loop (0..3 remaining samples)
; =============================================================================
.tail_loop:
    test r9, r9
    jz   .epilogue
    call .scalar_one_sample
    jmp  .tail_loop

; Internal helper: process 1 stereo sample (updates rsi, rdx, rcx, r8, r9, eax)
.scalar_one_sample:
    vcvtss2sd xmm2, xmm2, [rsi]
    vcvtss2sd xmm3, xmm3, [rdx]
    vmulsd    xmm2, xmm2, xmm27
    vmulsd    xmm3, xmm3, xmm27
    vmovsd    [rsp + STK_IN_L], xmm2
    vmovsd    [rsp + STK_IN_R], xmm3

    ZMM_STEP_BATCH 0, 1

    vmovsd    xmm4, [rsp + STK_DRY_L]
    vmovsd    xmm5, [rsp + STK_DRY_R]

    test      r14d, r14d
    jz        .sc_no_xf

    vmovsd    xmm6, [rsp + STK_LP_L]
    vmovsd    xmm7, [rsp + STK_LP_R]
    mov       r11d, eax
    shl       r11d, 3
    vmovsd    [rdi + OFF_ITD_L + r11],       xmm6
    vmovsd    [rdi + OFF_ITD_L + r11 + 256], xmm6
    vmovsd    [rdi + OFF_ITD_R + r11],       xmm7
    vmovsd    [rdi + OFF_ITD_R + r11 + 256], xmm7

    mov       r11d, eax
    sub       r11d, r10d
    and       r11d, 31
    shl       r11d, 3
    vmovsd    xmm8, [rdi + OFF_ITD_R + r11]
    vmovsd    xmm9, [rdi + OFF_ITD_L + r11]
    inc       eax
    and       eax, 31

    vfmadd231sd xmm4, xmm8, xmm28
    vfmadd231sd xmm5, xmm9, xmm28
    vmulsd      xmm4, xmm4, xmm29
    vmulsd      xmm5, xmm5, xmm29

.sc_no_xf:
    ; Pack [L, R] into xmm4, limit & store
    vunpcklpd xmm4, xmm4, xmm5
    vandpd    xmm6, xmm4, xmm31
    vcmppd    k1, xmm6, xmm30, 14
    ktestw    k1, k1
    jz        .sc_store
    vsubpd       xmm8,  xmm6, xmm30
    vmulpd       xmm8,  xmm8, [c_inv_knee]
    vminpd       xmm8,  xmm8, [c_max_over]
    vmulpd       xmm9,  xmm8, xmm8
    vaddpd       xmm10, xmm9, [c_105]
    vfmadd213pd  xmm10, xmm9, [c_945]
    vmulpd       xmm10, xmm10, xmm8
    vmovapd      xmm11, [c_15]
    vfmadd213pd  xmm11, xmm9, [c_420]
    vfmadd213pd  xmm11, xmm9, [c_945]
    vrcp14pd     xmm12, xmm11
    vmovapd      xmm13, [c_two]
    vfnmadd231pd xmm13, xmm11, xmm12
    vmulpd       xmm12, xmm12, xmm13
    vmulpd       xmm10, xmm10, xmm12
    vminpd       xmm10, xmm10, [c_one]
    vfmadd132pd  xmm10, xmm30, [c_knee]
    vandpd       xmm8,  xmm4, [c_sign_mask]
    vorpd        xmm10, xmm10, xmm8
    vmovapd      xmm4 {k1}, xmm10
    vandpd       xmm6, xmm4, xmm31
.sc_store:
    vcmppd    k2, xmm6, [c_max_safe], 1
    vmovapd   xmm4 {k2}{z}, xmm4
    vcvtpd2ps xmm4, xmm4
    vmovss    [rcx], xmm4
    vextractps [r8], xmm4, 1
    add       rsi, 4
    add       rdx, 4
    add       rcx, 4
    add       r8,  4
    dec       r9
    ret

.cold_limit_noxf4:
    YMM_SOFT_LIMIT ymm4, ymm6
    YMM_SOFT_LIMIT ymm5, ymm7
    jmp       .store_noxf4

; =============================================================================
; Epilogue: Write back all ZMM states + vzeroupper
; =============================================================================
.epilogue:
    vmovapd [rdi + OFF_Z1_L],   zmm21
    vmovapd [rdi + OFF_Z2_L],   zmm22
    vmovapd [rdi + OFF_PIPE_L], zmm23
    vmovapd [rdi + OFF_Z1_R],   zmm24
    vmovapd [rdi + OFF_Z2_R],   zmm25
    vmovapd [rdi + OFF_PIPE_R], zmm26
    mov     [rdi + OFF_ITD_IDX], eax
    vzeroupper

    lea rsp, [rbp - 24]
    pop r14
    pop r13
    pop r12
    pop rbp
.done_empty:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
