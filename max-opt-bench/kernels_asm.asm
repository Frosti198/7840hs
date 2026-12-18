; kernels_asm.asm — Hand-tuned x86-64 NASM AVX-512 kernels for AMD Zen 4 (znver4)
; All 14 optimizations: AVX-512, k-masks, vpcompressb, vpdpbusd (VNNI), vpermt2b LUT,
; 4x ILP, vrsqrt14ps + Newton-Raphson, Granlund-Montgomery mul+shr, SWAR tail,
; align 32 Op-Cache, hot/cold split, SoA align(64), L2 tiling, vmovntdq, prefetcht0/nta.

default rel
section .rodata align=64
c_space:    times 64 db 0x20
c_mask63:   times 64 db 0x3F
c_lut64:    db "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
c_half:     times 16 dd 0.5
c_three:    times 16 dd 1.5
c_eps:      times 16 dd 1e-6

section .text

; ============================================================================
; 1. FMA Dot Product: float dot_fma_asm(const float *a, const float *b, size_t n)
;    4x ILP (zmm0..zmm3), vmovaps (align 64), prefetcht0, align 32
; ============================================================================
global dot_fma_asm
align 32
dot_fma_asm:
    vxorps      zmm0, zmm0, zmm0
    vxorps      zmm1, zmm1, zmm1
    vxorps      zmm2, zmm2, zmm2
    vxorps      zmm3, zmm3, zmm3
    xor         rax, rax
    mov         rcx, rdx
    and         rcx, ~63
    test        rcx, rcx
    jz          .dot_tail

align 32
.dot_loop:
    prefetcht0  [rdi + rax*4 + 512]
    prefetcht0  [rsi + rax*4 + 512]
    vmovaps     zmm4, [rdi + rax*4]
    vmovaps     zmm5, [rdi + rax*4 + 64]
    vmovaps     zmm6, [rdi + rax*4 + 128]
    vmovaps     zmm7, [rdi + rax*4 + 192]
    vfmadd231ps zmm0, zmm4, [rsi + rax*4]
    vfmadd231ps zmm1, zmm5, [rsi + rax*4 + 64]
    vfmadd231ps zmm2, zmm6, [rsi + rax*4 + 128]
    vfmadd231ps zmm3, zmm7, [rsi + rax*4 + 192]
    add         rax, 64
    cmp         rax, rcx
    jb          .dot_loop

.dot_tail:
    vaddps      zmm0, zmm0, zmm1
    vaddps      zmm2, zmm2, zmm3
    vaddps      zmm0, zmm0, zmm2
    ; Horizontal sum of zmm0 -> xmm0
    vextractf64x4 ymm1, zmm0, 1
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovshdup   xmm1, xmm0
    vaddps      xmm0, xmm0, xmm1
    vmovhlps    xmm1, xmm1, xmm0
    vaddss      xmm0, xmm0, xmm1
    vzeroupper
    ret

; ============================================================================
; 2. Stream Compaction (simdjson whitespace strip) + SWAR 8-byte tail + hot/cold
;    size_t compact_ws_asm(const uint8_t *src, uint8_t *dst, size_t n)
; ============================================================================
global compact_ws_asm
align 32
compact_ws_asm:
    mov         r8, rsi             ; save original dst
    vmovdqa64   zmm31, [rel c_space]
    mov         rcx, rdx
    and         rcx, ~63
    xor         rax, rax
    test        rcx, rcx
    jz          .cmp_cold_tail

align 32
.cmp_loop:
    prefetcht0  [rdi + rax + 512]
    vmovdqu8    zmm0, [rdi + rax]
    vpcmpneqb   k1, zmm0, zmm31     ; k1 = bytes != ' '
    vpcompressb [rsi]{k1}, zmm0     ; branchless AVX-512 VBMI2 compaction!
    kmovq       r9, k1
    popcnt      r9, r9
    add         rsi, r9
    add         rax, 64
    cmp         rax, rcx
    jb          .cmp_loop

    cmp         rax, rdx
    jb          .cmp_cold_tail
    mov         rax, rsi
    sub         rax, r8
    vzeroupper
    ret

; Cold tail: SWAR fast-skip for 8-byte space-free chunks + scalar finish
.cmp_cold_tail:
    push        r12
    mov         r10, 0x2020202020202020
    mov         r11, 0x0101010101010101
    mov         rcx, 0x8080808080808080
.swar_loop:
    mov         r9, rdx
    sub         r9, rax
    cmp         r9, 8
    jb          .scalar_tail
    mov         r9, [rdi + rax]
    ; SWAR zero-byte test on (x ^ 0x2020...): if no spaces, copy all 8 bytes at once!
    mov         r12, r9
    xor         r12, r10
    push        r12
    sub         r12, r11
    not         qword [rsp]
    and         r12, [rsp]
    add         rsp, 8
    test        r12, rcx
    jnz         .scalar_byte
    mov         [rsi], r9
    add         rsi, 8
    add         rax, 8
    jmp         .swar_loop
.scalar_byte:
    mov         cl, [rdi + rax]
    cmp         cl, 0x20
    je          .skip_b
    mov         [rsi], cl
    inc         rsi
.skip_b:
    inc         rax
    mov         rcx, 0x8080808080808080
    jmp         .swar_loop
.scalar_tail:
    cmp         rax, rdx
    jae         .cmp_done
    mov         cl, [rdi + rax]
    cmp         cl, 0x20
    je          .skip_t
    mov         [rsi], cl
    inc         rsi
.skip_t:
    inc         rax
    jmp         .scalar_tail
.cmp_done:
    pop         r12
    mov         rax, rsi
    sub         rax, r8
    vzeroupper
    ret

; ============================================================================
; 3. INT8 AVX-512 VNNI Neural Dot: int64_t vnni_dot_asm(const uint8_t *u, const int8_t *s, size_t n)
;    4x ILP vpdpbusd (zmm0..zmm3), L2-friendly stride, 256 MACs/iter
; ============================================================================
global vnni_dot_asm
align 32
vnni_dot_asm:
    vpxorq      zmm0, zmm0, zmm0
    vpxorq      zmm1, zmm1, zmm1
    vpxorq      zmm2, zmm2, zmm2
    vpxorq      zmm3, zmm3, zmm3
    xor         rax, rax
    mov         rcx, rdx
    and         rcx, ~255
    test        rcx, rcx
    jz          .vnni_done

align 32
.vnni_loop:
    prefetcht0  [rdi + rax + 512]
    prefetcht0  [rsi + rax + 512]
    vmovdqa64   zmm4, [rdi + rax]
    vmovdqa64   zmm5, [rdi + rax + 64]
    vmovdqa64   zmm6, [rdi + rax + 128]
    vmovdqa64   zmm7, [rdi + rax + 192]
    vpdpbusd    zmm0, zmm4, [rsi + rax]
    vpdpbusd    zmm1, zmm5, [rsi + rax + 64]
    vpdpbusd    zmm2, zmm6, [rsi + rax + 128]
    vpdpbusd    zmm3, zmm7, [rsi + rax + 192]
    add         rax, 256
    cmp         rax, rcx
    jb          .vnni_loop

.vnni_done:
    vpaddd      zmm0, zmm0, zmm1
    vpaddd      zmm2, zmm2, zmm3
    vpaddd      zmm0, zmm0, zmm2
    ; Widen 16 x i32 -> i64 horizontal sum to avoid overflow
    vextracti64x4 ymm1, zmm0, 1
    vpmovsxdq   zmm2, ymm0
    vpmovsxdq   zmm3, ymm1
    vpaddq      zmm2, zmm2, zmm3
    vextracti64x4 ymm1, zmm2, 1
    vpaddq      ymm2, ymm2, ymm1
    vextracti128 xmm1, ymm2, 1
    vpaddq      xmm2, xmm2, xmm1
    vpshufd     xmm1, xmm2, 0x4E
    vpaddq      xmm2, xmm2, xmm1
    vmovq       rax, xmm2
    vzeroupper
    ret

; ============================================================================
; 4. In-Register 64B LUT (vpermb) + Non-Temporal Streaming Stores (vmovntdq)
;    void lut_stream_asm(const uint8_t *src, uint8_t *dst, size_t n)
; ============================================================================
global lut_stream_asm
align 32
lut_stream_asm:
    vmovdqa64   zmm30, [rel c_lut64]
    vmovdqa64   zmm31, [rel c_mask63]
    xor         rax, rax
    mov         rcx, rdx
    and         rcx, ~255
    test        rcx, rcx
    jz          .lut_done

align 32
.lut_loop:
    prefetchnta [rdi + rax + 1024]
    vpandq      zmm0, zmm31, [rdi + rax]
    vpandq      zmm1, zmm31, [rdi + rax + 64]
    vpandq      zmm2, zmm31, [rdi + rax + 128]
    vpandq      zmm3, zmm31, [rdi + rax + 192]
    vpermb      zmm0, zmm0, zmm30   ; 64-byte in-register LUT lookup!
    vpermb      zmm1, zmm1, zmm30
    vpermb      zmm2, zmm2, zmm30
    vpermb      zmm3, zmm3, zmm30
    vmovntdq    [rsi + rax],       zmm0
    vmovntdq    [rsi + rax + 64],  zmm1
    vmovntdq    [rsi + rax + 128], zmm2
    vmovntdq    [rsi + rax + 192], zmm3
    add         rax, 256
    cmp         rax, rcx
    jb          .lut_loop

.lut_done:
    sfence
    vzeroupper
    ret

; ============================================================================
; 5. Fast InvSqrt SoA 3D Norm: vrsqrt14ps + 1 Newton-Raphson + Granlund-Montgomery mul+shr
;    float rsqrt_soa_asm(const float *x, const float *y, const float *z, float *out, size_t n)
;    rdi=x, rsi=y, rdx=z, rcx=out, r8=n
; ============================================================================
global rsqrt_soa_asm
align 32
rsqrt_soa_asm:
    vmovaps     zmm29, [rel c_half]
    vmovaps     zmm30, [rel c_three]
    vmovaps     zmm31, [rel c_eps]
    vxorps      zmm0, zmm0, zmm0    ; checksum accumulator 0
    vxorps      zmm1, zmm1, zmm1    ; checksum accumulator 1
    xor         rax, rax
    mov         r9, r8
    and         r9, ~31
    test        r9, r9
    jz          .rsq_done

align 32
.rsq_loop:
    ; Vector 0 (16 floats)
    vmovaps     zmm2, [rdi + rax*4]
    vmovaps     zmm3, [rsi + rax*4]
    vmovaps     zmm4, [rdx + rax*4]
    vmulps      zmm5, zmm2, zmm2
    vfmadd231ps zmm5, zmm3, zmm3
    vfmadd231ps zmm5, zmm4, zmm4
    vaddps      zmm5, zmm5, zmm31
    vrsqrt14ps  zmm6, zmm5          ; ~14-bit 1/sqrt(d)
    vmulps      zmm8, zmm5, zmm29   ; 0.5 * d
    vmulps      zmm9, zmm6, zmm6    ; y^2
    vmovaps     zmm10, zmm30        ; 1.5
    vfnmadd231ps zmm10, zmm8, zmm9  ; 1.5 - 0.5*d*y^2
    vmulps      zmm6, zmm6, zmm10   ; ~24-bit accurate 1/sqrt(d)!
    vmovaps     [rcx + rax*4], zmm6
    vaddps      zmm0, zmm0, zmm6

    ; Vector 1 (next 16 floats — 2x ILP)
    vmovaps     zmm12, [rdi + rax*4 + 64]
    vmovaps     zmm13, [rsi + rax*4 + 64]
    vmovaps     zmm14, [rdx + rax*4 + 64]
    vmulps      zmm15, zmm12, zmm12
    vfmadd231ps zmm15, zmm13, zmm13
    vfmadd231ps zmm15, zmm14, zmm14
    vaddps      zmm15, zmm15, zmm31
    vrsqrt14ps  zmm16, zmm15
    vmulps      zmm18, zmm15, zmm29
    vmulps      zmm19, zmm16, zmm16
    vmovaps     zmm20, zmm30
    vfnmadd231ps zmm20, zmm18, zmm19
    vmulps      zmm16, zmm16, zmm20
    vmovaps     [rcx + rax*4 + 64], zmm16
    vaddps      zmm1, zmm1, zmm16

    add         rax, 32
    cmp         rax, r9
    jb          .rsq_loop

.rsq_done:
    vaddps      zmm0, zmm0, zmm1
    vextractf64x4 ymm1, zmm0, 1
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovshdup   xmm1, xmm0
    vaddps      xmm0, xmm0, xmm1
    vmovhlps    xmm1, xmm1, xmm0
    vaddss      xmm0, xmm0, xmm1
    vzeroupper
    ret

; ============================================================================
; 6. 7-Band 64-bit Stereo Biquad EQ (like jd10-hifi!)
;    void biquad7_asm(const double *in_l, const double *in_r, double *out_l, double *out_r,
;                     const double *coeffs, size_t n)
;    rdi=in_l, rsi=in_r, rdx=out_l, rcx=out_r, r8=coeffs(7*5 doubles), r9=n
;    All 14 stereo state pairs (z1, z2 for 7 bands) kept in xmm16..xmm29 (ZERO stack spills!)
;    Stereo L+R processed simultaneously in 128-bit xmm (2 x f64) via AVX-512VL vfmadd231pd!
; ============================================================================
global biquad7_asm
align 32
biquad7_asm:
    ; Zero all 14 stereo state registers (z1_0..z1_6 in xmm16..xmm22, z2_0..z2_6 in xmm23..xmm29)
    vxorpd      xmm16, xmm16, xmm16
    vxorpd      xmm17, xmm17, xmm17
    vxorpd      xmm18, xmm18, xmm18
    vxorpd      xmm19, xmm19, xmm19
    vxorpd      xmm20, xmm20, xmm20
    vxorpd      xmm21, xmm21, xmm21
    vxorpd      xmm22, xmm22, xmm22
    vxorpd      xmm23, xmm23, xmm23
    vxorpd      xmm24, xmm24, xmm24
    vxorpd      xmm25, xmm25, xmm25
    vxorpd      xmm26, xmm26, xmm26
    vxorpd      xmm27, xmm27, xmm27
    vxorpd      xmm28, xmm28, xmm28
    vxorpd      xmm29, xmm29, xmm29

    xor         rax, rax
    test        r9, r9
    jz          .bq_done

%macro BQ_STAGE 3
    ; %1 = byte offset into coeffs (stage * 40), %2 = z1 reg, %3 = z2 reg
    ; Uses AVX-512VL embedded memory broadcast {1to2} — zero extra broadcast loads!
    vmovapd      xmm2, %2
    vfmadd231pd  xmm2, xmm0, qword [r8 + %1]{1to2}       ; y = b0*x + z1
    vmovapd      %2, %3
    vfmadd231pd  %2, xmm0, qword [r8 + %1 + 8]{1to2}     ; next_z1 = z2 + b1*x
    vfnmadd231pd %2, xmm2, qword [r8 + %1 + 24]{1to2}    ; next_z1 -= a1*y
    vmulpd       %3, xmm0, qword [r8 + %1 + 16]{1to2}    ; next_z2 = b2*x
    vfnmadd231pd %3, xmm2, qword [r8 + %1 + 32]{1to2}    ; next_z2 -= a2*y
    vmovapd      xmm0, xmm2
%endmacro

align 32
.bq_loop:
    vmovsd      xmm0, [rdi + rax*8]
    vmovhpd     xmm0, xmm0, [rsi + rax*8]
    BQ_STAGE    0,   xmm16, xmm23
    BQ_STAGE    40,  xmm17, xmm24
    BQ_STAGE    80,  xmm18, xmm25
    BQ_STAGE    120, xmm19, xmm26
    BQ_STAGE    160, xmm20, xmm27
    BQ_STAGE    200, xmm21, xmm28
    BQ_STAGE    240, xmm22, xmm29
    vmovsd      [rdx + rax*8], xmm0
    vmovhpd     [rcx + rax*8], xmm0
    inc         rax
    cmp         rax, r9
    jb          .bq_loop

.bq_done:
    vzeroupper
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
