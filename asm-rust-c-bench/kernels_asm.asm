; kernels_asm.asm — 5 AVX-512 x86-64 (Zen 4) kernels in NASM syntax (System V AMD64 ABI)
; Assemble with: nasm -f elf64 -o kernels_asm.o kernels_asm.asm

default rel

section .text

global asm_dot_f32
global asm_filter8_u8
global asm_filter8_dav1d
global asm_compact_ws
global asm_lut64_xor
global asm_pointer_chase
global asm_aosoa_step
global asm_aosoa_step_opt
global asm_aosoa_stream_vmovaps
global asm_aosoa_stream_nt

; ---------------------------------------------------------------------------
; 1. float asm_dot_f32(const float *a [rdi], const float *b [rsi], size_t n [rdx])
; ---------------------------------------------------------------------------
align 32
asm_dot_f32:
    vxorps  xmm0, xmm0, xmm0
    vxorps  xmm1, xmm1, xmm1
    vxorps  xmm2, xmm2, xmm2
    vxorps  xmm3, xmm3, xmm3
    xor     rcx, rcx

    cmp     rdx, 64
    jb      .vec16_check

align 16
.vec64_loop:
    vmovups zmm4, [rdi + rcx*4]
    vfmadd231ps zmm0, zmm4, [rsi + rcx*4]
    vmovups zmm5, [rdi + rcx*4 + 64]
    vfmadd231ps zmm1, zmm5, [rsi + rcx*4 + 64]
    vmovups zmm6, [rdi + rcx*4 + 128]
    vfmadd231ps zmm2, zmm6, [rsi + rcx*4 + 128]
    vmovups zmm7, [rdi + rcx*4 + 192]
    vfmadd231ps zmm3, zmm7, [rsi + rcx*4 + 192]
    add     rcx, 64
    sub     rdx, 64
    cmp     rdx, 64
    jae     .vec64_loop

.vec16_check:
    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
    vaddps  zmm0, zmm0, zmm2

    cmp     rdx, 16
    jb      .hsum

align 16
.vec16_loop:
    vmovups zmm4, [rdi + rcx*4]
    vfmadd231ps zmm0, zmm4, [rsi + rcx*4]
    add     rcx, 16
    sub     rdx, 16
    cmp     rdx, 16
    jae     .vec16_loop

.hsum:
    vextractf32x8 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0

    test    rdx, rdx
    jz      .done

.tail:
    vmovss  xmm1, [rdi + rcx*4]
    vfmadd231ss xmm0, xmm1, [rsi + rcx*4]
    inc     rcx
    dec     rdx
    jnz     .tail

.done:
    vzeroupper
    ret

; ---------------------------------------------------------------------------
; 2. void asm_filter8_u8(uint8_t *dst [rdi], const uint8_t *src [rsi], size_t n [rdx])
;    8-tap symmetric filter [-1, 3, -7, 21, 21, -7, 3, -1], (sum + 16) >> 5 clamped [0..255]
;    src has at least n + 7 readable bytes.
; ---------------------------------------------------------------------------
align 32
asm_filter8_u8:
    xor     rcx, rcx
    cmp     rdx, 32
    jb      .scalar

    mov     eax, 21
    vpbroadcastw zmm21, eax
    mov     eax, 7
    vpbroadcastw zmm22, eax
    mov     eax, 3
    vpbroadcastw zmm23, eax
    mov     eax, 16
    vpbroadcastw zmm24, eax
    vpxorq  zmm25, zmm25, zmm25

align 16
.vec32_loop:
    ; Symmetric pairs: (s0+s7), (s1+s6), (s2+s5), (s3+s4)
    vpmovzxbw zmm0, [rsi + rcx]
    vpmovzxbw zmm1, [rsi + rcx + 7]
    vpaddw    zmm0, zmm0, zmm1

    vpmovzxbw zmm1, [rsi + rcx + 1]
    vpmovzxbw zmm2, [rsi + rcx + 6]
    vpaddw    zmm1, zmm1, zmm2

    vpmovzxbw zmm2, [rsi + rcx + 2]
    vpmovzxbw zmm3, [rsi + rcx + 5]
    vpaddw    zmm2, zmm2, zmm3

    vpmovzxbw zmm3, [rsi + rcx + 3]
    vpmovzxbw zmm4, [rsi + rcx + 4]
    vpaddw    zmm3, zmm3, zmm4

    ; acc = 21*(s3+s4) + 3*(s1+s6) - 7*(s2+s5) - (s0+s7) + 16
    vpmullw   zmm3, zmm3, zmm21
    vpmullw   zmm1, zmm1, zmm23
    vpaddw    zmm3, zmm3, zmm1
    vpmullw   zmm2, zmm2, zmm22
    vpsubw    zmm3, zmm3, zmm2
    vpsubw    zmm3, zmm3, zmm0
    vpaddw    zmm3, zmm3, zmm24
    vpsraw    zmm3, zmm3, 5

    ; Clamp signed i16 -> u8 [0..255] directly to memory
    vpmaxsw   zmm3, zmm3, zmm25
    vpmovuswb [rdi + rcx], zmm3

    add     rcx, 32
    sub     rdx, 32
    cmp     rdx, 32
    jae     .vec32_loop

.scalar:
    test    rdx, rdx
    jz      .done

.scalar_loop:
    movzx   r8d,  byte [rsi + rcx]
    movzx   r9d,  byte [rsi + rcx + 7]
    add     r8d,  r9d                   ; s0 + s7
    neg     r8d                         ; -(s0 + s7)

    movzx   r9d,  byte [rsi + rcx + 1]
    movzx   r10d, byte [rsi + rcx + 6]
    add     r9d,  r10d
    lea     r9d,  [r9d + r9d*2]         ; + 3*(s1 + s6)
    add     r8d,  r9d

    movzx   r9d,  byte [rsi + rcx + 2]
    movzx   r10d, byte [rsi + rcx + 5]
    add     r9d,  r10d
    imul    r9d,  r9d, 7
    sub     r8d,  r9d                   ; - 7*(s2 + s5)

    movzx   r9d,  byte [rsi + rcx + 3]
    movzx   r10d, byte [rsi + rcx + 4]
    add     r9d,  r10d
    imul    r9d,  r9d, 21
    add     r8d,  r9d                   ; + 21*(s3 + s4)

    add     r8d,  16
    sar     r8d,  5
    xor     r9d,  r9d
    test    r8d,  r8d
    cmovs   r8d,  r9d
    mov     r9d,  255
    cmp     r8d,  255
    cmovg   r8d,  r9d
    mov     byte [rdi + rcx], r8b

    inc     rcx
    dec     rdx
    jnz     .scalar_loop

.done:
    vzeroupper
    ret

; ---------------------------------------------------------------------------
; 2b. void asm_filter8_dav1d(uint8_t *dst [rdi], const uint8_t *src [rsi], size_t n [rdx])
;     Authentic dav1d style: 64 px/iter via vpunpck + vpmaddubsw + vpackuswb across all 4 FP ports
; ---------------------------------------------------------------------------
align 32
asm_filter8_dav1d:
    xor     rcx, rcx
    cmp     rdx, 64
    jb      asm_filter8_u8.scalar

    mov     eax, 0x03FF                 ; pair 0: (-1, +3)
    vpbroadcastw zmm20, eax
    mov     eax, 0x15F9                 ; pair 1: (-7, +21)
    vpbroadcastw zmm21, eax
    mov     eax, 0xF915                 ; pair 2: (+21, -7)
    vpbroadcastw zmm22, eax
    mov     eax, 0xFF03                 ; pair 3: (+3, -1)
    vpbroadcastw zmm23, eax
    mov     eax, 16
    vpbroadcastw zmm24, eax

align 16
.dav1d_loop64:
    vmovdqu8    zmm0, [rsi + rcx]
    vmovdqu8    zmm1, [rsi + rcx + 1]
    vmovdqu8    zmm2, [rsi + rcx + 2]
    vmovdqu8    zmm3, [rsi + rcx + 3]
    vmovdqu8    zmm4, [rsi + rcx + 4]
    vmovdqu8    zmm5, [rsi + rcx + 5]
    vmovdqu8    zmm6, [rsi + rcx + 6]
    vmovdqu8    zmm7, [rsi + rcx + 7]

    vpunpcklbw  zmm8,  zmm0, zmm1
    vpunpckhbw  zmm9,  zmm0, zmm1
    vpmaddubsw  zmm8,  zmm8, zmm20
    vpmaddubsw  zmm9,  zmm9, zmm20

    vpunpcklbw  zmm10, zmm2, zmm3
    vpunpckhbw  zmm11, zmm2, zmm3
    vpmaddubsw  zmm10, zmm10, zmm21
    vpmaddubsw  zmm11, zmm11, zmm21
    vpaddw      zmm8,  zmm8, zmm10
    vpaddw      zmm9,  zmm9, zmm11

    vpunpcklbw  zmm10, zmm4, zmm5
    vpunpckhbw  zmm11, zmm4, zmm5
    vpmaddubsw  zmm10, zmm10, zmm22
    vpmaddubsw  zmm11, zmm11, zmm22
    vpaddw      zmm8,  zmm8, zmm10
    vpaddw      zmm9,  zmm9, zmm11

    vpunpcklbw  zmm10, zmm6, zmm7
    vpunpckhbw  zmm11, zmm6, zmm7
    vpmaddubsw  zmm10, zmm10, zmm23
    vpmaddubsw  zmm11, zmm11, zmm23
    vpaddw      zmm8,  zmm8, zmm10
    vpaddw      zmm9,  zmm9, zmm11

    vpaddw      zmm8,  zmm8, zmm24
    vpaddw      zmm9,  zmm9, zmm24
    vpsraw      zmm8,  zmm8, 5
    vpsraw      zmm9,  zmm9, 5
    vpackuswb   zmm8,  zmm8, zmm9
    vmovdqu8    [rdi + rcx], zmm8

    add         rcx, 64
    sub         rdx, 64
    cmp         rdx, 64
    jae         .dav1d_loop64

    jmp         asm_filter8_u8.scalar
;    Branchless AVX-512 VBMI2 byte stream compaction keeping bytes > 0x20.
; ---------------------------------------------------------------------------
align 32
asm_compact_ws:
    xor     rax, rax                    ; out_len = 0
    xor     rcx, rcx                    ; i = 0
    cmp     rdx, 64
    jb      .tail_check

    mov     r8d, 0x20
    vpbroadcastb zmm31, r8d

align 16
.vec64_loop:
    vmovdqu8    zmm0, [rsi + rcx]
    vpcmpub     k1, zmm0, zmm31, 6      ; predicate 6 = '>' unsigned
    vpcompressb zmm1{k1}{z}, zmm0       ; compress in register (much faster than mem form on Zen 4)
    vmovdqu8    [rdi + rax], zmm1       ; dst has N+64 bytes capacity
    kmovq       r8, k1
    popcnt      r8, r8
    add         rax, r8
    add         rcx, 64
    sub         rdx, 64
    cmp         rdx, 64
    jae         .vec64_loop

.tail_check:
    test    rdx, rdx
    jz      .done

.tail_loop:
    movzx   r8d, byte [rsi + rcx]
    cmp     r8d, 0x20
    jbe     .skip
    mov     byte [rdi + rax], r8b
    inc     rax
.skip:
    inc     rcx
    dec     rdx
    jnz     .tail_loop

.done:
    vzeroupper
    ret

; ---------------------------------------------------------------------------
; 4. void asm_lut64_xor(uint32_t *dst [rdi], const uint8_t *src [rsi],
;                       const uint32_t *lut [rdx], size_t n [rcx])
;    Keeps all 64 x u32 LUT entries resident in zmm28..zmm31 and uses vpermt2d.
; ---------------------------------------------------------------------------
align 32
asm_lut64_xor:
    xor     r8, r8                      ; i = 0
    cmp     rcx, 16
    jb      .tail_check

    vmovdqu32 zmm28, [rdx]              ; lut[0..15]
    vmovdqu32 zmm29, [rdx + 64]         ; lut[16..31]
    vmovdqu32 zmm30, [rdx + 128]        ; lut[32..47]
    vmovdqu32 zmm31, [rdx + 192]        ; lut[48..63]

    mov     eax, 63
    vpbroadcastd zmm27, eax
    mov     eax, 32
    vpbroadcastd zmm26, eax

align 16
.vec16_loop:
    vpmovzxbd zmm0, [rsi + r8]          ; 16 u8 indices -> 16 u32
    vpandd    zmm0, zmm0, zmm27         ; idx & 63
    vmovdqa32 zmm1, zmm28
    vpermt2d  zmm1, zmm0, zmm29         ; low half: lut[0..31]
    vmovdqa32 zmm2, zmm30
    vpermt2d  zmm2, zmm0, zmm31         ; high half: lut[32..63]
    vptestmd  k1, zmm0, zmm26           ; bit 5 (32) selects high half
    vpblendmd zmm1{k1}, zmm1, zmm2
    vpxord    zmm1, zmm1, [rdi + r8*4]
    vmovdqu32 [rdi + r8*4], zmm1

    add     r8, 16
    sub     rcx, 16
    cmp     rcx, 16
    jae     .vec16_loop

.tail_check:
    test    rcx, rcx
    jz      .done

.tail_loop:
    movzx   eax, byte [rsi + r8]
    and     eax, 63
    mov     eax, dword [rdx + rax*4]
    xor     dword [rdi + r8*4], eax
    inc     r8
    dec     rcx
    jnz     .tail_loop

.done:
    vzeroupper
    ret

; ---------------------------------------------------------------------------
; 5. uint32_t asm_pointer_chase(const uint32_t *nodes [rdi], uint32_t start [esi],
;                               size_t steps [rdx])
; ---------------------------------------------------------------------------
align 32
asm_pointer_chase:
    mov     eax, esi
    test    rdx, rdx
    jz      .done

align 16
.loop:
    mov     eax, dword [rdi + rax*4]
    dec     rdx
    jnz     .loop

.done:
    ret

; ---------------------------------------------------------------------------
; 6. void asm_aosoa_step(ParticleBlock16 *blocks [rdi], size_t num_blocks [rsi],
;                        float dt [xmm0], float damp [xmm1])
;    ParticleBlock16: x[16] (+0), y[16] (+64), vx[16] (+128), vy[16] (+192)
; ---------------------------------------------------------------------------
align 32
asm_aosoa_step:
    test    rsi, rsi
    jz      .aosoa_done

    vbroadcastss zmm16, xmm0            ; dt
    vbroadcastss zmm17, xmm1            ; damp

align 16
.aosoa_loop:
    vmovaps     zmm0, [rdi]             ; x[0..15]
    vmovaps     zmm1, [rdi + 64]        ; y[0..15]
    vmovaps     zmm2, [rdi + 128]       ; vx[0..15]
    vmovaps     zmm3, [rdi + 192]       ; vy[0..15]
    vfmadd231ps zmm0, zmm2, zmm16       ; x += vx * dt
    vfmadd231ps zmm1, zmm3, zmm16       ; y += vy * dt
    vmulps      zmm2, zmm2, zmm17       ; vx *= damp
    vmulps      zmm3, zmm3, zmm17       ; vy *= damp
    vmovaps     [rdi], zmm0
    vmovaps     [rdi + 64], zmm1
    vmovaps     [rdi + 128], zmm2
    vmovaps     [rdi + 192], zmm3
    add         rdi, 256
    dec         rsi
    jnz         .aosoa_loop

    vzeroupper
.aosoa_done:
    ret

; ---------------------------------------------------------------------------
; 6b. void asm_aosoa_step_opt(ParticleBlock16 *blocks [rdi], size_t num_blocks [rsi],
;                             float dt [xmm0], float damp [xmm1])
;     Memory-folded FMA + 2x unrolling + interleaved load/compute/store scheduling
; ---------------------------------------------------------------------------
align 32
asm_aosoa_step_opt:
    test    rsi, rsi
    jz      .opt_done

    vbroadcastss zmm16, xmm0            ; dt
    vbroadcastss zmm17, xmm1            ; damp
    cmp     rsi, 2
    jb      .opt_tail

align 16
.opt_loop2x:
    vmovaps     zmm2, [rdi + 128]       ; vx0
    vmovaps     zmm3, [rdi + 192]       ; vy0
    vmovaps     zmm6, [rdi + 384]       ; vx1
    vmovaps     zmm7, [rdi + 448]       ; vy1

    vmulps      zmm4, zmm2, zmm17       ; vx0 * damp
    vfmadd213ps zmm2, zmm16, [rdi]      ; x0 + vx0 * dt (memory-folded FMA)
    vmovaps     [rdi], zmm2
    vmovaps     [rdi + 128], zmm4

    vmulps      zmm5, zmm3, zmm17       ; vy0 * damp
    vfmadd213ps zmm3, zmm16, [rdi + 64] ; y0 + vy0 * dt
    vmovaps     [rdi + 64], zmm3
    vmovaps     [rdi + 192], zmm5

    vmulps      zmm8, zmm6, zmm17
    vfmadd213ps zmm6, zmm16, [rdi + 256]
    vmovaps     [rdi + 256], zmm6
    vmovaps     [rdi + 384], zmm8

    vmulps      zmm9, zmm7, zmm17
    vfmadd213ps zmm7, zmm16, [rdi + 320]
    vmovaps     [rdi + 320], zmm7
    vmovaps     [rdi + 448], zmm9

    add         rdi, 512
    sub         rsi, 2
    cmp         rsi, 2
    jae         .opt_loop2x

    test        rsi, rsi
    jz          .opt_done_vzu

.opt_tail:
    vmovaps     zmm2, [rdi + 128]
    vmovaps     zmm3, [rdi + 192]
    vmulps      zmm4, zmm2, zmm17
    vfmadd213ps zmm2, zmm16, [rdi]
    vmulps      zmm5, zmm3, zmm17
    vfmadd213ps zmm3, zmm16, [rdi + 64]
    vmovaps     [rdi], zmm2
    vmovaps     [rdi + 64], zmm3
    vmovaps     [rdi + 128], zmm4
    vmovaps     [rdi + 192], zmm5

.opt_done_vzu:
    vzeroupper
.opt_done:
    ret

; ---------------------------------------------------------------------------
; 7a/7b. Out-of-L3 Streaming AoSoA (64 MiB): Cached Stores vs Non-Temporal vmovntps
;        void fn(ParticleBlock16 *dst [rdi], const ParticleBlock16 *src [rsi],
;                size_t num_blocks [rdx], float dt [xmm0], float damp [xmm1])
; ---------------------------------------------------------------------------
align 32
asm_aosoa_stream_vmovaps:
    test    rdx, rdx
    jz      .st_done

    vbroadcastss zmm16, xmm0
    vbroadcastss zmm17, xmm1

align 16
.st_loop:
    vmovaps     zmm2, [rsi + 128]
    vmovaps     zmm3, [rsi + 192]
    vmulps      zmm4, zmm2, zmm17
    vfmadd213ps zmm2, zmm16, [rsi]
    vmulps      zmm5, zmm3, zmm17
    vfmadd213ps zmm3, zmm16, [rsi + 64]
    vmovaps     [rdi], zmm2
    vmovaps     [rdi + 64], zmm3
    vmovaps     [rdi + 128], zmm4
    vmovaps     [rdi + 192], zmm5
    add         rsi, 256
    add         rdi, 256
    dec         rdx
    jnz         .st_loop

    vzeroupper
.st_done:
    ret

align 32
asm_aosoa_stream_nt:
    test    rdx, rdx
    jz      .nt_done

    vbroadcastss zmm16, xmm0
    vbroadcastss zmm17, xmm1

align 16
.nt_loop:
    prefetchnta [rsi + 512]
    vmovaps     zmm2, [rsi + 128]
    vmovaps     zmm3, [rsi + 192]
    vmulps      zmm4, zmm2, zmm17
    vfmadd213ps zmm2, zmm16, [rsi]
    vmulps      zmm5, zmm3, zmm17
    vfmadd213ps zmm3, zmm16, [rsi + 64]
    vmovntps    [rdi], zmm2             ; bypasses L3/RFO DRAM read!
    vmovntps    [rdi + 64], zmm3
    vmovntps    [rdi + 128], zmm4
    vmovntps    [rdi + 192], zmm5
    add         rsi, 256
    add         rdi, 256
    dec         rdx
    jnz         .nt_loop

    sfence
    vzeroupper
.nt_done:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
