; shuffle_avx512.asm: AVX-512VBMI (vpermb) 8x512 Byte-Plane Transpose & Delta Preprocessor
; Target: AMD Ryzen 7 7840HS (Zen 4, AVX-512F + AVX-512BW + AVX-512VBMI), 0 div/idiv
; All functions operate on 4096-byte pages (512 qwords = 64 x 64-byte ZMM chunks).

BITS 64
DEFAULT REL

section .rodata
    align 64
    ; Forward 8x8 byte matrix transpose index for vpermb:
    ; Plane k (0..7) gets bytes [k, k+8, k+16, k+24, k+32, k+40, k+48, k+56]
    shuf_fwd_idx:
        db  0,  8, 16, 24, 32, 40, 48, 56
        db  1,  9, 17, 25, 33, 41, 49, 57
        db  2, 10, 18, 26, 34, 42, 50, 58
        db  3, 11, 19, 27, 35, 43, 51, 59
        db  4, 12, 20, 28, 36, 44, 52, 60
        db  5, 13, 21, 29, 37, 45, 53, 61
        db  6, 14, 22, 30, 38, 46, 54, 62
        db  7, 15, 23, 31, 39, 47, 55, 63

    ; Inverse is identical (transpose of an 8x8 matrix is self-inverse!)

section .text
    global byte_shuffle_8x512_avx512
    global byte_unshuffle_8x512_avx512
    global delta_u64_encode_avx512
    global delta_u64_decode_avx512

; ---------------------------------------------------------------------------
; void byte_shuffle_8x512_avx512(const uint8_t *src_4k, uint8_t *dst_4k)
; rdi = src (4096 B), rsi = dst (4096 B, 8 planes of 512 B each)
; ---------------------------------------------------------------------------
align 16
byte_shuffle_8x512_avx512:
    vmovdqa64 zmm7, [shuf_fwd_idx]
    xor ecx, ecx                ; src offset: 0, 64, ..., 4032
    xor edx, edx                ; plane offset: 0, 8, ..., 504
align 16
.lp:
    vmovdqu64 zmm0, [rdi + rcx]
    vpermb    zmm1, zmm7, zmm0          ; 8x8 transpose in 1 instruction!

    ; Extract 8 qwords (one 8-byte slice per plane) via 128-bit lanes
    vmovq     [rsi + rdx], xmm1
    vpextrq   [rsi + rdx + 512], xmm1, 1
    vextracti64x2 xmm2, zmm1, 1
    vmovq     [rsi + rdx + 1024], xmm2
    vpextrq   [rsi + rdx + 1536], xmm2, 1
    vextracti64x2 xmm3, zmm1, 2
    vmovq     [rsi + rdx + 2048], xmm3
    vpextrq   [rsi + rdx + 2560], xmm3, 1
    vextracti64x2 xmm4, zmm1, 3
    vmovq     [rsi + rdx + 3072], xmm4
    vpextrq   [rsi + rdx + 3584], xmm4, 1

    add ecx, 64
    add edx, 8
    cmp ecx, 4096
    jb .lp
    vzeroupper
    ret

; ---------------------------------------------------------------------------
; void byte_unshuffle_8x512_avx512(const uint8_t *src_4k, uint8_t *dst_4k)
; Exact inverse: rdi = 8 planes (4096 B), rsi = restored 4096 B page
; ---------------------------------------------------------------------------
align 16
byte_unshuffle_8x512_avx512:
    vmovdqa64 zmm7, [shuf_fwd_idx]
    xor ecx, ecx                ; dst offset: 0, 64, ..., 4032
    xor edx, edx                ; plane offset: 0, 8, ..., 504
align 16
.lp:
    ; Gather 8 plane qwords into 4 xmm lanes -> zmm0
    vmovq     xmm1, [rdi + rdx]
    vpinsrq   xmm1, xmm1, [rdi + rdx + 512], 1
    vmovq     xmm2, [rdi + rdx + 1024]
    vpinsrq   xmm2, xmm2, [rdi + rdx + 1536], 1
    vmovq     xmm3, [rdi + rdx + 2048]
    vpinsrq   xmm3, xmm3, [rdi + rdx + 2560], 1
    vmovq     xmm4, [rdi + rdx + 3072]
    vpinsrq   xmm4, xmm4, [rdi + rdx + 3584], 1

    vinserti64x2 zmm0, zmm1, xmm2, 1
    vinserti64x2 zmm0, zmm0, xmm3, 2
    vinserti64x2 zmm0, zmm0, xmm4, 3

    vpermb    zmm1, zmm7, zmm0          ; inverse 8x8 transpose in 1 instruction!
    vmovdqu64 [rsi + rcx], zmm1

    add ecx, 64
    add edx, 8
    cmp ecx, 4096
    jb .lp
    vzeroupper
    ret

; ---------------------------------------------------------------------------
; void delta_u64_encode_avx512(const uint64_t *src_4k, uint64_t *dst_4k)
; Computes dst[0] = src[0], dst[i] = src[i] - src[i-1] (8-wide AVX-512F vpsubq)
; ---------------------------------------------------------------------------
align 16
delta_u64_encode_avx512:
    mov rax, [rdi]
    mov [rsi], rax
    ; Process i = 1..504 in chunks of 8 using unaligned prev load [rdi + rcx - 8]
    mov ecx, 8
align 16
.lp8:
    vmovdqu64 zmm0, [rdi + rcx]
    vmovdqu64 zmm1, [rdi + rcx - 8]
    vpsubq    zmm0, zmm0, zmm1
    vmovdqu64 [rsi + rcx], zmm0
    add ecx, 64
    cmp ecx, 4040
    jbe .lp8
    ; Tail remaining qwords (505..511)
.tail:
    cmp ecx, 4096
    jae .done
    mov rax, [rdi + rcx]
    sub rax, [rdi + rcx - 8]
    mov [rsi + rcx], rax
    add ecx, 8
    jmp .tail
.done:
    vzeroupper
    ret

; ---------------------------------------------------------------------------
; void delta_u64_decode_avx512(const uint64_t *src_4k, uint64_t *dst_4k)
; Prefix sum: dst[0] = src[0], dst[i] = dst[i-1] + src[i] (4x unrolled)
; ---------------------------------------------------------------------------
align 16
delta_u64_decode_avx512:
    mov rax, [rdi]
    mov [rsi], rax
    mov ecx, 8
align 16
.lp:
    add rax, [rdi + rcx]
    mov [rsi + rcx], rax
    add rax, [rdi + rcx + 8]
    mov [rsi + rcx + 8], rax
    add rax, [rdi + rcx + 16]
    mov [rsi + rcx + 16], rax
    add rax, [rdi + rcx + 24]
    mov [rsi + rcx + 24], rax
    add ecx, 32
    cmp ecx, 4088
    jbe .lp
.tail:
    cmp ecx, 4096
    jae .done
    add rax, [rdi + rcx]
    mov [rsi + rcx], rax
    add ecx, 8
    jmp .tail
.done:
    ret
