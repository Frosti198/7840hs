; A/B microbenchmark kernels for asm-clip on Ryzen 7 7840HS (Zen 4)
BITS 64
DEFAULT REL

section .text
    global hash_fnv1a_old
    global hash_crc32q_4way
    global memcpy_rep_movsb
    global memcpy_avx512_128
    global dedup_aos_128
    global dedup_soa_avx512

align 16
hash_fnv1a_old:
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.lp:
    cmp     rcx, rsi
    jge     .done
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     rcx
    jmp     .lp
.done:
    ret

align 16
hash_crc32q_4way:
    mov     r8, 0x9e3779b97f4a7c15
    mov     r9, 0xbf58476d1ce4e5b9
    mov     r10, 0x94d049bb133111eb
    mov     r11, rsi
    xor     ecx, ecx
    lea     rdx, [rsi - 32]
    cmp     rsi, 32
    jb      .tail8
align 16
.lp32:
    crc32   r8,  qword [rdi + rcx]
    crc32   r9,  qword [rdi + rcx + 8]
    crc32   r10, qword [rdi + rcx + 16]
    crc32   r11, qword [rdi + rcx + 24]
    add     rcx, 32
    cmp     rcx, rdx
    jbe     .lp32
.tail8:
    lea     rdx, [rsi - 8]
    cmp     rcx, rdx
    jg      .tail1
.lp8:
    crc32   r8, qword [rdi + rcx]
    add     rcx, 8
    cmp     rcx, rdx
    jle     .lp8
.tail1:
    cmp     rcx, rsi
    jge     .mix
.lp1:
    crc32   r8d, byte [rdi + rcx]
    inc     rcx
    cmp     rcx, rsi
    jl      .lp1
.mix:
    rol     r9, 17
    rol     r10, 31
    rol     r11, 47
    mov     rax, r8
    xor     rax, r9
    xor     rax, r10
    xor     rax, r11
    xor     rax, rsi
    mov     rdx, rax
    shr     rdx, 30
    xor     rax, rdx
    mov     rcx, 0xbf58476d1ce4e5b9
    imul    rax, rcx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     rcx, 0x94d049bb133111eb
    imul    rax, rcx
    mov     rdx, rax
    shr     rdx, 31
    xor     rax, rdx
    ret

align 16
memcpy_rep_movsb:
    mov     rcx, rdx
    cld
    rep     movsb
    ret

align 16
memcpy_avx512_128:
    cmp     rdx, 128
    jb      .chk64
align 16
.lp128:
    vmovdqu64 zmm0, [rsi]
    vmovdqu64 zmm1, [rsi + 64]
    vmovdqu64 [rdi], zmm0
    vmovdqu64 [rdi + 64], zmm1
    add     rsi, 128
    add     rdi, 128
    sub     rdx, 128
    cmp     rdx, 128
    jae     .lp128
.chk64:
    cmp     rdx, 64
    jb      .chk8
    vmovdqu64 zmm0, [rsi]
    vmovdqu64 [rdi], zmm0
    add     rsi, 64
    add     rdi, 64
    sub     rdx, 64
.chk8:
    cmp     rdx, 8
    jb      .tail1
.lp8:
    mov     rax, [rsi]
    mov     [rdi], rax
    add     rsi, 8
    add     rdi, 8
    sub     rdx, 8
    cmp     rdx, 8
    jae     .lp8
.tail1:
    test    rdx, rdx
    jz      .done
.lp1:
    mov     al, [rsi]
    mov     [rdi], al
    inc     rsi
    inc     rdi
    dec     rdx
    jnz     .lp1
.done:
    ret

; int dedup_aos_128(const uint8_t *slots, int n, uint64_t target_hash)
; SL_HASH at offset 8 inside 128-byte slot
align 16
dedup_aos_128:
    xor     eax, eax
.lp:
    cmp     eax, esi
    jge     .nf
    cmp     [rdi + 8], rdx
    je      .hit
    add     rdi, 128
    inc     eax
    jmp     .lp
.hit:
    ret
.nf:
    mov     eax, -1
    ret

; int dedup_soa_avx512(const uint64_t *hashes, int n, uint64_t target_hash)
align 16
dedup_soa_avx512:
    vpbroadcastq zmm0, rdx
    xor     eax, eax
align 16
.lp8:
    cmp     eax, esi
    jge     .nf
    vpcmpeqq k1, zmm0, [rdi + rax * 8]
    kmovw   ecx, k1
    test    ecx, ecx
    jnz     .hit
    add     eax, 8
    jmp     .lp8
.hit:
    tzcnt   ecx, ecx
    add     eax, ecx
    cmp     eax, esi
    jge     .nf
    ret
.nf:
    mov     eax, -1
    ret
