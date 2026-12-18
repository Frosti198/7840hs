; A/B microbenchmark kernels for Ryzen 7 7840HS (Zen 4, AVX-512):
; 1. covering_aos_scalar vs covering_soa_avx512
; 2. ns_to_ms_div vs ns_to_ms_mul
; 3. u64_digits_div vs u64_digits_mul

BITS 64
DEFAULT REL

section .text
    global covering_aos_scalar
    global covering_soa_avx512
    global ns_to_ms_div
    global ns_to_ms_mul
    global u64_digits_div
    global u64_digits_mul

; int covering_aos_scalar(const int64_t *aos, int64_t n, int64_t ws_id, int64_t ow, int64_t oh)
; aos layout: [id, ws_id, w, h] * n (32 bytes per entry)
; rdi=aos, rsi=n, rdx=ws_id, rcx=ow, r8=oh
covering_aos_scalar:
    mov r11, rdx                ; save ws_id (cqo clobbers rdx!)
    xor r9, r9
.loop:
    cmp r9, rsi
    jge .no
    mov r10, r9
    shl r10, 5
    cmp [rdi + r10 + 8], r11
    jne .next
    mov rax, [rdi + r10 + 16]
    sub rax, rcx
    cqo
    xor rax, rdx
    sub rax, rdx
    cmp rax, 2
    jg .next
    mov rax, [rdi + r10 + 24]
    sub rax, r8
    cqo
    xor rax, rdx
    sub rax, rdx
    cmp rax, 2
    jle .yes
.next:
    inc r9
    jmp .loop
.yes:
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; int covering_soa_avx512(const int64_t *ws, const int64_t *w, const int64_t *h,
;                         int64_t n, int64_t ws_id, int64_t ow, int64_t oh)
; rdi=ws, rsi=w, rdx=h, rcx=n, r8=ws_id, r9=ow, [rsp+8]=oh
covering_soa_avx512:
    mov r10, [rsp + 8]          ; oh
    vpbroadcastq zmm0, r8       ; ws_id
    vpbroadcastq zmm1, r9       ; ow
    vpbroadcastq zmm2, r10      ; oh
    mov eax, 2
    vpbroadcastq zmm3, rax      ; slack = 2
    xor r11, r11
.loop8:
    cmp r11, rcx
    jge .no
    vpcmpeqq k1, zmm0, [rdi + r11 * 8]
    ktestw k1, k1
    jz .next8
    vpsubq zmm4, zmm1, [rsi + r11 * 8]
    vpabsq zmm4, zmm4
    vpcmpgtq k2, zmm4, zmm3
    vpsubq zmm5, zmm2, [rdx + r11 * 8]
    vpabsq zmm5, zmm5
    vpcmpgtq k3, zmm5, zmm3
    korw k2, k2, k3
    kandnw k1, k2, k1
    ktestw k1, k1
    jnz .yes
.next8:
    add r11, 8
    jmp .loop8
.yes:
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; uint64_t ns_to_ms_div(uint64_t ns) -> ns / 1_000_000
ns_to_ms_div:
    mov rax, rdi
    xor edx, edx
    mov rcx, 1000000
    div rcx
    ret

; uint64_t ns_to_ms_mul(uint64_t ns) -> (ns * 0x431BDE82D7B634DB) >> 82
ns_to_ms_mul:
    mov rax, rdi
    mov rcx, 0x431BDE82D7B634DB
    mul rcx
    mov rax, rdx
    shr rax, 18
    ret

; uint64_t u64_digits_div(uint64_t x) -> sum of decimal digits (using div 10)
u64_digits_div:
    mov rax, rdi
    mov rcx, 10
    xor r8, r8
.l:
    xor edx, edx
    div rcx
    add r8, rdx
    test rax, rax
    jnz .l
    mov rax, r8
    ret

; uint64_t u64_digits_mul(uint64_t x) -> sum of decimal digits (using mul+shr)
u64_digits_mul:
    mov rax, rdi
    mov r9, 0xCCCCCCCCCCCCCCCD
    xor r8, r8
.l:
    mov r10, rax
    mul r9
    shr rdx, 3
    lea rcx, [rdx + rdx * 4]
    add rcx, rcx
    sub r10, rcx
    add r8, r10
    mov rax, rdx
    test rax, rax
    jnz .l
    mov rax, r8
    ret
