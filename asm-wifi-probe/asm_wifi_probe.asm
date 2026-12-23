; asm_wifi_probe.asm — Zero-libc x86-64 NASM probe for default route + Wi-Fi signal
; Reads /proc/net/route and /proc/net/wireless directly (0 D-Bus, 0 nmcli calls).
; Output: "<iface>\t<online:1|0>\t<signal_pct>\n"

BITS 64
DEFAULT REL

%define SYS_read    0
%define SYS_write   1
%define SYS_close   3
%define SYS_exit    60
%define SYS_openat  257
%define AT_FDCWD    -100
%define O_RDONLY    0

section .rodata
    p_route:    db "/proc/net/route", 0
    p_wireless: db "/proc/net/wireless", 0
    s_offline:  db "none", 9, "0", 9, "0", 10
    s_offline_len equ $ - s_offline

section .bss
    buf:        resb 8192
    iface:      resb 64
    outbuf:     resb 128

section .text
global _start

; read_file(rdi = path) -> rax = bytes read (0 on error)
read_file:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    xor     edx, edx            ; O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .rf_err
    mov     r12, rax            ; fd
    xor     r13d, r13d          ; total bytes
.rf_loop:
    mov     eax, SYS_read
    mov     rdi, r12
    lea     rsi, [buf + r13]
    mov     edx, 8191
    sub     edx, r13d
    jle     .rf_close
    syscall
    test    rax, rax
    jle     .rf_close
    add     r13, rax
    jmp     .rf_loop
.rf_close:
    mov     eax, SYS_close
    mov     rdi, r12
    syscall
    mov     byte [buf + r13], 0
    mov     rax, r13
    ret
.rf_err:
    xor     eax, eax
    ret

; skip_line(rsi = ptr, rdx = end) -> rsi = start of next line (or end)
skip_line:
.sl_loop:
    cmp     rsi, rdx
    jae     .sl_done
    mov     al, [rsi]
    inc     rsi
    cmp     al, 10
    jne     .sl_loop
.sl_done:
    ret

_start:
    ; 1. Read /proc/net/route
    lea     rdi, [p_route]
    call    read_file
    test    rax, rax
    jz      .emit_offline

    lea     rsi, [buf]
    lea     rdx, [buf + rax]
    call    skip_line           ; skip header line

    xor     r14d, r14d          ; iface_len = 0 (0 => not found)

.route_line:
    cmp     rsi, rdx
    jae     .route_done
    mov     r8, rsi             ; start of iface
.r_iface:
    cmp     rsi, rdx
    jae     .route_done
    mov     al, [rsi]
    cmp     al, 9               ; tab
    je      .r_iface_end
    cmp     al, ' '
    je      .r_iface_end
    cmp     al, 10
    je      .r_next
    inc     rsi
    jmp     .r_iface
.r_iface_end:
    mov     r9, rsi
    sub     r9, r8              ; iface length
    ; skip whitespace before Destination
.r_ws1:
    cmp     rsi, rdx
    jae     .route_done
    mov     al, [rsi]
    cmp     al, 9
    je      .r_ws1_inc
    cmp     al, ' '
    je      .r_ws1_inc
    jmp     .r_chk_dest
.r_ws1_inc:
    inc     rsi
    jmp     .r_ws1
.r_chk_dest:
    ; Check if next 8 bytes are "00000000" followed by tab/space
    lea     rcx, [rsi + 8]
    cmp     rcx, rdx
    ja      .r_next
    mov     rax, 0x3030303030303030
    cmp     qword [rsi], rax
    jne     .r_next
    mov     al, [rsi + 8]
    cmp     al, 9
    je      .r_found
    cmp     al, ' '
    jne     .r_next
.r_found:
    ; Copy iface (clamped to 63)
    cmp     r9, 63
    jbe     .r_copy
    mov     r9, 63
.r_copy:
    mov     r14, r9
    xor     ecx, ecx
.r_cp_loop:
    cmp     rcx, r9
    jae     .r_cp_done
    mov     al, [r8 + rcx]
    mov     [iface + rcx], al
    inc     rcx
    jmp     .r_cp_loop
.r_cp_done:
    mov     byte [iface + r9], 0
    jmp     .route_done
.r_next:
    call    skip_line
    jmp     .route_line

.route_done:
    test    r14, r14
    jz      .emit_offline

    ; 2. Read /proc/net/wireless to get link quality for iface
    xor     r15d, r15d          ; signal_pct = 0
    lea     rdi, [p_wireless]
    call    read_file
    test    rax, rax
    jz      .emit_online

    lea     rsi, [buf]
    lea     rdx, [buf + rax]
    call    skip_line           ; header 1
    call    skip_line           ; header 2

.w_line:
    cmp     rsi, rdx
    jae     .emit_online
    ; skip leading spaces
.w_ws0:
    cmp     rsi, rdx
    jae     .emit_online
    mov     al, [rsi]
    cmp     al, ' '
    je      .w_ws0_inc
    cmp     al, 9
    je      .w_ws0_inc
    jmp     .w_cmp
.w_ws0_inc:
    inc     rsi
    jmp     .w_ws0
.w_cmp:
    ; compare iface bytes + ':'
    lea     rcx, [rsi + r14 + 1]
    cmp     rcx, rdx
    ja      .w_next
    xor     ecx, ecx
.w_cmp_loop:
    cmp     rcx, r14
    jae     .w_cmp_colon
    mov     al, [rsi + rcx]
    cmp     al, [iface + rcx]
    jne     .w_next
    inc     rcx
    jmp     .w_cmp_loop
.w_cmp_colon:
    cmp     byte [rsi + r14], ':'
    jne     .w_next
    ; Matched! Advance past "iface:"
    lea     rsi, [rsi + r14 + 1]
    ; skip whitespace -> status token
.w_ws1:
    cmp     rsi, rdx
    jae     .emit_online
    mov     al, [rsi]
    cmp     al, ' '
    je      .w_ws1_inc
    cmp     al, 9
    je      .w_ws1_inc
    jmp     .w_skip_stat
.w_ws1_inc:
    inc     rsi
    jmp     .w_ws1
.w_skip_stat:
    cmp     rsi, rdx
    jae     .emit_online
    mov     al, [rsi]
    cmp     al, ' '
    je      .w_ws2
    cmp     al, 9
    je      .w_ws2
    cmp     al, 10
    je      .emit_online
    inc     rsi
    jmp     .w_skip_stat
.w_ws2:
    cmp     rsi, rdx
    jae     .emit_online
    mov     al, [rsi]
    cmp     al, ' '
    je      .w_ws2_inc
    cmp     al, 9
    je      .w_ws2_inc
    jmp     .w_parse_link
.w_ws2_inc:
    inc     rsi
    jmp     .w_ws2
.w_parse_link:
    xor     eax, eax
.w_num:
    cmp     rsi, rdx
    jae     .w_calc_pct
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .w_calc_pct
    imul    eax, eax, 10
    add     eax, ecx
    inc     rsi
    jmp     .w_num
.w_calc_pct:
    ; pct = min(100, (link * 100 + 35) / 70)
    imul    eax, eax, 100
    add     eax, 35
    xor     edx, edx
    mov     ecx, 70
    div     ecx
    cmp     eax, 100
    jbe     .w_store_pct
    mov     eax, 100
.w_store_pct:
    mov     r15d, eax
    jmp     .emit_online

.w_next:
    call    skip_line
    jmp     .w_line

.emit_online:
    ; Format "<iface>\t1\t<pct>\n" into outbuf
    lea     rdi, [outbuf]
    xor     ecx, ecx
.eo_cp:
    cmp     rcx, r14
    jae     .eo_tabs
    mov     al, [iface + rcx]
    mov     [rdi + rcx], al
    inc     rcx
    jmp     .eo_cp
.eo_tabs:
    add     rdi, r14
    mov     byte [rdi], 9
    mov     byte [rdi + 1], '1'
    mov     byte [rdi + 2], 9
    add     rdi, 3
    ; Convert r15d (0..100) to decimal
    mov     eax, r15d
    cmp     eax, 100
    jb      .eo_lt100
    mov     byte [rdi], '1'
    mov     byte [rdi + 1], '0'
    mov     byte [rdi + 2], '0'
    add     rdi, 3
    jmp     .eo_nl
.eo_lt100:
    cmp     eax, 10
    jb      .eo_lt10
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    add     dl, '0'
    mov     [rdi], al
    mov     [rdi + 1], dl
    add     rdi, 2
    jmp     .eo_nl
.eo_lt10:
    add     al, '0'
    mov     [rdi], al
    inc     rdi
.eo_nl:
    mov     byte [rdi], 10
    inc     rdi
    lea     rsi, [outbuf]
    mov     rdx, rdi
    sub     rdx, rsi
    mov     eax, SYS_write
    mov     edi, 1
    syscall
    xor     edi, edi
    mov     eax, SYS_exit
    syscall

.emit_offline:
    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [s_offline]
    mov     edx, s_offline_len
    syscall
    xor     edi, edi
    mov     eax, SYS_exit
    syscall
