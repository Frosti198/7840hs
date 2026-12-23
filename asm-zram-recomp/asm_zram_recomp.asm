; asm-zram-recomp: zero-libc x86-64 NASM replacement for /usr/local/sbin/zram-recomp-tick
; Checks /sys/class/power_supply/BAT*/status (skips recompress on Discharging unless --force),
; reads /sys/block/zram0/mm_stat, writes type=huge & type=idle to recompress, all to idle,
; 1 to compact. Zero forks, pure Linux syscalls.
; Usage: asm-zram-recomp [--force] [--dry-run]

BITS 64
default rel

; --- Syscalls ---
%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_exit_group  231
%define SYS_getdents64  217
%define SYS_openat      257

; --- Constants ---
%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_WRONLY        1
%define O_DIRECTORY     0x10000
%define O_CLOEXEC       0x80000

%define STDOUT          1
%define STDERR          2

%define STAT_BUF_CAP    512
%define DENT_BUF_CAP    2048
%define OUT_BUF_CAP     512
%define PATH_BUF_CAP    128

; mm_stat parsed struct offsets (5 * 8 = 40 bytes)
%define MS_ORIG         0
%define MS_COMPR        8
%define MS_TOTAL        16
%define MS_SAME         24
%define MS_HUGE         32

section .rodata
str_force:          db "--force", 0
str_dry_run:        db "--dry-run", 0

path_psu:           db "/sys/class/power_supply", 0
path_psu_prefix:    db "/sys/class/power_supply/", 0
path_status_suf:    db "/status", 0
str_discharging:    db "Discharging"
str_discharging_len equ $ - str_discharging

path_mm_stat:       db "/sys/block/zram0/mm_stat", 0
path_recomp_alg:    db "/sys/block/zram0/recomp_algorithm", 0
path_recompress:    db "/sys/block/zram0/recompress", 0
path_idle:          db "/sys/block/zram0/idle", 0
path_compact:       db "/sys/block/zram0/compact", 0

val_type_huge:      db "type=huge", 10
val_type_huge_len   equ $ - val_type_huge
val_type_idle:      db "type=idle", 10
val_type_idle_len   equ $ - val_type_idle
val_all:            db "all", 10
val_all_len         equ $ - val_all
val_one:            db "1", 10
val_one_len         equ $ - val_one

msg_skip:           db "zram-recomp: skipped (battery Discharging)", 10
msg_skip_len        equ $ - msg_skip
msg_skip_dry:       db "zram-recomp: [dry-run] would skip (battery Discharging)", 10
msg_skip_dry_len    equ $ - msg_skip_dry
msg_dry_prefix:     db "zram-recomp: [dry-run] CURRENT[", 0
msg_before:         db "zram-recomp: BEFORE[", 0
msg_after:          db "] -> AFTER[", 0
msg_end_bracket:    db "]", 10, 0

lbl_orig:           db "orig=", 0
lbl_compr:          db "MiB compr=", 0
lbl_total:          db "MiB total=", 0
lbl_ratio:          db "MiB ratio=", 0
lbl_huge:           db "x huge=", 0
lbl_same:           db " same=", 0

section .bss
flag_force:         resb 1
flag_dry_run:       resb 1
has_recomp:         resb 1
is_discharging:     resb 1
alignb 8
stat_before:        resq 5
stat_after:         resq 5
stat_buf:           resb STAT_BUF_CAP
dent_buf:           resb DENT_BUF_CAP
path_buf:           resb PATH_BUF_CAP
out_buf:            resb OUT_BUF_CAP

section .text
global _start

_start:
    ; Parse argv
    mov     rbx, [rsp]          ; argc
    lea     r12, [rsp + 8]      ; argv
    cmp     rbx, 2
    jl      .args_done
    mov     r13, 1
.arg_loop:
    cmp     r13, rbx
    jge     .args_done
    mov     rdi, [r12 + r13*8]
    lea     rsi, [str_force]
    call    streq
    test    eax, eax
    jz      .chk_dry
    mov     byte [flag_force], 1
    jmp     .next_arg
.chk_dry:
    mov     rdi, [r12 + r13*8]
    lea     rsi, [str_dry_run]
    call    streq
    test    eax, eax
    jz      .next_arg
    mov     byte [flag_dry_run], 1
.next_arg:
    inc     r13
    jmp     .arg_loop
.args_done:

    ; Check battery status unless --force
    cmp     byte [flag_force], 0
    jne     .do_zram
    call    check_battery_discharging
    test    eax, eax
    jz      .do_zram

    ; Battery is discharging
    cmp     byte [flag_dry_run], 0
    je      .print_skip
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [msg_skip_dry]
    mov     edx, msg_skip_dry_len
    syscall
    jmp     .exit_ok
.print_skip:
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [msg_skip]
    mov     edx, msg_skip_len
    syscall
    jmp     .exit_ok

.do_zram:
    ; Read BEFORE mm_stat (exit 0 if zram0 missing/unreadable)
    lea     rdi, [stat_before]
    call    read_mm_stat
    test    eax, eax
    jz      .exit_ok

    ; If --dry-run, just print current stat and exit
    cmp     byte [flag_dry_run], 0
    je      .apply_ops

    lea     rdi, [out_buf]
    lea     rsi, [msg_dry_prefix]
    call    append_cstr
    lea     rsi, [stat_before]
    call    append_fmt_stat
    lea     rsi, [msg_end_bracket]
    call    append_cstr
    lea     rax, [out_buf]
    mov     rdx, rdi
    sub     rdx, rax
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [out_buf]
    syscall
    jmp     .exit_ok

.apply_ops:
    ; Check if recomp_algorithm exists and is non-empty
    call    check_recomp_alg
    test    eax, eax
    jz      .do_compact

    ; 1. Recompress huge and idle pages to zstd
    lea     rdi, [path_recompress]
    lea     rsi, [val_type_huge]
    mov     edx, val_type_huge_len
    call    write_sysfs

    lea     rdi, [path_recompress]
    lea     rsi, [val_type_idle]
    mov     edx, val_type_idle_len
    call    write_sysfs

    ; 2. Mark all pages idle for next cycle
    lea     rdi, [path_idle]
    lea     rsi, [val_all]
    mov     edx, val_all_len
    call    write_sysfs

.do_compact:
    ; 3. Compact zsmalloc
    lea     rdi, [path_compact]
    lea     rsi, [val_one]
    mov     edx, val_one_len
    call    write_sysfs

    ; Read AFTER mm_stat
    lea     rdi, [stat_after]
    call    read_mm_stat
    test    eax, eax
    jnz     .print_result
    ; Fallback: copy before to after
    lea     rsi, [stat_before]
    lea     rdi, [stat_after]
    mov     ecx, 5
    rep     movsq

.print_result:
    lea     rdi, [out_buf]
    lea     rsi, [msg_before]
    call    append_cstr
    lea     rsi, [stat_before]
    call    append_fmt_stat
    lea     rsi, [msg_after]
    call    append_cstr
    lea     rsi, [stat_after]
    call    append_fmt_stat
    lea     rsi, [msg_end_bracket]
    call    append_cstr
    lea     rax, [out_buf]
    mov     rdx, rdi
    sub     rdx, rax
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [out_buf]
    syscall

.exit_ok:
    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; --- check_battery_discharging() -> eax=1 if any BAT* has status "Discharging", else 0 ---
check_battery_discharging:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_psu]
    mov     edx, O_RDONLY | O_DIRECTORY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .bat_ret0
    mov     r12, rax            ; dirfd

.bat_read_dir:
    mov     eax, SYS_getdents64
    mov     rdi, r12
    lea     rsi, [dent_buf]
    mov     edx, DENT_BUF_CAP
    syscall
    test    rax, rax
    jle     .bat_close0
    mov     r13, rax            ; nread
    xor     r14d, r14d          ; offset

.bat_dent_loop:
    cmp     r14, r13
    jge     .bat_read_dir
    lea     rbx, [dent_buf + r14]
    movzx   r15d, word [rbx + 16]   ; d_reclen
    add     r14, r15
    lea     rsi, [rbx + 19]         ; d_name

    ; Match prefix "BAT"
    cmp     byte [rsi], 'B'
    jne     .bat_dent_loop
    cmp     byte [rsi + 1], 'A'
    jne     .bat_dent_loop
    cmp     byte [rsi + 2], 'T'
    jne     .bat_dent_loop

    ; Build /sys/class/power_supply/<name>/status
    push    rsi
    lea     rdi, [path_buf]
    lea     rsi, [path_psu_prefix]
    call    append_cstr
    pop     rsi
    call    append_cstr
    lea     rsi, [path_status_suf]
    call    append_cstr
    mov     byte [rdi], 0

    ; Open status file
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_buf]
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .bat_dent_loop
    mov     r15, rax

    mov     eax, SYS_read
    mov     rdi, r15
    lea     rsi, [stat_buf]
    mov     edx, 32
    syscall
    push    rax
    mov     eax, SYS_close
    mov     rdi, r15
    syscall
    pop     rax
    cmp     rax, str_discharging_len
    jl      .bat_dent_loop

    ; Compare prefix "Discharging"
    lea     rsi, [stat_buf]
    lea     rdi, [str_discharging]
    mov     ecx, str_discharging_len
    repe    cmpsb
    jne     .bat_dent_loop

    ; Found Discharging
    mov     eax, SYS_close
    mov     rdi, r12
    syscall
    mov     eax, 1
    jmp     .bat_done

.bat_close0:
    mov     eax, SYS_close
    mov     rdi, r12
    syscall
.bat_ret0:
    xor     eax, eax
.bat_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; --- check_recomp_alg() -> eax=1 if readable and non-empty ---
check_recomp_alg:
    push    r12
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_recomp_alg]
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .rca_no
    mov     r12, rax
    mov     eax, SYS_read
    mov     rdi, r12
    lea     rsi, [stat_buf]
    mov     edx, 64
    syscall
    push    rax
    mov     eax, SYS_close
    mov     rdi, r12
    syscall
    pop     rax
    test    rax, rax
    jle     .rca_no
    ; Check if there's any non-whitespace char
    lea     rsi, [stat_buf]
    mov     rcx, rax
.rca_ws:
    movzx   edx, byte [rsi]
    cmp     dl, ' '
    je      .rca_next
    cmp     dl, 10
    je      .rca_next
    cmp     dl, 9
    je      .rca_next
    mov     eax, 1
    pop     r12
    ret
.rca_next:
    inc     rsi
    loop    .rca_ws
.rca_no:
    xor     eax, eax
    pop     r12
    ret

; --- write_sysfs(rdi=path, rsi=buf, rdx=len) ---
write_sysfs:
    push    r12
    push    rsi
    push    rdx
    mov     eax, SYS_openat
    mov     rsi, rdi
    mov     edi, AT_FDCWD
    mov     edx, O_WRONLY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    pop     rdx
    pop     rsi
    test    rax, rax
    js      .ws_done
    mov     r12, rax
    mov     eax, SYS_write
    mov     rdi, r12
    syscall
    mov     eax, SYS_close
    mov     rdi, r12
    syscall
.ws_done:
    pop     r12
    ret

; --- read_mm_stat(rdi=stat_struct_ptr) -> eax=1 on success, 0 on fail ---
read_mm_stat:
    push    rbx
    push    r12
    mov     rbx, rdi

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_mm_stat]
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .rms_fail
    mov     r12, rax

    mov     eax, SYS_read
    mov     rdi, r12
    lea     rsi, [stat_buf]
    mov     edx, STAT_BUF_CAP - 1
    syscall
    push    rax
    mov     eax, SYS_close
    mov     rdi, r12
    syscall
    pop     rax
    test    rax, rax
    jle     .rms_fail
    lea     rsi, [stat_buf]
    mov     byte [rsi + rax], 0

    ; Parse fields 1,2,3,4,5,6,7
    call    parse_u64
    mov     [rbx + MS_ORIG], rax
    call    parse_u64
    mov     [rbx + MS_COMPR], rax
    call    parse_u64
    mov     [rbx + MS_TOTAL], rax
    call    parse_u64           ; field 4 (mem_limit)
    call    parse_u64           ; field 5 (mem_used_max)
    call    parse_u64
    mov     [rbx + MS_SAME], rax
    call    parse_u64
    mov     [rbx + MS_HUGE], rax

    mov     eax, 1
    jmp     .rms_done
.rms_fail:
    xor     eax, eax
.rms_done:
    pop     r12
    pop     rbx
    ret

; --- parse_u64(rsi=ptr) -> rax=val, rsi updated ---
parse_u64:
    xor     eax, eax
.pu_ws:
    movzx   ecx, byte [rsi]
    cmp     cl, ' '
    je      .pu_skip
    cmp     cl, 9
    je      .pu_skip
    jmp     .pu_digits
.pu_skip:
    inc     rsi
    jmp     .pu_ws
.pu_digits:
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .pu_done
    imul    rax, 10
    add     rax, rcx
    inc     rsi
    jmp     .pu_digits
.pu_done:
    ret

; --- append_fmt_stat(rdi=dst, rsi=stat_ptr) -> rdi updated ---
append_fmt_stat:
    push    rbx
    mov     rbx, rsi

    lea     rsi, [lbl_orig]
    call    append_cstr
    mov     rax, [rbx + MS_ORIG]
    call    append_mib_1dec

    lea     rsi, [lbl_compr]
    call    append_cstr
    mov     rax, [rbx + MS_COMPR]
    call    append_mib_1dec

    lea     rsi, [lbl_total]
    call    append_cstr
    mov     rax, [rbx + MS_TOTAL]
    call    append_mib_1dec

    lea     rsi, [lbl_ratio]
    call    append_cstr
    mov     rcx, [rbx + MS_COMPR]
    test    rcx, rcx
    jz      .ratio_zero
    mov     rax, [rbx + MS_ORIG]
    mov     edx, 100
    mul     rdx
    div     rcx                 ; rax = ratio * 100
    jmp     .ratio_fmt
.ratio_zero:
    xor     eax, eax
.ratio_fmt:
    call    append_fixed2

    lea     rsi, [lbl_huge]
    call    append_cstr
    mov     rax, [rbx + MS_HUGE]
    call    append_u64

    lea     rsi, [lbl_same]
    call    append_cstr
    mov     rax, [rbx + MS_SAME]
    call    append_u64

    pop     rbx
    ret

; --- append_mib_1dec(rdi=dst, rax=bytes) ---
append_mib_1dec:
    ; tenths = (bytes * 10) / 1048576
    mov     rcx, 10
    mul     rcx
    shr     rax, 20             ; divide by 1 MiB
    xor     edx, edx
    mov     rcx, 10
    div     rcx                 ; rax=int, rdx=frac
    push    rdx
    call    append_u64
    mov     byte [rdi], '.'
    inc     rdi
    pop     rax
    add     al, '0'
    mov     [rdi], al
    inc     rdi
    ret

; --- append_fixed2(rdi=dst, rax=val*100) ---
append_fixed2:
    xor     edx, edx
    mov     rcx, 100
    div     rcx                 ; rax=int, rdx=frac(0..99)
    push    rdx
    call    append_u64
    mov     byte [rdi], '.'
    inc     rdi
    pop     rax
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     al, '0'
    add     dl, '0'
    mov     [rdi], al
    mov     [rdi + 1], dl
    add     rdi, 2
    ret

; --- append_u64(rdi=dst, rax=val) -> rdi updated ---
append_u64:
    push    rbx
    mov     rcx, 10
    sub     rsp, 32
    lea     rbx, [rsp + 32]
    test    rax, rax
    jnz     .au_loop
    mov     byte [rdi], '0'
    inc     rdi
    jmp     .au_done
.au_loop:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    rax, rax
    jnz     .au_loop
    lea     rcx, [rsp + 32]
.au_copy:
    cmp     rbx, rcx
    jge     .au_done
    mov     al, [rbx]
    mov     [rdi], al
    inc     rbx
    inc     rdi
    jmp     .au_copy
.au_done:
    add     rsp, 32
    pop     rbx
    ret

; --- append_cstr(rdi=dst, rsi=src) -> rdi updated (points at NUL) ---
append_cstr:
.ac_loop:
    mov     al, [rsi]
    test    al, al
    jz      .ac_done
    mov     [rdi], al
    inc     rsi
    inc     rdi
    jmp     .ac_loop
.ac_done:
    ret

; --- streq(rdi=a, rsi=b) -> eax=1 if equal, 0 otherwise ---
streq:
.se_loop:
    mov     al, [rdi]
    mov     cl, [rsi]
    cmp     al, cl
    jne     .se_no
    test    al, al
    jz      .se_yes
    inc     rdi
    inc     rsi
    jmp     .se_loop
.se_yes:
    mov     eax, 1
    ret
.se_no:
    xor     eax, eax
    ret
