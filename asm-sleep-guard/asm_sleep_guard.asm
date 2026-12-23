; =============================================================================
; asm-sleep-guard — Zero-libc x86-64 NASM + AVX-512BW AMD Phoenix S0ix Guard
; =============================================================================
; Subcommands:
;   boot            - Disable spurious ACPI wakeups (GPP6, XHC0/1/3/4) + kmsg
;   pre  [mode]     - systemd-sleep pre hook: save platform_profile + wakeup check
;   post [mode]     - systemd-sleep post hook: restore platform_profile + s0ix kmsg
;   status          - Instant zero-libc sleep & S0ix diagnostics (<0.5 ms)
;   test [sec=15]   - Native RTC wakealarm + s2idle + CLOCK_BOOTTIME + s0ix_stats
; =============================================================================

BITS 64
DEFAULT REL

%define SYS_read            0
%define SYS_write           1
%define SYS_close           3
%define SYS_clock_gettime   228
%define SYS_exit_group      231
%define SYS_openat          257

%define AT_FDCWD            -100
%define O_RDONLY            0
%define O_WRONLY            1
%define O_WRONLY_CREAT_TR   0x241   ; O_WRONLY | O_CREAT | O_TRUNC
%define CLOCK_REALTIME      0
%define CLOCK_BOOTTIME      7

SECTION .rodata
    path_wakeup     db "/proc/acpi/wakeup", 0
    path_cmdline    db "/proc/cmdline", 0
    path_mem_sleep  db "/sys/power/mem_sleep", 0
    path_pwr_state  db "/sys/power/state", 0
    path_profile    db "/sys/firmware/acpi/platform_profile", 0
    path_smu_fw     db "/sys/devices/platform/AMDI0009:00/smu_fw_version", 0
    path_lid_state  db "/proc/acpi/button/lid/LID0/state", 0
    path_s0ix       db "/sys/kernel/debug/amd_pmc/s0ix_stats", 0
    path_wakealarm  db "/sys/class/rtc/rtc0/wakealarm", 0
    path_save_prof  db "/run/asm-sleep-profile", 0
    path_kmsg       db "/dev/kmsg", 0

    cmd_boot        db "boot", 0
    cmd_pre         db "pre", 0
    cmd_post        db "post", 0
    cmd_status      db "status", 0
    cmd_test        db "test", 0

    str_enabled     db "*enabled", 0
    str_ignore_wake db "ignore_wake", 0
    str_suspend_def db "suspend", 0
    str_zero_nl     db "0", 10, 0
    str_mem_nl      db "mem", 10, 0

    ; 5 spurious wakeup devices (4-byte names)
    spurious_devs:
        db "GPP6", 0
        db "XHC0", 0
        db "XHC1", 0
        db "XHC3", 0
        db "XHC4", 0
    SPURIOUS_CNT    equ 5

    ; kmsg prefixes
    kmsg_boot_p1    db "<6>asm-sleep-guard: boot disabled=", 0
    kmsg_boot_p2    db " spurious ACPI wakeup(s)", 10, 0
    kmsg_pre_p1     db "<6>asm-sleep-guard: pre ", 0
    kmsg_post_p1    db "<6>asm-sleep-guard: post ", 0
    kmsg_prof_eq    db " profile=", 0
    kmsg_dis_eq     db " disabled=", 0
    kmsg_s0ix_eq    db " s0ix=[", 0
    kmsg_close_nl   db "]", 10, 0

    ; status strings
    st_hdr          db "=== asm-sleep-guard (zero-libc x86-64 NASM + AVX-512BW) ===", 10, 0
    st_mem_sleep    db "mem_sleep:        ", 0
    st_cmdline      db "cmdline wake:     ", 0
    st_cmd_ok       db "OK (no ignore_wake)", 10, 0
    st_cmd_warn     db "WARN: gpiolib_acpi.ignore_wake active (reboot needed)", 10, 0
    st_smu_fw       db "smu_fw_version:   ", 0
    st_prof         db "platform_profile: ", 0
    st_lid          db "lid_state:        ", 0
    st_wakeup       db "acpi_wakeup (*enabled): ", 0
    st_none         db "none", 0
    st_s0ix_hdr     db "--- amd_pmc s0ix_stats ---", 10, 0
    st_s0ix_perm    db "(run with sudo to read /sys/kernel/debug/amd_pmc/s0ix_stats)", 10, 0
    st_na           db "n/a", 0

    ; test strings
    tst_start_1     db "asm-sleep-guard: entering s2idle for ", 0
    tst_start_2     db "s via RTC wakealarm...", 10, 0
    tst_err_rtc     db "ERROR: cannot write /sys/class/rtc/rtc0/wakealarm (run with sudo)", 10, 0
    tst_err_state   db "ERROR: cannot write /sys/power/state (run with sudo)", 10, 0
    tst_resumed     db "Resumed! Wall sleep time: ", 0
    tst_sec_nl      db " s", 10, 0

    usage_msg       db "Usage: asm-sleep-guard <boot|pre|post|status|test [sec]>", 10, 0
    USAGE_LEN       equ $ - usage_msg

SECTION .bss
    align 64
    buf_io          resb 8192        ; general file read buffer
    buf_s0ix        resb 4096        ; s0ix_stats buffer
    buf_prof        resb 64          ; platform_profile buffer
    buf_out         resb 8192        ; stdout / kmsg formatting buffer
    buf_num         resb 32          ; numeric formatting buffer
    ts_start        resq 2           ; struct timespec { tv_sec, tv_nsec }
    ts_end          resq 2
    dev_write_buf   resb 8           ; "XXXX\n"

SECTION .text
global _start

_start:
    mov     r12, [rsp]               ; argc
    lea     r13, [rsp + 8]           ; argv
    cmp     r12, 2
    jl      .show_usage

    mov     r14, [r13 + 8]           ; argv[1]

    mov     rdi, r14
    lea     rsi, [cmd_boot]
    call    str_eq
    test    eax, eax
    jnz     do_boot

    mov     rdi, r14
    lea     rsi, [cmd_pre]
    call    str_eq
    test    eax, eax
    jnz     do_pre

    mov     rdi, r14
    lea     rsi, [cmd_post]
    call    str_eq
    test    eax, eax
    jnz     do_post

    mov     rdi, r14
    lea     rsi, [cmd_status]
    call    str_eq
    test    eax, eax
    jnz     do_status

    mov     rdi, r14
    lea     rsi, [cmd_test]
    call    str_eq
    test    eax, eax
    jnz     do_test

.show_usage:
    mov     eax, SYS_write
    mov     edi, 2
    lea     rsi, [usage_msg]
    mov     edx, USAGE_LEN
    syscall
    mov     edi, 1
    jmp     exit_now

; =============================================================================
; Subcommand: boot
; =============================================================================
do_boot:
    call    disable_spurious_wakeups
    mov     ebx, eax                 ; count disabled

    lea     rdi, [buf_out]
    lea     rsi, [kmsg_boot_p1]
    call    strcpy_ret_end
    mov     edi, ebx
    mov     rsi, rax
    call    u64_to_dec
    mov     rdi, rax
    lea     rsi, [kmsg_boot_p2]
    call    strcpy_ret_end
    lea     rsi, [buf_out]
    sub     rax, rsi
    mov     rdi, rsi
    mov     rsi, rax
    call    write_kmsg

    xor     edi, edi
    jmp     exit_now

; =============================================================================
; Subcommand: pre [mode]
; =============================================================================
do_pre:
    ; Save current platform_profile -> /run/asm-sleep-profile
    lea     rdi, [path_profile]
    lea     rsi, [buf_prof]
    mov     edx, 63
    call    read_file_trimmed
    test    rax, rax
    jle     .pre_no_prof
    lea     rdi, [path_save_prof]
    lea     rsi, [buf_prof]
    mov     rdx, rax
    call    write_file_create
    jmp     .pre_wake
.pre_no_prof:
    mov     byte [buf_prof], 0
.pre_wake:
    call    disable_spurious_wakeups
    mov     ebx, eax

    ; Log to /dev/kmsg
    lea     rdi, [buf_out]
    lea     rsi, [kmsg_pre_p1]
    call    strcpy_ret_end
    mov     rdi, rax
    cmp     r12, 3
    jl      .pre_def_mode
    mov     rsi, [r13 + 16]
    jmp     .pre_cp_mode
.pre_def_mode:
    lea     rsi, [str_suspend_def]
.pre_cp_mode:
    call    strcpy_ret_end
    mov     rdi, rax
    lea     rsi, [kmsg_prof_eq]
    call    strcpy_ret_end
    mov     rdi, rax
    lea     rsi, [buf_prof]
    cmp     byte [rsi], 0
    jne     .pre_has_p
    lea     rsi, [st_na]
.pre_has_p:
    call    strcpy_ret_end
    mov     rdi, rax
    lea     rsi, [kmsg_dis_eq]
    call    strcpy_ret_end
    mov     edi, ebx
    mov     rsi, rax
    call    u64_to_dec
    mov     byte [rax], 10
    inc     rax
    lea     rdi, [buf_out]
    mov     rsi, rax
    sub     rsi, rdi
    call    write_kmsg

    xor     edi, edi
    jmp     exit_now

; =============================================================================
; Subcommand: post [mode]
; =============================================================================
do_post:
    ; Restore saved platform_profile
    lea     rdi, [path_save_prof]
    lea     rsi, [buf_prof]
    mov     edx, 63
    call    read_file_trimmed
    test    rax, rax
    jle     .post_no_prof
    mov     rbx, rax
    ; Append newline for sysfs write
    lea     rcx, [buf_prof]
    mov     byte [rcx + rbx], 10
    inc     rbx
    lea     rdi, [path_profile]
    lea     rsi, [buf_prof]
    mov     rdx, rbx
    call    write_file_existing
    ; Restore NUL for logging
    lea     rcx, [buf_prof]
    mov     byte [rcx + rbx - 1], 0
    jmp     .post_s0ix
.post_no_prof:
    mov     byte [buf_prof], 0

.post_s0ix:
    ; Read amd_pmc s0ix_stats (flatten newlines to "; ")
    lea     rdi, [path_s0ix]
    lea     rsi, [buf_s0ix]
    mov     edx, 511
    call    read_file_raw
    mov     r15, rax
    test    r15, r15
    jle     .post_s0ix_empty
    lea     rdi, [buf_s0ix]
    mov     rcx, r15
.flat_lp:
    cmp     byte [rdi], 10
    jne     .flat_nx
    mov     byte [rdi], ';'
.flat_nx:
    inc     rdi
    dec     rcx
    jnz     .flat_lp
    mov     byte [rdi], 0
    jmp     .post_log
.post_s0ix_empty:
    mov     byte [buf_s0ix], 0

.post_log:
    lea     rdi, [buf_out]
    lea     rsi, [kmsg_post_p1]
    call    strcpy_ret_end
    mov     rdi, rax
    cmp     r12, 3
    jl      .post_def_mode
    mov     rsi, [r13 + 16]
    jmp     .post_cp_mode
.post_def_mode:
    lea     rsi, [str_suspend_def]
.post_cp_mode:
    call    strcpy_ret_end
    mov     rdi, rax
    lea     rsi, [kmsg_prof_eq]
    call    strcpy_ret_end
    mov     rdi, rax
    lea     rsi, [buf_prof]
    cmp     byte [rsi], 0
    jne     .post_has_p
    lea     rsi, [st_na]
.post_has_p:
    call    strcpy_ret_end
    mov     rdi, rax
    lea     rsi, [kmsg_s0ix_eq]
    call    strcpy_ret_end
    mov     rdi, rax
    lea     rsi, [buf_s0ix]
    cmp     byte [rsi], 0
    jne     .post_has_s
    lea     rsi, [st_na]
.post_has_s:
    call    strcpy_ret_end
    mov     rdi, rax
    lea     rsi, [kmsg_close_nl]
    call    strcpy_ret_end
    lea     rdi, [buf_out]
    mov     rsi, rax
    sub     rsi, rdi
    call    write_kmsg

    xor     edi, edi
    jmp     exit_now

; =============================================================================
; Subcommand: status
; =============================================================================
do_status:
    lea     r14, [buf_out]           ; output cursor

    ; Header
    mov     rdi, r14
    lea     rsi, [st_hdr]
    call    strcpy_ret_end
    mov     r14, rax

    ; mem_sleep
    mov     rdi, r14
    lea     rsi, [st_mem_sleep]
    call    strcpy_ret_end
    mov     r14, rax
    lea     rdi, [path_mem_sleep]
    call    append_sysfs_line

    ; cmdline ignore_wake check
    mov     rdi, r14
    lea     rsi, [st_cmdline]
    call    strcpy_ret_end
    mov     r14, rax
    lea     rdi, [path_cmdline]
    lea     rsi, [buf_io]
    mov     edx, 8191
    call    read_file_raw
    test    rax, rax
    jle     .st_cmd_is_ok
    lea     rdi, [buf_io]
    lea     rsi, [rdi + rax]
    lea     rdx, [str_ignore_wake]
    call    mem_contains
    test    eax, eax
    jz      .st_cmd_is_ok
    mov     rdi, r14
    lea     rsi, [st_cmd_warn]
    call    strcpy_ret_end
    mov     r14, rax
    jmp     .st_smu
.st_cmd_is_ok:
    mov     rdi, r14
    lea     rsi, [st_cmd_ok]
    call    strcpy_ret_end
    mov     r14, rax

.st_smu:
    mov     rdi, r14
    lea     rsi, [st_smu_fw]
    call    strcpy_ret_end
    mov     r14, rax
    lea     rdi, [path_smu_fw]
    call    append_sysfs_line

    ; platform_profile
    mov     rdi, r14
    lea     rsi, [st_prof]
    call    strcpy_ret_end
    mov     r14, rax
    lea     rdi, [path_profile]
    call    append_sysfs_line

    ; lid_state
    mov     rdi, r14
    lea     rsi, [st_lid]
    call    strcpy_ret_end
    mov     r14, rax
    lea     rdi, [path_lid_state]
    call    append_sysfs_line

    ; acpi_wakeup (*enabled)
    mov     rdi, r14
    lea     rsi, [st_wakeup]
    call    strcpy_ret_end
    mov     r14, rax

    lea     rdi, [path_wakeup]
    lea     rsi, [buf_io]
    mov     edx, 8191
    call    read_file_raw
    test    rax, rax
    jle     .st_wk_none
    lea     rbx, [buf_io]
    lea     r15, [rbx + rax]
    xor     ebp, ebp                 ; found count
.st_wk_lp:
    cmp     rbx, r15
    jge     .st_wk_done
    mov     rdi, rbx
    mov     rsi, r15
    call    find_nl_avx512
    mov     r12, rax
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [str_enabled]
    call    mem_contains
    test    eax, eax
    jz      .st_wk_nx
    test    ebp, ebp
    jz      .st_wk_cp
    mov     byte [r14], ' '
    inc     r14
.st_wk_cp:
    ; Copy device token (up to space/tab)
    mov     rsi, rbx
.st_wk_tok:
    cmp     rsi, r12
    jge     .st_wk_tok_end
    movzx   eax, byte [rsi]
    cmp     al, ' '
    je      .st_wk_tok_end
    cmp     al, 9
    je      .st_wk_tok_end
    mov     [r14], al
    inc     r14
    inc     rsi
    jmp     .st_wk_tok
.st_wk_tok_end:
    inc     ebp
.st_wk_nx:
    lea     rbx, [r12 + 1]
    jmp     .st_wk_lp
.st_wk_done:
    test    ebp, ebp
    jnz     .st_wk_nl
.st_wk_none:
    mov     rdi, r14
    lea     rsi, [st_none]
    call    strcpy_ret_end
    mov     r14, rax
.st_wk_nl:
    mov     byte [r14], 10
    inc     r14

    ; amd_pmc s0ix_stats
    mov     rdi, r14
    lea     rsi, [st_s0ix_hdr]
    call    strcpy_ret_end
    mov     r14, rax
    lea     rdi, [path_s0ix]
    lea     rsi, [buf_s0ix]
    mov     edx, 2047
    call    read_file_raw
    test    rax, rax
    jle     .st_s0ix_no
    lea     rsi, [buf_s0ix]
    mov     rcx, rax
    mov     rdi, r14
    rep     movsb
    mov     r14, rdi
    jmp     .st_flush
.st_s0ix_no:
    mov     rdi, r14
    lea     rsi, [st_s0ix_perm]
    call    strcpy_ret_end
    mov     r14, rax

.st_flush:
    lea     rsi, [buf_out]
    mov     rdx, r14
    sub     rdx, rsi
    mov     eax, SYS_write
    mov     edi, 1
    syscall
    xor     edi, edi
    jmp     exit_now

; Helper: read file (rdi) trimmed and append + '\n' to r14
append_sysfs_line:
    lea     rsi, [buf_prof]
    mov     edx, 63
    call    read_file_trimmed
    test    rax, rax
    jle     .na
    mov     rdi, r14
    lea     rsi, [buf_prof]
    call    strcpy_ret_end
    mov     r14, rax
    jmp     .nl
.na:
    mov     rdi, r14
    lea     rsi, [st_na]
    call    strcpy_ret_end
    mov     r14, rax
.nl:
    mov     byte [r14], 10
    inc     r14
    ret

; =============================================================================
; Subcommand: test [sec=15]
; =============================================================================
do_test:
    mov     r15, 15                  ; default 15s
    cmp     r12, 3
    jl      .tst_sec_ok
    mov     rdi, [r13 + 16]
    call    parse_u64
    cmp     rax, 3
    jb      .tst_sec_ok
    cmp     rax, 300
    ja      .tst_sec_ok
    mov     r15, rax
.tst_sec_ok:
    ; 1. Reset wakealarm = 0
    lea     rdi, [path_wakealarm]
    lea     rsi, [str_zero_nl]
    mov     edx, 2
    call    write_file_existing
    test    rax, rax
    js      .err_rtc

    ; 2. Get CLOCK_REALTIME + sec -> write to wakealarm
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_REALTIME
    lea     rsi, [ts_start]
    syscall
    mov     rdi, [ts_start]
    add     rdi, r15
    lea     rsi, [buf_num]
    call    u64_to_dec
    mov     byte [rax], 10
    inc     rax
    lea     rsi, [buf_num]
    sub     rax, rsi
    lea     rdi, [path_wakealarm]
    mov     rdx, rax
    call    write_file_existing
    test    rax, rax
    js      .err_rtc

    ; 3. Print banner
    lea     rdi, [buf_out]
    lea     rsi, [tst_start_1]
    call    strcpy_ret_end
    mov     rdi, r15
    mov     rsi, rax
    call    u64_to_dec
    mov     rdi, rax
    lea     rsi, [tst_start_2]
    call    strcpy_ret_end
    lea     rsi, [buf_out]
    mov     rdx, rax
    sub     rdx, rsi
    mov     eax, SYS_write
    mov     edi, 1
    syscall

    ; 4. Record CLOCK_BOOTTIME before sleep
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_BOOTTIME
    lea     rsi, [ts_start]
    syscall

    ; 5. Enter s2idle: write "mem\n" to /sys/power/state
    lea     rdi, [path_pwr_state]
    lea     rsi, [str_mem_nl]
    mov     edx, 4
    call    write_file_existing
    test    rax, rax
    js      .err_state

    ; 6. Record CLOCK_BOOTTIME after resume
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_BOOTTIME
    lea     rsi, [ts_end]
    syscall

    ; 7. Clear wakealarm
    lea     rdi, [path_wakealarm]
    lea     rsi, [str_zero_nl]
    mov     edx, 2
    call    write_file_existing

    ; Compute elapsed milliseconds: (end - start)
    mov     rax, [ts_end]
    sub     rax, [ts_start]
    imul    rax, rax, 1000
    mov     rcx, [ts_end + 8]
    sub     rcx, [ts_start + 8]
    ; rcx / 1_000_000 (signed)
    mov     rdx, rcx
    sar     rdx, 63
    mov     r8, 1000000
    xchg    rax, rcx
    idiv    r8
    add     rax, rcx                 ; total ms
    test    rax, rax
    jns     .ms_ok
    xor     eax, eax
.ms_ok:
    xor     edx, edx
    mov     r8, 1000
    div     r8                       ; rax = sec, rdx = ms (0..999)
    mov     rbx, rax                 ; sec
    mov     rbp, rdx                 ; ms

    ; Format output
    lea     rdi, [buf_out]
    lea     rsi, [tst_resumed]
    call    strcpy_ret_end
    mov     rdi, rbx
    mov     rsi, rax
    call    u64_to_dec
    mov     byte [rax], '.'
    inc     rax
    ; 3-digit zero-padded ms
    mov     rcx, rax
    mov     rax, rbp
    xor     edx, edx
    mov     r8, 100
    div     r8
    add     al, '0'
    mov     [rcx], al
    mov     rax, rdx
    xor     edx, edx
    mov     r8, 10
    div     r8
    add     al, '0'
    mov     [rcx + 1], al
    add     dl, '0'
    mov     [rcx + 2], dl
    lea     rdi, [rcx + 3]
    lea     rsi, [tst_sec_nl]
    call    strcpy_ret_end
    mov     rdi, rax
    lea     rsi, [st_s0ix_hdr]
    call    strcpy_ret_end
    mov     r14, rax

    ; Append amd_pmc s0ix_stats
    lea     rdi, [path_s0ix]
    lea     rsi, [buf_s0ix]
    mov     edx, 2047
    call    read_file_raw
    test    rax, rax
    jle     .tst_no_s0ix
    lea     rsi, [buf_s0ix]
    mov     rcx, rax
    mov     rdi, r14
    rep     movsb
    mov     r14, rdi
    jmp     .tst_flush
.tst_no_s0ix:
    mov     rdi, r14
    lea     rsi, [st_s0ix_perm]
    call    strcpy_ret_end
    mov     r14, rax
.tst_flush:
    lea     rsi, [buf_out]
    mov     rdx, r14
    sub     rdx, rsi
    mov     eax, SYS_write
    mov     edi, 1
    syscall
    xor     edi, edi
    jmp     exit_now

.err_rtc:
    lea     rsi, [tst_err_rtc]
    call    print_err_z
    mov     edi, 1
    jmp     exit_now

.err_state:
    ; Clear wakealarm on failure
    lea     rdi, [path_wakealarm]
    lea     rsi, [str_zero_nl]
    mov     edx, 2
    call    write_file_existing
    lea     rsi, [tst_err_state]
    call    print_err_z
    mov     edi, 1
    jmp     exit_now

; =============================================================================
; disable_spurious_wakeups() -> eax = number of devices toggled off
; Uses AVX-512BW newline scanner on /proc/acpi/wakeup
; =============================================================================
disable_spurious_wakeups:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    xor     ebp, ebp                 ; disabled count

    lea     rdi, [path_wakeup]
    lea     rsi, [buf_io]
    mov     edx, 8191
    call    read_file_raw
    test    rax, rax
    jle     .dsw_done

    lea     rbx, [buf_io]
    lea     r15, [rbx + rax]
.dsw_lp:
    cmp     rbx, r15
    jge     .dsw_done
    mov     rdi, rbx
    mov     rsi, r15
    call    find_nl_avx512
    mov     r12, rax                 ; line end

    ; Must have at least 5 bytes and contain "*enabled"
    mov     rax, r12
    sub     rax, rbx
    cmp     rax, 10
    jl      .dsw_nx
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [str_enabled]
    call    mem_contains
    test    eax, eax
    jz      .dsw_nx

    ; Check if line starts with one of spurious_devs (4 chars + space/tab)
    movzx   eax, byte [rbx + 4]
    cmp     al, ' '
    je      .dsw_chk_list
    cmp     al, 9
    jne     .dsw_nx
.dsw_chk_list:
    mov     r13d, [rbx]              ; 4-byte device name
    xor     r14d, r14d
.dsw_dev_lp:
    cmp     r14d, SPURIOUS_CNT
    jge     .dsw_nx
    imul    eax, r14d, 5
    lea     rcx, [spurious_devs]
    cmp     r13d, [rcx + rax]
    je      .dsw_toggle
    inc     r14d
    jmp     .dsw_dev_lp

.dsw_toggle:
    mov     [dev_write_buf], r13d
    mov     byte [dev_write_buf + 4], 10
    lea     rdi, [path_wakeup]
    lea     rsi, [dev_write_buf]
    mov     edx, 5
    call    write_file_existing
    test    rax, rax
    jle     .dsw_nx
    inc     ebp

.dsw_nx:
    lea     rbx, [r12 + 1]
    jmp     .dsw_lp

.dsw_done:
    mov     eax, ebp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; =============================================================================
; Direct syscall I/O primitives
; =============================================================================
; read_file_raw(rdi=path, rsi=buf, edx=max_len) -> rax=bytes read (or <=0)
read_file_raw:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13d, edx
    mov     eax, SYS_openat
    mov     esi, O_RDONLY
    mov     rsi, rdi                 ; path
    mov     edi, AT_FDCWD
    mov     edx, O_RDONLY
    xor     r10d, r10d
    syscall
    test    eax, eax
    js      .rfr_err
    mov     ebx, eax
    xor     r8d, r8d                 ; total read
.rfr_rd:
    mov     edx, r13d
    sub     edx, r8d
    jle     .rfr_cls
    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [r12 + r8]
    syscall
    test    rax, rax
    jle     .rfr_cls
    add     r8, rax
    jmp     .rfr_rd
.rfr_cls:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    mov     byte [r12 + r8], 0
    mov     rax, r8
    pop     r13
    pop     r12
    pop     rbx
    ret
.rfr_err:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; read_file_trimmed(rdi=path, rsi=buf, edx=max_len) -> rax=trimmed len
read_file_trimmed:
    push    r12
    mov     r12, rsi
    call    read_file_raw
    test    rax, rax
    jle     .rft_ret
.rft_lp:
    test    rax, rax
    jz      .rft_ret
    movzx   ecx, byte [r12 + rax - 1]
    cmp     cl, 10
    je      .rft_tr
    cmp     cl, 13
    je      .rft_tr
    cmp     cl, ' '
    jne     .rft_ret
.rft_tr:
    dec     rax
    mov     byte [r12 + rax], 0
    jmp     .rft_lp
.rft_ret:
    pop     r12
    ret

; write_file_existing(rdi=path, rsi=buf, rdx=len) -> rax=written or -1
write_file_existing:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    mov     rsi, rdi
    mov     edi, AT_FDCWD
    mov     edx, O_WRONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    eax, eax
    js      .wfe_err
    mov     ebx, eax
    mov     eax, SYS_write
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    mov     r12, rax
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    mov     rax, r12
    pop     r13
    pop     r12
    pop     rbx
    ret
.wfe_err:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; write_file_create(rdi=path, rsi=buf, rdx=len) -> rax=written or -1
write_file_create:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    mov     rsi, rdi
    mov     edi, AT_FDCWD
    mov     edx, O_WRONLY_CREAT_TR
    mov     r10d, 0644o
    mov     eax, SYS_openat
    syscall
    test    eax, eax
    js      .wfc_err
    mov     ebx, eax
    mov     eax, SYS_write
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    mov     r12, rax
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    mov     rax, r12
    pop     r13
    pop     r12
    pop     rbx
    ret
.wfc_err:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; write_kmsg(rdi=buf, rsi=len)
write_kmsg:
    mov     rdx, rsi
    mov     rsi, rdi
    lea     rdi, [path_kmsg]
    jmp     write_file_existing

print_err_z:
    ; rsi = zstr
    mov     rdi, rsi
    xor     edx, edx
.len_lp:
    cmp     byte [rdi + rdx], 0
    je      .do_wr
    inc     rdx
    jmp     .len_lp
.do_wr:
    mov     eax, SYS_write
    mov     edi, 2
    syscall
    ret

; =============================================================================
; AVX-512BW 64-byte/cycle newline scanner: find_nl_avx512(rdi=ptr, rsi=end) -> rax
; =============================================================================
find_nl_avx512:
    mov     eax, 10
    vpbroadcastb zmm1, eax
.avx_lp:
    mov     rcx, rsi
    sub     rcx, rdi
    cmp     rcx, 64
    jl      .scalar_lp
    vmovdqu8 zmm0, [rdi]
    vpcmpeqb k1, zmm0, zmm1
    kmovq   rax, k1
    test    rax, rax
    jnz     .avx_hit
    add     rdi, 64
    jmp     .avx_lp
.avx_hit:
    tzcnt   rcx, rax
    lea     rax, [rdi + rcx]
    ret
.scalar_lp:
    cmp     rdi, rsi
    jge     .at_end
    cmp     byte [rdi], 10
    je      .at_end
    inc     rdi
    jmp     .scalar_lp
.at_end:
    mov     rax, rdi
    ret

; =============================================================================
; String & integer primitives
; =============================================================================
str_eq:
.lp:
    movzx   eax, byte [rdi]
    movzx   ecx, byte [rsi]
    cmp     al, cl
    jne     .ne
    test    al, al
    jz      .eq
    inc     rdi
    inc     rsi
    jmp     .lp
.eq:
    mov     eax, 1
    ret
.ne:
    xor     eax, eax
    ret

strcpy_ret_end:
    ; rdi=dst, rsi=src -> rax=ptr to NUL at end
.lp:
    movzx   eax, byte [rsi]
    mov     [rdi], al
    test    al, al
    jz      .done
    inc     rdi
    inc     rsi
    jmp     .lp
.done:
    mov     rax, rdi
    ret

mem_contains:
    ; rdi=start, rsi=end, rdx=needle -> eax=1/0
    push    rbx
    movzx   ecx, byte [rdx]
.lp:
    cmp     rdi, rsi
    jge     .nf
    cmp     byte [rdi], cl
    jne     .nx
    mov     rax, rdi
    mov     rbx, rdx
.cmp:
    movzx   r8d, byte [rbx]
    test    r8b, r8b
    jz      .hit
    cmp     rax, rsi
    jge     .nf
    cmp     byte [rax], r8b
    jne     .nx
    inc     rax
    inc     rbx
    jmp     .cmp
.hit:
    mov     eax, 1
    pop     rbx
    ret
.nx:
    inc     rdi
    jmp     .lp
.nf:
    xor     eax, eax
    pop     rbx
    ret

parse_u64:
    xor     eax, eax
.lp:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .done
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .lp
.done:
    ret

u64_to_dec:
    ; rdi=val, rsi=dst -> rax=end ptr (NUL-terminated)
    push    rbx
    mov     rax, rdi
    mov     rbx, rsi
    test    rax, rax
    jnz     .nz
    mov     byte [rsi], '0'
    mov     byte [rsi + 1], 0
    lea     rax, [rsi + 1]
    pop     rbx
    ret
.nz:
    mov     r8, 10
    xor     ecx, ecx
.div_lp:
    xor     edx, edx
    div     r8
    add     dl, '0'
    push    rdx
    inc     ecx
    test    rax, rax
    jnz     .div_lp
.pop_lp:
    pop     rdx
    mov     [rbx], dl
    inc     rbx
    dec     ecx
    jnz     .pop_lp
    mov     byte [rbx], 0
    mov     rax, rbx
    pop     rbx
    ret

exit_now:
    mov     eax, SYS_exit_group
    syscall
