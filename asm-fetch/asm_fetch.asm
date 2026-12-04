; asm-fetch: Pure x86-64 + AVX-512BW NASM Linux system info utility (nostdlib, zero .so deps)
; Collects live hardware/kernel/sysfs/procfs telemetry via CPUID/XGETBV/POPCNT + Linux syscalls
; and emits the full formatted frame in one single SYS_write(1, ...).

BITS 64
default rel

%define SYS_read              0
%define SYS_write             1
%define SYS_close             3
%define SYS_ioctl             16
%define SYS_socket            41
%define SYS_uname             63
%define SYS_sysinfo           99
%define SYS_getuid            102
%define SYS_getppid           110
%define SYS_statfs            137
%define SYS_sched_getaffinity 204
%define SYS_getdents64        217
%define SYS_exit_group        231
%define SYS_openat            257

%define AT_FDCWD              -100
%define O_RDONLY              0
%define O_RDONLY_DIR          0x10000
%define DT_DIR                4
%define TCGETS                0x5401
%define AF_INET               2
%define SOCK_DGRAM            2
%define SIOCGIFCONF           0x8912

section .rodata
str_usage:
    db "Usage: asm-fetch [--pipe|--no-color|--color|-h|--help]", 10
str_usage_len equ $ - str_usage

str_opt_pipe:     db "--pipe", 0
str_opt_nocolor:  db "--no-color", 0
str_opt_color:    db "--color", 0
str_opt_h:        db "-h", 0
str_opt_help:     db "--help", 0

; Environment prefixes
pref_user:        db "USER=", 0
pref_logname:     db "LOGNAME=", 0
pref_shell:       db "SHELL=", 0
pref_desktop:     db "XDG_CURRENT_DESKTOP=", 0
pref_wayland:     db "WAYLAND_DISPLAY=", 0
pref_termprog:    db "TERM_PROGRAM=", 0
pref_term:        db "TERM=", 0
pref_lang:        db "LANG=", 0

; Paths
path_os_release:  db "/etc/os-release", 0
path_passwd:      db "/etc/passwd", 0
path_prod_name:   db "/sys/devices/virtual/dmi/id/product_name", 0
path_prod_ver:    db "/sys/devices/virtual/dmi/id/product_version", 0
path_pacman_dir:  db "/var/lib/pacman/local", 0
path_drm_dir:     db "/sys/class/drm", 0
path_cpu_freq:    db "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", 0
path_meminfo:     db "/proc/meminfo", 0
path_root:        db "/", 0
path_games:       db "/mnt/games", 0
path_bat0_cap:    db "/sys/class/power_supply/BAT0/capacity", 0
path_bat0_stat:   db "/sys/class/power_supply/BAT0/status", 0
path_bat1_cap:    db "/sys/class/power_supply/BAT1/capacity", 0
path_bat1_stat:   db "/sys/class/power_supply/BAT1/status", 0
path_adp1_online: db "/sys/class/power_supply/ADP1/online", 0

str_proc_prefix:  db "/proc/", 0
str_comm_suffix:  db "/comm", 0
str_drm_prefix:   db "/sys/class/drm/", 0
str_status_suf:   db "/status", 0
str_modes_suf:    db "/modes", 0
str_uevent_suf:   db "/device/uevent", 0

; Keys
key_pretty:       db "PRETTY_NAME=", 0
key_memtotal:     db "MemTotal:", 0
key_memavail:     db "MemAvailable:", 0
key_swaptotal:    db "SwapTotal:", 0
key_swapfree:     db "SwapFree:", 0
key_driver:       db "DRIVER=", 0
key_pci_id:       db "PCI_ID=", 0
str_connected:    db "connected", 0

; Labels & static fragments
lbl_os:           db "OS: ", 0
lbl_host:         db "Host: ", 0
lbl_kernel:       db "Kernel: ", 0
lbl_uptime:       db "Uptime: ", 0
lbl_packages:     db "Packages: ", 0
lbl_shell:        db "Shell: ", 0
lbl_display:      db "Display: ", 0
lbl_wm:           db "WM: ", 0
lbl_terminal:     db "Terminal: ", 0
lbl_cpu:          db "CPU: ", 0
lbl_gpu:          db "GPU: ", 0
lbl_memory:       db "Memory: ", 0
lbl_swap:         db "Swap: ", 0
lbl_disk_root:    db "Disk (/): ", 0
lbl_disk_games:   db "Disk (/mnt/games): ", 0
lbl_ip:           db "Local IP: ", 0
lbl_battery:      db "Battery: ", 0
lbl_locale:       db "Locale: ", 0

str_pacman_sfx:   db " (pacman)", 0
str_wayland_sfx:  db " (Wayland)", 0
str_ghz_sfx:      db " GHz", 0
str_avx512_sfx:   db " [AVX-512]", 0
str_gib:          db " GiB", 0
str_slash_sep:    db " / ", 0
str_ac_conn:      db "AC Connected, ", 0
str_day:          db " day", 0
str_days:         db " days", 0
str_hour:         db " hour", 0
str_hours:        db " hours", 0
str_min:          db " min", 0
str_mins:         db " mins", 0
str_zero_mins:    db "0 mins", 0
str_amd_sp:       db "AMD ", 0
str_default_none: db "None", 0
str_default_str:  db "Default string", 0
str_to_be_filled: db "To Be Filled", 0
str_amd_tag:      db "AMD", 0
str_radeon_tag:   db "Radeon", 0
str_sh:           db "sh", 0
str_fish:         db "fish", 0
str_bash:         db "bash", 0
str_zsh:          db "zsh", 0
str_linux:        db "Linux", 0
str_unknown:      db "unknown", 0
str_fs_btrfs:     db "btrfs", 0
str_fs_ext4:      db "ext4", 0
str_fs_xfs:       db "xfs", 0
str_fs_tmpfs:     db "tmpfs", 0
str_fs_f2fs:      db "f2fs", 0
str_fs_vfat:      db "vfat", 0
str_fs_other:     db "fs", 0

; ANSI color escapes
ansi_bold_cyan:   db 27, "[1;36m", 0
ansi_reset:       db 27, "[0m", 0
ansi_bold_white:  db 27, "[1;37m", 0

palette_ansi_1:
    db 27, "[40m   ", 27, "[41m   ", 27, "[42m   ", 27, "[43m   "
    db 27, "[44m   ", 27, "[45m   ", 27, "[46m   ", 27, "[47m   ", 27, "[0m", 0
palette_ansi_2:
    db 27, "[100m   ", 27, "[101m   ", 27, "[102m   ", 27, "[103m   "
    db 27, "[104m   ", 27, "[105m   ", 27, "[106m   ", 27, "[107m   ", 27, "[0m", 0

section .bss
; Aligned scratch buffers
alignb 64
meminfo_buf:      resb 4224                  ; 4096 + zeroed 64-byte SIMD padding
dents_buf:        resb 32768                 ; pacman local dir scan
file_buf:         resb 4096
drm_dents_buf:    resb 4096
out_buf:          resb 16384
line_buf:         resb 256
path_tmp:         resb 256

; Syscall structs
uts_buf:          resb 400
sysinfo_buf:      resb 128
statfs_root:      resb 128
statfs_games:     resb 128
termios_buf:      resb 64
aff_buf:          resb 128
ifconf_buf:       resb 16
ifreq_buf:        resb 2048

; Parsed environment pointers
env_user:         resq 1
env_logname:      resq 1
env_shell:        resq 1
env_desktop:      resq 1
env_wayland:      resq 1
env_termprog:     resq 1
env_term:         resq 1
env_lang:         resq 1

; Hardware & Telemetry values
use_color:        resq 1
has_avx512:       resq 1
out_ptr:          resq 1
mem_total_kb:     resq 1
mem_avail_kb:     resq 1
swap_total_kb:    resq 1
swap_free_kb:     resq 1
pkg_count:        resq 1
cpu_threads:      resq 1
cpu_max_khz:      resq 1
have_games_disk:  resq 1
have_battery:     resq 1
bat_pct:          resq 1
ac_online:        resq 1
ip_found:         resq 1

; Extracted strings
user_buf:         resb 64
os_buf:           resb 96
host_buf:         resb 128
uptime_buf:       resb 96
shell_buf:        resb 64
ppid_comm_buf:    resb 64
display_buf:      resb 128
wm_buf:           resb 96
term_buf:         resb 64
cpu_raw_buf:      resb 64
cpu_name_buf:     resb 96
gpu_w_buf:        resb 96
gpu_drv_buf:      resb 64
gpu_final_buf:    resb 128
mem_str_buf:      resb 96
swap_str_buf:     resb 96
disk_root_buf:    resb 96
disk_games_buf:   resb 96
ip_str_buf:       resb 64
bat_status_buf:   resb 32
bat_str_buf:      resb 96
hdr_buf:          resb 160
dash_buf:         resb 160

section .text
global _start

_start:
    mov     r12, rsp
    mov     r13, [r12]                       ; argc

    ; Determine TTY default on fd=1
    mov     eax, SYS_ioctl
    mov     edi, 1
    mov     esi, TCGETS
    lea     rdx, [rel termios_buf]
    syscall
    xor     ecx, ecx
    test    rax, rax
    setz    cl
    mov     [rel use_color], rcx

    ; Parse CLI arguments
    mov     rbx, 1
.cli_loop:
    cmp     rbx, r13
    jge     .cli_done
    mov     rdi, [r12 + rbx*8 + 8]

    lea     rsi, [rel str_opt_h]
    call    streq
    test    eax, eax
    jnz     .print_help
    lea     rsi, [rel str_opt_help]
    call    streq
    test    eax, eax
    jnz     .print_help

    lea     rsi, [rel str_opt_pipe]
    call    streq
    test    eax, eax
    jnz     .set_nocolor
    lea     rsi, [rel str_opt_nocolor]
    call    streq
    test    eax, eax
    jnz     .set_nocolor

    lea     rsi, [rel str_opt_color]
    call    streq
    test    eax, eax
    jnz     .set_color
    jmp     .cli_next

.set_nocolor:
    mov     qword [rel use_color], 0
    jmp     .cli_next
.set_color:
    mov     qword [rel use_color], 1
.cli_next:
    inc     rbx
    jmp     .cli_loop

.print_help:
    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [rel str_usage]
    mov     edx, str_usage_len
    syscall
    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

.cli_done:
    ; Scan envp safely
    lea     r14, [r12 + 16]
    test    r13, r13
    jz      .scan_env
    lea     r14, [r14 + r13*8]

.scan_env:
    mov     rbx, r14
.env_loop:
    mov     rdi, [rbx]
    test    rdi, rdi
    jz      .env_done

    lea     rsi, [rel pref_user]
    call    match_env
    test    rax, rax
    jz      .e_log
    mov     [rel env_user], rax
    jmp     .env_next
.e_log:
    lea     rsi, [rel pref_logname]
    call    match_env
    test    rax, rax
    jz      .e_shell
    mov     [rel env_logname], rax
    jmp     .env_next
.e_shell:
    lea     rsi, [rel pref_shell]
    call    match_env
    test    rax, rax
    jz      .e_desk
    mov     [rel env_shell], rax
    jmp     .env_next
.e_desk:
    lea     rsi, [rel pref_desktop]
    call    match_env
    test    rax, rax
    jz      .e_wl
    mov     [rel env_desktop], rax
    jmp     .env_next
.e_wl:
    lea     rsi, [rel pref_wayland]
    call    match_env
    test    rax, rax
    jz      .e_tp
    mov     [rel env_wayland], rax
    jmp     .env_next
.e_tp:
    lea     rsi, [rel pref_termprog]
    call    match_env
    test    rax, rax
    jz      .e_term
    mov     [rel env_termprog], rax
    jmp     .env_next
.e_term:
    lea     rsi, [rel pref_term]
    call    match_env
    test    rax, rax
    jz      .e_lang
    mov     [rel env_term], rax
    jmp     .env_next
.e_lang:
    lea     rsi, [rel pref_lang]
    call    match_env
    test    rax, rax
    jz      .env_next
    mov     [rel env_lang], rax
.env_next:
    add     rbx, 8
    jmp     .env_loop
.env_done:

    ; Run hardware, syscall & sysfs/procfs telemetry probes
    call    detect_avx512
    call    probe_uname_sysinfo
    call    probe_user
    call    probe_os
    call    probe_host
    call    probe_pacman_pkgs
    call    probe_shell_wm_term
    call    probe_cpu_and_cpuid_gpu
    call    probe_drm_display_and_gpu
    call    probe_meminfo
    call    probe_disks
    call    probe_local_ip
    call    probe_battery

    ; Render full output into out_buf and write in one syscall
    call    render_frame

    lea     rsi, [rel out_buf]
    mov     rdx, [rel out_ptr]
    sub     rdx, rsi
    xor     ebx, ebx
.flush_loop:
    cmp     rbx, rdx
    jae     .done_exit
    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [rel out_buf]
    add     rsi, rbx
    mov     r10, rdx
    sub     r10, rbx
    push    rdx
    mov     rdx, r10
    syscall
    pop     rdx
    cmp     rax, -4                          ; EINTR
    je      .flush_loop
    test    rax, rax
    jle     .done_exit
    add     rbx, rax
    jmp     .flush_loop

.done_exit:
    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; ===========================================================================
; Hardware & Syscall Probes
; ===========================================================================

; detect_avx512(): sets [has_avx512] = 1 iff OSXSAVE + XGETBV(0xe6) + AVX512F + AVX512BW
detect_avx512:
    push    rbx
    mov     qword [rel has_avx512], 0
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .no_avx

    mov     eax, 1
    xor     ecx, ecx
    cpuid
    bt      ecx, 27                          ; OSXSAVE
    jnc     .no_avx
    bt      ecx, 28                          ; AVX
    jnc     .no_avx

    xor     ecx, ecx
    xgetbv
    and     eax, 0xe6                        ; XMM(2)|YMM(4)|opmask(20)|ZMM_hi256(40)|Hi16_ZMM(80)
    cmp     eax, 0xe6
    jne     .no_avx

    mov     eax, 7
    xor     ecx, ecx
    cpuid
    bt      ebx, 16                          ; AVX512F
    jnc     .no_avx
    bt      ebx, 30                          ; AVX512BW
    jnc     .no_avx
    mov     qword [rel has_avx512], 1
.no_avx:
    pop     rbx
    ret

probe_uname_sysinfo:
    mov     eax, SYS_uname
    lea     rdi, [rel uts_buf]
    syscall
    mov     eax, SYS_sysinfo
    lea     rdi, [rel sysinfo_buf]
    syscall
    call    format_uptime
    ret

; probe_user(): $USER / $LOGNAME or /etc/passwd lookup by UID
probe_user:
    mov     rsi, [rel env_user]
    test    rsi, rsi
    jz      .try_logname
    cmp     byte [rsi], 0
    jne     .copy_env_user
.try_logname:
    mov     rsi, [rel env_logname]
    test    rsi, rsi
    jz      .lookup_passwd
    cmp     byte [rsi], 0
    je      .lookup_passwd
.copy_env_user:
    lea     rdi, [rel user_buf]
    mov     ecx, 63
    call    strcpy_lim
    ret

.lookup_passwd:
    mov     eax, SYS_getuid
    syscall
    mov     r8, rax                          ; target uid

    lea     rdi, [rel path_passwd]
    lea     rsi, [rel file_buf]
    mov     edx, 4095
    call    read_small_file
    test    rax, rax
    jle     .uid_fallback

    lea     rbx, [rel file_buf]
    lea     r9, [rbx + rax]
.pw_line:
    cmp     rbx, r9
    jae     .uid_fallback
    mov     r10, rbx                         ; start of username
.pw_c1:
    cmp     rbx, r9
    jae     .uid_fallback
    cmp     byte [rbx], ':'
    je      .pw_got_c1
    cmp     byte [rbx], 10
    je      .pw_next_line
    inc     rbx
    jmp     .pw_c1
.pw_got_c1:
    mov     r11, rbx                         ; end of username
    inc     rbx
.pw_c2:
    cmp     rbx, r9
    jae     .uid_fallback
    cmp     byte [rbx], ':'
    je      .pw_got_c2
    cmp     byte [rbx], 10
    je      .pw_next_line
    inc     rbx
    jmp     .pw_c2
.pw_got_c2:
    inc     rbx                              ; start of uid decimal
    xor     rax, rax
.pw_uid:
    cmp     rbx, r9
    jae     .uid_fallback
    movzx   ecx, byte [rbx]
    cmp     cl, ':'
    je      .pw_check_uid
    sub     cl, '0'
    cmp     cl, 9
    ja      .pw_skip_eol
    imul    rax, rax, 10
    movzx   ecx, cl
    add     rax, rcx
    inc     rbx
    jmp     .pw_uid
.pw_check_uid:
    cmp     rax, r8
    jne     .pw_skip_eol
    ; Matched user [r10 .. r11)
    lea     rdi, [rel user_buf]
    mov     ecx, 63
.pw_cp:
    cmp     r10, r11
    jae     .pw_cp_done
    test    ecx, ecx
    jz      .pw_cp_done
    mov     al, [r10]
    mov     [rdi], al
    inc     r10
    inc     rdi
    dec     ecx
    jmp     .pw_cp
.pw_cp_done:
    mov     byte [rdi], 0
    ret
.pw_skip_eol:
    cmp     rbx, r9
    jae     .uid_fallback
    cmp     byte [rbx], 10
    je      .pw_next_line
    inc     rbx
    jmp     .pw_skip_eol
.pw_next_line:
    inc     rbx
    jmp     .pw_line

.uid_fallback:
    lea     rdi, [rel user_buf]
    mov     dword [rdi], "uid_"
    add     rdi, 4
    mov     rax, r8
    call    fmt_u64
    mov     byte [rdi], 0
    ret

probe_os:
    lea     rdi, [rel path_os_release]
    lea     rsi, [rel file_buf]
    mov     edx, 4095
    call    read_small_file
    lea     rdi, [rel os_buf]
    test    rax, rax
    jle     .fallback_os

    lea     rbx, [rel file_buf]
    lea     r9, [rbx + rax]
.os_scan:
    cmp     rbx, r9
    jae     .fallback_os
    mov     rdi, rbx
    lea     rsi, [rel key_pretty]
    call    starts_with_cstr
    test    eax, eax
    jnz     .found_pretty
.os_eol:
    cmp     rbx, r9
    jae     .fallback_os
    cmp     byte [rbx], 10
    lea     rbx, [rbx + 1]
    jne     .os_eol
    jmp     .os_scan

.found_pretty:
    add     rbx, 12                          ; skip "PRETTY_NAME="
    cmp     rbx, r9
    jae     .fallback_os
    cmp     byte [rbx], '"'
    jne     .no_open_q
    inc     rbx
.no_open_q:
    lea     rdi, [rel os_buf]
    mov     ecx, 70
.os_cp:
    cmp     rbx, r9
    jae     .os_cp_done
    mov     al, [rbx]
    cmp     al, 10
    je      .os_cp_done
    cmp     al, '"'
    je      .os_cp_done
    test    ecx, ecx
    jz      .os_cp_done
    mov     [rdi], al
    inc     rbx
    inc     rdi
    dec     ecx
    jmp     .os_cp
.os_cp_done:
    mov     byte [rdi], ' '
    inc     rdi
    lea     rsi, [rel uts_buf + 260]         ; machine
    mov     ecx, 20
    call    strcpy_lim
    ret

.fallback_os:
    lea     rdi, [rel os_buf]
    lea     rsi, [rel uts_buf]               ; sysname
    mov     ecx, 32
    call    strcpy_lim
    mov     byte [rdi], ' '
    inc     rdi
    lea     rsi, [rel uts_buf + 260]
    mov     ecx, 20
    call    strcpy_lim
    ret

probe_host:
    lea     rdi, [rel path_prod_name]
    lea     rsi, [rel host_buf]
    mov     edx, 80
    call    read_small_file
    test    rax, rax
    jle     .host_unknown
    lea     rdi, [rel host_buf]
    add     rdi, rax
    call    trim_tail_ptr                    ; updates rdi to end of trimmed name

    ; Read optional product_version
    push    rdi
    lea     rdi, [rel path_prod_ver]
    lea     rsi, [rel file_buf]
    mov     edx, 40
    call    read_small_file
    pop     rdi
    test    rax, rax
    jle     .host_done
    lea     rsi, [rel file_buf]
    lea     rdx, [rsi + rax]
.pv_trim:
    cmp     rdx, rsi
    jbe     .host_done
    mov     cl, [rdx - 1]
    cmp     cl, 10
    je      .pv_dec
    cmp     cl, ' '
    je      .pv_dec
    jmp     .pv_checked
.pv_dec:
    dec     rdx
    jmp     .pv_trim
.pv_checked:
    mov     byte [rdx], 0
    cmp     rdx, rsi
    je      .host_done
    push    rdi
    mov     rdi, rsi
    lea     rsi, [rel str_default_none]
    call    streq
    test    eax, eax
    jnz     .pv_skip
    lea     rsi, [rel str_default_str]
    call    starts_with_cstr
    test    eax, eax
    jnz     .pv_skip
    lea     rsi, [rel str_to_be_filled]
    call    starts_with_cstr
    test    eax, eax
    jnz     .pv_skip
    pop     rdi
    mov     word [rdi], " ("
    add     rdi, 2
    lea     rsi, [rel file_buf]
    mov     ecx, 36
    call    strcpy_lim
    mov     byte [rdi], ')'
    inc     rdi
.host_done:
    mov     byte [rdi], 0
    ret
.pv_skip:
    pop     rdi
    mov     byte [rdi], 0
    ret
.host_unknown:
    lea     rdi, [rel host_buf]
    lea     rsi, [rel str_linux]
    mov     ecx, 16
    call    strcpy_lim
    ret

probe_pacman_pkgs:
    mov     qword [rel pkg_count], 0
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [rel path_pacman_dir]
    mov     edx, O_RDONLY_DIR
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .done
    mov     ebx, eax                         ; dir_fd
    xor     r14d, r14d                       ; count (save/restore r14 across fn or avoid r14!)
.d_loop:
    mov     eax, SYS_getdents64
    mov     edi, ebx
    lea     rsi, [rel dents_buf]
    mov     edx, 32768
    syscall
    cmp     rax, -4
    je      .d_loop
    test    rax, rax
    jle     .d_close
    xor     ecx, ecx
    lea     r8, [rel dents_buf]
.e_loop:
    cmp     rcx, rax
    jge     .d_loop
    lea     r9, [r8 + rcx]
    movzx   edx, word [r9 + 16]              ; d_reclen
    test    edx, edx
    jz      .d_close
    cmp     byte [r9 + 18], DT_DIR           ; d_type == DT_DIR
    jne     .e_next
    cmp     byte [r9 + 19], '.'              ; skip . and ..
    je      .e_next
    inc     r14
.e_next:
    add     rcx, rdx
    jmp     .e_loop
.d_close:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    mov     [rel pkg_count], r14
.done:
    ret

probe_shell_wm_term:
    ; Detect parent process comm via /proc/<ppid>/comm
    mov     eax, SYS_getppid
    syscall
    lea     rdi, [rel path_tmp]
    lea     rsi, [rel str_proc_prefix]
    mov     ecx, 16
    call    strcpy_lim
    call    fmt_u64
    lea     rsi, [rel str_comm_suffix]
    mov     ecx, 16
    call    strcpy_lim

    lea     rdi, [rel path_tmp]
    lea     rsi, [rel ppid_comm_buf]
    mov     edx, 63
    call    read_small_file
    test    rax, rax
    jle     .use_env_shell
    lea     rdi, [rel ppid_comm_buf]
    add     rdi, rax
    call    trim_tail_ptr

    ; Check if parent comm is fish/bash/zsh
    lea     rdi, [rel ppid_comm_buf]
    lea     rsi, [rel str_fish]
    call    streq
    test    eax, eax
    jnz     .copy_ppid_shell
    lea     rsi, [rel str_bash]
    call    streq
    test    eax, eax
    jnz     .copy_ppid_shell
    lea     rsi, [rel str_zsh]
    call    streq
    test    eax, eax
    jz      .use_env_shell
.copy_ppid_shell:
    lea     rdi, [rel shell_buf]
    lea     rsi, [rel ppid_comm_buf]
    mov     ecx, 63
    call    strcpy_lim
    jmp     .probe_wm

.use_env_shell:
    mov     rsi, [rel env_shell]
    test    rsi, rsi
    jz      .sh_fallback
    cmp     byte [rsi], 0
    je      .sh_fallback
    call    path_basename
    lea     rdi, [rel shell_buf]
    mov     ecx, 63
    call    strcpy_lim
    jmp     .probe_wm
.sh_fallback:
    lea     rdi, [rel shell_buf]
    lea     rsi, [rel str_sh]
    mov     ecx, 16
    call    strcpy_lim

.probe_wm:
    lea     rdi, [rel wm_buf]
    mov     rsi, [rel env_desktop]
    test    rsi, rsi
    jz      .wm_def
    cmp     byte [rsi], 0
    jne     .wm_cp
.wm_def:
    lea     rsi, [rel str_linux]
.wm_cp:
    mov     ecx, 48
    call    strcpy_lim
    mov     rax, [rel env_wayland]
    test    rax, rax
    jz      .wm_done
    cmp     byte [rax], 0
    je      .wm_done
    lea     rsi, [rel str_wayland_sfx]
    mov     ecx, 16
    call    strcpy_lim
.wm_done:
    mov     byte [rdi], 0

    ; Terminal
    lea     rdi, [rel term_buf]
    mov     rsi, [rel env_termprog]
    test    rsi, rsi
    jz      .try_term
    cmp     byte [rsi], 0
    jne     .term_cp
.try_term:
    mov     rsi, [rel env_term]
    test    rsi, rsi
    jz      .try_ppid_term
    cmp     byte [rsi], 0
    jne     .term_cp
.try_ppid_term:
    lea     rsi, [rel ppid_comm_buf]
    cmp     byte [rsi], 0
    jne     .term_cp
    lea     rsi, [rel str_unknown]
.term_cp:
    mov     ecx, 63
    call    strcpy_lim
    ret

probe_cpu_and_cpuid_gpu:
    push    rbx
    lea     rdi, [rel cpu_raw_buf]
    mov     byte [rdi], 0

    mov     eax, 0x80000000
    cpuid
    cmp     eax, 0x80000004
    jb      .cpu_no_brand

    lea     rdi, [rel cpu_raw_buf]
    mov     r8d, 0x80000002
.brand_loop:
    mov     eax, r8d
    xor     ecx, ecx
    cpuid
    mov     [rdi], eax
    mov     [rdi + 4], ebx
    mov     [rdi + 8], ecx
    mov     [rdi + 12], edx
    add     rdi, 16
    inc     r8d
    cmp     r8d, 0x80000005
    jb      .brand_loop
    mov     byte [rdi], 0

.cpu_no_brand:
    ; Clean consecutive/leading/trailing spaces and split on " w/ " if present
    lea     rsi, [rel cpu_raw_buf]
    lea     rdi, [rel cpu_name_buf]
    mov     byte [rel gpu_w_buf], 0
    xor     ecx, ecx                         ; seen_space = 0
.skip_lead:
    cmp     byte [rsi], ' '
    jne     .split_loop
    inc     rsi
    jmp     .skip_lead
.split_loop:
    cmp     dword [rsi], 0x202f7720          ; " w/ " little-endian
    je      .found_w_slash
    mov     al, [rsi]
    test    al, al
    jz      .split_done
    cmp     al, ' '
    jne     .emit_cpu_ch
    test    ecx, ecx
    jnz     .next_cpu_ch                     ; collapse consecutive spaces
    mov     ecx, 1
    jmp     .store_cpu_ch
.emit_cpu_ch:
    xor     ecx, ecx
.store_cpu_ch:
    mov     [rdi], al
    inc     rdi
.next_cpu_ch:
    inc     rsi
    jmp     .split_loop

.found_w_slash:
    call    trim_tail_ptr
    add     rsi, 4                           ; skip " w/ "
    lea     rdi, [rel gpu_w_buf]
    ; If CPU starts with "AMD" and iGPU starts with "Radeon", prepend "AMD "
    push    rsi
    lea     rdi, [rel cpu_name_buf]
    lea     rsi, [rel str_amd_tag]
    call    starts_with_cstr
    mov     edx, eax
    pop     rsi
    lea     rdi, [rel gpu_w_buf]
    test    edx, edx
    jz      .cp_igpu
    push    rsi
    mov     rdi, rsi
    lea     rsi, [rel str_radeon_tag]
    call    starts_with_cstr
    pop     rsi
    lea     rdi, [rel gpu_w_buf]
    test    eax, eax
    jz      .cp_igpu
    lea     r8, [rel str_amd_sp]
    mov     eax, [r8]
    mov     [rdi], eax
    add     rdi, 4
.cp_igpu:
    mov     ecx, 80
    call    strcpy_lim
    call    trim_tail_ptr
    jmp     .threads_probe

.split_done:
    call    trim_tail_ptr

.threads_probe:
    ; Thread count via sched_getaffinity + POPCNT
    lea     rdi, [rel aff_buf]
    xor     eax, eax
    mov     ecx, 16
    rep stosq

    mov     eax, SYS_sched_getaffinity
    xor     edi, edi
    mov     esi, 128
    lea     rdx, [rel aff_buf]
    syscall
    xor     ecx, ecx
    test    rax, rax
    jle     .threads_save
    shr     rax, 3
    lea     rsi, [rel aff_buf]
    xor     r8d, r8d
.pop_loop:
    cmp     r8, rax
    jae     .threads_save
    popcnt  rdx, [rsi + r8*8]
    add     rcx, rdx
    inc     r8
    jmp     .pop_loop
.threads_save:
    test    rcx, rcx
    jnz     .threads_nz
    mov     ecx, 1
.threads_nz:
    mov     [rel cpu_threads], rcx

    ; Max CPU frequency (kHz) from sysfs
    mov     qword [rel cpu_max_khz], 0
    lea     rdi, [rel path_cpu_freq]
    lea     rsi, [rel file_buf]
    mov     edx, 32
    call    read_small_file
    test    rax, rax
    jle     .cpu_fin
    lea     rsi, [rel file_buf]
    add     rsi, rax
    mov     byte [rsi], 0
    lea     rsi, [rel file_buf]
    call    parse_u64
    mov     [rel cpu_max_khz], rax
.cpu_fin:
    pop     rbx
    ret

probe_drm_display_and_gpu:
    mov     byte [rel display_buf], 0
    mov     byte [rel gpu_drv_buf], 0

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [rel path_drm_dir]
    mov     edx, O_RDONLY_DIR
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .build_gpu_str
    mov     ebx, eax                         ; dir_fd

.drm_loop:
    mov     eax, SYS_getdents64
    mov     edi, ebx
    lea     rsi, [rel drm_dents_buf]
    mov     edx, 4096
    syscall
    cmp     rax, -4
    je      .drm_loop
    test    rax, rax
    jle     .drm_close

    xor     r8d, r8d
.drm_entry:
    cmp     r8, rax
    jge     .drm_loop
    lea     r9, [rel drm_dents_buf]
    add     r9, r8
    movzx   r10d, word [r9 + 16]             ; d_reclen
    test    r10d, r10d
    jz      .drm_close
    lea     r11, [r9 + 19]                   ; d_name

    ; Must start with "card" (4 bytes)
    cmp     dword [r11], "card"
    jne     .drm_next

    ; Check if d_name contains '-' (connector) vs pure cardN (GPU uevent)
    push    rax
    push    r8
    push    r10
    mov     rsi, r11
    xor     ecx, ecx
.find_dash:
    mov     dl, [rsi + rcx]
    test    dl, dl
    jz      .is_card_node
    cmp     dl, '-'
    je      .is_connector
    inc     rcx
    jmp     .find_dash

.is_card_node:
    cmp     byte [rel gpu_drv_buf], 0
    jne     .drm_entry_done
    ; Read /sys/class/drm/<d_name>/device/uevent
    lea     rdi, [rel path_tmp]
    lea     rsi, [rel str_drm_prefix]
    mov     ecx, 32
    call    strcpy_lim
    mov     rsi, r11
    mov     ecx, 32
    call    strcpy_lim
    lea     rsi, [rel str_uevent_suf]
    mov     ecx, 32
    call    strcpy_lim

    lea     rdi, [rel path_tmp]
    lea     rsi, [rel file_buf]
    mov     edx, 1024
    call    read_small_file
    test    rax, rax
    jle     .drm_entry_done
    lea     rsi, [rel file_buf]
    mov     byte [rsi + rax], 0
    call    parse_drm_uevent
    jmp     .drm_entry_done

.is_connector:
    cmp     byte [rel display_buf], 0
    jne     .drm_entry_done
    lea     r15, [r11 + rcx + 1]             ; connector suffix, e.g., "eDP-1"
    ; Check /sys/class/drm/<d_name>/status starts with "connected"
    lea     rdi, [rel path_tmp]
    lea     rsi, [rel str_drm_prefix]
    mov     ecx, 32
    call    strcpy_lim
    mov     rsi, r11
    mov     ecx, 48
    call    strcpy_lim
    lea     rsi, [rel str_status_suf]
    mov     ecx, 16
    call    strcpy_lim

    push    r11
    lea     rdi, [rel path_tmp]
    lea     rsi, [rel file_buf]
    mov     edx, 32
    call    read_small_file
    pop     r11
    cmp     rax, 9
    jl      .drm_entry_done
    lea     rdi, [rel file_buf]
    lea     rsi, [rel str_connected]
    call    starts_with_cstr
    test    eax, eax
    jz      .drm_entry_done

    ; Connected! Read first line of /sys/class/drm/<d_name>/modes
    lea     rdi, [rel path_tmp]
    lea     rsi, [rel str_drm_prefix]
    mov     ecx, 32
    call    strcpy_lim
    mov     rsi, r11
    mov     ecx, 48
    call    strcpy_lim
    lea     rsi, [rel str_modes_suf]
    mov     ecx, 16
    call    strcpy_lim

    lea     rdi, [rel path_tmp]
    lea     rsi, [rel file_buf]
    mov     edx, 64
    call    read_small_file
    test    rax, rax
    jle     .drm_entry_done

    lea     rdi, [rel display_buf]
    lea     rsi, [rel file_buf]
    mov     ecx, 40
.mode_cp:
    mov     dl, [rsi]
    cmp     dl, 10
    jbe     .mode_done
    test    ecx, ecx
    jz      .mode_done
    mov     [rdi], dl
    inc     rsi
    inc     rdi
    dec     ecx
    jmp     .mode_cp
.mode_done:
    mov     word [rdi], " ("
    add     rdi, 2
    mov     rsi, r15
    mov     ecx, 32
    call    strcpy_lim
    mov     word [rdi], 0x0029               ; ")\0"

.drm_entry_done:
    pop     r10
    pop     r8
    pop     rax
.drm_next:
    add     r8, r10
    jmp     .drm_entry

.drm_close:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall

.build_gpu_str:
    lea     rdi, [rel gpu_final_buf]
    cmp     byte [rel gpu_w_buf], 0
    je      .gpu_drv_only
    lea     rsi, [rel gpu_w_buf]
    mov     ecx, 80
    call    strcpy_lim
    cmp     byte [rel gpu_drv_buf], 0
    je      .gpu_end
    mov     word [rdi], " ("
    add     rdi, 2
    lea     rsi, [rel gpu_drv_buf]
    mov     ecx, 32
    call    strcpy_lim
    mov     word [rdi], 0x0029
    ret
.gpu_drv_only:
    lea     rsi, [rel gpu_drv_buf]
    cmp     byte [rsi], 0
    jne     .gpu_cp_drv
    lea     rsi, [rel str_unknown]
.gpu_cp_drv:
    mov     ecx, 64
    call    strcpy_lim
.gpu_end:
    ret

parse_drm_uevent:
    ; Scans NUL-terminated file_buf for "DRIVER=" (preserves rbx = dir_fd in caller)
    push    rbx
    lea     rbx, [rel file_buf]
.scan_u:
    cmp     byte [rbx], 0
    je      .done_u
    mov     rdi, rbx
    lea     rsi, [rel key_driver]
    call    starts_with_cstr
    test    eax, eax
    jnz     .found_drv
.eol_u:
    mov     al, [rbx]
    test    al, al
    jz      .done_u
    inc     rbx
    cmp     al, 10
    jne     .eol_u
    jmp     .scan_u
.found_drv:
    add     rbx, 7
    lea     rdi, [rel gpu_drv_buf]
    mov     ecx, 48
.cp_drv:
    mov     al, [rbx]
    cmp     al, 10
    jbe     .fin_drv
    test    ecx, ecx
    jz      .fin_drv
    mov     [rdi], al
    inc     rbx
    inc     rdi
    dec     ecx
    jmp     .cp_drv
.fin_drv:
    mov     byte [rdi], 0
.done_u:
    pop     rbx
    ret

; probe_meminfo(): AVX-512BW vectorized newline scanner over /proc/meminfo (+ scalar fallback)
probe_meminfo:
    mov     qword [rel mem_total_kb], 0
    mov     qword [rel mem_avail_kb], 0
    mov     qword [rel swap_total_kb], 0
    mov     qword [rel swap_free_kb], 0

    ; Zero tail guard for safe 64-byte SIMD loads
    lea     rdi, [rel meminfo_buf + 4096]
    xor     eax, eax
    mov     ecx, 16
    rep stosq

    lea     rdi, [rel path_meminfo]
    lea     rsi, [rel meminfo_buf]
    mov     edx, 4095
    call    read_small_file
    test    rax, rax
    jle     .mem_fmt

    lea     r8, [rel meminfo_buf]
    mov     byte [r8 + rax], 0
    lea     r9, [r8 + rax]                   ; r9 = end pointer
    mov     rbx, r8                          ; rbx = current line start
    xor     ebp, ebp                         ; ebp = found bitmask (bit 0..3)

    cmp     qword [rel has_avx512], 1
    jne     .scalar_line_check

    mov     eax, 10
    vpbroadcastb zmm1, eax

.avx_line_check:
    cmp     rbx, r9
    jae     .avx_done
    call    check_meminfo_line
    cmp     ebp, 0x0f
    je      .avx_done

    ; AVX-512BW newline search from rbx forward in 64-byte strides
    mov     rsi, rbx
.avx_nl_chunk:
    cmp     rsi, r9
    jae     .avx_done
    vmovdqu8 zmm0, [rsi]
    vpcmpeqb k1, zmm0, zmm1
    kmovq   rdx, k1
    test    rdx, rdx
    jnz     .avx_found_nl
    add     rsi, 64
    jmp     .avx_nl_chunk
.avx_found_nl:
    tzcnt   rcx, rdx
    lea     rbx, [rsi + rcx + 1]
    jmp     .avx_line_check

.avx_done:
    vzeroupper
    jmp     .mem_fmt

.scalar_line_check:
    cmp     rbx, r9
    jae     .mem_fmt
    call    check_meminfo_line
    cmp     ebp, 0x0f
    je      .mem_fmt
.scalar_nl:
    cmp     rbx, r9
    jae     .mem_fmt
    mov     al, [rbx]
    inc     rbx
    cmp     al, 10
    jne     .scalar_nl
    jmp     .scalar_line_check

.mem_fmt:
    ; Memory: used / total (pct%)
    mov     rax, [rel mem_total_kb]
    mov     rcx, [rel mem_avail_kb]
    sub     rax, rcx
    jnc     .mem_pos
    xor     eax, eax
.mem_pos:
    mov     rsi, [rel mem_total_kb]
    lea     rdi, [rel mem_str_buf]
    call    format_kib_usage_line

    ; Swap: used / total (pct%)
    mov     rax, [rel swap_total_kb]
    mov     rcx, [rel swap_free_kb]
    sub     rax, rcx
    jnc     .swap_pos
    xor     eax, eax
.swap_pos:
    mov     rsi, [rel swap_total_kb]
    lea     rdi, [rel swap_str_buf]
    call    format_kib_usage_line
    ret

; check_meminfo_line(rbx=line_ptr, rbp=mask) -> parses key if matched, sets mask bits
check_meminfo_line:
    mov     rdi, rbx
    lea     rsi, [rel key_memtotal]
    call    starts_with_cstr
    test    eax, eax
    jnz     .m_tot

    mov     rdi, rbx
    lea     rsi, [rel key_memavail]
    call    starts_with_cstr
    test    eax, eax
    jnz     .m_avl

    mov     rdi, rbx
    lea     rsi, [rel key_swaptotal]
    call    starts_with_cstr
    test    eax, eax
    jnz     .s_tot

    mov     rdi, rbx
    lea     rsi, [rel key_swapfree]
    call    starts_with_cstr
    test    eax, eax
    jnz     .s_free
    ret

.m_tot:
    lea     rsi, [rbx + 9]
    call    parse_u64_skip_ws
    mov     [rel mem_total_kb], rax
    or      ebp, 1
    ret
.m_avl:
    lea     rsi, [rbx + 13]
    call    parse_u64_skip_ws
    mov     [rel mem_avail_kb], rax
    or      ebp, 2
    ret
.s_tot:
    lea     rsi, [rbx + 10]
    call    parse_u64_skip_ws
    mov     [rel swap_total_kb], rax
    or      ebp, 4
    ret
.s_free:
    lea     rsi, [rbx + 9]
    call    parse_u64_skip_ws
    mov     [rel swap_free_kb], rax
    or      ebp, 8
    ret

probe_disks:
    mov     qword [rel have_games_disk], 0
    mov     eax, SYS_statfs
    lea     rdi, [rel path_root]
    lea     rsi, [rel statfs_root]
    syscall
    test    rax, rax
    js      .try_games
    lea     rsi, [rel statfs_root]
    lea     rdi, [rel disk_root_buf]
    call    format_statfs_line

.try_games:
    mov     eax, SYS_statfs
    lea     rdi, [rel path_games]
    lea     rsi, [rel statfs_games]
    syscall
    test    rax, rax
    js      .done
    mov     rax, [rel statfs_games + 16]     ; f_blocks
    test    rax, rax
    jz      .done
    ; Only emit if distinct f_fsid or f_blocks from root
    cmp     rax, [rel statfs_root + 16]
    jne     .emit_games
    mov     rcx, [rel statfs_games + 56]     ; f_fsid
    cmp     rcx, [rel statfs_root + 56]
    je      .done
.emit_games:
    mov     qword [rel have_games_disk], 1
    lea     rsi, [rel statfs_games]
    lea     rdi, [rel disk_games_buf]
    call    format_statfs_line
.done:
    ret

probe_local_ip:
    mov     qword [rel ip_found], 0
    mov     eax, SYS_socket
    mov     edi, AF_INET
    mov     esi, SOCK_DGRAM
    xor     edx, edx
    syscall
    test    rax, rax
    js      .done
    mov     ebx, eax

    lea     rdi, [rel ifconf_buf]
    mov     dword [rdi], 2048
    lea     rax, [rel ifreq_buf]
    mov     [rdi + 8], rax

    mov     eax, SYS_ioctl
    mov     edi, ebx
    mov     esi, SIOCGIFCONF
    lea     rdx, [rel ifconf_buf]
    syscall
    push    rax
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    pop     rax
    test    rax, rax
    js      .done

    mov     ecx, [rel ifconf_buf]            ; returned bytes
    lea     rsi, [rel ifreq_buf]
    xor     r8d, r8d
.if_loop:
    lea     eax, [r8d + 40]
    cmp     eax, ecx
    jg      .done
    lea     r9, [rsi + r8]
    cmp     word [r9 + 16], AF_INET
    jne     .if_next
    cmp     byte [r9 + 20], 127              ; skip 127.x.x.x loopback
    je      .if_next
    cmp     dword [r9 + 20], 0
    je      .if_next

    ; Format b0.b1.b2.b3 (<ifname>)
    mov     qword [rel ip_found], 1
    lea     rdi, [rel ip_str_buf]
    movzx   eax, byte [r9 + 20]
    call    fmt_u64
    mov     byte [rdi], '.'
    inc     rdi
    movzx   eax, byte [r9 + 21]
    call    fmt_u64
    mov     byte [rdi], '.'
    inc     rdi
    movzx   eax, byte [r9 + 22]
    call    fmt_u64
    mov     byte [rdi], '.'
    inc     rdi
    movzx   eax, byte [r9 + 23]
    call    fmt_u64
    mov     word [rdi], " ("
    add     rdi, 2
    mov     rsi, r9
    mov     ecx, 16
    call    strcpy_lim
    mov     word [rdi], 0x0029
    jmp     .done
.if_next:
    add     r8d, 40
    jmp     .if_loop
.done:
    ret

probe_battery:
    mov     qword [rel have_battery], 0
    lea     rdi, [rel path_bat0_cap]
    lea     rsi, [rel file_buf]
    mov     edx, 16
    call    read_small_file
    lea     r8, [rel path_bat0_stat]
    test    rax, rax
    jg      .got_cap
    lea     rdi, [rel path_bat1_cap]
    lea     rsi, [rel file_buf]
    mov     edx, 16
    call    read_small_file
    lea     r8, [rel path_bat1_stat]
    test    rax, rax
    jle     .done
.got_cap:
    mov     qword [rel have_battery], 1
    lea     rsi, [rel file_buf]
    mov     byte [rsi + rax], 0
    call    parse_u64
    mov     [rel bat_pct], rax

    ; Status string
    mov     byte [rel bat_status_buf], 0
    mov     rdi, r8
    lea     rsi, [rel bat_status_buf]
    mov     edx, 31
    call    read_small_file
    test    rax, rax
    jle     .check_ac
    lea     rdi, [rel bat_status_buf]
    add     rdi, rax
    call    trim_tail_ptr

.check_ac:
    mov     qword [rel ac_online], 0
    lea     rdi, [rel path_adp1_online]
    lea     rsi, [rel file_buf]
    mov     edx, 8
    call    read_small_file
    test    rax, rax
    jle     .fmt_bat
    cmp     byte [rel file_buf], '1'
    jne     .fmt_bat
    mov     qword [rel ac_online], 1

.fmt_bat:
    lea     rdi, [rel bat_str_buf]
    mov     rax, [rel bat_pct]
    call    fmt_u64
    mov     word [rdi], "% "
    add     rdi, 2
    mov     byte [rdi], '['
    inc     rdi
    cmp     qword [rel ac_online], 1
    jne     .bat_st
    lea     rsi, [rel str_ac_conn]
    mov     ecx, 20
    call    strcpy_lim
.bat_st:
    lea     rsi, [rel bat_status_buf]
    cmp     byte [rsi], 0
    jne     .bat_cp_st
    lea     rsi, [rel str_unknown]
.bat_cp_st:
    mov     ecx, 31
    call    strcpy_lim
    mov     word [rdi], 0x005d               ; "]\0"
.done:
    ret

; ===========================================================================
; Frame Renderer
; ===========================================================================

render_frame:
    lea     rax, [rel out_buf]
    mov     [rel out_ptr], rax

    ; Build "user@host" and "--------" separator
    lea     rdi, [rel hdr_buf]
    lea     rsi, [rel user_buf]
    mov     ecx, 63
    call    strcpy_lim
    mov     byte [rdi], '@'
    inc     rdi
    lea     rsi, [rel uts_buf + 65]          ; nodename
    mov     ecx, 64
    call    strcpy_lim
    lea     rsi, [rel hdr_buf]
    sub     rdi, rsi                         ; header length
    lea     rbx, [rel dash_buf]
    xor     ecx, ecx
.dash_fill:
    cmp     rcx, rdi
    jae     .dash_end
    mov     byte [rbx + rcx], '-'
    inc     rcx
    jmp     .dash_fill
.dash_end:
    mov     byte [rbx + rcx], 0

    ; Row 0: user@host (special: no key)
    lea     rsi, [rel hdr_buf]
    call    emit_val_bold_cyan
    call    emit_newline

    ; Row 1: -----
    lea     rsi, [rel dash_buf]
    call    emit_cstr
    call    emit_newline

    ; Info rows
    lea     rdi, [rel lbl_os]
    lea     rsi, [rel os_buf]
    call    emit_kv_row

    lea     rdi, [rel lbl_host]
    lea     rsi, [rel host_buf]
    call    emit_kv_row

    ; Kernel: build "<sysname> <release>" in line_buf
    lea     rdi, [rel line_buf]
    lea     rsi, [rel uts_buf]
    mov     ecx, 32
    call    strcpy_lim
    mov     byte [rdi], ' '
    inc     rdi
    lea     rsi, [rel uts_buf + 130]
    mov     ecx, 64
    call    strcpy_lim
    lea     rdi, [rel lbl_kernel]
    lea     rsi, [rel line_buf]
    call    emit_kv_row

    lea     rdi, [rel lbl_uptime]
    lea     rsi, [rel uptime_buf]
    call    emit_kv_row

    ; Packages: "<N> (pacman)"
    lea     rdi, [rel line_buf]
    mov     rax, [rel pkg_count]
    call    fmt_u64
    lea     rsi, [rel str_pacman_sfx]
    mov     ecx, 16
    call    strcpy_lim
    lea     rdi, [rel lbl_packages]
    lea     rsi, [rel line_buf]
    call    emit_kv_row

    lea     rdi, [rel lbl_shell]
    lea     rsi, [rel shell_buf]
    call    emit_kv_row

    cmp     byte [rel display_buf], 0
    je      .skip_disp
    lea     rdi, [rel lbl_display]
    lea     rsi, [rel display_buf]
    call    emit_kv_row
.skip_disp:

    lea     rdi, [rel lbl_wm]
    lea     rsi, [rel wm_buf]
    call    emit_kv_row

    lea     rdi, [rel lbl_terminal]
    lea     rsi, [rel term_buf]
    call    emit_kv_row

    ; CPU: "<name> (<threads>) @ <X.YY GHz>[ [AVX-512]]"
    lea     rdi, [rel line_buf]
    lea     rsi, [rel cpu_name_buf]
    mov     ecx, 80
    call    strcpy_lim
    mov     word [rdi], " ("
    add     rdi, 2
    mov     rax, [rel cpu_threads]
    call    fmt_u64
    mov     byte [rdi], ')'
    inc     rdi
    mov     rax, [rel cpu_max_khz]
    test    rax, rax
    jz      .cpu_avx_tag
    mov     dword [rdi], " @  "
    add     rdi, 3
    add     rax, 5000                        ; round kHz to 0.01 GHz
    xor     edx, edx
    mov     rcx, 10000
    div     rcx                              ; rax = GHz * 100
    call    fmt_fixed_2dec
    lea     rsi, [rel str_ghz_sfx]
    mov     ecx, 8
    call    strcpy_lim
.cpu_avx_tag:
    cmp     qword [rel has_avx512], 1
    jne     .cpu_emit
    lea     rsi, [rel str_avx512_sfx]
    mov     ecx, 16
    call    strcpy_lim
.cpu_emit:
    mov     byte [rdi], 0
    lea     rdi, [rel lbl_cpu]
    lea     rsi, [rel line_buf]
    call    emit_kv_row

    lea     rdi, [rel lbl_gpu]
    lea     rsi, [rel gpu_final_buf]
    call    emit_kv_row

    lea     rdi, [rel lbl_memory]
    lea     rsi, [rel mem_str_buf]
    call    emit_kv_row

    cmp     qword [rel swap_total_kb], 0
    je      .skip_swap
    lea     rdi, [rel lbl_swap]
    lea     rsi, [rel swap_str_buf]
    call    emit_kv_row
.skip_swap:

    lea     rdi, [rel lbl_disk_root]
    lea     rsi, [rel disk_root_buf]
    call    emit_kv_row

    cmp     qword [rel have_games_disk], 1
    jne     .skip_games
    lea     rdi, [rel lbl_disk_games]
    lea     rsi, [rel disk_games_buf]
    call    emit_kv_row
.skip_games:

    cmp     qword [rel ip_found], 1
    jne     .skip_ip
    lea     rdi, [rel lbl_ip]
    lea     rsi, [rel ip_str_buf]
    call    emit_kv_row
.skip_ip:

    cmp     qword [rel have_battery], 1
    jne     .skip_bat
    lea     rdi, [rel lbl_battery]
    lea     rsi, [rel bat_str_buf]
    call    emit_kv_row
.skip_bat:

    mov     rsi, [rel env_lang]
    test    rsi, rsi
    jz      .skip_lang
    cmp     byte [rsi], 0
    je      .skip_lang
    lea     rdi, [rel lbl_locale]
    call    emit_kv_row
.skip_lang:

    ; Color palette bars on TTY
    cmp     qword [rel use_color], 1
    jne     .end_frame
    call    emit_newline
    lea     rsi, [rel palette_ansi_1]
    call    emit_cstr
    call    emit_newline
    lea     rsi, [rel palette_ansi_2]
    call    emit_cstr
    call    emit_newline

.end_frame:
    ret

; emit_kv_row(rdi=key, rsi=val)
emit_kv_row:
    push    rsi
    cmp     qword [rel use_color], 1
    jne     .key_plain
    push    rdi
    lea     rsi, [rel ansi_bold_cyan]
    call    emit_cstr
    pop     rdi
.key_plain:
    mov     rsi, rdi
    call    emit_cstr
    cmp     qword [rel use_color], 1
    jne     .val_plain
    lea     rsi, [rel ansi_reset]
    call    emit_cstr
.val_plain:
    pop     rsi
    call    emit_cstr
    call    emit_newline
    ret

emit_val_bold_cyan:
    cmp     qword [rel use_color], 1
    jne     .plain
    push    rsi
    lea     rsi, [rel ansi_bold_cyan]
    call    emit_cstr
    pop     rsi
    call    emit_cstr
    lea     rsi, [rel ansi_reset]
    call    emit_cstr
    ret
.plain:
    call    emit_cstr
    ret

emit_cstr:
    mov     rdi, [rel out_ptr]
.loop:
    mov     al, [rsi]
    test    al, al
    jz      .done
    mov     [rdi], al
    inc     rsi
    inc     rdi
    jmp     .loop
.done:
    mov     [rel out_ptr], rdi
    ret

emit_newline:
    mov     rdi, [rel out_ptr]
    mov     byte [rdi], 10
    inc     rdi
    mov     [rel out_ptr], rdi
    ret

; ===========================================================================
; Formatting & Parsing Helpers
; ===========================================================================

format_uptime:
    mov     rax, [rel sysinfo_buf]           ; uptime seconds
    xor     edx, edx
    mov     rcx, 86400
    div     rcx
    mov     r8, rax                          ; days
    mov     rax, rdx
    xor     edx, edx
    mov     rcx, 3600
    div     rcx
    mov     r9, rax                          ; hours
    mov     rax, rdx
    xor     edx, edx
    mov     rcx, 60
    div     rcx
    mov     r10, rax                         ; mins

    lea     rdi, [rel uptime_buf]
    xor     r11d, r11d                       ; emitted_any flag

    test    r8, r8
    jz      .chk_hours
    mov     rax, r8
    call    fmt_u64
    lea     rsi, [rel str_day]
    cmp     r8, 1
    je      .d_lbl
    lea     rsi, [rel str_days]
.d_lbl:
    mov     ecx, 8
    call    strcpy_lim
    mov     r11d, 1

.chk_hours:
    test    r9, r9
    jz      .chk_mins
    test    r11d, r11d
    jz      .no_c1
    mov     word [rdi], ", "
    add     rdi, 2
.no_c1:
    mov     rax, r9
    call    fmt_u64
    lea     rsi, [rel str_hour]
    cmp     r9, 1
    je      .h_lbl
    lea     rsi, [rel str_hours]
.h_lbl:
    mov     ecx, 8
    call    strcpy_lim
    mov     r11d, 1

.chk_mins:
    test    r10, r10
    jnz     .emit_mins
    test    r11d, r11d
    jnz     .done
    lea     rsi, [rel str_zero_mins]
    mov     ecx, 8
    call    strcpy_lim
    ret
.emit_mins:
    test    r11d, r11d
    jz      .no_c2
    mov     word [rdi], ", "
    add     rdi, 2
.no_c2:
    mov     rax, r10
    call    fmt_u64
    lea     rsi, [rel str_min]
    cmp     r10, 1
    je      .m_lbl
    lea     rsi, [rel str_mins]
.m_lbl:
    mov     ecx, 8
    call    strcpy_lim
.done:
    mov     byte [rdi], 0
    ret

; format_kib_usage_line(rax=used_kib, rsi=total_kib, rdi=dst) -> converts KiB to bytes and delegates
format_kib_usage_line:
    shl     rax, 10
    shl     rsi, 10
    jmp     format_bytes_usage

; format_mem_or_disk_pct added right inside format_kib_usage_line: wait let's include percent cleanly!
; format_bytes_usage(rax=used_bytes, rsi=total_bytes, rdi=dst) -> "<used> GiB / <total> GiB (<pct>%)"
format_bytes_usage:
    push    rax
    push    rsi
    imul    rax, rax, 100
    add     rax, 536870912
    shr     rax, 30
    call    fmt_fixed_2dec
    lea     rsi, [rel str_gib]
    mov     ecx, 8
    call    strcpy_lim
    lea     rsi, [rel str_slash_sep]
    mov     ecx, 8
    call    strcpy_lim

    mov     rax, [rsp]                       ; total_bytes
    imul    rax, rax, 100
    add     rax, 536870912
    shr     rax, 30
    call    fmt_fixed_2dec
    lea     rsi, [rel str_gib]
    mov     ecx, 8
    call    strcpy_lim

    pop     rcx                              ; total_bytes
    pop     rax                              ; used_bytes
    test    rcx, rcx
    jz      .end_b
    mov     word [rdi], " ("
    add     rdi, 2
    imul    rax, rax, 100
    mov     rdx, rcx
    shr     rdx, 1
    add     rax, rdx
    xor     edx, edx
    div     rcx
    call    fmt_u64
    mov     word [rdi], "%)"
    add     rdi, 2
.end_b:
    mov     byte [rdi], 0
    ret

; format_statfs_line(rsi=&statfs, rdi=dst) -> "<used> GiB / <total> GiB (<pct>%) - <fstype>"
format_statfs_line:
    mov     r8, [rsi + 72]                   ; f_frsize
    test    r8, r8
    jnz     .has_bsz
    mov     r8, [rsi + 8]                    ; f_bsize
.has_bsz:
    mov     rcx, [rsi + 16]                  ; f_blocks
    mov     rax, rcx
    sub     rax, [rsi + 24]                  ; f_blocks - f_bfree
    jnc     .pos_blks
    xor     eax, eax
.pos_blks:
    imul    rax, r8                          ; used_bytes
    imul    rcx, r8                          ; total_bytes
    push    qword [rsi]                      ; save f_type
    mov     rsi, rcx
    call    format_bytes_usage
    pop     rdx                              ; f_type

    mov     byte [rdi], ' '
    mov     byte [rdi + 1], '-'
    mov     byte [rdi + 2], ' '
    add     rdi, 3

    mov     eax, 0x9123683e
    cmp     rdx, rax
    lea     rsi, [rel str_fs_btrfs]
    je      .fs_cp
    cmp     rdx, 0xef53
    lea     rsi, [rel str_fs_ext4]
    je      .fs_cp
    cmp     rdx, 0x58465342
    lea     rsi, [rel str_fs_xfs]
    je      .fs_cp
    cmp     rdx, 0x01021994
    lea     rsi, [rel str_fs_tmpfs]
    je      .fs_cp
    mov     eax, 0xf2f52010
    cmp     rdx, rax
    lea     rsi, [rel str_fs_f2fs]
    je      .fs_cp
    cmp     rdx, 0x4d44
    lea     rsi, [rel str_fs_vfat]
    je      .fs_cp
    lea     rsi, [rel str_fs_other]
.fs_cp:
    mov     ecx, 16
    call    strcpy_lim
    ret

; fmt_fixed_2dec(rax = value*100, rdi = dst) -> advances rdi
fmt_fixed_2dec:
    xor     edx, edx
    mov     rcx, 100
    div     rcx                              ; rax = whole, rdx = frac (0..99)
    push    rdx
    call    fmt_u64
    mov     byte [rdi], '.'
    inc     rdi
    pop     rax
    xor     edx, edx
    mov     ecx, 10
    div     rcx                              ; al = tens, dl = ones
    add     al, '0'
    add     dl, '0'
    mov     [rdi], al
    mov     [rdi + 1], dl
    add     rdi, 2
    mov     byte [rdi], 0
    ret

; fmt_u64(rax = u64, rdi = dst) -> advances rdi; clobbers ONLY rax, rcx, rdx
fmt_u64:
    push    r10
    mov     r10d, 10
    xor     ecx, ecx
.div_lp:
    xor     edx, edx
    div     r10
    add     dl, '0'
    push    rdx
    inc     ecx
    test    rax, rax
    jnz     .div_lp
.pop_lp:
    pop     rax
    mov     [rdi], al
    inc     rdi
    dec     ecx
    jnz     .pop_lp
    pop     r10
    mov     byte [rdi], 0
    ret

; read_small_file(rdi=path, rsi=buf, edx=max_bytes) -> rax = bytes read or <=0
; Note: x86-64 syscall clobbers rcx and r11, so keep fd/total/buf/cap in callee-saved regs + stack.
read_small_file:
    push    rbx
    push    r12
    push    rsi
    push    rdx
    mov     eax, SYS_openat
    mov     rsi, rdi
    mov     edi, AT_FDCWD
    mov     edx, O_RDONLY
    xor     r10d, r10d
    syscall
    pop     rcx                              ; max_bytes
    pop     rsi                              ; buf
    test    rax, rax
    js      .open_fail
    mov     ebx, eax                         ; fd
    xor     r12d, r12d                       ; total read

.rd_lp:
    mov     rdx, rcx
    sub     rdx, r12
    jle     .rd_close
    mov     eax, SYS_read
    mov     edi, ebx
    push    rsi
    push    rcx
    add     rsi, r12
    syscall
    pop     rcx
    pop     rsi
    cmp     rax, -4                          ; EINTR
    je      .rd_lp
    test    rax, rax
    jle     .rd_close
    add     r12, rax
    jmp     .rd_lp

.rd_close:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    mov     rax, r12
    pop     r12
    pop     rbx
    ret

.open_fail:
    pop     r12
    pop     rbx
    ret

; parse_u64_skip_ws(rsi=str) -> rax, advances rsi
parse_u64_skip_ws:
    mov     al, [rsi]
    cmp     al, ' '
    je      .ws
    cmp     al, 9
    je      .ws
    jmp     parse_u64
.ws:
    inc     rsi
    jmp     parse_u64_skip_ws

parse_u64:
    xor     eax, eax
.lp:
    movzx   ecx, byte [rsi]
    sub     cl, '0'
    cmp     cl, 9
    ja      .done
    imul    rax, rax, 10
    movzx   ecx, cl
    add     rax, rcx
    inc     rsi
    jmp     .lp
.done:
    ret

; match_env(rdi=env_entry, rsi=prefix) -> rax = ptr after '=' or 0
match_env:
    xor     ecx, ecx
.lp:
    mov     dl, [rsi + rcx]
    test    dl, dl
    jz      .matched
    cmp     byte [rdi + rcx], dl
    jne     .no
    inc     rcx
    jmp     .lp
.matched:
    lea     rax, [rdi + rcx]
    ret
.no:
    xor     eax, eax
    ret

; starts_with_cstr(rdi=str, rsi=prefix) -> eax = 1 or 0
starts_with_cstr:
    xor     ecx, ecx
.lp:
    mov     dl, [rsi + rcx]
    test    dl, dl
    jz      .yes
    cmp     byte [rdi + rcx], dl
    jne     .no
    inc     rcx
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

streq:
    xor     ecx, ecx
.lp:
    mov     al, [rdi + rcx]
    cmp     al, [rsi + rcx]
    jne     .no
    test    al, al
    jz      .yes
    inc     rcx
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

strcpy_lim:
    test    ecx, ecx
    jz      .done
.lp:
    mov     al, [rsi]
    test    al, al
    jz      .done
    mov     [rdi], al
    inc     rsi
    inc     rdi
    dec     ecx
    jnz     .lp
.done:
    mov     byte [rdi], 0
    ret

path_basename:
    mov     rax, rsi
.lp:
    mov     dl, [rsi]
    test    dl, dl
    jz      .done
    cmp     dl, '/'
    jne     .nxt
    lea     rax, [rsi + 1]
.nxt:
    inc     rsi
    jmp     .lp
.done:
    mov     rsi, rax
    ret

; trim_tail_ptr(rdi = end ptr) -> strips trailing <= ' ' backward, NUL terminates at rdi
trim_tail_ptr:
.lp:
    mov     al, [rdi - 1]
    cmp     al, 10
    je      .dec
    cmp     al, 13
    je      .dec
    cmp     al, ' '
    je      .dec
    cmp     al, 9
    je      .dec
    mov     byte [rdi], 0
    ret
.dec:
    dec     rdi
    jmp     .lp
