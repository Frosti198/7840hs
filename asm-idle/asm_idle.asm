; asm_idle.asm — Zero-libc x86-64 NASM Wayland ext-idle-notify-v1 daemon
; Connects directly to Wayland socket ($XDG_RUNTIME_DIR/$WAYLAND_DISPLAY),
; binds wl_seat + ext_idle_notifier_v1, sleeps in poll() with 0.0 CTX/s.
; Reloads ~/.config/asm-idle.conf live on SIGHUP.
; Usage: asm-idle [--dry-run <sec>]

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_poll        7
%define SYS_rt_sigprocmask 14
%define SYS_getpid      39
%define SYS_socket      41
%define SYS_connect     42
%define SYS_fork        57
%define SYS_execve      59
%define SYS_exit        60
%define SYS_wait4       61
%define SYS_openat      257
%define SYS_signalfd4   289

%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_WRONLY_CREAT_TRUNC 0x241
%define AF_UNIX         1
%define SOCK_STREAM     1
%define POLLIN          1
%define SIG_BLOCK       0
%define SIGHUP          1
%define SIGCHLD         17
%define SFD_NONBLOCK    0x800
%define SFD_CLOEXEC     0x80000
%define WNOHANG         1

section .rodata
    env_xdg:        db "XDG_RUNTIME_DIR=", 0
    env_wl:         db "WAYLAND_DISPLAY=", 0
    env_home:       db "HOME=", 0
    def_xdg:        db "/run/user/1000", 0
    def_wl:         db "wayland-1", 0
    pid_suffix:     db "/asm-idle.pid", 0
    cfg_suffix:     db "/.config/asm-idle.conf", 0
    lock_suffix:    db "/.local/bin/noctalia-msg", 0
    p_bat0:         db "/sys/class/power_supply/BAT0/status", 0

    str_wl_seat:    db "wl_seat", 0
    str_idle_mgr:   db "ext_idle_notifier_v1", 0
    arg_dryrun:     db "--dry-run", 0

    k_enabled:      db "enabled=", 0
    k_bat_only:     db "battery_only=", 0
    k_screen:       db "screen_off_sec=", 0
    k_lock:         db "lock_sec=", 0
    k_suspend:      db "suspend_sec=", 0

    ; Exec commands
    cmd_niri:       db "/usr/bin/niri", 0
    a_niri:         db "niri", 0
    a_msg:          db "msg", 0
    a_action:       db "action", 0
    a_poff:         db "power-off-monitors", 0

    a_nmsg:         db "noctalia-msg", 0
    a_session:      db "session", 0
    a_lock:         db "lock", 0

    cmd_sysctl:     db "/usr/bin/systemctl", 0
    a_sysctl:       db "systemctl", 0
    a_suspend:      db "suspend", 0

    msg_dry_fired:  db "IDLE_FIRED", 10
    msg_dry_len     equ $ - msg_dry_fired
    msg_no_wl:      db "asm-idle: wayland connect failed", 10
    msg_no_wl_len   equ $ - msg_no_wl
    msg_no_ext:     db "asm-idle: ext_idle_notifier_v1 not advertised", 10
    msg_no_ext_len  equ $ - msg_no_ext

section .data
    cfg_enabled:    dd 1
    cfg_bat_only:   dd 1
    cfg_screen_sec: dd 300
    cfg_lock_sec:   dd 600
    cfg_susp_sec:   dd 900
    next_wl_id:     dd 6

    dry_run_sec:    dd 0
    id_screen:      dd 0
    id_lock:        dd 0
    id_suspend:     dd 0
    id_dry:         dd 0
    seat_name:      dd 0
    idle_name:      dd 0
    sync_done:      dd 0

    argv_niri:      dq a_niri, a_msg, a_action, a_poff, 0
    argv_lock:      dq a_nmsg, a_session, a_lock, 0
    argv_susp:      dq a_sysctl, a_suspend, 0

section .bss
    saved_envp:     resq 1
    wl_fd:          resd 1
    sig_fd:         resd 1
    sockaddr_un:    resb 110
    path_buf:       resb 512
    lock_cmd_path:  resb 512
    cfg_buf:        resb 2048
    tx_buf:         resb 256
    rx_buf:         resb 16384
    rx_len:         resd 1
    sig_mask:       resq 1
    sig_info:       resb 128
    pollfds:        resb 16      ; 2 x struct pollfd (8 bytes each)

section .text
global _start

; getenv_prefix(rdi = "KEY=") -> rax = ptr to value or 0
getenv_prefix:
    mov     r8, [saved_envp]
.ge_loop:
    mov     rsi, [r8]
    test    rsi, rsi
    jz      .ge_none
    mov     rcx, rdi
.ge_cmp:
    mov     al, [rcx]
    test    al, al
    jz      .ge_found
    cmp     al, [rsi]
    jne     .ge_next
    inc     rcx
    inc     rsi
    jmp     .ge_cmp
.ge_found:
    mov     rax, rsi
    ret
.ge_next:
    add     r8, 8
    jmp     .ge_loop
.ge_none:
    xor     eax, eax
    ret

; stpcpy(rdi = dst, rsi = src) -> rdi = ptr to null terminator
my_stpcpy:
.sc_loop:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .sc_done
    inc     rsi
    inc     rdi
    jmp     .sc_loop
.sc_done:
    ret

; streq(rdi = a, rsi = b) -> eax = 1 if equal else 0
streq:
.sq_loop:
    mov     al, [rdi]
    cmp     al, [rsi]
    jne     .sq_no
    test    al, al
    jz      .sq_yes
    inc     rdi
    inc     rsi
    jmp     .sq_loop
.sq_yes:
    mov     eax, 1
    ret
.sq_no:
    xor     eax, eax
    ret

; parse_u32(rsi = ptr) -> eax = value
parse_u32:
    xor     eax, eax
.pu_loop:
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .pu_done
    imul    eax, eax, 10
    add     eax, ecx
    inc     rsi
    jmp     .pu_loop
.pu_done:
    ret

; write_all(edi = fd, rsi = buf, edx = len)
write_all:
    mov     r12d, edi
    mov     r13, rsi
    mov     r14d, edx
.wa_loop:
    test    r14d, r14d
    jle     .wa_done
    mov     eax, SYS_write
    mov     edi, r12d
    mov     rsi, r13
    mov     edx, r14d
    syscall
    test    rax, rax
    jle     .wa_done
    add     r13, rax
    sub     r14d, eax
    jmp     .wa_loop
.wa_done:
    ret

; write_pid_file()
write_pid_file:
    lea     rdi, [env_xdg]
    call    getenv_prefix
    test    rax, rax
    jnz     .wp_got_xdg
    lea     rax, [def_xdg]
.wp_got_xdg:
    lea     rdi, [path_buf]
    mov     rsi, rax
    call    my_stpcpy
    lea     rsi, [pid_suffix]
    call    my_stpcpy

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_buf]
    mov     edx, O_WRONLY_CREAT_TRUNC
    mov     r10d, 0644o
    syscall
    test    rax, rax
    js      .wp_ret
    mov     r12, rax

    mov     eax, SYS_getpid
    syscall
    ; format decimal pid into tx_buf backwards
    lea     rdi, [tx_buf + 31]
    mov     byte [rdi], 10
    mov     rcx, rdi
.wp_div:
    xor     edx, edx
    mov     r8d, 10
    div     r8d
    add     dl, '0'
    dec     rcx
    mov     [rcx], dl
    test    eax, eax
    jnz     .wp_div

    mov     edx, 32
    lea     rax, [tx_buf]
    sub     rcx, rax
    sub     edx, ecx
    add     rcx, rax
    mov     edi, r12d
    mov     rsi, rcx
    call    write_all

    mov     eax, SYS_close
    mov     edi, r12d
    syscall
.wp_ret:
    ret

; load_config(): reads $HOME/.config/asm-idle.conf
load_config:
    ; defaults
    mov     dword [cfg_enabled], 1
    mov     dword [cfg_bat_only], 1
    mov     dword [cfg_screen_sec], 300
    mov     dword [cfg_lock_sec], 600
    mov     dword [cfg_susp_sec], 900

    lea     rdi, [env_home]
    call    getenv_prefix
    test    rax, rax
    jz      .lc_ret
    lea     rdi, [path_buf]
    mov     rsi, rax
    call    my_stpcpy
    lea     rsi, [cfg_suffix]
    call    my_stpcpy

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_buf]
    xor     edx, edx
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .lc_ret
    mov     r12, rax

    mov     eax, SYS_read
    mov     edi, r12d
    lea     rsi, [cfg_buf]
    mov     edx, 2047
    syscall
    mov     r13, rax
    mov     eax, SYS_close
    mov     edi, r12d
    syscall
    test    r13, r13
    jle     .lc_ret
    mov     byte [cfg_buf + r13], 0

    lea     rbx, [cfg_buf]
    lea     r14, [cfg_buf + r13]
.lc_line:
    cmp     rbx, r14
    jae     .lc_ret
    ; skip leading spaces
.lc_ws:
    cmp     rbx, r14
    jae     .lc_ret
    mov     al, [rbx]
    cmp     al, ' '
    je      .lc_ws_inc
    cmp     al, 9
    je      .lc_ws_inc
    jmp     .lc_match
.lc_ws_inc:
    inc     rbx
    jmp     .lc_ws
.lc_match:
    ; try each key
    lea     rdi, [k_enabled]
    call    .match_key
    test    rax, rax
    jz      .lc_k2
    mov     rsi, rax
    call    parse_u32
    mov     [cfg_enabled], eax
    jmp     .lc_next
.lc_k2:
    lea     rdi, [k_bat_only]
    call    .match_key
    test    rax, rax
    jz      .lc_k3
    mov     rsi, rax
    call    parse_u32
    mov     [cfg_bat_only], eax
    jmp     .lc_next
.lc_k3:
    lea     rdi, [k_screen]
    call    .match_key
    test    rax, rax
    jz      .lc_k4
    mov     rsi, rax
    call    parse_u32
    mov     [cfg_screen_sec], eax
    jmp     .lc_next
.lc_k4:
    lea     rdi, [k_lock]
    call    .match_key
    test    rax, rax
    jz      .lc_k5
    mov     rsi, rax
    call    parse_u32
    mov     [cfg_lock_sec], eax
    jmp     .lc_next
.lc_k5:
    lea     rdi, [k_suspend]
    call    .match_key
    test    rax, rax
    jz      .lc_next
    mov     rsi, rax
    call    parse_u32
    mov     [cfg_susp_sec], eax
.lc_next:
    cmp     rbx, r14
    jae     .lc_ret
    mov     al, [rbx]
    inc     rbx
    cmp     al, 10
    jne     .lc_next
    jmp     .lc_line
.lc_ret:
    ret

; helper: match prefix rdi at rbx -> rax = ptr after '=' or 0
.match_key:
    mov     rsi, rbx
.mk_loop:
    mov     al, [rdi]
    test    al, al
    jz      .mk_ok
    cmp     rsi, r14
    jae     .mk_no
    cmp     al, [rsi]
    jne     .mk_no
    inc     rdi
    inc     rsi
    jmp     .mk_loop
.mk_ok:
    mov     rax, rsi
    ret
.mk_no:
    xor     eax, eax
    ret

; is_on_battery() -> eax = 1 if Discharging, 0 otherwise
is_on_battery:
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [p_bat0]
    xor     edx, edx
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .ib_yes             ; if no BAT0 file, assume ok
    mov     r12, rax
    mov     eax, SYS_read
    mov     edi, r12d
    lea     rsi, [tx_buf]
    mov     edx, 16
    syscall
    mov     r13, rax
    mov     eax, SYS_close
    mov     edi, r12d
    syscall
    test    r13, r13
    jle     .ib_no
    cmp     byte [tx_buf], 'D'  ; "Discharging"
    je      .ib_yes
.ib_no:
    xor     eax, eax
    ret
.ib_yes:
    mov     eax, 1
    ret

; spawn_cmd(rdi = path, rsi = argv)
spawn_cmd:
    push    rdi
    push    rsi
    mov     eax, SYS_fork
    syscall
    test    rax, rax
    jnz     .sp_parent
    ; child
    pop     rsi
    pop     rdi
    mov     rdx, [saved_envp]
    mov     eax, SYS_execve
    syscall
    mov     edi, 127
    mov     eax, SYS_exit
    syscall
.sp_parent:
    add     rsp, 16
    ret

; wl_destroy_obj(edi = obj_id) — opcode 0, size 8
wl_destroy_obj:
    test    edi, edi
    jz      .wd_ret
    mov     [tx_buf], edi
    mov     dword [tx_buf + 4], (8 << 16) | 0
    mov     edi, [wl_fd]
    lea     rsi, [tx_buf]
    mov     edx, 8
    call    write_all
.wd_ret:
    ret

; wl_register_idle(edi = timeout_sec) -> eax = new_id (or 0 if timeout_sec == 0)
wl_register_idle:
    test    edi, edi
    jz      .wr_zero
    imul    ecx, edi, 1000      ; timeout_ms
    mov     eax, [next_wl_id]
    inc     dword [next_wl_id]
    ; ext_idle_notifier_v1(id=5).get_idle_notification(opcode=1, new_id, timeout_ms, seat=4)
    ; size = 20 bytes
    mov     dword [tx_buf + 0], 5
    mov     dword [tx_buf + 4], (20 << 16) | 1
    mov     [tx_buf + 8], eax
    mov     [tx_buf + 12], ecx
    mov     dword [tx_buf + 16], 4
    push    rax
    mov     edi, [wl_fd]
    lea     rsi, [tx_buf]
    mov     edx, 20
    call    write_all
    pop     rax
    ret
.wr_zero:
    xor     eax, eax
    ret

; apply_timers(): destroys existing idle notifications & registers new ones from config
apply_timers:
    mov     edi, [id_screen]
    call    wl_destroy_obj
    mov     dword [id_screen], 0
    mov     edi, [id_lock]
    call    wl_destroy_obj
    mov     dword [id_lock], 0
    mov     edi, [id_suspend]
    call    wl_destroy_obj
    mov     dword [id_suspend], 0

    cmp     dword [dry_run_sec], 0
    jle     .at_normal
    mov     edi, [dry_run_sec]
    call    wl_register_idle
    mov     [id_dry], eax
    ret

.at_normal:
    cmp     dword [cfg_enabled], 0
    je      .at_done
    mov     edi, [cfg_screen_sec]
    call    wl_register_idle
    mov     [id_screen], eax
    mov     edi, [cfg_lock_sec]
    call    wl_register_idle
    mov     [id_lock], eax
    mov     edi, [cfg_susp_sec]
    call    wl_register_idle
    mov     [id_suspend], eax
.at_done:
    ret

; wl_bind_global(edi = name, rsi = iface_str, edx = ver, ecx = new_id)
wl_bind_global:
    push    rbx
    ; compute strlen(rsi) + 1 (including null)
    mov     r8, rsi
    xor     r9d, r9d
.wb_len:
    cmp     byte [r8 + r9], 0
    je      .wb_len_done
    inc     r9d
    jmp     .wb_len
.wb_len_done:
    inc     r9d                 ; str_len incl NUL
    mov     r10d, r9d
    add     r10d, 3
    and     r10d, ~3            ; padded str bytes
    ; total size = 8 (hdr) + 4 (name) + 4 (str_len) + r10d + 4 (ver) + 4 (new_id) = 24 + r10d
    lea     ebx, [r10d + 24]
    mov     dword [tx_buf + 0], 2   ; wl_registry id=2
    mov     eax, ebx
    shl     eax, 16                 ; opcode 0 = bind
    mov     [tx_buf + 4], eax
    mov     [tx_buf + 8], edi       ; name
    mov     [tx_buf + 12], r9d      ; str_len
    ; zero pad tail
    mov     dword [tx_buf + 16 + r10 - 4], 0
    ; copy string
    xor     eax, eax
.wb_cp:
    cmp     eax, r9d
    jae     .wb_cp_done
    mov     r11b, [r8 + rax]
    mov     [tx_buf + 16 + rax], r11b
    inc     eax
    jmp     .wb_cp
.wb_cp_done:
    mov     [tx_buf + 16 + r10], edx        ; version
    mov     [tx_buf + 20 + r10], ecx        ; new_id
    mov     edi, [wl_fd]
    lea     rsi, [tx_buf]
    mov     edx, ebx
    call    write_all
    pop     rbx
    ret

; process_wl_messages(): parses buffered Wayland events in rx_buf[0..rx_len)
process_wl_messages:
    xor     ebx, ebx            ; offset
    mov     r15d, [rx_len]
.pm_loop:
    lea     eax, [ebx + 8]
    cmp     eax, r15d
    ja      .pm_shift
    mov     r12d, [rx_buf + rbx]        ; obj_id
    mov     r13d, [rx_buf + rbx + 4]    ; (size << 16) | opcode
    mov     r14d, r13d
    shr     r14d, 16                    ; msg size
    and     r13d, 0xFFFF                ; opcode
    cmp     r14d, 8
    jb      .pm_reset
    lea     eax, [ebx + r14d]
    cmp     eax, r15d
    ja      .pm_shift

    ; Dispatch:
    ; 1. wl_callback(id=3).done(opcode=0)
    cmp     r12d, 3
    jne     .pm_chk_reg
    cmp     r13d, 0
    jne     .pm_next
    mov     dword [sync_done], 1
    jmp     .pm_next

.pm_chk_reg:
    ; 2. wl_registry(id=2).global(opcode=0)
    cmp     r12d, 2
    jne     .pm_chk_idle
    cmp     r13d, 0
    jne     .pm_next
    ; payload: [rbx+8]=name, [rbx+12]=str_len, [rbx+16]=iface_str
    lea     rdi, [rx_buf + rbx + 16]
    lea     rsi, [str_wl_seat]
    call    streq
    test    eax, eax
    jz      .pm_chk_ext
    mov     eax, [rx_buf + rbx + 8]
    mov     [seat_name], eax
    jmp     .pm_next
.pm_chk_ext:
    lea     rdi, [rx_buf + rbx + 16]
    lea     rsi, [str_idle_mgr]
    call    streq
    test    eax, eax
    jz      .pm_next
    mov     eax, [rx_buf + rbx + 8]
    mov     [idle_name], eax
    jmp     .pm_next

.pm_chk_idle:
    ; 3. ext_idle_notification_v1.idled (opcode=0)
    cmp     r13d, 0
    jne     .pm_next
    ; Check dry-run
    mov     eax, [id_dry]
    test    eax, eax
    jz      .pm_chk_scr
    cmp     r12d, eax
    jne     .pm_chk_scr
    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [msg_dry_fired]
    mov     edx, msg_dry_len
    syscall
    xor     edi, edi
    mov     eax, SYS_exit
    syscall

.pm_chk_scr:
    mov     eax, [id_screen]
    test    eax, eax
    jz      .pm_chk_lck
    cmp     r12d, eax
    jne     .pm_chk_lck
    lea     rdi, [cmd_niri]
    lea     rsi, [argv_niri]
    call    spawn_cmd
    jmp     .pm_next

.pm_chk_lck:
    mov     eax, [id_lock]
    test    eax, eax
    jz      .pm_chk_sus
    cmp     r12d, eax
    jne     .pm_chk_sus
    lea     rdi, [lock_cmd_path]
    lea     rsi, [argv_lock]
    call    spawn_cmd
    jmp     .pm_next

.pm_chk_sus:
    mov     eax, [id_suspend]
    test    eax, eax
    jz      .pm_next
    cmp     r12d, eax
    jne     .pm_next
    cmp     dword [cfg_bat_only], 0
    je      .pm_do_susp
    call    is_on_battery
    test    eax, eax
    jz      .pm_next
.pm_do_susp:
    lea     rdi, [cmd_sysctl]
    lea     rsi, [argv_susp]
    call    spawn_cmd

.pm_next:
    add     ebx, r14d
    jmp     .pm_loop

.pm_reset:
    mov     dword [rx_len], 0
    ret

.pm_shift:
    ; move remaining bytes [ebx..r15d) to start of rx_buf
    mov     ecx, r15d
    sub     ecx, ebx
    mov     [rx_len], ecx
    test    ecx, ecx
    jz      .pm_ret
    test    ebx, ebx
    jz      .pm_ret
    xor     eax, eax
.pm_mv:
    cmp     eax, ecx
    jae     .pm_ret
    mov     dl, [rx_buf + rbx + rax]
    mov     [rx_buf + rax], dl
    inc     eax
    jmp     .pm_mv
.pm_ret:
    ret

_start:
    ; Stack: [rsp] = argc, [rsp+8] = argv[0], ..., NULL, envp[0]...
    mov     rbp, [rsp]          ; argc
    lea     rax, [rsp + 8 + rbp*8 + 8]
    mov     [saved_envp], rax

    ; Parse optional --dry-run <sec>
    cmp     rbp, 3
    jb      .args_done
    mov     rdi, [rsp + 16]     ; argv[1]
    lea     rsi, [arg_dryrun]
    call    streq
    test    eax, eax
    jz      .args_done
    mov     rsi, [rsp + 24]     ; argv[2]
    call    parse_u32
    mov     [dry_run_sec], eax
.args_done:

    ; Build $HOME/.local/bin/noctalia-msg
    lea     rdi, [env_home]
    call    getenv_prefix
    lea     rdi, [lock_cmd_path]
    test    rax, rax
    jz      .no_home_lock
    mov     rsi, rax
    call    my_stpcpy
.no_home_lock:
    lea     rsi, [lock_suffix]
    call    my_stpcpy

    ; Connect to Wayland socket
    lea     rdi, [env_xdg]
    call    getenv_prefix
    test    rax, rax
    jnz     .got_xdg
    lea     rax, [def_xdg]
.got_xdg:
    mov     word [sockaddr_un], AF_UNIX
    lea     rdi, [sockaddr_un + 2]
    mov     rsi, rax
    call    my_stpcpy
    mov     byte [rdi], '/'
    inc     rdi
    push    rdi
    lea     rdi, [env_wl]
    call    getenv_prefix
    test    rax, rax
    jnz     .got_wl
    lea     rax, [def_wl]
.got_wl:
    pop     rdi
    mov     rsi, rax
    call    my_stpcpy

    mov     eax, SYS_socket
    mov     edi, AF_UNIX
    mov     esi, SOCK_STREAM
    xor     edx, edx
    syscall
    test    rax, rax
    js      .err_wl
    mov     [wl_fd], eax

    mov     eax, SYS_connect
    mov     edi, [wl_fd]
    lea     rsi, [sockaddr_un]
    mov     edx, 110
    syscall
    test    rax, rax
    js      .err_wl

    ; Send wl_display.get_registry(id=2) + wl_display.sync(id=3)
    mov     dword [tx_buf + 0], 1
    mov     dword [tx_buf + 4], (12 << 16) | 1
    mov     dword [tx_buf + 8], 2
    mov     dword [tx_buf + 12], 1
    mov     dword [tx_buf + 16], (12 << 16) | 0
    mov     dword [tx_buf + 20], 3
    mov     edi, [wl_fd]
    lea     rsi, [tx_buf]
    mov     edx, 24
    call    write_all

    ; Read until sync_done == 1
.sync_loop:
    mov     ecx, [rx_len]
    mov     eax, SYS_read
    mov     edi, [wl_fd]
    lea     rsi, [rx_buf + rcx]
    mov     edx, 16384
    sub     edx, ecx
    syscall
    test    rax, rax
    jle     .err_wl
    add     [rx_len], eax
    call    process_wl_messages
    cmp     dword [sync_done], 0
    je      .sync_loop

    cmp     dword [seat_name], 0
    je      .err_ext
    cmp     dword [idle_name], 0
    je      .err_ext

    ; Bind wl_seat -> id=4, ext_idle_notifier_v1 -> id=5
    mov     edi, [seat_name]
    lea     rsi, [str_wl_seat]
    mov     edx, 1
    mov     ecx, 4
    call    wl_bind_global

    mov     edi, [idle_name]
    lea     rsi, [str_idle_mgr]
    mov     edx, 1
    mov     ecx, 5
    call    wl_bind_global

    ; Setup signalfd for SIGHUP + SIGCHLD
    mov     rax, (1 << (SIGHUP - 1)) | (1 << (SIGCHLD - 1))
    mov     [sig_mask], rax
    mov     eax, SYS_rt_sigprocmask
    mov     edi, SIG_BLOCK
    lea     rsi, [sig_mask]
    xor     edx, edx
    mov     r10d, 8
    syscall

    mov     eax, SYS_signalfd4
    mov     edi, -1
    lea     rsi, [sig_mask]
    mov     edx, 8
    mov     r10d, SFD_NONBLOCK | SFD_CLOEXEC
    syscall
    mov     [sig_fd], eax

    ; Write PID file (only in daemon mode) & load config & register timers
    cmp     dword [dry_run_sec], 0
    jg      .skip_pid
    call    write_pid_file
    call    load_config
.skip_pid:
    call    apply_timers

    ; Prepare pollfds: [0] = wl_fd, [1] = sig_fd
    mov     eax, [wl_fd]
    mov     [pollfds + 0], eax
    mov     word [pollfds + 4], POLLIN
    mov     eax, [sig_fd]
    mov     [pollfds + 8], eax
    mov     word [pollfds + 12], POLLIN

.main_loop:
    mov     eax, SYS_poll
    lea     rdi, [pollfds]
    mov     esi, 2
    mov     edx, -1             ; sleep forever with 0% CPU until Wayland or signal event
    syscall
    test    rax, rax
    js      .main_loop

    ; Check Wayland socket readable
    test    word [pollfds + 6], POLLIN
    jz      .chk_sig
    mov     ecx, [rx_len]
    mov     eax, SYS_read
    mov     edi, [wl_fd]
    lea     rsi, [rx_buf + rcx]
    mov     edx, 16384
    sub     edx, ecx
    syscall
    test    rax, rax
    jle     .exit_ok            ; compositor closed
    add     [rx_len], eax
    call    process_wl_messages

.chk_sig:
    test    word [pollfds + 14], POLLIN
    jz      .main_loop
.sig_drain:
    mov     eax, SYS_read
    mov     edi, [sig_fd]
    lea     rsi, [sig_info]
    mov     edx, 128
    syscall
    test    rax, rax
    jle     .main_loop
    mov     eax, [sig_info]     ; ssi_signo
    cmp     eax, SIGHUP
    jne     .sig_reap
    call    load_config
    call    apply_timers
    jmp     .sig_drain
.sig_reap:
    ; Reap any exited children (WNOHANG)
.reap_loop:
    mov     eax, SYS_wait4
    mov     rdi, -1
    xor     esi, esi
    mov     edx, WNOHANG
    xor     r10d, r10d
    syscall
    test    rax, rax
    jg      .reap_loop
    jmp     .sig_drain

.exit_ok:
    xor     edi, edi
    mov     eax, SYS_exit
    syscall

.err_wl:
    mov     eax, SYS_write
    mov     edi, 2
    lea     rsi, [msg_no_wl]
    mov     edx, msg_no_wl_len
    syscall
    mov     edi, 1
    mov     eax, SYS_exit
    syscall

.err_ext:
    mov     eax, SYS_write
    mov     edi, 2
    lea     rsi, [msg_no_ext]
    mov     edx, msg_no_ext_len
    syscall
    mov     edi, 2
    mov     eax, SYS_exit
    syscall
