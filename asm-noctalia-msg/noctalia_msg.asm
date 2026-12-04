; Pure x86-64 NASM Linux ELF64 Noctalia IPC client (zero libc, zero .so deps)
; Protocol verified against /usr/bin/noctalia v5.6.0:
;   Socket: $XDG_RUNTIME_DIR/noctalia-$WAYLAND_DISPLAY.sock
;   Wire:   <cwd>\x1e<cmd> [args...]   followed by shutdown(SHUT_WR)
;   Self-healing fallback: on any special command (-h/--help/notification-show),
;   connect/IO failure, or "error:" response -> execve("/usr/bin/noctalia", ["noctalia", "msg", ...], envp)

BITS 64
default rel

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_access      21
%define SYS_socket      41
%define SYS_connect     42
%define SYS_shutdown    48
%define SYS_execve      59
%define SYS_getcwd      79
%define SYS_getuid      102
%define SYS_getdents64  217
%define SYS_exit_group  231
%define SYS_openat      257

%define AF_UNIX         1
%define SOCK_STREAM     1
%define SHUT_WR         1
%define AT_FDCWD        -100
%define O_RDONLY_DIR    0x10000
%define EINTR           -4

%define SEND_BUF_CAP    8192
%define SEND_MAX_SAFE   7900
%define RESP_BUF_CAP    65536
%define DIRENT_BUF_CAP  4096
%define SUN_PATH_MAX    107

section .rodata
str_noctalia_bin: db "/usr/bin/noctalia", 0
str_msg:          db "msg", 0
str_xdg_pref:     db "XDG_RUNTIME_DIR="      ; 16 bytes
str_wl_pref:      db "WAYLAND_DISPLAY="      ; 16 bytes
str_run_user:     db "/run/user/", 0
str_tmp:          db "/tmp", 0
str_noct_dash:    db "noctalia-", 0          ; 9 bytes
str_dmenu_dash:   db "dmenu-", 0             ; 6 bytes
str_dot_sock:     db ".sock", 0              ; 5 bytes
str_notif_show:   db "notification-show", 0  ; 18 bytes incl NUL
str_dash_h:       db "-h", 0
str_dash_help:    db "--help", 0
str_exec_err:     db "error: cannot exec /usr/bin/noctalia", 10
str_exec_err_len equ $ - str_exec_err

section .bss
send_buf:         resb SEND_BUF_CAP
resp_buf:         resb RESP_BUF_CAP
dirent_buf:       resb DIRENT_BUF_CAP
uid_dir_buf:      resb 64
sockaddr_buf:     resb 112                   ; sa_family (2) + sun_path (108) + pad
send_len:         resq 1
resp_len:         resq 1
xdg_dir_ptr:      resq 1
wl_disp_ptr:      resq 1

section .text
global _start

_start:
    ; Persistent registers:
    ;   r12 = initial rsp (stack args base)
    ;   r13 = argc
    ;   r14 = envp
    mov     r12, rsp
    mov     r13, [r12]

    ; envp = (r13 == 0) ? (r12 + 16) : (r12 + 16 + r13 * 8)
    lea     r14, [r12 + 16]
    test    r13, r13
    jz      .have_envp
    lea     r14, [r14 + r13*8]
.have_envp:
    cmp     r13, 2
    jl      fallback_execve

    ; Delegate -h / --help anywhere, or argv[1] == "notification-show"
    mov     rdi, [r12 + 16]                  ; argv[1]
    lea     rsi, [rel str_notif_show]
    call    streq
    test    eax, eax
    jnz     fallback_execve

    mov     rbx, 1
.check_help_loop:
    mov     rdi, [r12 + rbx*8 + 8]           ; argv[rbx]
    lea     rsi, [rel str_dash_h]
    call    streq
    test    eax, eax
    jnz     fallback_execve

    mov     rdi, [r12 + rbx*8 + 8]
    lea     rsi, [rel str_dash_help]
    call    streq
    test    eax, eax
    jnz     fallback_execve

    inc     rbx
    cmp     rbx, r13
    jl      .check_help_loop

    ; Build IPC payload in send_buf: "<cwd>\x1e<argv[1]> [escaped argv[2..]]"
    mov     eax, SYS_getcwd
    lea     rdi, [rel send_buf]
    mov     esi, 4096
    syscall

    xor     r15d, r15d                       ; r15 = write cursor in send_buf
    cmp     rax, 2
    jl      .after_cwd
    cmp     byte [rel send_buf], '/'
    jne     .after_cwd
    mov     byte [abs send_buf + rax - 1], 0x1e
    mov     r15, rax

.after_cwd:
    ; Copy argv[1] verbatim
    mov     rsi, [r12 + 16]
.copy_cmd_loop:
    mov     al, [rsi]
    test    al, al
    jz      .copy_cmd_done
    cmp     r15, SEND_MAX_SAFE
    jae     fallback_execve
    mov     [abs send_buf + r15], al
    inc     rsi
    inc     r15
    jmp     .copy_cmd_loop
.copy_cmd_done:

    ; Append argv[2..argc-1] with space separator and quoting when needed
    mov     rbx, 2
.arg_loop:
    cmp     rbx, r13
    jge     .args_done
    cmp     r15, SEND_MAX_SAFE
    jae     fallback_execve
    mov     byte [abs send_buf + r15], ' '
    inc     r15

    mov     rsi, [r12 + rbx*8 + 8]           ; arg pointer
    call    needs_quoting
    test    eax, eax
    jnz     fallback_execve                  ; delegate whitespace/quotes/empty args for 100% wire parity

    mov     rsi, [r12 + rbx*8 + 8]
.copy_raw_loop:
    mov     al, [rsi]
    test    al, al
    jz      .next_arg
    cmp     r15, SEND_MAX_SAFE
    jae     fallback_execve
    mov     [abs send_buf + r15], al
    inc     rsi
    inc     r15
    jmp     .copy_raw_loop

.next_arg:
    inc     rbx
    jmp     .arg_loop

.args_done:
    mov     [rel send_len], r15

    ; Scan envp for XDG_RUNTIME_DIR= and WAYLAND_DISPLAY=
    xor     eax, eax
    mov     [rel xdg_dir_ptr], rax
    mov     [rel wl_disp_ptr], rax
    mov     rbx, r14
.env_loop:
    mov     rdi, [rbx]
    test    rdi, rdi
    jz      .env_done

    lea     rsi, [rel str_xdg_pref]
    mov     ecx, 16
    call    has_prefix
    test    eax, eax
    jz      .check_wl
    lea     rax, [rdi + 16]
    mov     [rel xdg_dir_ptr], rax
    jmp     .env_next

.check_wl:
    lea     rsi, [rel str_wl_pref]
    mov     ecx, 16
    call    has_prefix
    test    eax, eax
    jz      .env_next
    lea     rax, [rdi + 16]
    mov     [rel wl_disp_ptr], rax

.env_next:
    add     rbx, 8
    jmp     .env_loop

.env_done:
    ; Resolve XDG_RUNTIME_DIR fallback if unset/empty -> /run/user/<uid> if accessible else /tmp
    mov     rax, [rel xdg_dir_ptr]
    test    rax, rax
    jz      .resolve_uid_dir
    cmp     byte [rax], 0
    jne     .check_wayland_disp

.resolve_uid_dir:
    mov     eax, SYS_getuid
    syscall
    mov     r8, rax                          ; uid

    ; Copy "/run/user/" (10 bytes) into uid_dir_buf
    lea     rdi, [rel uid_dir_buf]
    lea     rsi, [rel str_run_user]
    mov     rcx, 10
    rep movsb

    ; Format uid in decimal onto temp stack buffer (up to 20 digits)
    sub     rsp, 32
    mov     rcx, rsp
    add     rcx, 31
    mov     rax, r8
    mov     r9d, 10
.uid_div_loop:
    xor     edx, edx
    div     r9
    add     dl, '0'
    mov     [rcx], dl
    dec     rcx
    test    rax, rax
    jnz     .uid_div_loop
    inc     rcx                              ; rcx points to first digit
.uid_copy_loop:
    lea     rdx, [rsp + 32]
    cmp     rcx, rdx
    jae     .uid_copy_done
    mov     al, [rcx]
    mov     [rdi], al
    inc     rcx
    inc     rdi
    jmp     .uid_copy_loop
.uid_copy_done:
    add     rsp, 32
    mov     byte [rdi], 0

    mov     eax, SYS_access
    lea     rdi, [rel uid_dir_buf]
    xor     esi, esi                         ; F_OK = 0
    syscall
    test    rax, rax
    jnz     .use_tmp_dir
    lea     rax, [rel uid_dir_buf]
    mov     [rel xdg_dir_ptr], rax
    jmp     .check_wayland_disp
.use_tmp_dir:
    lea     rax, [rel str_tmp]
    mov     [rel xdg_dir_ptr], rax

.check_wayland_disp:
    mov     rax, [rel wl_disp_ptr]
    test    rax, rax
    jz      .discover_socket_in_dir
    cmp     byte [rax], 0
    je      .discover_socket_in_dir

    ; Case A: Build <runtime_dir>/noctalia-<wayland_display>.sock and connect
    call    clear_sockaddr
    lea     rdi, [rel sockaddr_buf + 2]
    xor     ecx, ecx                         ; sun_path len
    mov     rsi, [rel xdg_dir_ptr]
    call    append_path_dir
    test    eax, eax
    js      fallback_execve

    lea     rsi, [rel str_noct_dash]
    call    append_cstr
    test    eax, eax
    js      fallback_execve

    mov     rsi, [rel wl_disp_ptr]
    call    append_cstr
    test    eax, eax
    js      fallback_execve

    lea     rsi, [rel str_dot_sock]
    call    append_cstr
    test    eax, eax
    js      fallback_execve

    mov     byte [rdi], 0
    call    try_connect_sockaddr
    test    eax, eax
    js      fallback_execve
    mov     ebx, eax                         ; rbx = connected sock_fd
    jmp     .send_and_recv

.discover_socket_in_dir:
    ; Case B: scan runtime_dir for noctalia-*.sock (excluding noctalia-dmenu-*)
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    mov     rsi, [rel xdg_dir_ptr]
    mov     edx, O_RDONLY_DIR
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      fallback_execve
    mov     ebp, eax                         ; ebp = dir_fd

.getdents_loop:
    mov     eax, SYS_getdents64
    mov     edi, ebp
    lea     rsi, [rel dirent_buf]
    mov     edx, DIRENT_BUF_CAP
    syscall
    cmp     rax, EINTR
    je      .getdents_loop
    test    rax, rax
    jle     .discover_fail

    mov     r15, rax                         ; r15 = nread
    xor     r9d, r9d                         ; r9 = byte offset into dirent_buf
.dirent_entry:
    cmp     r9, r15
    jge     .getdents_loop

    lea     rax, [rel dirent_buf]
    add     rax, r9
    movzx   r10d, word [rax + 16]            ; d_reclen
    test    r10d, r10d
    jz      .discover_fail
    lea     rdi, [rax + 19]                  ; d_name

    ; Must start with "noctalia-" (9 bytes)
    lea     rsi, [rel str_noct_dash]
    mov     ecx, 9
    call    has_prefix
    test    eax, eax
    jz      .dirent_next

    ; Must NOT start with "noctalia-dmenu-"
    push    rdi
    add     rdi, 9
    lea     rsi, [rel str_dmenu_dash]
    mov     ecx, 6
    call    has_prefix
    pop     rdi
    test    eax, eax
    jnz     .dirent_next

    ; Compute d_name length and require > 14 ("noctalia-" + >=1 + ".sock") and suffix ".sock"
    xor     ecx, ecx
.dname_len:
    cmp     byte [rdi + rcx], 0
    je      .dname_len_done
    inc     rcx
    jmp     .dname_len
.dname_len_done:
    cmp     rcx, 15
    jb      .dirent_next
    lea     rsi, [rdi + rcx - 5]
    cmp     dword [rsi], 0x636f732e          ; ".soc" little-endian
    jne     .dirent_next
    cmp     word [rsi + 4], 0x006b           ; "k\0"
    jne     .dirent_next

    ; Build <runtime_dir>/<d_name> and try connecting (save loop regs around calls)
    push    r9
    push    r10
    push    r15
    push    rdi                              ; d_name

    call    clear_sockaddr
    lea     rdi, [rel sockaddr_buf + 2]
    xor     ecx, ecx
    mov     rsi, [rel xdg_dir_ptr]
    call    append_path_dir
    pop     rsi                              ; d_name
    test    eax, eax
    js      .entry_skip_pop

    call    append_cstr
    test    eax, eax
    js      .entry_skip_pop
    mov     byte [rdi], 0

    call    try_connect_sockaddr
    test    eax, eax
    jns     .discover_connected

.entry_skip_pop:
    pop     r15
    pop     r10
    pop     r9
.dirent_next:
    add     r9, r10
    jmp     .dirent_entry

.discover_connected:
    mov     ebx, eax                         ; connected sock_fd
    add     rsp, 24                          ; discard saved r15, r10, r9
    mov     eax, SYS_close
    mov     edi, ebp
    syscall
    jmp     .send_and_recv

.discover_fail:
    mov     eax, SYS_close
    mov     edi, ebp
    syscall
    jmp     fallback_execve

.send_and_recv:
    ; rbx = connected sock_fd, [rel send_len] = payload length
    xor     r15d, r15d                       ; bytes written so far
    mov     rbp, [rel send_len]
.write_loop:
    cmp     r15, rbp
    jae     .write_done
    mov     eax, SYS_write
    mov     edi, ebx
    lea     rsi, [rel send_buf]
    add     rsi, r15
    mov     rdx, rbp
    sub     rdx, r15
    syscall
    cmp     rax, EINTR
    je      .write_loop
    test    rax, rax
    jle     .io_fail_close
    add     r15, rax
    jmp     .write_loop

.write_done:
    mov     eax, SYS_shutdown
    mov     edi, ebx
    mov     esi, SHUT_WR
    syscall
    test    rax, rax
    js      .io_fail_close

    xor     r15d, r15d                       ; total bytes read
.read_loop:
    mov     edx, RESP_BUF_CAP
    sub     rdx, r15
    jz      .io_fail_close                   ; >= 64 KiB response -> fallback cleanly
    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [rel resp_buf]
    add     rsi, r15
    syscall
    cmp     rax, EINTR
    je      .read_loop
    test    rax, rax
    js      .io_fail_close
    jz      .read_eof
    add     r15, rax
    jmp     .read_loop

.io_fail_close:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    jmp     fallback_execve

.read_eof:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall

    ; Self-healing check: if response begins with "error:", delegate cleanly to /usr/bin/noctalia
    cmp     r15, 6
    jb      .print_and_exit
    cmp     dword [rel resp_buf], 0x6f727265 ; "erro"
    jne     .print_and_exit
    cmp     word [rel resp_buf + 4], 0x3a72  ; "r:"
    je      fallback_execve

.print_and_exit:
    xor     ebx, ebx                         ; bytes written to stdout
.stdout_loop:
    cmp     rbx, r15
    jae     .exit_ok
    mov     eax, SYS_write
    mov     edi, 1                           ; stdout
    lea     rsi, [rel resp_buf]
    add     rsi, rbx
    mov     rdx, r15
    sub     rdx, rbx
    syscall
    cmp     rax, EINTR
    je      .stdout_loop
    test    rax, rax
    jle     .exit_ok
    add     rbx, rax
    jmp     .stdout_loop

.exit_ok:
    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; ---------------------------------------------------------------------------
; Transparent self-healing fallback: execve("/usr/bin/noctalia", ["noctalia", "msg", argv[1..], NULL], envp)
; ---------------------------------------------------------------------------
fallback_execve:
    xor     eax, eax
    cmp     r13, 1
    jle     .fb_alloc
    lea     rax, [r13 - 1]                   ; extra args count = argc - 1
.fb_alloc:
    lea     rcx, [rax + 4]                   ; "/usr/bin/noctalia", "msg", extra..., NULL + align
    shl     rcx, 3
    sub     rsp, rcx
    and     rsp, -16

    lea     rdx, [rel str_noctalia_bin]
    mov     [rsp], rdx
    lea     rdx, [rel str_msg]
    mov     [rsp + 8], rdx

    xor     ecx, ecx
.fb_copy:
    cmp     rcx, rax
    jae     .fb_null
    mov     rdx, [r12 + rcx*8 + 16]          ; original argv[1 + rcx]
    mov     [rsp + rcx*8 + 16], rdx
    inc     rcx
    jmp     .fb_copy
.fb_null:
    mov     qword [rsp + rax*8 + 16], 0

    mov     eax, SYS_execve
    lea     rdi, [rel str_noctalia_bin]
    mov     rsi, rsp
    mov     rdx, r14                         ; envp
    syscall

    ; If execve itself failed (e.g., /usr/bin/noctalia temporarily missing)
    mov     eax, SYS_write
    mov     edi, 2
    lea     rsi, [rel str_exec_err]
    mov     edx, str_exec_err_len
    syscall
    mov     eax, SYS_exit_group
    mov     edi, 127
    syscall

; ---------------------------------------------------------------------------
; Helpers
; ---------------------------------------------------------------------------

; streq(rdi, rsi) -> eax = 1 if equal else 0
streq:
    xor     ecx, ecx
.loop:
    mov     al, [rdi + rcx]
    cmp     al, [rsi + rcx]
    jne     .no
    test    al, al
    jz      .yes
    inc     rcx
    jmp     .loop
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; has_prefix(rdi=str, rsi=prefix, ecx=len) -> eax = 1 if str starts with prefix else 0
has_prefix:
    xor     edx, edx
.loop:
    cmp     edx, ecx
    je      .yes
    mov     al, [rdi + rdx]
    cmp     al, [rsi + rdx]
    jne     .no
    inc     edx
    jmp     .loop
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; needs_quoting(rsi=cstr) -> eax = 1 if empty or contains <=0x20, '"', '\'', '\\'
needs_quoting:
    mov     al, [rsi]
    test    al, al
    jz      .yes
.loop:
    mov     al, [rsi]
    test    al, al
    jz      .no
    cmp     al, 0x20
    jbe     .yes
    cmp     al, '"'
    je      .yes
    cmp     al, "'"
    je      .yes
    cmp     al, '\'
    je      .yes
    inc     rsi
    jmp     .loop
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; clear_sockaddr() -> zeros sockaddr_buf (112B) and sets AF_UNIX (1)
clear_sockaddr:
    lea     rdi, [rel sockaddr_buf]
    xor     eax, eax
    mov     ecx, 14
    rep stosq
    mov     word [rel sockaddr_buf], AF_UNIX
    ret

; append_cstr(rdi=dst, rsi=src, ecx=cur_len) -> updates rdi, ecx; eax=0 ok / -1 overflow
append_cstr:
.loop:
    mov     al, [rsi]
    test    al, al
    jz      .ok
    cmp     ecx, SUN_PATH_MAX
    jae     .err
    mov     [rdi], al
    inc     rsi
    inc     rdi
    inc     ecx
    jmp     .loop
.ok:
    xor     eax, eax
    ret
.err:
    mov     eax, -1
    ret

; append_path_dir(rdi=dst, rsi=dir, ecx=cur_len) -> appends dir + '/' if needed
append_path_dir:
    call    append_cstr
    test    eax, eax
    js      .done
    test    ecx, ecx
    jz      .add_slash
    cmp     byte [rdi - 1], '/'
    je      .ok
.add_slash:
    cmp     ecx, SUN_PATH_MAX
    jae     .err
    mov     byte [rdi], '/'
    inc     rdi
    inc     ecx
.ok:
    xor     eax, eax
.done:
    ret
.err:
    mov     eax, -1
    ret

; try_connect_sockaddr() -> eax = connected fd (>=0) or -1
try_connect_sockaddr:
    mov     eax, SYS_socket
    mov     edi, AF_UNIX
    mov     esi, SOCK_STREAM
    xor     edx, edx
    syscall
    test    rax, rax
    js      .fail
    mov     r8d, eax                         ; save fd across SYS_connect

    mov     eax, SYS_connect
    mov     edi, r8d
    lea     rsi, [rel sockaddr_buf]
    mov     edx, 110                         ; sizeof(struct sockaddr_un)
    syscall
    test    rax, rax
    js      .fail_close
    mov     eax, r8d
    ret

.fail_close:
    mov     eax, SYS_close
    mov     edi, r8d
    syscall
.fail:
    mov     eax, -1
    ret
