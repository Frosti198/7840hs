; asm-niri-cast-privacy: Zero-libc x86-64 NASM drop-in for ~/.local/bin/niri-cast-privacy
; Toggles ~/.config/niri/cfg/privacy-block.kdl and sends LoadConfigFile directly over $NIRI_SOCKET.

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_dup2        33
%define SYS_socket      41
%define SYS_connect     42
%define SYS_shutdown    48
%define SYS_fork        57
%define SYS_execve      59
%define SYS_exit        60
%define SYS_mkdir       83
%define SYS_getuid      102
%define SYS_setsid      112
%define SYS_getdents64  217
%define SYS_openat      257

%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_WRONLY        1
%define O_CREAT         64
%define O_TRUNC         512
%define O_DIRECTORY     0x10000
%define AF_UNIX         1
%define SOCK_STREAM     1
%define SHUT_WR         1

%define DIR_BUF_SIZE    4096
%define RESP_BUF_SIZE   4096

section .rodata
    env_home:           db "HOME=", 0
    env_niri_sock:      db "NIRI_SOCKET=", 0
    default_home:       db "/home/erolox", 0

    dir_cfg:            db "/.config", 0
    dir_niri:           db "/.config/niri", 0
    dir_niri_cfg:       db "/.config/niri/cfg", 0
    file_rules:         db "/.config/niri/cfg/privacy-block.kdl", 0

    run_user_pfx:       db "/run/user/", 0
    prefix_niri_dot:    db "niri.", 0
    suffix_sock:        db ".sock", 0
    dev_null:           db "/dev/null", 0

    needle_block:       db "block-out-from", 0
    resp_ok:            db '{"Ok":', 0

    payload_reload:     db '{"Action":{"LoadConfigFile":{}}}', 10
    payload_reload_len equ $ - payload_reload

    content_off:        db "// privacy block-out off (Mod+Shift+X)", 10
    content_off_len equ $ - content_off

    content_on:
        db "// privacy block-out on (Mod+Shift+X)", 10
        db "window-rule {", 10
        db '    match app-id=r#"^org\.telegram\.desktop$"#', 10
        db '    match app-id=r#"^Bitwarden$"#', 10
        db '    match app-id=r#"^helium$"#', 10
        db '    match app-id=r#"^discord$"#', 10
        db '    block-out-from "screencast"', 10
        db "}", 10
    content_on_len equ $ - content_on

    bin_notify:         db "/usr/bin/notify-send", 0
    arg_a:              db "-a", 0
    arg_niri:           db "niri", 0
    arg_u:              db "-u", 0
    arg_normal:         db "normal", 0
    arg_critical:       db "critical", 0
    arg_t:              db "-t", 0
    arg_2500:           db "2500", 0

    title_off:          db "Privacy OFF", 0
    body_off:           db "Telegram, Bitwarden, Helium, Discord снова в стриме", 0
    title_on:           db "Privacy ON", 0
    body_on:            db "В стриме чёрные: Telegram, Bitwarden, Helium, Discord", 0
    title_fail:         db "Privacy FAIL", 0
    body_fail_write:    db "Failed to write privacy-block.kdl", 0
    body_fail_ipc:      db "Failed to reload niri config over IPC socket", 0

section .bss
    alignb 16
    envp_save:          resq 1
    home_dir:           resb 512
    path_buf:           resb 576
    rules_buf:          resb 4096
    sock_path:          resb 128
    dir_path:           resb 64
    dir_buf:            resb DIR_BUF_SIZE
    sockaddr_un:        resb 110
    resp_buf:           resb RESP_BUF_SIZE
    child_argv:         resq 12

section .text
    global _start

strlen:
    xor rax, rax
.l: cmp byte [rdi + rax], 0
    je .d
    inc rax
    jmp .l
.d: ret

stpcpy:
.l: mov al, [rsi]
    mov [rdi], al
    test al, al
    jz .d
    inc rdi
    inc rsi
    jmp .l
.d: ret

starts_with:
    xor rcx, rcx
.l: mov dl, [rsi + rcx]
    test dl, dl
    jz .y
    cmp dl, [rdi + rcx]
    jne .n
    inc rcx
    jmp .l
.y: lea rax, [rdi + rcx]
    ret
.n: xor eax, eax
    ret

ends_with:
    push r12
    push r13
    mov r12, rdi
    mov r13, rsi
    call strlen
    mov r8, rax
    mov rdi, r13
    call strlen
    cmp r8, rax
    jb .no
    add r12, r8
    sub r12, rax
    xor rcx, rcx
.l: mov dl, [r13 + rcx]
    test dl, dl
    jz .yes
    cmp dl, [r12 + rcx]
    jne .no
    inc rcx
    jmp .l
.yes:
    mov eax, 1
    pop r13
    pop r12
    ret
.no:
    xor eax, eax
    pop r13
    pop r12
    ret

contains_str:
    push rbx
    push r12
    push r13
    push r14
    mov r12, rdi            ; haystack
    mov r13, rsi            ; hlen
    mov r14, rdx            ; needle
    mov rdi, r14
    call strlen
    mov rbx, rax            ; nlen
    test rbx, rbx
    jz .yes
    cmp r13, rbx
    jb .no
    sub r13, rbx
    inc r13
    xor rcx, rcx
.l: cmp rcx, r13
    jae .no
    lea rdi, [r12 + rcx]
    xor r8, r8
.m: cmp r8, rbx
    jae .yes
    mov al, [rdi + r8]
    cmp al, [r14 + r8]
    jne .n
    inc r8
    jmp .m
.n: inc rcx
    jmp .l
.yes:
    mov eax, 1
    jmp .out
.no:
    xor eax, eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

getenv_val:
    push rbx
    mov rbx, [envp_save]
    mov r8, rdi
.l: mov rdi, [rbx]
    test rdi, rdi
    jz .none
    mov rsi, r8
    call starts_with
    test rax, rax
    jnz .ret
    add rbx, 8
    jmp .l
.none:
    xor eax, eax
.ret:
    pop rbx
    ret

fmt_uint:
    push rbx
    mov rbx, rdi
    sub rsp, 32
    lea rcx, [rsp + 31]
    mov byte [rcx], 0
    mov r8, 10
    test rax, rax
    jnz .loop
    dec rcx
    mov byte [rcx], '0'
    jmp .copy
.loop:
    test rax, rax
    jz .copy
    xor rdx, rdx
    div r8
    add dl, '0'
    dec rcx
    mov [rcx], dl
    jmp .loop
.copy:
    xor rax, rax
.cp:
    mov dl, [rcx + rax]
    mov [rbx + rax], dl
    test dl, dl
    jz .done
    inc rax
    jmp .cp
.done:
    add rsp, 32
    pop rbx
    ret

; Detached notify-send: rdi=title, rsi=body, rdx=urgency ("normal" or "critical")
notify_async:
    push r12
    push r13
    push r14
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx

    mov eax, SYS_fork
    syscall
    test rax, rax
    js .done
    jnz .done

    mov eax, SYS_setsid
    syscall
    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [dev_null]
    mov edx, O_WRONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .exec
    mov rbx, rax
    mov eax, SYS_dup2
    mov rdi, rbx
    xor esi, esi
    syscall
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 1
    syscall
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 2
    syscall
    cmp rbx, 2
    jbe .exec
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.exec:
    lea rax, [bin_notify]
    mov [child_argv + 0], rax
    lea rax, [arg_a]
    mov [child_argv + 8], rax
    lea rax, [arg_niri]
    mov [child_argv + 16], rax
    lea rax, [arg_u]
    mov [child_argv + 24], rax
    mov [child_argv + 32], r14
    lea rax, [arg_t]
    mov [child_argv + 40], rax
    lea rax, [arg_2500]
    mov [child_argv + 48], rax
    mov [child_argv + 56], r12
    mov [child_argv + 64], r13
    mov qword [child_argv + 72], 0

    mov eax, SYS_execve
    lea rdi, [bin_notify]
    lea rsi, [child_argv]
    mov rdx, [envp_save]
    syscall
    mov eax, SYS_exit
    xor edi, edi
    syscall
.done:
    pop r14
    pop r13
    pop r12
    ret

; Build path_buf = home_dir + suffix (rsi)
make_home_path:
    lea rdi, [path_buf]
    push rsi
    lea rsi, [home_dir]
    call stpcpy
    pop rsi
    jmp stpcpy

ensure_parent_dirs:
    lea rsi, [dir_cfg]
    call make_home_path
    mov eax, SYS_mkdir
    lea rdi, [path_buf]
    mov esi, 0755o
    syscall

    lea rsi, [dir_niri]
    call make_home_path
    mov eax, SYS_mkdir
    lea rdi, [path_buf]
    mov esi, 0755o
    syscall

    lea rsi, [dir_niri_cfg]
    call make_home_path
    mov eax, SYS_mkdir
    lea rdi, [path_buf]
    mov esi, 0755o
    syscall
    ret

; Find NIRI_SOCKET into sock_path -> rax = 1 ok, 0 fail
find_niri_socket:
    push rbx
    push r12
    push r13
    push r14

    lea rdi, [env_niri_sock]
    call getenv_val
    test rax, rax
    jz .scan_dir
    cmp byte [rax], 0
    je .scan_dir
    lea rdi, [sock_path]
    mov rsi, rax
    call stpcpy
    mov eax, 1
    jmp .out

.scan_dir:
    lea rdi, [dir_path]
    lea rsi, [run_user_pfx]
    call stpcpy
    push rdi
    mov eax, SYS_getuid
    syscall
    pop rdi
    call fmt_uint

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [dir_path]
    mov edx, O_RDONLY | O_DIRECTORY
    xor r10d, r10d
    syscall
    test rax, rax
    js .fail
    mov r12, rax

.dloop:
    mov eax, SYS_getdents64
    mov rdi, r12
    lea rsi, [dir_buf]
    mov edx, DIR_BUF_SIZE
    syscall
    test rax, rax
    jle .close_fail
    mov r13, rax
    xor r14, r14
.eloop:
    cmp r14, r13
    jae .dloop
    lea rbx, [dir_buf + r14]
    movzx r15d, word [rbx + 16]
    lea rdi, [rbx + 19]
    lea rsi, [prefix_niri_dot]
    call starts_with
    test rax, rax
    jz .next
    lea rdi, [rbx + 19]
    lea rsi, [suffix_sock]
    call ends_with
    test eax, eax
    jz .next

    ; found matching niri.*.sock
    lea rdi, [sock_path]
    lea rsi, [dir_path]
    call stpcpy
    mov byte [rdi], '/'
    inc rdi
    lea rsi, [rbx + 19]
    call stpcpy

    mov eax, SYS_close
    mov rdi, r12
    syscall
    mov eax, 1
    jmp .out

.next:
    add r14, r15
    jmp .eloop

.close_fail:
    mov eax, SYS_close
    mov rdi, r12
    syscall
.fail:
    xor eax, eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Send LoadConfigFile over $NIRI_SOCKET -> rax = 1 ok, 0 fail
niri_reload_ipc:
    push rbx
    push r12
    push r13

    call find_niri_socket
    test eax, eax
    jz .fail

    mov word [sockaddr_un], AF_UNIX
    lea rdi, [sockaddr_un + 2]
    lea rsi, [sock_path]
    call stpcpy

    lea rdi, [sock_path]
    call strlen
    cmp rax, 107
    ja .fail
    lea r12, [rax + 3]

    mov eax, SYS_socket
    mov edi, AF_UNIX
    mov esi, SOCK_STREAM
    xor edx, edx
    syscall
    test rax, rax
    js .fail
    mov rbx, rax

    mov eax, SYS_connect
    mov rdi, rbx
    lea rsi, [sockaddr_un]
    mov rdx, r12
    syscall
    test rax, rax
    js .close_fail

    ; Write JSON payload
    xor r13, r13
.wloop:
    cmp r13, payload_reload_len
    jae .shut
    mov eax, SYS_write
    mov rdi, rbx
    lea rsi, [payload_reload + r13]
    mov rdx, payload_reload_len
    sub rdx, r13
    syscall
    test rax, rax
    jle .close_fail
    add r13, rax
    jmp .wloop

.shut:
    mov eax, SYS_shutdown
    mov rdi, rbx
    mov esi, SHUT_WR
    syscall

    ; Read response
    xor r13, r13
.rloop:
    cmp r13, RESP_BUF_SIZE - 1
    jae .chk
    mov eax, SYS_read
    mov rdi, rbx
    lea rsi, [resp_buf + r13]
    mov edx, RESP_BUF_SIZE - 1
    sub rdx, r13
    syscall
    test rax, rax
    jle .chk
    add r13, rax
    jmp .rloop

.chk:
    mov byte [resp_buf + r13], 0
    mov eax, SYS_close
    mov rdi, rbx
    syscall

    lea rdi, [resp_buf]
    lea rsi, [resp_ok]
    call starts_with
    test rax, rax
    jz .fail
    mov eax, 1
    jmp .out

.close_fail:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.fail:
    xor eax, eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; Write rules file: rsi=data, rdx=len -> rax = 0 ok, -1 err
write_rules:
    push rbx
    push r12
    push r13
    mov r12, rsi
    mov r13, rdx

    call ensure_parent_dirs
    lea rsi, [file_rules]
    call make_home_path

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [path_buf]
    mov edx, O_WRONLY | O_CREAT | O_TRUNC
    mov r10d, 0644o
    syscall
    test rax, rax
    js .err
    mov rbx, rax

    xor r8, r8
.wloop:
    cmp r8, r13
    jae .ok
    mov eax, SYS_write
    mov rdi, rbx
    lea rsi, [r12 + r8]
    mov rdx, r13
    sub rdx, r8
    syscall
    test rax, rax
    jle .cerr
    add r8, rax
    jmp .wloop
.ok:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    xor eax, eax
    jmp .out
.cerr:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.err:
    mov rax, -1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; Check if privacy-block.kdl currently contains "block-out-from" -> rax = 1 if ON else 0
check_is_on:
    push rbx
    push r12
    lea rsi, [file_rules]
    call make_home_path

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [path_buf]
    xor edx, edx
    xor r10d, r10d
    syscall
    test rax, rax
    js .off
    mov rbx, rax

    xor r12, r12
.rloop:
    cmp r12, 4095
    jae .close
    mov eax, SYS_read
    mov rdi, rbx
    lea rsi, [rules_buf + r12]
    mov edx, 4095
    sub rdx, r12
    syscall
    test rax, rax
    jle .close
    add r12, rax
    jmp .rloop
.close:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    mov byte [rules_buf + r12], 0

    lea rdi, [rules_buf]
    mov rsi, r12
    lea rdx, [needle_block]
    call contains_str
    pop r12
    pop rbx
    ret
.off:
    xor eax, eax
    pop r12
    pop rbx
    ret

_start:
    mov r12, [rsp]
    lea r13, [rsp + 8]
    lea r14, [r13 + r12 * 8 + 8]
    mov [envp_save], r14

    lea rdi, [env_home]
    call getenv_val
    test rax, rax
    jz .def_home
    cmp byte [rax], 0
    jne .got_home
.def_home:
    lea rax, [default_home]
.got_home:
    lea rdi, [home_dir]
    mov rsi, rax
    call stpcpy

    call check_is_on
    test eax, eax
    jz .turn_on

.turn_off:
    lea rsi, [content_off]
    mov rdx, content_off_len
    call write_rules
    test rax, rax
    js .fail_write

    call niri_reload_ipc
    test eax, eax
    jz .fail_ipc

    lea rdi, [title_off]
    lea rsi, [body_off]
    lea rdx, [arg_normal]
    call notify_async
    mov eax, SYS_exit
    xor edi, edi
    syscall

.turn_on:
    lea rsi, [content_on]
    mov rdx, content_on_len
    call write_rules
    test rax, rax
    js .fail_write

    call niri_reload_ipc
    test eax, eax
    jz .fail_ipc

    lea rdi, [title_on]
    lea rsi, [body_on]
    lea rdx, [arg_normal]
    call notify_async
    mov eax, SYS_exit
    xor edi, edi
    syscall

.fail_write:
    lea rdi, [title_fail]
    lea rsi, [body_fail_write]
    lea rdx, [arg_critical]
    call notify_async
    mov eax, SYS_exit
    mov edi, 1
    syscall

.fail_ipc:
    lea rdi, [title_fail]
    lea rsi, [body_fail_ipc]
    lea rdx, [arg_critical]
    call notify_async
    mov eax, SYS_exit
    mov edi, 1
    syscall
