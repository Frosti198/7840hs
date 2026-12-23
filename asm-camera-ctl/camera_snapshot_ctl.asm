; asm-camera-ctl: Zero-libc x86-64 NASM drop-in for camera-snapshot-ctl
; Direct AF_UNIX socket client for $XDG_RUNTIME_DIR/camera-snapshot.sock

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_socket      41
%define SYS_connect     42
%define SYS_setsockopt  54
%define SYS_fork        57
%define SYS_execve      59
%define SYS_exit        60
%define SYS_wait4       61
%define SYS_getuid      102

%define AF_UNIX         1
%define SOCK_STREAM     1
%define SOL_SOCKET      1
%define SO_RCVTIMEO     20
%define SO_SNDTIMEO     21

section .rodata
    env_xdg_rt:         db "XDG_RUNTIME_DIR=", 0
    run_user_pfx:       db "/run/user/", 0
    sock_suffix:        db "/camera-snapshot.sock", 0

    cmd_status_l:       db "status", 0
    cmd_pause_l:        db "pause", 0
    cmd_resume_l:       db "resume", 0
    cmd_toggle_l:       db "toggle", 0
    cmd_snap_l:         db "snap", 0

    msg_status:         db "STATUS", 10, 0
    msg_pause:          db "PAUSE", 10, 0
    msg_resume:         db "RESUME", 10, 0
    msg_toggle:         db "TOGGLE", 10, 0
    msg_snap:           db "SNAP", 10, 0

    err_usage:          db "Usage: camera-snapshot-ctl {status|pause|resume|toggle|snap}", 10, 0
    err_nosock_1:       db "Daemon socket not found (", 0
    err_nosock_2:       db "). Service status:", 10, 0

    bin_systemctl:      db "/usr/bin/systemctl", 0
    arg_user:           db "--user", 0
    arg_is_active:      db "is-active", 0
    arg_service:        db "camera-snapshot.service", 0

    align 8
    timeval_1s:
        dq 1
        dq 0

section .bss
    alignb 16
    envp_save:          resq 1
    sock_path:          resb 128
    sockaddr_un:        resb 110
    resp_buf:           resb 4096
    child_argv:         resq 6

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

streq_ci:
    xor rcx, rcx
.l: movzx eax, byte [rdi + rcx]
    movzx edx, byte [rsi + rcx]
    cmp al, 'A'
    jb .a_ok
    cmp al, 'Z'
    ja .a_ok
    add al, 32
.a_ok:
    cmp dl, 'A'
    jb .d_ok
    cmp dl, 'Z'
    ja .d_ok
    add dl, 32
.d_ok:
    cmp al, dl
    jne .ne
    test al, al
    jz .eq
    inc rcx
    jmp .l
.eq: xor eax, eax
    ret
.ne: mov eax, 1
    ret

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

write_fd_all:
    push rbx
    push r12
    push r13
    mov rbx, rdi
    mov r12, rsi
    mov r13, rdx
    xor r8, r8
.l: cmp r8, r13
    jae .ok
    mov eax, SYS_write
    mov rdi, rbx
    lea rsi, [r12 + r8]
    mov rdx, r13
    sub rdx, r8
    syscall
    test rax, rax
    jle .ok
    add r8, rax
    jmp .l
.ok:
    pop r13
    pop r12
    pop rbx
    ret

print_err:
    push rdi
    call strlen
    mov rdx, rax
    pop rsi
    mov edi, 2
    jmp write_fd_all

nosock_fail:
    lea rdi, [err_nosock_1]
    call print_err
    lea rdi, [sock_path]
    call print_err
    lea rdi, [err_nosock_2]
    call print_err

    mov eax, SYS_fork
    syscall
    test rax, rax
    js .exit1
    jz .child
    mov rdi, rax
    sub rsp, 8
    mov rsi, rsp
    xor edx, edx
    xor r10d, r10d
    mov eax, SYS_wait4
    syscall
    add rsp, 8
.exit1:
    mov eax, SYS_exit
    mov edi, 1
    syscall
.child:
    lea rax, [bin_systemctl]
    mov [child_argv + 0], rax
    lea rax, [arg_user]
    mov [child_argv + 8], rax
    lea rax, [arg_is_active]
    mov [child_argv + 16], rax
    lea rax, [arg_service]
    mov [child_argv + 24], rax
    mov qword [child_argv + 32], 0
    mov eax, SYS_execve
    lea rdi, [bin_systemctl]
    lea rsi, [child_argv]
    mov rdx, [envp_save]
    syscall
    mov eax, SYS_exit
    mov edi, 1
    syscall

_start:
    mov r12, [rsp]
    lea r13, [rsp + 8]
    lea r14, [r13 + r12 * 8 + 8]
    mov [envp_save], r14

    ; CMD = argv[1] or "status"
    cmp r12, 2
    jl .def_status
    mov r15, [r13 + 8]
    jmp .match_cmd
.def_status:
    lea r15, [cmd_status_l]

.match_cmd:
    mov rdi, r15
    lea rsi, [cmd_status_l]
    call streq_ci
    test eax, eax
    jz .pick_status

    mov rdi, r15
    lea rsi, [cmd_pause_l]
    call streq_ci
    test eax, eax
    jz .pick_pause

    mov rdi, r15
    lea rsi, [cmd_resume_l]
    call streq_ci
    test eax, eax
    jz .pick_resume

    mov rdi, r15
    lea rsi, [cmd_toggle_l]
    call streq_ci
    test eax, eax
    jz .pick_toggle

    mov rdi, r15
    lea rsi, [cmd_snap_l]
    call streq_ci
    test eax, eax
    jz .pick_snap

    lea rdi, [err_usage]
    call print_err
    mov eax, SYS_exit
    mov edi, 2
    syscall

.pick_status: lea rbx, [msg_status]
              jmp .build_sock
.pick_pause:  lea rbx, [msg_pause]
              jmp .build_sock
.pick_resume: lea rbx, [msg_resume]
              jmp .build_sock
.pick_toggle: lea rbx, [msg_toggle]
              jmp .build_sock
.pick_snap:   lea rbx, [msg_snap]

.build_sock:
    lea rdi, [env_xdg_rt]
    call getenv_val
    test rax, rax
    jz .rt_fallback
    cmp byte [rax], 0
    jne .rt_ok
.rt_fallback:
    lea rdi, [sock_path]
    lea rsi, [run_user_pfx]
    call stpcpy
    push rdi
    mov eax, SYS_getuid
    syscall
    pop rdi
    call fmt_uint
    add rdi, rax
    lea rsi, [sock_suffix]
    call stpcpy
    jmp .connect
.rt_ok:
    lea rdi, [sock_path]
    mov rsi, rax
    call stpcpy
    lea rsi, [sock_suffix]
    call stpcpy

.connect:
    ; Fill sockaddr_un
    mov word [sockaddr_un], AF_UNIX
    lea rdi, [sockaddr_un + 2]
    lea rsi, [sock_path]
    call stpcpy

    lea rdi, [sock_path]
    call strlen
    cmp rax, 107
    ja nosock_fail
    lea r12, [rax + 3]      ; addrlen = 2 + len + 1

    mov eax, SYS_socket
    mov edi, AF_UNIX
    mov esi, SOCK_STREAM
    xor edx, edx
    syscall
    test rax, rax
    js nosock_fail
    mov r13, rax            ; sock fd

    ; 1s send/recv timeout matching socat -t 1 -T 1
    mov eax, SYS_setsockopt
    mov rdi, r13
    mov esi, SOL_SOCKET
    mov edx, SO_RCVTIMEO
    lea r10, [timeval_1s]
    mov r8d, 16
    syscall
    mov eax, SYS_setsockopt
    mov rdi, r13
    mov esi, SOL_SOCKET
    mov edx, SO_SNDTIMEO
    lea r10, [timeval_1s]
    mov r8d, 16
    syscall

    mov eax, SYS_connect
    mov rdi, r13
    lea rsi, [sockaddr_un]
    mov rdx, r12
    syscall
    test rax, rax
    jns .send
    mov eax, SYS_close
    mov rdi, r13
    syscall
    jmp nosock_fail

.send:
    mov rdi, rbx
    call strlen
    mov rdx, rax
    mov rdi, r13
    mov rsi, rbx
    call write_fd_all

.recv_loop:
    mov eax, SYS_read
    mov rdi, r13
    lea rsi, [resp_buf]
    mov edx, 4096
    syscall
    test rax, rax
    jle .done
    mov rdx, rax
    mov edi, 1
    lea rsi, [resp_buf]
    call write_fd_all
    jmp .recv_loop

.done:
    mov eax, SYS_close
    mov rdi, r13
    syscall
    mov eax, SYS_exit
    xor edi, edi
    syscall
