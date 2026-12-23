; asm-camera-ctl: Zero-libc x86-64 NASM drop-in for camera-snapshot-wait
; Connects to $XDG_RUNTIME_DIR/camera-snapshot.sock, sends WAIT\n, prints IMAGE_PATH= + PROMPT=

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_socket      41
%define SYS_connect     42
%define SYS_exit        60
%define SYS_getuid      102
%define SYS_openat      257

%define AT_FDCWD        -100
%define O_RDONLY        0
%define AF_UNIX         1
%define SOCK_STREAM     1

section .rodata
    env_xdg_rt:         db "XDG_RUNTIME_DIR=", 0
    env_xdg_cfg:        db "XDG_CONFIG_HOME=", 0
    env_home:           db "HOME=", 0

    run_user_pfx:       db "/run/user/", 0
    sock_suffix:        db "/camera-snapshot.sock", 0
    def_cfg_sfx:        db "/.config", 0
    cfg_suffix:         db "/camera-snapshot/config", 0
    key_prompt_text:    db "PROMPT_TEXT", 0

    msg_wait:           db "WAIT", 10
    msg_wait_len equ $ - msg_wait

    default_prompt:     db "Проанализируй изображение и ответь на вопрос с фото.", 0
    prefix_ok:          db "OK ", 0
    err_nosock:         db "Daemon socket not found: ", 0
    err_empty:          db "ERR EMPTY_RESPONSE", 10, 0
    out_img_pfx:        db "IMAGE_PATH=", 0
    out_prompt_pfx:     db "PROMPT=", 0
    nl_byte:            db 10

section .bss
    alignb 16
    envp_save:          resq 1
    sock_path:          resb 128
    cfg_path:           resb 512
    sockaddr_un:        resb 110
    resp_buf:           resb 4096
    cfg_buf:            resb 8192
    prompt_buf:         resb 2048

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

print_out:
    push rdi
    call strlen
    mov rdx, rax
    pop rsi
    mov edi, 1
    jmp write_fd_all

print_err:
    push rdi
    call strlen
    mov rdx, rax
    pop rsi
    mov edi, 2
    jmp write_fd_all

; Load PROMPT_TEXT from $XDG_CONFIG_HOME/camera-snapshot/config into prompt_buf
load_prompt:
    push rbx
    push r12
    push r13

    ; Default prompt
    lea rdi, [prompt_buf]
    lea rsi, [default_prompt]
    call stpcpy

    lea rdi, [env_xdg_cfg]
    call getenv_val
    test rax, rax
    jz .use_home
    cmp byte [rax], 0
    jne .got_cfg_base
.use_home:
    lea rdi, [env_home]
    call getenv_val
    test rax, rax
    jz .done
    cmp byte [rax], 0
    je .done
    lea rdi, [cfg_path]
    mov rsi, rax
    call stpcpy
    lea rsi, [def_cfg_sfx]
    call stpcpy
    lea rsi, [cfg_suffix]
    call stpcpy
    jmp .open_cfg
.got_cfg_base:
    lea rdi, [cfg_path]
    mov rsi, rax
    call stpcpy
    lea rsi, [cfg_suffix]
    call stpcpy

.open_cfg:
    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [cfg_path]
    xor edx, edx
    xor r10d, r10d
    syscall
    test rax, rax
    js .done
    mov rbx, rax

    xor r12, r12
.rcfg:
    cmp r12, 8191
    jae .close_cfg
    mov eax, SYS_read
    mov rdi, rbx
    lea rsi, [cfg_buf + r12]
    mov edx, 8191
    sub rdx, r12
    syscall
    test rax, rax
    jle .close_cfg
    add r12, rax
    jmp .rcfg
.close_cfg:
    mov byte [cfg_buf + r12], 0
    mov eax, SYS_close
    mov rdi, rbx
    syscall

    ; Scan lines
    lea r12, [cfg_buf]
.line_loop:
    cmp byte [r12], 0
    je .done
    ; skip leading whitespace
.lws:
    mov al, [r12]
    cmp al, ' '
    je .lws_i
    cmp al, 9
    je .lws_i
    jmp .chk_line
.lws_i:
    inc r12
    jmp .lws
.chk_line:
    mov r13, r12            ; line start
    ; find end of line
.find_nl:
    mov al, [r12]
    test al, al
    jz .eol
    cmp al, 10
    je .eol
    inc r12
    jmp .find_nl
.eol:
    mov rbx, r12            ; line end
    cmp byte [r12], 10
    jne .proc_line
    mov byte [r12], 0
    inc r12
.proc_line:
    mov al, [r13]
    test al, al
    jz .line_loop
    cmp al, '#'
    je .line_loop

    ; find '='
    mov rdi, r13
.find_eq:
    cmp rdi, rbx
    jae .line_loop
    cmp byte [rdi], '='
    je .found_eq
    inc rdi
    jmp .find_eq
.found_eq:
    mov byte [rdi], 0
    lea rsi, [rdi + 1]      ; val start
    ; trim trailing ws from key
    mov rcx, rdi
.ktrim:
    cmp rcx, r13
    jbe .kchk
    mov al, [rcx - 1]
    cmp al, ' '
    je .kdec
    cmp al, 9
    je .kdec
    jmp .kchk
.kdec:
    dec rcx
    mov byte [rcx], 0
    jmp .ktrim
.kchk:
    ; compare key == "PROMPT_TEXT"
    push rsi
    mov rdi, r13
    lea rsi, [key_prompt_text]
    call starts_with
    pop rsi
    test rax, rax
    jz .line_loop
    cmp byte [rax], 0
    jne .line_loop

    ; trim ws & quotes from val
.vws:
    mov al, [rsi]
    cmp al, ' '
    je .vws_i
    cmp al, 9
    je .vws_i
    cmp al, 13
    je .vws_i
    jmp .vtrim
.vws_i:
    inc rsi
    jmp .vws
.vtrim:
    cmp rbx, rsi
    jbe .vstrip_q
    mov al, [rbx - 1]
    cmp al, ' '
    je .vdec
    cmp al, 9
    je .vdec
    cmp al, 13
    je .vdec
    jmp .vstrip_q
.vdec:
    dec rbx
    mov byte [rbx], 0
    jmp .vtrim
.vstrip_q:
    cmp rbx, rsi
    jbe .line_loop
    mov al, [rsi]
    cmp al, '"'
    je .lq_inc
    cmp al, "'"
    je .lq_inc
    jmp .rq
.lq_inc:
    inc rsi
    jmp .vstrip_q
.rq:
    cmp rbx, rsi
    jbe .line_loop
    mov al, [rbx - 1]
    cmp al, '"'
    je .rq_dec
    cmp al, "'"
    je .rq_dec
    jmp .copy_prompt
.rq_dec:
    dec rbx
    mov byte [rbx], 0
    jmp .rq
.copy_prompt:
    cmp rbx, rsi
    jbe .line_loop
    lea rdi, [prompt_buf]
    call stpcpy
    jmp .line_loop

.done:
    pop r13
    pop r12
    pop rbx
    ret

nosock_fail:
    lea rdi, [err_nosock]
    call print_err
    lea rdi, [sock_path]
    call print_err
    mov edi, 2
    lea rsi, [nl_byte]
    mov edx, 1
    call write_fd_all
    mov eax, SYS_exit
    mov edi, 1
    syscall

_start:
    mov r12, [rsp]
    lea r13, [rsp + 8]
    lea r14, [r13 + r12 * 8 + 8]
    mov [envp_save], r14

    lea rdi, [env_xdg_rt]
    call getenv_val
    test rax, rax
    jz .rt_fb
    cmp byte [rax], 0
    jne .rt_ok
.rt_fb:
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
    mov word [sockaddr_un], AF_UNIX
    lea rdi, [sockaddr_un + 2]
    lea rsi, [sock_path]
    call stpcpy

    lea rdi, [sock_path]
    call strlen
    cmp rax, 107
    ja nosock_fail
    lea r12, [rax + 3]

    mov eax, SYS_socket
    mov edi, AF_UNIX
    mov esi, SOCK_STREAM
    xor edx, edx
    syscall
    test rax, rax
    js nosock_fail
    mov r13, rax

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
    mov rdi, r13
    lea rsi, [msg_wait]
    mov edx, msg_wait_len
    call write_fd_all

    ; Read until newline or EOF
    xor rbx, rbx
.rloop:
    cmp rbx, 4095
    jae .rdone
    mov eax, SYS_read
    mov rdi, r13
    lea rsi, [resp_buf + rbx]
    mov edx, 4095
    sub rdx, rbx
    syscall
    test rax, rax
    jle .rdone
    ; check if newline in newly read chunk
    xor rcx, rcx
.nlchk:
    cmp rcx, rax
    jae .no_nl
    cmp byte [resp_buf + rbx + rcx], 10
    je .got_nl
    inc rcx
    jmp .nlchk
.got_nl:
    add rbx, rcx
    jmp .rdone
.no_nl:
    add rbx, rax
    jmp .rloop
.rdone:
    mov byte [resp_buf + rbx], 0
    mov eax, SYS_close
    mov rdi, r13
    syscall

    ; Trim trailing ws
.tr:
    test rbx, rbx
    jz .empty_err
    mov al, [resp_buf + rbx - 1]
    cmp al, ' '
    je .td
    cmp al, 9
    je .td
    cmp al, 13
    je .td
    cmp al, 10
    je .td
    jmp .chk_ok
.td:
    dec rbx
    mov byte [resp_buf + rbx], 0
    jmp .tr

.empty_err:
    lea rdi, [err_empty]
    call print_err
    mov eax, SYS_exit
    mov edi, 1
    syscall

.chk_ok:
    lea rdi, [resp_buf]
    lea rsi, [prefix_ok]
    call starts_with
    test rax, rax
    jz .print_err_line

    ; trim leading whitespace after "OK "
.lws:
    mov dl, [rax]
    cmp dl, ' '
    je .lws_i
    cmp dl, 9
    je .lws_i
    jmp .emit
.lws_i:
    inc rax
    jmp .lws

.emit:
    mov r12, rax
    lea rdi, [out_img_pfx]
    call print_out
    mov rdi, r12
    call print_out
    mov edi, 1
    lea rsi, [nl_byte]
    mov edx, 1
    call write_fd_all

    call load_prompt
    lea rdi, [out_prompt_pfx]
    call print_out
    lea rdi, [prompt_buf]
    call print_out
    mov edi, 1
    lea rsi, [nl_byte]
    mov edx, 1
    call write_fd_all

    mov eax, SYS_exit
    xor edi, edi
    syscall

.print_err_line:
    lea rdi, [resp_buf]
    call print_err
    mov edi, 2
    lea rsi, [nl_byte]
    mov edx, 1
    call write_fd_all
    mov eax, SYS_exit
    mov edi, 1
    syscall
