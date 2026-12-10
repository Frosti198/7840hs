; asm-niri-msg: Zero-libc x86-64 NASM direct UNIX-socket IPC client for Niri
; Protocol: newline-delimited JSON over $NIRI_SOCKET (auto-fallback to /usr/bin/niri msg)

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_socket      41
%define SYS_connect     42
%define SYS_shutdown    48
%define SYS_execve      59
%define SYS_exit        60
%define SYS_getuid      102
%define SYS_getdents64  217
%define SYS_openat      257

%define AF_UNIX         1
%define SOCK_STREAM     1
%define SHUT_WR         1
%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_DIRECTORY     0x10000

%define RESP_BUF_SIZE   131072
%define REQ_BUF_SIZE    4096
%define DIR_BUF_SIZE    4096
%define MAX_FALLBACK_ARGS 128

section .rodata
    niri_bin:           db "/usr/bin/niri", 0
    str_msg:            db "msg", 0
    env_niri_socket:    db "NIRI_SOCKET=", 0
    run_user_prefix:    db "/run/user/", 0
    prefix_niri_dot:    db "niri.", 0
    suffix_sock:        db ".sock", 0

    arg_r:              db "-r", 0
    arg_raw:            db "--raw", 0
    arg_j:              db "-j", 0
    arg_json:           db "--json", 0
    arg_action:         db "action", 0
    arg_focus_ws:       db "focus-workspace", 0

    ; Query names
    q_outputs:          db "outputs", 0
    q_workspaces:       db "workspaces", 0
    q_windows:          db "windows", 0
    q_layers:           db "layers", 0
    q_kbd:              db "keyboard-layouts", 0
    q_focused_out:      db "focused-output", 0
    q_focused_win:      db "focused-window", 0
    q_overview:         db "overview-state", 0

    ; Query JSON payloads (newline terminated)
    j_outputs:          db '"Outputs"', 10, 0
    j_workspaces:       db '"Workspaces"', 10, 0
    j_windows:          db '"Windows"', 10, 0
    j_layers:           db '"Layers"', 10, 0
    j_kbd:              db '"KeyboardLayouts"', 10, 0
    j_focused_out:      db '"FocusedOutput"', 10, 0
    j_focused_win:      db '"FocusedWindow"', 10, 0
    j_overview:         db '"OverviewState"', 10, 0

    ; Zero-arg action names
    a_toggle_ov:        db "toggle-overview", 0
    a_close_win:        db "close-window", 0
    a_max_col:          db "maximize-column", 0
    a_full_win:         db "fullscreen-window", 0
    a_foc_col_l:        db "focus-column-left", 0
    a_foc_col_r:        db "focus-column-right", 0
    a_foc_ws_u:         db "focus-workspace-up", 0
    a_foc_ws_d:         db "focus-workspace-down", 0
    a_mov_col_l:        db "move-column-left", 0
    a_mov_col_r:        db "move-column-right", 0
    a_quit:             db "quit", 0

    ; Zero-arg action JSON payloads
    ja_toggle_ov:       db '{"Action":{"ToggleOverview":{}}}', 10, 0
    ja_close_win:       db '{"Action":{"CloseWindow":{"id":null}}}', 10, 0
    ja_max_col:         db '{"Action":{"MaximizeColumn":{}}}', 10, 0
    ja_full_win:        db '{"Action":{"FullscreenWindow":{"id":null}}}', 10, 0
    ja_foc_col_l:       db '{"Action":{"FocusColumnLeft":{}}}', 10, 0
    ja_foc_col_r:       db '{"Action":{"FocusColumnRight":{}}}', 10, 0
    ja_foc_ws_u:        db '{"Action":{"FocusWorkspaceUp":{}}}', 10, 0
    ja_foc_ws_d:        db '{"Action":{"FocusWorkspaceDown":{}}}', 10, 0
    ja_mov_col_l:       db '{"Action":{"MoveColumnLeft":{}}}', 10, 0
    ja_mov_col_r:       db '{"Action":{"MoveColumnRight":{}}}', 10, 0
    ja_quit:            db '{"Action":{"Quit":{"skip_confirmation":false}}}', 10, 0

    ; Parameterized action pieces
    ja_foc_ws_pre:      db '{"Action":{"FocusWorkspace":{"reference":{"Index":', 0
    ja_foc_ws_suf:      db '}}}}', 10, 0

    ; Response prefixes
    resp_ok_obj:        db '{"Ok":{', 0
    resp_ok_any:        db '{"Ok":', 0
    resp_err_pfx:       db '{"Err":', 0

    align 8
    query_table:
        dq q_outputs,       j_outputs
        dq q_workspaces,    j_workspaces
        dq q_windows,       j_windows
        dq q_layers,        j_layers
        dq q_kbd,           j_kbd
        dq q_focused_out,   j_focused_out
        dq q_focused_win,   j_focused_win
        dq q_overview,      j_overview
        dq 0, 0

    action_table:
        dq a_toggle_ov,     ja_toggle_ov
        dq a_close_win,     ja_close_win
        dq a_max_col,       ja_max_col
        dq a_full_win,      ja_full_win
        dq a_foc_col_l,     ja_foc_col_l
        dq a_foc_col_r,     ja_foc_col_r
        dq a_foc_ws_u,      ja_foc_ws_u
        dq a_foc_ws_d,      ja_foc_ws_d
        dq a_mov_col_l,     ja_mov_col_l
        dq a_mov_col_r,     ja_mov_col_r
        dq a_quit,          ja_quit
        dq 0, 0

section .bss
    align 16
    sockaddr_un:        resb 110
    sock_path_buf:      resb 108
    dir_path_buf:       resb 64
    dir_buf:            resb DIR_BUF_SIZE
    req_buf:            resb REQ_BUF_SIZE
    resp_buf:           resb RESP_BUF_SIZE
    fallback_argv:      resq MAX_FALLBACK_ARGS

section .text
    global _start

; ---------------------------------------------------------------------------
; String helpers
; ---------------------------------------------------------------------------
; rdi = s -> rax = len
strlen:
    xor rax, rax
.loop:
    cmp byte [rdi + rax], 0
    je .done
    inc rax
    jmp .loop
.done:
    ret

; rdi = a, rsi = b -> rax = 0 if equal, nonzero otherwise
streq:
    xor rcx, rcx
.loop:
    mov al, [rdi + rcx]
    mov dl, [rsi + rcx]
    cmp al, dl
    jne .ne
    test al, al
    jz .eq
    inc rcx
    jmp .loop
.eq:
    xor eax, eax
    ret
.ne:
    mov eax, 1
    ret

; rdi = str, rsi = prefix -> rax = 1 if str starts with prefix, else 0
starts_with:
    xor rcx, rcx
.loop:
    mov dl, [rsi + rcx]
    test dl, dl
    jz .yes
    cmp byte [rdi + rcx], dl
    jne .no
    inc rcx
    jmp .loop
.yes:
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; rdi = dst, rsi = src -> returns rax = dst end ptr (pointing at NUL)
stpcpy_nul:
.loop:
    mov al, [rsi]
    mov [rdi], al
    test al, al
    jz .done
    inc rdi
    inc rsi
    jmp .loop
.done:
    mov rax, rdi
    ret

; Convert unsigned rdi to decimal at rsi, returns rax = end ptr
u64_to_dec:
    sub rsp, 32
    lea r8, [rsp + 31]
    mov byte [r8], 0
    mov rax, rdi
    mov rcx, 10
    test rax, rax
    jnz .divloop
    dec r8
    mov byte [r8], '0'
    jmp .copy
.divloop:
    xor edx, edx
    div rcx
    add dl, '0'
    dec r8
    mov [r8], dl
    test rax, rax
    jnz .divloop
.copy:
    mov rdi, rsi
    mov rsi, r8
    call stpcpy_nul
    add rsp, 32
    ret

; Check if string at rdi is non-empty all ASCII digits ('0'..'9')
; returns rax = 1 if valid uint, else 0
is_uint:
    mov al, [rdi]
    test al, al
    jz .bad
    xor rcx, rcx
.loop:
    mov al, [rdi + rcx]
    test al, al
    jz .ok
    cmp al, '0'
    jb .bad
    cmp al, '9'
    ja .bad
    inc rcx
    cmp rcx, 10
    ja .bad
    jmp .loop
.ok:
    mov eax, 1
    ret
.bad:
    xor eax, eax
    ret

; ---------------------------------------------------------------------------
; Socket discovery: finds $NIRI_SOCKET or scans /run/user/<uid>/niri.*.sock
; Input: r14 = envp
; Output: rax = pointer to socket path (NUL-terminated), or 0 if not found
; ---------------------------------------------------------------------------
find_socket:
    mov rbx, r14
.env_loop:
    mov rdi, [rbx]
    test rdi, rdi
    jz .scan_run_user
    lea rsi, [env_niri_socket]
    call starts_with
    test eax, eax
    jnz .found_env
    add rbx, 8
    jmp .env_loop
.found_env:
    mov rax, [rbx]
    add rax, 12                 ; skip "NIRI_SOCKET="
    cmp byte [rax], 0
    je .scan_run_user
    ret

.scan_run_user:
    ; Build "/run/user/<uid>"
    lea rdi, [dir_path_buf]
    lea rsi, [run_user_prefix]
    call stpcpy_nul
    mov rbx, rax                ; end of "/run/user/"
    mov eax, SYS_getuid
    syscall
    mov rdi, rax
    mov rsi, rbx
    call u64_to_dec             ; dir_path_buf = "/run/user/<uid>"

    mov eax, SYS_openat
    mov edi, AT_FDCWD
    lea rsi, [dir_path_buf]
    mov edx, O_RDONLY | O_DIRECTORY
    xor r10d, r10d
    syscall
    test rax, rax
    js .not_found
    mov r15, rax                ; dir fd

.dents_loop:
    mov eax, SYS_getdents64
    mov rdi, r15
    lea rsi, [dir_buf]
    mov edx, DIR_BUF_SIZE
    syscall
    test rax, rax
    jle .close_not_found
    mov r8, rax                 ; bytes read
    xor r9, r9                  ; offset

.entry_loop:
    cmp r9, r8
    jge .dents_loop
    lea r10, [dir_buf + r9]
    movzx r11d, word [r10 + 16] ; d_reclen
    lea rdi, [r10 + 19]         ; d_name
    lea rsi, [prefix_niri_dot]
    call starts_with
    test eax, eax
    jz .next_entry
    ; Check ends with ".sock"
    lea rdi, [r10 + 19]
    call strlen
    cmp rax, 10                 ; "niri." + ".sock"
    jbe .next_entry
    lea rdi, [r10 + 19 + rax - 5]
    lea rsi, [suffix_sock]
    call streq
    test eax, eax
    jnz .next_entry

    ; Found! Assemble full path into sock_path_buf
    push r10
    lea rdi, [sock_path_buf]
    lea rsi, [dir_path_buf]
    call stpcpy_nul
    mov byte [rax], '/'
    inc rax
    pop r10
    mov rdi, rax
    lea rsi, [r10 + 19]
    call stpcpy_nul

    mov eax, SYS_close
    mov rdi, r15
    syscall
    lea rax, [sock_path_buf]
    ret

.next_entry:
    add r9, r11
    jmp .entry_loop

.close_not_found:
    mov eax, SYS_close
    mov rdi, r15
    syscall
.not_found:
    xor eax, eax
    ret

; ---------------------------------------------------------------------------
; Fallback: execve("/usr/bin/niri", ["niri", "msg", argv[1..], NULL], envp)
; ---------------------------------------------------------------------------
fallback_execve:
    lea rdi, [fallback_argv]
    lea rax, [niri_bin]
    mov [rdi], rax
    lea rax, [str_msg]
    mov [rdi + 8], rax
    mov rcx, 1                  ; src index into argv
    mov rdx, 2                  ; dst index into fallback_argv
.copy_args:
    cmp rcx, r12
    jge .done_args
    cmp rdx, MAX_FALLBACK_ARGS - 1
    jge .done_args
    mov rax, [r13 + rcx * 8]
    mov [rdi + rdx * 8], rax
    inc rcx
    inc rdx
    jmp .copy_args
.done_args:
    mov qword [rdi + rdx * 8], 0
    mov eax, SYS_execve
    lea rdi, [niri_bin]
    lea rsi, [fallback_argv]
    mov rdx, r14
    syscall
    mov eax, SYS_exit
    mov edi, 127
    syscall

; ---------------------------------------------------------------------------
; Send request in (rsi = ptr, rdx = len) to socket at rdi
; Returns: rax = response length in resp_buf, or -1 on socket error
; ---------------------------------------------------------------------------
send_and_recv:
    push rbx
    push r15
    push rsi
    push rdx

    ; Prepare sockaddr_un
    mov rbx, rdi                ; sock_path
    call strlen
    cmp rax, 107
    ja .sock_err_pop
    mov r15, rax                ; path_len

    lea rdi, [sockaddr_un]
    mov word [rdi], AF_UNIX
    add rdi, 2
    mov rsi, rbx
    call stpcpy_nul

    ; socket(AF_UNIX, SOCK_STREAM, 0)
    mov eax, SYS_socket
    mov edi, AF_UNIX
    mov esi, SOCK_STREAM
    xor edx, edx
    syscall
    test rax, rax
    js .sock_err_pop
    mov rbx, rax                ; sockfd

    ; connect(fd, &sockaddr_un, 2 + path_len + 1)
    mov eax, SYS_connect
    mov rdi, rbx
    lea rsi, [sockaddr_un]
    lea rdx, [r15 + 3]
    syscall
    test rax, rax
    js .close_err_pop

    ; write(fd, req, req_len)
    pop rdx                     ; req_len
    pop rsi                     ; req_ptr
    xor r15, r15
.write_loop:
    cmp r15, rdx
    jge .write_done
    mov eax, SYS_write
    mov rdi, rbx
    push rsi
    push rdx
    add rsi, r15
    sub rdx, r15
    syscall
    pop rdx
    pop rsi
    test rax, rax
    jle .close_err
    add r15, rax
    jmp .write_loop
.write_done:
    ; shutdown(fd, SHUT_WR) so compositor sends reply and closes
    mov eax, SYS_shutdown
    mov rdi, rbx
    mov esi, SHUT_WR
    syscall

    ; Read full response into resp_buf
    xor r15, r15
.read_loop:
    mov rax, RESP_BUF_SIZE - 1
    sub rax, r15
    jle .read_done
    mov rdx, rax
    mov eax, SYS_read
    mov rdi, rbx
    lea rsi, [resp_buf + r15]
    syscall
    test rax, rax
    jle .read_done
    add r15, rax
    jmp .read_loop
.read_done:
    lea rdi, [resp_buf]
    mov byte [rdi + r15], 0
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    mov rax, r15
    pop r15
    pop rbx
    ret

.close_err_pop:
    add rsp, 16
.close_err:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    jmp .ret_err
.sock_err_pop:
    add rsp, 16
.ret_err:
    mov rax, -1
    pop r15
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Write (rsi, rdx) to fd (edi)
; ---------------------------------------------------------------------------
write_all:
    push rbx
    mov ebx, edi
    xor r8, r8
.loop:
    cmp r8, rdx
    jge .done
    mov eax, SYS_write
    mov edi, ebx
    push rsi
    push rdx
    add rsi, r8
    sub rdx, r8
    syscall
    pop rdx
    pop rsi
    test rax, rax
    jle .done
    add r8, rax
    jmp .loop
.done:
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Entry point
; r12 = argc, r13 = argv, r14 = envp
; r15 = mode: 0 = raw (-r), 1 = json query (-j), 2 = action
; ---------------------------------------------------------------------------
_start:
    mov r12, [rsp]
    lea r13, [rsp + 8]
    lea r14, [r13 + r12 * 8 + 8]

    cmp r12, 2
    jl fallback_execve

    mov rdi, [r13 + 8]          ; argv[1]

    ; Check -r / --raw
    lea rsi, [arg_r]
    call streq
    test eax, eax
    jz .mode_raw
    mov rdi, [r13 + 8]
    lea rsi, [arg_raw]
    call streq
    test eax, eax
    jz .mode_raw

    ; Check -j / --json
    mov rdi, [r13 + 8]
    lea rsi, [arg_j]
    call streq
    test eax, eax
    jz .mode_json
    mov rdi, [r13 + 8]
    lea rsi, [arg_json]
    call streq
    test eax, eax
    jz .mode_json

    ; Check action
    mov rdi, [r13 + 8]
    lea rsi, [arg_action]
    call streq
    test eax, eax
    jz .mode_action

    jmp fallback_execve

; ---- Mode 0: -r / --raw <json> ----
.mode_raw:
    cmp r12, 3
    jne fallback_execve
    mov rdi, [r13 + 16]
    call strlen
    cmp rax, REQ_BUF_SIZE - 2
    jae fallback_execve
    lea rdi, [req_buf]
    mov rsi, [r13 + 16]
    call stpcpy_nul
    mov byte [rax], 10
    inc rax
    lea rcx, [req_buf]
    sub rax, rcx
    mov rdx, rax                ; req_len
    lea rsi, [req_buf]          ; req_ptr
    xor r15d, r15d              ; mode = 0 (raw)
    jmp .dispatch

; ---- Mode 1: -j / --json <query> ----
.mode_json:
    cmp r12, 3
    jne fallback_execve
    lea rbx, [query_table]
.q_loop:
    mov rsi, [rbx]
    test rsi, rsi
    jz fallback_execve
    mov rdi, [r13 + 16]
    call streq
    test eax, eax
    jz .q_found
    add rbx, 16
    jmp .q_loop
.q_found:
    mov rsi, [rbx + 8]          ; JSON payload
    mov rdi, rsi
    call strlen
    mov rdx, rax
    mov r15d, 1                 ; mode = 1 (json unwrap)
    jmp .dispatch

; ---- Mode 2: action <cmd> [arg] ----
.mode_action:
    cmp r12, 3
    je .act_zero_arg
    cmp r12, 4
    je .act_one_arg
    jmp fallback_execve

.act_zero_arg:
    lea rbx, [action_table]
.a_loop:
    mov rsi, [rbx]
    test rsi, rsi
    jz fallback_execve
    mov rdi, [r13 + 16]
    call streq
    test eax, eax
    jz .a_found
    add rbx, 16
    jmp .a_loop
.a_found:
    mov rsi, [rbx + 8]
    mov rdi, rsi
    call strlen
    mov rdx, rax
    mov r15d, 2                 ; mode = 2 (action)
    jmp .dispatch

.act_one_arg:
    mov rdi, [r13 + 16]
    lea rsi, [arg_focus_ws]
    call streq
    test eax, eax
    jnz fallback_execve
    mov rdi, [r13 + 24]
    call is_uint
    test eax, eax
    jz fallback_execve
    lea rdi, [req_buf]
    lea rsi, [ja_foc_ws_pre]
    call stpcpy_nul
    mov rdi, rax
    mov rsi, [r13 + 24]
    call stpcpy_nul
    mov rdi, rax
    lea rsi, [ja_foc_ws_suf]
    call stpcpy_nul
    lea rcx, [req_buf]
    sub rax, rcx
    mov rdx, rax
    lea rsi, [req_buf]
    mov r15d, 2
    jmp .dispatch

; ---- Dispatch over $NIRI_SOCKET ----
; rsi = req_ptr, rdx = req_len, r15 = mode
.dispatch:
    push rsi
    push rdx
    call find_socket
    pop rdx
    pop rsi
    test rax, rax
    jz fallback_execve

    mov rdi, rax
    call send_and_recv
    test rax, rax
    js fallback_execve
    mov rbx, rax                ; resp_len

    ; Check {"Err": ...}
    lea rdi, [resp_buf]
    lea rsi, [resp_err_pfx]
    call starts_with
    test eax, eax
    jnz .handle_err

    ; Mode 2 (action): silent exit 0 on {"Ok":...}
    cmp r15d, 2
    je .exit_ok

    ; Mode 0 (raw): print verbatim
    cmp r15d, 0
    je .print_raw

    ; Mode 1 (-j): unwrap {"Ok":{"Variant":<VALUE>}} -> <VALUE>\n
    lea rdi, [resp_buf]
    lea rsi, [resp_ok_obj]
    call starts_with
    test eax, eax
    jz .print_raw

    ; Scan from resp_buf + 7 for ':'
    lea rsi, [resp_buf + 7]
    lea r8, [resp_buf + rbx]
.find_colon:
    cmp rsi, r8
    jge .print_raw
    cmp byte [rsi], ':'
    je .colon_found
    inc rsi
    jmp .find_colon
.colon_found:
    inc rsi                     ; start of <VALUE>
    ; Trim trailing \n, \r, spaces, then two '}'
    mov r9, r8
.trim_ws:
    cmp r9, rsi
    jle .print_raw
    mov al, [r9 - 1]
    cmp al, 10
    je .dec_ws
    cmp al, 13
    je .dec_ws
    cmp al, ' '
    je .dec_ws
    jmp .strip_braces
.dec_ws:
    dec r9
    jmp .trim_ws
.strip_braces:
    ; Expect "}}" at end
    sub r9, 2
    cmp r9, rsi
    jle .print_raw
    cmp byte [r9], '}'
    jne .print_raw
    cmp byte [r9 + 1], '}'
    jne .print_raw
    mov byte [r9], 10           ; append '\n'
    inc r9
    mov rdx, r9
    sub rdx, rsi
    mov edi, 1
    call write_all
    jmp .exit_ok

.print_raw:
    mov edi, 1
    lea rsi, [resp_buf]
    mov rdx, rbx
    call write_all
    jmp .exit_ok

.handle_err:
    mov edi, 2
    lea rsi, [resp_buf]
    mov rdx, rbx
    call write_all
    mov eax, SYS_exit
    mov edi, 1
    syscall

.exit_ok:
    mov eax, SYS_exit
    xor edi, edi
    syscall
